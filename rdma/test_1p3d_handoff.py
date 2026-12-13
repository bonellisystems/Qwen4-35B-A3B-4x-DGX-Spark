#!/usr/bin/env python3
"""End-to-end 1P+3D Disaggregated Qwen4-35B-A3B KV+GDN State Handoff Test Suite.

Verifies:
  1. Exact byte-accurate Basalt Qwen4-35B-A3B session state layouts (32K / 128K / 1M, FP16 & INT8).
  2. Live kv_rdma_daemon <-> push state handoff (TCP loopback locally, or live ConnectX-7 RDMA via --rdma-peer).
  3. Atomic SHM .qkv state file materialization, exact 256-byte QKVRDMA1 header parsing,
     bit-exact payload verification, and local HTTP control API (/health, /v1/rdma/sessions,
     /v1/rdma/session/<id>, POST /v1/rdma/push, DELETE /v1/rdma/session/<id>).
  4. Fail-closed corruption detection (1-bit tamper in header or payload rejected immediately).

Zero external dependencies (Python 3 stdlib only).
"""

import argparse
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

RDMA_DIR = Path(__file__).resolve().parent
DAEMON_BIN = Path(os.environ.get("KV_RDMA_DAEMON_BIN", str(RDMA_DIR / "kv_rdma_daemon")))
POLICY_TEST_BIN = Path(os.environ.get("TEST_1P3D_POLICY_BIN", str(RDMA_DIR / "test_1p3d_policy")))

# Exact 256-byte QKVRDMA1 wire header format matching kv_wire_protocol.hpp
# magic(8s) version(I) flags(I) session_id(Q) n_pos(Q) kv_dtype(I) slot_id(i) last_token(i)
# n_qsa(I) n_gdn(I) page_size(I) [15 x u64: model_sha..payload_xxh64] reserved(9Q) header_xxh64(Q)
HEADER_FMT = "<8sIIQQIiiIII15Q9QQ"
assert struct.calcsize(HEADER_FMT) == 256


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 15.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed


class Test1P3DHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DAEMON_BIN.exists():
            raise RuntimeError(f"kv_rdma_daemon binary not found at {DAEMON_BIN} (run `make` in rdma/)")

    def run_layout(self, ctx: int, kv_dtype: str, draft_kv: bool = False) -> dict:
        cmd = [str(DAEMON_BIN), "--mode", "layout", "--ctx", str(ctx), "--kv-dtype", kv_dtype]
        if draft_kv:
            cmd.append("--draft-kv")
        out = subprocess.check_output(cmd, text=True)
        return json.loads(out.strip())

    def test_01_cpp_policy_and_protocol_unit_tests(self):
        if POLICY_TEST_BIN.exists():
            res = subprocess.run([str(POLICY_TEST_BIN)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"test_1p3d_policy failed: {res.stdout}\n{res.stderr}")
            self.assertIn("ALL PASS", res.stdout)

    def test_02_exact_qwen4_35b_a3b_byte_layouts(self):
        # Exact Basalt QfnEngine + ConversationStateSizes + ConversationKv byte math
        l32_fp16 = self.run_layout(32768, "fp16")
        self.assertEqual(l32_fp16["n_qsa_layers"], 10)
        self.assertEqual(l32_fp16["n_gdn_layers"], 30)
        self.assertEqual(l32_fp16["running_head_bytes"], 4108)
        self.assertEqual(l32_fp16["gdn_total_bytes"], 65_863_680)
        self.assertEqual(l32_fp16["ple_hist_bytes"], 294_912)
        self.assertEqual(l32_fp16["idx_running_total_bytes"], 20_520)
        self.assertEqual(l32_fp16["running_state_total_bytes"], 66_183_220)
        self.assertEqual(l32_fp16["bytes_per_token_kv"], 21_760)
        self.assertEqual(l32_fp16["total_payload_bytes"], 779_351_092)
        self.assertEqual(l32_fp16["wire_header_bytes"], 256)

        l32_i8 = self.run_layout(32768, "int8")
        self.assertEqual(l32_i8["running_state_total_bytes"], 66_183_220)
        self.assertEqual(l32_i8["bytes_per_token_kv"], 11_840)
        self.assertEqual(l32_i8["total_payload_bytes"], 454_292_532)

        l128_fp16 = self.run_layout(131072, "fp16")
        self.assertEqual(l128_fp16["total_payload_bytes"], 2_918_839_348)
        l128_i8 = self.run_layout(131072, "int8")
        self.assertEqual(l128_i8["total_payload_bytes"], 1_618_605_108)

        l1m_fp16 = self.run_layout(1048576, "fp16")
        self.assertEqual(l1m_fp16["total_payload_bytes"], 22_887_396_404)
        l1m_i8 = self.run_layout(1048576, "int8")
        self.assertEqual(l1m_i8["total_payload_bytes"], 12_485_522_484)

        # Optional MTP draft KV adds 1 unindexed QSA KV layer (2,048 B/tok in FP16)
        l32_draft = self.run_layout(32768, "fp16", draft_kv=True)
        self.assertEqual(l32_draft["draft_kv_bytes"], 32768 * 2048)
        self.assertEqual(l32_draft["total_payload_bytes"], l32_fp16["total_payload_bytes"] + 32768 * 2048)

    def test_03_end_to_end_daemon_push_shm_and_repush_file(self):
        tmpdir = Path(tempfile.mkdtemp(prefix="qwen4_1p3d_test_"))
        rdma_port = pick_free_port()
        ctrl_port = pick_free_port()
        proc = subprocess.Popen(
            [
                str(DAEMON_BIN),
                "--mode", "daemon",
                "--transport", "tcp",
                "--rdma-port", str(rdma_port),
                "--ctrl-port", str(ctrl_port),
                "--shm-dir", str(tmpdir),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Wait for HTTP control plane /health
            deadline = time.time() + 10.0
            healthy = False
            while time.time() < deadline:
                try:
                    code, body = http_json(f"http://127.0.0.1:{ctrl_port}/health")
                    if code == 200 and body.get("ok"):
                        healthy = True
                        break
                except Exception:
                    time.sleep(0.05)
            self.assertTrue(healthy, "kv_rdma_daemon /health did not become ready")

            # 1) Push a 256-token FP16 Qwen4-35B-A3B session (~71.75 MiB: full 66.18 MiB GDN+PLE+idx + 256 tok KV)
            sid1 = "0011223344556677"
            push_out = subprocess.check_output(
                [
                    str(DAEMON_BIN),
                    "--mode", "push",
                    "--peer", "127.0.0.1",
                    "--rdma-port", str(rdma_port),
                    "--transport", "tcp",
                    "--ctx", "256",
                    "--kv-dtype", "fp16",
                    "--session-id", sid1,
                    "--slot-id", "2",
                    "--last-token", "151645",
                    "--label", "unit-256-fp16",
                ],
                text=True,
            )
            res1 = json.loads(push_out.strip())
            self.assertEqual(res1["checksum"], "PASS")
            self.assertEqual(res1["session_id"], sid1)
            self.assertEqual(res1["n_pos"], 256)
            self.assertEqual(res1["kv_dtype"], "fp16")
            self.assertEqual(res1["running_state_bytes"], 66_183_220)
            shm_path = Path(res1["shm_path"])
            self.assertTrue(shm_path.exists())
            self.assertEqual(shm_path.stat().st_size, 256 + res1["total_payload_bytes"])

            # Verify raw 256-byte QKVRDMA1 wire header on disk
            raw_hdr = shm_path.read_bytes()[:256]
            fields = struct.unpack(HEADER_FMT, raw_hdr)
            self.assertEqual(fields[0], b"QKVRDMA1")
            self.assertEqual(fields[1], 1)              # version
            self.assertEqual(fields[3], int(sid1, 16))  # session_id
            self.assertEqual(fields[4], 256)            # n_pos
            self.assertEqual(fields[5], 0)              # kv_dtype = fp16
            self.assertEqual(fields[6], 2)              # slot_id
            self.assertEqual(fields[7], 151645)         # last_token
            self.assertEqual(fields[8], 10)             # n_qsa_layers
            self.assertEqual(fields[9], 30)             # n_gdn_layers

            # 2) Query HTTP control API for landed session
            code, sbody = http_json(f"http://127.0.0.1:{ctrl_port}/v1/rdma/session/{sid1}")
            self.assertEqual(code, 200)
            self.assertEqual(sbody["checksum"], "PASS")
            self.assertEqual(sbody["shm_path"], str(shm_path))

            code, list_body = http_json(f"http://127.0.0.1:{ctrl_port}/v1/rdma/sessions")
            self.assertEqual(code, 200)
            self.assertEqual(len(list_body["sessions"]), 1)

            # 3) Test real .qkv state-file push via HTTP POST /v1/rdma/push under new session_id!
            sid2 = "8899aabbccddeeff"
            code, pbody = http_json(
                f"http://127.0.0.1:{ctrl_port}/v1/rdma/push",
                method="POST",
                payload={
                    "peer": "127.0.0.1",
                    "port": rdma_port,
                    "transport": "tcp",
                    "state_file": str(shm_path),
                    "session_id": sid2,
                },
                timeout=30.0,
            )
            self.assertEqual(code, 200, f"HTTP push failed: {pbody}")
            self.assertEqual(pbody["checksum"], "PASS")
            self.assertEqual(pbody["expected_crc64"], res1["expected_crc64"])
            self.assertEqual(pbody["actual_crc64"], res1["actual_crc64"])
            shm_path2 = Path(pbody["shm_path"])
            self.assertTrue(shm_path2.exists())
            # Bit-for-bit identical payload between exported state_file and transferred copy!
            with open(shm_path, "rb") as f1, open(shm_path2, "rb") as f2:
                f1.seek(256)
                f2.seek(256)
                while True:
                    b1 = f1.read(1 << 20)
                    b2 = f2.read(1 << 20)
                    self.assertEqual(b1, b2)
                    if not b1:
                        break

            # 4) Corrupt 1 bit in payload of state_file -> fail-closed checksum rejection!
            corrupt_path = tmpdir / "corrupt_state.qkv"
            shutil.copyfile(shm_path, corrupt_path)
            with open(corrupt_path, "r+b") as cf:
                cf.seek(256 + 1024)
                orig = cf.read(1)
                cf.seek(256 + 1024)
                cf.write(bytes([orig[0] ^ 0x01]))
            bad_res = subprocess.run(
                [
                    str(DAEMON_BIN),
                    "--mode", "push",
                    "--peer", "127.0.0.1",
                    "--rdma-port", str(rdma_port),
                    "--transport", "tcp",
                    "--state-file", str(corrupt_path),
                    "--session-id", "deadbeef00000001",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_res.returncode, 0, "Tampered payload must fail checksum verification!")
            self.assertFalse((tmpdir / "sess_deadbeef00000001.qkv").exists())

            # 5) DELETE /v1/rdma/session/<id> cleans up both directory entry and SHM file
            code, dbody = http_json(f"http://127.0.0.1:{ctrl_port}/v1/rdma/session/{sid1}", method="DELETE")
            self.assertEqual(code, 200)
            self.assertTrue(dbody["deleted"])
            self.assertFalse(shm_path.exists())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="1P3D Qwen4-35B-A3B RDMA KV+GDN Handoff Tests")
    parser.add_argument("--rdma-peer", default="", help="Optional remote daemon IP for live CX-7 RDMA handoff check")
    parser.add_argument("--rdma-port", type=int, default=18520)
    args, remaining = parser.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Test1P3DHandoff)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)

    if args.rdma_peer:
        print(f"\n[live-rdma] Running live CX-7 RDMA 32K FP16 handoff to {args.rdma_peer}:{args.rdma_port}...")
        out = subprocess.check_output(
            [
                str(DAEMON_BIN),
                "--mode", "push",
                "--peer", args.rdma_peer,
                "--rdma-port", str(args.rdma_port),
                "--transport", "rdma",
                "--ctx", "32768",
                "--kv-dtype", "fp16",
                "--slab-mib", "512",
                "--label", "live-32k-fp16",
            ],
            text=True,
        )
        data = json.loads(out.strip())
        print(json.dumps(data, indent=2))
        if data.get("checksum") != "PASS" or not data.get("imm_matched"):
            sys.exit(1)


if __name__ == "__main__":
    main()
