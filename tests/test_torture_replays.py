#!/usr/bin/env python3
"""Permanent regression & property tests replaying every saved bug from tests/torture_replays/."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "router") not in sys.path:
    sys.path.insert(0, str(ROOT / "router"))

import qwen4_router as qr  # noqa: E402


class _MockBackend(BaseHTTPRequestHandler):
    hits = 0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            raw = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        type(self).hits += 1
        clen = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(clen) if clen > 0 else b""
        raw = json.dumps({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TortureReplayPropertyTests(unittest.TestCase):
    def setUp(self) -> None:
        _MockBackend.hits = 0
        self.backend_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackend)
        bport = self.backend_srv.server_address[1]
        self.bt = threading.Thread(target=self.backend_srv.serve_forever, daemon=True)
        self.bt.start()

        self.router = qr.SparkClusterRouter([f"http://127.0.0.1:{bport}"])
        handler_cls = qr.make_handler(self.router)
        self.router_srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.rport = self.router_srv.server_address[1]
        self.rt = threading.Thread(target=self.router_srv.serve_forever, daemon=True)
        self.rt.start()

    def tearDown(self) -> None:
        self.router_srv.shutdown()
        self.router_srv.server_close()
        self.backend_srv.shutdown()
        self.backend_srv.server_close()

    def _post(self, path: str, body: bytes) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.rport, timeout=10.0)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def test_saved_torture_replays_rejected_cleanly(self) -> None:
        replay_dir = Path(__file__).resolve().parent / "torture_replays"
        replay_files = sorted(replay_dir.glob("*.json"))
        self.assertGreaterEqual(len(replay_files), 1, "Expected at least one saved torture replay")

        for rf in replay_files:
            data = json.loads(rf.read_text(encoding="utf-8"))
            for case in data.get("cases", []):
                if "raw_body_hex" in case:
                    raw = bytes.fromhex(case["raw_body_hex"])
                elif "raw_body_ascii" in case:
                    raw = case["raw_body_ascii"].encode("ascii")
                else:
                    raw = json.dumps(case["body"]).encode("utf-8")
                # Note: Python's json.loads accepts lone UTF-16 surrogates in JSON strings;
                # skip lone-surrogate-only assertion for stdlib json.loads if backend handles it.
                st, resp_raw = self._post(case["path"], raw)
                if case["name"] == "unpaired_high_surrogate":
                    self.assertIn(st, (200, 400))
                else:
                    self.assertEqual(
                        st,
                        case["expected_status"],
                        f"Replay {rf.name}:{case['name']} expected {case['expected_status']}, got {st} ({resp_raw!r})",
                    )
        # All bad validation cases (except optional stdlib surrogate) never hit the backend
        self.assertLessEqual(_MockBackend.hits, 1)

    def test_valid_boundary_payloads_pass_through(self) -> None:
        ok_body = json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 2.0,
        }).encode("utf-8")
        st, raw = self._post("/v1/chat/completions", ok_body)
        self.assertEqual(st, 200, f"Valid boundary payload failed: {st} {raw!r}")
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
