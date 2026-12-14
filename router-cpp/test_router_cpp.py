#!/usr/bin/env python3
"""Integration & concurrency test suite for Zero-GIL C++20 qwen4_router_cpp.

Verifies:
  1. Health, /v1/models (with query params), /v1/cluster/status, /v1/dream/reload.
  2. Exact BLAKE2b-64 prefix affinity (identical prefix deterministically hits the same worker).
  3. >=2 inflight spillover (3rd concurrent identical-prefix request spills to an idle worker).
  4. 256-stream concurrent barrier across 4 backends -> exact 64/64/64/64 balance!
  5. ollama: prefix stripping, loop_depth/best_of_n stripping, and model rewriting.
  6. Anthropic /v1/messages header passthrough (anthropic-version, anthropic-beta, x-api-key).
  7. Optional --fallback-py-url orchestrator delegation for -loop/-max/-best3/-auto.
  8. Malformed JSON, non-object JSON, null message entry, negative/bad Content-Length -> HTTP 400.
  9. Dead backend -> HTTP 502 with zero inflight leak.
 10. Abrupt client disconnect mid-SSE stream isolation + stale pooled keep-alive socket transparent retry.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _PoolServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024


def _make_mock_backend(name: str, state: dict):
    class MockBackend(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                if state.get("unhealthy"):
                    raw = b'{"status":"down"}'
                    self.send_response(503)
                else:
                    raw = b'{"status":"ok"}'
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))

            with state["lock"]:
                state["hits"] += 1
                state["last_path"] = self.path
                state["last_body"] = body
                state["last_headers"] = {k.lower(): v for k, v in self.headers.items()}
                drop_once = state.get("drop_next", False)
                if drop_once:
                    state["drop_next"] = False
                barrier = state.get("barrier")
                hold_s = float(state.get("hold_s", 0.0))

            if drop_once:
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self.connection.close()
                return

            if barrier is not None:
                try:
                    barrier.wait(timeout=15.0)
                except threading.BrokenBarrierError:
                    pass
            elif hold_s > 0.0:
                time.sleep(hold_s)

            if self.path == "/v1/rdma/prefill_export":
                if state.get("fail_export"):
                    out = b'{"ok":false,"error":"injected export failure"}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                with state["lock"]:
                    state["export_hits"] = state.get("export_hits", 0) + 1
                    state["last_export_headers"] = {k.lower(): v for k, v in self.headers.items()}
                sid = self.headers.get("X-Basalt-Rdma-Session") or "0000000000000001"
                rpath = self.headers.get("X-Basalt-Rdma-Path") or f"shm:///dev/shm/{name}.bin"
                out = json.dumps({
                    "ok": True,
                    "slot": 0,
                    "pos": 1024,
                    "bytes": 67108864,
                    "crc64": "1122334455667788",
                    "sid": sid,
                    "prefill_ms": 12.5,
                    "export_ms": 4.2,
                    "path": rpath,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            if self.path == "/v1/rdma/import":
                if state.get("fail_import"):
                    out = b'{"ok":false,"error":"injected import failure"}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                with state["lock"]:
                    state["import_hits"] = state.get("import_hits", 0) + 1
                    state["last_import_body"] = body
                out = json.dumps({
                    "ok": True,
                    "slot": 7,
                    "pos": 1024,
                    "crc64": body.get("verified_crc64", "1122334455667788"),
                    "sid": body.get("session_id", ""),
                    "ms": 3.1,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return

            if body.get("stream"):
                use_chunked = state.get("stream_chunked", False)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if use_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive")
                else:
                    self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for i in range(4):
                        evt = f'data: {{"backend":"{name}","choices":[{{"delta":{{"content":"tok{i} "}}}}]}}\n\n'.encode()
                        if use_chunked:
                            self.wfile.write(f"{len(evt):x}\r\n".encode() + evt + b"\r\n")
                        else:
                            self.wfile.write(evt)
                        self.wfile.flush()
                        time.sleep(0.005)
                    done = b"data: [DONE]\n\n"
                    if use_chunked:
                        self.wfile.write(f"{len(done):x}\r\n".encode() + done + b"\r\n0\r\n\r\n")
                    else:
                        self.wfile.write(done)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            if self.path == "/v1/messages":
                out = json.dumps({
                    "id": f"msg-{name}",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", ""),
                    "content": [{"type": "text", "text": "ANTHROPIC_OK"}],
                    "echo_headers": {
                        "anthropic-version": self.headers.get("anthropic-version"),
                        "anthropic-beta": self.headers.get("anthropic-beta"),
                        "x-api-key": self.headers.get("x-api-key"),
                    },
                }).encode("utf-8")
            else:
                out = json.dumps({
                    "id": f"chat-{name}",
                    "object": "chat.completion",
                    "backend_name": name,
                    "seen_model": body.get("model", ""),
                    "seen_rdma_session": self.headers.get("X-Basalt-Rdma-Session") or "",
                    "has_loop_depth": "loop_depth" in body,
                    "has_best_of_n": "best_of_n" in body,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"OK:{name}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                }).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(out)

    return MockBackend


def _make_mock_rdma_daemon(name: str, state: dict, direct_shm_path: str, rdma_port: int):
    class MockRdmaDaemon(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                if state.get("unhealthy"):
                    out = b'{"ok":false}'
                    self.send_response(503)
                else:
                    out = json.dumps({
                        "ok": True,
                        "transport": "rdma",
                        "rdma_port": rdma_port,
                        "direct_shm_path": direct_shm_path,
                        "shm_dir": "/tmp/qwen4_rdma",
                    }).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/rdma/push":
                with state["lock"]:
                    state["push_hits"] = state.get("push_hits", 0) + 1
                    state["last_push_body"] = body
                if state.get("fail_push"):
                    out = b'{"checksum":"FAIL","error":"injected rdma error"}'
                    self.send_response(502)
                else:
                    out = json.dumps({
                        "checksum": "PASS",
                        "actual_crc64": "1122334455667788",
                        "shm_path": f"shm:///dev/shm/d_{name}.bin",
                        "latency_ms": 11.4,
                        "wall_ms": 12.1,
                    }).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    return MockRdmaDaemon


ROUTER_BIN = str(Path(__file__).resolve().parent / "qwen4_router_cpp")


class RouterCppTests(unittest.TestCase):
    def _start_router(self, backends: list[str], extra_args: list[str] | None = None):
        port = _free_port()
        cmd = [
            ROUTER_BIN,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--backends", ",".join(backends),
            "--max-per-backend", "64",
            "--workers", "4",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise RuntimeError(f"Router exited early: {out.decode()} {err.decode()}")
            try:
                st, _ = self._http(port, "GET", "/health")
                if st == 200:
                    return proc, port
            except Exception:
                time.sleep(0.05)
        proc.kill()
        raise RuntimeError("Router failed to start in 5s")

    def _stop_router(self, proc: subprocess.Popen):
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    def _http(self, port: int, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 15.0):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _http_with_hdrs(self, port: int, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 15.0):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def _spawn_mocks(self, n: int):
        srvs, states, urls = [], [], []
        for i in range(n):
            st = {"lock": threading.Lock(), "hits": 0}
            srv = _PoolServer(("127.0.0.1", 0), _make_mock_backend(f"mock-{i+1}", st))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            srvs.append(srv)
            states.append(st)
            urls.append(f"http://127.0.0.1:{port}")
        return srvs, states, urls

    def _close_mocks(self, srvs):
        for s in srvs:
            s.shutdown()
            s.server_close()

    def test_01_endpoints_ollama_strip_anthropic_and_orchestrator(self):
        srvs, states, urls = self._spawn_mocks(2)
        orch_srvs, orch_states, orch_urls = self._spawn_mocks(1)
        proc, rport = self._start_router(urls, ["--fallback-py-url", orch_urls[0]])
        try:
            st, raw = self._http(rport, "GET", "/v1/models?foo=bar")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(json.loads(raw)["data"]), 6)

            st, raw = self._http(rport, "GET", "/v1/cluster/status?foo=bar")
            self.assertEqual(st, 200)
            cs = json.loads(raw)
            self.assertEqual(cs["engine"], "cpp20-epoll")
            self.assertEqual(len(cs["backends"]), 2)

            # ollama: prefix stripping + loop_depth/best_of_n stripping on d=1
            payload = json.dumps({
                "model": "ollama:qwen4-35b-a3b",
                "loop_depth": 1,
                "best_of_n": 1,
                "messages": [{"role": "user", "content": "hello"}],
            }).encode()
            st, raw = self._http(rport, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            obj = json.loads(raw)
            self.assertEqual(obj["seen_model"], "Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")
            self.assertFalse(obj["has_loop_depth"])
            self.assertFalse(obj["has_best_of_n"])

            # Anthropic /v1/messages header passthrough
            anth_payload = json.dumps({
                "model": "qwen4-35b-a3b",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }).encode()
            st, raw = self._http(rport, "POST", "/v1/messages", anth_payload, {
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "tools-2024-04-04",
                "x-api-key": "test-key",
            })
            self.assertEqual(st, 200)
            aobj = json.loads(raw)
            self.assertEqual(aobj["content"][0]["text"], "ANTHROPIC_OK")
            self.assertEqual(aobj["echo_headers"]["anthropic-version"], "2023-06-01")
            self.assertEqual(aobj["echo_headers"]["anthropic-beta"], "tools-2024-04-04")
            self.assertEqual(aobj["echo_headers"]["x-api-key"], "test-key")

            # -loop / -max / -best3 / ollama:...-loop delegate to --fallback-py-url
            for alias in ("qwen4-35b-a3b-loop", "ollama:qwen4-35b-a3b-max", "qwen4-35b-a3b-best3"):
                p = json.dumps({"model": alias, "messages": [{"role": "user", "content": "x"}]}).encode()
                st, raw = self._http(rport, "POST", "/v1/chat/completions", p, {"Content-Type": "application/json"})
                self.assertEqual(st, 200)
            self.assertEqual(orch_states[0]["hits"], 3)
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs + orch_srvs)

    def test_02_blake2b_prefix_affinity_and_dream_pins(self):
        srvs, states, urls = self._spawn_mocks(4)
        with tempfile.TemporaryDirectory() as td:
            dream_dir = Path(td)
            proc, rport = self._start_router(urls, ["--dream-state-dir", str(dream_dir)])
            try:
                payload_obj = {
                    "model": "qwen4-35b-a3b",
                    "messages": [
                        {"role": "system", "content": "You are a systems engineer."},
                        {"role": "user", "content": "Explain RoCEv2 GID index 3."},
                    ],
                }
                prefix_key = "system:You are a systems engineer.|user:Explain RoCEv2 GID index 3."
                dig = hashlib.blake2b(prefix_key.encode("utf-8"), digest_size=8).digest()
                expected_idx = int.from_bytes(dig, "big") % 4
                expected_backend = f"worker-{expected_idx + 1}"

                payload = json.dumps(payload_obj).encode()
                seen = set()
                for _ in range(10):
                    st, hdrs, _ = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                    self.assertEqual(st, 200)
                    seen.add(hdrs.get("X-Qwen4-Backend"))
                self.assertEqual(seen, {expected_backend}, f"Expected exact BLAKE2b bucket {expected_backend}, got {seen}")

                # Hot-reload Dreaming Tier 2 prefix pin to another worker
                pin_idx = (expected_idx + 2) % 4
                (dream_dir / "drafter").mkdir(parents=True, exist_ok=True)
                (dream_dir / "drafter" / "router_hints.json").write_text(
                    json.dumps({"prefix_pins": {dig.hex(): pin_idx}}),
                    encoding="utf-8",
                )
                st, raw = self._http(rport, "POST", "/v1/dream/reload", b"{}", {"Content-Type": "application/json"})
                self.assertEqual(st, 200)
                self.assertTrue(json.loads(raw)["reloaded"])

                st, hdrs, _ = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                self.assertEqual(st, 200)
                self.assertEqual(hdrs.get("X-Qwen4-Backend"), f"worker-{pin_idx + 1}")
            finally:
                self._stop_router(proc)
                self._close_mocks(srvs)

    def test_03_inflight_spillover_ge2(self):
        srvs, states, urls = self._spawn_mocks(4)
        for st in states:
            st["hold_s"] = 0.25
        proc, rport = self._start_router(urls)
        try:
            payload = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hot-shared-system-prompt"}],
            }).encode()

            results = []
            lock = threading.Lock()

            def _req(delay: float):
                if delay:
                    time.sleep(delay)
                st, hdrs, _ = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                with lock:
                    results.append((st, hdrs.get("X-Qwen4-Backend")))

            threads = [
                threading.Thread(target=_req, args=(0.0,)),
                threading.Thread(target=_req, args=(0.03,)),
                threading.Thread(target=_req, args=(0.06,)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual([r[0] for r in results], [200, 200, 200])
            backends_hit = [r[1] for r in results]
            # First two share preferred worker; 3rd MUST spill over because preferred has inflight=2 vs idle=0
            self.assertGreaterEqual(len(set(backends_hit)), 2, f"Expected spillover across >=2 backends, got {backends_hit}")
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs)

    def test_04_256_stream_barrier_balances_64_per_backend(self):
        srvs, states, urls = self._spawn_mocks(4)
        barrier = threading.Barrier(256)
        for st in states:
            st["barrier"] = barrier
        proc, rport = self._start_router(urls)
        try:
            def _one(i: int):
                p = json.dumps({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "identical-worst-case-prefix"}],
                }).encode()
                st, hdrs, _ = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", p, {"Content-Type": "application/json"}, timeout=30.0)
                return st, hdrs.get("X-Qwen4-Backend")

            with ThreadPoolExecutor(max_workers=256) as ex:
                futs = [ex.submit(_one, i) for i in range(256)]
                res = [f.result() for f in as_completed(futs)]

            self.assertTrue(all(st == 200 for st, _ in res))
            counts = [st["hits"] for st in states]
            self.assertEqual(counts, [64, 64, 64, 64], f"Expected exact 64/64/64/64 balance, got {counts}")

            st, raw = self._http(rport, "GET", "/v1/cluster/status?fast=1")
            self.assertEqual(st, 200)
            self.assertTrue(all(b["inflight"] == 0 for b in json.loads(raw)["backends"]))
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs)

    def test_05_malformed_json_400_and_dead_backend_502(self):
        srvs, states, urls = self._spawn_mocks(1)
        proc, rport = self._start_router(urls)
        try:
            for raw_body, hdrs in [
                (b"{bad", {"Content-Type": "application/json"}),
                (b"[1, 2, 3]", {"Content-Type": "application/json"}),
                (b'{"model":"qwen4-35b-a3b","messages":[null]}', {"Content-Type": "application/json"}),
                (b"{}", {"Content-Type": "application/json", "Content-Length": "abc"}),
                (b"{}", {"Content-Type": "application/json", "Content-Length": "-5"}),
            ]:
                st, data = self._http(rport, "POST", "/v1/chat/completions", raw_body, hdrs)
                self.assertEqual(st, 400, f"Expected 400 for {raw_body!r} {hdrs!r}, got {st}")
                self.assertIn("error", json.loads(data))
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs)

        # Dead backend -> 502 with 0 leaked inflight
        dead_port = _free_port()
        proc2, rport2 = self._start_router([f"http://127.0.0.1:{dead_port}"])
        try:
            for is_stream in (False, True):
                p = json.dumps({"model": "qwen4-35b-a3b", "stream": is_stream, "messages": [{"role": "user", "content": "hi"}]}).encode()
                st, data = self._http(rport2, "POST", "/v1/chat/completions", p, {"Content-Type": "application/json"})
                self.assertEqual(st, 502)
                self.assertIn("error", json.loads(data))
            st, raw = self._http(rport2, "GET", "/v1/cluster/status?fast=1")
            self.assertEqual(json.loads(raw)["backends"][0]["inflight"], 0)
        finally:
            self._stop_router(proc2)

    def test_06_sse_disconnect_isolation_and_pooled_retry(self):
        srvs, states, urls = self._spawn_mocks(1)
        proc, rport = self._start_router(urls)
        try:
            # Verify both EOF-framed and chunked-framed SSE pass-through
            for chunked in (False, True):
                states[0]["stream_chunked"] = chunked
                p = json.dumps({"model": "qwen4-35b-a3b", "stream": True, "messages": [{"role": "user", "content": "stream"}]}).encode()
                st, data = self._http(rport, "POST", "/v1/chat/completions", p, {"Content-Type": "application/json"})
                self.assertEqual(st, 200)
                txt = data.decode("utf-8")
                self.assertIn("tok0 ", txt)
                self.assertIn("tok3 ", txt)
                self.assertIn("[DONE]", txt)

            # Abrupt client disconnect mid-SSE must not poison subsequent requests
            s = socket.create_connection(("127.0.0.1", rport), timeout=5)
            body_b = b'{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"abort"}]}'
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body_b)}\r\n\r\n".encode()
                + body_b
            )
            s.sendall(req_bytes)
            _ = s.recv(128)
            s.close()
            time.sleep(0.05)

            # Warm keep-alive pool then trigger upstream drop_next -> transparent 1x retry must succeed!
            p_ok = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "warm"}]}).encode()
            st, raw = self._http(rport, "POST", "/v1/chat/completions", p_ok, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "OK:mock-1")

            states[0]["drop_next"] = True
            st, raw = self._http(rport, "POST", "/v1/chat/completions", p_ok, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "OK:mock-1")

            st, raw = self._http(rport, "GET", "/v1/cluster/status?fast=1")
            cs = json.loads(raw)
            self.assertEqual(cs["backends"][0]["inflight"], 0)
            self.assertGreaterEqual(cs["stats"]["pool_retries"], 1)
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs)


    def _spawn_mock_rdmas(self, n: int):
        srvs, states, urls = [], [], []
        for i in range(n):
            st = {"lock": threading.Lock(), "push_hits": 0}
            srv = _PoolServer(("127.0.0.1", 0), _make_mock_rdma_daemon(f"rdma-{i}", st, f"/dev/shm/mock_{i}.bin", 18520 + i))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            srvs.append(srv)
            states.append(st)
            urls.append(f"http://127.0.0.1:{port}")
        return srvs, states, urls

    def _start_router_1p3d(self, prefill_urls: list[str], decode_urls: list[str], rdma_urls: list[str], threshold_chars: int = 1000, extra_args: list[str] | None = None):
        port = _free_port()
        cmd = [
            ROUTER_BIN,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--prefill-backends", ",".join(prefill_urls),
            "--decode-backends", ",".join(decode_urls),
            "--rdma-daemons", ",".join(rdma_urls),
            "--disagg-threshold-chars", str(threshold_chars),
            "--max-per-backend", "64",
            "--workers", "4",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise RuntimeError(f"1P3D Router exited early: {out.decode()} {err.decode()}")
            try:
                st, _ = self._http(port, "GET", "/health")
                if st == 200:
                    return proc, port
            except Exception:
                time.sleep(0.05)
        proc.kill()
        raise RuntimeError("1P3D Router failed to start in 5s")

    def test_07_1p3d_automatic_disagg_streaming_and_nonstreaming(self):
        p_srvs, p_states, p_urls = self._spawn_mocks(1)
        d_srvs, d_states, d_urls = self._spawn_mocks(3)
        r_srvs, r_states, r_urls = self._spawn_mock_rdmas(4)
        proc, rport = self._start_router_1p3d(p_urls, d_urls, r_urls, threshold_chars=1000)
        try:
            # 1) Short prompt (< 1000 chars) stays direct on D (0 P hits, 0 RDMA pushes)
            short_p = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "short hello"}],
            }).encode()
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", short_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertNotIn("X-Qwen4-Disagg", hdrs)
            self.assertEqual(p_states[0].get("export_hits", 0), 0)
            self.assertEqual(r_states[0]["push_hits"], 0)

            # 2) Heavy non-streaming prompt (>= 1000 chars) triggers full P -> RDMA -> D import -> D completion
            heavy_text = "A" * 2048
            heavy_p = json.dumps({
                "model": "qwen4-35b-a3b",
                "stream": False,
                "messages": [{"role": "user", "content": heavy_text}],
            }).encode()
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Qwen4-Disagg"), "1p3d")
            self.assertEqual(hdrs.get("X-Qwen4-Prefill-Backend"), "prefill-1")
            self.assertIn("X-Qwen4-Handoff-Ms", hdrs)
            obj = json.loads(raw)
            self.assertEqual(len(obj["seen_rdma_session"]), 16)
            self.assertEqual(p_states[0]["export_hits"], 1)
            self.assertEqual(r_states[0]["push_hits"], 1)
            self.assertEqual(sum(ds.get("import_hits", 0) for ds in d_states), 1)

            # 3) Heavy STREAMING (SSE) prompt with array content also disaggregates seamlessly!
            heavy_sse = json.dumps({
                "model": "qwen4-35b-a3b",
                "stream": True,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "B" * 1500}]}],
            }).encode()
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_sse, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Qwen4-Disagg"), "1p3d")
            txt = raw.decode("utf-8")
            self.assertIn("tok0 ", txt)
            self.assertIn("[DONE]", txt)
            self.assertEqual(p_states[0]["export_hits"], 2)
            self.assertEqual(r_states[0]["push_hits"], 2)
            self.assertEqual(sum(ds.get("import_hits", 0) for ds in d_states), 2)

            # 4) Non-blocking epoll proof: slow P prefill does NOT stall concurrent short decode streams!
            p_states[0]["hold_s"] = 0.30
            heavy_done = []
            short_times = []

            def _run_heavy():
                s0, h0, _ = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
                heavy_done.append((s0, h0.get("X-Qwen4-Disagg")))

            t_heavy = threading.Thread(target=_run_heavy)
            t_heavy.start()
            time.sleep(0.03)
            for _ in range(4):
                t0 = time.monotonic()
                ss, _ = self._http(rport, "POST", "/v1/chat/completions", short_p, {"Content-Type": "application/json"})
                short_times.append((ss, (time.monotonic() - t0) * 1000.0))
            t_heavy.join()
            self.assertEqual(heavy_done, [(200, "1p3d")])
            self.assertTrue(all(ss == 200 and ms < 120.0 for ss, ms in short_times), f"Short decode stalled: {short_times}")

            # 5) Cluster status reports disagg stats & 0 leaked inflight
            st, raw = self._http(rport, "GET", "/v1/cluster/status?fast=1")
            self.assertEqual(st, 200)
            cs = json.loads(raw)
            self.assertTrue(cs["disagg"]["enabled"])
            self.assertEqual(cs["disagg"]["threshold_chars"], 1000)
            self.assertEqual(cs["stats"]["disagg_requests"], 3)
            self.assertEqual(cs["stats"]["disagg_fallbacks"], 0)
            self.assertTrue(all(b["inflight"] == 0 for b in cs["backends"]))
            self.assertTrue(all(p["inflight"] == 0 for p in cs["disagg"]["prefill_backends"]))
        finally:
            self._stop_router(proc)
            self._close_mocks(p_srvs + d_srvs + r_srvs)

    def test_08_1p3d_graceful_fallback_and_disable_flag(self):
        p_srvs, p_states, p_urls = self._spawn_mocks(1)
        d_srvs, d_states, d_urls = self._spawn_mocks(2)
        r_srvs, r_states, r_urls = self._spawn_mock_rdmas(3)
        proc, rport = self._start_router_1p3d(p_urls, d_urls, r_urls, threshold_chars=500)
        try:
            heavy_p = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "X" * 1024}],
            }).encode()

            # 1) Prefill node export failure -> transparent fallback to D (HTTP 200, 0 errors!)
            p_states[0]["fail_export"] = True
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Qwen4-Disagg"), "fallback")
            self.assertEqual(json.loads(raw)["seen_rdma_session"], "")
            p_states[0]["fail_export"] = False

            # 2) RDMA daemon push failure -> transparent fallback to D (HTTP 200!)
            r_states[0]["fail_push"] = True
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Qwen4-Disagg"), "fallback")
            self.assertEqual(json.loads(raw)["seen_rdma_session"], "")
            r_states[0]["fail_push"] = False

            # 3) Decode node import failure -> transparent fallback to D (HTTP 200!)
            for ds in d_states:
                ds["fail_import"] = True
            st, hdrs, raw = self._http_with_hdrs(rport, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Qwen4-Disagg"), "fallback")

            st, raw = self._http(rport, "GET", "/v1/cluster/status?fast=1")
            cs = json.loads(raw)
            self.assertEqual(cs["stats"]["disagg_fallbacks"], 3)
            self.assertTrue(all(b["inflight"] == 0 for b in cs["backends"]))
            self.assertTrue(all(p["inflight"] == 0 for p in cs["disagg"]["prefill_backends"]))
        finally:
            self._stop_router(proc)

        # 4) --disagg-threshold-chars 0 disables disaggregation completely even with --prefill-backends
        p_states[0]["export_hits"] = 0
        proc2, rport2 = self._start_router_1p3d(p_urls, d_urls, r_urls, threshold_chars=0)
        try:
            heavy_p = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Z" * 4096}]}).encode()
            st, hdrs, _ = self._http_with_hdrs(rport2, "POST", "/v1/chat/completions", heavy_p, {"Content-Type": "application/json"})
            self.assertEqual(st, 200)
            self.assertNotIn("X-Qwen4-Disagg", hdrs)
            self.assertEqual(p_states[0]["export_hits"], 0)
        finally:
            self._stop_router(proc2)
            self._close_mocks(p_srvs + d_srvs + r_srvs)

    def test_09_adversarial_validation_dos_guards(self):
        srvs, states, urls = self._spawn_mocks(1)
        proc, rport = self._start_router(urls)
        try:
            bad_cases = [
                ("/v1/chat/completions", b""),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b"}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[]}'),
                ("/v1/messages", b'{"model":"qwen4-35b-a3b"}'),
                ("/v1/messages", b'{"model":"qwen4-35b-a3b","messages":[]}'),
                ("/v1/completions", b'{"model":"qwen4-35b-a3b"}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":-1}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":0}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":999999999}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":"ten"}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"temperature":999}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"temperature":-0.1}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"temperature":1e300}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"\xff\xfe\x80"}]}'),
                ("/v1/chat/completions", b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"\\uD800"}]}'),
            ]
            for path, body in bad_cases:
                st, raw = self._http(rport, "POST", path, body, {"Content-Type": "application/json"})
                self.assertEqual(st, 400, f"Expected 400 for {path} {body!r}, got {st}: {raw!r}")
                self.assertIn("error", json.loads(raw))
            # Zero backend hits — every malformed/DoS payload was rejected at the C++ router edge!
            self.assertEqual(states[0]["hits"], 0)

            # Valid surrogate pair & boundary values (temp=2.0, max_tokens=1) MUST still pass!
            ok_pair = b'{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"emoji \\uD83D\\uDE00"}],"max_tokens":1,"temperature":2.0}'
            st, raw = self._http(rport, "POST", "/v1/chat/completions", ok_pair, {"Content-Type": "application/json"})
            self.assertEqual(st, 200, f"Valid surrogate pair failed: {st} {raw!r}")
            self.assertEqual(states[0]["hits"], 1)
        finally:
            self._stop_router(proc)
            self._close_mocks(srvs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=ROUTER_BIN)
    args, rest = ap.parse_known_args()
    ROUTER_BIN = args.binary
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
