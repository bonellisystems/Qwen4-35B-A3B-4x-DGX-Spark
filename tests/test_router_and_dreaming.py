#!/usr/bin/env python3
"""Property & unit tests for Qwen4-35B-A3B DGX Spark router, opt-in looping (-loop / -max), and dreaming tiers."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "dreaming"))

import qwen4_router as R  # noqa: E402
from tier1_memory import run_tier1  # noqa: E402
from tier2_drafter import run_tier2  # noqa: E402
from tier3_lora import parse_51check_summary, run_tier3  # noqa: E402


class TestRouterInvariants(unittest.TestCase):
    def test_prefix_hash_determinism_and_affinity(self):
        router = R.SparkClusterRouter(["http://s1:8091", "http://s2:8091", "http://s3:8091", "http://s4:8091"])
        payload = {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "You are a systems engineer."},
                {"role": "user", "content": "Explain RoCEv2 GID index 3."},
            ],
        }
        key = R.extract_prefix_key(payload)
        chosen = []
        for _ in range(10):
            b = router.select_backend(key)
            chosen.append(b.name)
            router.release_backend(b, True, 50.0)
        self.assertEqual(len(set(chosen)), 1, "Same KV prefix must deterministically hit the same Spark when idle")

    def test_load_spillover_and_failover(self):
        router = R.SparkClusterRouter(["http://s1:8091", "http://s2:8091", "http://s3:8091", "http://s4:8091"])
        router.backends[0].healthy = False
        for i in range(40):
            b = router.select_backend(f"prompt-{i}")
            self.assertNotEqual(b.name, "spark1")
            router.release_backend(b, True, 10.0)

        router.backends[0].healthy = True
        key = "hot-shared-system-prompt"
        b1 = router.select_backend(key)
        b2 = router.select_backend(key)
        b3 = router.select_backend(key)
        self.assertEqual(b1.name, b2.name)
        self.assertNotEqual(b3.name, b1.name, "Third simultaneous request on one Spark should spill to an idle Spark")
        for b in (b1, b2, b3):
            router.release_backend(b, True, 10.0)

    def test_256_concurrent_dp4_lanes_balance_at_64_per_spark(self):
        for n_sparks, total in ((1, 64), (2, 128), (4, 256)):
            r = R.SparkClusterRouter([f"http://s{i+1}:8091" for i in range(n_sparks)])
            picked = [r.select_backend(f"voxel-race lane {lane}") for lane in range(1, total + 1)]
            self.assertEqual([b.inflight for b in r.backends], [64] * n_sparks)
            for b in picked:
                r.release_backend(b, True, 10.0)
            # Even worst-case identical prefix key must cap cleanly at 64 per Spark
            same_picked = [r.select_backend("same-prefix") for _ in range(total)]
            self.assertEqual([b.inflight for b in r.backends], [64] * n_sparks)
            for b in same_picked:
                r.release_backend(b, True, 10.0)

    def test_loop_depth_and_max_iq_opt_in_invariants(self):
        # Default alias MUST be d=1 (zero overhead)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b"}, {}), 1)
        self.assertFalse(R.is_max_iq_requested({"model": "qwen4-35b-a3b"}, {}))
        # Opt-in -loop and -max aliases, body field, or HTTP header
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b-loop"}, {}), 2)
        self.assertFalse(R.is_max_iq_requested({"model": "qwen4-35b-a3b-loop"}, {}))
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b-max"}, {}), 2)
        self.assertTrue(R.is_max_iq_requested({"model": "qwen4-35b-a3b-max"}, {}))
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b", "loop_depth": 2}, {}), 2)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b"}, {"X-Qwen4-Loop-Depth": "2"}), 2)
        # Bounds clamped cleanly
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b", "loop_depth": 99}, {}), 3)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b", "loop_depth": 0}, {}), 1)

    def test_d1_normalization_strips_router_only_fields(self):
        body = {
            "model": "qwen4-35b-a3b-loop",
            "loop_depth": 2,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
        }
        clean = R._normalize_backend_body(body)
        self.assertNotIn("loop_depth", clean)
        self.assertEqual(clean["model"], R.BACKEND_MODEL_NAME)
        self.assertEqual(clean["temperature"], 0.0)

    def test_loop_vs_max_pass1_and_pass2_budgets(self):
        base_msg = [{"role": "user", "content": "Compute phi(360)."}]
        # Fast -loop preserves caller thinking=False and keeps lean budget
        loop_req = {
            "model": "qwen4-35b-a3b-loop",
            "messages": base_msg,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        p1_loop = R._build_pass1_body(loop_req)
        p2_loop = R._build_pass2_body(loop_req, "96", "")
        self.assertFalse(p1_loop["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(p2_loop["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p2_loop["max_tokens"], 512)

        # Max-IQ -max forces Pass 1 (medium, 1536 budget) + Pass 2 (high, 2048 budget / >=4096 cap)
        max_req = {
            "model": "qwen4-35b-a3b-max",
            "messages": base_msg,
            "max_tokens": 512,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        p1_max = R._build_pass1_body(max_req)
        p2_max = R._build_pass2_body(max_req, "96", "")
        self.assertTrue(p1_max["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p1_max["reasoning_effort"], "medium")
        self.assertGreaterEqual(p1_max["max_tokens"], 3072)
        self.assertEqual(p1_max["reasoning_budget_tokens"], 1536)
        self.assertTrue(p2_max["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p2_max["reasoning_effort"], "high")
        self.assertGreaterEqual(p2_max["max_tokens"], 4096)
        self.assertEqual(p2_max["reasoning_budget_tokens"], 2048)

        # Fast -loop enables bounded medium-effort thinking (768 tok) on Pass 2 for code OR math derivations
        p2_code = R._build_pass2_body(loop_req, "```python\ndef f(): return 1\n```", "")
        self.assertTrue(p2_code["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p2_code["reasoning_effort"], "medium")
        self.assertEqual(p2_code["reasoning_budget_tokens"], 768)

        math_loop_req = {**loop_req, "max_tokens": 512}
        p2_math = R._build_pass2_body(math_loop_req, "The expected value is E = 6.", "")
        self.assertTrue(p2_math["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p2_math["reasoning_effort"], "medium")
        self.assertEqual(p2_math["reasoning_budget_tokens"], 768)

    def test_pass2_truncation_guard_preserves_clean_pass1(self):
        router = R.SparkClusterRouter(["http://s1:8091"])
        backend = router.backends[0]
        p1_resp = {
            "choices": [{"message": {"content": "```python\ndef ok(): return 1\n```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 40},
        }
        p2_truncated = {
            "choices": [{"message": {"content": "```python\ndef ok():\n    return"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 1024},
        }
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(p1_resp).encode(), {}),
                (200, json.dumps(p2_truncated).encode(), {}),
            ],
        ):
            code, out = R.run_recurrent_loop(
                router,
                backend,
                {"model": "qwen4-35b-a3b-max", "messages": [{"role": "user", "content": "Write ok()"}]},
                2,
            )
        self.assertEqual(code, 200)
        self.assertEqual(out["choices"][0]["message"]["content"], p1_resp["choices"][0]["message"]["content"])
        self.assertFalse(out["qwen4_loop"]["revised"])

    def test_pass2_tool_call_with_empty_content_is_accepted(self):
        router = R.SparkClusterRouter(["http://s1:8091"])
        backend = router.backends[0]
        p1_resp = {
            "choices": [{"message": {"content": "Could you clarify the location first?"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 12},
        }
        tc = [{"id": "call_1", "type": "function", "function": {"name": "book_meeting", "arguments": "{\"title\":\"Sync\"}"}}]
        p2_tool = {
            "choices": [{"message": {"content": "", "tool_calls": tc}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        }
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(p1_resp).encode(), {}),
                (200, json.dumps(p2_tool).encode(), {}),
            ],
        ):
            code, out = R.run_recurrent_loop(
                router,
                backend,
                {"model": "qwen4-35b-a3b-loop", "messages": [{"role": "user", "content": "Book Sync"}]},
                2,
            )
        self.assertEqual(code, 200)
        self.assertEqual(out["choices"][0]["message"]["tool_calls"], tc)
        self.assertTrue(out["qwen4_loop"]["revised"])

    def test_static_python_ast_lint_and_repair(self):
        # Missing OrderedDict import is caught statically (zero exec)
        bad = "```python\nclass C:\n    def __init__(self):\n        self.d = OrderedDict()\n```"
        issues = R._lint_python_blocks(bad)
        self.assertTrue(any("OrderedDict" in s for s in issues), issues)

        # SyntaxError is caught statically
        syn = "```python\ndef f(x):\n    return x +\n```"
        self.assertTrue(any("SyntaxError" in s for s in R._lint_python_blocks(syn)))

        # Disjoint constant-dict lookup inside `if c in ...:` is caught statically (guaranteed KeyError)
        disjoint = (
            "```python\n"
            "def f(c):\n"
            "    if c in ')]}':\n"
            "        expected = {'(': ')', '[': ']', '{': '}'}\n"
            "        return expected[c]\n"
            "```"
        )
        self.assertTrue(any("KeyError" in s for s in R._lint_python_blocks(disjoint)))

        # Clean Python with forward refs, comprehensions, walrus, and future annotations has 0 false positives
        good = (
            "```python\n"
            "from __future__ import annotations\n"
            "from collections import OrderedDict\n"
            "class Node:\n"
            "    def __init__(self, v: int, nxt: Node | None = None):\n"
            "        self.v, self.nxt = v, nxt\n"
            "def f(xs: list[int]) -> list[int]:\n"
            "    d = OrderedDict((x, helper(x)) for x in xs if (y := x + 1) > 0)\n"
            "    return list(d.values())\n"
            "def helper(z: int) -> int:\n"
            "    return z * 2\n"
            "```"
        )
        self.assertEqual(R._lint_python_blocks(good), [])

        # Pass 2 missing import triggers one bounded Pass 3 AST repair and succeeds
        router = R.SparkClusterRouter(["http://s1:8091"])
        backend = router.backends[0]
        p1 = {"choices": [{"message": {"content": bad}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 30}}
        p2 = {"choices": [{"message": {"content": bad}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 35}}
        fixed = "```python\nfrom collections import OrderedDict\nclass C:\n    def __init__(self):\n        self.d = OrderedDict()\n```"
        p3 = {"choices": [{"message": {"content": fixed}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 110, "completion_tokens": 40}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(p1).encode(), {}),
                (200, json.dumps(p2).encode(), {}),
                (200, json.dumps(p3).encode(), {}),
            ],
        ):
            code, out = R.run_recurrent_loop(
                router,
                backend,
                {"model": "qwen4-35b-a3b-max", "messages": [{"role": "user", "content": "Write class C"}]},
                2,
            )
        self.assertEqual(code, 200)
        self.assertTrue(out["qwen4_loop"]["ast_repaired"])
        self.assertEqual(out["qwen4_loop"]["passes_executed"], 3)
        self.assertEqual(out["choices"][0]["message"]["content"], fixed)
        self.assertEqual(out["usage"]["completion_tokens"], 30 + 35 + 40)

    def test_auto_routing_and_neural_loop_and_best_of_n(self):
        # Task-adaptive auto routing: tools default to low/temp=0.0; hard prompts pick T=3 if present else xhigh
        router_t3 = R.SparkClusterRouter(
            ["http://s1:8091", "http://s2:8091", "http://s3:8091"],
            loop_t3_backends=["http://s1:8093"],
        )
        tool_req = {
            "model": "qwen4-35b-a3b-auto",
            "messages": [{"role": "user", "content": "Get weather in Tokyo"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        }
        mod_t, pool_t, tag_t = R.apply_auto_routing(tool_req, router_t3)
        self.assertEqual(tag_t, "auto_tools_low")
        self.assertIsNone(pool_t)
        self.assertEqual(mod_t["reasoning_effort"], "low")
        self.assertEqual(mod_t["temperature"], 0.0)

        hard_req = {
            "model": "qwen4-35b-a3b-auto",
            "messages": [{"role": "user", "content": "Solve this AIME Olympiad problem and write \\boxed{answer}."}],
        }
        _, pool_h, tag_h = R.apply_auto_routing(hard_req, router_t3)
        self.assertEqual(tag_h, "auto_hard_t3")
        self.assertEqual(pool_h, router_t3.loop_t3_backends)

        router_d1 = R.SparkClusterRouter(["http://s1:8091"])
        mod_h2, pool_h2, tag_h2 = R.apply_auto_routing(hard_req, router_d1)
        self.assertEqual(tag_h2, "auto_hard_xhigh")
        self.assertIsNone(pool_h2)
        self.assertEqual(mod_h2["reasoning_effort"], "xhigh")

        # Canonical short answer extraction & Best-of-3 majority vote short-circuit (unified boxed + ANSWER:)
        self.assertEqual(R.extract_canonical_short_answer("Therefore the answer is \\boxed{042}."), "num:42")
        self.assertEqual(R.extract_canonical_short_answer("Thus \\boxed{C}."), "mcq:C")
        self.assertEqual(R.extract_canonical_short_answer("Reasoning...\nANSWER: C"), "mcq:C")
        self.assertEqual(R.extract_canonical_short_answer("Steps...\nANSWER: 042"), "num:42")
        self.assertEqual(R.extract_canonical_short_answer("Steps...\n**Final Answer:** $42$."), "num:42")
        self.assertEqual(R.extract_canonical_short_answer("Result: \\boxed{\\frac{3}{4}}"), "boxed:\\frac{3}{4}")
        self.assertEqual(R.requested_best_of_n({"model": "qwen4-35b-a3b-best3"}, None), 3)
        self.assertEqual(R.requested_neural_loop_tier({"model": "qwen4-35b-a3b-loop-t3"}, None), 3)

        # Verify thinking best3 avoids temp=0.0 (uses 0.45/0.65/0.85) and matches boxed + ANSWER: consensus
        c1 = {"choices": [{"message": {"content": "Thus \\boxed{391}"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 100}}
        c2 = {"choices": [{"message": {"content": "Oops \\boxed{390}"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 110}}
        c3 = {"choices": [{"message": {"content": "Verified.\nANSWER: 391"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 120}}
        seen_temps_think = []

        def _fake_think(url, body, timeout=None):
            seen_temps_think.append(body.get("temperature"))
            idx = len(seen_temps_think) - 1
            return 200, json.dumps([c1, c2, c3][idx]).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_think):
            code, out = R.run_best_of_n_consensus(
                router_t3,
                {"model": "qwen4-35b-a3b-best3", "reasoning_effort": "xhigh", "temperature": 0.0,
                 "messages": [{"role": "user", "content": "17*23?"}]},
                3,
                "user:17*23?",
            )
        self.assertEqual(code, 200)
        self.assertEqual(sorted(seen_temps_think), [0.45, 0.65, 0.85])
        self.assertEqual(out["qwen4_best_of_n"]["mode"], "majority_vote")
        self.assertEqual(out["qwen4_best_of_n"]["consensus"], "num:391")
        self.assertIn("391", out["choices"][0]["message"]["content"])
        self.assertEqual(out["usage"]["completion_tokens"], 330)
        # All backends released back to inflight=0
        self.assertTrue(all(b.inflight == 0 for b in router_t3.backends))

        # Verify non-thinking best3 keeps greedy 0.0 anchor (0.0/0.4/0.7)
        seen_temps_nothink = []

        def _fake_nothink(url, body, timeout=None):
            seen_temps_nothink.append(body.get("temperature"))
            return 200, json.dumps({"choices": [{"message": {"content": "ANSWER: B"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_nothink):
            code2, out2 = R.run_best_of_n_consensus(
                router_t3,
                {"model": "qwen4-35b-a3b-best3", "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "user", "content": "Pick B"}]},
                3,
                "user:Pick B",
            )
        self.assertEqual(code2, 200)
        self.assertEqual(sorted(seen_temps_nothink), [0.0, 0.4, 0.7])
        self.assertEqual(out2["qwen4_best_of_n"]["consensus"], "mcq:B")


class TestDreamingInvariants(unittest.TestCase):
    def _make_cfg(self, tmp: Path) -> dict:
        return {
            "general": {"tier": 2, "tier3_opt_in": False},
            "cluster": {"router_url": "http://127.0.0.1:1", "model_alias": "qwen4-35b-a3b", "num_sparks": 2},
            "paths": {
                "state_dir": str(tmp / "state"),
                "traces_dir": str(tmp / "state/traces"),
                "memory_dir": str(tmp / "state/memory"),
                "reports_dir": str(tmp / "state/reports"),
                "adapters_dir": str(tmp / "state/adapters"),
            },
            "tier1": {"prewarm_kv_cache": False, "max_prewarm_prefixes": 4},
            "tier2": {"run_canary": False, "min_canary_tok_s": 80.0},
            "tier3": {"min_51check_score": 51},
        }

    def test_tier1_and_tier2_consolidation_and_hot_reload(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            tdir = Path(cfg["paths"]["traces_dir"])
            tdir.mkdir(parents=True)
            traces = [
                {"ts": 1, "mode": "d1", "prefix_hash": "aaa111", "prefix_preview": "sys:code", "prompt_tokens": 500},
                {"ts": 2, "mode": "d1", "prefix_hash": "aaa111", "prefix_preview": "sys:code", "prompt_tokens": 600},
                {"ts": 3, "mode": "loop_d2", "prefix_hash": "bbb222", "prefix_preview": "sys:math", "prompt_tokens": 400, "revised": True},
            ]
            (tdir / "traces_2026-12-06.jsonl").write_text("\n".join(json.dumps(x) for x in traces) + "\n", encoding="utf-8")

            r1 = run_tier1(cfg, dry_run=False)
            self.assertEqual(r1["status"], "ok")
            self.assertEqual(r1["downtime_s"], 0.0)
            self.assertEqual(r1["traces_scanned"], 3)
            self.assertEqual(r1["unique_prefixes"], 2)
            self.assertEqual(r1["d2_revisions_logged"], 1)

            r2 = run_tier2(cfg, dry_run=False)
            self.assertEqual(r2["status"], "ok")
            self.assertEqual(r2["downtime_s"], 0.0)
            self.assertTrue(r2["promoted"])
            self.assertEqual(r2["prefix_pins"], 2)

            router = R.SparkClusterRouter(["http://s1:8091", "http://s2:8091"], dream_state_dir=Path(cfg["paths"]["state_dir"]))
            self.assertEqual(len(router.prefix_pins), 2)

    def test_tier3_opt_in_and_51check_schema_parsers(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._make_cfg(Path(td))
            r3 = run_tier3(cfg, accept_downtime=False, dry_run=False)
            self.assertEqual(r3["status"], "skipped_opt_in_required")
            self.assertFalse(r3["promoted"])
            r3_dry = run_tier3(cfg, accept_downtime=True, dry_run=True)
            self.assertEqual(r3_dry["status"], "dry_run_ok")
            self.assertFalse(r3_dry["promoted"])

        # Real bench_baseline.py schema
        p, t, tools_ok, vis_ok, ndl_ok = parse_51check_summary({
            "summary": {
                "intel_passed": 51,
                "intel_total": 51,
                "by_suite": {"tools": "6/6", "vision": "1/1", "multi_needle": "6/6"},
            }
        })
        self.assertEqual((p, t, tools_ok, vis_ok, ndl_ok), (51, 51, True, True, True))

        # Generic by_category schema
        p2, t2, tools_ok2, vis_ok2, ndl_ok2 = parse_51check_summary({
            "summary": {
                "passed": 49,
                "total": 51,
                "by_category": {
                    "tools": {"passed": 6, "total": 6},
                    "vision": {"passed": 1, "total": 1},
                    "multi_needle": {"passed": 5, "total": 6},
                },
            }
        })
        self.assertEqual((p2, t2, tools_ok2, vis_ok2, ndl_ok2), (49, 51, True, True, False))


class _DaemonServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256


class _MockRouterBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mode = "normal"  # normal | non_json_502 | drop_next
    req_count = 0
    lock = threading.Lock()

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
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        with self.lock:
            _MockRouterBackend.req_count += 1
            n = _MockRouterBackend.req_count
        clen = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        body = json.loads(raw.decode("utf-8"))

        if self.mode == "non_json_502":
            msg = b"<html>502 Bad Gateway</html>"
            self.send_response(502)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return

        if self.mode == "drop_next":
            _MockRouterBackend.mode = "normal"
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.connection.close()
            return

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(4):
                    chunk = f'data: {{"choices":[{{"delta":{{"content":"tok{i} "}}}}]}}\n\n'.encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        out = json.dumps({
            "id": f"mock-{n}",
            "object": "chat.completion",
            "model": body.get("model", "backend"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ANSWER: 42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        if n % 11 == 0:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(out)


class TestRouterHttpDefensiveAndConcurrency(unittest.TestCase):
    def _http(self, port: int, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _start_stack(self):
        _MockRouterBackend.mode = "normal"
        _MockRouterBackend.req_count = 0
        b_srv = _DaemonServer(("127.0.0.1", 0), _MockRouterBackend)
        b_port = b_srv.server_address[1]
        threading.Thread(target=b_srv.serve_forever, daemon=True).start()
        router = R.SparkClusterRouter(
            backends=[f"http://127.0.0.1:{b_port}"],
            trace_dir=None,
            dream_state_dir=None,
            loop_t3_backends=[f"http://127.0.0.1:{b_port}"],
        )
        router.check_health_all()
        r_srv = _DaemonServer(("127.0.0.1", 0), R.make_handler(router))
        r_port = r_srv.server_address[1]
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        return b_srv, b_port, r_srv, r_port, router

    def test_query_params_and_ollama_prefix_routing(self):
        b_srv, _, r_srv, r_port, router = self._start_stack()
        try:
            st_m, raw_m = self._http(r_port, "GET", "/v1/models?foo=bar")
            self.assertEqual(st_m, 200)
            self.assertGreaterEqual(len(json.loads(raw_m)["data"]), 6)

            st_cs, raw_cs = self._http(r_port, "GET", "/v1/cluster/status?foo=bar")
            self.assertEqual(st_cs, 200)
            self.assertEqual(json.loads(raw_cs)["model"], R.BASE_MODEL_NAME)

            for model_name, expected_passes in [
                ("ollama:qwen4-35b-a3b", 1),
                ("ollama:qwen4-35b-a3b-auto", 1),
                ("ollama:qwen4-35b-a3b-loop", 2),
                ("ollama:qwen4-35b-a3b-max", 2),
                ("ollama:qwen4-35b-a3b-loop-t3", 1),
            ]:
                payload = json.dumps({
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Prove that 2+2=4"}],
                }).encode("utf-8")
                st, data = self._http(r_port, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                self.assertEqual(st, 200, model_name)
                obj = json.loads(data)
                self.assertEqual(obj.get("qwen4_loop", {}).get("passes_executed", 1), expected_passes, model_name)
            self.assertEqual(router.backends[0].inflight, 0)
        finally:
            r_srv.shutdown()
            r_srv.server_close()
            b_srv.shutdown()
            b_srv.server_close()

    def test_malformed_inputs_and_non_json_502_return_clean_errors(self):
        self.assertEqual(R.extract_prefix_key({"messages": [None, {"role": "user", "content": "hi"}]}), "user:hi")

        b_srv, _, r_srv, r_port, router = self._start_stack()
        try:
            for raw_body, hdrs in [
                (b"{bad", {"Content-Type": "application/json"}),
                (b"[1, 2, 3]", {"Content-Type": "application/json"}),
                (b'{"model":"qwen4-35b-a3b-auto","messages":[null]}', {"Content-Type": "application/json"}),
                (b"{}", {"Content-Type": "application/json", "Content-Length": "abc"}),
                (b"{}", {"Content-Type": "application/json", "Content-Length": "-5"}),
            ]:
                st, data = self._http(r_port, "POST", "/v1/chat/completions", raw_body, hdrs)
                self.assertEqual(st, 400)
                self.assertIn("error", json.loads(data))

            _MockRouterBackend.mode = "non_json_502"
            for is_stream in (False, True):
                payload = json.dumps({
                    "model": "qwen4-35b-a3b-loop",
                    "stream": is_stream,
                    "messages": [{"role": "user", "content": "hi"}],
                }).encode("utf-8")
                st, data = self._http(r_port, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                self.assertEqual(st, 502)
                self.assertIn("error", json.loads(data))
            self.assertEqual(router.backends[0].inflight, 0)
        finally:
            _MockRouterBackend.mode = "normal"
            r_srv.shutdown()
            r_srv.server_close()
            b_srv.shutdown()
            b_srv.server_close()

    def test_dead_backend_returns_502_without_leaking_inflight(self):
        # Bind and immediately close an ephemeral port so connections are reliably refused
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
        sock.close()

        router = R.SparkClusterRouter(backends=[f"http://127.0.0.1:{dead_port}"], trace_dir=None, dream_state_dir=None)
        r_srv = _DaemonServer(("127.0.0.1", 0), R.make_handler(router))
        r_port = r_srv.server_address[1]
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        try:
            for model_name in ("qwen4-35b-a3b", "qwen4-35b-a3b-loop"):
                for is_stream in (False, True):
                    payload = json.dumps({
                        "model": model_name,
                        "stream": is_stream,
                        "messages": [{"role": "user", "content": "hi"}],
                    }).encode("utf-8")
                    st, data = self._http(r_port, "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                    self.assertEqual(st, 502)
                    self.assertIn("error", json.loads(data))
            self.assertEqual(router.backends[0].inflight, 0)
        finally:
            r_srv.shutdown()
            r_srv.server_close()

    def test_keepalive_pool_disconnect_isolation_retry_and_concurrency(self):
        b_srv, _, r_srv, r_port, router = self._start_stack()
        self.assertTrue(R.make_handler(router).disable_nagle_algorithm)
        try:
            # Abrupt client disconnect mid-SSE stream must not leak bytes to subsequent requests
            s = socket.create_connection(("127.0.0.1", r_port), timeout=5)
            body_b = b'{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"a"}]}'
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body_b)}\r\n\r\n".encode("utf-8")
                + body_b
            )
            s.sendall(req_bytes)
            _ = s.recv(128)
            s.close()
            time.sleep(0.03)

            for _ in range(5):
                st, data = self._http(
                    r_port,
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "ANSWER: 42")

            # 64-thread concurrency stress against keep-alive pool
            def _one(i: int) -> bool:
                st, d = self._http(
                    r_port,
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"q{i}"}]}).encode("utf-8"),
                    {"Content-Type": "application/json"},
                )
                return st == 200 and json.loads(d)["choices"][0]["message"]["content"] == "ANSWER: 42"

            self.assertTrue(_one(-1))
            with ThreadPoolExecutor(max_workers=64) as ex:
                futs = [ex.submit(_one, i) for i in range(192)]
                self.assertTrue(all(f.result() for f in as_completed(futs)))

            # Pooled keep-alive retry when upstream closes an idle pooled socket:
            # first ensure at least one reusable connection is in the pool, then drop the next request once
            st_w, _ = self._http(
                r_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "warm_pool"}]}).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            self.assertEqual(st_w, 200)
            _MockRouterBackend.mode = "drop_next"
            st_r, _ = self._http(
                r_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "retry_pooled"}]}).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            self.assertEqual(st_r, 200)
            self.assertEqual(router.backends[0].inflight, 0)
        finally:
            _MockRouterBackend.mode = "normal"
            r_srv.shutdown()
            r_srv.server_close()
            b_srv.shutdown()
            b_srv.server_close()


if __name__ == "__main__":
    unittest.main()
