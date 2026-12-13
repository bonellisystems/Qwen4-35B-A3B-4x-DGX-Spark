#!/usr/bin/env python3
"""Unit & property tests for SIM (arXiv:2611.18856), Dreaming SIM hook, and lossless opt-in context compaction."""
from __future__ import annotations

import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "dreaming"))
sys.path.insert(0, str(ROOT / "scripts"))

import context_compaction as CC  # noqa: E402
import qwen4_dream as D  # noqa: E402
import qwen4_router as R  # noqa: E402
import vulcan_proxy as VP  # noqa: E402
from sim.sim_memory import DEFAULT_MEMORY_PATH, SIMMemory, SIMRecord, audit_opsec  # noqa: E402


def _make_agent_transcript(
    n_turns: int,
    *,
    tool_output_lines: int = 80,
    reasoning_chars: int = 4000,
    include_errors: bool = False,
) -> list[dict]:
    """Build a realistic multi-turn tool-calling agent conversation."""
    msgs: list[dict] = [
        {"role": "system", "content": "SYSTEM_PROMPT_INVARIANT: You are a precision software engineer."},
        {"role": "user", "content": "USER_TASK_INVARIANT: Fix binary parity in target_engine.py without regressions."},
    ]
    for i in range(n_turns):
        tc_id = f"call_turn_{i:04d}"
        msgs.append({
            "role": "assistant",
            "content": f"Step {i} note." if i % 10 == 0 else "",
            "reasoning_content": f"Thinking turn {i}: " + ("r" * reasoning_chars),
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "run_command", "arguments": json.dumps({"cmd": f"pytest -k test_{i}"})},
                }
            ],
        })
        lines = [f"turn={i} line={k:03d} file=src/engine_{i}.py payload={'x' * 30}" for k in range(tool_output_lines)]
        if include_errors and i % 3 == 0:
            lines[tool_output_lines // 2] = f"AssertionError: mismatch in src/engine_{i}.py at case {i}"
        body = {
            "stdout": "\n".join(lines),
            "stderr": f"Traceback (most recent call last):\nValueError: bad state {i}" if (include_errors and i % 5 == 0) else "",
            "exit_code": 1 if (include_errors and i % 5 == 0) else 0,
        }
        msgs.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "name": "run_command",
            "content": repr(body),
        })
    return msgs


class TestSIMMemory(unittest.TestCase):
    def test_seeded_memory_passes_schema_and_opsec_invariants(self):
        mem = SIMMemory(DEFAULT_MEMORY_PATH)
        inv = mem.verify_invariants(check_opsec=True)
        self.assertTrue(inv["ok"], f"SIM invariants failed: {inv['issues']}")
        self.assertGreaterEqual(inv["total_records"], 15)

        summary = mem.summarize()
        self.assertGreater(summary["verdicts"]["retained"], 0)
        self.assertGreater(summary["verdicts"]["revised"], 0)
        self.assertGreater(summary["verdicts"]["discarded"], 0)
        self.assertIn("agent_harness_context", summary["problem_clusters"])
        self.assertIn("blackwell_tma_correctness", summary["problem_clusters"])

    def test_append_validation_and_opsec_guard(self):
        with tempfile.TemporaryDirectory() as td:
            mem = SIMMemory(Path(td) / "memory.jsonl")
            good = SIMRecord(
                id="sim-test-001",
                problem_cluster="test_cluster",
                context={"model": "Qwen4-35B-A3B", "quant": "NVFP4", "engine_sha": "6ce794ec", "benchmark": "51-check"},
                hypothesis="Testing hypothesis",
                patch_summary="Clean patch summary",
                predicted_outcome="51/51",
                observed_outcome="51/51",
                verdict="retained",
                regression_guard="Always run 51-check",
            )
            mem.append(good)
            self.assertEqual(len(mem.load_all()), 1)

            # Duplicate ID rejected
            with self.assertRaises(ValueError):
                mem.append(good)

            # Invalid verdict rejected
            bad_verdict = SIMRecord.from_dict({**good.to_dict(), "id": "sim-test-002", "verdict": "maybe"})
            with self.assertRaises(ValueError):
                mem.append(bad_verdict)

            # Private IP and unix user home path rejected by OpSec guard
            synthetic_leak = "Connected to " + "10." + "0.0.42 and read " + "/home/" + "exampleuser/secret.txt"
            bad_ip = SIMRecord.from_dict({
                **good.to_dict(),
                "id": "sim-test-003",
                "patch_summary": synthetic_leak,
            })
            self.assertTrue(audit_opsec(bad_ip.patch_summary))
            with self.assertRaises(ValueError):
                mem.append(bad_ip)

    def test_query_dead_ends_and_lexical_retrieval(self):
        mem = SIMMemory(DEFAULT_MEMORY_PATH)
        dead_ends = mem.get_dead_ends()
        self.assertGreaterEqual(len(dead_ends), 2)
        self.assertTrue(all(r.verdict == "discarded" for r in dead_ends))

        guards = mem.get_regression_guards(problem_cluster="agent_harness")
        self.assertGreaterEqual(len(guards), 2)

        rel = mem.retrieve_relevant("paddockcore reasoning_content 1M context truncation compaction", top_k=3)
        self.assertTrue(any(r.id == "sim-013" for r in rel), [r.id for r in rel])

        md = mem.render_markdown_report(problem_cluster="agent_harness")
        self.assertIn("sim-013", md)
        self.assertIn("sim-014", md)

    def test_dreaming_sim_report_cli_and_report_hook(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg_path = tmp / "dreaming.toml"
            cfg = {
                "general": {"tier": 2, "tier3_opt_in": False},
                "cluster": {"router_url": "http://127.0.0.1:1", "model_alias": "qwen4-35b-a3b"},
                "paths": {
                    "state_dir": str(tmp / "state"),
                    "traces_dir": str(tmp / "state/traces"),
                    "memory_dir": str(tmp / "state/memory"),
                    "reports_dir": str(tmp / "state/reports"),
                    "adapters_dir": str(tmp / "state/adapters"),
                },
            }
            # Test write_report with SIM summary included
            sim_sum = SIMMemory(DEFAULT_MEMORY_PATH).summarize()
            rpt = D.write_report(cfg, [{"tier": 1, "status": "ok", "downtime_s": 0.0, "promoted": True}], 1, sim_summary=sim_sum)
            md_txt = rpt.read_text(encoding="utf-8")
            self.assertIn("Self-Improvement Memory (SIM", md_txt)
            jdata = json.loads(rpt.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(jdata["sim"]["total_records"], sim_sum["total_records"])

            # Test CLI --sim-report --sim-json
            cfg_path.write_text(
                "[general]\ntier = 2\n[paths]\n"
                + "\n".join(f'{k} = "{v.replace(chr(92), "/")}"' for k, v in cfg["paths"].items())
                + "\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = D.main(["--config", str(cfg_path), "--sim-report", "--sim-json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["invariants"]["ok"])
            self.assertGreaterEqual(parsed["summary"]["total_records"], 15)


class TestLosslessContextCompaction(unittest.TestCase):
    def test_opt_in_default_is_off_and_headers_body_work(self):
        self.assertEqual(CC.is_compaction_requested({"messages": []}, {}), (False, CC.CompactionConfig()))
        on_hdr, _ = CC.is_compaction_requested({"messages": []}, {"X-Qwen4-Compact-Context": "1"})
        self.assertTrue(on_hdr)
        on_body, cfg = CC.is_compaction_requested(
            {"messages": [], "compact_context": {"trigger_tokens": 90000, "keep_recent_turns": 15}},
            {},
        )
        self.assertTrue(on_body)
        self.assertEqual(cfg.trigger_tokens, 90000)
        self.assertEqual(cfg.keep_recent_turns, 15)
        # Router body normalization strips compact_context before hitting Basalt
        clean = R._normalize_backend_body({"model": "qwen4-35b-a3b", "compact_context": True, "messages": []})
        self.assertNotIn("compact_context", clean)

    def test_preserves_system_initial_user_recent_25_turns_and_tool_call_ids(self):
        orig = _make_agent_transcript(60, tool_output_lines=90, reasoning_chars=3000, include_errors=True)
        orig_snapshot = json.dumps(orig, sort_keys=True)

        cfg = CC.CompactionConfig(trigger_tokens=50_000, trigger_tool_msgs=40, keep_recent_turns=25, max_old_tool_chars=1200)
        res = CC.compact_messages(orig, cfg)

        # Input must NEVER be mutated in-place
        self.assertEqual(json.dumps(orig, sort_keys=True), orig_snapshot)
        self.assertTrue(res.compacted)
        self.assertLess(res.est_tokens_after, res.est_tokens_before)
        self.assertGreater(res.tool_msgs_compacted, 0)
        self.assertGreater(res.reasoning_turns_compacted, 0)

        # 100% tool_call_id and sequence integrity
        self.assertEqual(CC.verify_tool_call_integrity(orig, res.messages), [])

        # System prompt & initial user task MUST be 100% identical
        self.assertEqual(res.messages[0], orig[0])
        self.assertEqual(res.messages[1], orig[1])

        # Last 25 turns (= 50 messages: 25 assistant + 25 tool) MUST be 100% identical verbatim
        cutoff = CC.compute_protected_cutoff(orig, 25)
        self.assertEqual(res.messages[cutoff:], orig[cutoff:])
        self.assertEqual(len(res.messages[cutoff:]), 50)

        # Compacted old tool outputs keep head, tail, exit_code, file path, and error signature
        compacted_old_tool_0 = res.messages[3]["content"]
        self.assertIn("[compacted_tool_output", compacted_old_tool_0)
        self.assertIn("exit_code=1", compacted_old_tool_0)
        self.assertIn("src/engine_0.py", compacted_old_tool_0)
        self.assertIn("AssertionError", compacted_old_tool_0)
        self.assertIn("line=000", compacted_old_tool_0)
        self.assertIn("line=089", compacted_old_tool_0)
        self.assertLess(len(compacted_old_tool_0), len(orig[3]["content"]))

        # Old assistant turns had reasoning_content stripped while keeping tool_calls + content
        self.assertNotIn("reasoning_content", res.messages[2])
        self.assertEqual(res.messages[2]["tool_calls"], orig[2]["tool_calls"])
        self.assertEqual(res.messages[2]["content"], orig[2]["content"])

    def test_kv_cache_friendly_epoch_watermark_preserves_byte_identical_prefix(self):
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(
            trigger_tokens=100_000,
            trigger_tool_msgs=50,
            keep_recent_turns=25,
            recompact_min_new_turns=20,
        )
        # Turn 52 crosses trigger_tool_msgs=50 -> epoch 1 fires and freezes watermark
        m52 = _make_agent_transcript(52, tool_output_lines=60, reasoning_chars=1000)
        r52 = tracker.compact(m52, cfg)
        self.assertTrue(r52.compacted)
        self.assertTrue(r52.epoch_advanced)
        wm1 = r52.watermark_idx
        self.assertGreater(wm1, 2)

        # Turns 53, 54, 55 stay under next epoch threshold -> prefix MUST be 100% byte-identical for KV cache!
        m53 = _make_agent_transcript(53, tool_output_lines=60, reasoning_chars=1000)
        r53 = tracker.compact(m53, cfg)
        self.assertFalse(r53.epoch_advanced)
        self.assertEqual(r53.watermark_idx, wm1)
        self.assertEqual(
            json.dumps(r53.messages[: len(r52.messages)], sort_keys=True),
            json.dumps(r52.messages, sort_keys=True),
            "Prefix before new turn MUST stay byte-identical between compaction epochs for >97% KV cache hit rate!",
        )

        # Much later (turn 110), tokens/turns cross again -> epoch 2 advances watermark cleanly
        m110 = _make_agent_transcript(110, tool_output_lines=60, reasoning_chars=1000)
        r110 = tracker.compact(m110, cfg)
        self.assertTrue(r110.epoch_advanced)
        self.assertGreater(r110.watermark_idx, wm1)
        self.assertEqual(CC.verify_tool_call_integrity(m110, r110.messages), [])

    def test_retry_loop_detector(self):
        healthy = _make_agent_transcript(10, tool_output_lines=10, reasoning_chars=100, include_errors=False)
        self.assertFalse(CC.detect_retry_loop(healthy)["detected"])

        stuck = _make_agent_transcript(10, tool_output_lines=10, reasoning_chars=100, include_errors=False)
        for idx in (-1, -3, -5):
            stuck[idx]["content"] = "{'stdout': '', 'stderr': 'ModuleNotFoundError: No module named foo', 'exit_code': 1}"
        det = CC.detect_retry_loop(stuck, window=8, threshold=3)
        self.assertTrue(det["detected"])
        self.assertGreaterEqual(det["repeat_count"], 3)
        self.assertIn("ModuleNotFoundError", det["signature"])


class _EchoUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_received: dict = {}

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        raw = b'{"status":"ok","object":"list","data":[{"id":"qwen4-35b-a3b"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        clen = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(clen).decode("utf-8"))
        _EchoUpstreamHandler.last_received = body
        out = json.dumps({
            "id": "echo-1",
            "object": "chat.completion",
            "model": body.get("model", "backend"),
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Fresh reasoning on latest turn.",
                    "tool_calls": [{"id": "call_new", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class _TestHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestRouterAndProxyCompactionE2E(unittest.TestCase):
    def _post(self, port: int, payload: dict, headers: dict[str, str] | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json"}
            if headers:
                hdrs.update(headers)
            conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"), headers=hdrs)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def test_router_leaves_default_untouched_and_compacts_when_opted_in(self):
        up = _TestHTTPServer(("127.0.0.1", 0), _EchoUpstreamHandler)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()

        router = R.SparkClusterRouter(backends=[f"http://127.0.0.1:{up_port}"])
        router.check_health_all()
        srv = _TestHTTPServer(("127.0.0.1", 0), R.make_handler(router))
        r_port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            msgs = _make_agent_transcript(90, tool_output_lines=80, reasoning_chars=2500)
            # 1) Default (no opt-in): messages MUST pass through 100% untouched!
            st1, _ = self._post(r_port, {"model": "qwen4-35b-a3b", "messages": msgs})
            self.assertEqual(st1, 200)
            self.assertEqual(_EchoUpstreamHandler.last_received["messages"][3]["content"], msgs[3]["content"])
            self.assertEqual(_EchoUpstreamHandler.last_received["messages"][2]["reasoning_content"], msgs[2]["reasoning_content"])

            # 2) Opt-in via header: compacts old turns, preserves system/user/last 25 turns & tool_call_id!
            st2, _ = self._post(
                r_port,
                {"model": "qwen4-35b-a3b", "messages": msgs},
                headers={"X-Qwen4-Compact-Context": "1"},
            )
            self.assertEqual(st2, 200)
            got_msgs = _EchoUpstreamHandler.last_received["messages"]
            self.assertEqual(CC.verify_tool_call_integrity(msgs, got_msgs), [])
            self.assertIn("[compacted_tool_output", got_msgs[3]["content"])
            self.assertNotIn("reasoning_content", got_msgs[2])
            self.assertEqual(got_msgs[-1], msgs[-1])
            self.assertEqual(got_msgs[-2]["reasoning_content"], msgs[-2]["reasoning_content"])
            self.assertGreater(router.stats["compacted_requests"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            up.shutdown()
            up.server_close()

    def test_vulcan_proxy_opt_in_compaction_and_reasoning_cache(self):
        up = _TestHTTPServer(("127.0.0.1", 0), _EchoUpstreamHandler)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()

        cache = VP.ReasoningCache()
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(trigger_tokens=40_000, trigger_tool_msgs=40, keep_recent_turns=25, max_old_tool_chars=1200)
        handler = VP.make_handler(
            f"http://127.0.0.1:{up_port}",
            cache,
            compactor=tracker,
            compact_default=True,
            default_compact_cfg=cfg,
            reasoning_effort="max",
        )
        psrv = _TestHTTPServer(("127.0.0.1", 0), handler)
        p_port = psrv.server_address[1]
        threading.Thread(target=psrv.serve_forever, daemon=True).start()
        try:
            msgs = _make_agent_transcript(50, tool_output_lines=80, reasoning_chars=2500)
            st, _ = self._post(p_port, {"model": "ollama:qwen4-35b-a3b", "temperature": 0, "messages": msgs})
            self.assertEqual(st, 200)
            fwd = _EchoUpstreamHandler.last_received
            self.assertEqual(fwd["model"], "qwen4-35b-a3b")
            self.assertNotIn("temperature", fwd)
            self.assertEqual(fwd["reasoning_effort"], "max")
            self.assertEqual(CC.verify_tool_call_integrity(msgs, fwd["messages"]), [])
            self.assertIn("[compacted_tool_output", fwd["messages"][3]["content"])
            self.assertNotIn("reasoning_content", fwd["messages"][2])
            self.assertEqual(fwd["messages"][-2]["reasoning_content"], msgs[-2]["reasoning_content"])
            self.assertEqual(tracker.stats["epochs_advanced"], 1)
        finally:
            psrv.shutdown()
            psrv.server_close()
            up.shutdown()
            up.server_close()

    def test_failure_preserving_compaction_and_pre_exit_verification_hook(self):
        # 1. Recent failing tool outputs before watermark retain richer failure detail while staying KV-prefix deterministic
        orig = _make_agent_transcript(56, tool_output_lines=90, reasoning_chars=1500, include_errors=True)
        cfg = CC.CompactionConfig(
            trigger_tokens=100_000,
            trigger_tool_msgs=40,
            keep_recent_turns=25,
            max_old_tool_chars=1200,
            preserve_recent_failure_tools=2,
            max_failure_tool_chars=3600,
        )
        tracker = CC.CompactionTracker()
        r1 = tracker.compact(orig, cfg)
        self.assertTrue(r1.compacted)
        self.assertEqual(CC.verify_tool_call_integrity(orig, r1.messages), [])
        # Latest failing tool before watermark carries failure_preserved=1 (or stays verbatim if <= 3600 chars)
        wm = r1.watermark_idx
        pre_wm_tools = [r1.messages[i]["content"] for i in range(wm) if r1.messages[i].get("role") == "tool"]
        self.assertTrue(
            any("failure_preserved=1" in c or (len(c) > 1200 and "AssertionError" in c) for c in pre_wm_tools),
            "Recent failing tool output before watermark should retain higher diagnostic detail",
        )
        # Next turn keeps 100% byte-identical prefix before new turn!
        orig2 = _make_agent_transcript(57, tool_output_lines=90, reasoning_chars=1500, include_errors=True)
        r2 = tracker.compact(orig2, cfg)
        self.assertFalse(r2.epoch_advanced)
        self.assertEqual(
            json.dumps(r2.messages[: len(r1.messages)], sort_keys=True),
            json.dumps(r1.messages, sort_keys=True),
        )

        # 2. General pre-exit verification assessment catches unverified edits, unresolved failures, and long sessions
        msgs_unver: list[dict] = [{"role": "user", "content": "Fix parser"}]
        for i in range(10):
            msgs_unver.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c_{i}", "type": "function", "function": {"name": "edit_file" if i == 9 else "run_command", "arguments": '{"cmd":"pytest"}'}}],
            })
            msgs_unver.append({"role": "tool", "tool_call_id": f"c_{i}", "content": "{'exit_code': 0, 'stdout': 'ok'}"})
        a_unver = CC.assess_pre_exit_verification(msgs_unver, min_tool_turns=8)
        self.assertTrue(a_unver["should_nudge"])
        self.assertTrue(a_unver["unverified_edit"])
        self.assertIn("unverified_edit", a_unver["reasons"])

        msgs_fail = list(msgs_unver)
        msgs_fail.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c_10", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"pytest"}'}}]})
        msgs_fail.append({"role": "tool", "tool_call_id": "c_10", "content": "{'exit_code': 1, 'stdout': '1 failed AssertionError'}"})
        a_fail = CC.assess_pre_exit_verification(msgs_fail, min_tool_turns=8)
        self.assertTrue(a_fail["should_nudge"])
        self.assertTrue(a_fail["unresolved_failure"])

        # 3. E2E vulcan_proxy opt-in --verify-before-exit nudges at most ONCE and resumes if model emits tool_call
        class _StopThenResumeUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            calls = []

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                clen = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                _StopThenResumeUpstream.calls.append(body)
                if len(_StopThenResumeUpstream.calls) == 1:
                    msg = {"role": "assistant", "content": "All done!"}
                    fin = "stop"
                elif len(_StopThenResumeUpstream.calls) == 2:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Let me run pytest on my last edit.",
                        "tool_calls": [{"id": "c_verify", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"pytest"}'}}],
                    }
                    fin = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": "Verified and complete."}
                    fin = "stop"
                out = json.dumps({
                    "id": "v-1",
                    "object": "chat.completion",
                    "model": "qwen4-35b-a3b",
                    "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        up = _TestHTTPServer(("127.0.0.1", 0), _StopThenResumeUpstream)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()
        cache = VP.ReasoningCache()
        psrv = _TestHTTPServer(
            ("127.0.0.1", 0),
            VP.make_handler(f"http://127.0.0.1:{up_port}", cache, verify_before_exit_default=True, verify_min_turns=8),
        )
        p_port = psrv.server_address[1]
        threading.Thread(target=psrv.serve_forever, daemon=True).start()
        try:
            _StopThenResumeUpstream.calls.clear()
            tools = [{"type": "function", "function": {"name": "run_command"}}]
            # First exit attempt triggers 1 KV-hot nudge -> model resumes with tool_calls!
            st1, out1 = self._post(p_port, {"model": "qwen4-35b-a3b", "messages": msgs_unver, "tools": tools})
            self.assertEqual(st1, 200)
            self.assertEqual(len(_StopThenResumeUpstream.calls), 2)
            self.assertEqual(out1["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(cache.stats["pre_exit_nudges"], 1)
            self.assertEqual(cache.stats["pre_exit_resumed"], 1)
            # Second exit attempt for the same conversation MUST NOT nudge again (max 1 nudge invariant!)
            st2, out2 = self._post(p_port, {"model": "qwen4-35b-a3b", "messages": msgs_unver, "tools": tools})
            self.assertEqual(st2, 200)
            self.assertEqual(len(_StopThenResumeUpstream.calls), 3)
            self.assertEqual(out2["choices"][0]["finish_reason"], "stop")
            self.assertEqual(cache.stats["pre_exit_nudges"], 1)
        finally:
            psrv.shutdown()
            psrv.server_close()
            up.shutdown()
            up.server_close()


if __name__ == "__main__":
    unittest.main()
