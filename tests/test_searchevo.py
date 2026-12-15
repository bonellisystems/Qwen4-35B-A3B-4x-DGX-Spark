#!/usr/bin/env python3
"""Unit & integration tests for Wave 25 SearchEvo Harness RSI (arXiv:2612.15230),
L3 Deterministic Evidence Pin, L2 Anti-Thrash Loop Control, and M1/M2/M3 practice suite."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "scripts"))

import context_compaction as CC  # noqa: E402
import qwen4_router as R  # noqa: E402
import vulcan_proxy as VP  # noqa: E402
from searchevo.diagnose import diagnose_bottom_up, propose_next_edit  # noqa: E402
from searchevo.evolve import aggregate_rollouts, build_tool_schemas, execute_workspace_tool  # noqa: E402
from searchevo.harness import HarnessConfig  # noqa: E402
from searchevo.ledger import EvolutionLedger, LedgerEntry, PracticeMetrics, gate_candidate  # noqa: E402
from searchevo.practice_suite import (  # noqa: E402
    build_practice_tasks,
    check_anti_contamination,
    materialize_workspace,
    verify_practice_suite_integrity,
)


def _make_long_transcript(n_turns: int) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "SYSTEM_INVARIANT"},
        {"role": "user", "content": "TASK_INVARIANT"},
    ]
    for i in range(n_turns):
        tid = f"tc_{i:04d}"
        if i % 4 == 0:
            tname = "edit_file"
            targs = json.dumps({"path": f"src/mod_{i % 3}.py", "old_text": "a", "new_text": "b"})
        elif i % 4 == 1:
            tname = "read_file"
            targs = json.dumps({"path": f"docs/spec_{i % 2}.md"})
        else:
            tname = "run_python"
            targs = json.dumps({"code": f"print({i})"})
        msgs.append({
            "role": "assistant",
            "content": "",
            "reasoning_content": f"reason_{i}_" + ("x" * 600),
            "tool_calls": [
                {"id": tid, "type": "function", "function": {"name": tname, "arguments": targs}}
            ],
        })
        if i in (2, 3, 6):
            content = json.dumps({"exit_code": 1, "stdout": "", "stderr": "ValueError: repeated bad input"})
        else:
            content = json.dumps({"exit_code": 0, "stdout": "\n".join(f"row={k} {'z' * 40}" for k in range(50)), "stderr": ""})
        msgs.append({"role": "tool", "tool_call_id": tid, "name": tname, "content": content})
    return msgs


class TestEvidencePinAndAntiThrash(unittest.TestCase):
    def test_l3_evidence_pin_is_byte_identical_between_epochs_and_preserves_integrity(self):
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(
            trigger_tokens=20_000,
            trigger_tool_msgs=30,
            keep_recent_turns=10,
            recompact_min_new_turns=15,
            enable_evidence_pin=True,
        )
        m35 = _make_long_transcript(35)
        r35 = tracker.compact(m35, cfg)
        self.assertTrue(r35.compacted)
        self.assertTrue(r35.epoch_advanced)
        self.assertEqual(CC.verify_tool_call_integrity(m35, r35.messages), [])

        # Confirm Evidence Pin is attached inside compacted prefix, NOT mutating recent 10 turns or system/user
        self.assertEqual(r35.messages[0], m35[0])
        self.assertEqual(r35.messages[1], m35[1])
        cutoff = CC.compute_protected_cutoff(m35, 10)
        self.assertEqual(r35.messages[cutoff:], m35[cutoff:])
        pin_hits = [
            m["content"]
            for m in r35.messages[: r35.watermark_idx]
            if m.get("role") == "tool" and "[evidence_pin " in str(m.get("content", ""))
        ]
        self.assertEqual(len(pin_hits), 1)
        self.assertIn("files_edited: src/mod_0.py", pin_hits[0])
        self.assertIn("falsified_repeated_errors:", pin_hits[0])
        self.assertIn("ValueError: repeated bad input", pin_hits[0])

        # Next turn stays under epoch advance -> prefix MUST be 100% byte-identical for KV cache!
        m36 = _make_long_transcript(36)
        r36 = tracker.compact(m36, cfg)
        self.assertFalse(r36.epoch_advanced)
        self.assertEqual(r36.watermark_idx, r35.watermark_idx)
        self.assertEqual(
            json.dumps(r36.messages[: len(r35.messages)], sort_keys=True),
            json.dumps(r35.messages, sort_keys=True),
        )

    def test_behavioral_signals_and_anti_thrash_detection(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix bug"},
        ]
        # Repeat identical failing run_python call 3 times
        for i in range(3):
            tid = f"c{i}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": tid, "type": "function", "function": {"name": "run_python", "arguments": '{"code":"x"}'}}],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": tid,
                "name": "run_python",
                "content": json.dumps({"exit_code": 1, "stdout": "", "stderr": "AssertionError: fail"}),
            })
        sig = CC.extract_agent_behavioral_signals(msgs)
        self.assertEqual(sig["l4"]["tool_calls_total"], 3)
        self.assertEqual(sig["l4"]["redundant_command_count"], 2)
        self.assertTrue(sig["l2"]["retry_loop"]["detected"])
        self.assertEqual(sig["l2"]["current_duplicate_streak"], 3)

        thr = CC.assess_anti_thrash(msgs)
        self.assertTrue(thr["should_redirect"])
        self.assertIn("repeated_failure_signature", thr["reasons"])
        self.assertIn("duplicate_tool_call_streak", thr["reasons"])
        prompt = CC.build_anti_thrash_prompt(thr)
        self.assertIn("Loop-control check:", prompt)

        # Router normalization strips anti_thrash cleanly
        clean = R._normalize_backend_body({"model": "qwen4-35b-a3b", "anti_thrash": True, "messages": []})
        self.assertNotIn("anti_thrash", clean)

    def test_vulcan_proxy_anti_thrash_opt_in_and_bounded(self):
        received: list[dict] = []

        class _MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                clen = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                received.append(body)
                out = json.dumps({
                    "id": "cmpl_1",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 5},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        up = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        up_t = threading.Thread(target=up.serve_forever, daemon=True)
        up_t.start()

        cache = VP.ReasoningCache()
        handler = VP.make_handler(
            f"http://127.0.0.1:{up.server_port}",
            cache,
            anti_thrash_default=True,
            anti_thrash_max_redirects=2,
        )
        px = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        px_t = threading.Thread(target=px.serve_forever, daemon=True)
        px_t.start()

        try:
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix"},
            ]
            for i in range(3):
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"id{i}", "type": "function", "function": {"name": "run_python", "arguments": '{"code":"1/0"}'}}],
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": f"id{i}",
                    "name": "run_python",
                    "content": '{"exit_code": 1, "stderr": "ZeroDivisionError: division by zero"}',
                })
            body = json.dumps({"model": "qwen4-35b-a3b", "messages": msgs, "tools": [{"type": "function", "function": {"name": "run_python"}}]})

            # Request 1: triggers anti-thrash redirect once
            conn = http.client.HTTPConnection("127.0.0.1", px.server_port, timeout=10)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)
            self.assertEqual(len(received), 1)
            self.assertIn("Loop-control check:", received[0]["messages"][-1]["content"])

            # Request 2 with identical failure signature: MUST NOT duplicate redirect!
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 200)
            self.assertEqual(len(received), 2)
            self.assertNotIn("Loop-control check:", str(received[1]["messages"][-1].get("content", "")))
            self.assertEqual(cache.stats["anti_thrash_redirects"], 1)
            conn.close()
        finally:
            px.shutdown()
            px.server_close()
            up.shutdown()
            up.server_close()


class TestSearchEvoFramework(unittest.TestCase):
    def test_bottom_up_diagnosis_order_and_ledger_memory(self):
        base = HarnessConfig()
        noisy = PracticeMetrics(
            tasks_total=16, tasks_valid=16, tasks_passed=10, infra_errors=0,
            pass_rate=10 / 16, avg_tool_calls=12.0, avg_completion_tokens=4000.0, avg_wall_s=15.0,
            tool_error_rate=0.2, duplicate_read_ratio=0.25, redundant_command_ratio=0.2,
            oversized_output_rate=0.3, retry_loop_rate=0.2, edit_without_test_rate=0.1, premature_exit_rate=0.2,
        )
        props = diagnose_bottom_up(base, noisy)
        layers = [p.target_layer for p in props]
        # Must strictly order L4 before L3 before L2 before L1
        order_rank = {"L4": 0, "L3": 1, "L2": 2, "L1": 3}
        self.assertEqual(layers, sorted(layers, key=lambda x: order_rank[x]))
        self.assertEqual(props[0].target_layer, "L4")

        with tempfile.TemporaryDirectory() as td:
            ledger = EvolutionLedger(Path(td) / "ledger.jsonl")
            p0 = propose_next_edit(base, noisy, ledger)
            assert p0 is not None
            cand0 = base.with_layer_edit(p0.target_layer, p0.updates)
            ledger.append(
                LedgerEntry(
                    gen_id="se-g1",
                    parent_id=base.config_hash(),
                    target_layer=p0.target_layer,
                    edit_key=p0.edit_key,
                    config_hash=cand0.config_hash(),
                    diff_summary=p0.diff_summary,
                    diagnosis_reason=p0.diagnosis_reason,
                    harness_config=cand0.to_dict(),
                    metrics=noisy.to_dict(),
                    gate_verdict="reject",
                    gate_reason="no improvement",
                )
            )
            p1 = propose_next_edit(base, noisy, ledger)
            assert p1 is not None
            self.assertNotEqual(p1.edit_key, p0.edit_key)

    def test_three_state_gate_rules(self):
        parent = PracticeMetrics(
            tasks_total=16, tasks_valid=16, tasks_passed=12, infra_errors=0,
            pass_rate=0.75, avg_tool_calls=10.0, avg_completion_tokens=3000.0, avg_wall_s=10.0,
            tool_error_rate=0.1, duplicate_read_ratio=0.1, redundant_command_ratio=0.1,
            oversized_output_rate=0.1, retry_loop_rate=0.1, edit_without_test_rate=0.0, premature_exit_rate=0.1,
        )
        # 1. Infra failure -> INVALIDATE
        infra_bad = PracticeMetrics(**{**parent.to_dict(), "tasks_valid": 10, "infra_errors": 6})
        v_inv, _ = gate_candidate(parent, infra_bad)
        self.assertEqual(v_inv, "invalidate")

        # 2. Strict IQ lift without tool blowup -> ACCEPT
        iq_up = PracticeMetrics(**{**parent.to_dict(), "tasks_passed": 14, "pass_rate": 14 / 16, "avg_tool_calls": 11.0})
        v_acc1, _ = gate_candidate(parent, iq_up)
        self.assertEqual(v_acc1, "accept")

        # 3. Equal IQ with >= 15% fewer tool calls -> ACCEPT
        eff_up = PracticeMetrics(**{**parent.to_dict(), "avg_tool_calls": 8.0})
        v_acc2, _ = gate_candidate(parent, eff_up)
        self.assertEqual(v_acc2, "accept")

        # 4. Equal IQ with only 5% fewer tool calls -> REJECT
        eff_weak = PracticeMetrics(**{**parent.to_dict(), "avg_tool_calls": 9.5})
        v_rej1, _ = gate_candidate(parent, eff_weak)
        self.assertEqual(v_rej1, "reject")

        # 5. IQ drop -> REJECT even if faster
        iq_down = PracticeMetrics(**{**parent.to_dict(), "tasks_passed": 11, "pass_rate": 11 / 16, "avg_tool_calls": 4.0})
        v_rej2, _ = gate_candidate(parent, iq_down)
        self.assertEqual(v_rej2, "reject")

    def test_practice_suite_m1_m2_m3_integrity_all_20_tasks(self):
        tasks = build_practice_tasks()
        self.assertEqual(len(tasks), 20)
        self.assertEqual(check_anti_contamination(tasks), [])
        inv = verify_practice_suite_integrity()
        self.assertTrue(inv["ok"], f"Practice suite integrity failed: {inv}")
        self.assertEqual(inv["total_tasks"], 20)
        self.assertEqual(inv["unmodified_false_passes"], [])
        self.assertEqual(inv["reference_failures"], [])

    def test_workspace_tools_and_l4_output_guard(self):
        task = build_practice_tasks()[0]
        cfg = HarnessConfig().with_layer_edit("L4", {"enable_batch_read": True, "enable_grep_tool": True, "output_guard_chars": 800})
        schemas = build_tool_schemas(cfg)
        names = {s["function"]["name"] for s in schemas}
        self.assertIn("read_files", names)
        self.assertIn("grep_files", names)
        with tempfile.TemporaryDirectory() as td:
            ws = materialize_workspace(task, Path(td))
            hits = execute_workspace_tool(ws, "grep_files", {"pattern": "BREACH"}, cfg)
            self.assertIn("EV-104", hits)
            self.assertIn("EV-118", hits)
            # Raw log exceeds 800 chars -> L4 output guard compacts it cleanly
            big = execute_workspace_tool(ws, "read_file", {"path": "logs/gateway.log", "start_line": 1, "end_line": 200}, cfg)
            self.assertLessEqual(len(big), 900)
            self.assertIn("[compacted_tool_output", big)

    def test_fitq_sensitivity_layer_ranking(self):
        import fitq_rank_layers as FRL

        doc = {
            "format": "fitq-sensitivity/1",
            "layer_gains": {"0": 2.4, "1": 1.1, "39": 3.0},
            "units": {
                "L0.experts.gate_up": {"4": 0.015, "8": 0.0005},
                "L0.experts.down": {"4": 0.025, "8": 0.0005},
                "L1.experts.gate_up": {"4": 0.004, "8": 0.0002},
                "L1.experts.down": {"4": 0.006, "8": 0.0002},
                "L39.experts.gate_up": {"4": 0.030, "8": 0.0005},
                "L39.experts.down": {"4": 0.040, "8": 0.0005},
                "L0.attn": {"4": 0.999, "8": 0.0},  # non-expert ignored
            },
        }
        ranked = FRL.rank_expert_layers(doc)
        self.assertEqual([r["layer"] for r in ranked], [39, 0, 1])
        self.assertEqual(FRL.select_top_k_layers(ranked, 2), [0, 39])
        self.assertGreater(ranked[1]["cum_share_pct"], 90.0)

    def test_l1_strategy_vulcan_proxy_transfer_is_deterministic_and_opt_in(self):
        cfg = HarnessConfig().with_layer_edit("L1", {"strategy": "hypothesis_first"})
        self.assertIn("--l1-strategy", cfg.to_vulcan_proxy_flags())
        self.assertIn("hypothesis_first", cfg.to_vulcan_proxy_flags())
        msgs = [{"role": "system", "content": "Base sys"}, {"role": "user", "content": "Hi"}]
        m1 = VP._apply_l1_strategy_note(msgs, "hypothesis_first")
        m2 = VP._apply_l1_strategy_note(m1, "hypothesis_first")
        self.assertEqual(m1, m2)  # idempotent -> KV prefix stays 100% byte-identical
        self.assertIn("root-cause hypothesis", m1[0]["content"])
        self.assertEqual(VP._apply_l1_strategy_note(msgs, None), msgs)

    def test_no_per_turn_watermark_thrash_when_tail_exceeds_trigger(self):
        """Regression test for Stage C depotcore/lodgecore KV-thrash bug:
        when protected recent turns exceed trigger_tokens, watermark must NOT
        advance every turn (respects recompact_min_new_turns unless > emergency_tokens)."""
        cfg = CC.CompactionConfig(
            trigger_tokens=500,
            trigger_tool_msgs=50,
            keep_recent_turns=4,
            recompact_min_new_turns=5,
            emergency_tokens=50_000,
        )
        tracker = CC.CompactionTracker()
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        # Build 6 turns with large reasoning in protected tail so est_sticky > trigger_tokens
        for i in range(6):
            msgs.append({"role": "assistant", "reasoning_content": "R" * 1200, "content": f"step {i}"})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
        r0 = tracker.compact(msgs, cfg, cid="conv-thrash")
        self.assertTrue(r0.epoch_advanced)
        wm0 = r0.watermark_idx
        # Next 4 turns: even though est_sticky > trigger_tokens, watermark MUST stay pinned!
        for j in range(6, 10):
            msgs.append({"role": "assistant", "reasoning_content": "R" * 1200, "content": f"step {j}"})
            msgs.append({"role": "tool", "tool_call_id": f"c{j}", "content": "ok"})
            rj = tracker.compact(msgs, cfg, cid="conv-thrash")
            self.assertFalse(rj.epoch_advanced, f"turn {j} thrashed watermark!")
            self.assertEqual(rj.watermark_idx, wm0)
        # 5th new turn hits recompact_min_new_turns=5 -> clean single epoch advance
        msgs.append({"role": "assistant", "reasoning_content": "R" * 1200, "content": "step 10"})
        msgs.append({"role": "tool", "tool_call_id": "c10", "content": "ok"})
        r5 = tracker.compact(msgs, cfg, cid="conv-thrash")
        self.assertTrue(r5.epoch_advanced)
        self.assertGreater(r5.watermark_idx, wm0)

    def test_emergency_ceiling_still_advances_watermark(self):
        cfg = CC.CompactionConfig(
            trigger_tokens=200,
            keep_recent_turns=2,
            recompact_min_new_turns=20,
            emergency_tokens=1_500,
        )
        tracker = CC.CompactionTracker()
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        for i in range(4):
            msgs.append({"role": "assistant", "reasoning_content": "R" * 600, "content": f"s{i}"})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
        r0 = tracker.compact(msgs, cfg, cid="conv-emerg")
        self.assertTrue(r0.epoch_advanced)
        # Spike above emergency_tokens=1500 (~6000 chars) on next turn -> immediate advance
        msgs.append({"role": "assistant", "reasoning_content": "E" * 9000, "content": "big"})
        msgs.append({"role": "tool", "tool_call_id": "c4", "content": "ok"})
        r1 = tracker.compact(msgs, cfg, cid="conv-emerg")
        self.assertTrue(r1.epoch_advanced)


if __name__ == "__main__":
    unittest.main()
