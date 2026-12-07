#!/usr/bin/env python3
"""Property & unit tests for Qwen4-35B-A3B DGX Spark router, opt-in looping (-loop / -max), and dreaming tiers."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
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

        # Max-IQ -max forces Pass 1 (medium) + Pass 2 (high) structured thinking with >=3072 cap & 1536 reasoning budget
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
        self.assertGreaterEqual(p2_max["max_tokens"], 3072)
        self.assertEqual(p2_max["reasoning_budget_tokens"], 1536)

        # Fast -loop enables bounded low-effort thinking (384 tok) on Pass 2 only when Pass 1 contains code
        p2_code = R._build_pass2_body(loop_req, "```python\ndef f(): return 1\n```", "")
        self.assertTrue(p2_code["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(p2_code["reasoning_effort"], "low")
        self.assertEqual(p2_code["reasoning_budget_tokens"], 384)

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


if __name__ == "__main__":
    unittest.main()
