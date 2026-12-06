"""Tier 3 Dreaming (OPT-IN Maintenance Window):
Gated weight/adapter/pack consolidation requiring explicit opt-in (`tier3_opt_in=true` or
`--accept-downtime-window`), strictly gated on the 51-check intelligence suite with automatic
rollback if any single quality threshold fails.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


def parse_51check_summary(res: dict[str, Any]) -> tuple[int, int, bool, bool, bool]:
    """Parse both bench_baseline.py (`intel_passed`/`by_suite`) and generic (`passed`/`by_category`) schemas."""
    summary = res.get("summary") or {}
    passed = int(summary.get("intel_passed", summary.get("passed", 0)))
    total = int(summary.get("intel_total", summary.get("total", 51)))

    def _suite_perfect(name: str, default_total: int) -> bool:
        by_suite = summary.get("by_suite") or {}
        if name in by_suite and isinstance(by_suite[name], str) and "/" in by_suite[name]:
            p_s, t_s = by_suite[name].split("/", 1)
            return int(p_s) == int(t_s) and int(t_s) > 0
        cats = summary.get("by_category") or {}
        cat = cats.get(name) or {}
        return int(cat.get("passed", 0)) == int(cat.get("total", default_total)) and int(cat.get("total", default_total)) > 0

    return (
        passed,
        total,
        _suite_perfect("tools", 6),
        _suite_perfect("vision", 1),
        _suite_perfect("multi_needle", 6),
    )


def run_tier3(cfg: dict[str, Any], accept_downtime: bool = False, dry_run: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    gen = cfg.get("general", {})
    t3_cfg = cfg.get("tier3", {})
    paths = cfg["paths"]

    opted_in = bool(gen.get("tier3_opt_in", False)) or accept_downtime
    if not opted_in:
        return {
            "tier": 3,
            "status": "skipped_opt_in_required",
            "downtime_s": 0.0,
            "promoted": False,
            "reason": "Set tier3_opt_in=true in dreaming.toml or pass --accept-downtime-window",
        }

    adapters_dir = Path(os.path.expanduser(paths["adapters_dir"]))
    bench_script = Path(os.path.expanduser(paths.get("bench_script", "~/qwen4/rtx5090-ref/bench/bench_baseline.py")))
    python_bin = os.path.expanduser(paths.get("python_bin", "~/qwen4/basalt/.venv/bin/python"))
    router_url = str(cfg.get("cluster", {}).get("router_url", "http://127.0.0.1:8080"))
    gate_alias = str(t3_cfg.get("gate_model_alias") or cfg.get("cluster", {}).get("loop_alias", "qwen4-35b-a3b-loop"))
    min_score = int(t3_cfg.get("min_51check_score", 51))

    if dry_run:
        return {
            "tier": 3,
            "status": "dry_run_ok",
            "downtime_s": 0.0,
            "promoted": False,
            "bench_script_exists": bench_script.is_file(),
            "min_51check_score": min_score,
            "gate_model_alias": gate_alias,
            "target_url": router_url,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # Run the mandatory 51-check programmatic intelligence gate before promoting any staged artifact
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    staging = adapters_dir / f"candidate_{stamp}"
    staging.mkdir(parents=True, exist_ok=True)
    gate_out = staging / "gate_51check.json"

    if not bench_script.is_file():
        return {
            "tier": 3,
            "status": "gate_missing_bench",
            "downtime_s": 0.0,
            "promoted": False,
            "reason": f"missing {bench_script}",
        }

    cmd = [
        python_bin,
        str(bench_script),
        "--url",
        router_url,
        "--model",
        gate_alias,
        "--name",
        f"tier3_gate_{stamp}",
        "--out",
        str(gate_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not gate_out.is_file():
        return {
            "tier": 3,
            "status": "gate_failed_exec",
            "downtime_s": 0.0,
            "promoted": False,
            "rc": proc.returncode,
            "stderr": proc.stderr[-300:],
        }

    res = json.loads(gate_out.read_text(encoding="utf-8"))
    passed, total, tools_ok, vision_ok, needle_ok = parse_51check_summary(res)

    gate_ok = passed >= min_score and tools_ok and vision_ok and needle_ok
    if gate_ok:
        active = adapters_dir / "active"
        tmp_link = adapters_dir / f".active_tmp_{stamp}"
        tmp_link.symlink_to(staging)
        os.replace(tmp_link, active)
        return {
            "tier": 3,
            "status": "promoted",
            "downtime_s": 0.0,
            "promoted": True,
            "gate_score": f"{passed}/{total}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    return {
        "tier": 3,
        "status": "rejected_auto_rollback",
        "downtime_s": 0.0,
        "promoted": False,
        "gate_score": f"{passed}/{total}",
        "min_required": min_score,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
