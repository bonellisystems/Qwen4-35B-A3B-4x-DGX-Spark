#!/usr/bin/env python3
"""qwen4-dream: Unified Nighttime Dreaming CLI for Qwen4-35B-A3B (1x / 2x / 4x DGX Spark).

Tiers:
  Tier 1: Sleep-time episodic memory consolidation + multi-Spark KV prefix pre-warming (zero downtime)
  Tier 2: [DEFAULT] Tier 1 + hot-prefix routing calibration, DFlash2 speed canary, and GB10 clock-latch
          health audit (zero downtime; hot-reloads router via POST /v1/dream/reload)
  Tier 3: [OPT-IN] Tier 1 + Tier 2 + maintenance-window adapter/pack consolidation strictly gated on
          the 51-check intelligence gate with automatic rollback on any regression.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tier1_memory import run_tier1  # noqa: E402
from tier2_drafter import run_tier2  # noqa: E402
from tier3_lora import run_tier3  # noqa: E402
from sim.sim_memory import DEFAULT_MEMORY_PATH as DEFAULT_SIM_MEMORY_PATH, SIMMemory  # noqa: E402

DEFAULT_CFG_PATH = Path(os.path.expanduser("~/qwen4/dreaming.toml"))
EXAMPLE_CFG_PATH = Path(__file__).resolve().parent / "dreaming.toml.example"


def resolve_sim_memory(cfg: dict, sim_memory_override: str | None = None) -> SIMMemory:
    """Resolve SIM (arXiv:2611.18856) memory path from CLI override, config, or repo default."""
    if sim_memory_override:
        return SIMMemory(Path(os.path.expanduser(sim_memory_override)))
    cfg_path = cfg.get("paths", {}).get("sim_memory")
    if cfg_path:
        return SIMMemory(Path(os.path.expanduser(str(cfg_path))))
    return SIMMemory(DEFAULT_SIM_MEMORY_PATH)


def load_config(path: Path) -> dict:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXAMPLE_CFG_PATH, path)
    if tomllib is None:
        raise RuntimeError("Python 3.11+ (tomllib) or 'tomli' is required to parse TOML configs")
    with open(path, "rb") as f:
        return tomllib.load(f)


def write_report(
    cfg: dict,
    results: list[dict],
    effective_tier: int,
    sim_summary: dict | None = None,
) -> Path:
    rdir = Path(os.path.expanduser(cfg["paths"]["reports_dir"]))
    rdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    jpath = rdir / f"dream_{stamp}.json"
    mpath = rdir / f"dream_{stamp}.md"
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "effective_tier": effective_tier,
        "default_tier": int(cfg.get("general", {}).get("tier", 2)),
        "tier3_opt_in": bool(cfg.get("general", {}).get("tier3_opt_in", False)),
        "results": results,
    }
    if sim_summary is not None:
        payload["sim"] = sim_summary
    jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    names = {
        1: "Episodic Memory + KV Prefix Pre-Warm",
        2: "Router Calibration + DFlash2 & GB10 Clock Canary",
        3: "Gated Weight/Adapter Consolidation (Opt-In)",
    }
    lines = [
        f"# Qwen4-35B-A3B DGX Spark Nighttime Dream Report ({stamp} UTC)",
        f"- **Active Tier:** `Tier {effective_tier}` (Config default: `Tier {payload['default_tier']}`, Tier 3 opt-in: `{payload['tier3_opt_in']}`)",
        "",
        "| Tier | Component | Status | Downtime | Promoted | Details |",
        "|---:|---|---|---:|---|---|",
    ]
    for r in results:
        t = r.get("tier", 0)
        det = ", ".join(
            f"{k}={v}"
            for k, v in r.items()
            if k not in ("tier", "status", "downtime_s", "promoted", "gate")
        )
        lines.append(
            f"| **Tier {t}** | {names.get(t, '?')} | `{r.get('status')}` | "
            f"`{r.get('downtime_s', 0.0)}s` | `{r.get('promoted', False)}` | {det[:140]} |"
        )
    if sim_summary is not None:
        v = sim_summary.get("verdicts") or {}
        lines.extend([
            "",
            "## Self-Improvement Memory (SIM — arXiv:2611.18856)",
            f"- **Records:** `{sim_summary.get('total_records', 0)}` "
            f"(retained=`{v.get('retained', 0)}`, revised=`{v.get('revised', 0)}`, discarded=`{v.get('discarded', 0)}`)",
            f"- **Dead Ends Guarded:** `{', '.join(sim_summary.get('dead_end_ids') or []) or 'none'}`",
        ])
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mpath


def cmd_sim_report(
    cfg: dict,
    *,
    sim_memory_override: str | None = None,
    cluster: str | None = None,
    as_json: bool = False,
) -> int:
    mem = resolve_sim_memory(cfg, sim_memory_override)
    inv = mem.verify_invariants(check_opsec=True)
    if as_json:
        out = {"summary": mem.summarize(), "invariants": inv}
        print(json.dumps(out, indent=2))
    else:
        print(mem.render_markdown_report(problem_cluster=cluster), end="")
        print(f"SIM invariants: ok={inv['ok']} ({inv['total_records']} records, {len(inv['issues'])} issues)")
    return 0 if inv["ok"] else 1


def cmd_status(cfg: dict, *, sim_memory_override: str | None = None) -> int:
    gen = cfg.get("general", {})
    paths = cfg["paths"]
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    rdir = Path(os.path.expanduser(paths["reports_dir"]))
    hints = Path(os.path.expanduser(paths["state_dir"])) / "drafter" / "router_hints.json"
    act_lora = Path(os.path.expanduser(paths["adapters_dir"])) / "active"
    ep_file = mem_dir / "episodes.jsonl"
    n_ep = sum(1 for _ in open(ep_file, encoding="utf-8")) if ep_file.is_file() else 0
    reports = sorted(rdir.glob("dream_*.md")) if rdir.is_dir() else []
    sim_mem = resolve_sim_memory(cfg, sim_memory_override)
    sim_sum = sim_mem.summarize() if sim_mem.path.is_file() else None
    print("=== Qwen4-35B-A3B DGX Spark Nighttime Dreaming Status ===")
    print(f"  Default Tier       : Tier {gen.get('tier', 2)} (Tier 2 = Memory + Calibration + Canary, zero downtime)")
    print(f"  Tier 3 Opt-In      : {gen.get('tier3_opt_in', False)} (opt-in maintenance window with 51-check gate)")
    print(f"  Nightly Schedule   : {gen.get('schedule_time', '02:30')} (idle >= {gen.get('idle_min_seconds', 300)}s)")
    print(f"  Consolidated Mem   : {n_ep} episodes ({mem_dir})")
    if sim_sum is not None:
        v = sim_sum["verdicts"]
        print(
            f"  SIM Memory         : {sim_sum['total_records']} records "
            f"(retained={v['retained']}, revised={v['revised']}, discarded={v['discarded']})"
        )
    print(f"  Active Router Hints: {hints} ({'present' if hints.is_file() else 'default'})")
    print(f"  Active Tier 3 Pack : {os.readlink(act_lora) if act_lora.is_symlink() else 'none (clean Q8_0-PLE base)'}")
    print(f"  Last Dream Report  : {reports[-1] if reports else 'none yet'}")
    return 0


def cmd_rollback(cfg: dict) -> int:
    state_dir = Path(os.path.expanduser(cfg["paths"]["state_dir"]))
    hints_active = state_dir / "drafter" / "router_hints.json"
    prevs = sorted((state_dir / "drafter").glob("router_hints_prev_*.json")) if (state_dir / "drafter").is_dir() else []
    if prevs:
        shutil.copy2(prevs[-1], hints_active)
        print(f"Restored router hints from {prevs[-1]} -> {hints_active}")
    elif hints_active.is_file():
        hints_active.unlink()
        print("Cleared active router hints (reverted to default consistent hash)")
    act_lora = Path(os.path.expanduser(cfg["paths"]["adapters_dir"])) / "active"
    if act_lora.is_symlink():
        act_lora.unlink()
        print("Removed active Tier 3 adapter/pack symlink (reverted to clean base model)")
    return 0


def cmd_install_schedule(cfg: dict) -> int:
    src_dir = Path(__file__).resolve().parent / "systemd"
    dst_dir = Path(os.path.expanduser("~/.config/systemd/user"))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("qwen4-dream.service", "qwen4-dream.timer"):
        shutil.copy2(src_dir / fn, dst_dir / fn)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    print(f"Installed systemd user units to {dst_dir}. Enable with:")
    print("  systemctl --user enable --now qwen4-dream.timer")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qwen4-dream", description="Qwen4-35B-A3B DGX Spark Nighttime Dreaming (Tiers 1+2+3 + SIM)")
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    ap.add_argument("--sim-memory", default=None, help="Optional override path to SIM memory.jsonl (arXiv:2611.18856)")
    ap.add_argument("--sim-report", action="store_true", help="Print Self-Improvement Memory (SIM) report and verify invariants")
    ap.add_argument("--sim-cluster", default=None, help="Optional problem_cluster filter for --sim-report")
    ap.add_argument("--sim-json", action="store_true", help="Emit --sim-report as JSON")
    sub = ap.add_subparsers(dest="cmd", required=False)
    sub.add_parser("status")
    sub.add_parser("rollback")
    sub.add_parser("install-schedule")
    p_sim = sub.add_parser("sim-report", help="Print Self-Improvement Memory (SIM) report")
    p_sim.add_argument("--cluster", default=None)
    p_sim.add_argument("--json", action="store_true")
    p_run = sub.add_parser("run")
    p_run.add_argument("--tier", type=int, choices=(1, 2, 3), default=None, help="Override configured tier (default: 2)")
    p_run.add_argument("--accept-downtime-window", action="store_true", help="Explicitly opt into Tier 3 maintenance window")
    p_run.add_argument("--dry-run", action="store_true", help="Validate pipeline without mutating active state")
    p_run.add_argument("--sim-report", dest="run_sim_report", action="store_true", help="Also emit SIM report after dreaming run")

    args = ap.parse_args(argv)
    cfg = load_config(Path(os.path.expanduser(args.config)))
    if args.sim_report and not args.cmd:
        return cmd_sim_report(cfg, sim_memory_override=args.sim_memory, cluster=args.sim_cluster, as_json=args.sim_json)
    if not args.cmd:
        ap.error("a subcommand (status, rollback, install-schedule, run, sim-report) or --sim-report is required")
    if args.cmd == "sim-report":
        return cmd_sim_report(
            cfg,
            sim_memory_override=args.sim_memory,
            cluster=args.cluster or args.sim_cluster,
            as_json=args.json or args.sim_json,
        )
    if args.cmd == "status":
        rc = cmd_status(cfg, sim_memory_override=args.sim_memory)
        if args.sim_report:
            return cmd_sim_report(cfg, sim_memory_override=args.sim_memory, cluster=args.sim_cluster, as_json=args.sim_json)
        return rc
    if args.cmd == "rollback":
        return cmd_rollback(cfg)
    if args.cmd == "install-schedule":
        return cmd_install_schedule(cfg)

    tier = args.tier if args.tier is not None else int(cfg.get("general", {}).get("tier", 2))
    results = []
    if tier >= 1:
        r1 = run_tier1(cfg, dry_run=args.dry_run)
        results.append(r1)
        print("[Tier 1]", json.dumps(r1), flush=True)
    if tier >= 2:
        r2 = run_tier2(cfg, dry_run=args.dry_run)
        results.append(r2)
        print("[Tier 2]", json.dumps(r2), flush=True)
    if tier >= 3:
        r3 = run_tier3(cfg, accept_downtime=args.accept_downtime_window, dry_run=args.dry_run)
        results.append(r3)
        print("[Tier 3]", json.dumps(r3), flush=True)
    sim_mem = resolve_sim_memory(cfg, args.sim_memory)
    sim_sum = sim_mem.summarize() if sim_mem.path.is_file() else None
    rpt = write_report(cfg, results, tier, sim_summary=sim_sum)
    print(f"Dream report written to {rpt}", flush=True)
    if args.sim_report or getattr(args, "run_sim_report", False):
        return cmd_sim_report(cfg, sim_memory_override=args.sim_memory, cluster=args.sim_cluster, as_json=args.sim_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
