#!/usr/bin/env python3
"""Local SearchEvo Harness RSI Runner (arXiv:2612.15230) on 100% Stock Qwen4-35B-A3B.

Runs multi-generation bottom-up harness evolution (L4 -> L3 -> L2 -> L1) strictly on
the zero-overlap synthetic practice suite, persists every generation to
`sim/evolution_ledger.jsonl` via the 3-state gate (accept / reject / invalidate),
and exports the winning `best_harness.json` + zero-shot `vulcan_proxy.py` CLI flags.

Usage:
  python3 -m searchevo.evolve \
    --base-url http://127.0.0.1:8080/v1 \
    --model qwen4-35b-a3b \
    --generations 6 \
    --concurrency 8 \
    --out-dir ./searchevo_run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "router") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "router"))

from context_compaction import (  # noqa: E402
    CompactionConfig,
    CompactionTracker,
    assess_anti_thrash,
    assess_pre_exit_verification,
    build_anti_thrash_prompt,
    build_pre_exit_verification_prompt,
    compact_tool_output_text,
    extract_agent_behavioral_signals,
)
from .diagnose import propose_next_edit
from .harness import HarnessConfig
from .ledger import DEFAULT_LEDGER_PATH, EvolutionLedger, LedgerEntry, PracticeMetrics, gate_candidate
from .practice_suite import (
    PracticeTask,
    build_practice_tasks,
    materialize_workspace,
    run_locked_judge,
    verify_practice_suite_integrity,
)


def _safe_path(root: Path, rel: str) -> Path:
    resolved = (root / rel).resolve()
    root_res = root.resolve()
    if resolved != root_res and root_res not in resolved.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    return resolved


def build_tool_schemas(cfg: HarnessConfig) -> list[dict[str, Any]]:
    """Build OpenAI tool schemas exposed by the active L4 layer."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List all files recursively inside the workspace.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file in the workspace (optional 1-based start_line and end_line).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write full content to a workspace file (creating parent directories).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact substring old_text with new_text in an existing workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Run a Python snippet or script inside the workspace (10s timeout).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python code passed to python3 -c"},
                    },
                    "required": ["code"],
                },
            },
        },
    ]
    if cfg.l4.enable_batch_read:
        tools.append({
            "type": "function",
            "function": {
                "name": "read_files",
                "description": "Read multiple small workspace files in a single tool call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["paths"],
                },
            },
        })
    if cfg.l4.enable_grep_tool:
        tools.append({
            "type": "function",
            "function": {
                "name": "grep_files",
                "description": "Search workspace files for a regex or literal pattern, returning file:line:text matches.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string", "description": "Optional relative file or directory"},
                    },
                    "required": ["pattern"],
                },
            },
        })
    return tools


def execute_workspace_tool(ws: Path, name: str, args: dict[str, Any], cfg: HarnessConfig) -> str:
    """Execute one sandboxed tool call inside `ws`, applying active L4 output bounds."""
    try:
        if name == "list_files":
            rels = sorted(
                str(p.relative_to(ws)).replace("\\", "/")
                for p in ws.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
            out = "\n".join(rels)
        elif name == "read_file":
            p = _safe_path(ws, str(args.get("path", "")))
            lines = p.read_text(encoding="utf-8").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = int(args.get("end_line") or min(len(lines), s + cfg.l4.max_file_read_lines - 1))
            sliced = [f"{i}: {lines[i - 1]}" for i in range(s, min(len(lines), e) + 1)]
            out = f"[file={args.get('path')} lines={s}-{min(len(lines), e)}/{len(lines)}]\n" + "\n".join(sliced)
        elif name == "read_files":
            paths = args.get("paths") or []
            blocks: list[str] = []
            for rel in paths[:12]:
                p = _safe_path(ws, str(rel))
                lines = p.read_text(encoding="utf-8").splitlines()
                cap = cfg.l4.max_file_read_lines
                if len(lines) > cap:
                    body = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines[:cap]))
                    blocks.append(f"=== {rel} [lines 1-{cap}/{len(lines)}] ===\n{body}\n... [{len(lines) - cap} more lines]")
                else:
                    blocks.append(f"=== {rel} ===\n" + "\n".join(lines))
            out = "\n\n".join(blocks)
        elif name == "grep_files":
            pat = re.compile(str(args.get("pattern", "")))
            sub = _safe_path(ws, str(args.get("path") or "."))
            targets = [sub] if sub.is_file() else sorted(
                p for p in sub.rglob("*") if p.is_file() and "__pycache__" not in p.parts
            )
            hits: list[str] = []
            for fp in targets:
                rel = str(fp.relative_to(ws)).replace("\\", "/")
                for lno, ln in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if pat.search(ln):
                        hits.append(f"{rel}:{lno}: {ln[:220]}")
                        if len(hits) >= 80:
                            break
                if len(hits) >= 80:
                    break
            out = "\n".join(hits) if hits else "(no matches)"
        elif name == "write_file":
            p = _safe_path(ws, str(args.get("path", "")))
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            p.write_text(content, encoding="utf-8")
            out = f"wrote {len(content)} chars to {args.get('path')}"
        elif name == "edit_file":
            p = _safe_path(ws, str(args.get("path", "")))
            s = p.read_text(encoding="utf-8")
            old = str(args.get("old_text", ""))
            new = str(args.get("new_text", ""))
            if old not in s:
                out = json.dumps({"exit_code": 1, "error": f"old_text not found in {args.get('path')}"})
            else:
                p.write_text(s.replace(old, new, 1), encoding="utf-8")
                out = f"edited {args.get('path')}"
        elif name == "run_python":
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ws) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [sys.executable, "-c", str(args.get("code", ""))],
                cwd=str(ws),
                env=env,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            out = json.dumps({
                "exit_code": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            })
        else:
            out = json.dumps({"exit_code": 1, "error": f"unknown tool: {name}"})
    except Exception as exc:
        out = json.dumps({"exit_code": 1, "error": f"{type(exc).__name__}: {exc}"})

    if cfg.l4.output_guard_chars > 0 and len(out) > cfg.l4.output_guard_chars:
        guard_cfg = CompactionConfig(
            max_old_tool_chars=cfg.l4.output_guard_chars,
            max_compacted_chars=cfg.l4.output_guard_chars,
            max_failure_tool_chars=cfg.l4.output_guard_chars,
        )
        out = compact_tool_output_text(out, guard_cfg, preserve_failure_detail=cfg.l4.preserve_exact_tracebacks)
    return out


def _post_chat(base_url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer searchevo"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_task_rollout(
    task: PracticeTask,
    cfg: HarnessConfig,
    *,
    base_url: str,
    model: str,
    timeout_s: float = 300.0,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Run one isolated practice task rollout under `cfg` and evaluate via locked M3 judge."""
    t0 = time.monotonic()
    tools = build_tool_schemas(cfg)
    compactor = CompactionTracker()
    compact_cfg = CompactionConfig(
        trigger_tokens=cfg.l3.trigger_tokens,
        trigger_tool_msgs=cfg.l3.trigger_tool_msgs,
        keep_recent_turns=cfg.l3.keep_recent_turns,
        max_old_tool_chars=cfg.l3.max_old_tool_chars,
        enable_evidence_pin=cfg.l3.enable_evidence_pin,
        evidence_pin_max_chars=cfg.l3.evidence_pin_max_chars,
        preserve_recent_failure_tools=cfg.l3.preserve_recent_failure_tools,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": cfg.build_system_prompt()},
        {"role": "user", "content": task.prompt},
    ]

    total_ct = 0
    total_pt = 0
    infra_error = ""
    anti_thrash_seen: set[str] = set()
    pre_exit_nudged = False

    with tempfile.TemporaryDirectory(prefix=f"se_{task.task_id}_") as td:
        ws = materialize_workspace(task, Path(td), apply_reference=False)
        for _turn in range(cfg.l2.max_turns):
            send_msgs = messages
            if cfg.l3.compact_context:
                cres = compactor.compact(messages, compact_cfg, cid=task.task_id, tools=tools)
                if cres.compacted:
                    send_msgs = cres.messages

            if cfg.l2.anti_thrash:
                thr = assess_anti_thrash(
                    messages,
                    retry_threshold=cfg.l2.anti_thrash_retry_threshold,
                    dup_call_threshold=cfg.l2.anti_thrash_dup_threshold,
                )
                if (
                    thr["should_redirect"]
                    and thr["signature_key"]
                    and thr["signature_key"] not in anti_thrash_seen
                    and len(anti_thrash_seen) < cfg.l2.anti_thrash_max_redirects
                ):
                    anti_thrash_seen.add(thr["signature_key"])
                    send_msgs = [*send_msgs, {"role": "user", "content": build_anti_thrash_prompt(thr)}]

            payload: dict[str, Any] = {
                "model": model,
                "messages": send_msgs,
                "tools": tools,
                "tool_choice": "auto",
                "reasoning_effort": cfg.l1.reasoning_effort,
                "max_tokens": 8192,
            }
            if temperature is not None:
                payload["temperature"] = temperature
                payload["seed"] = 42
            try:
                resp = _post_chat(base_url, payload, timeout_s=timeout_s)
            except Exception as exc:
                infra_error = f"{type(exc).__name__}: {exc}"
                break

            usage = resp.get("usage") or {}
            total_pt += int(usage.get("prompt_tokens") or 0)
            total_ct += int(usage.get("completion_tokens") or 0)
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            tcs = msg.get("tool_calls") or []
            asst_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if isinstance(msg.get("reasoning_content"), str) and msg.get("reasoning_content"):
                asst_entry["reasoning_content"] = msg["reasoning_content"]
            if tcs:
                asst_entry["tool_calls"] = tcs

            if not tcs:
                if cfg.l2.verify_before_exit and not pre_exit_nudged:
                    pre = assess_pre_exit_verification(
                        messages, min_tool_turns=cfg.l2.verify_min_turns, long_session_turns=12
                    )
                    if pre["should_nudge"]:
                        pre_exit_nudged = True
                        messages.append(asst_entry)
                        messages.append({"role": "user", "content": build_pre_exit_verification_prompt(pre)})
                        continue
                messages.append(asst_entry)
                break

            messages.append(asst_entry)
            for tc in tcs:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_a = fn.get("arguments") or "{}"
                try:
                    parsed_a = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                except Exception:
                    parsed_a = {}
                t_out = execute_workspace_tool(ws, tname, parsed_a, cfg)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"tc_{len(messages)}"),
                    "name": tname,
                    "content": t_out,
                })

        passed, judge_msg = (False, f"INFRA: {infra_error}") if infra_error else run_locked_judge(task, ws)

    signals = extract_agent_behavioral_signals(messages)
    return {
        "task_id": task.task_id,
        "category": task.category,
        "passed": passed,
        "infra_error": infra_error,
        "judge": judge_msg,
        "wall_s": round(time.monotonic() - t0, 2),
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "signals": signals,
    }


def aggregate_rollouts(results: list[dict[str, Any]], *, integrity_ok: bool = True) -> PracticeMetrics:
    """Aggregate per-task rollout results into SearchEvo PracticeMetrics."""
    total = len(results)
    infra = sum(1 for r in results if r.get("infra_error"))
    valid = [r for r in results if not r.get("infra_error")]
    n_valid = len(valid)
    passed = sum(1 for r in valid if r.get("passed"))
    denom = max(1, n_valid)

    def _mean(vals: list[float]) -> float:
        return sum(vals) / denom

    return PracticeMetrics(
        tasks_total=total,
        tasks_valid=n_valid,
        tasks_passed=passed,
        infra_errors=infra,
        pass_rate=passed / denom,
        avg_tool_calls=_mean([float(r["signals"]["l4"]["tool_calls_total"]) for r in valid]),
        avg_completion_tokens=_mean([float(r["completion_tokens"]) for r in valid]),
        avg_wall_s=_mean([float(r["wall_s"]) for r in valid]),
        tool_error_rate=_mean([float(r["signals"]["l4"]["tool_error_rate"]) for r in valid]),
        duplicate_read_ratio=_mean([float(r["signals"]["l4"]["duplicate_read_ratio"]) for r in valid]),
        redundant_command_ratio=_mean([float(r["signals"]["l4"]["redundant_command_ratio"]) for r in valid]),
        oversized_output_rate=_mean([1.0 if r["signals"]["l4"]["oversized_output_count"] > 0 else 0.0 for r in valid]),
        retry_loop_rate=_mean([1.0 if r["signals"]["l2"]["retry_loop"]["detected"] else 0.0 for r in valid]),
        edit_without_test_rate=_mean([1.0 if r["signals"]["l2"]["edit_without_test_streak"] >= 3 else 0.0 for r in valid]),
        premature_exit_rate=_mean([1.0 if r["signals"]["l2"]["pre_exit"]["should_nudge"] else 0.0 for r in valid]),
        unit_tests_ok=True,
        integrity_ok=integrity_ok,
    )


def evaluate_harness(
    tasks: list[PracticeTask],
    cfg: HarnessConfig,
    *,
    base_url: str,
    model: str,
    concurrency: int = 8,
    timeout_s: float = 300.0,
    temperature: float | None = None,
) -> tuple[PracticeMetrics, list[dict[str, Any]]]:
    """Run all practice tasks concurrently against `base_url` and aggregate metrics."""
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {
            ex.submit(
                run_task_rollout,
                t,
                cfg,
                base_url=base_url,
                model=model,
                timeout_s=timeout_s,
                temperature=temperature,
            ): t.task_id
            for t in tasks
        }
        for f in as_completed(futs):
            rows.append(f.result())
    rows.sort(key=lambda r: r["task_id"])
    return aggregate_rollouts(rows, integrity_ok=True), rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SearchEvo local Harness RSI runner (arXiv:2612.15230)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=None, help="Optional fixed sampling temperature (e.g. 0.0 for deterministic causal attribution)")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    ap.add_argument("--out-dir", default="./searchevo_out")
    ap.add_argument("--engine-sha", default="872b5a20")
    ap.add_argument("--check-suite-only", action="store_true")
    args = ap.parse_args(argv)

    integrity = verify_practice_suite_integrity()
    if not integrity["ok"]:
        print(f"[searchevo] M1/M2/M3 integrity check FAILED: {integrity}", file=sys.stderr)
        return 2
    print(f"[searchevo] M1/M2/M3 integrity OK: {integrity['total_tasks']} zero-overlap tasks verified (0/N unmod, N/N ref)", flush=True)
    if args.check_suite_only:
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = EvolutionLedger(args.ledger)
    tasks = build_practice_tasks()

    best_cfg = HarnessConfig(name="g0_baseline").with_layer_edit(
        "L1", {"reasoning_effort": args.reasoning_effort}, new_name="g0_baseline"
    )
    print(f"\n=== [G0] Evaluating baseline ({best_cfg.config_hash()}) on {len(tasks)} practice tasks ===", flush=True)
    best_metrics, g0_rows = evaluate_harness(
        tasks, best_cfg, base_url=args.base_url, model=args.model, concurrency=args.concurrency, temperature=args.temperature
    )
    verdict0, reason0 = gate_candidate(None, best_metrics)
    g0_entry = LedgerEntry(
        gen_id="se-g0",
        parent_id="root",
        target_layer="BASE",
        edit_key="baseline_g0",
        config_hash=best_cfg.config_hash(),
        diff_summary="Baseline unoptimized harness (L4/L3/L2/L1 defaults)",
        diagnosis_reason="Initial practice baseline",
        harness_config=best_cfg.to_dict(),
        metrics=best_metrics.to_dict(),
        gate_verdict=verdict0,
        gate_reason=reason0,
        engine_sha=args.engine_sha,
    )
    ledger.append(g0_entry)
    (out_dir / "g0_rollouts.json").write_text(json.dumps(g0_rows, indent=2), encoding="utf-8")
    print(f"[G0] {verdict0.upper()}: {reason0} | metrics={best_metrics.to_dict()}", flush=True)

    active_gen_id = g0_entry.gen_id
    for gen_idx in range(1, args.generations + 1):
        prop = propose_next_edit(best_cfg, best_metrics, ledger)
        if prop is None:
            print(f"[searchevo] Evolution converged cleanly after {gen_idx - 1} generations (no untried edits).", flush=True)
            break
        gen_id = f"se-g{gen_idx}"
        cand_cfg = best_cfg.with_layer_edit(prop.target_layer, prop.updates, new_name=f"g{gen_idx}_{prop.edit_key}")
        print(
            f"\n=== [G{gen_idx}] Layer {prop.target_layer} | {prop.edit_key} ({cand_cfg.config_hash()}) ===\n"
            f"    Diagnosis: {prop.diagnosis_reason}\n"
            f"    Edit:      {prop.diff_summary}",
            flush=True,
        )
        cand_metrics, rows = evaluate_harness(
            tasks, cand_cfg, base_url=args.base_url, model=args.model, concurrency=args.concurrency, temperature=args.temperature
        )
        verdict, reason = gate_candidate(best_metrics, cand_metrics)
        entry = LedgerEntry(
            gen_id=gen_id,
            parent_id=active_gen_id,
            target_layer=prop.target_layer,
            edit_key=prop.edit_key,
            config_hash=cand_cfg.config_hash(),
            diff_summary=prop.diff_summary,
            diagnosis_reason=prop.diagnosis_reason,
            harness_config=cand_cfg.to_dict(),
            metrics=cand_metrics.to_dict(),
            gate_verdict=verdict,
            gate_reason=reason,
            engine_sha=args.engine_sha,
        )
        ledger.append(entry)
        (out_dir / f"g{gen_idx}_{prop.edit_key}_rollouts.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"[G{gen_idx}] {verdict.upper()}: {reason} | metrics={cand_metrics.to_dict()}", flush=True)
        if verdict == "accept":
            best_cfg = cand_cfg
            best_metrics = cand_metrics
            active_gen_id = gen_id

    summary = {
        "best_gen_id": active_gen_id,
        "best_config_hash": best_cfg.config_hash(),
        "best_harness": best_cfg.to_dict(),
        "best_metrics": best_metrics.to_dict(),
        "vulcan_proxy_flags": best_cfg.to_vulcan_proxy_flags(),
    }
    (out_dir / "best_harness.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SearchEvo Best Evolved Harness ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
