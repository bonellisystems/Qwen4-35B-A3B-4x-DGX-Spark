#!/usr/bin/env python3
"""SearchEvo Evolution Ledger (sim/evolution_ledger.jsonl) and Strict 3-State Gate.

Every harness evolution candidate is evaluated through a strict 3-state gate:
  - INVALIDATE: Infra/timeout/sandbox fault -> discard score, do not advance, log root cause.
  - ACCEPT:     Unit/integrity tests pass AND either:
                  (a) practice pass_rate improves without tool-call blowup (<= 1.25x), OR
                  (b) practice pass_rate stays >= parent AND avg_tool_calls or avg_tokens drops >= 15%.
  - REJECT:     Otherwise -> keep parent active and record rationale so future gens never retry it.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from sim.sim_memory import audit_opsec  # noqa: E402

VALID_GATE_VERDICTS: frozenset[str] = frozenset({"accept", "reject", "invalidate"})
DEFAULT_LEDGER_PATH: Path = _REPO_ROOT / "sim" / "evolution_ledger.jsonl"


@dataclass
class PracticeMetrics:
    """Aggregated practice-split rollout metrics for one candidate harness."""

    tasks_total: int
    tasks_valid: int
    tasks_passed: int
    infra_errors: int
    pass_rate: float
    avg_tool_calls: float
    avg_completion_tokens: float
    avg_wall_s: float
    tool_error_rate: float
    duplicate_read_ratio: float
    redundant_command_ratio: float
    oversized_output_rate: float
    retry_loop_rate: float
    edit_without_test_rate: float
    premature_exit_rate: float
    unit_tests_ok: bool = True
    integrity_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks_total": self.tasks_total,
            "tasks_valid": self.tasks_valid,
            "tasks_passed": self.tasks_passed,
            "infra_errors": self.infra_errors,
            "pass_rate": round(self.pass_rate, 4),
            "avg_tool_calls": round(self.avg_tool_calls, 2),
            "avg_completion_tokens": round(self.avg_completion_tokens, 1),
            "avg_wall_s": round(self.avg_wall_s, 2),
            "tool_error_rate": round(self.tool_error_rate, 4),
            "duplicate_read_ratio": round(self.duplicate_read_ratio, 4),
            "redundant_command_ratio": round(self.redundant_command_ratio, 4),
            "oversized_output_rate": round(self.oversized_output_rate, 4),
            "retry_loop_rate": round(self.retry_loop_rate, 4),
            "edit_without_test_rate": round(self.edit_without_test_rate, 4),
            "premature_exit_rate": round(self.premature_exit_rate, 4),
            "unit_tests_ok": self.unit_tests_ok,
            "integrity_ok": self.integrity_ok,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PracticeMetrics":
        return cls(
            tasks_total=int(d.get("tasks_total", 0)),
            tasks_valid=int(d.get("tasks_valid", 0)),
            tasks_passed=int(d.get("tasks_passed", 0)),
            infra_errors=int(d.get("infra_errors", 0)),
            pass_rate=float(d.get("pass_rate", 0.0)),
            avg_tool_calls=float(d.get("avg_tool_calls", 0.0)),
            avg_completion_tokens=float(d.get("avg_completion_tokens", 0.0)),
            avg_wall_s=float(d.get("avg_wall_s", 0.0)),
            tool_error_rate=float(d.get("tool_error_rate", 0.0)),
            duplicate_read_ratio=float(d.get("duplicate_read_ratio", 0.0)),
            redundant_command_ratio=float(d.get("redundant_command_ratio", 0.0)),
            oversized_output_rate=float(d.get("oversized_output_rate", 0.0)),
            retry_loop_rate=float(d.get("retry_loop_rate", 0.0)),
            edit_without_test_rate=float(d.get("edit_without_test_rate", 0.0)),
            premature_exit_rate=float(d.get("premature_exit_rate", 0.0)),
            unit_tests_ok=bool(d.get("unit_tests_ok", True)),
            integrity_ok=bool(d.get("integrity_ok", True)),
        )


def gate_candidate(
    parent: PracticeMetrics | None,
    cand: PracticeMetrics,
    *,
    min_valid_ratio: float = 0.90,
    min_efficiency_gain: float = 0.15,
    max_tool_blowup_on_iq_lift: float = 1.25,
) -> tuple[str, str]:
    """SearchEvo 3-State Gate: returns (verdict, rationale) in {'accept', 'reject', 'invalidate'}."""
    if cand.tasks_total <= 0:
        return "invalidate", "no practice tasks executed"
    valid_ratio = cand.tasks_valid / cand.tasks_total
    if cand.infra_errors > 0 and valid_ratio < min_valid_ratio:
        return (
            "invalidate",
            f"infra instability: {cand.infra_errors} infra error(s), valid={cand.tasks_valid}/{cand.tasks_total} "
            f"(< {min_valid_ratio:.0%})",
        )
    if not cand.unit_tests_ok or not cand.integrity_ok:
        return "reject", f"failed safety gate (unit_tests_ok={cand.unit_tests_ok}, integrity_ok={cand.integrity_ok})"

    if parent is None:
        return "accept", f"baseline G0 established: pass={cand.pass_rate:.1%}, avg_tools={cand.avg_tool_calls:.2f}"

    dp = cand.pass_rate - parent.pass_rate
    tool_ratio = (cand.avg_tool_calls / parent.avg_tool_calls) if parent.avg_tool_calls > 0 else 1.0
    tok_ratio = (
        (cand.avg_completion_tokens / parent.avg_completion_tokens)
        if parent.avg_completion_tokens > 0
        else 1.0
    )

    # Case 1: strict intelligence lift without excessive tool blowup
    if dp >= 1e-6:
        if tool_ratio <= max_tool_blowup_on_iq_lift:
            return (
                "accept",
                f"IQ lift +{dp*100:.2f} pp ({parent.pass_rate:.1%}->{cand.pass_rate:.1%}), "
                f"tools {parent.avg_tool_calls:.2f}->{cand.avg_tool_calls:.2f} ({tool_ratio:.2f}x)",
            )
        return (
            "reject",
            f"IQ lift +{dp*100:.2f} pp negated by tool blowup ({tool_ratio:.2f}x > {max_tool_blowup_on_iq_lift:.2f}x)",
        )

    # Case 2: equal IQ + meaningful tool-call or token reduction (>= 15%)
    if abs(dp) < 1e-6:
        tool_drop = 1.0 - tool_ratio
        tok_drop = 1.0 - tok_ratio
        if tool_drop >= min_efficiency_gain or tok_drop >= min_efficiency_gain:
            return (
                "accept",
                f"equal IQ ({cand.pass_rate:.1%}) with efficiency win: "
                f"tools {tool_drop*100:+.1f}% ({parent.avg_tool_calls:.2f}->{cand.avg_tool_calls:.2f}), "
                f"tokens {tok_drop*100:+.1f}%",
            )
        return (
            "reject",
            f"equal IQ ({cand.pass_rate:.1%}) without >= {min_efficiency_gain:.0%} efficiency gain "
            f"(tools {tool_drop*100:+.1f}%, tokens {tok_drop*100:+.1f}%)",
        )

    # Case 3: IQ regression -> strictly reject
    return (
        "reject",
        f"IQ regression {dp*100:+.2f} pp ({parent.pass_rate:.1%}->{cand.pass_rate:.1%})",
    )


@dataclass
class LedgerEntry:
    """One append-only record in sim/evolution_ledger.jsonl."""

    gen_id: str
    parent_id: str
    target_layer: str
    edit_key: str
    config_hash: str
    diff_summary: str
    diagnosis_reason: str
    harness_config: dict[str, Any]
    metrics: dict[str, Any]
    gate_verdict: str
    gate_reason: str
    model: str = "Qwen4-35B-A3B"
    engine_sha: str = "872b5a20"
    timestamp: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())

    def validate(self, *, check_opsec: bool = True) -> list[str]:
        errs: list[str] = []
        for f in ("gen_id", "target_layer", "edit_key", "config_hash", "diff_summary", "gate_reason", "timestamp"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v.strip():
                errs.append(f"missing required field: {f}")
        if self.gate_verdict not in VALID_GATE_VERDICTS:
            errs.append(f"invalid gate_verdict: {self.gate_verdict!r}")
        if check_opsec:
            hits = audit_opsec(json.dumps(self.to_dict(), ensure_ascii=False))
            if hits:
                errs.append(f"opsec hits: {', '.join(hits)}")
        return errs

    def to_dict(self) -> dict[str, Any]:
        return {
            "gen_id": self.gen_id,
            "parent_id": self.parent_id,
            "target_layer": self.target_layer,
            "edit_key": self.edit_key,
            "config_hash": self.config_hash,
            "diff_summary": self.diff_summary,
            "diagnosis_reason": self.diagnosis_reason,
            "harness_config": self.harness_config,
            "metrics": self.metrics,
            "gate_verdict": self.gate_verdict,
            "gate_reason": self.gate_reason,
            "model": self.model,
            "engine_sha": self.engine_sha,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LedgerEntry":
        return cls(
            gen_id=str(d.get("gen_id", "")),
            parent_id=str(d.get("parent_id", "")),
            target_layer=str(d.get("target_layer", "")),
            edit_key=str(d.get("edit_key", "")),
            config_hash=str(d.get("config_hash", "")),
            diff_summary=str(d.get("diff_summary", "")),
            diagnosis_reason=str(d.get("diagnosis_reason", "")),
            harness_config=dict(d.get("harness_config") or {}),
            metrics=dict(d.get("metrics") or {}),
            gate_verdict=str(d.get("gate_verdict", "")),
            gate_reason=str(d.get("gate_reason", "")),
            model=str(d.get("model", "Qwen4-35B-A3B")),
            engine_sha=str(d.get("engine_sha", "872b5a20")),
            timestamp=str(d.get("timestamp", "")),
        )


class EvolutionLedger:
    """Append-only JSONL ledger preventing SearchEvo from repeating rejected edits."""

    def __init__(self, path: Path | str = DEFAULT_LEDGER_PATH):
        self.path = Path(path)

    def load_all(self) -> list[LedgerEntry]:
        if not self.path.is_file():
            return []
        entries: list[LedgerEntry] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if not ln:
                continue
            entries.append(LedgerEntry.from_dict(json.loads(ln)))
        return entries

    def append(self, entry: LedgerEntry, *, check_opsec: bool = True) -> LedgerEntry:
        errs = entry.validate(check_opsec=check_opsec)
        if errs:
            raise ValueError(f"LedgerEntry validation failed ({entry.gen_id}): {'; '.join(errs)}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return entry

    def tried_edit_keys(self, *, parent_hash: str | None = None) -> set[str]:
        """Return edit keys already attempted (accepted or rejected; invalidated runs may retry)."""
        out: set[str] = set()
        for e in self.load_all():
            if e.gate_verdict == "invalidate":
                continue
            if parent_hash is None or e.parent_id == parent_hash:
                out.add(e.edit_key)
        return out

    def tried_config_hashes(self) -> set[str]:
        return {e.config_hash for e in self.load_all() if e.gate_verdict != "invalidate"}

    def latest_accepted(self) -> LedgerEntry | None:
        acc = [e for e in self.load_all() if e.gate_verdict == "accept"]
        return acc[-1] if acc else None
