#!/usr/bin/env python3
"""SearchEvo Bottom-Up Causal Signal Diagnoser (L4 -> L3 -> L2 -> L1).

Strict causal hierarchy from arXiv:2612.15230:
  1. L4 (Retrieval & Tool Surface): diagnose oversized noisy outputs, duplicate reads, high tool errors.
  2. L3 (Structured Evidence Memory): diagnose context growth / long-horizon drift -> epoch compaction + Evidence Pin.
  3. L2 (Loop Control & Stopping Gate): diagnose retry loops, blind edit streaks, unverified premature exits.
  4. L1 (Planning & Decomposition): evolved ONLY once L4, L3, and L2 signals are clean or exhausted.

Consults EvolutionLedger so no previously rejected edit or config_hash is ever repeated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .harness import HarnessConfig
from .ledger import EvolutionLedger, PracticeMetrics


@dataclass(frozen=True)
class DiagnosisResult:
    """Single-layer bottom-up causal diagnosis and candidate edit proposal."""

    target_layer: str
    edit_key: str
    diagnosis_reason: str
    updates: dict[str, Any]
    diff_summary: str


def diagnose_bottom_up(
    cfg: HarnessConfig,
    metrics: PracticeMetrics,
    *,
    tried_keys: set[str] | None = None,
    tried_hashes: set[str] | None = None,
) -> list[DiagnosisResult]:
    """Return ordered bottom-up candidate single-layer edits (L4 -> L3 -> L2 -> L1)."""
    seen_keys = set(tried_keys or ())
    seen_hashes = set(tried_hashes or ())
    proposals: list[DiagnosisResult] = []

    def _add(layer: str, key: str, reason: str, updates: dict[str, Any], summary: str) -> None:
        if key in seen_keys:
            return
        cand = cfg.with_layer_edit(layer, updates)
        if cand.config_hash() == cfg.config_hash() or cand.config_hash() in seen_hashes:
            return
        proposals.append(
            DiagnosisResult(
                target_layer=layer,
                edit_key=key,
                diagnosis_reason=reason,
                updates=updates,
                diff_summary=summary,
            )
        )

    # ---- L4: Retrieval & Tool Surface (always diagnosed FIRST) ----
    if not cfg.l4.enable_grep_tool and (metrics.duplicate_read_ratio >= 0.08 or metrics.avg_tool_calls >= 5.0):
        _add(
            "L4",
            "l4_enable_grep_tool",
            f"L4 retrieval signal: duplicate_read_ratio={metrics.duplicate_read_ratio:.2f}, avg_tools={metrics.avg_tool_calls:.1f}",
            {"enable_grep_tool": True},
            "Enable line-numbered workspace grep_files tool to avoid blind multi-file scanning",
        )
    if not cfg.l4.enable_batch_read and (metrics.avg_tool_calls >= 5.0 or metrics.duplicate_read_ratio >= 0.05):
        _add(
            "L4",
            "l4_enable_batch_read",
            f"L4 retrieval signal: avg_tools={metrics.avg_tool_calls:.1f} suggests serial file reads",
            {"enable_batch_read": True},
            "Enable batched read_files([paths...]) tool to inspect related files in a single turn",
        )
    if cfg.l4.output_guard_chars == 0 and (metrics.oversized_output_rate >= 0.10 or metrics.avg_completion_tokens >= 2000):
        _add(
            "L4",
            "l4_output_guard_6000",
            f"L4 output signal: oversized_output_rate={metrics.oversized_output_rate:.2f}",
            {"output_guard_chars": 6_000},
            "Bound noisy tool outputs to 6,000 chars (preserving head, tail, exit_code, and full tracebacks)",
        )

    # ---- L3: Structured Evidence Memory (diagnosed SECOND) ----
    if not cfg.l3.compact_context and (
        metrics.oversized_output_rate >= 0.05 or metrics.avg_tool_calls >= 6.0 or metrics.pass_rate < 1.0
    ):
        _add(
            "L3",
            "l3_enable_compaction",
            f"L3 memory signal: enable sticky epoch-watermark compaction (pass={metrics.pass_rate:.1%}, avg_tools={metrics.avg_tool_calls:.1f})",
            {"compact_context": True},
            "Enable sticky epoch-watermark lossless context compaction (preserves KV prefix & recent turns)",
        )
    if cfg.l3.compact_context and not cfg.l3.enable_evidence_pin:
        _add(
            "L3",
            "l3_enable_evidence_pin",
            f"L3 memory signal: attach deterministic Evidence Pin at compaction watermark (retry={metrics.retry_loop_rate:.2f})",
            {"enable_evidence_pin": True},
            "Enable L3 Deterministic Evidence Pin (files edited/read, last test status, falsified errors) at watermark",
        )

    # ---- L2: Loop Control & Stopping Gate (diagnosed THIRD) ----
    if not cfg.l2.anti_thrash and (
        metrics.retry_loop_rate > 0.0
        or metrics.redundant_command_ratio >= 0.10
        or metrics.edit_without_test_rate > 0.0
        or metrics.pass_rate < 1.0
    ):
        _add(
            "L2",
            "l2_enable_anti_thrash",
            f"L2 loop signal: retry_loop_rate={metrics.retry_loop_rate:.2f}, redundant_cmd={metrics.redundant_command_ratio:.2f}",
            {"anti_thrash": True},
            "Enable L2 Anti-Thrash loop-control redirect on repeated failing signatures & duplicate calls",
        )
    if not cfg.l2.verify_before_exit and (metrics.premature_exit_rate > 0.0 or metrics.pass_rate < 1.0):
        _add(
            "L2",
            "l2_enable_verify_before_exit",
            f"L2 stopping signal: premature_exit_rate={metrics.premature_exit_rate:.2f}, pass={metrics.pass_rate:.1%}",
            {"verify_before_exit": True},
            "Enable L2 pre-exit verification gate (blocks unverified edits or unresolved test failures on exit)",
        )

    # ---- L1: Planning & Decomposition (diagnosed LAST, strictly after L4/L3/L2) ----
    if cfg.l1.strategy == "baseline":
        _add(
            "L1",
            "l1_hypothesis_first",
            f"L1 planning refinement after L4/L3/L2 (pass={metrics.pass_rate:.1%}, avg_tools={metrics.avg_tool_calls:.1f})",
            {"strategy": "hypothesis_first"},
            "Adopt hypothesis-first planning discipline (inspect -> state root cause -> minimal fix -> verify)",
        )
    if cfg.l1.strategy in ("baseline", "hypothesis_first"):
        _add(
            "L1",
            "l1_edge_case_audit",
            f"L1 planning refinement for edge-case completeness (pass={metrics.pass_rate:.1%})",
            {"strategy": "edge_case_audit"},
            "Adopt edge-case audit planning discipline (verify boundary inputs & error paths before finishing)",
        )
    if cfg.l1.strategy != "minimal_tool_budget":
        _add(
            "L1",
            "l1_minimal_tool_budget",
            f"L1 efficiency refinement (avg_tools={metrics.avg_tool_calls:.1f})",
            {"strategy": "minimal_tool_budget"},
            "Adopt minimal-tool-budget planning discipline to eliminate redundant inspection turns",
        )

    return proposals


def propose_next_edit(
    cfg: HarnessConfig,
    metrics: PracticeMetrics,
    ledger: EvolutionLedger | None = None,
) -> DiagnosisResult | None:
    """Return the single highest-priority bottom-up edit not yet tried in `ledger`."""
    tried_keys = ledger.tried_edit_keys() if ledger is not None else set()
    tried_hashes = ledger.tried_config_hashes() if ledger is not None else set()
    cands = diagnose_bottom_up(cfg, metrics, tried_keys=tried_keys, tried_hashes=tried_hashes)
    return cands[0] if cands else None
