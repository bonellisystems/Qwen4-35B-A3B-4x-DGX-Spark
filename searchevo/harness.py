#!/usr/bin/env python3
"""SearchEvo 4-Layer Evolvable Agent Harness Configuration (L4 -> L3 -> L2 -> L1).

All layers are strictly task-agnostic software-engineering controls around a frozen
stock Qwen4-35B-A3B backbone. Every candidate harness hashes deterministically and
supports single-layer edits for clean causal attribution.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

VALID_LAYERS: tuple[str, ...] = ("L4", "L3", "L2", "L1")


@dataclass(frozen=True)
class L4ToolsConfig:
    """L4: Retrieval & Repo Tool Surface."""

    output_guard_chars: int = 0          # 0 = raw unbounded stdout; e.g. 6000 bounds noisy tool dumps
    enable_batch_read: bool = False      # Enables read_files([paths...]) multi-file retrieval in 1 turn
    enable_grep_tool: bool = False       # Enables ripgrep-style line-numbered search across workspace
    preserve_exact_tracebacks: bool = True
    max_file_read_lines: int = 250


@dataclass(frozen=True)
class L3MemoryConfig:
    """L3: Structured Evidence Memory & Epoch-Watermark Compaction."""

    compact_context: bool = False
    trigger_tokens: int = 64_000
    trigger_tool_msgs: int = 16
    keep_recent_turns: int = 8
    max_old_tool_chars: int = 1_200
    enable_evidence_pin: bool = False
    evidence_pin_max_chars: int = 1_600
    preserve_recent_failure_tools: int = 2


@dataclass(frozen=True)
class L2LoopConfig:
    """L2: Loop Control, Anti-Thrash Pivot, and Pre-Exit Verification Gate."""

    anti_thrash: bool = False
    anti_thrash_retry_threshold: int = 2
    anti_thrash_dup_threshold: int = 2
    anti_thrash_max_redirects: int = 3
    verify_before_exit: bool = False
    verify_min_turns: int = 2
    max_turns: int = 24


@dataclass(frozen=True)
class L1PlanningConfig:
    """L1: Task Planning & Decomposition Policy (evolved only after L4/L3/L2 stabilize)."""

    strategy: str = "baseline"  # baseline | hypothesis_first | minimal_tool_budget | edge_case_audit
    reasoning_effort: str = "high"  # low | high | xhigh


@dataclass(frozen=True)
class HarnessConfig:
    """Complete 4-layer evolvable execution harness."""

    name: str = "g0_baseline"
    l4: L4ToolsConfig = field(default_factory=L4ToolsConfig)
    l3: L3MemoryConfig = field(default_factory=L3MemoryConfig)
    l2: L2LoopConfig = field(default_factory=L2LoopConfig)
    l1: L1PlanningConfig = field(default_factory=L1PlanningConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarnessConfig":
        return cls(
            name=str(data.get("name", "custom")),
            l4=L4ToolsConfig(**dict(data.get("l4") or {})),
            l3=L3MemoryConfig(**dict(data.get("l3") or {})),
            l2=L2LoopConfig(**dict(data.get("l2") or {})),
            l1=L1PlanningConfig(**dict(data.get("l1") or {})),
        )

    def config_hash(self) -> str:
        """Deterministic SHA-256 fingerprint of all 4 layer parameters (ignoring display name)."""
        payload = {
            "l4": asdict(self.l4),
            "l3": asdict(self.l3),
            "l2": asdict(self.l2),
            "l1": asdict(self.l1),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def with_layer_edit(self, layer: str, updates: dict[str, Any], *, new_name: str | None = None) -> "HarnessConfig":
        """Return a new HarnessConfig modifying strictly ONE causal layer."""
        if layer not in VALID_LAYERS:
            raise ValueError(f"Invalid layer {layer!r}; expected one of {VALID_LAYERS}")
        d = self.to_dict()
        key = layer.lower()
        cur = dict(d[key])
        for k, v in updates.items():
            if k not in cur:
                raise ValueError(f"Unknown field {k!r} for layer {layer}")
            cur[k] = v
        d[key] = cur
        if new_name is not None:
            d["name"] = new_name
        return HarnessConfig.from_dict(d)

    def build_system_prompt(self) -> str:
        """Compile a strictly task-agnostic system prompt reflecting active L4/L3/L2/L1 settings."""
        parts = [
            "You are a precision software engineer working inside a local workspace using the provided tools.",
            "Solve the user's task directly, verify your changes against tests/behavior, and finish cleanly.",
        ]
        # L4 retrieval surface guidance
        l4_bits: list[str] = []
        if self.l4.enable_batch_read:
            l4_bits.append("Use read_files to inspect multiple related files in one call instead of serial reads.")
        if self.l4.enable_grep_tool:
            l4_bits.append("Use grep_files to jump directly to exact symbol definitions or error strings before reading large files.")
        if l4_bits:
            parts.append("Tool discipline: " + " ".join(l4_bits))

        # L1 planning policy (purely general software engineering)
        strat = self.l1.strategy
        if strat == "hypothesis_first":
            parts.append(
                "Engineering discipline: Before editing any file, inspect the relevant files and failing output once, "
                "form one explicit root-cause hypothesis, apply a minimal targeted fix, and run verification immediately."
            )
        elif strat == "minimal_tool_budget":
            parts.append(
                "Efficiency discipline: Minimize total tool calls. Never re-read an unchanged file or re-run an identical "
                "command without first changing code. Combine related edits cleanly and verify once per hypothesis."
            )
        elif strat == "edge_case_audit":
            parts.append(
                "Verification discipline: Inspect all related modules first, form a root-cause hypothesis, apply a clean fix, "
                "then explicitly check boundary inputs, empty/zero/negative edge cases, error paths, and full spec compliance "
                "before returning your final response."
            )
        return "\n\n".join(parts)

    def to_vulcan_proxy_flags(self) -> list[str]:
        """Translate evolved L3/L2/L1 controls into CLI flags for scripts/vulcan_proxy.py (zero-shot transfer)."""
        flags: list[str] = ["--reasoning-effort", self.l1.reasoning_effort]
        if self.l1.strategy in ("hypothesis_first", "edge_case_audit"):
            flags.extend(["--l1-strategy", self.l1.strategy])
        if self.l3.compact_context:
            flags.extend([
                "--compact-context",
                "--compact-trigger-tokens", str(max(180_000, self.l3.trigger_tokens)),
                "--compact-trigger-tool-msgs", str(max(80, self.l3.trigger_tool_msgs)),
                "--compact-keep-turns", str(max(25, self.l3.keep_recent_turns)),
                "--compact-max-tool-chars", str(self.l3.max_old_tool_chars),
            ])
            if self.l3.enable_evidence_pin:
                flags.append("--evidence-pin")
        if self.l2.anti_thrash:
            flags.extend([
                "--anti-thrash",
                "--anti-thrash-max-redirects", str(self.l2.anti_thrash_max_redirects),
            ])
        if self.l2.verify_before_exit:
            flags.append("--verify-before-exit")
        return flags
