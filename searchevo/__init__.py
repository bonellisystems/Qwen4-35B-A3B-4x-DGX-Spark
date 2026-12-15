"""SearchEvo Harness RSI (arXiv:2612.15230) for 100% stock Qwen4-35B-A3B on DGX Spark.

Implements the 7-layer SearchEvo decomposition:
  - 3 Locked Evaluation Layers (M1 isolated sandbox, M2 anti-leakage gateway, M3 deterministic judge)
  - 4 Causally Ordered Evolvable Execution Layers (L4 Tools -> L3 Evidence Memory -> L2 Loop Control -> L1 Planning)
  - Practice-Only Bottom-Up Evolution Loop + Evolution Ledger + Strict 3-State Gate (accept / reject / invalidate)

Zero model weights are modified. Zero benchmark overlap with VulcanBench or OpenLLMs IQ v1.
"""
from __future__ import annotations

from .harness import HarnessConfig, L1PlanningConfig, L2LoopConfig, L3MemoryConfig, L4ToolsConfig
from .ledger import EvolutionLedger, LedgerEntry, gate_candidate
from .diagnose import DiagnosisResult, diagnose_bottom_up, propose_next_edit

__all__ = [
    "DiagnosisResult",
    "EvolutionLedger",
    "HarnessConfig",
    "L1PlanningConfig",
    "L2LoopConfig",
    "L3MemoryConfig",
    "L4ToolsConfig",
    "LedgerEntry",
    "diagnose_bottom_up",
    "gate_candidate",
    "propose_next_edit",
]
