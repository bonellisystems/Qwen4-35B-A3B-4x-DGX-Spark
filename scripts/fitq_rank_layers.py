#!/usr/bin/env python3
"""Parse a Morrowmake/fitq `sensitivity.json` (`fitq-sensitivity/1`) and rank MoE layers
for lossless Q8_0 promotion inside a hybrid NVFP4 + Top-K Q8_0 Basalt pack.

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_LAYER_RE = re.compile(r"(?:^|[._])(?:L|layers?\.)(\d+)(?:[._]|$)", re.IGNORECASE)


def _pick_width(curve: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    for k in candidates:
        if k in curve and curve[k] is not None:
            return float(curve[k])
    return None


def rank_expert_layers(doc: dict[str, Any], *, n_layers: int | None = None) -> list[dict[str, Any]]:
    """Compute per-layer expert KL reduction ΔKL(4-bit -> 8-bit) from a fitq sensitivity doc."""
    units = doc.get("units") or {}
    layer_gains = doc.get("layer_gains") or {}
    per_layer: dict[int, dict[str, Any]] = {}

    for uid, curve in units.items():
        if not isinstance(curve, dict):
            continue
        ul = uid.lower()
        if "expert" not in ul or "shared_expert" in ul:
            continue
        m = _LAYER_RE.search(uid)
        if not m:
            continue
        lidx = int(m.group(1))
        kl4 = _pick_width(curve, ("4", "t4", "4.0", "3.5", "t3p5"))
        kl8 = _pick_width(curve, ("8", "plain8", "int8row", "exact"))
        if kl4 is None:
            continue
        kl8_val = float(kl8) if kl8 is not None else 0.0
        delta_kl = max(0.0, float(kl4) - kl8_val)

        entry = per_layer.setdefault(
            lidx,
            {
                "layer": lidx,
                "delta_kl_4_to_8": 0.0,
                "kl_4bit": 0.0,
                "kl_8bit": 0.0,
                "layer_gain": float(layer_gains.get(str(lidx), 1.0)),
                "units": [],
            },
        )
        entry["delta_kl_4_to_8"] += delta_kl
        entry["kl_4bit"] += float(kl4)
        entry["kl_8bit"] += kl8_val
        entry["units"].append(uid)

    if n_layers is not None:
        for lidx in range(n_layers):
            per_layer.setdefault(
                lidx,
                {
                    "layer": lidx,
                    "delta_kl_4_to_8": 0.0,
                    "kl_4bit": 0.0,
                    "kl_8bit": 0.0,
                    "layer_gain": float(layer_gains.get(str(lidx), 1.0)),
                    "units": [],
                },
            )

    ranked = sorted(
        per_layer.values(),
        key=lambda x: (-x["delta_kl_4_to_8"], -x["kl_4bit"], x["layer"]),
    )
    total_delta = sum(x["delta_kl_4_to_8"] for x in ranked) or 1e-12
    cum = 0.0
    for rank_i, row in enumerate(ranked, 1):
        cum += row["delta_kl_4_to_8"]
        row["rank"] = rank_i
        row["share_pct"] = round(100.0 * row["delta_kl_4_to_8"] / total_delta, 2)
        row["cum_share_pct"] = round(100.0 * cum / total_delta, 2)
        row["delta_kl_4_to_8"] = round(row["delta_kl_4_to_8"], 8)
        row["kl_4bit"] = round(row["kl_4bit"], 8)
        row["kl_8bit"] = round(row["kl_8bit"], 8)
    return ranked


def select_top_k_layers(ranked: list[dict[str, Any]], k: int) -> list[int]:
    """Return sorted physical layer indices of the top-K most sensitive MoE layers."""
    return sorted(int(r["layer"]) for r in ranked[: max(0, int(k))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rank Qwen4 MoE layers from fitq sensitivity.json for Hybrid NVFP4+Q8_0")
    ap.add_argument("sensitivity_json", help="Path to fitq sensitivity.json")
    ap.add_argument("--top-k", type=int, default=6, help="Number of MoE layers to promote to Q8_0 (default: 6)")
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.sensitivity_json).read_text(encoding="utf-8"))
    ranked = rank_expert_layers(doc, n_layers=args.n_layers)
    top_layers = select_top_k_layers(ranked, args.top_k)

    print(f"Ranked {len(ranked)} MoE layers from {args.sensitivity_json}:")
    print(f"{'Rank':>4}  {'Layer':>5}  {'dKL(4->8)':>12}  {'Share%':>7}  {'Cum%':>7}  {'Gain':>8}")
    for r in ranked[: max(12, args.top_k)]:
        mark = "*" if r["layer"] in top_layers else " "
        print(
            f"{r['rank']:>4}{mark} {r['layer']:>5}  {r['delta_kl_4_to_8']:>12.6f}  "
            f"{r['share_pct']:>6.2f}%  {r['cum_share_pct']:>6.2f}%  {r['layer_gain']:>8.3f}"
        )
    cum_top = ranked[min(args.top_k, len(ranked)) - 1]["cum_share_pct"] if (ranked and args.top_k > 0) else 0.0
    print(f"\nTop-{args.top_k} Q8_0 layers ({cum_top:.2f}% of expert KL): {','.join(map(str, top_layers))}")
    if args.json_out:
        out = {
            "source": str(args.sensitivity_json),
            "top_k": args.top_k,
            "q8_layers": top_layers,
            "cum_kl_share_pct": cum_top,
            "ranked": ranked,
        }
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
