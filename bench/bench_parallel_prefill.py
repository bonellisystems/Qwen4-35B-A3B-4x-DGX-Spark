#!/usr/bin/env python3
"""Parallel Cold Prefill Sweep across 2x or 4x DGX Sparks (16K -> 32K -> 64K -> 128K per Spark).

Sends a unique salted cold prompt with an embedded needle simultaneously to every backend Spark,
measuring aggregate cold prefill tok/s and verifying 100% needle recall across all Sparks.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench_context_ladder import PARAS, calibrate_chars_per_tok

RUNGS = [("16K", 16384), ("32K", 32768), ("64K", 65536), ("128K", 131072)]


def build_cold_prompt(label: str, idx: int, target_toks: int, cpt: float) -> tuple[str, str]:
    rng = random.Random((hash(f"{label}-{idx}") & 0xFFFFFFFF))
    needle = f"SPARK{idx+1}-{rng.randint(10000, 99999)}"
    salt = f"[PARALLEL-COLD-{label}-NODE{idx+1}-{int(time.time() * 1000)}]\n"
    block = "".join(PARAS)
    reps = max(1, int(target_toks * cpt) // len(block))
    mid = reps // 2
    parts = [salt]
    for i in range(reps):
        if i == mid:
            parts.append(f"\nCRITICAL CODE: The cluster beacon for this node is {needle}.\n")
        parts.append(f"[{i}] ")
        parts.append(block)
    parts.append("\nReply ONLY with the exact critical cluster beacon code.")
    return "".join(parts), needle


def run_one(url: str, model: str, label: str, idx: int, target_toks: int, cpt: float) -> dict:
    prompt, needle = build_cold_prompt(label, idx, target_toks, cpt)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        obj = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = (((obj.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    pt = int((obj.get("usage") or {}).get("prompt_tokens", 0))
    return {"pt": pt, "ok": needle in txt, "dt": dt}


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel Cold Prefill Sweep across 2x or 4x DGX Sparks")
    ap.add_argument("--backends", required=True, help="Comma-separated backend URLs (e.g. 2 or 4 Sparks)")
    ap.add_argument("--model", default="Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")
    ap.add_argument("--rungs", default="16K,32K,64K,128K")
    ap.add_argument("--out", default="results/parallel_prefill.json")
    args = ap.parse_args()

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    wanted = {x.strip() for x in args.rungs.split(",") if x.strip()}
    selected = [r for r in RUNGS if r[0] in wanted]
    cpt = calibrate_chars_per_tok(f"{backends[0].rstrip('/')}/v1/chat/completions", args.model)

    rows = []
    for label, tgt in selected:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(backends)) as ex:
            res = list(ex.map(lambda p: run_one(p[1], args.model, label, p[0], tgt, cpt), enumerate(backends)))
        wall = time.perf_counter() - t0
        tot_pt = sum(r["pt"] for r in res)
        hits = sum(1 for r in res if r["ok"])
        agg = tot_pt / wall if wall > 0 else 0.0
        row = {
            "rung": label,
            "total_pt": tot_pt,
            "per_spark_pt": tot_pt // max(len(backends), 1),
            "wall_s": round(wall, 2),
            "agg_pp_tok_s": round(agg, 1),
            "recall": f"{hits}/{len(backends)}",
        }
        rows.append(row)
        print(
            f"{len(backends)}x Parallel {label:4s} | total_pt={tot_pt:7,d} ({row['per_spark_pt']:,d}/spark) | "
            f"wall={wall:5.2f}s | agg_pp={agg:8.1f} tok/s | recall={row['recall']}",
            flush=True,
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
