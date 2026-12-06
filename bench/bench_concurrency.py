#!/usr/bin/env python3
"""Sweep concurrent streams up to max engine capacity (64/Spark) measuring agg tok/s,
per-stream tok/s, p50/p95 TTFT, burst-SLO pass (p95 TTFT < 2.0s & per-stream >= 15 tok/s), and errors."""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def one_stream(url: str, model: str, idx: int, max_tok: int = 256) -> dict:
    prompt = f"Write a clean, well-structured Python class implementing an AVL balanced binary search tree with insert and search (variant #{idx}). Return only Python code."
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    toks = 0
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                obj = json.loads(line[6:])
                if obj.get("usage") and obj["usage"].get("completion_tokens"):
                    toks = obj["usage"]["completion_tokens"]
                ch = obj.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content") and ttft is None:
                    ttft = time.perf_counter() - t0
        dt = time.perf_counter() - t0
        return {"ok": toks > 0, "toks": toks, "ttft": ttft or dt, "dt": dt}
    except Exception as e:
        return {"ok": False, "toks": 0, "ttft": 999.0, "dt": time.perf_counter() - t0, "err": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Concurrent stream capacity sweep (1x / 2x / 4x DGX Spark)")
    ap.add_argument("--backends", default="http://127.0.0.1:8091", help="Comma-separated backend URLs")
    ap.add_argument("--model", default="Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")
    ap.add_argument("--levels", default="1,2,4,8,12,16,32,48,64")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="results/concurrency_sweep.json")
    args = ap.parse_args()

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    levels = [int(x) for x in args.levels.split(",") if x.strip()]

    rows = []
    for c in levels:
        tasks = [(backends[i % len(backends)], i) for i in range(c)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            res = list(ex.map(lambda x: one_stream(x[0], args.model, x[1], args.max_tokens), tasks))
        wall = time.perf_counter() - t0
        ok_res = [r for r in res if r["ok"]]
        errs = len(res) - len(ok_res)
        tot_tok = sum(r["toks"] for r in ok_res)
        agg = tot_tok / wall if wall > 0 else 0.0
        per_stream_wall = agg / c if c > 0 else 0.0
        per_stream_dec = sum(r["toks"] / max(r["dt"] - r["ttft"], 1e-3) for r in ok_res) / max(len(ok_res), 1)
        ttfts = [r["ttft"] for r in ok_res]
        p50 = percentile(ttfts, 50)
        p95 = percentile(ttfts, 95)
        slo_ok = (errs == 0) and (p95 < 2.0) and (per_stream_wall >= 15.0)
        row = {
            "concurrency": c,
            "ok": len(ok_res),
            "errors": errs,
            "total_tokens": tot_tok,
            "wall_s": round(wall, 2),
            "agg_tok_s": round(agg, 1),
            "per_stream_wall_tok_s": round(per_stream_wall, 2),
            "per_stream_dec_tok_s": round(per_stream_dec, 2),
            "p50_ttft_s": round(p50, 3),
            "p95_ttft_s": round(p95, 3),
            "slo_pass": slo_ok,
        }
        rows.append(row)
        print(
            f"c={c:3d} | ok={len(ok_res):3d}/{c:3d} | agg={agg:7.1f} tok/s | "
            f"per_stream={per_stream_wall:5.2f} (dec {per_stream_dec:5.2f}) tok/s | "
            f"p50={p50:5.2f}s p95={p95:5.2f}s | SLO={'PASS' if slo_ok else 'FAIL'}",
            flush=True,
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"backends": backends, "model": args.model, "max_tokens": args.max_tokens, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
