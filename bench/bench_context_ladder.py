#!/usr/bin/env python3
"""Full Doubling Context Ladder: 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M (lossless FP16 KV).

Measures cold prefill tok/s, TTFT, decode tok/s AT each context depth, 3/3 multi-needle recall,
and RAM/Swap deltas with zero prompt-cache reuse.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

RUNGS = [
    ("16K", 16384),
    ("32K", 32768),
    ("64K", 65536),
    ("128K", 131072),
    ("256K", 262144),
    ("512K", 524288),
    ("1M", 998000),  # leaves generation + template + header headroom inside 1,048,576 ctx
]

PARAS = [
    "Telemetry batch report for sector alpha-nine: thermal envelope stabilized across unified memory banks while asynchronous DMA engines transferred telemetry frames over dual-rail optical interconnects without packet drops or ECC retries. ",
    "Distributed storage audit note: checksum verification across replicated NVMe partitions completed within nominal latency bounds, recording balanced queue depth and consistent sequential read throughput across all controller lanes. ",
    "Scheduler diagnostics entry: adaptive work-stealing queues maintained sub-millisecond dispatch jitter across twenty Armv9 compute cores while background memory compaction remained idle with zero swap activity detected. ",
    "Optical link health record: transceiver lane margins stayed above twelve decibels across both bidirectional ports, with link-layer flow control counters holding steady at zero pause frames during sustained burst transfers. ",
]


def read_mem_swap_mib() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0, 0
    info: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        k, v = line.split(":", 1)
        info[k.strip()] = int(v.strip().split()[0]) // 1024
    return info.get("MemAvailable", 0), info.get("SwapTotal", 0) - info.get("SwapFree", 0)


def calibrate_chars_per_tok(url: str, model: str) -> float:
    sample = "".join(PARAS[i % len(PARAS)] for i in range(40))
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": sample + "\nReply OK."}],
        "max_tokens": 2,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        obj = json.loads(r.read().decode("utf-8"))
    pt = obj["usage"]["prompt_tokens"]
    cpt = len(sample) / max(pt - 25, 1)
    print(f"Calibrated: sample={len(sample)} chars -> {pt} prompt tok ({cpt:.3f} chars/tok)", flush=True)
    return cpt


def build_prompt(label: str, target_toks: int, cpt: float) -> tuple[str, list[str]]:
    rng = random.Random(hash(label) & 0xFFFFFFFF)
    n1 = f"COBALT-{rng.randint(1000, 9999)}"
    n2 = f"AMBER-{rng.randint(1000, 9999)}"
    n3 = f"QUARTZ-{rng.randint(1000, 9999)}"
    salt = f"[COLD-RUN-ID-{label}-{int(time.time() * 1000)}]\n"
    target_chars = int(target_toks * cpt)
    block = "".join(PARAS)
    reps = max(1, target_chars // len(block))
    p10 = max(1, int(reps * 0.10))
    p50 = max(p10 + 1, int(reps * 0.50))
    p90 = max(p50 + 1, int(reps * 0.90))
    parts = [salt]
    for i in range(reps):
        if i == p10:
            parts.append(f"\nCRITICAL FACT ONE: The primary vault key is {n1}.\n")
        elif i == p50:
            parts.append(f"\nCRITICAL FACT TWO: The secondary relay code is {n2}.\n")
        elif i == p90:
            parts.append(f"\nCRITICAL FACT THREE: The tertiary beacon tag is {n3}.\n")
        parts.append(f"[{i}] ")
        parts.append(block)
    parts.append(
        "\n\nTask: First list the three exact critical codes (vault key, relay code, beacon tag) on the first line, "
        "then write a concise 90-word technical summary explaining why unified memory bandwidth matters for long-context MoE inference."
    )
    return "".join(parts), [n1, n2, n3]


def run_rung(url: str, model: str, label: str, target_toks: int, cpt: float, base_swap: int) -> dict:
    prompt, needles = build_prompt(label, target_toks, cpt)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    out_parts: list[str] = []
    usage: dict = {}
    timings: dict = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                c = (ch[0].get("delta") or {}).get("content") or ""
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    out_parts.append(c)
    total_s = time.perf_counter() - t0
    text = "".join(out_parts)
    hits = sum(1 for n in needles if n in text)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    ttft = ttft or total_s
    dec_s = max(total_s - ttft, 1e-3)
    pp_tps = pt / ttft if ttft > 0 else 0.0
    dec_tps = ct / dec_s if ct > 0 else 0.0
    mem_avail, swap_used = read_mem_swap_mib()
    swap_delta = max(0, swap_used - base_swap)
    row = {
        "rung": label,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(pp_tps, 1),
        "decode_tok_s": round(dec_tps, 1),
        "server_pp_tps": timings.get("prompt_per_second"),
        "server_dec_tps": timings.get("predicted_per_second"),
        "needles_found": hits,
        "needles_total": 3,
        "mem_avail_mib": mem_avail,
        "swap_delta_mib": swap_delta,
        "total_s": round(total_s, 2),
    }
    print(
        f"{label:4s} | pt={pt:7,d} | ttft={ttft:6.2f}s | pp={pp_tps:6.1f} tok/s | "
        f"dec={dec_tps:5.1f} tok/s (ct={ct:3d}) | needles={hits}/3 | "
        f"mem_avail={mem_avail/1024:4.1f}GiB | swap_delta=+{swap_delta}MiB",
        flush=True,
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="16K -> 1M doubling context ladder (lossless FP16 KV)")
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1/chat/completions")
    ap.add_argument("--model", default="Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")
    ap.add_argument("--rungs", default="16K,32K,64K,128K,256K,512K,1M")
    ap.add_argument("--out", default="results/context_ladder_16k_1m.json")
    args = ap.parse_args()

    wanted = {x.strip() for x in args.rungs.split(",") if x.strip()}
    selected = [r for r in RUNGS if r[0] in wanted]
    cpt = calibrate_chars_per_tok(args.url, args.model)
    _, base_swap = read_mem_swap_mib()
    rows = [run_rung(args.url, args.model, label, tgt, cpt, base_swap) for label, tgt in selected]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": args.model, "kv": "fp16", "max_context": 1048576, "rungs": rows}, indent=2), encoding="utf-8")
    tot_n = sum(r["needles_found"] for r in rows)
    print(f"\n=== DONE: {tot_n}/{len(rows)*3} NEEDLES, saved to {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
