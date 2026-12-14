#!/usr/bin/env python3
"""8-Repo Distinct-Session Multi-Turn Prefix Cache Benchmark (Apples-to-Apples vs agent_cache.py).

Simulates 8 completely distinct coding repositories x 6 multi-turn coding sessions (48/48 turns):
  - Repo 0: C++20 Multi-Reactor epoll HTTP/SSE Proxy
  - Repo 1: CUDA Blackwell NVFP4 Fused GEMM Kernel
  - Repo 2: Rust Raft Consensus & Log Replication Engine
  - Repo 3: Go High-Throughput gRPC Load Balancer
  - Repo 4: Python Asyncio Distributed Task Scheduler
  - Repo 5: TypeScript Incremental AST Compiler & Type Checker
  - Repo 6: Linux eBPF XDP Packet Filter & Rate Limiter
  - Repo 7: PostgreSQL-style Cost-Based SQL Query Planner

Each repo has an independent ~4,000-token codebase context (zero cross-repo boilerplate) and
runs 6 consecutive multi-turn coding turns (Turn 1 cold prefill + Turns 2..6 follow-up turns
extending conversation history), interleaved round-robin across all 8 distinct repos OR
sequential per-repo (--mode interleaved|sequential; default: interleaved to prove all 8 distinct
repo KV checkpoints stay resident simultaneously without LRU thrashing!).

Reports:
  - Valid answers (48/48)
  - Follow-up KV cache hits (40/40) and exact cached_tokens / prompt_tokens ratio
  - First-turn (cold) median TTFT
  - Follow-up median & nearest-rank p95 TTFT
  - Total wall time & decode tok/s

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import statistics
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any


def nearest_rank_pct(vals: list[float], pct: float) -> float:
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


def _generate_repo_context(repo_idx: int, name: str, lang: str, domain_terms: list[str], fns_per_mod: int = 12, run_nonce: str = "") -> str:
    """Generate a distinct, realistic multi-file repository snapshot."""
    nonce_tag = f", run={run_nonce}" if run_nonce else ""
    parts = [
        f"You are a senior {lang} systems engineer maintaining repository `{name}` (repo_id={repo_idx}{nonce_tag}).",
        "Answer every engineering question concisely (2-4 sentences) referencing exact symbol names and line details from the repository below.",
        f"\n# Repository: {name}\n",
    ]
    modules = ["core", "scheduler", "transport", "storage", "metrics", "recovery", "protocol", "verifier"]
    for m_idx, mod in enumerate(modules):
        term_a = domain_terms[(m_idx * 2) % len(domain_terms)]
        term_b = domain_terms[(m_idx * 2 + 1) % len(domain_terms)]
        parts.append(f"## File: src/{mod}_{repo_idx}.{lang.lower()}")
        parts.append(f"```{lang.lower()}")
        for fn_idx in range(fns_per_mod):
            sym = f"{mod}_{term_a}_step_{repo_idx}_{fn_idx}"
            val = (repo_idx + 1) * 1000 + m_idx * 100 + fn_idx * 7
            parts.append(
                f"// {name}::{sym} manages {term_a} and {term_b} invariants (budget={val}, retries={(fn_idx % 4) + 1})\n"
                f"fn {sym}(ctx_id={val}, limit={val * 2}) -> Result<{term_b}_state> {{\n"
                f"    check_guard(ctx_id == {val}, \"{name}:{mod}:guard_{fn_idx}\");\n"
                f"    let metric = record_{term_a}(ctx_id, {fn_idx + 1}, {val % 97});\n"
                f"    commit_{term_b}(metric, watermark={val + 19});\n"
                f"}}"
            )
        parts.append("```\n")
    return "\n".join(parts)


REPO_SPECS = [
    (
        "epoll-sse-proxy",
        "cpp",
        ["epoll_reactor", "keepalive_pool", "chunked_scanner", "backpressure_gate", "blake2b_ring", "tcp_nodelay"],
        [
            "Which guard symbol validates the core epoll_reactor budget in src/core_0.cpp?",
            "How does src/transport_0.cpp interact with keepalive_pool watermarks?",
            "If chunked_scanner hits a retry limit in src/protocol_0.cpp, what retry count applies to step 3?",
            "Propose a 2-line improvement to reduce lock contention between scheduler and metrics in epoll-sse-proxy.",
            "Which module handles recovery state commits and what symbol prefix does it use?",
            "Summarize the top two invariant checks to keep in CI for epoll-sse-proxy.",
        ],
    ),
    (
        "nvfp4-gemm-kernel",
        "cuda",
        ["warp_mma", "e4m3_scale", "tma_desc", "smem_swizzle", "epilogue_tile", "cta_cluster"],
        [
            "Identify the first function name in src/core_1.cuda and its ctx_id budget.",
            "How do warp_mma and e4m3_scale pair in src/scheduler_1.cuda?",
            "What guard string protects step 5 in src/transport_1.cuda?",
            "Suggest one concrete register-pressure optimization for epilogue_tile commits.",
            "Which file owns verifier invariants in nvfp4-gemm-kernel?",
            "Give a 2-sentence sign-off checklist for merging a TMA change into nvfp4-gemm-kernel.",
        ],
    ),
    (
        "raft-wal-engine",
        "rust",
        ["append_entries", "vote_quorum", "wal_segment", "snapshot_chunk", "commit_index", "term_fence"],
        [
            "What symbol handles step 0 in src/core_2.rust and what budget does it enforce?",
            "Explain how wal_segment and snapshot_chunk coordinate in src/storage_2.rust.",
            "What watermark formula is applied inside src/recovery_2.rust?",
            "Name one edge case if term_fence races with append_entries during leader step-down.",
            "Which retry count is configured for fn_idx 2 in src/protocol_2.rust?",
            "Summarize the minimal deterministic simulation test for raft-wal-engine.",
        ],
    ),
    (
        "grpc-mesh-gateway",
        "go",
        ["h2_stream", "lb_picker", "circuit_breaker", "deadline_budget", "header_frame", "conn_drainer"],
        [
            "Name the step 0 function in src/core_3.go and its limit expression.",
            "How does src/metrics_3.go relate to circuit_breaker tracking?",
            "What guard message format is used across src/transport_3.go?",
            "How should conn_drainer handle in-flight h2_stream frames during graceful shutdown?",
            "Which module enforces protocol checks in grpc-mesh-gateway?",
            "State two key SLO metrics to monitor for grpc-mesh-gateway.",
        ],
    ),
    (
        "async-dag-scheduler",
        "python",
        ["task_graph", "worker_lease", "retry_backoff", "queue_shard", "heartbeat_ttl", "barrier_epoch"],
        [
            "Which symbol implements step 0 in src/core_4.python and what ctx_id does it check?",
            "How are worker_lease and retry_backoff combined in src/scheduler_4.python?",
            "What watermark offset (+19) is used in src/storage_4.python commits?",
            "Describe a clean mitigation for zombie leases when heartbeat_ttl expires.",
            "Which file implements verifier checks in async-dag-scheduler?",
            "List two invariants to assert in a chaos test of async-dag-scheduler.",
        ],
    ),
    (
        "incremental-ts-checker",
        "ts",
        ["ast_arena", "type_intern", "symbol_table", "dep_graph", "diag_span", "module_cache"],
        [
            "What is the exact symbol name for step 0 in src/core_5.ts?",
            "How do ast_arena and type_intern interact in src/storage_5.ts?",
            "What guard identifier appears at step 7 in src/verifier_5.ts?",
            "How can dep_graph invalidation avoid recomputing untouched module_cache entries?",
            "Which file manages protocol serialization in incremental-ts-checker?",
            "Summarize how to benchmark cold vs incremental type-checking latency.",
        ],
    ),
    (
        "ebpf-xdp-ratelimit",
        "c",
        ["xdp_frame", "bpf_map", "token_bucket", "ringbuf_evt", "lpm_trie", "checksum_csum"],
        [
            "Identify the step 0 function and ctx_id budget in src/core_6.c.",
            "How do token_bucket and ringbuf_evt pair in src/transport_6.c?",
            "What retry ceiling applies to step 3 inside src/recovery_6.c?",
            "What eBPF verifier constraint matters most when iterating over lpm_trie lookups?",
            "Which module collects telemetry in ebpf-xdp-ratelimit?",
            "Give a 2-sentence rollout safety check for deploying ebpf-xdp-ratelimit on 200G NICs.",
        ],
    ),
    (
        "cost-sql-planner",
        "sql",
        ["join_order", "hist_bucket", "plan_memo", "index_probe", "hash_agg", "pred_pushdown"],
        [
            "What symbol defines step 0 in src/core_7.sql and what budget value does it pass?",
            "How do plan_memo and index_probe interact in src/scheduler_7.sql?",
            "What guard identifier protects step 4 in src/metrics_7.sql?",
            "When can pred_pushdown safely move a filter below a hash_agg operator?",
            "Which file implements verifier logic in cost-sql-planner?",
            "State two regression checks for verifying cardinality estimates in cost-sql-planner.",
        ],
    ),
]


def stream_chat_turn(
    host: str,
    port: int,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    session_id: str,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "Connection": "close",
        "X-Session-Id": session_id,
    }
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=raw, headers=hdrs)
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", errors="replace")
            return {"ok": False, "status": resp.status, "error": body[:300]}

        ttft_ms: float | None = None
        text_parts: list[str] = []
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        saw_done = False

        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                saw_done = True
                break
            try:
                ev = json.loads(ds)
            except Exception:
                continue
            usage = ev.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or cached_tokens)
            timings = ev.get("timings")
            if isinstance(timings, dict) and cached_tokens == 0:
                cached_tokens = int(timings.get("cache_n") or 0)
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(piece)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        content = "".join(text_parts).strip()
        return {
            "ok": saw_done and len(content) > 0,
            "status": 200,
            "content": content,
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else round(wall_ms, 2),
            "wall_ms": round(wall_ms, 2),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
        }
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="8-Repo Distinct-Session Multi-Turn Prefix Cache Benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--fns-per-mod", type=int, default=12)
    ap.add_argument("--run-nonce", default="")
    ap.add_argument("--mode", choices=("interleaved", "sequential"), default="interleaved")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    u = urllib.parse.urlsplit(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8080

    # Initialize 8 distinct repository sessions
    sessions: list[dict[str, Any]] = []
    for idx, (name, lang, terms, questions) in enumerate(REPO_SPECS):
        sys_prompt = _generate_repo_context(idx, name, lang, terms, fns_per_mod=args.fns_per_mod, run_nonce=args.run_nonce)
        sessions.append({
            "repo_idx": idx,
            "name": name,
            "session_id": f"repo-{idx}-{name}",
            "messages": [{"role": "system", "content": sys_prompt}],
            "questions": questions,
        })

    print(
        f"=== 8-Repo Distinct-Session Multi-Turn Prefix Cache Benchmark "
        f"(8 repos x 6 turns = 48 turns, mode={args.mode}, max_tokens={args.max_tokens}) ===",
        flush=True,
    )

    turn_records: list[dict[str, Any]] = []
    t_all0 = time.perf_counter()

    if args.mode == "interleaved":
        order = [(r_idx, t_idx) for t_idx in range(6) for r_idx in range(8)]
    else:
        order = [(r_idx, t_idx) for r_idx in range(8) for t_idx in range(6)]

    for r_idx, t_idx in order:
        sess = sessions[r_idx]
        q_text = sess["questions"][t_idx]
        sess["messages"].append({"role": "user", "content": q_text})
        res = stream_chat_turn(
            host,
            port,
            args.model,
            sess["messages"],
            args.max_tokens,
            sess["session_id"],
        )
        if res["ok"]:
            sess["messages"].append({"role": "assistant", "content": res["content"]})
        rec = {
            "repo_idx": r_idx,
            "repo": sess["name"],
            "turn": t_idx + 1,
            "ok": res["ok"],
            "ttft_ms": res.get("ttft_ms"),
            "wall_ms": res.get("wall_ms"),
            "prompt_tokens": res.get("prompt_tokens", 0),
            "cached_tokens": res.get("cached_tokens", 0),
            "completion_tokens": res.get("completion_tokens", 0),
            "cache_hit_ratio": round(
                res.get("cached_tokens", 0) / max(1, res.get("prompt_tokens", 0)), 4
            ),
            "snippet": (res.get("content") or res.get("error") or "")[:90],
        }
        turn_records.append(rec)
        print(
            f"  [repo {r_idx}:{sess['name']:22s} T{t_idx+1}/6] ok={rec['ok']} "
            f"pt={rec['prompt_tokens']:5d} cached={rec['cached_tokens']:5d} ({rec['cache_hit_ratio']*100:5.1f}%) "
            f"ttft={rec['ttft_ms']:6.1f}ms wall={rec['wall_ms']:6.1f}ms ct={rec['completion_tokens']:3d}",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_all0
    valid_answers = sum(1 for r in turn_records if r["ok"])
    first_turns = [r for r in turn_records if r["turn"] == 1 and r["ok"]]
    followups = [r for r in turn_records if r["turn"] > 1 and r["ok"]]

    followup_hits = sum(1 for r in followups if r["cached_tokens"] > 0)
    fu_cached_toks = sum(r["cached_tokens"] for r in followups)
    fu_prompt_toks = sum(r["prompt_tokens"] for r in followups)
    total_gen_toks = sum(r["completion_tokens"] for r in turn_records)

    first_ttfts = [r["ttft_ms"] for r in first_turns]
    fu_ttfts = [r["ttft_ms"] for r in followups]

    passed = valid_answers == 48 and followup_hits == 40
    report = {
        "pass": passed,
        "mode": args.mode,
        "url": args.url,
        "model": args.model,
        "valid_answers": f"{valid_answers}/48",
        "followup_kv_cache_hits": f"{followup_hits}/40",
        "followup_cached_tokens": fu_cached_toks,
        "followup_prompt_tokens": fu_prompt_toks,
        "followup_cached_tokens_ratio": round(fu_cached_toks / max(1, fu_prompt_toks), 4),
        "first_turn_median_ttft_ms": round(statistics.median(first_ttfts), 2) if first_ttfts else None,
        "first_turn_p95_ttft_ms": nearest_rank_pct(first_ttfts, 95) if first_ttfts else None,
        "followup_median_ttft_ms": round(statistics.median(fu_ttfts), 2) if fu_ttfts else None,
        "followup_p95_ttft_ms": nearest_rank_pct(fu_ttfts, 95) if fu_ttfts else None,
        "total_wall_s": round(total_wall_s, 2),
        "total_completion_tokens": total_gen_toks,
        "turns": turn_records,
    }

    print("\n============================================================")
    print(f"8-REPO PREFIX CACHE BENCHMARK: {'PASS' if passed else 'FAIL'} (mode={args.mode})")
    print(f"  Valid Answers:           {valid_answers}/48")
    print(f"  Follow-up KV Cache Hits: {followup_hits}/40 ({report['followup_cached_tokens_ratio']*100:.2f}% cached_tokens ratio)")
    print(f"  First-Turn Median TTFT:  {report['first_turn_median_ttft_ms']} ms (p95={report['first_turn_p95_ttft_ms']} ms)")
    print(f"  Follow-up Median TTFT:   {report['followup_median_ttft_ms']} ms (nearest-rank p95={report['followup_p95_ttft_ms']} ms)")
    print(f"  Total Wall Time:         {report['total_wall_s']} s ({total_gen_toks} gen tokens)")
    print("============================================================", flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report saved to {out_p}", flush=True)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
