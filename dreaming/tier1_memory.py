"""Tier 1 Dreaming: Zero-downtime episodic memory consolidation & multi-Spark KV prefix pre-warming."""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any


def _prewarm_prefix(router_url: str, model: str, prefix_preview: str, timeout: float = 20.0) -> bool:
    """Issue a 1-token prefill-only request through the router so the affine Spark caches the KV prefix."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prefix_preview}],
        "max_tokens": 1,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{router_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def run_tier1(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = cfg["paths"]
    t1_cfg = cfg.get("tier1", {})
    trace_dir = Path(os.path.expanduser(paths["traces_dir"]))
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    router_url = str(cfg.get("cluster", {}).get("router_url", "http://127.0.0.1:8080"))
    model = str(cfg.get("cluster", {}).get("model_alias", "qwen4-35b-a3b"))
    max_warm = int(t1_cfg.get("max_prewarm_prefixes", 6))

    seen_hashes: collections.Counter[str] = collections.Counter()
    hash_to_preview: dict[str, str] = {}
    hash_to_tokens: dict[str, int] = {}
    total_traces = 0
    d2_revisions = 0

    if trace_dir.is_dir():
        for jf in sorted(trace_dir.glob("traces_*.jsonl")):
            try:
                for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    total_traces += 1
                    ph = str(obj.get("prefix_hash") or "")
                    if ph:
                        seen_hashes[ph] += 1
                        if ph not in hash_to_preview and obj.get("prefix_preview"):
                            hash_to_preview[ph] = str(obj["prefix_preview"])
                        hash_to_tokens[ph] = max(hash_to_tokens.get(ph, 0), int(obj.get("prompt_tokens", 0)))
                    if obj.get("revised"):
                        d2_revisions += 1
            except Exception:
                continue

    hot_prefixes = [
        {
            "prefix_hash": ph,
            "hits": cnt,
            "max_prompt_tokens": hash_to_tokens.get(ph, 0),
            "preview": hash_to_preview.get(ph, ""),
        }
        for ph, cnt in seen_hashes.most_common(max_warm)
    ]

    warmed = 0
    if not dry_run:
        mem_dir.mkdir(parents=True, exist_ok=True)
        ep = {
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "traces_scanned": total_traces,
            "unique_prefixes": len(seen_hashes),
            "d2_revisions": d2_revisions,
            "hot_prefixes": len(hot_prefixes),
        }
        with open(mem_dir / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ep) + "\n")
        (mem_dir / "hot_prefixes.json").write_text(json.dumps(hot_prefixes, indent=2), encoding="utf-8")

        if t1_cfg.get("prewarm_kv_cache", True):
            for hp in hot_prefixes:
                if hp["preview"] and _prewarm_prefix(router_url, model, hp["preview"]):
                    warmed += 1

    return {
        "tier": 1,
        "status": "dry_run_ok" if dry_run else "ok",
        "downtime_s": 0.0,
        "promoted": not dry_run,
        "traces_scanned": total_traces,
        "unique_prefixes": len(seen_hashes),
        "hot_prefixes": len(hot_prefixes),
        "kv_prewarmed": warmed,
        "d2_revisions_logged": d2_revisions,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
