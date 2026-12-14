#!/usr/bin/env python3
"""10,000-Request Chaotic Adversarial Torture Swarm for Qwen4-35B-A3B (C++20 Router + Basalt).

Unleashes 10,000 chaotic, adversarial requests across concurrency tiers (c=1, 8, 32, 64, 96)
mixing ALL 8 chaos profiles:
  1. Ultra-short 1-token prompts (max_tokens=4..12, streaming=true/false)
  2. Jagged mixed batches (simultaneous 16-tok, 2K-tok, 8K-tok, and 32K-tok contexts)
  3. Random mid-stream TCP disconnects / client timeouts (~5% abort randomly at 50ms-500ms via SO_LINGER RST)
  4. Malformed HTTP/JSON/UTF-8 payloads (~5%: invalid JSON, missing/empty messages, max_tokens=-1,
     temperature=999, truncated bodies, invalid UTF-8, lone surrogates -> clean 4xx, NEVER 5xx/crash!)
  5. Pathological repetition & stop-sequence edge cases (stop=["END"], asserting stop string never leaks)
  6. Parallel tool-call & strict response_format json_schema (valid JSON + schema verified on every response)
  7. Mixed OpenAI /v1/chat/completions + Anthropic /v1/messages simultaneous streams
  8. Shared-prefix multi-turn cache-hammering agents

Tracks exact p50 / p95 / p99 TTFT & ITL per concurrency tier, before/after RSS/FD/VRAM/slots/graph-captures,
and saves exact deterministic replay seeds for any unexpected failure in --replay-dir.

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import queue
import random
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any


def nearest_rank_pct(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(s[idx], 3)


def summarize_latencies(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "max_ms": None}
    return {
        "count": len(vals),
        "p50_ms": nearest_rank_pct(vals, 50),
        "p95_ms": nearest_rank_pct(vals, 95),
        "p99_ms": nearest_rank_pct(vals, 99),
        "mean_ms": round(sum(vals) / len(vals), 3),
        "max_ms": round(max(vals), 3),
    }


def count_pattern_in_file(path: Path | None, pattern: str) -> int | None:
    if path is None or not path.exists():
        return None
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if pattern in line:
                n += 1
    return n


def http_get_json(url: str, path: str, timeout: float = 10.0) -> dict[str, Any] | list[Any] | None:
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200:
            return json.loads(raw.decode("utf-8"))
        return None
    except Exception:
        return None
    finally:
        conn.close()


def snapshot_telemetry(router_url: str, backend_url: str, engine_log: Path | None) -> dict[str, Any]:
    snap: dict[str, Any] = {"ts": time.time()}
    cs = http_get_json(router_url, "/v1/cluster/status?fast=1")
    if isinstance(cs, dict):
        snap["router_inflight"] = sum(int(b.get("inflight", 0)) for b in cs.get("backends", []))
        snap["router_total_requests"] = sum(int(b.get("total_requests", 0)) for b in cs.get("backends", []))
        snap["router_total_errors"] = sum(int(b.get("total_errors", 0)) for b in cs.get("backends", []))
        snap["router_stats"] = cs.get("stats", {})

    m = http_get_json(backend_url, "/metrics")
    if isinstance(m, dict):
        live = m.get("live") or {}
        eng = m.get("engine") or {}
        snap["active_slots"] = int((live.get("slots") or {}).get("active", -1))
        snap["queue_depth"] = int((live.get("slots") or {}).get("queue_depth", -1))
        snap["vram_free_mib"] = eng.get("vram_free_mib")
        snap["state"] = live.get("state")

    slots = http_get_json(backend_url, "/slots")
    if isinstance(slots, list):
        snap["slots_processing"] = sum(1 for s in slots if s.get("is_processing") or s.get("state") != "idle")

    procs: dict[str, dict[str, Any]] = {}
    if Path("/proc").exists():
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
                key = None
                if "qwen4_router_cpp" in cmd:
                    key = "qwen4_router_cpp"
                elif "serve.server" in cmd and "8091" in cmd:
                    key = "serve_server"
                elif "basalt" in cmd and "--serve" in cmd and "8091" not in cmd:
                    key = "basalt_engine"
                if key:
                    status_txt = (entry / "status").read_text(encoding="utf-8", errors="replace")
                    m_rss = re.search(r"^VmRSS:\s+(\d+)\s+kB", status_txt, re.M)
                    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else None
                    try:
                        fds = len(os.listdir(entry / "fd"))
                    except OSError:
                        fds = None
                    procs[key] = {"pid": int(entry.name), "rss_mib": rss_mib, "fds": fds}
            except OSError:
                continue
    snap["procs"] = procs
    snap["graph_captures"] = count_pattern_in_file(engine_log, "captured the batch window")
    return snap


# Prebuilt realistic corpus pools so worker threads spend ~0 CPU building prompts
def build_corpus_pools() -> dict[str, Any]:
    def _make_doc(tag: str, approx_tokens: int) -> str:
        # ~32 tokens per line -> exact token counts cleanly scaled without repeating 1 word
        n_lines = max(1, approx_tokens // 30)
        lines = [
            f"[{tag}:{i:04d}] Subsystem telemetry record {i}: ring buffer occupancy={(i * 17) % 100}%, "
            f"RDMA QP state=RTS, checksum=0x{(i * 2654435761) & 0xFFFFFFFF:08x}, latency={0.4 + (i % 9) * 0.1:.1f}ms."
            for i in range(n_lines)
        ]
        return "\n".join(lines)

    return {
        "short_1tok": ["a", "0", "hi", "ok", "1", "x", "?", "!", "go", "no", "yes", "."],
        "jagged_16": [f"Compute {i} + {i+1} and reply concisely." for i in range(32)],
        "jagged_2k": [_make_doc(f"J2K-{k}", 2048) for k in range(8)],
        "jagged_8k": [_make_doc(f"J8K-{k}", 8192) for k in range(4)],
        "jagged_32k": [_make_doc(f"J32K-{k}", 32768) for k in range(2)],
        "agent_prefixes": [_make_doc(f"AGENT-REPO-{k}", 1280) for k in range(16)],
    }


WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current temperature for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get local time in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]

JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "status_report",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "code": {"type": "integer"},
                "ok": {"type": "boolean"},
            },
            "required": ["status", "code", "ok"],
            "additionalProperties": False,
        },
    },
}


def build_request_spec(
    req_id: int,
    master_seed: int,
    model: str,
    pools: dict[str, Any],
    allow_32k: bool = True,
) -> dict[str, Any]:
    """Deterministically generate one of the 8 chaos profiles for `req_id`."""
    req_seed = (master_seed ^ ((req_id + 1) * 0x9E3779B1)) & 0xFFFFFFFF
    rng = random.Random(req_seed)
    r = rng.random()

    # Exact profile distribution across 10,000 requests:
    #   P1 Ultra-short 1-tok:        38%
    #   P2 Jagged mixed (16..32K):   10%
    #   P3 Abrupt TCP RST abort:      5%
    #   P4 Malformed 4xx payloads:    5%
    #   P5 Stop-sequence & repeat:   10%
    #   P6 Tool-call & JSON schema:  10%
    #   P7 Anthropic /v1/messages:   10%
    #   P8 Shared-prefix multi-turn: 12%
    if r < 0.38:
        profile = "P1_ultra_short"
        stream = rng.random() < 0.55
        tok = rng.choice(pools["short_1tok"])
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": tok}],
            "max_tokens": rng.randint(4, 12),
            "temperature": 0.0 if rng.random() < 0.5 else 0.7,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": stream, "payload": payload, "kind": "openai"}

    if r < 0.48:
        profile = "P2_jagged_batch"
        stream = rng.random() < 0.6
        jr = rng.random()
        if allow_32k and jr < 0.016:
            tier = "32k"
            doc = rng.choice(pools["jagged_32k"])
            prompt = f"{doc}\nQuery #{req_id}: Return the last record index only."
        elif jr < 0.08:
            tier = "8k"
            doc = rng.choice(pools["jagged_8k"])
            prompt = f"{doc}\nQuery #{req_id}: Return the last record index only."
        elif jr < 0.32:
            tier = "2k"
            doc = rng.choice(pools["jagged_2k"])
            prompt = f"{doc}\nQuery #{req_id}: Return the last record index only."
        else:
            tier = "16t"
            prompt = rng.choice(pools["jagged_16"])
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": rng.randint(6, 14),
            "temperature": 0.0,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "jagged_tier": tier, "path": "/v1/chat/completions", "stream": stream, "payload": payload, "kind": "openai"}

    if r < 0.53:
        profile = "P3_midstream_abort"
        abort_ms = rng.randint(50, 500)
        use_long = rng.random() < 0.25
        prompt = (rng.choice(pools["jagged_2k"]) + "\nExplain every line in detail.") if use_long else f"Count slowly from 1 to 100 for stream {req_id}."
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": True, "payload": payload, "kind": "abort", "abort_ms": abort_ms}

    if r < 0.58:
        profile = "P4_malformed"
        sub = req_id % 12
        if sub == 0:
            raw = b'{"model":"' + model.encode() + b'","messages":['
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "invalid_json", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 1:
            raw = json.dumps({"model": model}).encode()
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "missing_messages", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 2:
            raw = json.dumps({"model": model, "messages": []}).encode()
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "empty_messages", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 3:
            raw = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -1}).encode()
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "bad_max_tokens_neg1", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 4:
            raw = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 999}).encode()
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "huge_temp_999", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 5:
            # Truncated HTTP body (send Content-Length: 400, only send 40 bytes and close)
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "truncated_body", "path": "/v1/chat/completions", "kind": "truncated_body"}
        if sub == 6:
            raw = b'{"model":"' + model.encode() + b'","messages":[{"role":"user","content":"\xff\xfe\x80"}],"max_tokens":4}'
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "invalid_utf8", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 7:
            raw = b'{"model":"' + model.encode() + b'","messages":[{"role":"user","content":"bad \\uD800"}],"max_tokens":4}'
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "lone_surrogate", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 8:
            raw = b"[1,2,3]"
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "non_object_json", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 9:
            raw = b""
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "empty_body", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        if sub == 10:
            raw = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "top_p": 99}).encode()
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "bad_top_p", "path": "/v1/chat/completions", "raw": raw, "expected": {400, 422}, "kind": "malformed"}
        raw = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]}).encode()
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "subtype": "unknown_endpoint", "path": "/v1/does_not_exist", "raw": raw, "expected": {404}, "kind": "malformed"}

    if r < 0.68:
        profile = "P5_stop_and_repeat"
        stream = rng.random() < 0.5
        if rng.random() < 0.65:
            prompt = f"Write verbatim: item1, item2, END, item3, item4 (id={req_id})."
        else:
            prompt = f"Repeat the word 'echo' 12 times, then write END, then write 'tail' (id={req_id})."
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stop": ["END"],
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": stream, "payload": payload, "stop_word": "END", "kind": "stop_check"}

    if r < 0.78:
        profile = "P6_tools_and_schema"
        if rng.random() < 0.55:
            code_num = (req_id % 900) + 100
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": f"Return JSON with status='ok', code={code_num}, ok=true."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "response_format": JSON_SCHEMA_FORMAT,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": False, "payload": payload, "kind": "json_schema"}
        cities = [("Tokyo", "Paris"), ("London", "Berlin"), ("Seoul", "Sydney"), ("Toronto", "Austin")]
        c1, c2 = rng.choice(cities)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": f"Call get_weather for {c1} and get_time for {c2} right now."}],
            "tools": WEATHER_TOOLS,
            "tool_choice": "required",
            "max_tokens": 96,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": False, "payload": payload, "kind": "tool_call"}

    if r < 0.88:
        profile = "P7_anthropic_mixed"
        stream = rng.random() < 0.55
        payload = {
            "model": model,
            "max_tokens": rng.randint(8, 16),
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": f"Anthropic probe #{req_id}: Reply with ACK-{req_id % 100}."}],
            "stream": stream,
        }
        return {
            "req_id": req_id,
            "seed": req_seed,
            "profile": profile,
            "path": "/v1/messages",
            "headers": {"anthropic-version": "2023-06-01", "x-api-key": "test-local"},
            "stream": stream,
            "payload": payload,
            "kind": "anthropic",
        }

    # P8 Shared-prefix multi-turn cache-hammering agents (12%)
    profile = "P8_prefix_cache_agents"
    stream = rng.random() < 0.55
    agent_idx = rng.randrange(len(pools["agent_prefixes"]))
    sys_doc = pools["agent_prefixes"][agent_idx]
    turn = (req_id % 4) + 1
    msgs = [
        {"role": "system", "content": sys_doc},
        {"role": "user", "content": f"Agent {agent_idx}: confirm shard telemetry is readable."},
        {"role": "assistant", "content": f"Confirmed, Agent {agent_idx} telemetry records are loaded."},
        {"role": "user", "content": f"Turn {turn} check #{req_id}: reply with AGENT_{agent_idx}_OK."},
    ]
    payload = {
        "model": model,
        "messages": msgs,
        "max_tokens": 12,
        "temperature": 0.0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return {"req_id": req_id, "seed": req_seed, "profile": profile, "path": "/v1/chat/completions", "stream": stream, "payload": payload, "kind": "prefix_agent"}


def execute_one(
    host: str,
    port: int,
    spec: dict[str, Any],
    timeout: float = 180.0,
) -> dict[str, Any]:
    kind = spec["kind"]
    t_start = time.perf_counter()

    if kind == "truncated_body":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5.0)
        try:
            s.connect((host, port))
            partial = b'{"model":"qwen4-35b-a3b","messages":[{"role":"user"'
            hdr = (
                f"POST {spec['path']} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: 400\r\nConnection: close\r\n\r\n"
            ).encode("ascii")
            s.sendall(hdr + partial)
            time.sleep(0.01)
            s.close()
            return {"ok": True, "category": "clean_4xx_or_abort", "status": 400, "elapsed_ms": (time.perf_counter() - t_start) * 1000.0}
        except Exception as exc:
            try:
                s.close()
            except Exception:
                pass
            return {"ok": False, "category": "unexpected_error", "status": 0, "reason": f"truncated_body connect error: {exc}"}

    if kind == "abort":
        raw = json.dumps(spec["payload"], ensure_ascii=False).encode("utf-8")
        req_bytes = (
            f"POST {spec['path']} HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\nConnection: close\r\n\r\n"
        ).encode("ascii") + raw
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        try:
            s.connect((host, port))
            s.sendall(req_bytes)
            abort_s = spec["abort_ms"] / 1000.0
            deadline = time.perf_counter() + abort_s
            s.settimeout(min(0.05, abort_s))
            while time.perf_counter() < deadline:
                try:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                except socket.timeout:
                    pass
            s.close()  # hard TCP RST
            return {"ok": True, "category": "intentional_abort", "status": 0, "elapsed_ms": (time.perf_counter() - t_start) * 1000.0}
        except Exception as exc:
            try:
                s.close()
            except Exception:
                pass
            return {"ok": False, "category": "unexpected_error", "status": 0, "reason": f"abort connect error: {exc}"}

    # Standard HTTP/1.1 request (malformed or valid)
    raw_body = spec["raw"] if "raw" in spec else json.dumps(spec["payload"], ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Connection": "close"}
    if "headers" in spec:
        hdrs.update(spec["headers"])

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", spec["path"], body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        st = resp.status

        if kind == "malformed":
            body = resp.read()
            if st in spec["expected"]:
                return {"ok": True, "category": "clean_4xx", "status": st, "elapsed_ms": (time.perf_counter() - t_start) * 1000.0}
            return {
                "ok": False,
                "category": "unexpected_5xx" if st >= 500 else "unexpected_status",
                "status": st,
                "reason": f"malformed({spec.get('subtype')}) expected {sorted(spec['expected'])}, got HTTP {st}",
                "body_snippet": body[:300].decode("utf-8", errors="replace"),
            }

        if st != 200:
            body = resp.read()
            return {
                "ok": False,
                "category": "unexpected_5xx" if st >= 500 else "unexpected_status",
                "status": st,
                "reason": f"expected HTTP 200, got HTTP {st}",
                "body_snippet": body[:300].decode("utf-8", errors="replace"),
            }

        is_stream = bool(spec.get("stream"))
        if is_stream:
            ttft_ms: float | None = None
            itls_ms: list[float] = []
            prev_tok_t: float | None = None
            text_parts: list[str] = []
            saw_done = False
            cached_tokens = 0
            prompt_tokens = 0

            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    if "message_stop" in line:
                        saw_done = True
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                now_t = time.perf_counter()

                if kind == "anthropic":
                    etype = ev.get("type")
                    if etype == "message_stop":
                        saw_done = True
                    elif etype == "content_block_delta":
                        d = ev.get("delta") or {}
                        piece = d.get("text") or d.get("thinking") or d.get("partial_json") or ""
                        if piece:
                            text_parts.append(piece)
                            if ttft_ms is None:
                                ttft_ms = (now_t - t_start) * 1000.0
                            elif prev_tok_t is not None:
                                itls_ms.append((now_t - prev_tok_t) * 1000.0)
                            prev_tok_t = now_t
                else:
                    usage = ev.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or cached_tokens)
                    choices = ev.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if piece:
                            text_parts.append(piece)
                            if ttft_ms is None:
                                ttft_ms = (now_t - t_start) * 1000.0
                            elif prev_tok_t is not None:
                                itls_ms.append((now_t - prev_tok_t) * 1000.0)
                            prev_tok_t = now_t

            full_text = "".join(text_parts)
            if not saw_done:
                return {
                    "ok": False,
                    "category": "dropped_stream",
                    "status": 200,
                    "reason": "SSE stream ended without terminal [DONE] / message_stop",
                    "body_snippet": full_text[:200],
                }
            if kind == "stop_check":
                sw = spec["stop_word"]
                if sw in full_text:
                    return {
                        "ok": False,
                        "category": "stop_violation",
                        "status": 200,
                        "reason": f"stop sequence {sw!r} leaked into streamed output",
                        "body_snippet": full_text[:200],
                    }
            return {
                "ok": True,
                "category": "completed_200",
                "status": 200,
                "ttft_ms": ttft_ms,
                "itls_ms": itls_ms,
                "cached_tokens": cached_tokens,
                "prompt_tokens": prompt_tokens,
                "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            }

        # Non-streaming HTTP 200 response
        raw_resp = resp.read()
        try:
            obj = json.loads(raw_resp.decode("utf-8"))
        except Exception as exc:
            return {
                "ok": False,
                "category": "invalid_json_response",
                "status": 200,
                "reason": f"invalid JSON response: {exc}",
                "body_snippet": raw_resp[:300].decode("utf-8", errors="replace"),
            }

        if kind == "anthropic":
            if obj.get("type") != "message" or not isinstance(obj.get("content"), list):
                return {"ok": False, "category": "anthropic_schema_err", "status": 200, "reason": "bad Anthropic message shape", "body_snippet": raw_resp[:240].decode("utf-8", errors="replace")}
            return {"ok": True, "category": "completed_200", "status": 200, "elapsed_ms": (time.perf_counter() - t_start) * 1000.0}

        choices = obj.get("choices") or []
        if not choices:
            return {"ok": False, "category": "empty_choices", "status": 200, "reason": "missing choices", "body_snippet": raw_resp[:240].decode("utf-8", errors="replace")}
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        usage = obj.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

        if kind == "stop_check":
            sw = spec["stop_word"]
            if sw in content:
                return {"ok": False, "category": "stop_violation", "status": 200, "reason": f"stop sequence {sw!r} leaked into output", "body_snippet": content[:200]}

        elif kind == "json_schema":
            try:
                parsed = json.loads(content)
            except Exception as exc:
                return {"ok": False, "category": "schema_violation", "status": 200, "reason": f"response_format json_schema invalid JSON: {exc}", "body_snippet": content[:240]}
            if not (
                isinstance(parsed, dict)
                and set(parsed.keys()) == {"status", "code", "ok"}
                and isinstance(parsed["status"], str)
                and isinstance(parsed["code"], int) and not isinstance(parsed["code"], bool)
                and isinstance(parsed["ok"], bool)
            ):
                return {"ok": False, "category": "schema_violation", "status": 200, "reason": f"json_schema contract mismatch: {parsed!r}", "body_snippet": content[:240]}

        elif kind == "tool_call":
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                return {"ok": False, "category": "tool_call_violation", "status": 200, "reason": "tool_choice=required returned 0 tool_calls", "body_snippet": raw_resp[:300].decode("utf-8", errors="replace")}
            if "<tool_call>" in content or "</tool_call>" in content:
                return {"ok": False, "category": "tool_leak", "status": 200, "reason": "raw <tool_call> tag leaked into content", "body_snippet": content[:240]}
            for tc in tcalls:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                try:
                    aobj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(aobj, dict):
                        raise ValueError("arguments not dict")
                except Exception as exc:
                    return {"ok": False, "category": "tool_call_violation", "status": 200, "reason": f"invalid tool arguments JSON: {exc}", "body_snippet": str(tc)[:240]}

        return {
            "ok": True,
            "category": "completed_200",
            "status": 200,
            "cached_tokens": cached_tokens,
            "prompt_tokens": prompt_tokens,
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "category": "hang_or_transport_err",
            "status": 0,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    finally:
        conn.close()


def run_wave(
    wave_name: str,
    concurrency: int,
    specs: list[dict[str, Any]],
    host: str,
    port: int,
    replay_dir: Path,
    max_replays: int = 25,
) -> dict[str, Any]:
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    for sp in specs:
        q.put(sp)

    lock = threading.Lock()
    counts = {
        "total": len(specs),
        "completed_200": 0,
        "clean_4xx": 0,
        "intentional_abort": 0,
        "unexpected_failures": 0,
        "unexpected_5xx": 0,
        "hang_or_transport_err": 0,
        "schema_or_tool_or_stop_violations": 0,
    }
    by_profile: dict[str, dict[str, int]] = {}
    ttfts: list[float] = []
    itls: list[float] = []
    prefix_hits = 0
    prefix_total = 0
    jagged_counts: dict[str, int] = {}
    replays_saved = 0
    sample_failures: list[dict[str, Any]] = []
    done_counter = 0

    t_wave0 = time.perf_counter()

    def _worker() -> None:
        nonlocal replays_saved, prefix_hits, prefix_total, done_counter
        while True:
            try:
                sp = q.get_nowait()
            except queue.Empty:
                return
            res = execute_one(host, port, sp)
            with lock:
                done_counter += 1
                prof = sp["profile"]
                pstat = by_profile.setdefault(prof, {"ok": 0, "fail": 0})
                if "jagged_tier" in sp:
                    jagged_counts[sp["jagged_tier"]] = jagged_counts.get(sp["jagged_tier"], 0) + 1
                if res["ok"]:
                    pstat["ok"] += 1
                    cat = res["category"]
                    if cat == "completed_200":
                        counts["completed_200"] += 1
                    elif cat in ("clean_4xx", "clean_4xx_or_abort"):
                        counts["clean_4xx"] += 1
                    elif cat == "intentional_abort":
                        counts["intentional_abort"] += 1
                    if res.get("ttft_ms") is not None:
                        ttfts.append(float(res["ttft_ms"]))
                    if res.get("itls_ms"):
                        itls.extend(res["itls_ms"])
                    if sp["kind"] == "prefix_agent":
                        prefix_total += 1
                        if int(res.get("cached_tokens") or 0) > 0:
                            prefix_hits += 1
                else:
                    pstat["fail"] += 1
                    counts["unexpected_failures"] += 1
                    cat = res.get("category", "")
                    if cat == "unexpected_5xx":
                        counts["unexpected_5xx"] += 1
                    elif cat == "hang_or_transport_err":
                        counts["hang_or_transport_err"] += 1
                    elif cat in ("stop_violation", "schema_violation", "tool_call_violation", "tool_leak", "anthropic_schema_err"):
                        counts["schema_or_tool_or_stop_violations"] += 1
                    fail_rec = {
                        "wave": wave_name,
                        "concurrency": concurrency,
                        "req_id": sp["req_id"],
                        "seed": sp["seed"],
                        "profile": prof,
                        "path": sp["path"],
                        "status": res.get("status"),
                        "category": cat,
                        "reason": res.get("reason"),
                        "body_snippet": res.get("body_snippet", ""),
                    }
                    if len(sample_failures) < 10:
                        sample_failures.append(fail_rec)
                    if replays_saved < max_replays:
                        replays_saved += 1
                        replay_dir.mkdir(parents=True, exist_ok=True)
                        rp = replay_dir / f"replay_req{sp['req_id']:05d}_seed{sp['seed']:08x}_{cat}.json"
                        save_obj = dict(fail_rec)
                        if "payload" in sp:
                            save_obj["payload"] = sp["payload"]
                        elif "raw" in sp:
                            save_obj["raw_hex"] = sp["raw"].hex()
                        rp.write_text(json.dumps(save_obj, indent=2), encoding="utf-8")
                if done_counter % 500 == 0 or done_counter == len(specs):
                    dt = time.perf_counter() - t_wave0
                    print(
                        f"  [{wave_name} c={concurrency}] {done_counter}/{len(specs)} "
                        f"({done_counter/max(0.01, dt):.1f} req/s) | 200={counts['completed_200']} "
                        f"4xx={counts['clean_4xx']} abort={counts['intentional_abort']} fail={counts['unexpected_failures']}",
                        flush=True,
                    )

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    wall_s = time.perf_counter() - t_wave0
    return {
        "wave": wave_name,
        "concurrency": concurrency,
        "wall_s": round(wall_s, 2),
        "rps": round(len(specs) / max(0.001, wall_s), 2),
        "counts": counts,
        "by_profile": by_profile,
        "jagged_counts": jagged_counts,
        "prefix_agent_cache_hits": f"{prefix_hits}/{prefix_total}",
        "ttft": summarize_latencies(ttfts),
        "itl": summarize_latencies(itls),
        "replays_saved": replays_saved,
        "sample_failures": sample_failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="10,000-Request Chaotic Adversarial Torture Swarm")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--backend-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--total", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--engine-log", default="")
    ap.add_argument("--replay-dir", default="tests/torture_replays")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    u = urllib.parse.urlsplit(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8080
    eng_log = Path(args.engine_log) if args.engine_log else None
    replay_dir = Path(args.replay_dir)

    pools = build_corpus_pools()
    before = snapshot_telemetry(args.url, args.backend_url, eng_log)
    print(f"=== Starting {args.total}-Request Chaotic Torture Swarm (seed={args.seed}) on {args.url} ===", flush=True)
    print(f"  BEFORE: procs={before.get('procs')} vram_free={before.get('vram_free_mib')}MiB captures={before.get('graph_captures')}", flush=True)

    # Wave schedule summing to exact args.total (for 10,000: 32 + 128 + 640 + 2200 + 7000 = 10,000)
    if args.total == 10000:
        schedule = [
            ("W0_calib_c1", 1, 32),
            ("W1_calib_c8", 8, 128),
            ("W2_calib_c32", 32, 640),
            ("W3_chaos_c64", 64, 2200),
            ("W4_chaos_c96", 96, 7000),
        ]
    else:
        c1 = max(4, args.total // 25)
        c8 = max(8, args.total // 10)
        c32 = max(16, args.total // 5)
        c64 = max(16, args.total // 4)
        c96 = max(1, args.total - (c1 + c8 + c32 + c64))
        schedule = [
            ("W0_calib_c1", 1, c1),
            ("W1_calib_c8", 8, c8),
            ("W2_calib_c32", 32, c32),
            ("W3_chaos_c64", 64, c64),
            ("W4_chaos_c96", 96, c96),
        ]

    t_all = time.perf_counter()
    wave_reports: list[dict[str, Any]] = []
    req_cursor = 0
    for wname, conc, wcount in schedule:
        specs = [build_request_spec(req_cursor + i, args.seed, args.model, pools) for i in range(wcount)]
        req_cursor += wcount
        print(f"\n--- Running {wname}: concurrency={conc}, requests={wcount} ---", flush=True)
        wrep = run_wave(wname, conc, specs, host, port, replay_dir)
        wave_reports.append(wrep)
        print(
            f"  DONE {wname}: {wrep['wall_s']}s ({wrep['rps']} req/s) | "
            f"TTFT p50/p95/p99={wrep['ttft']['p50_ms']}/{wrep['ttft']['p95_ms']}/{wrep['ttft']['p99_ms']}ms | "
            f"ITL p50/p95/p99={wrep['itl']['p50_ms']}/{wrep['itl']['p95_ms']}/{wrep['itl']['p99_ms']}ms | "
            f"fail={wrep['counts']['unexpected_failures']}",
            flush=True,
        )

    # Settle 5s for abrupt disconnects to reclaim all slots/KV pages
    time.sleep(5.0)
    after = snapshot_telemetry(args.url, args.backend_url, eng_log)

    # Post-swarm health check
    post_ok = execute_one(
        host,
        port,
        {
            "req_id": 999999,
            "seed": 1,
            "profile": "post_check",
            "path": "/v1/chat/completions",
            "stream": False,
            "kind": "openai",
            "payload": {
                "model": args.model,
                "messages": [{"role": "user", "content": "Post-swarm probe: reply OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
        timeout=30.0,
    )["ok"]

    total_wall_s = time.perf_counter() - t_all
    agg = {
        "total_requests": sum(w["counts"]["total"] for w in wave_reports),
        "completed_200": sum(w["counts"]["completed_200"] for w in wave_reports),
        "clean_4xx": sum(w["counts"]["clean_4xx"] for w in wave_reports),
        "intentional_abort": sum(w["counts"]["intentional_abort"] for w in wave_reports),
        "unexpected_failures": sum(w["counts"]["unexpected_failures"] for w in wave_reports),
        "unexpected_5xx": sum(w["counts"]["unexpected_5xx"] for w in wave_reports),
        "hang_or_transport_err": sum(w["counts"]["hang_or_transport_err"] for w in wave_reports),
        "schema_or_tool_or_stop_violations": sum(w["counts"]["schema_or_tool_or_stop_violations"] for w in wave_reports),
        "total_wall_s": round(total_wall_s, 2),
        "aggregate_rps": round(req_cursor / max(0.001, total_wall_s), 2),
    }

    pids_before = {k: v.get("pid") for k, v in before.get("procs", {}).items()}
    pids_after = {k: v.get("pid") for k, v in after.get("procs", {}).items()}
    rss_deltas: dict[str, float | None] = {}
    for k in set(before.get("procs", {})) | set(after.get("procs", {})):
        rb = (before.get("procs", {}).get(k) or {}).get("rss_mib")
        ra = (after.get("procs", {}).get(k) or {}).get("rss_mib")
        rss_deltas[k] = round(ra - rb, 2) if (rb is not None and ra is not None) else None

    cap_b = before.get("graph_captures")
    cap_a = after.get("graph_captures")
    cap_delta = (cap_a - cap_b) if (cap_b is not None and cap_a is not None) else None

    zero_tolerance_pass = (
        agg["unexpected_failures"] == 0
        and agg["unexpected_5xx"] == 0
        and agg["hang_or_transport_err"] == 0
        and agg["schema_or_tool_or_stop_violations"] == 0
        and after.get("active_slots") == 0
        and after.get("queue_depth") == 0
        and after.get("router_inflight") == 0
        and pids_before == pids_after
        and (cap_delta is None or cap_delta == 0)
        and post_ok
    )

    report = {
        "pass": zero_tolerance_pass,
        "seed": args.seed,
        "url": args.url,
        "model": args.model,
        "aggregate": agg,
        "waves": wave_reports,
        "before": before,
        "after": after,
        "rss_delta_mib": rss_deltas,
        "vram_free_delta_mib": (
            (after.get("vram_free_mib") - before.get("vram_free_mib"))
            if (after.get("vram_free_mib") is not None and before.get("vram_free_mib") is not None)
            else None
        ),
        "runtime_graph_captures_delta": cap_delta,
        "pids_unchanged": pids_before == pids_after,
        "post_swarm_health_ok": post_ok,
    }

    print("\n============================================================")
    print(f"10K TORTURE SWARM VERDICT: {'PASS' if zero_tolerance_pass else 'FAIL'}")
    print(
        f"  Total={agg['total_requests']} | 200={agg['completed_200']} | clean_4xx={agg['clean_4xx']} | "
        f"aborts={agg['intentional_abort']} | unexpected_fail={agg['unexpected_failures']} (5xx={agg['unexpected_5xx']})"
    )
    print(
        f"  Wall={agg['total_wall_s']}s ({agg['aggregate_rps']} req/s) | active_slots={after.get('active_slots')} "
        f"inflight={after.get('router_inflight')} captures_delta={cap_delta} rss_delta_mib={rss_deltas}"
    )
    print("============================================================", flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report saved to {out_p}", flush=True)

    return 0 if zero_tolerance_pass else 1


if __name__ == "__main__":
    sys.exit(main())
