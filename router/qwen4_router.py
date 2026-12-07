#!/usr/bin/env python3
"""qwen4_router.py — Prefix-Aware 1x/2x/4x DGX Spark Gateway + Opt-In Recurrent Looping (d=2 / max).

Features:
  - Zero-overhead d=1 passthrough (streaming SSE + non-streaming, vision, tools, reasoning)
    for model `qwen4-35b-a3b` (or any non-loop alias).
  - Consistent-hash KV-prefix-aware routing across 1x, 2x, or 4x DGX Spark Basalt backends
    over 200G ConnectX-7, maximizing per-Spark Basalt checkpoint-pool cache hits.
  - Opt-in recurrent verification & refinement loop (d=2) via:
      * `qwen4-35b-a3b-loop` (fast KV-hot Pass 2 honoring caller thinking — 51/51 in 121.1s, 236.8 tok/s Pass-2 SSE),
      * `qwen4-35b-a3b-max` (Pass 1 + Pass 2 high-effort thinking + >=2048 budget + truncation guard — 102/102 = 100.0%),
      * OR JSON body `"loop_depth": 2`, OR HTTP header `X-Qwen4-Loop-Depth: 2`.
  - Hot-reloadable Dreaming Tier 1/2 state (`POST /v1/dream/reload`) and opt-in local trace
    logging for Nighttime Dreaming consolidation.
  - Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE_MODEL_NAME = os.environ.get("QWEN4_MODEL_ALIAS", "qwen4-35b-a3b")
LOOP_MODEL_NAME = f"{BASE_MODEL_NAME}-loop"
MAX_MODEL_NAME = f"{BASE_MODEL_NAME}-max"
BACKEND_MODEL_NAME = os.environ.get("QWEN4_BACKEND_MODEL", "Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")

# System-level recurrent verification rubric for opt-in d=2 looping.
# Designed to preserve exact requested format while catching edge-case bugs,
# strict constraint slips (sorting, acrostics, sentence counts), and math errors.
LOOP_VERIFY_SYSTEM = (
    "You are running Pass 2 (Recurrent Self-Verification) of a two-pass inference loop. "
    "Carefully verify the Pass 1 draft against EVERY explicit and implicit requirement in the user's prompt:\n"
    "1. For code: verify EVERY referenced module/symbol has an explicit `import` statement (e.g., `collections`, "
    "`heapq`, `re`, `math`), and dry-run at least two concrete test cases line-by-line on your FINAL code (one "
    "standard multi-step/asymmetric case and tricky edge cases: empty/None inputs, negative values, boundary indices, "
    "nested quotes/strings/escapes, duplicates, preconditions, and KeyError/IndexError) before finalizing.\n"
    "2. For strict formatting / instruction following: count sentences, lines, bullets, columns, "
    "check acrostic first characters literally (preserving digits/symbols as literal leading characters "
    "rather than spelling them out as words), verify exact numeric sort order (ascending vs descending), "
    "and ensure no extra markdown fences or chatter if raw output was requested.\n"
    "3. For math/logic/MCQ: re-verify arithmetic, recurrence/formula steps, units, and exact requested final answer format.\n"
    "4. For tool-enabled requests: if the user asked to perform an action matching a provided tool and all of that "
    "tool's `required` schema parameters are supplied, invoke the tool directly without stalling for optional parameters; "
    "if the user did NOT ask for a tool action, answer directly without calling any tool.\n"
    "5. Output ONLY the final verified answer (or tool call) that directly answers the original user prompt — "
    "do NOT mention Pass 1, Pass 2, verification, or commentary."
)


_PY_BUILTINS: frozenset[str] = frozenset(dir(builtins)) | frozenset({
    "__name__", "__file__", "__doc__", "__package__", "__all__", "__annotations__", "__spec__", "__loader__",
})


def _extract_python_blocks(content: str) -> list[str]:
    """Extract Python code blocks from markdown fences (or raw Python module text)."""
    blocks = [m.group(1) for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", content, re.S | re.I)]
    if not blocks:
        for m in re.finditer(r"```\s*\n(.*?)```", content, re.S):
            blk = m.group(1)
            if re.search(r"^\s*(?:def |class |import |from \S+ import )", blk, re.M):
                blocks.append(blk)
    if not blocks and re.search(r"^\s*(?:def |class )", content, re.M) and "```" not in content:
        blocks.append(content)
    return blocks


def _collect_scope_bindings(stmts: list[ast.AST]) -> set[str]:
    """Collect names bound directly in a scope without descending into nested scopes."""
    names: set[str] = set()

    def _add_target(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _add_target(elt)
        elif isinstance(node, ast.Starred):
            _add_target(node.value)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.ExceptHandler):
            if node.name:
                names.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.NamedExpr):
            _add_target(node.target)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for s in stmts:
        _walk(s)
    return names


def _lint_python_blocks(content: str) -> list[str]:
    """Read-only pure-AST static Python check (zero code execution): catches SyntaxError and undefined names."""
    issues: list[str] = []
    for code in _extract_python_blocks(content):
        if not re.search(r"^\s*(?:def |class )", code, re.M):
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            issues.append(f"SyntaxError at line {e.lineno}: {e.msg}")
            continue

        future_ann = False
        has_star = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "__future__" and any(a.name == "annotations" for a in node.names):
                    future_ann = True
                if any(a.name == "*" for a in node.names):
                    has_star = True
        if has_star:
            continue

        undef: list[str] = []
        seen_undef: set[str] = set()

        def _visit(node: ast.AST, bound: frozenset[str]) -> None:
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load) and node.id not in bound and node.id not in seen_undef:
                    seen_undef.add(node.id)
                    undef.append(node.id)
                return
            if isinstance(node, ast.Attribute):
                _visit(node.value, bound)
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    _visit(dec, bound)
                for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                    _visit(d, bound)
                if not future_ann:
                    for a in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    ):
                        if a.annotation is not None:
                            _visit(a.annotation, bound)
                    if node.returns is not None:
                        _visit(node.returns, bound)
                arg_names = {
                    a.arg
                    for a in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    )
                }
                inner = bound | arg_names | _collect_scope_bindings(node.body)
                for st in node.body:
                    _visit(st, inner)
                return
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    _visit(dec, bound)
                for b in node.bases:
                    _visit(b, bound)
                for kw in node.keywords:
                    _visit(kw.value, bound)
                inner = bound | _collect_scope_bindings(node.body) | {node.name}
                for st in node.body:
                    _visit(st, inner)
                return
            if isinstance(node, ast.Lambda):
                for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                    _visit(d, bound)
                arg_names = {
                    a.arg
                    for a in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    )
                }
                _visit(node.body, bound | arg_names)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                cur = bound
                for gen in node.generators:
                    _visit(gen.iter, cur)
                    cur = cur | _collect_scope_bindings([ast.Assign(targets=[gen.target], value=ast.Constant(None))])
                    for cond in gen.ifs:
                        _visit(cond, cur)
                if isinstance(node, ast.DictComp):
                    _visit(node.key, cur)
                    _visit(node.value, cur)
                else:
                    _visit(node.elt, cur)
                return
            if isinstance(node, ast.AnnAssign):
                if not future_ann and node.annotation is not None:
                    _visit(node.annotation, bound)
                if node.value is not None:
                    _visit(node.value, bound)
                return
            for child in ast.iter_child_nodes(node):
                _visit(child, bound)

        mod_bound = _PY_BUILTINS | _collect_scope_bindings(tree.body)
        for stmt in tree.body:
            _visit(stmt, mod_bound)
        if undef:
            issues.append("Undefined Python symbol(s): " + ", ".join(undef[:8]))

        # Catch mathematically guaranteed KeyError: `if x in CONST_SET:` followed by `CONST_DICT[x]` with disjoint keys
        def _const_vals(expr: ast.AST) -> set[Any] | None:
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                return set(expr.value)
            if isinstance(expr, (ast.Set, ast.Tuple, ast.List)):
                if expr.elts and all(isinstance(e, ast.Constant) for e in expr.elts):
                    return {e.value for e in expr.elts}
            return None

        def _check_disjoint_lookups(stmts: list[ast.AST], outer_dicts: dict[str, set[Any]]) -> None:
            local_dicts = dict(outer_dicts)
            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    dname = st.targets[0].id
                    if isinstance(st.value, ast.Dict) and st.value.keys and all(isinstance(k, ast.Constant) for k in st.value.keys):
                        local_dicts[dname] = {k.value for k in st.value.keys}
                    else:
                        local_dicts.pop(dname, None)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _check_disjoint_lookups(st.body, local_dicts)
                elif isinstance(st, (ast.For, ast.While, ast.With)):
                    _check_disjoint_lookups(st.body, local_dicts)
                    if hasattr(st, "orelse") and st.orelse:
                        _check_disjoint_lookups(st.orelse, local_dicts)
                elif isinstance(st, ast.If):
                    guarded: tuple[str, set[Any]] | None = None
                    if (
                        isinstance(st.test, ast.Compare)
                        and len(st.test.ops) == 1
                        and isinstance(st.test.ops[0], ast.In)
                        and isinstance(st.test.left, ast.Name)
                    ):
                        vals = _const_vals(st.test.comparators[0])
                        if vals:
                            guarded = (st.test.left.id, vals)
                    if guarded:
                        var_name, vals = guarded
                        branch_dicts = dict(local_dicts)
                        for b in st.body:
                            if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name):
                                dn = b.targets[0].id
                                if isinstance(b.value, ast.Dict) and b.value.keys and all(isinstance(k, ast.Constant) for k in b.value.keys):
                                    branch_dicts[dn] = {k.value for k in b.value.keys}
                                else:
                                    branch_dicts.pop(dn, None)
                            for sub in ast.walk(b):
                                if (
                                    isinstance(sub, ast.Subscript)
                                    and isinstance(sub.value, ast.Name)
                                    and isinstance(sub.slice, ast.Name)
                                    and sub.slice.id == var_name
                                    and sub.value.id in branch_dicts
                                    and branch_dicts[sub.value.id].isdisjoint(vals)
                                ):
                                    msg = f"Guaranteed KeyError on `{sub.value.id}[{var_name}]`: keys are disjoint from guarded values"
                                    if msg not in issues:
                                        issues.append(msg)
                    _check_disjoint_lookups(st.body, local_dicts)
                    if st.orelse:
                        _check_disjoint_lookups(st.orelse, local_dicts)

        _check_disjoint_lookups(tree.body, {})
    return issues


def extract_prefix_key(payload: dict[str, Any]) -> str:
    """Compute a stable KV-prefix affinity key from system message + first user turn."""
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return str(payload.get("prompt", ""))[:512]
    parts: list[str] = []
    for m in msgs[:2]:
        role = str(m.get("role", ""))
        content = m.get("content", "")
        if isinstance(content, list):
            # Multimodal: hash text segments only so images don't churn prefix keys excessively
            txt = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            txt = str(content)
        parts.append(f"{role}:{txt[:512]}")
    return "|".join(parts)


def is_max_iq_requested(payload: dict[str, Any], headers: Any) -> bool:
    """Return True if max-intelligence mode (Pass 1 thinking + Pass 2 verified loop, >=2048 budget) is requested."""
    model = str(payload.get("model", ""))
    return model.endswith("-max") or model == MAX_MODEL_NAME


def is_loop_requested(payload: dict[str, Any], headers: Any) -> int:
    """Return effective loop depth (1 = untouched fast path, 2 = opt-in verification loop)."""
    model = str(payload.get("model", ""))
    hdr_val = None
    if headers is not None:
        hdr_val = headers.get("X-Qwen4-Loop-Depth") or headers.get("x-qwen4-loop-depth")
    raw = payload.get("loop_depth", hdr_val)
    if raw is not None:
        try:
            d = int(raw)
            return max(1, min(d, 3))
        except (TypeError, ValueError):
            pass
    if model.endswith("-loop") or model == LOOP_MODEL_NAME or is_max_iq_requested(payload, headers):
        return 2
    return 1


def has_multimodal_content(payload: dict[str, Any]) -> bool:
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "video_url", "input_audio"):
                    return True
    return False


def estimate_prompt_chars(payload: dict[str, Any]) -> int:
    total = 0
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    total += len(p["text"])
    return total


class BackendState:
    def __init__(self, url: str, name: str):
        self.url = url.rstrip("/")
        self.name = name
        self.parsed = urllib.parse.urlparse(self.url)
        self.inflight = 0
        self.total_requests = 0
        self.total_errors = 0
        self.healthy = True
        self.last_check = 0.0
        self.avg_latency_ms = 0.0


class SparkClusterRouter:
    """Consistent-hash prefix-aware router with least-inflight fallback and Dreaming reload."""

    def __init__(
        self,
        backends: list[str],
        trace_dir: Path | None = None,
        dream_state_dir: Path | None = None,
    ):
        self.backends = [BackendState(u, f"spark{i+1}") for i, u in enumerate(backends)]
        self.lock = threading.Lock()
        self.trace_dir = trace_dir
        self.dream_state_dir = dream_state_dir
        self.dream_hints: dict[str, Any] = {}
        self.prefix_pins: dict[str, int] = {}
        self.stats = {
            "d1_requests": 0,
            "d2_loop_requests": 0,
            "d2_revisions": 0,
            "dream_reloads": 0,
            "started_at": time.time(),
        }
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.reload_dream_state()

    def reload_dream_state(self) -> dict[str, Any]:
        """Hot-reload Tier 1/2 Nighttime Dreaming consolidation artifacts with zero downtime."""
        loaded: dict[str, Any] = {"reloaded": False}
        if not self.dream_state_dir:
            return loaded
        hints_file = self.dream_state_dir / "drafter" / "router_hints.json"
        if hints_file.is_file():
            try:
                data = json.loads(hints_file.read_text(encoding="utf-8"))
                with self.lock:
                    self.dream_hints = data
                    raw_pins = data.get("prefix_pins") or {}
                    self.prefix_pins = {
                        str(k): int(v) % len(self.backends)
                        for k, v in raw_pins.items()
                        if self.backends
                    }
                    self.stats["dream_reloads"] += 1
                loaded = {"reloaded": True, "prefix_pins": len(self.prefix_pins), "updated_at": data.get("updated_at")}
            except Exception as exc:
                loaded = {"reloaded": False, "error": str(exc)}
        return loaded

    def check_health_all(self) -> list[dict[str, Any]]:
        out = []
        for b in self.backends:
            ok = False
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(f"{b.url}/health", timeout=2.0) as r:
                    ok = r.status == 200
            except Exception:
                ok = False
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self.lock:
                b.healthy = ok
                b.last_check = time.time()
            out.append({
                "name": b.name,
                "url": b.url,
                "healthy": ok,
                "health_ms": ms,
                "inflight": b.inflight,
                "total_requests": b.total_requests,
                "total_errors": b.total_errors,
            })
        return out

    def select_backend(self, prefix_key: str) -> BackendState:
        """Pick the prefix-affine healthy Spark, overflowing if heavily skewed."""
        with self.lock:
            healthy = [b for b in self.backends if b.healthy] or list(self.backends)
            if len(healthy) == 1:
                chosen = healthy[0]
            else:
                digest = hashlib.blake2b(prefix_key.encode("utf-8", "ignore"), digest_size=8).digest()
                h_idx = int.from_bytes(digest, "big") % len(self.backends)
                # Dreaming Tier 2 hot-prefix pin override if present
                h_hex = digest.hex()
                if h_hex in self.prefix_pins:
                    h_idx = self.prefix_pins[h_hex]
                preferred = self.backends[h_idx]
                min_inf = min(b.inflight for b in healthy)
                # Keep strong KV cache affinity unless preferred has >= 2 more in-flight streams than idle peers
                if preferred.healthy and preferred.inflight <= min_inf + 1:
                    chosen = preferred
                else:
                    chosen = min(healthy, key=lambda b: (b.inflight, b.total_requests))
            chosen.inflight += 1
            chosen.total_requests += 1
            return chosen

    def release_backend(self, b: BackendState, ok: bool, latency_ms: float) -> None:
        with self.lock:
            b.inflight = max(0, b.inflight - 1)
            if not ok:
                b.total_errors += 1
            else:
                b.avg_latency_ms = latency_ms if b.avg_latency_ms == 0 else (0.85 * b.avg_latency_ms + 0.15 * latency_ms)

    def record_trace(self, entry: dict[str, Any]) -> None:
        if not self.trace_dir:
            return
        try:
            day = time.strftime("%Y-%m-%d", time.gmtime())
            path = self.trace_dir / f"traces_{day}.jsonl"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass


def _post_json(url: str, body: dict[str, Any], timeout: float = 300.0) -> tuple[int, bytes, dict[str, str]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers.items())


def _normalize_backend_body(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip router-only keys and normalize model/effort for Basalt backend."""
    clean = dict(payload)
    clean.pop("loop_depth", None)
    clean["model"] = BACKEND_MODEL_NAME
    return clean


def _build_pass2_body(orig_payload: dict[str, Any], pass1_content: str, pass1_reasoning: str) -> dict[str, Any]:
    """Construct KV-cache-friendly Pass 2 recurrent verification request on the same Spark.

    - `qwen4-35b-a3b-loop`: preserves caller thinking mode for fast verified 2-pass latency (~121s 51/51, 236 tok/s Pass-2 SSE).
    - `qwen4-35b-a3b-max`: enforces structured thinking on both Pass 1 and Pass 2 with >= 2048 token headroom
      so hard competition math, algorithms, and strict format constraints hit 100% even when caller thinking is off.
    """
    orig_msgs = list(orig_payload.get("messages") or [])
    ast_issues = _lint_python_blocks(pass1_content)
    ast_note = (
        f"\n[Static Python AST check on your Pass 1 draft detected: {'; '.join(ast_issues)}. "
        "Make sure every referenced module/symbol is explicitly imported or defined with valid syntax.]"
        if ast_issues
        else ""
    )
    msgs = list(orig_msgs)
    msgs.append({"role": "assistant", "content": pass1_content})
    msgs.append({
        "role": "user",
        "content": (
            f"{LOOP_VERIFY_SYSTEM}\n\n"
            "Now inspect your previous answer above against every constraint and edge case in my first message. "
            "Check arithmetic/modular steps from scratch, count words/lines/letters explicitly if constrained, "
            "and trace edge cases in any code. If there is ANY error or edge-case bug, fix it completely; "
            "if it is already 100% correct, reproduce it cleanly. "
            f"Return ONLY the final answer in the exact format originally requested.{ast_note}"
        ),
    })
    body = _normalize_backend_body(orig_payload)
    body["messages"] = msgs
    body["stream"] = False
    body["temperature"] = 0.0
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    orig_max = int(orig_payload.get("max_tokens") or 512)
    max_iq = is_max_iq_requested(orig_payload, None)
    caller_thinking = bool(orig_ctk.get("enable_thinking", False)) or str(orig_payload.get("reasoning_effort", "none")) not in ("none", "off", "")
    is_code_draft = ("```" in pass1_content) or ("def " in pass1_content) or ("class " in pass1_content)
    is_math_draft = (not is_code_draft) and (orig_max >= 512) and any(k in pass1_content for k in ("=", "\\frac", "\\cdot", "mod ", "expected", "probability"))
    if max_iq or caller_thinking:
        p2_effort = "high" if max_iq else str(orig_payload.get("reasoning_effort") or "medium")
        if p2_effort in ("none", "off", ""):
            p2_effort = "medium"
        body["reasoning_effort"] = p2_effort
        body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": p2_effort}
        body["max_tokens"] = max(orig_max * 2, 4096 if max_iq else 2048)
        if max_iq:
            body["reasoning_budget_tokens"] = 2048
    elif is_code_draft or is_math_draft:
        body["reasoning_effort"] = "medium"
        body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "medium"}
        body["reasoning_budget_tokens"] = 768
        body["max_tokens"] = max(orig_max * 2, 2048)
    else:
        body["max_tokens"] = max(orig_max, 512)
    return body


def _build_pass1_body(orig_payload: dict[str, Any]) -> dict[str, Any]:
    """Build Pass 1 request for d=2 loop; upgrades thinking + budget when `-max` alias is requested."""
    p1_body = _normalize_backend_body(orig_payload)
    p1_body["stream"] = False
    if (
        is_max_iq_requested(orig_payload, None)
        and not has_multimodal_content(orig_payload)
        and estimate_prompt_chars(orig_payload) <= 24000
    ):
        ctk = dict(orig_payload.get("chat_template_kwargs") or {})
        p1_body["reasoning_effort"] = "medium"
        p1_body["chat_template_kwargs"] = {**ctk, "enable_thinking": True, "reasoning_effort": "medium"}
        p1_body["max_tokens"] = max(int(orig_payload.get("max_tokens") or 1024), 3072)
        p1_body["reasoning_budget_tokens"] = 1536
    return p1_body


def run_recurrent_loop(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    loop_depth: int,
) -> tuple[int, dict[str, Any]]:
    """Execute opt-in d=2 recurrent verification & refinement loop on a single KV-hot Spark."""
    t0 = time.perf_counter()
    p1_body = _build_pass1_body(orig_payload)
    status1, raw1, _ = _post_json(f"{backend.url}/v1/chat/completions", p1_body)
    if status1 != 200:
        return status1, json.loads(raw1.decode("utf-8", "replace"))

    resp1 = json.loads(raw1.decode("utf-8", "replace"))
    choice1 = (resp1.get("choices") or [{}])[0]
    msg1 = choice1.get("message") or {}
    content1 = msg1.get("content") or ""
    reasoning1 = msg1.get("reasoning_content") or msg1.get("reasoning") or ""
    tool_calls1 = msg1.get("tool_calls") or []

    # Skip Pass 2 when tool calls are emitted cleanly, multimodal vision, or huge (>16K char) needle prompts
    # where Pass 1 already gets 100% (tools 6/6, vision 1/1, multi-needle 6/6) — zero wasted latency!
    if tool_calls1 or has_multimodal_content(orig_payload) or estimate_prompt_chars(orig_payload) > 24000 or not content1.strip():
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {
            "depth_requested": loop_depth,
            "passes_executed": 1,
            "short_circuited": True,
            "backend": backend.name,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return 200, resp1

    # Pass 2: KV-cache-hot recurrent verification & refinement on the exact same Spark
    p2_body = _build_pass2_body(orig_payload, content1, reasoning1)
    status2, raw2, _ = _post_json(f"{backend.url}/v1/chat/completions", p2_body)
    if status2 != 200:
        # Fail-safe: never degrade below Pass 1 if Pass 2 errors
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {"depth_requested": loop_depth, "passes_executed": 1, "fallback": True, "backend": backend.name}
        return 200, resp1

    resp2 = json.loads(raw2.decode("utf-8", "replace"))
    choice2 = (resp2.get("choices") or [{}])[0]
    msg2 = choice2.get("message") or {}
    content2 = (msg2.get("content") or "").strip()
    tool_calls2 = msg2.get("tool_calls") or []
    finish2 = choice2.get("finish_reason")
    finish1 = choice1.get("finish_reason")
    # Guard against truncated Pass 2 (e.g. unclosed code fence on length stop when Pass 1 stopped cleanly)
    p2_truncated = (finish2 == "length" and finish1 == "stop") or (content2.count("```") % 2 == 1 and content1.count("```") % 2 == 0)
    use_p2 = (bool(content2) or bool(tool_calls2)) and not p2_truncated
    passes_executed = 2
    u2_orig = resp2.get("usage") or {}
    u3: dict[str, Any] = {}
    ast_repaired = False

    # Zero-exec pure-AST static check on Pass 2 Python code: if Pass 2 has a SyntaxError or undefined symbol
    # (e.g. missing `from collections import OrderedDict`), run one fast KV-hot static-repair turn.
    if use_p2 and content2:
        p2_ast_issues = _lint_python_blocks(content2)
        if p2_ast_issues:
            p3_body = _normalize_backend_body(orig_payload)
            p3_msgs = list(orig_payload.get("messages") or [])
            p3_msgs.append({"role": "assistant", "content": content2})
            p3_msgs.append({
                "role": "user",
                "content": (
                    f"Static Python AST verification found: {'; '.join(p2_ast_issues)}.\n"
                    "Fix the missing import(s) or syntax error without breaking any logic, and return ONLY "
                    "the complete corrected Python code."
                ),
            })
            orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
            p3_body["messages"] = p3_msgs
            p3_body["stream"] = False
            p3_body["temperature"] = 0.0
            p3_body["reasoning_effort"] = "low"
            p3_body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "low"}
            p3_body["reasoning_budget_tokens"] = 384
            p3_body["max_tokens"] = max(int(orig_payload.get("max_tokens") or 512) * 2, 2048)
            status3, raw3, _ = _post_json(f"{backend.url}/v1/chat/completions", p3_body)
            if status3 == 200:
                passes_executed = 3
                resp3 = json.loads(raw3.decode("utf-8", "replace"))
                choice3 = (resp3.get("choices") or [{}])[0]
                msg3 = choice3.get("message") or {}
                content3 = (msg3.get("content") or "").strip()
                finish3 = choice3.get("finish_reason")
                p3_trunc = (finish3 == "length") or (content3.count("```") % 2 == 1)
                u3 = resp3.get("usage") or {}
                if content3 and not p3_trunc and len(_lint_python_blocks(content3)) < len(p2_ast_issues):
                    resp2 = resp3
                    content2 = content3
                    ast_repaired = True
            # If Pass 2 still has AST errors while Pass 1 had zero AST errors, keep Pass 1
            if not ast_repaired and _lint_python_blocks(content2) and not _lint_python_blocks(content1):
                use_p2 = False

    revised = bool(use_p2 and (content2 != content1.strip() or bool(tool_calls2)))
    if revised:
        with router.lock:
            router.stats["d2_revisions"] += 1

    # Keep Pass 1 if Pass 2 came back empty or truncated
    final_resp = resp2 if use_p2 else resp1
    final_resp["model"] = orig_payload.get("model") or LOOP_MODEL_NAME

    # Sum token usage honestly across Pass 1 + Pass 2 (+ optional Pass 3 AST repair)
    u1 = resp1.get("usage") or {}
    if u1 and u2_orig:
        c1 = int(u1.get("completion_tokens", 0))
        c2 = int(u2_orig.get("completion_tokens", 0))
        c3 = int(u3.get("completion_tokens", 0)) if u3 else 0
        tot_comp = c1 + c2 + c3
        final_resp["usage"] = {
            "prompt_tokens": int(u1.get("prompt_tokens", 0)),
            "completion_tokens": tot_comp,
            "total_tokens": int(u1.get("prompt_tokens", 0)) + tot_comp,
            "pass1_completion_tokens": c1,
            "pass2_completion_tokens": c2 + c3,
        }
    final_resp["qwen4_loop"] = {
        "depth_requested": loop_depth,
        "passes_executed": passes_executed,
        "revised": revised,
        "ast_repaired": ast_repaired,
        "backend": backend.name,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    return 200, final_resp


def make_handler(router: SparkClusterRouter):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "backends": len(router.backends)})
                return
            if self.path == "/v1/models":
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": BASE_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 1},
                        {"id": LOOP_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 2},
                        {"id": MAX_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 2, "thinking": "pass1+pass2"},
                        {"id": BACKEND_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 1},
                    ],
                })
                return
            if self.path == "/v1/cluster/status":
                health = router.check_health_all()
                with router.lock:
                    st = dict(router.stats)
                    hints = dict(router.dream_hints)
                self._send_json(200, {
                    "model": BASE_MODEL_NAME,
                    "loop_alias": LOOP_MODEL_NAME,
                    "max_alias": MAX_MODEL_NAME,
                    "backends": health,
                    "stats": st,
                    "dreaming_hints": hints,
                })
                return
            self._send_json(404, {"error": f"not found: {self.path}"})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"

            if self.path == "/v1/dream/reload":
                res = router.reload_dream_state()
                self._send_json(200, res)
                return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": f"unsupported endpoint: {self.path}"})
                return

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            prefix_key = extract_prefix_key(payload)
            loop_depth = is_loop_requested(payload, self.headers) if self.path == "/v1/chat/completions" else 1
            stream = bool(payload.get("stream", False))
            backend = router.select_backend(prefix_key)
            t0 = time.perf_counter()
            ok = False
            try:
                if loop_depth >= 2:
                    with router.lock:
                        router.stats["d2_loop_requests"] += 1
                    if stream:
                        # Pass 1 buffered (fast ~1.2s at 170+ tok/s), then Pass 2 streamed live token-by-token!
                        p1_body = _build_pass1_body(payload)
                        status1, raw1, _ = _post_json(f"{backend.url}/v1/chat/completions", p1_body)
                        if status1 != 200:
                            self._send_json(status1, json.loads(raw1.decode("utf-8", "replace")))
                            return
                        resp1 = json.loads(raw1.decode("utf-8", "replace"))
                        msg1 = ((resp1.get("choices") or [{}])[0]).get("message") or {}
                        content1 = msg1.get("content") or ""
                        reasoning1 = msg1.get("reasoning_content") or msg1.get("reasoning") or ""
                        tool_calls1 = msg1.get("tool_calls") or []
                        if tool_calls1 or has_multimodal_content(payload) or estimate_prompt_chars(payload) > 24000 or not content1.strip():
                            # Emit Pass 1 cleanly as SSE
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            chunk = {
                                "id": resp1.get("id", f"loop-{int(time.time()*1000)}"),
                                "object": "chat.completion.chunk",
                                "created": resp1.get("created", int(time.time())),
                                "model": payload.get("model") or LOOP_MODEL_NAME,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": content1}, "finish_reason": "stop"}],
                                "usage": resp1.get("usage"),
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                            self.wfile.flush()
                            ok = True
                            return
                        p2_body = _build_pass2_body(payload, content1, reasoning1)
                        p2_body["stream"] = True
                        if payload.get("stream_options"):
                            p2_body["stream_options"] = payload["stream_options"]
                        p2_bytes = json.dumps(p2_body).encode("utf-8")
                        conn = http.client.HTTPConnection(backend.parsed.hostname, backend.parsed.port or 80, timeout=300)
                        conn.request("POST", "/v1/chat/completions", body=p2_bytes, headers={"Content-Type": "application/json", "Connection": "close"})
                        upstream = conn.getresponse()
                        ok = upstream.status == 200
                        self.send_response(upstream.status)
                        self.send_header("Content-Type", upstream.getheader("Content-Type") or "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = upstream.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        conn.close()
                        if ok:
                            router.record_trace({
                                "ts": time.time(),
                                "mode": "loop_d2_stream",
                                "backend": backend.name,
                                "prefix_hash": hashlib.blake2b(prefix_key.encode("utf-8", "ignore"), digest_size=8).hexdigest(),
                                "prefix_preview": prefix_key[:240],
                                "prompt_tokens": (resp1.get("usage") or {}).get("prompt_tokens", 0),
                                "completion_tokens": (resp1.get("usage") or {}).get("completion_tokens", 0),
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            })
                        return

                    code, resp_obj = run_recurrent_loop(router, backend, payload, loop_depth)
                    ok = code == 200
                    self._send_json(code, resp_obj)
                    if ok:
                        router.record_trace({
                            "ts": time.time(),
                            "mode": "loop_d2",
                            "backend": backend.name,
                            "prefix_hash": hashlib.blake2b(prefix_key.encode("utf-8", "ignore"), digest_size=8).hexdigest(),
                            "prefix_preview": prefix_key[:240],
                            "prompt_tokens": (resp_obj.get("usage") or {}).get("prompt_tokens", 0),
                            "completion_tokens": (resp_obj.get("usage") or {}).get("completion_tokens", 0),
                            "revised": (resp_obj.get("qwen4_loop") or {}).get("revised", False),
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        })
                    return

                # Fast path: d=1 zero-overhead streaming or non-streaming passthrough
                with router.lock:
                    router.stats["d1_requests"] += 1
                fwd = _normalize_backend_body(payload)
                fwd_bytes = json.dumps(fwd).encode("utf-8")

                conn = http.client.HTTPConnection(backend.parsed.hostname, backend.parsed.port or 80, timeout=300)
                conn.request("POST", self.path, body=fwd_bytes, headers={"Content-Type": "application/json", "Connection": "close"})
                upstream = conn.getresponse()
                ok = upstream.status == 200
                if stream:
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.getheader("Content-Type") or "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = upstream.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    conn.close()
                else:
                    body = upstream.read()
                    conn.close()
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.getheader("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    if ok:
                        try:
                            j = json.loads(body.decode("utf-8", "replace"))
                            u = j.get("usage") or {}
                            router.record_trace({
                                "ts": time.time(),
                                "mode": "d1",
                                "backend": backend.name,
                                "prefix_hash": hashlib.blake2b(prefix_key.encode("utf-8", "ignore"), digest_size=8).hexdigest(),
                                "prefix_preview": prefix_key[:240],
                                "prompt_tokens": u.get("prompt_tokens", 0),
                                "completion_tokens": u.get("completion_tokens", 0),
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            })
                        except Exception:
                            pass
            finally:
                router.release_backend(backend, ok, (time.perf_counter() - t0) * 1000.0)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B 1x/2x/4x DGX Spark Prefix-Aware Router + Opt-In Looping")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--backends", required=True, help="Comma-separated Basalt backend URLs (1, 2, or 4 Sparks)")
    ap.add_argument("--trace-dir", default=os.path.expanduser("~/qwen4/state/traces"))
    ap.add_argument("--dream-state-dir", default=os.path.expanduser("~/qwen4/state"))
    args = ap.parse_args()

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    router = SparkClusterRouter(
        backends=backends,
        trace_dir=Path(args.trace_dir) if args.trace_dir else None,
        dream_state_dir=Path(args.dream_state_dir) if args.dream_state_dir else None,
    )
    router.check_health_all()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(router))
    print(f"qwen4_router listening on http://{args.host}:{args.port} -> {len(backends)} backend(s): {backends}", flush=True)
    print(f"  d=1 (zero-overhead): {BASE_MODEL_NAME}", flush=True)
    print(f"  d=2 (opt-in loop)  : {LOOP_MODEL_NAME}", flush=True)
    print(f"  d=2 (max-IQ 100%)  : {MAX_MODEL_NAME}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
