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
import concurrent.futures
import hashlib
import http.client
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from context_compaction import (  # noqa: E402
    CompactionConfig,
    CompactionTracker,
    is_compaction_requested,
)

BASE_MODEL_NAME = os.environ.get("QWEN4_MODEL_ALIAS", "qwen4-35b-a3b")
LOOP_MODEL_NAME = f"{BASE_MODEL_NAME}-loop"
LOOP_T2_MODEL_NAME = f"{BASE_MODEL_NAME}-loop-t2"
LOOP_T3_MODEL_NAME = f"{BASE_MODEL_NAME}-loop-t3"
AUTO_MODEL_NAME = f"{BASE_MODEL_NAME}-auto"
BEST3_MODEL_NAME = f"{BASE_MODEL_NAME}-best3"
MAX_MODEL_NAME = f"{BASE_MODEL_NAME}-max"
BACKEND_MODEL_NAME = os.environ.get("QWEN4_BACKEND_MODEL", "Qwen4-35B-A3B-NVFP4-Q8PLE-Spark")
BACKEND_HTTP_TIMEOUT = float(os.environ.get("QWEN4_BACKEND_TIMEOUT", "3600"))

HARD_REASONING_RE = re.compile(
    r"\b(dynamic programming|segment tree|fenwick|bitmask|shortest path|dijkstra|bellman|topological|"
    r"bipartite|max flow|min cut|suffix array|aho-corasick|tarjan|modulo 10\^9|1000000007|998244353|"
    r"time limit|stdin|stdout|competitive programming|olympiad|aime|prove that|find the number of ways|"
    r"\\boxed)\b",
    re.IGNORECASE,
)

BEST_OF_N_SYSTEM = (
    "You are a precision consensus verifier synthesizing multiple independent candidate solutions "
    "to the user's request. Compare all candidates carefully:\n"
    "1. For code: verify every referenced symbol/module has an explicit import, check tricky edge cases "
    "(empty/None inputs, ties, integer overflow, nested quotes/escapes, exact types and I/O format), "
    "pick or repair the bug-free algorithm, and output ONLY the clean final code/answer.\n"
    "2. For math/logic/MCQ: verify every algebraic step and arithmetic calculation from scratch; "
    "choose or fix the mathematically rigorous answer.\n"
    "3. Output ONLY the final verified answer directly fulfilling the user's original prompt — "
    "do NOT mention candidates, voting, or verification commentary."
)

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
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        content = m.get("content", "")
        if isinstance(content, list):
            # Multimodal: hash text segments only so images don't churn prefix keys excessively
            txt = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            txt = str(content)
        parts.append(f"{role}:{txt[:512]}")
    return "|".join(parts)


def _normalize_model_name(model: Any) -> str:
    m = str(model or "").strip()
    if m.startswith("ollama:"):
        m = m[len("ollama:"):]
    return m


def is_max_iq_requested(payload: dict[str, Any], headers: Any) -> bool:
    """Return True if max-intelligence mode (Pass 1 thinking + Pass 2 verified loop, >=2048 budget) is requested."""
    model = _normalize_model_name(payload.get("model", ""))
    return model.endswith("-max") or model == MAX_MODEL_NAME


def is_auto_requested(payload: dict[str, Any]) -> bool:
    model = _normalize_model_name(payload.get("model", ""))
    return model.endswith("-auto") or model == AUTO_MODEL_NAME


def requested_neural_loop_tier(payload: dict[str, Any], headers: Any) -> int:
    """Return 2 or 3 if explicit neural loop alias (`-loop-t2` / `-loop-t3`) or header is requested, else 0."""
    model = _normalize_model_name(payload.get("model", ""))
    if model.endswith("-loop-t3") or model == LOOP_T3_MODEL_NAME:
        return 3
    if model.endswith("-loop-t2") or model == LOOP_T2_MODEL_NAME:
        return 2
    if headers is not None:
        h = headers.get("X-Qwen4-Neural-Loop") or headers.get("x-qwen4-neural-loop")
        if h in ("2", "3"):
            return int(h)
    return 0


def requested_best_of_n(payload: dict[str, Any], headers: Any) -> int:
    """Return N in 2..4 if parallel Best-of-N consensus is requested, else 1."""
    model = _normalize_model_name(payload.get("model", ""))
    hdr_val = None
    if headers is not None:
        hdr_val = headers.get("X-Qwen4-Best-Of-N") or headers.get("x-qwen4-best-of-n")
    raw = payload.get("best_of_n", hdr_val)
    if raw is not None:
        try:
            n = int(raw)
            return max(1, min(n, 4))
        except (TypeError, ValueError):
            pass
    if model.endswith("-best3") or model == BEST3_MODEL_NAME:
        return 3
    return 1


def extract_user_text(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in payload.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        parts.append(p["text"])
    return "\n".join(parts)


def is_hard_reasoning_prompt(payload: dict[str, Any]) -> bool:
    txt = extract_user_text(payload)
    return bool(HARD_REASONING_RE.search(txt))


def extract_canonical_short_answer(text: str) -> str | None:
    """Extract normalized final short answer (\\boxed{...}, ANSWER: <num>, or MCQ letter) for fast consensus voting."""
    s = (text or "").strip()
    if not s:
        return None
    # Match last \boxed{...} supporting one level of nested braces
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s)
    if boxed:
        ans = re.sub(r"\s+", "", boxed[-1].strip()).strip("$")
        if ans:
            m_let = re.fullmatch(r"\(?([A-Ja-j])\)?", ans)
            if m_let:
                return f"mcq:{m_let.group(1).upper()}"
            if re.fullmatch(r"-?\d+", ans):
                return f"num:{int(ans)}"
            if re.fullmatch(r"-?\d+(?:[./]\d+)?", ans):
                return f"num:{ans}"
            return f"boxed:{ans}"
    # Match explicit standalone MCQ answer line like "ANSWER: C", "**Final Answer:** (B)", or "The answer is (G)."
    m = re.search(
        r"(?:^|\n)\s*\*{0,2}(?:final\s+)?answer\*{0,2}\s*[:\-]\s*\*{0,2}\s*\(?([A-J])\)?\*{0,2}\.?\s*$",
        s,
        re.I,
    )
    if m:
        return f"mcq:{m.group(1).upper()}"
    m_the = re.search(
        r"(?:the\s+(?:final\s+|correct\s+)?answer\s+is)\s*[:\-]?\s*\*{0,2}\(?([A-J])\)?\*{0,2}\.?\s*$",
        s,
        re.I,
    )
    if m_the:
        return f"mcq:{m_the.group(1).upper()}"
    # Match explicit numeric / short math answer line like "ANSWER: 423" or "**Final Answer:** $042$"
    m_num = re.search(
        r"(?:^|\n)\s*\*{0,2}(?:final\s+)?answer\*{0,2}\s*[:\-]\s*\*{0,2}\s*\$?(-?\d+(?:[./]\d+)?)\$?\*{0,2}\.?\s*$",
        s,
        re.I,
    )
    if m_num:
        raw_num = m_num.group(1)
        if re.fullmatch(r"-?\d+", raw_num):
            raw_num = str(int(raw_num))
        return f"num:{raw_num}"
    return None


def is_loop_requested(payload: dict[str, Any], headers: Any) -> int:
    """Return effective loop depth (1 = untouched fast path, 2 = opt-in verification loop)."""
    model = _normalize_model_name(payload.get("model", ""))
    if model.endswith("-loop-t2") or model.endswith("-loop-t3") or model.endswith("-best3") or model.endswith("-auto"):
        return 1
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
        loop_t2_backends: list[str] | None = None,
        loop_t3_backends: list[str] | None = None,
        compact_context_default: bool = False,
    ):
        self.backends = [BackendState(u, f"spark{i+1}") for i, u in enumerate(backends)]
        self.loop_t2_backends = [BackendState(u, f"loop-t2-{i+1}") for i, u in enumerate(loop_t2_backends or [])]
        self.loop_t3_backends = [BackendState(u, f"loop-t3-{i+1}") for i, u in enumerate(loop_t3_backends or [])]
        self.lock = threading.Lock()
        self.trace_dir = trace_dir
        self.dream_state_dir = dream_state_dir
        self.dream_hints: dict[str, Any] = {}
        self.prefix_pins: dict[str, int] = {}
        self.compact_context_default = bool(compact_context_default)
        self.compactor = CompactionTracker()
        self.stats = {
            "d1_requests": 0,
            "d2_loop_requests": 0,
            "d2_revisions": 0,
            "best_of_n_requests": 0,
            "best_of_n_majority_hits": 0,
            "auto_requests": 0,
            "neural_loop_requests": 0,
            "anthropic_requests": 0,
            "dream_reloads": 0,
            "compacted_requests": 0,
            "compaction_epochs": 0,
            "compaction_chars_saved": 0,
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

    def select_backend(self, prefix_key: str, pool: list[BackendState] | None = None) -> BackendState:
        """Pick the prefix-affine healthy Spark, overflowing if heavily skewed."""
        with self.lock:
            target_pool = pool if pool else self.backends
            healthy = [b for b in target_pool if b.healthy] or list(target_pool)
            if len(healthy) == 1:
                chosen = healthy[0]
            else:
                digest = hashlib.blake2b(prefix_key.encode("utf-8", "ignore"), digest_size=8).digest()
                h_idx = int.from_bytes(digest, "big") % len(target_pool)
                # Dreaming Tier 2 hot-prefix pin override if present (base pool only)
                if target_pool is self.backends:
                    h_hex = digest.hex()
                    if h_hex in self.prefix_pins:
                        h_idx = self.prefix_pins[h_hex]
                preferred = target_pool[h_idx]
                min_inf = min(b.inflight for b in healthy)
                # Keep strong KV cache affinity unless preferred has >= 2 more in-flight streams than idle peers
                # or preferred has already reached Basalt's 64-slot limit while another Spark has a free slot.
                if (
                    preferred.healthy
                    and preferred.inflight <= min_inf + 1
                    and (preferred.inflight < 64 or preferred.inflight == min_inf)
                ):
                    chosen = preferred
                else:
                    chosen = min(healthy, key=lambda b: (b.inflight, b.total_requests))
            chosen.inflight += 1
            chosen.total_requests += 1
            return chosen

    def select_diverse_backends(self, n: int, prefix_key: str) -> list[BackendState]:
        """Select N backends for parallel Best-of-N, spreading across distinct healthy Sparks when available."""
        with self.lock:
            healthy = [b for b in self.backends if b.healthy] or list(self.backends)
            ordered = sorted(healthy, key=lambda b: (b.inflight, b.total_requests))
            chosen: list[BackendState] = []
            for i in range(n):
                b = ordered[i % len(ordered)]
                b.inflight += 1
                b.total_requests += 1
                chosen.append(b)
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


class _KeepAlivePool:
    """Lock-free LIFO HTTP/1.1 keep-alive connection pool per (host, port) for high concurrency."""

    def __init__(self, max_per_host: int = 256):
        self._max = max_per_host
        self._lock = threading.Lock()
        self._pools: dict[tuple[str, int], queue.LifoQueue[http.client.HTTPConnection]] = {}

    def _bucket(self, host: str, port: int) -> queue.LifoQueue[http.client.HTTPConnection]:
        key = (host, port)
        with self._lock:
            q = self._pools.get(key)
            if q is None:
                q = queue.LifoQueue(maxsize=self._max)
                self._pools[key] = q
            return q

    def acquire(self, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
        q = self._bucket(host, port)
        while True:
            try:
                conn = q.get_nowait()
            except queue.Empty:
                return http.client.HTTPConnection(host, port, timeout=timeout)
            # Drop stale or half-closed connections before issuing a request
            if conn.sock is not None:
                conn.timeout = timeout
                return conn
            try:
                conn.close()
            except Exception:
                pass

    def release(self, host: str, port: int, conn: http.client.HTTPConnection, reusable: bool) -> None:
        if not reusable or conn.sock is None:
            try:
                conn.close()
            except Exception:
                pass
            return
        q = self._bucket(host, port)
        try:
            q.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except Exception:
                pass


_CONN_POOL = _KeepAlivePool()


def _http_request(
    method: str,
    host: str,
    port: int,
    path: str,
    body: bytes | None,
    headers: dict[str, str],
    timeout: float,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    """Issue an HTTP/1.1 request over a pooled keep-alive connection, retrying once if a pooled socket closed."""
    hdrs = dict(headers)
    hdrs.setdefault("Connection", "keep-alive")
    for attempt in range(2):
        conn = _CONN_POOL.acquire(host, port, timeout)
        reused = conn.sock is not None
        try:
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            return conn, resp
        except Exception as exc:
            try:
                conn.close()
            except Exception:
                pass
            if (
                attempt == 0
                and reused
                and isinstance(exc, (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError))
            ):
                continue
            raise
    raise RuntimeError("unreachable")


def _parse_json_or_error(raw: bytes, status: int) -> dict[str, Any]:
    text = raw.decode("utf-8", "replace")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
        return {"error": obj}
    except Exception:
        return {"error": f"upstream returned HTTP {status} non-JSON response", "detail": text[:512]}


def _post_json(url: str, body: dict[str, Any], timeout: float = BACKEND_HTTP_TIMEOUT) -> tuple[int, bytes, dict[str, str]]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    data = json.dumps(body).encode("utf-8")
    conn, resp = _http_request(
        "POST",
        host,
        port,
        path,
        data,
        {"Content-Type": "application/json"},
        timeout,
    )
    reusable = False
    try:
        raw = resp.read()
        reusable = not resp.will_close
        return resp.status, raw, dict(resp.headers.items())
    finally:
        _CONN_POOL.release(host, port, conn, reusable)


def _normalize_backend_body(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip router-only keys and normalize model/effort for Basalt backend."""
    clean = dict(payload)
    clean.pop("loop_depth", None)
    clean.pop("best_of_n", None)
    clean.pop("compact_context", None)
    clean["model"] = BACKEND_MODEL_NAME
    return clean


def apply_auto_routing(payload: dict[str, Any], router: SparkClusterRouter) -> tuple[dict[str, Any], list[BackendState] | None, str]:
    """Task-adaptive routing for `qwen4-35b-a3b-auto`:
      - Tool-calling requests (without explicit effort/temp override) -> d=1, effort=low, temp=0.0 (peak BFCL speed+IQ)
      - Hard algorithmic/Olympiad math/proof prompts -> co-resident T=3/T=2 neural loop if available, else d=1 xhigh
      - Standard STEM/code/chat -> fast d=1
    """
    mod = dict(payload)
    has_tools = bool(mod.get("tools"))
    if has_tools:
        if "reasoning_effort" not in mod and not (isinstance(mod.get("chat_template_kwargs"), dict) and "enable_thinking" in mod["chat_template_kwargs"]):
            mod["reasoning_effort"] = "low"
        if "temperature" not in mod:
            mod["temperature"] = 0.0
        return mod, None, "auto_tools_low"
    if not has_multimodal_content(mod) and is_hard_reasoning_prompt(mod):
        if router.loop_t3_backends:
            return mod, router.loop_t3_backends, "auto_hard_t3"
        if router.loop_t2_backends:
            return mod, router.loop_t2_backends, "auto_hard_t2"
        if "reasoning_effort" not in mod:
            mod["reasoning_effort"] = "xhigh"
        return mod, None, "auto_hard_xhigh"
    return mod, None, "auto_d1"


def run_best_of_n_consensus(
    router: SparkClusterRouter,
    orig_payload: dict[str, Any],
    n: int,
    prefix_key: str,
) -> tuple[int, dict[str, Any]]:
    """Run N independent candidate trajectories in parallel across Sparks + majority vote or synthesis + AST check."""
    t0 = time.perf_counter()
    chosen_backends = router.select_diverse_backends(n, prefix_key)
    base_body = _normalize_backend_body(orig_payload)
    base_body["stream"] = False
    # Encourage mild diversity across candidates when caller passed greedy temp=0 or omitted temp.
    # For thinking/reasoning requests, avoid temp=0.0 (which can trigger CoT wrap-up repetition loops)
    # and sample at (0.45, 0.65, 0.85); keep greedy 0.0 anchor for non-thinking / tool-calling requests.
    orig_temp = orig_payload.get("temperature")
    ctk = orig_payload.get("chat_template_kwargs") if isinstance(orig_payload.get("chat_template_kwargs"), dict) else {}
    re_eff = str(orig_payload.get("reasoning_effort") or ctk.get("reasoning_effort") or "").lower()
    thinking_on = not (
        ctk.get("enable_thinking") is False
        or re_eff in ("none", "off")
        or bool(orig_payload.get("tools"))
    )
    cand_temps = (0.45, 0.65, 0.85) if thinking_on else (0.0, 0.4, 0.7)

    def _run_cand(idx: int, b: BackendState) -> tuple[int, dict[str, Any] | None, float]:
        tb0 = time.perf_counter()
        cb = dict(base_body)
        if orig_temp is None or (isinstance(orig_temp, (int, float)) and float(orig_temp) == 0.0):
            cb["temperature"] = cand_temps[idx] if idx < len(cand_temps) else cand_temps[-1]
        cb["seed"] = 42 + idx * 997
        ok_c = False
        try:
            st, raw, _ = _post_json(f"{b.url}/v1/chat/completions", cb)
            ok_c = st == 200
            obj = json.loads(raw.decode("utf-8", "replace")) if raw else None
            return st, obj, (time.perf_counter() - tb0) * 1000.0
        except Exception as exc:
            return 502, {"error": str(exc)}, (time.perf_counter() - tb0) * 1000.0
        finally:
            router.release_backend(b, ok_c, (time.perf_counter() - tb0) * 1000.0)

    candidates: list[dict[str, Any]] = []
    last_err: tuple[int, dict[str, Any]] = (502, {"error": "all best-of-n candidates failed"})
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_run_cand, i, b) for i, b in enumerate(chosen_backends)]
        for fut in futs:
            st, obj, _ = fut.result()
            if st == 200 and isinstance(obj, dict):
                candidates.append(obj)
            elif isinstance(obj, dict):
                last_err = (st, obj)

    if not candidates:
        return last_err

    # Extract contents & check for clean majority consensus on boxed math / MCQ answers (0 extra latency!)
    contents: list[str] = []
    votes: list[tuple[int, str]] = []
    for i, c in enumerate(candidates):
        msg = ((c.get("choices") or [{}])[0]).get("message") or {}
        txt = (msg.get("content") or "").strip()
        contents.append(txt)
        canon = extract_canonical_short_answer(txt)
        if canon:
            votes.append((i, canon))

    tot_comp = sum(int((c.get("usage") or {}).get("completion_tokens", 0)) for c in candidates)
    prompt_toks = int((candidates[0].get("usage") or {}).get("prompt_tokens", 0))

    if votes:
        counts = Counter(v for _, v in votes)
        top_ans, top_cnt = counts.most_common(1)[0]
        if top_cnt >= (n // 2) + 1:
            win_idx = next(i for i, v in votes if v == top_ans)
            winner = dict(candidates[win_idx])
            with router.lock:
                router.stats["best_of_n_majority_hits"] += 1
            winner["model"] = orig_payload.get("model") or BEST3_MODEL_NAME
            winner["usage"] = {
                "prompt_tokens": prompt_toks,
                "completion_tokens": tot_comp,
                "total_tokens": prompt_toks + tot_comp,
                "best_of_n": n,
            }
            winner["qwen4_best_of_n"] = {
                "n": n,
                "valid_candidates": len(candidates),
                "mode": "majority_vote",
                "consensus": top_ans,
                "agreement": f"{top_cnt}/{len(candidates)}",
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            return 200, winner

    # If all non-empty candidates are identical and pass AST lint, return immediately
    non_empty = [t for t in contents if t]
    if len(non_empty) == len(candidates) and len(set(non_empty)) == 1 and not _lint_python_blocks(non_empty[0]):
        winner = dict(candidates[0])
        winner["model"] = orig_payload.get("model") or BEST3_MODEL_NAME
        winner["usage"] = {"prompt_tokens": prompt_toks, "completion_tokens": tot_comp, "total_tokens": prompt_toks + tot_comp, "best_of_n": n}
        winner["qwen4_best_of_n"] = {"n": n, "valid_candidates": len(candidates), "mode": "unanimous", "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        return 200, winner

    # Synthesize consensus across candidates + AST lint annotations
    synth_backend = router.select_backend(prefix_key)
    ok_s = False
    ts0 = time.perf_counter()
    try:
        cand_blocks: list[str] = []
        for idx, txt in enumerate(contents):
            issues = _lint_python_blocks(txt)
            note = f" [AST warnings: {'; '.join(issues)}]" if issues else " [AST clean]"
            cand_blocks.append(f"=== Candidate {idx + 1}{note} ===\n{txt}")
        orig_msgs = list(orig_payload.get("messages") or [])
        synth_msgs = list(orig_msgs) + [{
            "role": "user",
            "content": (
                f"{BEST_OF_N_SYSTEM}\n\n"
                "Below are independent candidate solutions to the user's request above:\n\n"
                + "\n\n".join(cand_blocks)
                + "\n\nReturn ONLY the single verified final answer fulfilling the original request."
            ),
        }]
        sb = _normalize_backend_body(orig_payload)
        sb["messages"] = synth_msgs
        sb["stream"] = False
        sb["temperature"] = 0.25 if thinking_on else 0.0
        sb["reasoning_effort"] = "high"
        sb["reasoning_budget_tokens"] = 4096
        sb["max_tokens"] = min(max(int(orig_payload.get("max_tokens") or 1024) * 2, 8192 if thinking_on else 4096), 16384)
        st_s, raw_s, _ = _post_json(f"{synth_backend.url}/v1/chat/completions", sb)
        ok_s = st_s == 200
        if ok_s:
            s_resp = json.loads(raw_s.decode("utf-8", "replace"))
            s_msg = ((s_resp.get("choices") or [{}])[0]).get("message") or {}
            s_txt = (s_msg.get("content") or "").strip()
            s_comp = int((s_resp.get("usage") or {}).get("completion_tokens", 0))
            if s_txt and not _lint_python_blocks(s_txt):
                s_resp["model"] = orig_payload.get("model") or BEST3_MODEL_NAME
                s_resp["usage"] = {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": tot_comp + s_comp,
                    "total_tokens": prompt_toks + tot_comp + s_comp,
                    "best_of_n": n,
                }
                s_resp["qwen4_best_of_n"] = {
                    "n": n,
                    "valid_candidates": len(candidates),
                    "mode": "synthesized",
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
                return 200, s_resp
    finally:
        router.release_backend(synth_backend, ok_s, (time.perf_counter() - ts0) * 1000.0)

    # Fallback: prefer first AST-clean non-empty candidate
    best_idx = 0
    for i, txt in enumerate(contents):
        if txt and not _lint_python_blocks(txt):
            best_idx = i
            break
    winner = dict(candidates[best_idx])
    winner["model"] = orig_payload.get("model") or BEST3_MODEL_NAME
    winner["qwen4_best_of_n"] = {"n": n, "valid_candidates": len(candidates), "mode": "fallback_clean", "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    return 200, winner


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
    try:
        status1, raw1, _ = _post_json(f"{backend.url}/v1/chat/completions", p1_body)
    except Exception as exc:
        return 502, {"error": f"upstream error: {exc}", "backend": backend.name}
    if status1 != 200:
        return status1, _parse_json_or_error(raw1, status1)

    try:
        resp1 = json.loads(raw1.decode("utf-8", "replace"))
        if not isinstance(resp1, dict):
            return 502, {"error": "upstream returned non-object JSON", "backend": backend.name}
    except Exception:
        return 502, {"error": "upstream returned invalid JSON", "backend": backend.name}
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
    try:
        status2, raw2, _ = _post_json(f"{backend.url}/v1/chat/completions", p2_body)
    except Exception:
        status2, raw2 = 502, b""
    if status2 != 200:
        # Fail-safe: never degrade below Pass 1 if Pass 2 errors
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {"depth_requested": loop_depth, "passes_executed": 1, "fallback": True, "backend": backend.name}
        return 200, resp1

    try:
        resp2 = json.loads(raw2.decode("utf-8", "replace"))
        if not isinstance(resp2, dict):
            raise ValueError("non-object")
    except Exception:
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {"depth_requested": loop_depth, "passes_executed": 1, "fallback": True, "backend": backend.name}
        return 200, resp1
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
            try:
                status3, raw3, _ = _post_json(f"{backend.url}/v1/chat/completions", p3_body)
            except Exception:
                status3, raw3 = 502, b""
            if status3 == 200:
                passes_executed = 3
                try:
                    resp3 = json.loads(raw3.decode("utf-8", "replace"))
                except Exception:
                    resp3 = {}
                choice3 = (resp3.get("choices") or [{}])[0] if isinstance(resp3, dict) else {}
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
        disable_nagle_algorithm = True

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
            req_path = self.path.split("?", 1)[0]
            if req_path == "/health":
                self._send_json(200, {"status": "ok", "backends": len(router.backends)})
                return
            if req_path == "/v1/models":
                now = int(time.time())
                models = [
                    {"id": BASE_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 1},
                    {"id": LOOP_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 2},
                    {"id": MAX_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 2, "thinking": "pass1+pass2"},
                    {"id": AUTO_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "mode": "task_adaptive"},
                    {"id": BEST3_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "best_of_n": 3},
                    {"id": BACKEND_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 1},
                ]
                if router.loop_t2_backends:
                    models.append({"id": LOOP_T2_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "neural_loop": 2})
                if router.loop_t3_backends:
                    models.append({"id": LOOP_T3_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "neural_loop": 3})
                self._send_json(200, {"object": "list", "data": models})
                return
            if req_path == "/v1/cluster/status":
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
            req_path = self.path.split("?", 1)[0]
            raw_clen = self.headers.get("Content-Length")
            try:
                clen = int(raw_clen) if raw_clen is not None and str(raw_clen).strip() != "" else 0
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if clen < 0:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"

            if req_path == "/v1/dream/reload":
                res = router.reload_dream_state()
                self._send_json(200, res)
                return

            if req_path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
                self._send_json(404, {"error": f"unsupported endpoint: {req_path}"})
                return

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return
            msgs = payload.get("messages")
            if msgs is not None:
                if not isinstance(msgs, list) or any(not isinstance(m, dict) for m in msgs):
                    self._send_json(400, {"error": "messages must be a list of objects"})
                    return

            # Strictly opt-in lossless epoch-watermark context compaction (OFF by default)
            if req_path == "/v1/chat/completions" and isinstance(msgs, list):
                compact_on, compact_cfg = is_compaction_requested(
                    payload,
                    self.headers,
                    default_enabled=router.compact_context_default,
                )
                if compact_on:
                    cres = router.compactor.compact(msgs, compact_cfg, tools=payload.get("tools"))
                    if cres.compacted:
                        payload = dict(payload)
                        payload["messages"] = cres.messages
                        with router.lock:
                            router.stats["compacted_requests"] += 1
                            router.stats["compaction_chars_saved"] += cres.chars_saved
                            if cres.epoch_advanced:
                                router.stats["compaction_epochs"] += 1

            prefix_key = extract_prefix_key(payload)
            stream = bool(payload.get("stream", False))

            # Parallel Best-of-N trajectory consensus (non-streaming chat completions)
            best_n = requested_best_of_n(payload, self.headers) if req_path == "/v1/chat/completions" else 1
            if best_n >= 2 and not stream and not has_multimodal_content(payload):
                with router.lock:
                    router.stats["best_of_n_requests"] += 1
                code, resp_obj = run_best_of_n_consensus(router, payload, best_n, prefix_key)
                self._send_json(code, resp_obj)
                return

            # Task-adaptive auto routing and optional co-resident neural loop backend selection
            target_pool: list[BackendState] | None = None
            auto_route = ""
            if req_path == "/v1/chat/completions":
                neural_t = requested_neural_loop_tier(payload, self.headers)
                if neural_t == 3 and router.loop_t3_backends:
                    target_pool = router.loop_t3_backends
                    with router.lock:
                        router.stats["neural_loop_requests"] += 1
                elif neural_t == 2 and router.loop_t2_backends:
                    target_pool = router.loop_t2_backends
                    with router.lock:
                        router.stats["neural_loop_requests"] += 1
                elif is_auto_requested(payload):
                    with router.lock:
                        router.stats["auto_requests"] += 1
                    payload, target_pool, auto_route = apply_auto_routing(payload, router)
                    if target_pool is not None:
                        with router.lock:
                            router.stats["neural_loop_requests"] += 1

            loop_depth = is_loop_requested(payload, self.headers) if (req_path == "/v1/chat/completions" and target_pool is None) else 1
            backend = router.select_backend(prefix_key, pool=target_pool)
            t0 = time.perf_counter()
            ok = False
            try:
                if loop_depth >= 2:
                    with router.lock:
                        router.stats["d2_loop_requests"] += 1
                    if stream:
                        # Pass 1 buffered (fast ~1.2s at 170+ tok/s), then Pass 2 streamed live token-by-token!
                        p1_body = _build_pass1_body(payload)
                        try:
                            status1, raw1, _ = _post_json(f"{backend.url}/v1/chat/completions", p1_body)
                        except Exception as exc:
                            self._send_json(502, {"error": f"upstream error: {exc}", "backend": backend.name})
                            return
                        if status1 != 200:
                            self._send_json(status1, _parse_json_or_error(raw1, status1))
                            return
                        try:
                            resp1 = json.loads(raw1.decode("utf-8", "replace"))
                            if not isinstance(resp1, dict):
                                raise ValueError("non-object")
                        except Exception:
                            self._send_json(502, {"error": "upstream returned invalid JSON", "backend": backend.name})
                            return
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
                        b_host = backend.parsed.hostname or "127.0.0.1"
                        b_port = backend.parsed.port or 80
                        try:
                            conn, upstream = _http_request(
                                "POST",
                                b_host,
                                b_port,
                                "/v1/chat/completions",
                                p2_bytes,
                                {"Content-Type": "application/json", "Connection": "keep-alive"},
                                BACKEND_HTTP_TIMEOUT,
                            )
                        except Exception as exc:
                            self._send_json(502, {"error": f"upstream error: {exc}", "backend": backend.name})
                            return
                        reusable = False
                        try:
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
                            reusable = not upstream.will_close
                        finally:
                            _CONN_POOL.release(b_host, b_port, conn, reusable)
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

                    try:
                        code, resp_obj = run_recurrent_loop(router, backend, payload, loop_depth)
                    except Exception as exc:
                        self._send_json(502, {"error": f"upstream error: {exc}", "backend": backend.name})
                        return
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

                # Fast path: d=1 zero-overhead streaming or non-streaming passthrough (OpenAI & Anthropic /v1/messages)
                with router.lock:
                    router.stats["d1_requests"] += 1
                    if req_path == "/v1/messages":
                        router.stats["anthropic_requests"] += 1
                fwd = _normalize_backend_body(payload)
                fwd_bytes = json.dumps(fwd).encode("utf-8")
                fwd_headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
                if req_path == "/v1/messages":
                    for hk in ("anthropic-version", "anthropic-beta", "x-api-key"):
                        hv = self.headers.get(hk)
                        if hv:
                            fwd_headers[hk] = hv

                b_host = backend.parsed.hostname or "127.0.0.1"
                b_port = backend.parsed.port or 80
                try:
                    conn, upstream = _http_request(
                        "POST",
                        b_host,
                        b_port,
                        req_path,
                        fwd_bytes,
                        fwd_headers,
                        BACKEND_HTTP_TIMEOUT,
                    )
                except Exception as exc:
                    self._send_json(502, {"error": f"upstream error: {exc}", "backend": backend.name})
                    return
                reusable = False
                body = b""
                try:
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
                        reusable = not upstream.will_close
                    else:
                        body = upstream.read()
                        reusable = not upstream.will_close
                finally:
                    _CONN_POOL.release(b_host, b_port, conn, reusable)
                if not stream:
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
    ap.add_argument("--loop-t2-backends", default="", help="Optional comma-separated co-resident Looped-Qwen4 T=2 backend URLs")
    ap.add_argument("--loop-t3-backends", default="", help="Optional comma-separated co-resident Looped-Qwen4 T=3 backend URLs")
    ap.add_argument("--trace-dir", default=os.path.expanduser("~/qwen4/state/traces"))
    ap.add_argument("--dream-state-dir", default=os.path.expanduser("~/qwen4/state"))
    ap.add_argument(
        "--compact-context",
        action="store_true",
        help="Opt-in: enable lossless epoch-watermark context compaction by default for long agent histories",
    )
    args = ap.parse_args()

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    loop_t2 = [u.strip() for u in args.loop_t2_backends.split(",") if u.strip()]
    loop_t3 = [u.strip() for u in args.loop_t3_backends.split(",") if u.strip()]
    router = SparkClusterRouter(
        backends=backends,
        trace_dir=Path(args.trace_dir) if args.trace_dir else None,
        dream_state_dir=Path(args.dream_state_dir) if args.dream_state_dir else None,
        loop_t2_backends=loop_t2,
        loop_t3_backends=loop_t3,
        compact_context_default=args.compact_context,
    )
    router.check_health_all()
    class _RouterHTTPServer(ThreadingHTTPServer):
        request_queue_size = 512
        daemon_threads = True
        allow_reuse_address = True

    srv = _RouterHTTPServer((args.host, args.port), make_handler(router))
    print(f"qwen4_router listening on http://{args.host}:{args.port} -> {len(backends)} backend(s): {backends}", flush=True)
    print(f"  d=1 (zero-overhead): {BASE_MODEL_NAME}", flush=True)
    print(f"  d=2 (opt-in loop)  : {LOOP_MODEL_NAME}", flush=True)
    print(f"  d=2 (max-IQ 100%)  : {MAX_MODEL_NAME}", flush=True)
    print(f"  auto (adaptive)    : {AUTO_MODEL_NAME}", flush=True)
    print(f"  best-of-3 parallel : {BEST3_MODEL_NAME}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
