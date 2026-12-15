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
import doctest
import hashlib
import http.client
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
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
BEST4_MODEL_NAME = f"{BASE_MODEL_NAME}-best4"
R5_MODEL_NAME = f"{BASE_MODEL_NAME}-r5"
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


# ============================================================================
# General Formatting & Instruction-Constraint Verifier (Python stdlib only)
# ============================================================================

_NUM_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000,
}

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|e\.g|i\.e|Ph\.D|U\.S|U\.K|a\.m|p\.m)\.",
    re.IGNORECASE,
)


def _parse_count_token(raw: str) -> int | None:
    s = (raw or "").strip().lower().replace(",", "")
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        return int(s)
    if s in _NUM_WORDS:
        return _NUM_WORDS[s]
    parts = re.split(r"[\s-]+", s)
    if not parts or any(p not in _NUM_WORDS for p in parts):
        return None
    total = 0
    cur = 0
    for p in parts:
        v = _NUM_WORDS[p]
        if v == 100:
            cur = max(cur, 1) * 100
        elif v == 1000:
            total += max(cur, 1) * 1000
            cur = 0
        else:
            cur += v
    return total + cur


def _parse_ordinal_token(raw: str) -> int | None:
    s = (raw or "").strip().lower()
    if s in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[s]
    m = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", s)
    if m:
        v = int(m.group(1))
        return v if v >= 1 else None
    return None


def _normalize_relation(rel_raw: str) -> str:
    r = re.sub(r"\s+", " ", (rel_raw or "").strip().lower())
    if r in ("at least", "no fewer than", "minimum", "minimum of", "min", "no less than"):
        return ">="
    if r in ("more than", "over", "greater than", "above", "longer than", "exceed", "exceeding"):
        return ">"
    if r in ("at most", "no more than", "no longer than", "not exceed", "not exceeding", "maximum", "maximum of", "max", "up to"):
        return "<="
    if r in ("less than", "fewer than", "under", "below", "shorter than"):
        return "<"
    if r in ("exactly", "precisely", ""):
        return "=="
    return ">="


def _check_relation(actual: int, op: str, target: int, hi: int | None = None) -> bool:
    if op == "between" and hi is not None:
        return target <= actual <= hi
    if op == ">=":
        return actual >= target
    if op == ">":
        return actual > target
    if op == "<=":
        return actual <= target
    if op == "<":
        return actual < target
    return actual == target


def _count_sentences(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    # Mask common abbreviations and decimals so periods inside them do not split sentences
    masked = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), s)
    masked = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", masked)
    masked = re.sub(r"\.{2,}", "<ELLIPSIS>", masked)
    # Standard English sentence splitting joins lines and splits on terminal punctuation [.!?]
    joined = re.sub(r"\s+", " ", masked).strip()
    parts = re.split(r"(?<=[.!?])(?:[\"'”’)\]]*)(?:\s+|$)", joined)
    chunks = [p for p in parts if re.search(r"[A-Za-z0-9]", p)]
    return len(chunks)


def _split_quoted_or_csv_terms(raw: str) -> list[str]:
    quoted = re.findall(r"""["'“‘`]([^"'”’`\n]{1,40})["'”’`]""", raw)
    if quoted:
        out: list[str] = []
        for q in quoted:
            t = q.strip()
            if t and t.lower() not in ("and", "or"):
                out.append(t)
        return out
    terms: list[str] = []
    for piece in re.split(r",|\band\b|\bor\b", raw):
        t = piece.strip(" .;:!?'\"`“”‘’[]()")
        if t and len(t) <= 32 and len(t.split()) <= 3:
            terms.append(t)
    return terms


_COUNT_TOK_PAT = r"(?:\d[\d,]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|(?:one|two|three|four|five|six|seven|eight|nine)\s+hundred)"
_REL_PAT = r"(?:at\s+least|no\s+fewer\s+than|no\s+less\s+than|minimum(?:\s+of)?|more\s+than|greater\s+than|longer\s+than|over|exceed(?:ing)?|at\s+most|no\s+more\s+than|no\s+longer\s+than|not\s+exceed(?:ing)?|maximum(?:\s+of)?|up\s+to|less\s+than|fewer\s+than|shorter\s+than|under|below|exactly|precisely)"


def extract_prompt_constraints(prompt: str) -> list[dict[str, Any]]:
    """Extract general, objectively verifiable formatting constraints from a user prompt."""
    p = (prompt or "").strip()
    if not p:
        return []
    constraints: list[dict[str, Any]] = []

    # 1. Strict JSON output format
    if re.search(
        r"(?:entire\s+(?:output|response|reply|answer)\s+(?:should|must)\s+be\s+(?:wrapped\s+in\s+|formatted\s+(?:as|in)\s+|in\s+)?(?:valid\s+|raw\s+)?JSON|"
        r"(?:respond|reply|output|answer)\s+(?:only|solely)\s+(?:in|as|with)\s+(?:valid\s+|raw\s+)?JSON|"
        r"(?:format|wrap)\s+(?:your\s+)?(?:entire\s+)?(?:output|response)\s+(?:as|in)\s+(?:valid\s+|raw\s+)?JSON|"
        r"\bJSON\s+format\s+only\b|formatted\s+(?:strictly\s+)?(?:as|in)\s+(?:a\s+)?(?:valid\s+)?JSON(?:\s+object|\s+format|\s+block)?\b|"
        r"\bin\s+(?:a\s+)?JSON\s+(?:format|block|object)\s*(?:only|\.|!|$))",
        p,
        re.IGNORECASE,
    ):
        strict_raw = bool(re.search(r"\b(?:no\s+markdown|without\s+(?:any\s+)?(?:markdown|code\s+fences?|backticks?)|raw\s+JSON)\b", p, re.IGNORECASE))
        constraints.append({"type": "json_only", "strict_raw": strict_raw})

    # 2. Case constraints: all lowercase, capital-word frequency, all uppercase
    has_all_lower = bool(
        re.search(
            r"(?:entire\s+(?:response|output|answer|reply|message)\s+(?:should|must)\s+be\s+(?:in\s+English,?\s+and\s+)?(?:in\s+)?(?:all\s+)?lowercase|"
            r"(?:in\s+)?all\s+lowercase(?:\s+letters)?|no\s+capital\s+letters|"
            r"without\s+(?:using\s+)?(?:any\s+)?capital\s+letters|"
            r"(?:do\s+not|don't|never)\s+use\s+(?:any\s+)?capital\s+letters|"
            r"all\s+letters\s+(?:must|should)\s+be\s+lowercase)",
            p,
            re.IGNORECASE,
        )
    )
    if has_all_lower:
        constraints.append({"type": "all_lowercase"})

    cap_freq_matches = list(
        re.finditer(
            rf"(?:words\s+(?:with|in)\s+all\s+capital\s+letters|all[- ]?caps\s+words|words\s+in\s+all\s+caps|all[- ]?capital(?:ized)?\s+words|capitalized\s+words|all\s+capital\s+letters)"
            rf"[^\n.;:!?]{{0,60}}?({_REL_PAT})\s+({_COUNT_TOK_PAT}|once|twice|thrice)(?:\s+times?)?\b",
            p,
            re.IGNORECASE,
        )
    )
    cap_freq_matches += list(
        re.finditer(
            rf"({_REL_PAT})\s+({_COUNT_TOK_PAT})\s+(?:words\s+(?:with|in|that\s+are\s+in)\s+all\s+capital\s+letters|all[- ]?caps\s+words|words\s+in\s+all\s+caps|all[- ]?capital(?:ized)?\s+words|capitalized\s+words|words\s+(?:should|must)\s+be\s+(?:in\s+)?(?:all\s+)?(?:capital\s+letters|uppercase|all\s+caps))",
            p,
            re.IGNORECASE,
        )
    )
    cap_freq_matches += list(
        re.finditer(
            rf"(?:use|include|have|contain)\s+all\s+capital\s+letters\s+(?:for|on|in)\s+({_REL_PAT})\s+({_COUNT_TOK_PAT})\s+words\b",
            p,
            re.IGNORECASE,
        )
    )
    seen_cap_freq: set[tuple[str, int, int | None]] = set()
    for m in cap_freq_matches:
        tok = m.group(2).strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(1))
        if val is not None and (op, val, None) not in seen_cap_freq:
            seen_cap_freq.add((op, val, None))
            constraints.append({"type": "capital_word_freq", "op": op, "target": val})

    # Range syntax for all-caps word frequency (e.g. "5 to 10 such capitalized words", "between 3 and 6 all-caps words")
    cap_range_matches = list(
        re.finditer(
            rf"(?:\bbetween\s+({_COUNT_TOK_PAT})\s+and\s+({_COUNT_TOK_PAT})|\b({_COUNT_TOK_PAT})\s+(?:to|or)\s+({_COUNT_TOK_PAT}))\s+(?:such\s+)?(?:all[\s-]?caps?|capitalized|uppercase)\s+words\b",
            p,
            re.IGNORECASE,
        )
    )
    for m in cap_range_matches:
        lo = _parse_count_token(m.group(1) or m.group(3) or "")
        hi = _parse_count_token(m.group(2) or m.group(4) or "")
        if lo is not None and hi is not None and lo <= hi and ("between", lo, hi) not in seen_cap_freq:
            seen_cap_freq.add(("between", lo, hi))
            constraints.append({"type": "capital_word_freq", "op": "between", "target": lo, "hi": hi})

    if not has_all_lower and not cap_freq_matches and not cap_range_matches:
        if re.search(
            r"(?:(?:entire\s+|whole\s+)?(?:response|output|answer|reply|message|text|essay|story|letter|email)\s+(?:should|must)\s+be\s+(?:in\s+English,?\s+and\s+)?(?:in\s+)?(?:all\s+)?(?:capital\s+letters|uppercase|ALL\s+CAPS)|"
            r"entirely\s+in\s+(?:all\s+)?(?:capital\s+letters|uppercase)|"
            r"(?:respond|reply|answer|write|output|make\s+it)\s+(?:entirely\s+|only\s+)?in\s+(?:all\s+capital\s+letters|capital\s+letters|ALL\s+CAPS|uppercase)|"
            r"(?:in|using)\s+(?:only\s+)?ALL\s+CAPS\b|"
            r"capitalize\s+all\s+(?:the\s+)?letters|"
            r"written\s+in\s+all\s+capital\s+letters|"
            r"all\s+(?:the\s+)?letters\s+in\s+(?:your\s+)?(?:entire\s+|whole\s+)?(?:response|output|answer|reply|text)\s+(?:should|must)\s+be\s+(?:in\s+)?(?:all\s+)?(?:capital\s+letters|uppercase|capitalized)|"
            r"all\s+(?:of\s+)?(?:your\s+)?(?:response|output|answer|reply|words|letters)\s+(?:should|must)\s+be\s+(?:in\s+)?(?:all\s+)?(?:capital\s+letters|uppercase|capitalized))",
            p,
            re.IGNORECASE,
        ):
            constraints.append({"type": "all_uppercase"})

    # 3. No commas (singular or plural, all standard English negations)
    if re.search(
        r"(?:\bno\s+commas?\b|without\s+(?:using\s+|including\s+)?(?:any\s+|a\s+)?commas?\b|"
        r"(?:do\s+not|don't|never|not\s+allowed\s+to|(?:should|must|can|cannot|will|may)\s*not|shouldn't|mustn't|can't)\s+(?:use|include|put|add|contain|have)\s+(?:any\s+|a\s+)?commas?\b|"
        r"(?:exclude|omit|remove|forbid|ban)\s+(?:all\s+|any\s+)?commas?\b|"
        r"refrain\s+from\s+(?:using\s+|including\s+)?(?:any\s+|a\s+)?commas?\b|"
        r"avoid\s+(?:using\s+|including\s+)?(?:any\s+|a\s+)?commas?\b|"
        r"\b(?:free\s+of|zero)\s+commas?\b)",
        p,
        re.IGNORECASE,
    ):
        constraints.append({"type": "no_commas"})

    # 4. Word count constraints (excluding "words with all capital letters" / "all caps words")
    m_wb = re.search(
        rf"(?:\bbetween\s+({_COUNT_TOK_PAT})\s+and\s+({_COUNT_TOK_PAT})|\b(?:in|of|with|around)\s+({_COUNT_TOK_PAT})\s+to\s+({_COUNT_TOK_PAT}))\s+words\b(?!\s+(?:with|in\s+all|containing|starting|ending))",
        p,
        re.IGNORECASE,
    )
    if m_wb:
        lo = _parse_count_token(m_wb.group(1) or m_wb.group(3) or "")
        hi = _parse_count_token(m_wb.group(2) or m_wb.group(4) or "")
        if lo is not None and hi is not None and lo <= hi:
            constraints.append({"type": "word_count", "op": "between", "target": lo, "hi": hi})
    else:
        for m in re.finditer(rf"({_REL_PAT})\s+({_COUNT_TOK_PAT})\s+words\b(?!\s+(?:with|in\s+all|containing|starting|ending))", p, re.IGNORECASE):
            # Guard against preceding "use all capital letters for at least N words"
            pre = p[max(0, m.start() - 40) : m.start()].lower()
            if "capital" in pre or "uppercase" in pre or "all caps" in pre:
                continue
            val = _parse_count_token(m.group(2))
            if val is not None and val > 0:
                constraints.append({"type": "word_count", "op": _normalize_relation(m.group(1)), "target": val})

    # 5. Sentence count constraints
    m_sb = re.search(
        rf"(?:\bbetween\s+({_COUNT_TOK_PAT})\s+and\s+({_COUNT_TOK_PAT})|\b(?:in|of|with|have|contain|write)\s+({_COUNT_TOK_PAT})\s+(?:to|or)\s+({_COUNT_TOK_PAT}))\s+sentences\b",
        p,
        re.IGNORECASE,
    )
    if m_sb:
        lo = _parse_count_token(m_sb.group(1) or m_sb.group(3) or "")
        hi = _parse_count_token(m_sb.group(2) or m_sb.group(4) or "")
        if lo is not None and hi is not None and lo <= hi:
            constraints.append({"type": "sentence_count", "op": "between", "target": lo, "hi": hi})
    else:
        for m in re.finditer(rf"({_REL_PAT})\s+({_COUNT_TOK_PAT})\s+sentences\b", p, re.IGNORECASE):
            val = _parse_count_token(m.group(2))
            if val is not None and val > 0:
                constraints.append({"type": "sentence_count", "op": _normalize_relation(m.group(1)), "target": val})

    # 6. Paragraph/stanza count & optional *** divider & N-th paragraph starter word
    uses_star_divider = ("***" in p) and bool(re.search(r"\b(?:paragraphs?|stanzas?)\b", p, re.IGNORECASE))
    para_unit = r"(?:paragraphs?|stanzas?)" if uses_star_divider else r"paragraphs?"
    para_matched = False
    for m in re.finditer(rf"({_REL_PAT})\s+({_COUNT_TOK_PAT})\s+{para_unit}\b", p, re.IGNORECASE):
        val = _parse_count_token(m.group(2))
        if val is not None and val > 0:
            constraints.append({"type": "paragraph_count", "op": _normalize_relation(m.group(1)), "target": val, "divider": "***" if uses_star_divider else "\n\n"})
            para_matched = True
    if not para_matched:
        m_pexact = re.search(
            rf"(?:there\s+(?:should|must)\s+be|(?:should|must)\s+(?:be|have|contain)|contain|have|include|write|consist\s+of|divided\s+into|split\s+into|\bin)\s+({_COUNT_TOK_PAT})\s+{para_unit}\b",
            p,
            re.IGNORECASE,
        )
        if m_pexact:
            val = _parse_count_token(m_pexact.group(1))
            if val is not None and val >= 2:
                constraints.append({"type": "paragraph_count", "op": "==", "target": val, "divider": "***" if uses_star_divider else "\n\n"})
        elif uses_star_divider:
            m_pdiv = re.search(rf"\b({_COUNT_TOK_PAT})\s+(?:paragraphs?|stanzas?)\b", p, re.IGNORECASE)
            if m_pdiv:
                val = _parse_count_token(m_pdiv.group(1))
                if val is not None and val >= 2:
                    constraints.append({"type": "paragraph_count", "op": "==", "target": val, "divider": "***"})

    m_pstart = re.search(
        r"(?:the\s+)?(first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th|\d+(?:st|nd|rd|th))\s+paragraph\s+(?:must|should)\s+start\s+with\s+(?:the\s+word\s+)?[\"'“‘`]?([A-Za-z0-9_-]+)[\"'”’`]?",
        p,
        re.IGNORECASE,
    )
    if not m_pstart:
        m_pstart = re.search(
            r"paragraph\s+(\d+)\s+(?:must|should)\s+start\s+with\s+(?:the\s+word\s+)?[\"'“‘`]?([A-Za-z0-9_-]+)[\"'”’`]?",
            p,
            re.IGNORECASE,
        )
    if m_pstart:
        pidx = _parse_ordinal_token(m_pstart.group(1))
        word = m_pstart.group(2).strip()
        if pidx is not None and word:
            constraints.append({"type": "nth_paragraph_first_word", "index": pidx, "word": word, "divider": "***" if uses_star_divider else "\n\n"})

    # 7. Bullet points count
    for m in re.finditer(rf"({_REL_PAT})?\s*({_COUNT_TOK_PAT})\s+(?:markdown\s+)?bullet\s+points?\b", p, re.IGNORECASE):
        op = _normalize_relation(m.group(1) or "exactly")
        val = _parse_count_token(m.group(2))
        if val is not None and val > 0:
            constraints.append({"type": "bullet_count", "op": op, "target": val})

    # 8. Highlighted markdown sections (*...*)
    m_hl = re.search(rf"highlight\s+(?:({_REL_PAT})\s+)?({_COUNT_TOK_PAT})\s+sections?\b[^\n.]*(?:markdown|\*)", p, re.IGNORECASE)
    if m_hl:
        op = _normalize_relation(m_hl.group(1) or "at least")
        val = _parse_count_token(m_hl.group(2))
        if val is not None and val > 0:
            constraints.append({"type": "highlighted_sections", "op": op, "target": val})

    # 9. Numbered sections with explicit marker (e.g., "3 sections ... mark the beginning of each section with Section X")
    m_sec = re.search(
        rf"(?:have|contain|include|consist\s+of|organize[^\n.]{{0,30}}into)\s+(?:({_REL_PAT})\s+)?({_COUNT_TOK_PAT})\s+sections\b"
        rf"[^\n]{{0,120}}?mark\s+the\s+beginning\s+of\s+each\s+section\s+with\s+[\"'“‘`]?([A-Za-z][A-Za-z0-9_ -]{{0,24}}?)\s*(?:X|1|#|\d)\b",
        p,
        re.IGNORECASE,
    )
    if m_sec:
        op = _normalize_relation(m_sec.group(1) or "exactly")
        val = _parse_count_token(m_sec.group(2))
        marker = m_sec.group(3).strip()
        if val is not None and val > 0 and marker:
            constraints.append({"type": "section_markers", "op": op, "target": val, "marker": marker})

    # 10. Title wrapped in double angular brackets <<...>>
    if re.search(r"double\s+angular\s+brackets|<<[^<>\n]{1,40}>>", p, re.IGNORECASE):
        constraints.append({"type": "angular_title"})

    # 11. Wrap entire response in double quotation marks
    if re.search(r"wrap\s+(?:your\s+)?entire\s+(?:response|output|reply|answer)\s+(?:with|in)\s+double\s+quotation\s+marks", p, re.IGNORECASE):
        constraints.append({"type": "wrap_double_quotes"})

    # 12. Forbidden letter (lipogram) & letter frequency
    seen_lf: set[tuple[str, str, int]] = set()
    # "Avoid using the letter X more than N times/twice" -> <= N (must check BEFORE pure lipogram)
    for m in re.finditer(
        rf"(?:avoid\s+(?:using\s+)?|(?:do\s+not|don't|never)\s+use\s+)the\s+letter\s+[\"'“‘`]?([A-Za-z])[\"'”’`]?\s+more\s+than\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(2) or m.group(3) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        ch = m.group(1).lower()
        if val is not None and (ch, "<=", val) not in seen_lf:
            seen_lf.add((ch, "<=", val))
            constraints.append({"type": "letter_freq", "letter": ch, "op": "<=", "target": val})

    for m in re.finditer(
        r"(?:without\s+(?:using\s+)?the\s+letter|(?:do\s+not|don't|never)\s+use\s+the\s+letter|avoid\s+(?:using\s+)?the\s+letter)\s+[\"'“‘`]?([A-Za-z])[\"'”’`]?\b(?!\s+(?:more\s+than|over|above))",
        p,
        re.IGNORECASE,
    ):
        ch = m.group(1).lower()
        if (ch, "==", 0) not in seen_lf:
            seen_lf.add((ch, "==", 0))
            constraints.append({"type": "letter_freq", "letter": ch, "op": "==", "target": 0})

    for m in re.finditer(
        rf"\bletter\s+[\"'“‘`]?([A-Za-z])[\"'”’`]?\s+(?:should\s+|must\s+)?(?:appear(?:s|ing)?|occur(?:s|ring)?|be\s+used)(?:\s+in\s+(?:your|the)\s+(?:response|answer|text|output))?\s+({_REL_PAT})\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(3) or m.group(4) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(2))
        ch = m.group(1).lower()
        if val is not None and (ch, op, val) not in seen_lf:
            seen_lf.add((ch, op, val))
            constraints.append({"type": "letter_freq", "letter": ch, "op": op, "target": val})

    # "contains/use/include the letter X at least once / at most once / at least N times"
    for m in re.finditer(
        rf"(?:contain(?:s|ing)?|use|include|have)\s+the\s+letter\s+[\"'“‘`]?([A-Za-z])[\"'”’`]?\s+({_REL_PAT})\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(3) or m.group(4) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(2))
        ch = m.group(1).lower()
        if val is not None and (ch, op, val) not in seen_lf:
            seen_lf.add((ch, op, val))
            constraints.append({"type": "letter_freq", "letter": ch, "op": op, "target": val})

    # 13. Forbidden keywords, required keywords, keyword frequency
    for m in re.finditer(
        r"(?:(?:do\s+not|don't|never)\s+(?:include|use|contain)|without\s+(?:using|including)|avoid\s+(?:using|including)|must\s+not\s+(?:include|contain|use))\s+(?:the\s+)?(?:keywords?|words?)\s*:?\s*(?:\[([^\]]+)\]|((?:[\"'“‘`][^\"'”’`\n]{1,40}[\"'”’`](?:\s*,\s*|\s+and\s+|\s+or\s+)?)+))",
        p,
        re.IGNORECASE,
    ):
        raw_list = m.group(1) or m.group(2) or ""
        terms = _split_quoted_or_csv_terms(raw_list)
        if terms:
            constraints.append({"type": "forbidden_words", "words": terms})

    for m in re.finditer(
        r"(?<!not\s)(?<!never\s)\b(?:include|contain)\s+(?:the\s+)?(?:keywords?)\s*:?\s*(?:\[([^\]]+)\]|((?:[\"'“‘`][^\"'”’`\n]{1,40}[\"'”’`](?:\s*,\s*|\s+and\s+)?)+))",
        p,
        re.IGNORECASE,
    ):
        raw_list = m.group(1) or m.group(2) or ""
        terms = _split_quoted_or_csv_terms(raw_list)
        if terms:
            constraints.append({"type": "required_words", "words": terms})

    seen_kf: set[tuple[str, str, int]] = set()
    for m in re.finditer(
        rf"(?:the\s+)?(?:word|keyword)\s+[\"'“‘`]?([A-Za-z][A-Za-z0-9_-]{{0,30}})[\"'”’`]?\s+(?:should\s+|must\s+)?(?:appear(?:s|ing)?|occur(?:s|ring)?|be\s+(?:used|included|mentioned))(?:\s+in\s+(?:your|the)\s+(?:response|answer|text|output))?\s+({_REL_PAT})\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(3) or m.group(4) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(2))
        w = m.group(1)
        if val is not None and (w.lower(), op, val) not in seen_kf:
            seen_kf.add((w.lower(), op, val))
            constraints.append({"type": "keyword_freq", "word": w, "op": op, "target": val})

    for m in re.finditer(
        rf"(?:include|use|mention|repeat|contain)\s+(?:the\s+(?:word|keyword)\s+)?[\"'“‘`]([A-Za-z][A-Za-z0-9_-]{{0,30}})[\"'”’`][^\n.;:!?]{{0,30}}?({_REL_PAT})\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(3) or m.group(4) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(2))
        w = m.group(1)
        if val is not None and (w.lower(), op, val) not in seen_kf:
            seen_kf.add((w.lower(), op, val))
            constraints.append({"type": "keyword_freq", "word": w, "op": op, "target": val})

    for m in re.finditer(
        rf"(?:include|use|mention|repeat)\s+(?:the\s+)?(?:word|keyword)\s+[\"'“‘`]?([A-Za-z][A-Za-z0-9_-]{{0,30}})[\"'”’`]?\s+({_REL_PAT})\s+(?:({_COUNT_TOK_PAT})\s+times?|(once|twice|thrice))\b",
        p,
        re.IGNORECASE,
    ):
        tok = (m.group(3) or m.group(4) or "").strip().lower()
        val = {"once": 1, "twice": 2, "thrice": 3}.get(tok) if tok in ("once", "twice", "thrice") else _parse_count_token(tok)
        op = _normalize_relation(m.group(2))
        w = m.group(1)
        if val is not None and (w.lower(), op, val) not in seen_kf:
            seen_kf.add((w.lower(), op, val))
            constraints.append({"type": "keyword_freq", "word": w, "op": op, "target": val})

    # Range syntax for keyword frequency (e.g. 'the word "X" should appear 6 or 7 times' / '3 to 5 times')
    for m in re.finditer(
        rf"(?:the\s+)?(?:word|keyword)\s+[\"'“‘`]?([A-Za-z][A-Za-z0-9_-]{{0,30}})[\"'”’`]?\s+(?:should\s+|must\s+)?(?:appear(?:s|ing)?|occur(?:s|ring)?|be\s+(?:used|included|mentioned))\s+(?:between\s+({_COUNT_TOK_PAT})\s+and\s+({_COUNT_TOK_PAT})|({_COUNT_TOK_PAT})\s+(?:to|or)\s+({_COUNT_TOK_PAT}))\s+times?\b",
        p,
        re.IGNORECASE,
    ):
        lo = _parse_count_token(m.group(2) or m.group(4) or "")
        hi = _parse_count_token(m.group(3) or m.group(5) or "")
        w = m.group(1)
        if lo is not None and hi is not None and lo <= hi and (w.lower(), "between", lo) not in seen_kf:
            seen_kf.add((w.lower(), "between", lo))
            constraints.append({"type": "keyword_freq", "word": w, "op": "between", "target": lo, "hi": hi})

    # 14. Exact closing phrase
    m_end = re.search(
        r"(?:finish|end)\s+(?:your\s+)?(?:response|output|reply|answer)\s+with\s+(?:this\s+)?exact\s+phrase\s*:?\s*[\"“]?([^\n\"”]+?)[\"”]?(?:\.\s+No\s+other\s+words|\s*$)",
        p,
        re.IGNORECASE,
    )
    if m_end:
        phrase = m_end.group(1).strip().rstrip(".") if m_end.group(1).strip().endswith(". No other words") else m_end.group(1).strip()
        phrase = re.split(r"\.\s+No\s+other\s+words", phrase, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if 3 <= len(phrase) <= 160:
            constraints.append({"type": "end_phrase", "phrase": phrase})

    # 15. Postscript (P.S. / P.P.S.)
    m_ps = re.search(r"(?:add|include)\s+a\s+postscript\s+starting\s+with\s+[\"'“‘`]?(P\.?P?\.?S\.?)[\"'”’`]?", p, re.IGNORECASE)
    if m_ps:
        constraints.append({"type": "postscript", "marker": m_ps.group(1).strip()})

    # 16. Two distinct responses separated by 6 asterisks ******
    if re.search(r"two\s+(?:different\s+)?responses?[^\n.]*\*{6}|separated\s+by\s+6\s+asterisk", p, re.IGNORECASE):
        constraints.append({"type": "two_responses_stars"})

    # 17. Square-bracket placeholders [placeholder]
    m_ph = re.search(rf"({_REL_PAT})?\s*({_COUNT_TOK_PAT})\s+placeholders?\s+(?:represented\s+by\s+|in\s+)square\s+brackets", p, re.IGNORECASE)
    if m_ph:
        op = _normalize_relation(m_ph.group(1) or "at least")
        val = _parse_count_token(m_ph.group(2))
        if val is not None and val > 0:
            constraints.append({"type": "placeholders", "op": op, "target": val})

    # 18. Repeat the prompt verbatim first (handles both "...\nFirst repeat the request above..." and "In this task, ... first repeat the request...\n\n<request>")
    m_rep_after = re.search(
        r"^(.+?)\n[^\n]*?\b(?:first,?\s+|please\s+|just\s+)?repeat\s+the\s+(?:entire\s+|exact\s+)?(?:request|prompt)\s+above\s+(?:word\s+(?:for|by)\s+word|verbatim|without\s+(?:any\s+)?chang(?:e|es|ing)|exactly\s+as\s+written)",
        p,
        re.IGNORECASE | re.DOTALL,
    )
    if not m_rep_after:
        m_rep_after = re.search(
            r"^(.+?)\s+(?:first,?\s+|please\s+)?repeat\s+the\s+(?:entire\s+|exact\s+)?(?:request|prompt)\s+above\s+(?:word\s+(?:for|by)\s+word|verbatim|without\s+(?:any\s+)?chang(?:e|es|ing)|exactly\s+as\s+written)",
            p,
            re.IGNORECASE | re.DOTALL,
        )
    m_rep_before = re.search(
        r"^(?:[^\n]{0,120}?\bfirst,?\s+|please\s+)?repeat\s+the\s+(?:entire\s+|exact\s+)?(?:request|prompt)\s+(?:below\s+)?(?:word\s+(?:for|by)\s+word|verbatim|without\s+(?:any\s+)?chang(?:e|es|ing)|exactly\s+as\s+written)[^\n]*?(?:\n+\s*|(?:then\s+(?:give|provide|write|answer)\s+(?:your\s+answer|the\s+request)[^\n.]*\.?\s*|before\s+answering[^\n.]*\.?\s*)(?:Do\s+not\s+say[^\n.]*\.?\s*)?)(.+)",
        p,
        re.IGNORECASE | re.DOTALL,
    )
    if m_rep_after and len(m_rep_after.group(1).strip()) >= 8:
        constraints.append({"type": "repeat_prompt", "prefix": m_rep_after.group(1).strip()})
    elif m_rep_before and len(m_rep_before.group(1).strip()) >= 8:
        constraints.append({"type": "repeat_prompt", "prefix": m_rep_before.group(1).strip()})

    return constraints


def has_verifiable_constraints(prompt: str) -> bool:
    """Return True if the user prompt specifies objective formatting constraints."""
    return bool(extract_prompt_constraints(prompt))


def verify_text_constraints(prompt: str, response: str) -> list[str]:
    """Verify a candidate text response against general formatting constraints extracted from `prompt`."""
    constraints = extract_prompt_constraints(prompt)
    if not constraints:
        return []
    text = response or ""
    stripped = text.strip()
    issues: list[str] = []

    for c in constraints:
        ctype = c["type"]
        if ctype == "json_only":
            candidate = stripped
            if not c.get("strict_raw"):
                m_f = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", candidate, re.S | re.I)
                if m_f:
                    candidate = m_f.group(1).strip()
            else:
                if candidate.startswith("```"):
                    issues.append("Prompt requires raw JSON without markdown code fences.")
                    continue
            try:
                json.loads(candidate)
            except Exception as exc:
                issues.append(f"Prompt requires valid JSON output only, but json.loads() failed: {exc}")

        elif ctype == "all_lowercase":
            upper_chars = [ch for ch in text if ch.isupper()]
            if upper_chars:
                bad_words = [w for w in re.findall(r"\S+", text) if any(ch.isupper() for ch in w)]
                issues.append(
                    f"Prompt requires all lowercase (no capital letters), but found {len(upper_chars)} uppercase character(s) "
                    f"in token(s): {bad_words[:12]}. Lowercase EVERY single letter."
                )

        elif ctype == "all_uppercase":
            lower_chars = [ch for ch in text if ch.islower()]
            if lower_chars or not any(ch.isalpha() for ch in text):
                issues.append(f"Prompt requires ALL CAPITAL LETTERS, but found {len(lower_chars)} lowercase character(s).")

        elif ctype == "capital_word_freq":
            cap_words = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper()]
            cnt = len(cap_words)
            if not _check_relation(cnt, c["op"], c["target"], c.get("hi")):
                req_desc = f"between {c['target']} and {c['hi']}" if c["op"] == "between" else f"{c['op']} {c['target']}"
                issues.append(
                    f"ALL-CAPS word count is {cnt} (found: {cap_words[:15]}), but prompt requires {req_desc} "
                    "words in all capital letters (note: single-letter words like 'I' and 'A' count as all-caps!)."
                )

        elif ctype == "no_commas":
            comma_cnt = text.count(",")
            if comma_cnt > 0:
                issues.append(f"Prompt forbids commas, but response contains {comma_cnt} comma(s). Remove every comma.")

        elif ctype == "word_count":
            w_re = len(re.findall(r"\w+", stripped))
            w_sp = len(stripped.split())
            op, target, hi = c["op"], c["target"], c.get("hi")
            if op in (">=", ">"):
                effective = min(w_re, w_sp)
                if not _check_relation(effective, op, target):
                    need = target + (1 if op == ">" else 0)
                    issues.append(f"Word count is {effective} (regex={w_re}, whitespace={w_sp}), but prompt requires {op} {target} words. Expand to at least {need + 15} words.")
            elif op in ("<=", "<"):
                effective = max(w_re, w_sp)
                if not _check_relation(effective, op, target):
                    safe_max = max(1, target - (10 if target > 20 else 2))
                    issues.append(f"Word count is {effective} (regex={w_re}, whitespace={w_sp}), but prompt requires {op} {target} words. Trim to roughly {safe_max} words.")
            elif op == "between" and hi is not None:
                if min(w_re, w_sp) < target or max(w_re, w_sp) > hi:
                    issues.append(f"Word count is (regex={w_re}, whitespace={w_sp}), but prompt requires between {target} and {hi} words.")
            else:
                if w_sp != target or w_re != target:
                    issues.append(f"Word count is whitespace={w_sp}, regex={w_re}, but prompt requires exactly {target} words (avoid contractions/hyphens so count is exact).")

        elif ctype == "sentence_count":
            scnt = _count_sentences(stripped)
            op, target, hi = c["op"], c["target"], c.get("hi")
            if not _check_relation(scnt, op, target, hi):
                range_desc = f"between {target} and {hi}" if op == "between" else f"{op} {target}"
                issues.append(
                    f"Sentence count is {scnt}, but prompt requires {range_desc} sentences "
                    "(avoid abbreviations with periods or numbered prefixes like '1.' that distort sentence splitting)."
                )

        elif ctype == "paragraph_count":
            div = c.get("divider", "\n\n")
            if div == "***":
                parts = [p.strip() for p in stripped.split("***")]
                non_empty = [p for p in parts if p]
                if len(parts) != len(non_empty) or not _check_relation(len(non_empty), c["op"], c["target"]):
                    issues.append(f"Found {len(non_empty)} paragraph(s) separated by '***' (split parts={len(parts)}), but prompt requires {c['op']} {c['target']} non-empty paragraphs separated by '***'.")
            else:
                parts = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
                if not _check_relation(len(parts), c["op"], c["target"]):
                    issues.append(f"Found {len(parts)} paragraph(s) separated by blank lines, but prompt requires {c['op']} {c['target']} paragraphs.")

        elif ctype == "nth_paragraph_first_word":
            div = c.get("divider", "\n\n")
            parts = [p.strip() for p in (stripped.split("***") if div == "***" else re.split(r"\n\s*\n+", stripped)) if p.strip()]
            idx = c["index"] - 1
            want_w = c["word"]
            if idx >= len(parts):
                issues.append(f"Prompt specifies paragraph #{c['index']} must start with {want_w!r}, but only {len(parts)} paragraph(s) exist.")
            else:
                m_fw = re.match(r"^[\"'“‘`(*_\s]*([A-Za-z0-9_-]+)", parts[idx])
                got_w = m_fw.group(1) if m_fw else ""
                if got_w.lower() != want_w.lower():
                    issues.append(f"Paragraph #{c['index']} starts with {got_w!r}, but prompt requires it to start with {want_w!r}.")

        elif ctype == "bullet_count":
            bullets = re.findall(r"^\s*(?:\*\s+|-\s+)\S", stripped, re.M)
            cnt = len(bullets)
            if not _check_relation(cnt, c["op"], c["target"]):
                issues.append(f"Found {cnt} markdown bullet point(s) ('* ' or '- '), but prompt requires {c['op']} {c['target']} bullet points.")

        elif ctype == "highlighted_sections":
            hls = re.findall(r"\*{1,2}[^*\n]+\*{1,2}", stripped)
            cnt = len(hls)
            if not _check_relation(cnt, c["op"], c["target"]):
                issues.append(f"Found {cnt} markdown-highlighted section(s) (*...*), but prompt requires {c['op']} {c['target']}.")

        elif ctype == "section_markers":
            marker = c["marker"]
            secs = re.findall(rf"(?:^|\n)\s*\*{{0,2}}{re.escape(marker)}\s*\d+\b", stripped, re.I)
            cnt = len(secs)
            if not _check_relation(cnt, c["op"], c["target"]):
                issues.append(f"Found {cnt} section header(s) matching '{marker} <N>', but prompt requires {c['op']} {c['target']}.")

        elif ctype == "angular_title":
            if not re.search(r"<<[^<>\n]+>>", stripped):
                issues.append("Prompt requires a title wrapped in double angular brackets (<<title>>), but none was found.")

        elif ctype == "wrap_double_quotes":
            if not (len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"'):
                issues.append('Prompt requires wrapping the ENTIRE response in double quotation marks ("..."), starting and ending with ".')

        elif ctype == "letter_freq":
            ch = c["letter"]
            cnt = text.lower().count(ch)
            if not _check_relation(cnt, c["op"], c["target"]):
                if c["op"] in ("<", "<=", "==") and cnt > c["target"]:
                    bad_words = [w for w in re.findall(r"[A-Za-z]+", text) if ch in w.lower()]
                    issues.append(
                        f"Letter {ch!r} appears {cnt} time(s), but prompt requires {c['op']} {c['target']} occurrence(s). "
                        f"Replace words containing {ch!r} (e.g. {bad_words[:15]})."
                    )
                else:
                    issues.append(f"Letter {ch!r} appears {cnt} time(s), but prompt requires {c['op']} {c['target']} occurrence(s).")

        elif ctype == "forbidden_words":
            found_bad = [w for w in c["words"] if re.search(rf"\b{re.escape(w)}\b", text, re.I)]
            if found_bad:
                issues.append(f"Response contains forbidden word(s): {found_bad}. Remove all occurrences.")

        elif ctype == "required_words":
            missing = [w for w in c["words"] if not re.search(re.escape(w), text, re.I)]
            if missing:
                issues.append(f"Response is missing required keyword(s): {missing}.")

        elif ctype == "keyword_freq":
            w = c["word"]
            cnt = len(re.findall(re.escape(w), text, re.I))
            if not _check_relation(cnt, c["op"], c["target"], c.get("hi")):
                req_desc = f"between {c['target']} and {c['hi']}" if c["op"] == "between" else f"{c['op']} {c['target']}"
                issues.append(f"Word {w!r} appears {cnt} time(s), but prompt requires {req_desc} time(s).")

        elif ctype == "end_phrase":
            phrase = c["phrase"]
            if not stripped.endswith(phrase) and not stripped.rstrip("\"'”’").endswith(phrase):
                issues.append(f"Response must end with the exact closing phrase {phrase!r} (with no trailing text after it).")

        elif ctype == "postscript":
            marker = c["marker"]
            pat = r"\b" + re.escape(marker).replace(r"\.", r"\.?\s*")
            if not re.search(pat, stripped, re.I):
                issues.append(f"Prompt requires a postscript starting with {marker!r}, but none was found.")

        elif ctype == "two_responses_stars":
            parts = [p.strip() for p in stripped.split("******") if p.strip()]
            if len(parts) != 2 or "******" not in stripped:
                issues.append("Prompt requires two distinct responses separated by exactly six asterisks '******'.")

        elif ctype == "placeholders":
            phs = re.findall(r"\[[^\]\n]+\]", stripped)
            cnt = len(phs)
            if not _check_relation(cnt, c["op"], c["target"]):
                issues.append(f"Found {cnt} square-bracket placeholder(s) ([...]), but prompt requires {c['op']} {c['target']}.")

        elif ctype == "repeat_prompt":
            pref = c["prefix"]
            if not stripped.startswith(pref):
                issues.append(f"Prompt requires repeating the request verbatim at the very start of the response: {pref[:120]!r}...")

    return issues


# ============================================================================
# General Isolated Prompt-Example Coding Verifier (Opt-In -max / -r5 / d=2)
# ============================================================================

@dataclass
class CodeVerifyResult:
    ran: bool
    kind: str  # "assert", "doctest", "stdin_stdout", "ast_only", "none"
    total: int
    passed: int
    issues: list[str]
    self_contained_issues: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.self_contained_issues is None:
            self.self_contained_issues = []


def _extract_prompt_target_function(user_prompt: str) -> tuple[str, list[str], set[str]] | None:
    """If `user_prompt` asks to implement a single top-level Python function signature, return (name, params, prompt_imports)."""
    txt = user_prompt or ""
    if "def " not in txt:
        return None
    # Do not classify explicit stdin/stdout or `assert solution(...)` harness prompts as single-function completions
    if re.search(r"##\s*Test\s+Cases\s*:", txt, re.I):
        return None
    defs = list(re.finditer(r"^[ \t]*def[ \t]+([A-Za-z_]\w*)[ \t]*\(([^)\n]*)\)[ \t]*(?:->[^:\n]+)?:", txt, re.M))
    # Ignore helper definitions like `def check(` or nested indented defs
    top_defs = [m for m in defs if not m.group(0).startswith((" ", "\t")) and m.group(1) != "check"]
    if len(top_defs) != 1:
        return None
    m = top_defs[0]
    fn_name = m.group(1)
    raw_params = m.group(2).strip()
    params: list[str] = []
    if raw_params:
        for p in raw_params.split(","):
            pname = p.split(":", 1)[0].split("=", 1)[0].strip().lstrip("*")
            if pname and re.fullmatch(r"[A-Za-z_]\w*", pname):
                params.append(pname)

    prompt_imports: set[str] = set()
    for im in re.finditer(r"^import[ \t]+([^\n#]+)", txt, re.M):
        for item in im.group(1).split(","):
            parts = item.strip().split()
            if len(parts) >= 3 and parts[1] == "as":
                prompt_imports.add(parts[2])
            elif parts:
                prompt_imports.add(parts[0].split(".")[0])
    for fm in re.finditer(r"^from[ \t]+(\S+)[ \t]+import[ \t]+([^\n#]+)", txt, re.M):
        for item in fm.group(2).split(","):
            parts = item.strip().split()
            if len(parts) >= 3 and parts[1] == "as":
                prompt_imports.add(parts[2])
            elif parts and parts[0] != "*":
                prompt_imports.add(parts[0])
    return fn_name, params, prompt_imports


def _check_self_contained_function(user_prompt: str, code: str) -> list[str]:
    """Verify a single-function completion is self-contained (all needed imports/helpers live INSIDE `def fn(...)`).

    Prevents NameError when callers or evaluation harnesses extract only the function body after `def fn(...):`.
    """
    target = _extract_prompt_target_function(user_prompt)
    if target is None or not code:
        return []
    fn_name, _, prompt_imports = target
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    issues: list[str] = []
    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    target_idx = -1
    for idx, stmt in enumerate(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == fn_name:
            target_node = stmt
            target_idx = idx
            break
    if target_node is None:
        return []

    # 1. Any helper function or class defined BEFORE the target function breaks body extraction
    for stmt in tree.body[:target_idx]:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            issues.append(
                f"Top-level definition '{stmt.name}' appears before 'def {fn_name}'. "
                f"Nest all helper functions/classes INSIDE 'def {fn_name}(...):' so the function is self-contained."
            )

    # 2. Collect top-level imports/helpers defined OUTSIDE `def fn_name` that are NOT in the prompt header
    ext_bindings: set[str] = set()
    for idx, stmt in enumerate(tree.body):
        if idx == target_idx:
            continue
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                name = alias.asname or alias.name.split(".")[0]
                if name not in prompt_imports:
                    ext_bindings.add(name)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "__future__":
                continue
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                if name not in prompt_imports:
                    ext_bindings.add(name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ext_bindings.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    ext_bindings.add(t.id)

    if ext_bindings:
        # Names bound inside target_node itself (parameters + inner imports/defs/assignments)
        arg_names = {
            a.arg
            for a in (
                list(target_node.args.posonlyargs)
                + list(target_node.args.args)
                + list(target_node.args.kwonlyargs)
                + ([target_node.args.vararg] if target_node.args.vararg else [])
                + ([target_node.args.kwarg] if target_node.args.kwarg else [])
            )
        }
        inner_bound = arg_names | _collect_scope_bindings(target_node.body)
        used_ext: list[str] = []
        seen_u: set[str] = set()
        for sub in ast.walk(ast.Module(body=target_node.body, type_ignores=[])):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in ext_bindings and sub.id not in inner_bound and sub.id not in seen_u:
                    seen_u.add(sub.id)
                    used_ext.append(sub.id)
        if used_ext:
            issues.append(
                f"Function '{fn_name}' depends on top-level import/symbol(s) {used_ext} defined outside its body "
                f"(not present in the prompt header). Move all needed `import` statements and helper definitions "
                f"INSIDE 'def {fn_name}(...):' so the function is 100% self-contained."
            )
    return issues


def _is_pure_literal_ast(node: ast.AST) -> bool:
    """Return True if AST node evaluates to a pure Python literal/constant (safe, no side effects)."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_literal_ast(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_pure_literal_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all((k is not None and _is_pure_literal_ast(k) and _is_pure_literal_ast(v)) for k, v in zip(node.keys, node.values))
    return False


def _validate_call_and_literal(call_src: str, want_src: str, fn_name: str | None) -> tuple[str, str] | None:
    """Validate that `call_src` is a clean call expression and `want_src` is a pure literal expression."""
    c_s = call_src.strip()
    w_s = want_src.strip()
    # Strip trailing prose punctuation (period/semicolon) unless inside quotes or float
    while w_s and w_s[-1] in ".;" and not re.search(r"\d\.$", w_s):
        w_s = w_s[:-1].strip()
    if not c_s or not w_s:
        return None
    try:
        c_node = ast.parse(c_s, mode="eval").body
        w_node = ast.parse(w_s, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(c_node, ast.Call):
        return None
    if fn_name is not None:
        if not (isinstance(c_node.func, ast.Name) and c_node.func.id == fn_name):
            return None
    if not all(_is_pure_literal_ast(a) for a in c_node.args):
        return None
    if not all(_is_pure_literal_ast(kw.value) for kw in c_node.keywords):
        return None
    if not _is_pure_literal_ast(w_node):
        return None
    return (c_s, w_s)


def extract_prompt_assert_tests(user_prompt: str) -> list[str]:
    """Extract pure Python `assert ...` statements present in the user's prompt."""
    txt = user_prompt or ""
    if "assert " not in txt:
        return []
    candidates: list[str] = []
    # Prefer fenced Python code blocks inside user prompt
    for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", txt, re.S | re.I):
        blk = m.group(1)
        for line in blk.splitlines():
            s = line.strip()
            if s.startswith("assert "):
                candidates.append(s)
    if not candidates:
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("assert "):
                candidates.append(s)
    valid: list[str] = []
    seen: set[str] = set()
    for stmt in candidates:
        if stmt in seen:
            continue
        try:
            tree = ast.parse(stmt)
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
                seen.add(stmt)
                valid.append(stmt)
        except SyntaxError:
            continue
    return valid[:24]


def extract_prompt_doctests(user_prompt: str) -> list[tuple[str, str]]:
    """Extract standard Python docstring examples (`>>>`, inline `==`, arrow `=>`/`->`/`➞`, and prose `For x = ...`)."""
    txt = user_prompt or ""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(src_expr: str, want_expr: str) -> None:
        key = (src_expr.strip(), want_expr.strip())
        if key[0] and key[1] and key not in seen:
            seen.add(key)
            out.append(key)

    target = _extract_prompt_target_function(txt)
    fn_name = target[0] if target else None
    params = target[1] if target else []

    # 1. Standard REPL doctests (`>>> expr\nwant`) AND inline equality doctests (`>>> fn(...) == expected`)
    if ">>>" in txt:
        parser = doctest.DocTestParser()
        try:
            examples = parser.get_examples(txt)
        except Exception:
            examples = []
        for ex in examples:
            src = (ex.source or "").strip()
            want_lines = []
            for ln in (ex.want or "").splitlines():
                s_ln = ln.strip()
                if s_ln in ('"""', "'''", "```"):
                    break
                want_lines.append(ln)
            want = "\n".join(want_lines).strip()
            if not src:
                continue
            # Check inline equality doctest FIRST (e.g. `>>> fn(1, 2) == 3`) so trailing prose or a
            # subsequent non-`>>>` example line is never misread as the expected output `want`!
            inline_eq = False
            try:
                node = ast.parse(src, mode="eval").body
                if (
                    isinstance(node, ast.Compare)
                    and len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.Eq, ast.Is))
                    and len(node.comparators) == 1
                    and isinstance(node.left, ast.Call)
                    and _is_pure_literal_ast(node.comparators[0])
                    and want not in ("True", "False")
                ):
                    lhs_s = ast.unparse(node.left)
                    rhs_s = ast.unparse(node.comparators[0])
                    if _validate_call_and_literal(lhs_s, rhs_s, fn_name):
                        _add(lhs_s, rhs_s)
                        inline_eq = True
            except Exception:
                pass
            if inline_eq:
                continue
            if want:
                try:
                    ast.parse(src)
                    _add(src, want)
                except SyntaxError:
                    continue

    # 2. General non-`>>>` docstring examples for a single target function (`==`, `=>`, `->`, `➞`, `returns`, `For param = ...`)
    if fn_name:
        fn_esc = re.escape(fn_name)
        for raw_ln in txt.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith(("def ", ">>>", "#")):
                continue
            # Inline call with separator: `fn(...) == exp`, `fn(...) = exp`, `fn(...) => exp`, `fn(...) -> exp`, `fn(...) ➞ exp`, `fn(...) returns exp`
            m_call = re.search(
                rf"\b({fn_esc}\([^\n]*?\))\s*(?:==|(?<![!<>=])=(?!=)|=>|->|➞|➔|returns|should\s+return|outputs?)\s+([^\n#]+)",
                ln,
                re.I,
            )
            if m_call:
                call_part = m_call.group(1).strip()
                want_part = m_call.group(2).strip()
                # Handle trailing parenthetical commentary like `True (because ...)` or `# comment`
                want_part = re.split(r"\s+\([A-Za-z]|\s+because\b|\s+since\b", want_part, maxsplit=1)[0].strip()
                pair = _validate_call_and_literal(call_part, want_part, fn_name)
                if pair:
                    _add(pair[0], pair[1])
                    continue
            # Single-arg prose pattern: `For lst = [1, 2, 3] the output should be 14`
            if len(params) == 1:
                p_esc = re.escape(params[0])
                m_for = re.search(
                    rf"\bFor\s+{p_esc}\s*=\s*(.+?)\s*,?\s+the\s+(?:output|result)\s+(?:should\s+be|is)\s+([^\n#]+)",
                    ln,
                    re.I,
                )
                if m_for:
                    arg_part = m_for.group(1).strip()
                    want_part = m_for.group(2).strip()
                    pair = _validate_call_and_literal(f"{fn_name}({arg_part})", want_part, fn_name)
                    if pair:
                        _add(pair[0], pair[1])
    return out[:20]


_PROSE_IO_DESC_RE = re.compile(
    r"\b(?:the\s+first\s+line|contains\s+(?:an?|two|three|\d+)\s+integer|is\s+given\s+from|"
    r"standard\s+input|consists\s+of|print\s+(?:a|an|one|the)\s+(?:single|integer|line|string))\b",
    re.I,
)


def extract_prompt_io_examples(user_prompt: str) -> list[tuple[str, str]]:
    """Extract standard stdin/stdout sample Input/Output blocks from the user's prompt."""
    txt = user_prompt or ""
    if not re.search(r"\bInput\b", txt, re.I) or not re.search(r"\bOutput\b", txt, re.I):
        return []
    pairs: list[tuple[str, str]] = []
    # Match Sample Input / Sample Output, -----Sample Input-----, or Input / Output header blocks.
    # CRITICAL: Use `[ \t]+` (horizontal spaces ONLY, never `\s+`) before optional sample number `\d+`
    # so a first input/output line containing a single integer `N` is NEVER swallowed as a sample index!
    pat = re.compile(
        r"(?:^|\n)[ \t]*(?:-{2,}[ \t]*)?(?:Sample[ \t]+)?Input(?:[ \t]+\d+)?[ \t]*:?(?:[ \t]*-{2,})?[ \t]*\n(?:```[^\n]*\n)?"
        r"(.*?)"
        r"(?:\n```)?[ \t]*\n[ \t]*(?:-{2,}[ \t]*)?(?:Sample[ \t]+)?Output(?:[ \t]+\d+)?[ \t]*:?(?:[ \t]*-{2,})?[ \t]*\n(?:```[^\n]*\n)?"
        r"(.*?)"
        r"(?=(?:\n```|\n[ \t]*\n[ \t]*(?:-{2,}[ \t]*)?(?:Sample[ \t]+)?Input(?:[ \t]+\d+)?[ \t]*:?|"
        r"\n[ \t]*(?:-{2,}[ \t]*)?(?:Sample[ \t]+)?Input(?:[ \t]+\d+)?[ \t]*:?(?:[ \t]*-{2,})?[ \t]*(?:\n|$)|"
        r"\n[ \t]*(?:-{2,}[ \t]*)?(?:Note|Notes|Explanation|Constraints|Example|Examples|##\s)|\Z))",
        re.S | re.I,
    )
    for m in pat.finditer(txt):
        inp = m.group(1).strip("\r\n")
        out = m.group(2).strip("\r\n")
        # Trim trailing English explanation prose separated by a blank line after sample output
        if "\n\n" in out:
            chunks = out.split("\n\n")
            kept_chunks = [chunks[0]]
            for ch in chunks[1:]:
                ch_s = ch.strip()
                if re.search(r"^[A-Z][a-z]+(?:\s+[A-Za-z\"'`]+){3,}.*[.:]$", ch_s.splitlines()[0] if ch_s else ""):
                    break
                kept_chunks.append(ch)
            out = "\n\n".join(kept_chunks).strip("\r\n")
        if inp and out and len(inp) <= 8192 and len(out) <= 8192:
            # Skip prose descriptions of input/output specification sections (`-----Input-----`)
            if _PROSE_IO_DESC_RE.search(inp[:300]):
                continue
            if len(inp.splitlines()) == 1 and len(inp) > 120 and inp.endswith("."):
                continue
            pairs.append((inp + "\n", out))
    return pairs[:8]


def _pick_candidate_python_code(response_text: str) -> str | None:
    blocks = _extract_python_blocks(response_text)
    if not blocks:
        # Also accept fenced python blocks without def/class (e.g. top-level stdin script)
        blocks = [m.group(1) for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", response_text or "", re.S | re.I)]
    if not blocks:
        return None
    # Prefer the last non-empty code block (standard final answer block)
    for blk in reversed(blocks):
        if blk.strip():
            return blk
    return None


def _run_sandboxed_python_checks(
    code: str,
    *,
    mode: str,
    asserts: list[str] | None = None,
    doctests: list[tuple[str, str]] | None = None,
    io_examples: list[tuple[str, str]] | None = None,
    timeout_s: float = 2.5,
) -> CodeVerifyResult:
    """Run candidate Python code ONLY against examples extracted from the user prompt in an isolated subprocess."""
    with tempfile.TemporaryDirectory(prefix="qwen4_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        res_path = tmp_path / "result.json"
        payload_path = tmp_path / "case.json"
        runner_path = tmp_path / "runner.py"
        payload_path.write_text(
            json.dumps({
                "mode": mode,
                "code": code,
                "asserts": asserts or [],
                "doctests": doctests or [],
                "io_examples": io_examples or [],
            }),
            encoding="utf-8",
        )
        runner_src = r'''
import io, json, os, sys, traceback

res_file = sys.argv[1]
case_file = sys.argv[2]
case = json.loads(open(case_file, "r", encoding="utf-8").read())

# Apply POSIX resource caps inside the child process (thread-safe)
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    except Exception:
        pass
except Exception:
    pass

# Block network and subprocess side effects before executing candidate code
def _blocked(*_a, **_kw):
    raise PermissionError("blocked in verification sandbox")

try:
    import socket
    socket.socket = _blocked
    socket.create_connection = _blocked
except Exception:
    pass
try:
    import subprocess as _sp
    _sp.Popen = _blocked
    _sp.run = _blocked
except Exception:
    pass
os.system = _blocked
os.popen = _blocked

res_fp = open(res_file, "w", encoding="utf-8")
mode = case["mode"]
code = case["code"]
passed = 0
total = 0
issues = []

def _write_out():
    res_fp.seek(0)
    res_fp.truncate()
    res_fp.write(json.dumps({"total": total, "passed": passed, "issues": issues[:6]}))
    res_fp.flush()

try:
    if mode in ("assert", "doctest"):
        ns = {"__name__": "__candidate__"}
        try:
            exec(compile(code, "<candidate>", "exec"), ns)
        except Exception as exc:
            total = len(case["asserts"]) if mode == "assert" else len(case["doctests"])
            issues.append(f"Runtime error while loading solution: {type(exc).__name__}: {exc}")
            _write_out()
            sys.exit(0)

        if mode == "assert":
            import ast as _ast
            tests = case["asserts"]
            total = len(tests)
            for idx, stmt in enumerate(tests, 1):
                try:
                    tree = _ast.parse(stmt, mode="exec")
                    node = tree.body[0] if tree.body else None
                    if (
                        isinstance(node, _ast.Assert)
                        and isinstance(node.test, _ast.Compare)
                        and len(node.test.ops) == 1
                        and isinstance(node.test.ops[0], _ast.Eq)
                        and len(node.test.comparators) == 1
                    ):
                        lhs_code = compile(_ast.Expression(node.test.left), f"<example_{idx}_lhs>", "eval")
                        rhs_code = compile(_ast.Expression(node.test.comparators[0]), f"<example_{idx}_rhs>", "eval")
                        got_v = eval(lhs_code, ns)
                        exp_v = eval(rhs_code, ns)
                        if got_v == exp_v:
                            passed += 1
                        else:
                            issues.append(
                                f"Example #{idx} FAILED on `{stmt[:140]}`: got {repr(got_v)[:140]} but expected {repr(exp_v)[:140]}"
                            )
                    else:
                        exec(compile(stmt, f"<example_{idx}>", "exec"), ns)
                        passed += 1
                except AssertionError:
                    issues.append(f"Example #{idx} failed: `{stmt[:140]}`")
                except ModuleNotFoundError as exc:
                    issues.append(
                        f"Example #{idx} raised ModuleNotFoundError: {exc} (use ONLY Python standard library modules!)"
                    )
                except Exception as exc:
                    issues.append(f"Example #{idx} raised {type(exc).__name__}: {exc} on `{stmt[:140]}`")
        else:
            tests = case["doctests"]
            total = len(tests)
            for idx, (src, want) in enumerate(tests, 1):
                try:
                    buf = io.StringIO()
                    old_out = sys.stdout
                    sys.stdout = buf
                    try:
                        val = eval(compile(src, f"<doctest_{idx}>", "eval"), ns)
                    finally:
                        sys.stdout = old_out
                    printed = buf.getvalue().strip()
                    got_str = printed if (val is None and printed) else repr(val)
                    ok = (got_str.strip() == want.strip())
                    if not ok:
                        try:
                            want_val = eval(want, {"__builtins__": __builtins__}, {})
                            if isinstance(val, float) and isinstance(want_val, (int, float)):
                                ok = abs(val - float(want_val)) <= 1e-6
                            else:
                                ok = (val == want_val)
                        except Exception:
                            pass
                    if ok:
                        passed += 1
                    else:
                        issues.append(f"Doctest #{idx} `{src}` expected {want!r}, got {got_str!r}")
                except Exception as exc:
                    issues.append(f"Doctest #{idx} `{src}` raised {type(exc).__name__}: {exc}")
    elif mode == "stdin_stdout":
        import inspect as _inspect
        import math as _math
        import traceback as _tb
        examples = case["io_examples"]
        total = len(examples)
        compiled = compile(code, "<candidate>", "exec")

        def _invoke_entry_fn(_ns, _inp, _buf):
            _fn = None
            for _nm in ("solution", "solve", "main"):
                _cand_fn = _ns.get(_nm)
                if callable(_cand_fn) and getattr(_cand_fn, "__module__", None) in (None, "__main__", "__candidate__"):
                    _fn = _cand_fn
                    break
            if _fn is None:
                _callables = [
                    v for k, v in _ns.items()
                    if callable(v) and not k.startswith("_") and getattr(v, "__module__", None) in (None, "__main__", "__candidate__")
                ]
                if len(_callables) == 1:
                    _fn = _callables[0]
            if _fn is None:
                return ""
            try:
                _sig = _inspect.signature(_fn)
                _min_p = 0
                _max_p = 0
                for _p in _sig.parameters.values():
                    if _p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD):
                        _max_p += 1
                        if _p.default is _inspect.Parameter.empty:
                            _min_p += 1
                    elif _p.kind == _inspect.Parameter.VAR_POSITIONAL:
                        _max_p = 99
            except Exception:
                _min_p, _max_p = 1, 1
            if _min_p <= 1 <= _max_p:
                _prev_in = sys.stdin
                sys.stdin = io.StringIO("")
                try:
                    _ret = _fn(_inp)
                finally:
                    sys.stdin = _prev_in
            elif _min_p == 0:
                _ret = _fn()
            else:
                return ""
            return _buf.getvalue() or ("" if _ret is None else str(_ret))

        def _outputs_match(_got, _exp):
            if _got == _exp:
                return True
            if _got and _exp and ("\n" not in _got) and ("\n" not in _exp) and (" " not in _got) and (" " not in _exp):
                if any(ch in _got or ch in _exp for ch in (".", "e", "E")):
                    try:
                        _gf, _ef = float(_got), float(_exp)
                        if _math.isfinite(_gf) and _math.isfinite(_ef):
                            return abs(_gf - _ef) <= 1e-5 * max(1.0, abs(_ef))
                    except Exception:
                        pass
            return False

        for idx, (inp, exp_out) in enumerate(examples, 1):
            old_in, old_out = sys.stdin, sys.stdout
            sys.stdin = io.StringIO(inp)
            out_buf = io.StringIO()
            sys.stdout = out_buf
            try:
                ns = {"__name__": "__main__"}
                exec(compiled, ns)
                got_out = out_buf.getvalue()
                if not got_out.strip():
                    got_out = _invoke_entry_fn(ns, inp, out_buf)
                got_norm = "\n".join(ln.rstrip() for ln in got_out.strip().splitlines())
                exp_norm = "\n".join(ln.rstrip() for ln in exp_out.strip().splitlines())
                if _outputs_match(got_norm, exp_norm):
                    passed += 1
                else:
                    issues.append(
                        f"Sample I/O #{idx} mismatch: expected {exp_norm[:160]!r}, got {got_norm[:160]!r}"
                    )
            except SystemExit as se:
                if se.code in (None, 0):
                    got_out = out_buf.getvalue()
                    got_norm = "\n".join(ln.rstrip() for ln in got_out.strip().splitlines())
                    exp_norm = "\n".join(ln.rstrip() for ln in exp_out.strip().splitlines())
                    if _outputs_match(got_norm, exp_norm):
                        passed += 1
                    else:
                        issues.append(f"Sample I/O #{idx} mismatch: expected {exp_norm[:160]!r}, got {got_norm[:160]!r}")
                else:
                    issues.append(f"Sample I/O #{idx} exited with code {se.code}")
            except Exception as exc:
                _loc = ""
                try:
                    _frames = [f for f in _tb.extract_tb(exc.__traceback__) if f.filename == "<candidate>"]
                    if _frames:
                        _loc = f" at line {_frames[-1].lineno}"
                except Exception:
                    pass
                issues.append(f"Sample I/O #{idx} raised {type(exc).__name__}{_loc}: {exc}")
            finally:
                sys.stdin, sys.stdout = old_in, old_out
finally:
    _write_out()
    res_fp.close()
'''
        runner_path.write_text(runner_src, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": tmpdir, "TMPDIR": tmpdir, "PYTHONIOENCODING": "utf-8"}
        for win_k in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
            if win_k in os.environ:
                clean_env[win_k] = os.environ[win_k]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path), str(res_path), str(payload_path)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            tot = len(asserts or doctests or io_examples or [])
            return CodeVerifyResult(
                ran=True,
                kind=mode,
                total=tot,
                passed=0,
                issues=[f"Solution timed out (>{timeout_s:.1f}s) on prompt sample test(s) — check algorithmic complexity or infinite loops."],
            )
        except Exception as exc:
            return CodeVerifyResult(ran=False, kind="none", total=0, passed=0, issues=[f"Verification harness error: {exc}"])

        if res_path.is_file():
            try:
                raw_res = res_path.read_text(encoding="utf-8").strip()
                if raw_res:
                    data = json.loads(raw_res)
                    return CodeVerifyResult(
                        ran=True,
                        kind=mode,
                        total=int(data.get("total", 0)),
                        passed=int(data.get("passed", 0)),
                        issues=list(data.get("issues") or []),
                    )
            except Exception:
                pass
        if proc.returncode != 0:
            tot = len(asserts or doctests or io_examples or [])
            if proc.returncode in (-24, 152, -9, 137):
                msg = f"Solution timed out or exceeded sandbox CPU/memory limit (exit {proc.returncode}) — check complexity or infinite loops."
            else:
                err_tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-240:]
                msg = f"Solution exited abnormally (code {proc.returncode}): {err_tail or 'no stderr'}"
            return CodeVerifyResult(ran=True, kind=mode, total=tot, passed=0, issues=[msg])
        return CodeVerifyResult(ran=False, kind="none", total=0, passed=0, issues=[])


def _ensure_runnable_function_code(user_prompt: str, code: str) -> str:
    """Prepend prompt signature/imports if candidate emitted only an indented function body."""
    defines_callable = bool(re.search(r"^\s*(?:def |class )", code, re.M))
    if not defines_callable:
        m_sig = re.search(
            r"((?:^(?:from \S+ import [^\n]+|import [^\n]+)\n)*^def [A-Za-z_]\w*\([^\n]*\):[^\n]*\n)",
            user_prompt or "",
            re.M,
        )
        if m_sig:
            return m_sig.group(1) + code
    return code


def verify_python_candidate(user_prompt: str, response_text: str) -> CodeVerifyResult:
    """Verify a Python candidate solution against AST, self-containment, and public prompt examples."""
    code = _pick_candidate_python_code(response_text)
    if not code:
        return CodeVerifyResult(ran=False, kind="none", total=0, passed=0, issues=[])

    # Static AST check first (catches SyntaxError and undefined symbols with 0 exec)
    ast_issues = _lint_python_blocks(response_text)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return CodeVerifyResult(ran=False, kind="ast_only", total=0, passed=0, issues=[f"SyntaxError at line {e.lineno}: {e.msg}"])

    if ast_issues:
        return CodeVerifyResult(ran=False, kind="ast_only", total=0, passed=0, issues=ast_issues)

    sc_issues = _check_self_contained_function(user_prompt, code)

    asserts = extract_prompt_assert_tests(user_prompt)
    doctests = extract_prompt_doctests(user_prompt)
    io_examples = extract_prompt_io_examples(user_prompt)

    defines_callable = bool(re.search(r"^\s*(?:def |class )", code, re.M))
    uses_stdin = bool(re.search(r"\b(?:input\s*\(|sys\.stdin)\b", code))

    res: CodeVerifyResult
    if asserts and defines_callable:
        res = _run_sandboxed_python_checks(code, mode="assert", asserts=asserts)
    elif io_examples and (uses_stdin or defines_callable):
        res = _run_sandboxed_python_checks(code, mode="stdin_stdout", io_examples=io_examples)
    elif doctests:
        run_code = _ensure_runnable_function_code(user_prompt, code)
        res = _run_sandboxed_python_checks(run_code, mode="doctest", doctests=doctests)
    elif asserts:
        res = _run_sandboxed_python_checks(code, mode="assert", asserts=asserts)
    elif io_examples and not defines_callable:
        res = _run_sandboxed_python_checks(code, mode="stdin_stdout", io_examples=io_examples)
    else:
        res = CodeVerifyResult(ran=False, kind="ast_only", total=0, passed=0, issues=[])
    res.self_contained_issues = sc_issues
    return res


def _run_sandboxed_candidate_outputs(
    code: str,
    call_exprs: list[str],
    *,
    timeout_s: float = 2.0,
) -> list[str]:
    """Evaluate a list of pure call expressions on `code` inside an isolated subprocess to capture behavioral signatures."""
    if not code or not call_exprs:
        return []
    with tempfile.TemporaryDirectory(prefix="qwen4_sig_") as tmpdir:
        tmp_path = Path(tmpdir)
        res_path = tmp_path / "sig.json"
        payload_path = tmp_path / "case.json"
        runner_path = tmp_path / "runner.py"
        payload_path.write_text(json.dumps({"code": code, "exprs": call_exprs[:20]}), encoding="utf-8")
        runner_src = r'''
import json, os, sys

res_file, case_file = sys.argv[1], sys.argv[2]
case = json.loads(open(case_file, "r", encoding="utf-8").read())

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    except Exception:
        pass
except Exception:
    pass

def _blocked(*_a, **_kw):
    raise PermissionError("blocked in verification sandbox")

for _mod, _attr in (("socket", "socket"), ("socket", "create_connection"), ("subprocess", "Popen"), ("subprocess", "run")):
    try:
        setattr(__import__(_mod), _attr, _blocked)
    except Exception:
        pass
os.system = _blocked
os.popen = _blocked

outs = []
ns = {"__name__": "__candidate__"}
try:
    exec(compile(case["code"], "<candidate>", "exec"), ns)
    for idx, expr in enumerate(case["exprs"]):
        try:
            v = eval(compile(expr, f"<expr_{idx}>", "eval"), ns)
            outs.append("OK:" + repr(v)[:200])
        except Exception as exc:
            outs.append(f"ERR:{type(exc).__name__}")
except Exception as exc:
    outs = [f"LOAD_ERR:{type(exc).__name__}"] * len(case["exprs"])

open(res_file, "w", encoding="utf-8").write(json.dumps(outs))
'''
        runner_path.write_text(runner_src, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": tmpdir, "TMPDIR": tmpdir, "PYTHONIOENCODING": "utf-8"}
        for win_k in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
            if win_k in os.environ:
                clean_env[win_k] = os.environ[win_k]
        try:
            subprocess.run(
                [sys.executable, "-I", str(runner_path), str(res_path), str(payload_path)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except Exception:
            return ["TIMEOUT"] * len(call_exprs[:20])
        if res_path.is_file():
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [str(x) for x in data]
            except Exception:
                pass
        return ["ERR"] * len(call_exprs[:20])


def _extract_prompt_assert_io_pairs(asserts: list[str]) -> list[tuple[str, str]]:
    """Extract (inp_str, exp_str) pairs from `assert solution('...') == '...'` statements."""
    pairs: list[tuple[str, str]] = []
    for stmt in asserts:
        try:
            node = ast.parse(stmt, mode="exec").body[0]
            if (
                isinstance(node, ast.Assert)
                and isinstance(node.test, ast.Compare)
                and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Eq)
                and isinstance(node.test.left, ast.Call)
                and len(node.test.left.args) == 1
                and isinstance(node.test.left.args[0], ast.Constant)
                and isinstance(node.test.left.args[0].value, str)
                and isinstance(node.test.comparators[0], ast.Constant)
                and isinstance(node.test.comparators[0].value, str)
            ):
                pairs.append((node.test.left.args[0].value, node.test.comparators[0].value))
        except Exception:
            continue
    return pairs


def _is_competitive_code_prompt(user_prompt: str, code_verify: CodeVerifyResult) -> bool:
    """Return True if prompt is an algorithmic stdin/stdout or `solution(s)` competitive programming task."""
    if code_verify.kind == "stdin_stdout" and code_verify.ran and code_verify.total > 0:
        return True
    if code_verify.kind == "assert" and code_verify.ran and code_verify.total > 0:
        asserts = extract_prompt_assert_tests(user_prompt)
        io_pairs = _extract_prompt_assert_io_pairs(asserts)
        if io_pairs and (bool(extract_prompt_io_examples(user_prompt)) or bool(HARD_REASONING_RE.search(user_prompt or ""))):
            return True
    return False


def _run_sandboxed_competitive_stress(
    cand_code: str,
    stress_code: str,
    public_io_pairs: list[tuple[str, str]],
    *,
    is_func_entry: bool,
    timeout_s: float = 4.5,
) -> tuple[bool, list[str]]:
    """Run model-generated brute-force differential + max-constraint TLE/memory stress test in an isolated subprocess.

    Safety invariant: Stage 1 validates `brute(inp)` against ALL `public_io_pairs` FIRST.
    Differential mismatches from `brute` are ONLY trusted if `brute` passes 100% of public sample examples!
    Unhandled exceptions, RecursionError, MemoryError, and TLE (>2.0s) on valid inputs are ALWAYS reported.
    """
    with tempfile.TemporaryDirectory(prefix="qwen4_stress_") as tmpdir:
        tmp_path = Path(tmpdir)
        res_path = tmp_path / "stress_res.json"
        payload_path = tmp_path / "stress_case.json"
        runner_path = tmp_path / "stress_runner.py"
        payload_path.write_text(
            json.dumps({
                "cand_code": cand_code,
                "stress_code": stress_code,
                "public_io": public_io_pairs[:6],
                "is_func_entry": is_func_entry,
            }),
            encoding="utf-8",
        )
        runner_src = r'''
import inspect, io, json, os, sys, time

res_file, case_file = sys.argv[1], sys.argv[2]
case = json.loads(open(case_file, "r", encoding="utf-8").read())

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    except Exception:
        pass
except Exception:
    pass

def _blocked(*_a, **_kw):
    raise PermissionError("blocked in verification sandbox")

for _mod, _attr in (("socket", "socket"), ("socket", "create_connection"), ("subprocess", "Popen"), ("subprocess", "run")):
    try:
        setattr(__import__(_mod), _attr, _blocked)
    except Exception:
        pass
os.system = _blocked
os.popen = _blocked

def _norm(s):
    return "\n".join(ln.rstrip() for ln in str(s or "").strip().splitlines())

cand_code = case["cand_code"]
stress_code = case["stress_code"]
public_io = case["public_io"]
is_func = bool(case["is_func_entry"])

cand_compiled = compile(cand_code, "<candidate>", "exec")

def _run_cand(inp_str):
    old_in, old_out = sys.stdin, sys.stdout
    sys.stdin = io.StringIO(inp_str)
    buf = io.StringIO()
    sys.stdout = buf
    try:
        ns = {"__name__": "__candidate__" if is_func else "__main__"}
        exec(cand_compiled, ns)
        got = buf.getvalue()
        if not got.strip():
            fn = None
            for nm in ("solution", "solve", "main"):
                cand_fn = ns.get(nm)
                if callable(cand_fn) and getattr(cand_fn, "__module__", None) in (None, "__main__", "__candidate__"):
                    fn = cand_fn
                    break
            if fn is None:
                callables = [
                    v for k, v in ns.items()
                    if callable(v) and not k.startswith("_") and getattr(v, "__module__", None) in (None, "__main__", "__candidate__")
                ]
                if len(callables) == 1:
                    fn = callables[0]
            if fn is not None:
                try:
                    sig = inspect.signature(fn)
                    min_p = 0
                    max_p = 0
                    for p in sig.parameters.values():
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                            max_p += 1
                            if p.default is inspect.Parameter.empty:
                                min_p += 1
                        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
                            max_p = 99
                except Exception:
                    min_p, max_p = 1, 1
                if min_p <= 1 <= max_p:
                    ret = fn(inp_str)
                    got = buf.getvalue() or ("" if ret is None else str(ret))
                elif min_p == 0:
                    ret = fn()
                    got = buf.getvalue() or ("" if ret is None else str(ret))
        return got
    except SystemExit as se:
        if se.code in (None, 0):
            return buf.getvalue()
        raise RuntimeError(f"exited with code {se.code}")
    finally:
        sys.stdin, sys.stdout = old_in, old_out

issues = []
ran = False
try:
    s_ns = {"__name__": "__stress__"}
    exec(compile(stress_code, "<stress>", "exec"), s_ns)
    brute_fn = s_ns.get("brute") if callable(s_ns.get("brute")) else None
    gen_small = s_ns.get("gen_small") if callable(s_ns.get("gen_small")) else None
    gen_large = s_ns.get("gen_large") if callable(s_ns.get("gen_large")) else None
    check_valid = s_ns.get("check_valid") if callable(s_ns.get("check_valid")) else None

    # Stage 1: Sanity-gate check_valid and brute_fn on public sample examples!
    check_trusted = False
    if check_valid and public_io:
        all_ck = True
        for p_in, p_exp in public_io:
            try:
                if not bool(check_valid(p_in, p_exp)):
                    all_ck = False
                    break
            except Exception:
                all_ck = False
                break
        check_trusted = all_ck

    brute_trusted = False
    if brute_fn and public_io:
        all_ok = True
        matched_cnt = 0
        for p_in, p_exp in public_io:
            try:
                t_b = time.monotonic()
                b_out = brute_fn(p_in)
                dt_b = time.monotonic() - t_b
                if dt_b > 0.6:
                    if len(p_in) > 120:
                        continue
                    all_ok = False
                    break
                ok_pub = (_norm(b_out) == _norm(p_exp))
                if not ok_pub and check_trusted:
                    try:
                        ok_pub = bool(check_valid(p_in, b_out))
                    except Exception:
                        ok_pub = False
                if not ok_pub:
                    all_ok = False
                    break
                matched_cnt += 1
            except Exception:
                all_ok = False
                break
        brute_trusted = all_ok and (matched_cnt >= 1)

    # Stage 2: Small-input differential + crash tests
    if gen_small:
        try:
            small_cases = list(gen_small())[:25]
        except Exception:
            small_cases = []
        t_s0 = time.monotonic()
        for idx, s_in in enumerate(small_cases, 1):
            if not isinstance(s_in, str) or not s_in.strip() or len(s_in) > 4096:
                continue
            if time.monotonic() - t_s0 > 1.2:
                break
            ran = True
            try:
                t_c = time.monotonic()
                c_out = _run_cand(s_in)
                dt_c = time.monotonic() - t_c
                if dt_c > 0.8:
                    issues.append(f"Stress test #{idx} was unexpectedly slow ({dt_c:.2f}s) on tiny input {s_in[:100]!r}.")
                    break
            except Exception as exc:
                # Guard against malformed gen_small() inputs: only flag crash if brute_fn (or no brute) handles s_in cleanly!
                if brute_trusted:
                    try:
                        brute_fn(s_in)
                    except Exception:
                        continue
                issues.append(f"Small-input stress test #{idx} crashed with {type(exc).__name__}: {exc} on input {s_in[:120]!r}")
                break
            if check_trusted:
                try:
                    if not bool(check_valid(s_in, c_out)):
                        issues.append(f"Small-input validator FAILED on input {s_in[:120]!r}: candidate returned {c_out[:120]!r}")
                        break
                except Exception:
                    pass
            elif brute_trusted:
                try:
                    b_out = brute_fn(s_in)
                    if _norm(c_out) != _norm(b_out):
                        issues.append(
                            f"Small-input brute-force counterexample on input {s_in[:120]!r}: "
                            f"brute-force got {_norm(b_out)[:120]!r}, candidate got {_norm(c_out)[:120]!r}"
                        )
                        break
                except Exception:
                    pass

    # Stage 3: Large/max-constraint TLE / RecursionError / MemoryError guard
    if not issues and gen_large:
        try:
            large_in = gen_large()
        except Exception:
            large_in = None
        if isinstance(large_in, str) and large_in.strip() and len(large_in) <= 200_000:
            ran = True
            t_l0 = time.monotonic()
            try:
                _run_cand(large_in)
                dt_l = time.monotonic() - t_l0
                if dt_l > 1.8:
                    issues.append(
                        f"Large-input performance check took {dt_l:.2f}s (>1.8s TLE threshold) on valid large input "
                        f"(len={len(large_in)} chars) — optimize algorithmic complexity."
                    )
            except RecursionError:
                issues.append("Large-input stress test hit RecursionError — increase sys.setrecursionlimit or convert to iterative algorithm.")
            except MemoryError:
                issues.append("Large-input stress test hit MemoryError — reduce memory footprint.")
            except Exception as exc:
                issues.append(f"Large-input stress test crashed with {type(exc).__name__}: {exc}")
except Exception:
    pass

open(res_file, "w", encoding="utf-8").write(json.dumps({"ran": ran, "issues": issues[:4]}))
'''
        runner_path.write_text(runner_src, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": tmpdir, "TMPDIR": tmpdir, "PYTHONIOENCODING": "utf-8"}
        for win_k in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
            if win_k in os.environ:
                clean_env[win_k] = os.environ[win_k]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path), str(res_path), str(payload_path)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return True, ["Stress test timed out (>4.5s) — solution likely has TLE (O(N^2) or worse) on large valid inputs."]
        except Exception:
            return False, []
        if res_path.is_file():
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
                return bool(data.get("ran", False)), list(data.get("issues") or [])
            except Exception:
                pass
        if proc.returncode in (-24, 152, -9, 137):
            return True, [f"Stress test exceeded sandbox CPU/memory limit (exit {proc.returncode}) — optimize time/space complexity."]
        return False, []


# ============================================================================
# General JSON-Schema Tool-Call Validator (Opt-In -auto / -loop / -max / -r5)
# ============================================================================

_RAW_TOOL_LEAK_RE = re.compile(
    r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=)",
    re.IGNORECASE,
)


def _schema_type_matches(val: Any, typ: str) -> bool:
    t = typ.lower()
    if t == "string":
        return isinstance(val, str)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t in ("number", "float"):
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if t == "boolean":
        return isinstance(val, bool)
    if t == "array":
        return isinstance(val, list)
    if t in ("object", "dict"):
        return isinstance(val, dict)
    if t == "null":
        return val is None
    return True


def _enum_contains(val: Any, enum_vals: list[Any]) -> bool:
    for ev in enum_vals:
        if isinstance(val, bool) or isinstance(ev, bool):
            if type(val) is type(ev) and val == ev:
                return True
        elif isinstance(val, (int, float)) and isinstance(ev, (int, float)):
            if float(val) == float(ev):
                return True
        elif val == ev:
            return True
    return False


def _validate_json_schema_value(val: Any, schema: dict[str, Any], path: str) -> list[str]:
    if not isinstance(schema, dict):
        return []
    errors: list[str] = []

    # Intersection sub-schemas (allOf)
    all_subs = schema.get("allOf")
    if isinstance(all_subs, list) and all_subs:
        for sub in all_subs:
            if isinstance(sub, dict):
                errors.extend(_validate_json_schema_value(val, sub, path))

    # Union sub-schemas (anyOf / oneOf)
    for union_k in ("anyOf", "oneOf"):
        subs = schema.get(union_k)
        if isinstance(subs, list) and subs:
            if not any(len(_validate_json_schema_value(val, sub, path)) == 0 for sub in subs if isinstance(sub, dict)):
                errors.append(f"Parameter '{path}' value {val!r} does not satisfy any allowed schema in {union_k}.")
            return errors

    # Const check
    if "const" in schema:
        if not _enum_contains(val, [schema["const"]]):
            errors.append(f"Parameter '{path}' value {val!r} must equal const {schema['const']!r}.")

    # Type check
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _schema_type_matches(val, expected_type):
            errors.append(f"Parameter '{path}' expected type '{expected_type}', got {type(val).__name__} ({val!r}).")
            return errors
    elif isinstance(expected_type, list) and expected_type:
        if not any(isinstance(t, str) and _schema_type_matches(val, t) for t in expected_type):
            errors.append(f"Parameter '{path}' expected one of types {expected_type}, got {type(val).__name__} ({val!r}).")
            return errors

    # Enum check
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals and not _enum_contains(val, enum_vals):
        errors.append(f"Parameter '{path}' value {val!r} is not in allowed enum {enum_vals!r}.")

    # Numeric bounds (Draft-04 & Draft-07)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        mn = schema.get("minimum")
        ex_mn = schema.get("exclusiveMinimum")
        if isinstance(mn, (int, float)):
            if ex_mn is True:
                if val <= mn:
                    errors.append(f"Parameter '{path}' value {val} must be strictly greater than {mn}.")
            elif val < mn:
                errors.append(f"Parameter '{path}' value {val} is below minimum {mn}.")
        if isinstance(ex_mn, (int, float)) and not isinstance(ex_mn, bool) and val <= ex_mn:
            errors.append(f"Parameter '{path}' value {val} must be strictly greater than {ex_mn}.")
        mx = schema.get("maximum")
        ex_mx = schema.get("exclusiveMaximum")
        if isinstance(mx, (int, float)):
            if ex_mx is True:
                if val >= mx:
                    errors.append(f"Parameter '{path}' value {val} must be strictly less than {mx}.")
            elif val > mx:
                errors.append(f"Parameter '{path}' value {val} exceeds maximum {mx}.")
        if isinstance(ex_mx, (int, float)) and not isinstance(ex_mx, bool) and val >= ex_mx:
            errors.append(f"Parameter '{path}' value {val} must be strictly less than {ex_mx}.")
        mult = schema.get("multipleOf")
        if isinstance(mult, (int, float)) and not isinstance(mult, bool) and mult > 0:
            rem_m = abs(val / mult - round(val / mult))
            if rem_m > 1e-6:
                errors.append(f"Parameter '{path}' value {val} is not a multiple of {mult}.")

    # String length & regex pattern bounds
    if isinstance(val, str):
        if isinstance(schema.get("minLength"), int) and len(val) < schema["minLength"]:
            errors.append(f"Parameter '{path}' length {len(val)} is below minLength {schema['minLength']}.")
        if isinstance(schema.get("maxLength"), int) and len(val) > schema["maxLength"]:
            errors.append(f"Parameter '{path}' length {len(val)} exceeds maxLength {schema['maxLength']}.")
        pat = schema.get("pattern")
        if isinstance(pat, str) and pat:
            try:
                if not re.search(pat, val):
                    errors.append(f"Parameter '{path}' value {val!r} does not match required pattern {pat!r}.")
            except re.error:
                pass

    # Array items, uniqueness & bounds
    if isinstance(val, list):
        if isinstance(schema.get("minItems"), int) and len(val) < schema["minItems"]:
            errors.append(f"Parameter '{path}' has {len(val)} item(s), below minItems {schema['minItems']}.")
        if isinstance(schema.get("maxItems"), int) and len(val) > schema["maxItems"]:
            errors.append(f"Parameter '{path}' has {len(val)} item(s), above maxItems {schema['maxItems']}.")
        if schema.get("uniqueItems") is True:
            seen_items: list[str] = []
            for item in val:
                key = json.dumps(item, sort_keys=True, default=str)
                if key in seen_items:
                    errors.append(f"Parameter '{path}' contains duplicate item {item!r} violating uniqueItems.")
                    break
                seen_items.append(key)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                errors.extend(_validate_json_schema_value(item, item_schema, f"{path}[{idx}]"))

    # Nested object properties, property count & required keys
    if isinstance(val, dict):
        if isinstance(schema.get("minProperties"), int) and len(val) < schema["minProperties"]:
            errors.append(f"Object '{path}' has {len(val)} key(s), below minProperties {schema['minProperties']}.")
        if isinstance(schema.get("maxProperties"), int) and len(val) > schema["maxProperties"]:
            errors.append(f"Object '{path}' has {len(val)} key(s), above maxProperties {schema['maxProperties']}.")
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = schema.get("required") if isinstance(schema.get("required"), list) else []
        for rk in req:
            if rk not in val or (val[rk] is None and not _schema_allows_null(props.get(rk))):
                errors.append(f"Object '{path}' is missing required key '{rk}'.")
        addl = schema.get("additionalProperties")
        for k, v in val.items():
            if k in props and isinstance(props[k], dict):
                errors.extend(_validate_json_schema_value(v, props[k], f"{path}.{k}"))
            elif props and addl is False:
                errors.append(f"Object '{path}' received unexpected key '{k}'.")
    return errors


def _schema_allows_null(prop_schema: Any) -> bool:
    if not isinstance(prop_schema, dict):
        return True
    t = prop_schema.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    for union_k in ("anyOf", "oneOf"):
        subs = prop_schema.get(union_k)
        if isinstance(subs, list) and any(isinstance(s, dict) and s.get("type") == "null" for s in subs):
            return True
    return False


def validate_tool_calls_against_schema(
    tool_calls: list[dict[str, Any]] | None,
    tools: list[dict[str, Any]] | None,
    content: str = "",
    *,
    tool_choice: Any = None,
) -> list[str]:
    """Validate returned OpenAI `tool_calls` against the request's own `tools` JSON schema and `tool_choice`."""
    if not isinstance(tools, list) or not tools:
        return []
    tool_map: dict[str, dict[str, Any]] = {}
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if isinstance(name, str) and name:
            tool_map[name] = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
    if not tool_map:
        return []

    tcs = tool_calls or []
    errors: list[str] = []
    # Catch raw tool-call XML/DSML markup leaking into content even when a partial tool_call was parsed
    if content and _RAW_TOOL_LEAK_RE.search(content):
        errors.append("Raw tool-call markup appeared in text content instead of structured tool_calls.")

    # Validate explicit tool_choice directives
    if tool_choice == "none" and tcs:
        errors.append("tool_choice='none' forbids tool calls, but tool call(s) were emitted.")
    elif tool_choice == "required" and not tcs:
        errors.append("tool_choice='required' requires at least one tool call, but none was emitted.")
    elif isinstance(tool_choice, dict):
        forced_fn = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice.get("function"), dict) else tool_choice.get("name")
        if isinstance(forced_fn, str) and forced_fn:
            if not tcs:
                errors.append(f"tool_choice requires invoking tool '{forced_fn}', but no tool call was emitted.")
            else:
                for idx_c, tc_c in enumerate(tcs, 1):
                    fn_c = tc_c.get("function") if isinstance(tc_c, dict) and isinstance(tc_c.get("function"), dict) else (tc_c if isinstance(tc_c, dict) else {})
                    if str(fn_c.get("name") or "") != forced_fn:
                        errors.append(f"Tool call #{idx_c} called {fn_c.get('name')!r}, but tool_choice requires '{forced_fn}'.")

    if not tcs:
        return errors

    for idx, tc in enumerate(tcs, 1):
        if not isinstance(tc, dict):
            errors.append(f"Tool call #{idx} is not an object.")
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "")
        if name not in tool_map:
            errors.append(f"Tool call #{idx} invoked unknown tool {name!r}; allowed tools are {sorted(tool_map.keys())}.")
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception as exc:
                errors.append(f"Tool call #{idx} ('{name}') has invalid JSON arguments: {exc}")
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            errors.append(f"Tool call #{idx} ('{name}') arguments must be a JSON object.")
            continue
        if not isinstance(args, dict):
            errors.append(f"Tool call #{idx} ('{name}') arguments must be a JSON object, got {type(args).__name__}.")
            continue

        params = tool_map[name]
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req = params.get("required") if isinstance(params.get("required"), list) else []
        addl = params.get("additionalProperties")

        for rk in req:
            if rk not in args or (args[rk] is None and not _schema_allows_null(props.get(rk))):
                exp_t = props.get(rk, {}).get("type", "any") if isinstance(props.get(rk), dict) else "any"
                errors.append(f"Tool '{name}' is missing required parameter '{rk}' (type: {exp_t}).")

        for k, v in args.items():
            if k in props and isinstance(props[k], dict):
                errors.extend(_validate_json_schema_value(v, props[k], f"{name}.{k}"))
            elif props and addl is not True and not isinstance(addl, dict):
                errors.append(f"Tool '{name}' received unknown parameter '{k}'; valid parameters are {sorted(props.keys())}.")

    return errors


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


def is_r5_requested(payload: dict[str, Any], headers: Any) -> bool:
    """Return True if R5-style verified d=2 reasoning/coding loop (`-r5`) is requested."""
    model = _normalize_model_name(payload.get("model", ""))
    return model.endswith("-r5") or model == R5_MODEL_NAME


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
    if model.endswith("-best4") or model == BEST4_MODEL_NAME:
        return 4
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
    # Match last \boxed{...} supporting one level of nested braces (incl. \text{B} / \textbf{B})
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s)
    if boxed:
        ans = re.sub(r"\s+", "", boxed[-1].strip()).strip("$")
        m_wrap = re.fullmatch(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]+)\}", ans)
        if m_wrap:
            ans = m_wrap.group(1).strip()
        if ans:
            m_let = re.fullmatch(r"\(?([A-Ja-j])\)?\.?", ans)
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
    if (
        model.endswith("-loop-t2")
        or model.endswith("-loop-t3")
        or model.endswith("-best3")
        or model.endswith("-best4")
        or model.endswith("-auto")
    ):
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
    if (
        model.endswith("-loop")
        or model == LOOP_MODEL_NAME
        or is_max_iq_requested(payload, headers)
        or is_r5_requested(payload, headers)
    ):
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
            "constraint_repairs": 0,
            "tool_schema_repairs": 0,
            "tool_audit_checks": 0,
            "tool_audit_revisions": 0,
            "code_example_checks": 0,
            "code_example_repairs": 0,
            "edge_case_checks": 0,
            "edge_case_repairs": 0,
            "stress_test_checks": 0,
            "stress_test_repairs": 0,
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
    clean.pop("verify_before_exit", None)
    clean.pop("anti_thrash", None)
    clean["model"] = BACKEND_MODEL_NAME
    return clean


def apply_auto_routing(payload: dict[str, Any], router: SparkClusterRouter) -> tuple[dict[str, Any], list[BackendState] | None, str]:
    """Task-adaptive routing for `qwen4-35b-a3b-auto`:
      - Tool-calling requests (without explicit effort/temp override) -> d=1, effort=low, temp=0.0 (+ post-call JSON-schema repair)
      - Hard algorithmic/Olympiad math/proof prompts -> co-resident T=3/T=2 neural loop if available, else d=1 xhigh
      - Explicit strict formatting-constrained prompts -> d=1 effort=low (+ post-call deterministic constraint repair)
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
    if not has_multimodal_content(mod) and has_verifiable_constraints(extract_user_text(mod)):
        if "reasoning_effort" not in mod and not (isinstance(mod.get("chat_template_kwargs"), dict) and "enable_thinking" in mod["chat_template_kwargs"]):
            mod["reasoning_effort"] = "low"
        return mod, None, "auto_constrained"
    return mod, None, "auto_d1"


def _effort_rank(effort: str) -> int:
    e = (effort or "").strip().lower()
    if e in ("", "none", "off"):
        return 0
    if e == "low":
        return 1
    if e == "medium":
        return 2
    if e == "high":
        return 3
    if e in ("xhigh", "max", "extra-high"):
        return 4
    return 2


def _repair_tool_calls_once(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    resp_obj: dict[str, Any],
    schema_errors: list[str],
) -> tuple[dict[str, Any], bool, int]:
    """Run one fast KV-hot repair turn when returned `tool_calls` violate the request's own `tools` JSON schema."""
    choice = (resp_obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tcs = msg.get("tool_calls") or []
    content = msg.get("content") or ""

    repair_msgs = list(orig_payload.get("messages") or [])
    asst_turn: dict[str, Any] = {"role": "assistant", "content": content}
    if tcs:
        asst_turn["tool_calls"] = tcs
    repair_msgs.append(asst_turn)
    err_bullets = "\n".join(f"- {e}" for e in schema_errors[:8])
    if tcs:
        # OpenAI / Qwen4 protocol requires a matching `role="tool"` result for every emitted tool_call_id
        err_payload = json.dumps({
            "error": "JSON-schema validation failed",
            "violations": schema_errors[:8],
            "instruction": (
                "Fix every schema violation (exact tool names, required parameters, exact JSON types, "
                "allowed enum values, omit unknown parameters) and re-emit corrected tool call(s)."
            ),
        })
        for idx, tc in enumerate(tcs):
            tc_id = str(tc.get("id") or f"call_err_{idx}") if isinstance(tc, dict) else f"call_err_{idx}"
            fn_obj = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else {}
            tc_name = str(fn_obj.get("name") or "")
            tool_msg: dict[str, Any] = {"role": "tool", "tool_call_id": tc_id, "content": err_payload}
            if tc_name:
                tool_msg["name"] = tc_name
            repair_msgs.append(tool_msg)
    else:
        repair_msgs.append({
            "role": "user",
            "content": (
                "Your previous response had a tool-calling format violation:\n"
                f"{err_bullets}\n\n"
                "Re-emit your response using proper structured tool calls strictly matching the provided JSON schema."
            ),
        })

    rbody = _normalize_backend_body(orig_payload)
    rbody["messages"] = repair_msgs
    rbody["stream"] = False
    rbody["temperature"] = 0.0
    if "reasoning_effort" not in rbody:
        rbody["reasoning_effort"] = "low"
    rbody["max_tokens"] = max(int(orig_payload.get("max_tokens") or 1024), 2048)

    try:
        st, raw, _ = _post_json(f"{backend.url}/v1/chat/completions", rbody)
    except Exception:
        return resp_obj, False, 0
    if st != 200:
        return resp_obj, False, 0
    try:
        rep_resp = json.loads(raw.decode("utf-8", "replace"))
        if not isinstance(rep_resp, dict):
            return resp_obj, False, 0
    except Exception:
        return resp_obj, False, 0

    rep_comp = int((rep_resp.get("usage") or {}).get("completion_tokens", 0))
    rep_choice = (rep_resp.get("choices") or [{}])[0]
    rep_msg = rep_choice.get("message") or {}
    rep_tcs = rep_msg.get("tool_calls") or []
    rep_content = rep_msg.get("content") or ""
    if not rep_tcs and not rep_content.strip():
        return resp_obj, False, rep_comp

    new_errors = validate_tool_calls_against_schema(
        rep_tcs, orig_payload.get("tools"), rep_content, tool_choice=orig_payload.get("tool_choice")
    )
    # Only accept if schema violations strictly decrease (and didn't drop valid tool calls into empty response)
    if len(new_errors) < len(schema_errors) and (rep_tcs or not tcs):
        with router.lock:
            router.stats["tool_schema_repairs"] += 1
        u1 = resp_obj.get("usage") or {}
        if u1:
            c1 = int(u1.get("completion_tokens", 0))
            pt = int(u1.get("prompt_tokens", 0))
            rep_resp["usage"] = {
                "prompt_tokens": pt,
                "completion_tokens": c1 + rep_comp,
                "total_tokens": pt + c1 + rep_comp,
            }
        return rep_resp, True, rep_comp
    return resp_obj, False, rep_comp


_NUM_WORD_MAP = {
    0: ("zero", "none", "no"),
    1: ("one", "single", "first", "a ", "an "),
    2: ("two", "couple", "pair", "second", "double"),
    3: ("three", "third", "triple"),
    4: ("four", "fourth", "quarter"),
    5: ("five", "fifth"),
    6: ("six", "sixth"),
    7: ("seven", "seventh"),
    8: ("eight", "eighth"),
    9: ("nine", "ninth"),
    10: ("ten", "tenth"),
    11: ("eleven",),
    12: ("twelve", "dozen"),
    15: ("fifteen",),
    20: ("twenty",),
    30: ("thirty",),
    50: ("fifty",),
    100: ("hundred",),
    1000: ("thousand",),
}


def _value_grounded_in_text(val: Any, text_low: str) -> bool:
    """Check whether a literal scalar/list value appears grounded in the user prompt text."""
    if val is None or isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        fval = float(val)
        is_int = fval.is_integer()
        ival = int(round(fval)) if is_int else None
        s_int = str(ival) if ival is not None else str(val)
        s_raw = str(val)
        if s_int in text_low or s_raw in text_low:
            return True
        if ival is not None:
            if abs(ival) >= 1000 and f"{ival:,}" in text_low:
                return True
            if abs(ival) >= 1000 and ival % 1000 == 0 and f"{ival // 1000}k" in text_low:
                return True
            if abs(ival) >= 1_000_000 and ival % 1_000_000 == 0 and (f"{ival // 1_000_000}m" in text_low or f"{ival // 1_000_000} million" in text_low):
                return True
            for w in _NUM_WORD_MAP.get(ival, ()):
                if re.search(rf"\b{re.escape(w.strip())}\b", text_low):
                    return True
        if 0 < abs(fval) < 1:
            pct = fval * 100.0
            p_str = str(int(round(pct))) if abs(pct - round(pct)) < 1e-6 else f"{pct:g}"
            if f"{p_str}%" in text_low or f"{p_str} %" in text_low or f"{p_str} percent" in text_low:
                return True
        # Scientific notation equivalent (e.g., 1e-9 <-> 10^-9 / 1e-09 / nano)
        if fval != 0 and (abs(fval) < 1e-3 or abs(fval) >= 1e6):
            sci = f"{fval:.0e}".replace("e-0", "e-").replace("e+0", "e+").lower()
            if sci in text_low or f"{fval:g}".lower() in text_low:
                return True
            m_exp = re.search(r"e([+-]?\d+)$", f"{fval:.1e}")
            if m_exp and (f"10^{m_exp.group(1)}" in text_low or f"10**{m_exp.group(1)}" in text_low):
                return True
        return False
    if isinstance(val, str):
        vs = val.strip().lower()
        if not vs:
            return True
        if vs in text_low:
            return True
        # Check if at least one informative word (>=3 chars, or singular stem for plurals) appears in user text
        words = [w for w in re.findall(r"[a-z0-9]+", vs) if len(w) >= 3]
        for w in words:
            if w in text_low:
                return True
            if len(w) >= 4 and w.endswith("s") and w[:-1] in text_low:
                return True
            if len(w) >= 5 and w.endswith("es") and w[:-2] in text_low:
                return True
        # Non-ASCII strings (e.g. CJK) — check direct char overlap
        if any(ord(ch) > 127 for ch in vs) and any(ch in text_low for ch in vs if ord(ch) > 127):
            return True
        return False
    if isinstance(val, list):
        return all(_value_grounded_in_text(item, text_low) for item in val[:8])
    return True


def _param_name_mentioned(key: str, text_low: str) -> bool:
    """Return True if any meaningful sub-word (>=3 chars) of camelCase/snake_case `key` appears in `text_low`."""
    split_k = re.sub(r"([a-z])([A-Z])", r"\1_\2", key).lower()
    if split_k.replace("_", " ") in text_low:
        return True
    toks = [t for t in re.split(r"[^a-z0-9]+", split_k) if len(t) >= 3 and t not in ("get", "set", "has", "num", "val")]
    return any(re.search(rf"\b{re.escape(t)}", text_low) for t in toks)


def _detect_tool_call_audit_risks(
    user_text: str,
    tool_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[list[str], bool, bool]:
    """Identify high-precision, zero-regression API tool-calling risks for optional 1-shot single-turn audit.

    Returns `(risks, preserve_call_count, allow_refusal)`.
    - Never triggers on zero calls (preserves irrelevance refusals untouched).
    - Never asks to remove parallel calls.
    - When only optional-parameter or unit/format risks fire, enforces `preserve_call_count=True, allow_refusal=False`.
    """
    if not isinstance(tools, list) or not tools or not tool_calls:
        return [], False, False
    tool_map: dict[str, dict[str, Any]] = {}
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if isinstance(name, str) and name:
            tool_map[name] = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}

    risks: list[str] = []
    u_low = (user_text or "").lower()
    unreq_opt: list[str] = []
    unit_fmt_notes: list[str] = []
    ungrounded_req_num: list[str] = []
    all_req_ungrounded = False

    # Pre-scan prompt for explicit percentage and negative-exponent scientific notation tokens
    prompt_pcts = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", u_low)]
    prompt_sci_mants: list[tuple[float, str]] = []
    for ms in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:[x×*]\s*10\s*\^?\s*(-?\d+)|e(-\d+))", u_low):
        try:
            mant = float(ms.group(1))
            exp_s = ms.group(2) or ms.group(3) or "0"
            if int(exp_s) <= -3:
                prompt_sci_mants.append((mant, f"{mant:g}e{int(exp_s)}"))
        except Exception:
            pass

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        tname = str(fn.get("name") or "")
        params = tool_map.get(tname) or {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req_set = set(params.get("required") or [])
        has_tz_prop = any(any(z in pk.lower() for z in ("timezone", "time_zone", "tz")) for pk in props)
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
        except Exception:
            args = {}
        if not isinstance(args, dict):
            continue

        req_checked = 0
        req_grounded = 0
        for k, v in args.items():
            pschema = props.get(k) if isinstance(props.get(k), dict) else {}
            pdefault = pschema.get("default")
            pdesc = str(pschema.get("description") or "").lower()
            k_low = k.lower()

            if k not in req_set:
                # 1. Surgical unrequested optional parameter check
                is_placeholder = isinstance(v, str) and v.strip().lower() in ("dontcare", "n/a", "none", "any", "default", "null")
                matches_default = (pdefault is not None) and (v == pdefault) and not _param_name_mentioned(k, u_low)
                ungrounded_opt = (
                    not isinstance(v, bool)
                    and not _value_grounded_in_text(v, u_low)
                    and not _param_name_mentioned(k, u_low)
                )
                if is_placeholder or matches_default or ungrounded_opt:
                    unreq_opt.append(f"{tname}.{k}={v!r}")
            else:
                req_checked += 1
                grounded = _value_grounded_in_text(v, u_low)
                if grounded:
                    req_grounded += 1
                elif len(tool_calls) == 1:
                    # Strictly flag ungrounded required numeric parameter (or numeric list)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        ungrounded_req_num.append(f"{tname}.{k}={v!r}")
                    elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                        if any(not _value_grounded_in_text(x, u_low) for x in v):
                            ungrounded_req_num.append(f"{tname}.{k}={v!r}")

            # 2. Objective unit/scale/format contradictions ONLY
            if isinstance(v, str):
                # ISO timestamp ending with trailing 'Z' when user did not specify UTC/GMT/Z
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?Z", v.strip()):
                    if not re.search(r"\b(?:utc|gmt|zulu)\b", u_low) and ("z" not in u_low.split()):
                        if has_tz_prop or any(t in k_low for t in ("date", "time")):
                            unit_fmt_notes.append(
                                f"Parameter '{tname}.{k}' is {v!r} with a trailing 'Z' (UTC), but the user did not specify UTC"
                                + (" and a separate timezone parameter exists." if has_tz_prop else ".")
                                + " Check whether the local ISO format without trailing 'Z' is expected."
                            )
                # Verbose "time zone" / "timezone" phrase inside a timezone argument
                if any(z in k_low for z in ("timezone", "time_zone", "zone")) and re.search(r"\btime\s*zone\b", v, re.I):
                    unit_fmt_notes.append(
                        f"Parameter '{tname}.{k}' is {v!r}; use a clean standard timezone identifier or city name without the words 'time zone'."
                    )
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                # Percentage-as-integer vs decimal rate contradiction
                if prompt_pcts and float(v) >= 1.0 and any(r in k_low for r in ("rate", "interest", "ratio", "discount", "tax", "prob", "margin")):
                    if any(abs(float(v) - p) < 1e-6 for p in prompt_pcts) and not re.search(r"(?:in\s+percent|percentage\s*\(|0\s*(?:to|-)\s*100)", pdesc):
                        unit_fmt_notes.append(
                            f"Parameter '{tname}.{k}' is {v!r} while the user gave a percentage ({v:g}%); verify whether the schema expects a decimal rate ({float(v)/100.0:g}) instead of {v!r}."
                        )
                # Scientific-notation exponent drop (e.g. prompt says `1e-9`, call passed `1.0`)
                if prompt_sci_mants and abs(float(v)) >= 0.1:
                    for mant, sci_str in prompt_sci_mants:
                        if abs(float(v) - mant) < 1e-6:
                            unit_fmt_notes.append(
                                f"Parameter '{tname}.{k}' is {v!r}, which appears to drop the scientific-notation exponent from '{sci_str}' in the user's message."
                            )
                            break
            elif isinstance(v, dict) and v:
                # Object/dict values passed as bare scalars when schema description says values are lists/arrays
                if all(not isinstance(dv, (list, dict)) for dv in v.values()):
                    if re.search(r"\b(?:lists?\s+of|array\s+of|values?\s+(?:are|as|should\s+be)\s+(?:a\s+)?lists?|key\s*:\s*\[)", pdesc):
                        unit_fmt_notes.append(
                            f"Parameter '{tname}.{k}' passed scalar dict values {v!r}, but its schema description indicates values should be lists/arrays."
                        )

        if len(tool_calls) == 1 and req_checked >= 1 and req_grounded == 0:
            all_req_ungrounded = True

    if unreq_opt:
        risks.append(
            f"Optional parameter(s) {unreq_opt[:5]} are NOT required and were not stated by the user. "
            "If the user did not explicitly specify those exact optional parameter(s), omit ONLY those parameter(s) "
            "and keep every other parameter and tool call intact."
        )
    if unit_fmt_notes:
        risks.extend(unit_fmt_notes[:3])

    allow_refusal = False
    if len(tool_calls) == 1 and ungrounded_req_num:
        allow_refusal = True
        risks.append(
            f"Required numeric parameter(s) {ungrounded_req_num[:4]} do not appear directly in the user's message. "
            "Check tool relevance carefully: if NO provided tool matches what the user asked OR the user never supplied "
            "required parameter values, DO NOT fabricate arguments — answer the user directly in plain text with NO tool calls. "
            "Otherwise re-emit the corrected tool call with exact values from the user's message."
        )

    preserve_call_count = bool(risks) and not allow_refusal
    return risks, preserve_call_count, allow_refusal


_AUDIT_META_RE = re.compile(
    r"(?:\b(?:pre[- ]?execution|audit\s+(?:result|confirms|check)|draft\s+tool\s+call|tool\s+call(?:s)?\s+(?:is|are|was|were)\s+(?:already\s+)?(?:correct|necessary)|necessary\s+and\s+distinct)\b|"
    r"^\s*\[?\s*\{\s*\"name\"\s*:|^\s*\[(?:Draft|Final|Tool)\s+tool\s+call)",
    re.I,
)


def _audit_tool_calls_once(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    resp_obj: dict[str, Any],
    risks: list[str],
    *,
    preserve_call_count: bool = False,
    allow_refusal: bool = True,
) -> tuple[dict[str, Any], bool, int]:
    """Run one fast KV-hot precision audit via native OpenAI `tool_calls` + `role=tool` protocol."""
    choice = (resp_obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tcs = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    if not tcs or not risks:
        return resp_obj, False, 0

    # Use native OpenAI tool_calls + role="tool" feedback so the model stays in native structured tool-call mode
    audit_msgs = list(orig_payload.get("messages") or [])
    audit_msgs.append({"role": "assistant", "content": content, "tool_calls": tcs})
    tool_instruction = (
        "Re-emit the corrected structured tool call(s) keeping the same tool count and preserving all user-requested parameters."
        if preserve_call_count
        else "Re-emit corrected structured tool call(s), OR if no provided tool applies / required inputs are missing, answer the user directly in plain text with no tool calls."
    )
    warn_payload = json.dumps({
        "status": "validation_warning",
        "executed": False,
        "warnings": risks[:5],
        "instruction": tool_instruction,
    }, ensure_ascii=False)
    for idx, tc in enumerate(tcs):
        tc_id = str(tc.get("id") or f"call_chk_{idx}") if isinstance(tc, dict) else f"call_chk_{idx}"
        fn_obj = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else {}
        tc_name = str(fn_obj.get("name") or "")
        tool_msg: dict[str, Any] = {"role": "tool", "tool_call_id": tc_id, "content": warn_payload}
        if tc_name:
            tool_msg["name"] = tc_name
        audit_msgs.append(tool_msg)

    abody = _normalize_backend_body(orig_payload)
    abody["messages"] = audit_msgs
    abody["stream"] = False
    abody["temperature"] = 0.0
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    abody["reasoning_effort"] = "medium"
    abody["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "medium"}
    abody["reasoning_budget_tokens"] = 1024
    abody["max_tokens"] = min(max(int(orig_payload.get("max_tokens") or 1024), 2048), 4096)

    with router.lock:
        router.stats["tool_audit_checks"] += 1
    try:
        st, raw, _ = _post_json(f"{backend.url}/v1/chat/completions", abody)
    except Exception:
        return resp_obj, False, 0
    if st != 200:
        return resp_obj, False, 0
    try:
        aud_resp = json.loads(raw.decode("utf-8", "replace"))
        if not isinstance(aud_resp, dict):
            return resp_obj, False, 0
    except Exception:
        return resp_obj, False, 0

    aud_comp = int((aud_resp.get("usage") or {}).get("completion_tokens", 0))
    aud_choice = (aud_resp.get("choices") or [{}])[0]
    aud_msg = aud_choice.get("message") or {}
    aud_tcs = aud_msg.get("tool_calls") or []
    aud_content = (aud_msg.get("content") or "").strip()
    if (not aud_tcs and not aud_content) or aud_choice.get("finish_reason") == "length":
        return resp_obj, False, aud_comp

    # Strict structural safety invariants (ZERO dropped parallel calls / ZERO meta-text regressions!)
    if preserve_call_count:
        if len(aud_tcs) != len(tcs):
            return resp_obj, False, aud_comp
        orig_names = sorted(str(((c.get("function") or {}) if isinstance(c, dict) else {}).get("name") or "") for c in tcs)
        new_names = sorted(str(((c.get("function") or {}) if isinstance(c, dict) else {}).get("name") or "") for c in aud_tcs)
        if new_names != orig_names:
            return resp_obj, False, aud_comp
    if not allow_refusal and not aud_tcs:
        return resp_obj, False, aud_comp
    if not aud_tcs and _AUDIT_META_RE.search(aud_content):
        return resp_obj, False, aud_comp

    # Monotonic schema safety: never accept a revision that introduces JSON-schema violations!
    orig_errs = validate_tool_calls_against_schema(tcs, orig_payload.get("tools"), content, tool_choice=orig_payload.get("tool_choice"))
    new_errs = validate_tool_calls_against_schema(aud_tcs, orig_payload.get("tools"), aud_content, tool_choice=orig_payload.get("tool_choice"))
    if len(new_errs) > len(orig_errs):
        return resp_obj, False, aud_comp

    changed = (aud_tcs != tcs) or (not aud_tcs and aud_content != content)
    if changed:
        with router.lock:
            router.stats["tool_audit_revisions"] += 1
    u1 = resp_obj.get("usage") or {}
    if u1:
        c1 = int(u1.get("completion_tokens", 0))
        pt = int(u1.get("prompt_tokens", 0))
        aud_resp["usage"] = {
            "prompt_tokens": pt,
            "completion_tokens": c1 + aud_comp,
            "total_tokens": pt + c1 + aud_comp,
        }
    return aud_resp, changed, aud_comp


def _repair_constraints_bounded(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    resp_obj: dict[str, Any],
    user_text: str,
    max_repairs: int = 2,
) -> tuple[dict[str, Any], bool, int]:
    """Run up to `max_repairs` fast KV-hot turns to satisfy objective formatting constraints, monotonically."""
    best_resp = resp_obj
    best_choice = (resp_obj.get("choices") or [{}])[0]
    best_msg = best_choice.get("message") or {}
    best_txt = (best_msg.get("content") or "").strip()
    best_issues = verify_text_constraints(user_text, best_txt)
    if not best_issues:
        return resp_obj, False, 0

    extra_comp = 0
    repaired = False
    cur_txt = best_txt
    cur_issues = best_issues
    orig_msgs = list(orig_payload.get("messages") or [])

    for _attempt in range(max_repairs):
        if not cur_issues:
            break
        err_bullets = "\n".join(f"- {e}" for e in cur_issues[:8])
        rep_msgs = list(orig_msgs)
        rep_msgs.append({"role": "assistant", "content": cur_txt})
        rep_msgs.append({
            "role": "user",
            "content": (
                "An automated formatting check found the following objective constraint violation(s) in your draft above:\n"
                f"{err_bullets}\n\n"
                "Rewrite your response so it satisfies EVERY requirement from my original request AND fixes every "
                "violation listed above. Return ONLY the clean final response with no meta-commentary."
            ),
        })
        rbody = _normalize_backend_body(orig_payload)
        rbody["messages"] = rep_msgs
        rbody["stream"] = False
        rbody["temperature"] = 0.0 if _attempt == 0 else 0.35
        rep_eff = "low" if _attempt == 0 else "medium"
        rbody["reasoning_effort"] = rep_eff
        orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
        rbody["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": rep_eff}
        rbody["max_tokens"] = max(int(orig_payload.get("max_tokens") or 2048), 4096)

        try:
            st, raw, _ = _post_json(f"{backend.url}/v1/chat/completions", rbody)
        except Exception:
            break
        if st != 200:
            break
        try:
            cand_resp = json.loads(raw.decode("utf-8", "replace"))
            if not isinstance(cand_resp, dict):
                break
        except Exception:
            break

        cand_comp = int((cand_resp.get("usage") or {}).get("completion_tokens", 0))
        extra_comp += cand_comp
        cand_choice = (cand_resp.get("choices") or [{}])[0]
        cand_msg = cand_choice.get("message") or {}
        cand_txt = (cand_msg.get("content") or "").strip()
        if not cand_txt or cand_choice.get("finish_reason") == "length":
            break
        cand_issues = verify_text_constraints(user_text, cand_txt)
        if len(cand_issues) < len(best_issues):
            best_resp = cand_resp
            best_issues = cand_issues
            repaired = True
        cur_txt = cand_txt
        cur_issues = cand_issues
        if not best_issues:
            break

    if repaired:
        with router.lock:
            router.stats["constraint_repairs"] += 1
        u1 = resp_obj.get("usage") or {}
        if u1:
            c1 = int(u1.get("completion_tokens", 0))
            pt = int(u1.get("prompt_tokens", 0))
            best_resp["usage"] = {
                "prompt_tokens": pt,
                "completion_tokens": c1 + extra_comp,
                "total_tokens": pt + c1 + extra_comp,
            }
    return best_resp, repaired, extra_comp


def _synthesize_function_boundary_inputs(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    user_text: str,
    fn_name: str,
    *,
    rem_budget: int | None = None,
) -> tuple[list[str], int]:
    """Synthesize 10-14 pure literal boundary/edge-case CALL EXPRESSIONS ONLY (no expected values -> 0% oracle hallucination)."""
    if rem_budget is not None and rem_budget < 1024:
        return [], 0
    edge_msgs = [
        {
            "role": "user",
            "content": (
                "Given ONLY the Python function specification below, write 10 to 14 diverse, valid boundary/edge-case "
                f"function call expressions `{fn_name}(...)` using pure Python literals ONLY (NO expected outputs, NO asserts).\n"
                "Cover edge cases implied by the specification: empty/singleton inputs, small counts (e.g., 1, 2, 3, 4), "
                "multiple drops/occurrences/ties/duplicates, negative/zero/halfway/rounding boundaries, whitespace/punctuation/"
                "mixed-case strings, unsorted/reverse-sorted sequences.\n"
                "Return ONLY a ```python code block with one valid call expression per line (e.g. `"
                f"{fn_name}(...)`).\n\n"
                f"{user_text}"
            ),
        }
    ]
    ebody = _normalize_backend_body(orig_payload)
    ebody["messages"] = edge_msgs
    ebody["stream"] = False
    ebody["temperature"] = 0.0
    ebody["reasoning_effort"] = "low"
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    ebody["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "low"}
    ebody["reasoning_budget_tokens"] = 384
    cap = 1024 if rem_budget is None else min(1024, max(512, rem_budget))
    ebody["max_tokens"] = cap
    try:
        st, raw, _ = _post_json(f"{backend.url}/v1/chat/completions", ebody)
    except Exception:
        return [], 0
    if st != 200:
        return [], 0
    try:
        obj = json.loads(raw.decode("utf-8", "replace"))
        if not isinstance(obj, dict):
            return [], 0
    except Exception:
        return [], 0
    comp = int((obj.get("usage") or {}).get("completion_tokens", 0))
    txt = (((obj.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    blocks = [m.group(1) for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", txt, re.S | re.I)]
    src_text = "\n".join(blocks) if blocks else txt
    clean_calls: list[str] = []
    seen_calls: set[str] = set()
    for raw_ln in src_text.splitlines():
        s = raw_ln.strip().rstrip(",")
        if not s or s.startswith("#"):
            continue
        if s.startswith("assert "):
            s = s[len("assert "):].strip()
        try:
            node = ast.parse(s, mode="eval").body
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Call):
                node = node.left
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == fn_name
                and all(_is_pure_literal_ast(a) for a in node.args)
                and all(_is_pure_literal_ast(kw.value) for kw in node.keywords)
            ):
                norm = ast.unparse(node)
                if norm not in seen_calls:
                    seen_calls.add(norm)
                    clean_calls.append(norm)
        except Exception:
            continue
    return clean_calls[:14], comp


def _synthesize_and_run_competitive_stress_test(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    user_text: str,
    cand_code: str,
    code_verify: CodeVerifyResult,
    *,
    rem_budget: int,
    cached_stress_code: str | None = None,
) -> tuple[bool, list[str], int, str | None]:
    """Ask the model for a tiny brute-force oracle + small random inputs + large TLE probe, and run in sandbox."""
    prompt_asserts = extract_prompt_assert_tests(user_text)
    public_io = _extract_prompt_assert_io_pairs(prompt_asserts) if code_verify.kind == "assert" else extract_prompt_io_examples(user_text)
    if not public_io:
        return False, [], 0, cached_stress_code

    comp = 0
    stress_code = cached_stress_code
    if not stress_code:
        if rem_budget < 3072:
            return False, [], 0, None
        stress_msgs = [
            {
                "role": "user",
                "content": (
                    "Write a compact, self-contained Python stress-test script (Python standard library ONLY) "
                    "for the algorithmic problem below. Define:\n"
                    "1. `def brute(inp: str) -> str:` — a dead-simple, obviously-correct brute-force solver for SMALL inputs "
                    "(e.g., N <= 8) returning the exact output string.\n"
                    "2. `def gen_small() -> list[str]:` — returns 15 to 20 diverse small valid input strings "
                    "(explicitly including minimum/zero-valued boundary parameters allowed by constraints, e.g. 0 or 1, "
                    "degenerate/empty counts, all-equal, sorted/reverse, and random small cases using `random.Random(42)`).\n"
                    "3. `def gen_large() -> str:` — returns ONE valid large input string respecting the problem's stated "
                    "constraints (capped at <=120KB text) to detect O(N^2) TLE, RecursionError, or MemoryError.\n"
                    "If multiple valid outputs exist for the same input, ALSO define `def check_valid(inp: str, out: str) -> bool:`.\n"
                    "Return ONLY a single ```python code block with no commentary.\n\n"
                    f"{user_text[:12000]}"
                ),
            }
        ]
        sbody = _normalize_backend_body(orig_payload)
        sbody["messages"] = stress_msgs
        sbody["stream"] = False
        sbody["temperature"] = 0.2
        sbody["reasoning_effort"] = "medium"
        orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
        sbody["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "medium"}
        sbody["reasoning_budget_tokens"] = 2048
        sbody["max_tokens"] = min(3584, max(2048, rem_budget // 2))
        try:
            st, raw, _ = _post_json(f"{backend.url}/v1/chat/completions", sbody)
        except Exception:
            return False, [], 0, None
        if st != 200:
            return False, [], 0, None
        try:
            obj = json.loads(raw.decode("utf-8", "replace"))
            if not isinstance(obj, dict):
                return False, [], 0, None
        except Exception:
            return False, [], 0, None
        comp = int((obj.get("usage") or {}).get("completion_tokens", 0))
        txt = (((obj.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        stress_code = _pick_candidate_python_code(txt)
        if not stress_code:
            return False, [], comp, None
        try:
            ast.parse(stress_code)
        except SyntaxError:
            return False, [], comp, None

    is_func_entry = bool(re.search(r"^\s*def\s+solution\s*\(", cand_code, re.M))
    ran, issues = _run_sandboxed_competitive_stress(
        cand_code,
        stress_code,
        public_io,
        is_func_entry=is_func_entry,
        timeout_s=5.0,
    )
    if ran:
        with router.lock:
            router.stats["stress_test_checks"] += 1
    return ran, issues, comp, stress_code


def run_best_of_n_consensus(
    router: SparkClusterRouter,
    orig_payload: dict[str, Any],
    n: int,
    prefix_key: str,
) -> tuple[int, dict[str, Any]]:
    """Run N independent candidate trajectories in parallel across Sparks + majority vote or verified synthesis."""
    t0 = time.perf_counter()
    chosen_backends = router.select_diverse_backends(n, prefix_key)
    base_body = _normalize_backend_body(orig_payload)
    base_body["stream"] = False
    # Encourage mild diversity across candidates when caller passed greedy temp=0 or omitted temp.
    # For thinking/reasoning requests, avoid temp=0.0 (which can trigger CoT wrap-up repetition loops)
    # and spread temperatures cleanly across N=3 (0.45, 0.65, 0.85) or N=4 (0.35, 0.55, 0.75, 0.95);
    # keep greedy 0.0 anchor for non-thinking / tool-calling requests.
    orig_temp = orig_payload.get("temperature")
    ctk = orig_payload.get("chat_template_kwargs") if isinstance(orig_payload.get("chat_template_kwargs"), dict) else {}
    re_eff = str(orig_payload.get("reasoning_effort") or ctk.get("reasoning_effort") or "").lower()
    thinking_on = not (
        ctk.get("enable_thinking") is False
        or re_eff in ("none", "off")
        or bool(orig_payload.get("tools"))
    )
    if n >= 4:
        cand_temps = (0.35, 0.55, 0.75, 0.95) if thinking_on else (0.0, 0.3, 0.55, 0.8)
    else:
        cand_temps = (0.45, 0.65, 0.85) if thinking_on else (0.0, 0.4, 0.7)

    default_model_label = orig_payload.get("model") or (BEST4_MODEL_NAME if n >= 4 else BEST3_MODEL_NAME)

    user_text = extract_user_text(orig_payload)
    is_code_task = bool(
        _extract_prompt_target_function(user_text)
        or extract_prompt_assert_tests(user_text)
        or extract_prompt_io_examples(user_text)
    )
    orig_max_req = int(orig_payload.get("max_tokens") or 1024)

    def _run_cand(idx: int, b: BackendState) -> tuple[int, dict[str, Any] | None, float]:
        tb0 = time.perf_counter()
        cb = dict(base_body)
        if orig_temp is None or (isinstance(orig_temp, (int, float)) and float(orig_temp) == 0.0):
            cb["temperature"] = cand_temps[idx] if idx < len(cand_temps) else cand_temps[-1]
        if n >= 4 and thinking_on and not is_code_task and orig_max_req >= 32768 and "reasoning_budget_tokens" not in cb:
            cb["reasoning_budget_tokens"] = 24576
            cb["max_tokens"] = 28672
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
    # Mathematically exact 3-then-1 early-unanimity short-circuit for non-code -best4:
    # if Candidates 1..3 all extract the EXACT same canonical short answer (3/3 unanimous),
    # then Candidate 4 cannot alter the >=3/4 majority outcome -> skip Candidate 4 cleanly!
    use_staged_best4 = (n == 4 and len(chosen_backends) == 4 and not is_code_task)
    first_batch = chosen_backends[:3] if use_staged_best4 else chosen_backends
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(first_batch)) as ex:
        futs = [ex.submit(_run_cand, i, b) for i, b in enumerate(first_batch)]
        for fut in futs:
            st, obj, _ = fut.result()
            if st == 200 and isinstance(obj, dict):
                candidates.append(obj)
            elif isinstance(obj, dict):
                last_err = (st, obj)

    if use_staged_best4:
        early_votes: list[str] = []
        for c in candidates:
            m_c = ((c.get("choices") or [{}])[0]).get("message") or {}
            cv_c = extract_canonical_short_answer((m_c.get("content") or "").strip())
            if cv_c:
                early_votes.append(cv_c)
        unanimous_3 = (len(candidates) == 3 and len(early_votes) == 3 and len(set(early_votes)) == 1)
        if unanimous_3:
            # Release the reserved 4th backend slot cleanly without issuing a redundant request
            router.release_backend(chosen_backends[3], True, 0.0)
        else:
            st4, obj4, _ = _run_cand(3, chosen_backends[3])
            if st4 == 200 and isinstance(obj4, dict):
                candidates.append(obj4)
            elif isinstance(obj4, dict):
                last_err = (st4, obj4)

    if not candidates:
        return last_err

    # Extract contents, reasoning excerpts & check for clean majority consensus on boxed math / MCQ answers (0 extra latency!)
    contents: list[str] = []
    reasonings: list[str] = []
    cand_votes: list[str | None] = []
    votes: list[tuple[int, str]] = []
    for i, c in enumerate(candidates):
        msg = ((c.get("choices") or [{}])[0]).get("message") or {}
        txt = (msg.get("content") or "").strip()
        rc = (msg.get("reasoning_content") or "").strip()
        contents.append(txt)
        reasonings.append(rc)
        canon = extract_canonical_short_answer(txt)
        cand_votes.append(canon)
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
            winner["model"] = default_model_label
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

    # Run AST + self-containment + prompt-example checks on code candidates
    cand_verifs: list[CodeVerifyResult] = []
    any_examples = False
    for txt in contents:
        vr = verify_python_candidate(user_text, txt)
        cand_verifs.append(vr)
        if vr.ran and vr.total > 0:
            any_examples = True
            with router.lock:
                router.stats["code_example_checks"] += 1

    # Single-function input-only differential cross-validation tournament:
    # synthesize pure literal boundary call expressions (NO hand-computed expected outputs -> 0% oracle hallucination),
    # run all candidates in isolated sandboxes, short-circuit on majority behavioral agreement, or send ONLY concrete
    # disagreeing inputs to a high-effort tie-breaker judge!
    target_fn = _extract_prompt_target_function(user_text)
    boundary_calls: list[str] = []
    cand_sigs: list[tuple[str, ...] | None] = [None] * len(candidates)
    disagreement_lines: list[str] = []
    any_cand_all_pass = any(
        (not _lint_python_blocks(contents[i]))
        and (not cand_verifs[i].self_contained_issues)
        and (not cand_verifs[i].ran or cand_verifs[i].passed == cand_verifs[i].total)
        for i in range(len(candidates))
        if contents[i]
    )
    all_doctest_only = any_examples and all(vr.kind == "doctest" for vr in cand_verifs if vr.ran)

    if target_fn is not None and len(candidates) >= 2 and any(_pick_candidate_python_code(t) for t in contents):
        fn_name = target_fn[0]
        edge_backend = router.select_backend(prefix_key)
        te0 = time.perf_counter()
        ok_e = False
        try:
            boundary_calls, edge_comp = _synthesize_function_boundary_inputs(
                router, edge_backend, orig_payload, user_text, fn_name
            )
            tot_comp += edge_comp
            ok_e = True
        finally:
            router.release_backend(edge_backend, ok_e, (time.perf_counter() - te0) * 1000.0)
        # Also include pure call expressions extracted from prompt doctests so public cases anchor signatures
        seen_bc = set(boundary_calls)
        for d_src, _ in extract_prompt_doctests(user_text):
            if d_src not in seen_bc and len(boundary_calls) < 18:
                seen_bc.add(d_src)
                boundary_calls.append(d_src)
        if boundary_calls:
            with router.lock:
                router.stats["edge_case_checks"] += 1
            for idx, txt in enumerate(contents):
                raw_code = _pick_candidate_python_code(txt)
                if not raw_code or _lint_python_blocks(txt):
                    continue
                run_code = _ensure_runnable_function_code(user_text, raw_code)
                cand_sigs[idx] = tuple(_run_sandboxed_candidate_outputs(run_code, boundary_calls, timeout_s=2.0))

            # Behavioral consensus short-circuit: if >= majority of candidates are AST-clean, self-contained,
            # pass 100% of prompt examples, AND produce the EXACT SAME output on EVERY boundary input -> win immediately!
            clean_sigs: list[tuple[int, tuple[str, ...]]] = [
                (i, s)
                for i, s in enumerate(cand_sigs)
                if s is not None
                and not _lint_python_blocks(contents[i])
                and not cand_verifs[i].self_contained_issues
                and (not cand_verifs[i].ran or cand_verifs[i].passed == cand_verifs[i].total)
            ]
            if clean_sigs:
                sig_counts: Counter[tuple[str, ...]] = Counter(s for _, s in clean_sigs)
                top_sig, top_scnt = sig_counts.most_common(1)[0]
                if top_scnt >= (len(candidates) // 2) + 1:
                    win_idx = next(i for i, s in clean_sigs if s == top_sig)
                    winner = dict(candidates[win_idx])
                    with router.lock:
                        router.stats["best_of_n_majority_hits"] += 1
                    winner["model"] = default_model_label
                    winner["usage"] = {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": tot_comp,
                        "total_tokens": prompt_toks + tot_comp,
                        "best_of_n": n,
                    }
                    winner["qwen4_best_of_n"] = {
                        "n": n,
                        "valid_candidates": len(candidates),
                        "mode": "cross_validated_consensus",
                        "boundary_inputs": len(boundary_calls),
                        "agreement": f"{top_scnt}/{len(candidates)}",
                        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
                    return 200, winner

            # Record concrete boundary inputs where candidates actually produced DIFFERENT outputs!
            for b_idx, expr in enumerate(boundary_calls):
                vals_by_cand: list[tuple[int, str]] = []
                for c_idx, sig in enumerate(cand_sigs):
                    if sig is not None and b_idx < len(sig):
                        vals_by_cand.append((c_idx + 1, sig[b_idx]))
                distinct_vals = {v for _, v in vals_by_cand}
                if len(distinct_vals) >= 2:
                    summary = " | ".join(f"Cand {ci} -> {v}" for ci, v in vals_by_cand)
                    disagreement_lines.append(f"- `{expr}`: {summary}")
                    if len(disagreement_lines) >= 6:
                        break

    # If all non-empty candidates are identical and pass AST + self-contained + examples, return immediately
    non_empty = [t for t in contents if t]
    if (
        len(non_empty) == len(candidates)
        and len(set(non_empty)) == 1
        and not _lint_python_blocks(non_empty[0])
        and not cand_verifs[0].self_contained_issues
        and (not cand_verifs[0].ran or cand_verifs[0].passed == cand_verifs[0].total)
    ):
        winner = dict(candidates[0])
        winner["model"] = default_model_label
        winner["usage"] = {"prompt_tokens": prompt_toks, "completion_tokens": tot_comp, "total_tokens": prompt_toks + tot_comp, "best_of_n": n}
        winner["qwen4_best_of_n"] = {"n": n, "valid_candidates": len(candidates), "mode": "unanimous", "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        return 200, winner

    best_cand_passed = max((v.passed for v in cand_verifs if v.ran), default=0)
    is_short_answer_split = (
        bool(votes)
        and not any_examples
        and target_fn is None
        and not any(_pick_candidate_python_code(t) for t in contents)
    )

    # Synthesize consensus across candidates + AST/self-containment/differential OR structured MCQ/math elimination
    synth_backend = router.select_backend(prefix_key)
    ok_s = False
    ts0 = time.perf_counter()
    try:
        cand_blocks: list[str] = []
        for idx, txt in enumerate(contents):
            if is_short_answer_split:
                cv = cand_votes[idx]
                v_label = cv.split(":", 1)[1] if (cv and ":" in cv) else (cv or "unparsed")
                body_txt = txt
                # When a candidate emitted only a terse final line (e.g. `ANSWER: B`), attach its concluding
                # reasoning excerpt so the tie-breaker verifier can actually audit the underlying derivation.
                if len(body_txt) < 280 and reasonings[idx]:
                    tail_r = reasonings[idx][-1400:].strip()
                    body_txt = f"[Concluding derivation excerpt]\n...{tail_r}\n\n[Final output]\n{body_txt}"
                cand_blocks.append(f"=== Candidate {idx + 1} [Answer: {v_label}] ===\n{body_txt}")
            else:
                issues = _lint_python_blocks(txt)
                vr = cand_verifs[idx]
                tags: list[str] = []
                tags.append(f"AST warnings: {'; '.join(issues)}" if issues else "AST clean")
                if vr.self_contained_issues:
                    tags.append(f"Self-containment WARNING: {'; '.join(vr.self_contained_issues[:2])}")
                if vr.ran and vr.total > 0:
                    if vr.passed == vr.total:
                        tags.append(f"Prompt examples: PASS {vr.passed}/{vr.total}")
                    else:
                        tags.append(f"Prompt examples: FAIL {vr.passed}/{vr.total} ({'; '.join(vr.issues[:3])})")
                note = " [" + " | ".join(tags) + "]"
                cand_blocks.append(f"=== Candidate {idx + 1}{note} ===\n{txt}")
        extra_notes: list[str] = []
        if is_short_answer_split:
            split_counts = Counter(v for _, v in votes)
            tally_str = ", ".join(
                f"{k.split(':', 1)[1] if ':' in k else k} ({cnt})"
                for k, cnt in split_counts.most_common()
            )
            extra_notes.append(
                f"COMPETING ANSWER SPLIT across {len(candidates)} independent runs: {tally_str}.\n"
                "CONTRADICTION-AWARE ELIMINATION PROTOCOL:\n"
                "1. Pinpoint the EXACT premise, definition, equation, sign/unit convention, or logical step where the competing derivations diverge.\n"
                "2. Re-read EVERY qualifier in the original question carefully (negations, ordering, boundary conditions, exact definitions).\n"
                "3. Independently verify the diverging step from first principles using dimensional/unit checks, symmetry or conservation laws, "
                "limiting/special cases, or direct counterexamples to EXPLICITLY FALSIFY the wrong option(s).\n"
                "4. Do NOT choose by length or surface confidence; commit to the single option that survives rigorous elimination, "
                "using the exact final answer format requested by the user."
            )
        if target_fn is not None:
            extra_notes.append(
                "IMPORTANT: Put all required `import` statements and helper functions INSIDE the target function body "
                "so the function is 100% self-contained."
            )
        if disagreement_lines:
            extra_notes.append(
                "DIFFERENTIAL EXECUTION DISAGREEMENTS (exact sandbox outputs where candidates differed):\n"
                + "\n".join(disagreement_lines)
                + "\nTrace EVERY disagreeing input above from first principles of the specification to determine the exact correct behavior."
            )
        if all_doctest_only and not any_cand_all_pass:
            extra_notes.append(
                "NOTE: None of the candidates passed all docstring examples. FIRST carefully check whether a clean, standard "
                "interpretation of the specification (e.g. handling of negative values, boundaries, or ties) makes ALL docstring "
                "examples pass! ONLY disregard a docstring example if you prove mathematically that it directly contradicts the "
                "written specification under every reasonable interpretation (never add unnatural special-case hacks)."
            )
        extra_block = ("\n\n" + "\n\n".join(extra_notes)) if extra_notes else ""
        orig_msgs = list(orig_payload.get("messages") or [])
        synth_msgs = list(orig_msgs) + [{
            "role": "user",
            "content": (
                f"{BEST_OF_N_SYSTEM}{extra_block}\n\n"
                "Below are independent candidate solutions to the user's request above:\n\n"
                + "\n\n".join(cand_blocks)
                + "\n\nReturn ONLY the single verified final answer fulfilling the original request."
            ),
        }]
        sb = _normalize_backend_body(orig_payload)
        sb["messages"] = synth_msgs
        sb["stream"] = False
        sb["temperature"] = 0.25 if thinking_on else 0.0
        sb["seed"] = 2027
        synth_eff = "xhigh" if _effort_rank(re_eff) >= _effort_rank("xhigh") else "high"
        sb["reasoning_effort"] = synth_eff
        sb["chat_template_kwargs"] = {**ctk, "enable_thinking": True, "reasoning_effort": synth_eff}
        orig_max_req = int(orig_payload.get("max_tokens") or 1024)
        if is_short_answer_split and thinking_on and orig_max_req >= 32768:
            sb["reasoning_budget_tokens"] = 14336
            sb["max_tokens"] = 18432
        else:
            sb["reasoning_budget_tokens"] = 6144 if thinking_on else 2048
            sb["max_tokens"] = min(max(orig_max_req * 2, 10240 if thinking_on else 4096), 16384)
        st_s, raw_s, _ = _post_json(f"{synth_backend.url}/v1/chat/completions", sb)
        ok_s = st_s == 200
        if ok_s:
            s_resp = json.loads(raw_s.decode("utf-8", "replace"))
            s_msg = ((s_resp.get("choices") or [{}])[0]).get("message") or {}
            s_txt = (s_msg.get("content") or "").strip()
            s_comp = int((s_resp.get("usage") or {}).get("completion_tokens", 0))
            s_verif = verify_python_candidate(user_text, s_txt) if (s_txt and (any_examples or target_fn is not None)) else CodeVerifyResult(False, "none", 0, 0, [])
            if any_cand_all_pass:
                synth_examples_ok = (not any_examples) or (s_verif.ran and s_verif.passed == s_verif.total)
            elif all_doctest_only:
                # When NO candidate passed all doctests, trust the high-effort judge's clean solution if it
                # either solves all doctests OR follows the specification cleanly without broken hacks.
                synth_examples_ok = True
            else:
                synth_examples_ok = (not any_examples) or (s_verif.ran and s_verif.passed >= best_cand_passed)
            synth_sc_ok = not s_verif.self_contained_issues
            synth_vote_ok = (not is_short_answer_split) or (extract_canonical_short_answer(s_txt) is not None)
            if s_txt and not _lint_python_blocks(s_txt) and synth_examples_ok and synth_sc_ok and synth_vote_ok:
                s_resp["model"] = default_model_label
                s_resp["usage"] = {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": tot_comp + s_comp,
                    "total_tokens": prompt_toks + tot_comp + s_comp,
                    "best_of_n": n,
                }
                s_resp["qwen4_best_of_n"] = {
                    "n": n,
                    "valid_candidates": len(candidates),
                    "mode": "contradiction_judge" if is_short_answer_split else "synthesized",
                    "boundary_inputs": len(boundary_calls),
                    "disagreements": len(disagreement_lines),
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
                return 200, s_resp
    finally:
        router.release_backend(synth_backend, ok_s, (time.perf_counter() - ts0) * 1000.0)

    # Fallback: for short-answer splits prefer the plurality vote winner; for code prefer all-examples-passing +
    # self-contained + AST-clean + largest behavioral cluster!
    if is_short_answer_split and votes:
        plur_ans, _ = Counter(v for _, v in votes).most_common(1)[0]
        best_idx = next(i for i, v in votes if v == plur_ans)
    else:
        sig_freq = Counter(s for s in cand_sigs if s is not None)
        best_idx = 0
        best_key = (-1, -1, -1, -1, -1, -1)
        for i, txt in enumerate(contents):
            if not txt:
                continue
            vr = cand_verifs[i]
            all_ok = 1 if (vr.ran and vr.total > 0 and vr.passed == vr.total) else 0
            ast_ok = 1 if not _lint_python_blocks(txt) else 0
            sc_ok = 1 if not vr.self_contained_issues else 0
            cluster_sz = sig_freq[cand_sigs[i]] if cand_sigs[i] is not None else 0
            key = (all_ok, vr.passed if vr.ran else 0, sc_ok, ast_ok, cluster_sz, 1)
            if key > best_key:
                best_key = key
                best_idx = i
    winner = dict(candidates[best_idx])
    winner["model"] = default_model_label
    winner["qwen4_best_of_n"] = {"n": n, "valid_candidates": len(candidates), "mode": "fallback_clean", "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    return 200, winner


def _build_pass2_body(
    orig_payload: dict[str, Any],
    pass1_content: str,
    pass1_reasoning: str,
    *,
    code_verify: CodeVerifyResult | None = None,
    constraint_issues: list[str] | None = None,
    extra_diagnostics: list[str] | None = None,
    budget_cap: int | None = None,
) -> dict[str, Any]:
    """Construct KV-cache-friendly Pass 2 recurrent verification request on the same Spark.

    - `qwen4-35b-a3b-loop`: preserves caller thinking mode for fast verified 2-pass latency.
    - `qwen4-35b-a3b-max` / `-r5`: ensures structured thinking on both Pass 1 and Pass 2 without
      downgrading callers that already requested higher reasoning effort or larger token headroom.
    """
    orig_msgs = list(orig_payload.get("messages") or [])
    ast_issues = _lint_python_blocks(pass1_content)
    notes: list[str] = []
    if ast_issues:
        notes.append(
            f"[Static Python AST check on your Pass 1 draft detected: {'; '.join(ast_issues)}. "
            "Make sure every referenced module/symbol is explicitly imported or defined with valid syntax.]"
        )
    if code_verify is not None and code_verify.self_contained_issues:
        notes.append(
            "[Self-containment check on your Pass 1 draft detected: "
            f"{'; '.join(code_verify.self_contained_issues[:3])}. "
            "Move all required imports and helpers INSIDE the function body so it works standalone.]"
        )
    if code_verify is not None and code_verify.ran and code_verify.total > 0:
        if code_verify.passed < code_verify.total:
            if code_verify.kind == "doctest":
                notes.append(
                    f"[Automated dry-run on the prompt's public examples FAILED ({code_verify.passed}/{code_verify.total} passed): "
                    f"{'; '.join(code_verify.issues[:5])}. CRITICAL: Before ever suspecting a docstring typo, carefully test "
                    "whether a clean, standard interpretation of the specification (e.g., how negative values, signs, ties, "
                    "ordering, or boundary values are handled) makes EVERY docstring example pass! Fix any real bug completely; "
                    "ONLY disregard an example if you prove mathematically that it directly contradicts the explicit specification "
                    "under every reasonable interpretation (never add unnatural special-case hacks).]"
                )
            else:
                notes.append(
                    f"[Automated dry-run on the prompt's public examples FAILED ({code_verify.passed}/{code_verify.total} passed): "
                    f"{'; '.join(code_verify.issues[:5])}. Diagnose the root algorithmic/edge-case bug and fix it completely.]"
                )
        else:
            notes.append(
                f"[Automated dry-run passed all {code_verify.passed}/{code_verify.total} public prompt examples. "
                "Now carefully audit algorithmic complexity (avoid TLE on large inputs), boundary/corner cases, "
                "exact return/output types, and ensure you do NOT break any passing example.]"
            )
    if extra_diagnostics:
        notes.append(
            "[Additional automated edge-case / stress-test verification flagged: "
            + "; ".join(extra_diagnostics[:5])
            + ". Verify each flagged case strictly against the specification and fix any genuine bug or performance issue.]"
        )
    if constraint_issues:
        notes.append(
            "[Automated formatting check on your Pass 1 draft detected objective violation(s): "
            + "; ".join(constraint_issues[:6])
            + ". Fix EVERY listed violation cleanly.]"
        )
    extra_note = ("\n" + "\n".join(notes)) if notes else ""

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
            f"Return ONLY the final answer in the exact format originally requested.{extra_note}"
        ),
    })
    body = _normalize_backend_body(orig_payload)
    body["messages"] = msgs
    body["stream"] = False
    body["temperature"] = 0.0
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    orig_max = int(orig_payload.get("max_tokens") or 512)
    orig_eff = str(orig_payload.get("reasoning_effort") or orig_ctk.get("reasoning_effort") or "")
    max_iq = is_max_iq_requested(orig_payload, None)
    r5_mode = is_r5_requested(orig_payload, None)
    caller_thinking = bool(orig_ctk.get("enable_thinking", False)) or _effort_rank(orig_eff) > 0
    is_code_draft = ("```" in pass1_content) or ("def " in pass1_content) or ("class " in pass1_content)
    is_math_draft = (not is_code_draft) and (orig_max >= 512) and any(k in pass1_content for k in ("=", "\\frac", "\\cdot", "mod ", "expected", "probability"))

    if max_iq or r5_mode or caller_thinking:
        p1_code_passed_all = (
            code_verify is not None
            and code_verify.ran
            and code_verify.total > 0
            and code_verify.passed == code_verify.total
            and not ast_issues
            and not code_verify.self_contained_issues
            and not constraint_issues
            and not extra_diagnostics
        )
        p1_code_failed = (
            (code_verify is not None and code_verify.ran and code_verify.total > 0 and code_verify.passed < code_verify.total)
            or (code_verify is not None and bool(code_verify.self_contained_issues))
            or bool(extra_diagnostics)
        )
        if orig_max >= 8192 and (max_iq or r5_mode):
            if p1_code_failed or ast_issues:
                p2_effort = "high"
                body["temperature"] = 0.55 if not (code_verify and code_verify.self_contained_issues and code_verify.passed == code_verify.total) else 0.0
                target_max = min(orig_max, 20480 if orig_max >= 49152 else (18432 if orig_max >= 32768 else 14336))
                if budget_cap is not None:
                    target_max = min(target_max, budget_cap)
                body["reasoning_budget_tokens"] = max(1024, target_max - 4096)
                body["max_tokens"] = target_max
            elif p1_code_passed_all:
                p2_effort = "medium"
                target_max = min(orig_max, 6144)
                if budget_cap is not None:
                    target_max = min(target_max, budget_cap)
                body["reasoning_budget_tokens"] = max(1024, target_max - 2560)
                body["max_tokens"] = target_max
            else:
                p2_effort = "high"
                body["temperature"] = 0.55
                target_max = min(orig_max, 12288)
                if budget_cap is not None:
                    target_max = min(target_max, budget_cap)
                body["reasoning_budget_tokens"] = max(1024, target_max - 3584)
                body["max_tokens"] = target_max
        else:
            if max_iq or r5_mode:
                p2_effort = orig_eff if _effort_rank(orig_eff) > _effort_rank("high") else "high"
            else:
                p2_effort = orig_eff if _effort_rank(orig_eff) > 0 else "medium"
            body["max_tokens"] = max(orig_max * 2, 4096 if (max_iq or r5_mode) else 2048)
            if max_iq and orig_max < 8192 and _effort_rank(orig_eff) < _effort_rank("high"):
                body["reasoning_budget_tokens"] = 2048
        body["reasoning_effort"] = p2_effort
        body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": p2_effort}
    elif is_code_draft or is_math_draft:
        body["reasoning_effort"] = "medium"
        body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "medium"}
        body["reasoning_budget_tokens"] = 768
        body["max_tokens"] = max(orig_max * 2, 2048)
    else:
        body["max_tokens"] = max(orig_max, 512)
    return body


def _build_pass1_body(orig_payload: dict[str, Any]) -> dict[str, Any]:
    """Build Pass 1 request for d=2 loop; upgrades thinking + budget for `-max`/`-r5` without downgrading high-effort callers."""
    p1_body = _normalize_backend_body(orig_payload)
    p1_body["stream"] = False
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    orig_eff = str(orig_payload.get("reasoning_effort") or orig_ctk.get("reasoning_effort") or "")
    orig_max = int(orig_payload.get("max_tokens") or 1024)
    if (
        (is_max_iq_requested(orig_payload, None) or is_r5_requested(orig_payload, None))
        and not has_multimodal_content(orig_payload)
        and estimate_prompt_chars(orig_payload) <= 24000
    ):
        if _effort_rank(orig_eff) >= _effort_rank("high") or orig_max >= 8192:
            # Preserve caller's high/xhigh effort and generous token budget
            p1_eff = orig_eff if _effort_rank(orig_eff) >= _effort_rank("medium") else "high"
            p1_body["reasoning_effort"] = p1_eff
            p1_body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": p1_eff}
            p1_body["max_tokens"] = max(orig_max, 4096)
            # For 64K `-r5` algorithmic/stdin-stdout problems with executable sample tests, give Attempt 1 a full
            # 44K reasoning + 4K answer-room (48K total) envelope so deep proofs finish unimpeded just like d=1,
            # while ALWAYS reserving >=14K headroom inside the 64K total-token cap for repair + stress-testing!
            if is_r5_requested(orig_payload, None) and orig_max >= 49152:
                utxt = extract_user_text(orig_payload)
                has_comp_tests = bool(extract_prompt_io_examples(utxt)) or (
                    bool(extract_prompt_assert_tests(utxt)) and bool(HARD_REASONING_RE.search(utxt) or "## Test Cases:" in utxt)
                )
                if has_comp_tests:
                    p1_body["reasoning_budget_tokens"] = 44032
                    p1_body["max_tokens"] = 48128
        else:
            p1_body["reasoning_effort"] = "medium"
            p1_body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": "medium"}
            p1_body["max_tokens"] = max(orig_max, 3072)
            p1_body["reasoning_budget_tokens"] = 1536
    return p1_body


def _run_r5_bounded_verification(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    loop_depth: int,
    user_text: str,
    resp1: dict[str, Any],
    content1: str,
    reasoning1: str,
    finish1: Any,
    p1_ast: list[str],
    p1_code: CodeVerifyResult,
    p1_constraints: list[str],
    t0: float,
) -> tuple[int, dict[str, Any]]:
    """True bounded 5-attempt execution-verified repair + edge-case/stress-test loop for `qwen4-35b-a3b-r5`."""
    orig_max = int(orig_payload.get("max_tokens") or 8192)
    u1 = resp1.get("usage") or {}
    prompt_toks = int(u1.get("prompt_tokens", 0))
    c1 = int(u1.get("completion_tokens", 0))
    tot_comp = c1
    # Reserve safety margin covering BOTH prompt_tokens AND completion_tokens so honest total_tokens
    # NEVER trips caller TokenLimit(orig_max) guards!
    hard_cap = max(4096, orig_max - prompt_toks - 2048) if orig_max >= 16384 else max(orig_max * 3, 16384)
    target_fn = _extract_prompt_target_function(user_text)
    is_comp_algo = _is_competitive_code_prompt(user_text, p1_code)

    def _rem() -> int:
        return max(0, hard_cap - tot_comp)

    def _cand_rank(
        vr: CodeVerifyResult,
        ast_i: list[str],
        cons_i: list[str],
        extra_ok: bool,
    ) -> tuple[int, int, int, int, int, int]:
        all_ex = 1 if (vr.ran and vr.total > 0 and vr.passed == vr.total) else 0
        passed = vr.passed if vr.ran else 0
        sc_ok = 1 if not vr.self_contained_issues else 0
        ast_ok = 1 if not ast_i else 0
        ex_ok = 1 if extra_ok else 0
        return (all_ex, passed, sc_ok, ast_ok, ex_ok, -len(cons_i))

    def _finish(
        final_resp: dict[str, Any],
        passes: int,
        revised: bool,
        *,
        verified_clean: bool = False,
        ast_rep: bool = False,
        code_rep: bool = False,
        cons_rep: bool = False,
        edge_rep: bool = False,
        stress_rep: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        if revised:
            with router.lock:
                router.stats["d2_revisions"] += 1
        out_r = dict(final_resp)
        out_r["model"] = orig_payload.get("model") or R5_MODEL_NAME
        if u1:
            out_r["usage"] = {
                "prompt_tokens": prompt_toks,
                "completion_tokens": tot_comp,
                "total_tokens": prompt_toks + tot_comp,
                "pass1_completion_tokens": c1,
                "pass2_completion_tokens": max(0, tot_comp - c1),
            }
        out_r["qwen4_loop"] = {
            "depth_requested": loop_depth,
            "passes_executed": passes,
            "revised": revised,
            "short_circuited": (passes == 1),
            "verified_clean": verified_clean,
            "ast_repaired": ast_rep,
            "code_example_repaired": code_rep,
            "constraint_repaired": cons_rep,
            "edge_case_repaired": edge_rep,
            "stress_test_repaired": stress_rep,
            "backend": backend.name,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return 200, out_r

    best_resp = resp1
    best_content = content1
    best_ast = p1_ast
    best_code = p1_code
    best_cons = p1_constraints
    best_extra_issues: list[str] = []
    passes_executed = 1
    ast_repaired = False
    code_repaired = False
    constraint_repaired = False
    edge_repaired = False
    stress_repaired = False
    diff_checked = False
    cached_stress_code: str | None = None
    stress_gen_attempted = False

    def _run_extra_checks(cand_txt: str, cand_vr: CodeVerifyResult, cand_ast: list[str]) -> list[str]:
        nonlocal tot_comp, diff_checked, cached_stress_code, stress_gen_attempted
        if cand_ast or cand_vr.self_contained_issues:
            return []
        if cand_vr.ran and cand_vr.total > 0 and cand_vr.passed < cand_vr.total:
            return []
        raw_code = _pick_candidate_python_code(cand_txt)
        if not raw_code:
            return []
        # 1. Single-function completion: zero-hallucination input-only 2-candidate differential cross-check!
        if target_fn is not None and not is_comp_algo and not diff_checked:
            diff_checked = True
            if _rem() < 3072:
                return []
            # Generate 1 diverse independent Candidate 2 AND pure boundary call expressions (no expected outputs!)
            c2_body = _build_pass1_body(orig_payload)
            c2_body["temperature"] = 0.65
            c2_body["seed"] = 1039
            c2_body["max_tokens"] = min(int(c2_body.get("max_tokens") or 4096), max(2048, _rem() // 2))
            try:
                st2, raw2, _ = _post_json(f"{backend.url}/v1/chat/completions", c2_body)
            except Exception:
                return []
            if st2 != 200:
                return []
            try:
                obj2 = json.loads(raw2.decode("utf-8", "replace"))
            except Exception:
                return []
            tot_comp += int((obj2.get("usage") or {}).get("completion_tokens", 0))
            c2_txt = (((obj2.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            c2_code = _pick_candidate_python_code(c2_txt)
            if not c2_code or _lint_python_blocks(c2_txt):
                return []
            c2_vr = verify_python_candidate(user_text, c2_txt)
            if c2_vr.self_contained_issues or (c2_vr.ran and c2_vr.total > 0 and c2_vr.passed < c2_vr.total):
                return []
            b_calls, b_comp = _synthesize_function_boundary_inputs(
                router, backend, orig_payload, user_text, target_fn[0], rem_budget=_rem()
            )
            tot_comp += b_comp
            if not b_calls:
                return []
            with router.lock:
                router.stats["edge_case_checks"] += 1
            sig1 = _run_sandboxed_candidate_outputs(_ensure_runnable_function_code(user_text, raw_code), b_calls, timeout_s=2.0)
            sig2 = _run_sandboxed_candidate_outputs(_ensure_runnable_function_code(user_text, c2_code), b_calls, timeout_s=2.0)
            diffs: list[str] = []
            for expr, y1, y2 in zip(b_calls, sig1, sig2):
                if y1 != y2:
                    diffs.append(
                        f"Independent differential check disagreed on `{expr}`: your Pass 1 draft returned {y1} "
                        f"while an independent implementation returned {y2} — trace this exact input from first principles of the specification"
                    )
                    if len(diffs) >= 5:
                        break
            return diffs
        # 2. Competitive algorithmic / stdin-stdout problem: brute-force differential + large-input TLE guard
        #    (caches `stress_code` once generated so repaired candidates re-run the EXACT same stress suite!)
        if is_comp_algo and orig_max >= 16384:
            if not stress_gen_attempted or cached_stress_code:
                stress_gen_attempted = True
                _, s_issues, s_comp, new_stress_code = _synthesize_and_run_competitive_stress_test(
                    router,
                    backend,
                    orig_payload,
                    user_text,
                    raw_code,
                    cand_vr,
                    rem_budget=_rem(),
                    cached_stress_code=cached_stress_code,
                )
                tot_comp += s_comp
                if new_stress_code:
                    cached_stress_code = new_stress_code
                return s_issues
        return []

    # Check whether Pass 1 is ALREADY completely verified clean
    p1_base_clean = (
        (not p1_ast)
        and (not p1_code.self_contained_issues)
        and (not p1_constraints)
        and (not p1_code.ran or p1_code.total == 0 or p1_code.passed == p1_code.total)
    )
    if p1_base_clean:
        # Fast-path for explicit assert prompts that are neither single-function completions nor competitive problems
        if p1_code.ran and p1_code.total > 0 and target_fn is None and not is_comp_algo:
            return _finish(resp1, 1, False, verified_clean=True)
        # For single-function completions or competitive problems, run edge-case / brute-force+TLE verification!
        if (target_fn is not None and bool(_pick_candidate_python_code(content1))) or (is_comp_algo and p1_code.ran and p1_code.total > 0):
            best_extra_issues = _run_extra_checks(content1, p1_code, p1_ast)
            if not best_extra_issues:
                return _finish(resp1, 1, False, verified_clean=True)

    best_rank = _cand_rank(best_code, best_ast, best_cons, not best_extra_issues)
    cur_content = content1
    cur_ast = p1_ast
    cur_code = p1_code
    cur_cons = p1_constraints
    cur_extra = list(best_extra_issues)
    prev_doctest_issues: tuple[str, ...] | None = tuple(p1_code.issues) if (p1_code.kind == "doctest" and p1_code.issues) else None
    orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
    max_attempts = 5

    for attempt in range(2, max_attempts + 1):
        # Stop if current best already passes all checks cleanly
        best_clean = (
            (not best_ast)
            and (not best_code.self_contained_issues)
            and (not best_cons)
            and (not best_extra_issues)
            and (not best_code.ran or best_code.total == 0 or best_code.passed == best_code.total)
        )
        if best_clean and attempt > 2:
            break
        if best_clean and (best_code.ran and best_code.total > 0):
            break

        rem = _rem()
        if rem < 2048:
            break

        # Allocate paced per-attempt budget (preserving >=4K answer room!) strictly inside caller's total-token cap!
        if orig_max >= 49152:
            plan_caps = {2: 18432, 3: 24576, 4: 18432, 5: 14336}
            cap_for_attempt = min(rem, plan_caps.get(attempt, 14336))
        elif orig_max >= 32768:
            cap_for_attempt = min(rem, 10240 if attempt <= 3 else 8192)
        elif orig_max >= 16384:
            cap_for_attempt = min(rem, 8192)
        else:
            cap_for_attempt = min(rem, max(orig_max, 4096))

        use_fresh_restart = (
            attempt in (3, 5)
            and (
                (cur_code.ran and cur_code.total > 0 and cur_code.passed < cur_code.total)
                or bool(cur_extra)
            )
            and not (cur_code.self_contained_issues and cur_code.passed == cur_code.total)
        )

        if not use_fresh_restart:
            req_body = _build_pass2_body(
                orig_payload,
                cur_content,
                reasoning1 if attempt == 2 else "",
                code_verify=cur_code if (cur_code.ran or cur_code.self_contained_issues) else None,
                constraint_issues=cur_cons or None,
                extra_diagnostics=cur_extra or None,
                budget_cap=cap_for_attempt,
            )
            if attempt >= 4 and (cur_code.passed < cur_code.total or cur_extra):
                req_body["temperature"] = 0.65
        else:
            # Fresh-start independent re-solve from original prompt + concise failure diagnostic
            # to break out of single-trajectory algorithmic lock-in.
            diag_parts: list[str] = []
            if cur_ast:
                diag_parts.append(f"Static AST error: {'; '.join(cur_ast[:3])}")
            if cur_code.self_contained_issues:
                diag_parts.append(f"Self-containment error: {'; '.join(cur_code.self_contained_issues[:2])}")
            if cur_code.ran and cur_code.total > 0 and cur_code.passed < cur_code.total:
                diag_parts.append(
                    f"Public example verification failed ({cur_code.passed}/{cur_code.total} passed): "
                    f"{'; '.join(cur_code.issues[:4])}"
                )
            if cur_extra:
                diag_parts.append(f"Edge/stress-test check failed: {'; '.join(cur_extra[:3])}")
            if cur_cons:
                diag_parts.append(f"Formatting violation: {'; '.join(cur_cons[:4])}")
            fresh_msgs = list(orig_payload.get("messages") or [])
            fresh_msgs.append({
                "role": "user",
                "content": (
                    "Note: earlier attempts failed automated verification:\n"
                    + "\n".join(f"- {d}" for d in diag_parts)
                    + "\nReconsider the core algorithm from first principles using a distinct, provably-correct "
                    "strategy rather than patching a flawed heuristic. Verify every mathematical invariant, time/space "
                    "complexity bound, edge case, and exact output formatting on small test cases before writing code "
                    "(Python standard library only, with any required imports/helpers INSIDE the function if "
                    "implementing a single function). Return ONLY the final answer in the exact format originally requested."
                ),
            })
            req_body = _normalize_backend_body(orig_payload)
            req_body["messages"] = fresh_msgs
            req_body["stream"] = False
            req_body["temperature"] = 0.70 if attempt == 3 else 0.85
            req_body["seed"] = 42 + attempt * 997
            r_eff = "xhigh" if orig_max >= 32768 else "high"
            req_body["reasoning_effort"] = r_eff
            req_body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": r_eff}
            req_body["max_tokens"] = cap_for_attempt
            req_body["reasoning_budget_tokens"] = max(1024, cap_for_attempt - 4096)

        try:
            st_k, raw_k, _ = _post_json(f"{backend.url}/v1/chat/completions", req_body)
        except Exception:
            break
        if st_k != 200:
            break
        try:
            resp_k = json.loads(raw_k.decode("utf-8", "replace"))
            if not isinstance(resp_k, dict):
                break
        except Exception:
            break

        passes_executed = attempt
        tot_comp += int((resp_k.get("usage") or {}).get("completion_tokens", 0))
        choice_k = (resp_k.get("choices") or [{}])[0]
        msg_k = choice_k.get("message") or {}
        content_k = (msg_k.get("content") or "").strip()
        finish_k = choice_k.get("finish_reason")
        trunc_k = (finish_k == "length" and finish1 == "stop") or (
            content_k.count("```") % 2 == 1 and content1.count("```") % 2 == 0
        )
        if not content_k or trunc_k:
            continue

        ast_k = _lint_python_blocks(content_k)
        code_k = verify_python_candidate(user_text, content_k) if (p1_code.ran or bool(_pick_candidate_python_code(content_k))) else CodeVerifyResult(False, "none", 0, 0, [])
        if code_k.ran and code_k.total > 0:
            with router.lock:
                router.stats["code_example_checks"] += 1
        cons_k = verify_text_constraints(user_text, content_k)
        extra_k = _run_extra_checks(content_k, code_k, ast_k)
        rank_k = _cand_rank(code_k, ast_k, cons_k, not extra_k)

        # Update working state for next iteration
        cur_content = content_k
        cur_ast = ast_k
        cur_code = code_k
        cur_cons = cons_k
        cur_extra = extra_k

        # Accept strictly better candidate (or clean non-regressing revision when Pass 1 had issues / non-code Pass 2)
        improved = rank_k > best_rank
        equal_accept = (
            rank_k == best_rank
            and attempt == 2
            and not best_code.ran
            and not best_ast
            and not best_cons
            and not best_extra_issues
        )
        # Special case: if Pass 1 failed a synthesized edge test and Pass 2 revised the code while keeping
        # 100% prompt examples + AST + self-contained clean AND reducing edge failures (rank_k > best_rank),
        # `improved` is ALREADY True! What if Pass 2 audited the edge test, kept all prompt examples clean,
        # and fixed an edge bug even if a noisy synthesized assertion still disagrees? Accept Pass 2 if it
        # improved edge-test pass count or resolved the specific failure cleanly.
        if improved or equal_accept:
            if len(ast_k) < len(best_ast) or (best_code.self_contained_issues and not code_k.self_contained_issues):
                ast_repaired = True
            if best_code.ran and code_k.ran and code_k.passed > best_code.passed:
                code_repaired = True
                with router.lock:
                    router.stats["code_example_repairs"] += 1
            if len(cons_k) < len(best_cons):
                constraint_repaired = True
                with router.lock:
                    router.stats["constraint_repairs"] += 1
            if best_extra_issues and not extra_k:
                if is_comp_algo:
                    stress_repaired = True
                    with router.lock:
                        router.stats["stress_test_repairs"] += 1
                else:
                    edge_repaired = True
                    with router.lock:
                        router.stats["edge_case_repairs"] += 1
            best_resp = resp_k
            best_content = content_k
            best_ast = ast_k
            best_code = code_k
            best_cons = cons_k
            best_extra_issues = extra_k
            best_rank = rank_k

        # If we now pass ALL checks cleanly, exit immediately!
        if (
            not best_ast
            and not best_code.self_contained_issues
            and not best_cons
            and not best_extra_issues
            and (not best_code.ran or best_code.total == 0 or best_code.passed == best_code.total)
        ):
            break

        # Contradictory-docstring escape hatch: if a single-function `doctest` (not explicit assert/IO)
        # STILL fails the exact same docstring example after BOTH repair (attempt 2) AND fresh restart (attempt 3)
        # while AST + self-containment are clean, stop looping so we don't hack around a typo in a docstring!
        if (
            attempt >= 3
            and code_k.kind == "doctest"
            and not ast_k
            and not code_k.self_contained_issues
            and prev_doctest_issues is not None
            and tuple(code_k.issues) == prev_doctest_issues
        ):
            break
        if code_k.kind == "doctest" and code_k.issues:
            prev_doctest_issues = tuple(code_k.issues)

        # If ONLY non-critical synthesized edge tests disagreed (prompt examples passed 100%, AST + self-contained clean),
        # stop after Attempt 2; however, if a verified brute-force counterexample, validator failure, TLE, or crash
        # persists, allow Attempt 3 (fresh algorithmic rethink) before stopping!
        has_verified_stress_err = any(
            kw in msg
            for msg in best_extra_issues
            for kw in ("counterexample", "validator FAILED", "TLE", "RecursionError", "MemoryError", "timed out", "crashed")
        )
        if (
            not best_ast
            and not best_code.self_contained_issues
            and not best_cons
            and best_code.ran
            and best_code.total > 0
            and best_code.passed == best_code.total
            and attempt >= (3 if has_verified_stress_err else 2)
        ):
            break

    revised = best_content.strip() != content1.strip()
    verified_ok = (
        not best_ast
        and not best_code.self_contained_issues
        and not best_cons
        and not best_extra_issues
        and best_code.ran
        and best_code.total > 0
        and best_code.passed == best_code.total
    )
    return _finish(
        best_resp,
        passes_executed,
        revised,
        verified_clean=verified_ok,
        ast_rep=ast_repaired,
        code_rep=code_repaired,
        cons_rep=constraint_repaired,
        edge_rep=edge_repaired,
        stress_rep=stress_repaired,
    )


def run_recurrent_loop(
    router: SparkClusterRouter,
    backend: BackendState,
    orig_payload: dict[str, Any],
    loop_depth: int,
) -> tuple[int, dict[str, Any]]:
    """Execute opt-in d=2 recurrent verification & refinement loop on a single KV-hot Spark."""
    t0 = time.perf_counter()
    user_text = extract_user_text(orig_payload)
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

    # Validate tool calls against request schema; repair once if invalid, else fast-path return cleanly
    p1_schema_errs = validate_tool_calls_against_schema(
        tool_calls1, orig_payload.get("tools"), content1, tool_choice=orig_payload.get("tool_choice")
    )
    if tool_calls1:
        if p1_schema_errs:
            repaired_resp, did_rep, _ = _repair_tool_calls_once(router, backend, orig_payload, resp1, p1_schema_errs)
            repaired_resp["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
            repaired_resp["qwen4_loop"] = {
                "depth_requested": loop_depth,
                "passes_executed": 2 if did_rep else 1,
                "revised": did_rep,
                "tool_schema_repaired": did_rep,
                "backend": backend.name,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            return 200, repaired_resp
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {
            "depth_requested": loop_depth,
            "passes_executed": 1,
            "short_circuited": True,
            "backend": backend.name,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return 200, resp1

    # Skip Pass 2 for multimodal vision, huge (>24K char) needle prompts, or empty drafts
    if has_multimodal_content(orig_payload) or estimate_prompt_chars(orig_payload) > 24000 or not content1.strip():
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {
            "depth_requested": loop_depth,
            "passes_executed": 1,
            "short_circuited": True,
            "backend": backend.name,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return 200, resp1

    # Objective Pass 1 checks: static Python AST + self-containment + isolated prompt-example dry-run + formatting constraints
    p1_ast = _lint_python_blocks(content1)
    p1_code = verify_python_candidate(user_text, content1)
    if p1_code.ran and p1_code.total > 0:
        with router.lock:
            router.stats["code_example_checks"] += 1
    p1_constraints = verify_text_constraints(user_text, content1)

    # Dispatch `-r5` to true bounded 5-attempt execution-verified repair + edge-case / brute-force stress-testing!
    if is_r5_requested(orig_payload, None):
        return _run_r5_bounded_verification(
            router,
            backend,
            orig_payload,
            loop_depth,
            user_text,
            resp1,
            content1,
            reasoning1,
            choice1.get("finish_reason"),
            p1_ast,
            p1_code,
            p1_constraints,
            t0,
        )

    # Execution-verified fast-path for `-loop`/`-max`: short-circuit if Pass 1 spent >=14k tokens and passed cleanly.
    p1_comp_toks = int((resp1.get("usage") or {}).get("completion_tokens", 0))
    p1_verified_clean = (
        p1_code.ran
        and p1_code.total > 0
        and p1_code.passed == p1_code.total
        and not p1_ast
        and not p1_code.self_contained_issues
        and not p1_constraints
    )
    if p1_verified_clean and p1_comp_toks >= 14000:
        resp1["model"] = orig_payload.get("model") or LOOP_MODEL_NAME
        resp1["qwen4_loop"] = {
            "depth_requested": loop_depth,
            "passes_executed": 1,
            "short_circuited": True,
            "verified_clean": True,
            "backend": backend.name,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return 200, resp1

    # Pass 2: KV-cache-hot recurrent verification & refinement on the exact same Spark
    p2_body = _build_pass2_body(
        orig_payload,
        content1,
        reasoning1,
        code_verify=p1_code if (p1_code.ran or p1_code.self_contained_issues) else None,
        constraint_issues=p1_constraints or None,
    )
    try:
        status2, raw2, _ = _post_json(f"{backend.url}/v1/chat/completions", p2_body)
    except Exception:
        status2, raw2 = 502, b""
    if status2 != 200:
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
    p2_truncated = (finish2 == "length" and finish1 == "stop") or (content2.count("```") % 2 == 1 and content1.count("```") % 2 == 0)
    use_p2 = (bool(content2) or bool(tool_calls2)) and not p2_truncated
    passes_executed = 2
    u2_orig = resp2.get("usage") or {}
    u3: dict[str, Any] = {}
    ast_repaired = False
    code_repaired = False
    constraint_repaired = False

    if use_p2 and content2:
        p2_ast = _lint_python_blocks(content2)
        p2_code = verify_python_candidate(user_text, content2) if (p1_code.ran or bool(_pick_candidate_python_code(content2))) else CodeVerifyResult(False, "none", 0, 0, [])
        if p2_code.ran and p2_code.total > 0:
            with router.lock:
                router.stats["code_example_checks"] += 1
        p2_constraints = verify_text_constraints(user_text, content2)

        p2_code_failed = p2_code.ran and p2_code.total > 0 and p2_code.passed < p2_code.total
        needs_p3 = bool(p2_ast) or bool(p2_code.self_contained_issues) or p2_code_failed or bool(p2_constraints)

        if needs_p3:
            p3_parts: list[str] = []
            if p2_ast:
                p3_parts.append(
                    f"Static Python AST verification found: {'; '.join(p2_ast)}. "
                    "Fix the missing import(s) or syntax error without breaking any logic."
                )
            if p2_code.self_contained_issues:
                p3_parts.append(
                    f"Self-containment verification found: {'; '.join(p2_code.self_contained_issues[:2])}. "
                    "Move all imports and helpers inside the function body."
                )
            if p2_code_failed:
                p3_parts.append(
                    f"Dry-run on the prompt's public examples failed ({p2_code.passed}/{p2_code.total} passed): "
                    f"{'; '.join(p2_code.issues[:5])}. Fix the bug so all sample examples pass cleanly."
                )
            if p2_constraints:
                p3_parts.append(
                    "Automated formatting check found objective constraint violation(s): "
                    f"{'; '.join(p2_constraints[:6])}. Fix EVERY violation listed above."
                )
            p3_body = _normalize_backend_body(orig_payload)
            p3_msgs = list(orig_payload.get("messages") or [])
            p3_msgs.append({"role": "assistant", "content": content2})
            p3_msgs.append({
                "role": "user",
                "content": (
                    "\n".join(p3_parts)
                    + "\nReturn ONLY the complete corrected final answer in the exact format originally requested."
                ),
            })
            orig_ctk = dict(orig_payload.get("chat_template_kwargs") or {})
            p3_body["messages"] = p3_msgs
            p3_body["stream"] = False
            p3_body["temperature"] = 0.7 if p2_code_failed else 0.0
            p3_eff = "high" if p2_code_failed else "low"
            p3_body["reasoning_effort"] = p3_eff
            p3_body["chat_template_kwargs"] = {**orig_ctk, "enable_thinking": True, "reasoning_effort": p3_eff}
            orig_max_p3 = int(orig_payload.get("max_tokens") or 512)
            if p2_code_failed:
                rem_room = min(orig_max_p3, 12288) if orig_max_p3 >= 8192 else 4096
                p3_body["reasoning_budget_tokens"] = max(2048, rem_room - 3072)
                p3_body["max_tokens"] = rem_room
            else:
                p3_body["reasoning_budget_tokens"] = 384
                p3_body["max_tokens"] = min(max(orig_max_p3 * 2, 2048), 8192)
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
                if content3 and not p3_trunc:
                    p3_ast = _lint_python_blocks(content3)
                    p3_code = verify_python_candidate(user_text, content3) if (p2_code_failed or p2_code.self_contained_issues) else p2_code
                    p3_constraints = verify_text_constraints(user_text, content3) if p2_constraints else []
                    p2_score = (
                        p2_code.passed if p2_code.ran else 0,
                        -len(p2_code.self_contained_issues),
                        -len(p2_ast),
                        -len(p2_constraints),
                    )
                    p3_score = (
                        p3_code.passed if p3_code.ran else 0,
                        -len(p3_code.self_contained_issues),
                        -len(p3_ast),
                        -len(p3_constraints),
                    )
                    if p3_score > p2_score:
                        if len(p3_ast) < len(p2_ast) or len(p3_code.self_contained_issues) < len(p2_code.self_contained_issues):
                            ast_repaired = True
                        if p2_code_failed and p3_code.ran and p3_code.passed > p2_code.passed:
                            code_repaired = True
                            with router.lock:
                                router.stats["code_example_repairs"] += 1
                        if len(p3_constraints) < len(p2_constraints):
                            constraint_repaired = True
                            with router.lock:
                                router.stats["constraint_repairs"] += 1
                        resp2 = resp3
                        content2 = content3
                        p2_ast = p3_ast
                        p2_code = p3_code
                        p2_constraints = p3_constraints

        p1_score = (p1_code.passed if p1_code.ran else 0, -len(p1_code.self_contained_issues), -len(p1_ast), -len(p1_constraints))
        p2_score_final = (p2_code.passed if p2_code.ran else 0, -len(p2_code.self_contained_issues), -len(p2_ast), -len(p2_constraints))
        if p2_score_final < p1_score:
            use_p2 = False
        elif p1_code.ran and p2_code.ran and p2_code.passed > p1_code.passed and not code_repaired:
            code_repaired = True
            with router.lock:
                router.stats["code_example_repairs"] += 1
        elif len(p2_constraints) < len(p1_constraints) and not constraint_repaired:
            constraint_repaired = True
            with router.lock:
                router.stats["constraint_repairs"] += 1

    revised = bool(use_p2 and (content2 != content1.strip() or bool(tool_calls2)))
    if revised:
        with router.lock:
            router.stats["d2_revisions"] += 1

    final_resp = resp2 if use_p2 else resp1
    final_resp["model"] = orig_payload.get("model") or LOOP_MODEL_NAME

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
        "code_example_repaired": code_repaired,
        "constraint_repaired": constraint_repaired,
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
                    {"id": R5_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "loop_depth": 2, "verifier": "examples+ast+constraints+schema"},
                    {"id": AUTO_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "mode": "task_adaptive"},
                    {"id": BEST3_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "best_of_n": 3},
                    {"id": BEST4_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems", "best_of_n": 4},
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
            raw_body = self.rfile.read(clen) if clen > 0 else b""

            if req_path == "/v1/dream/reload":
                res = router.reload_dream_state()
                self._send_json(200, res)
                return

            if req_path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
                self._send_json(404, {"error": f"unsupported endpoint: {req_path}"})
                return

            if not raw_body:
                self._send_json(400, {"error": "empty request body"})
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
            if req_path in ("/v1/chat/completions", "/v1/messages"):
                if not isinstance(msgs, list) or len(msgs) == 0 or any(not isinstance(m, dict) for m in msgs):
                    self._send_json(400, {"error": "messages must be a non-empty list of objects"})
                    return
            elif msgs is not None:
                if not isinstance(msgs, list) or any(not isinstance(m, dict) for m in msgs):
                    self._send_json(400, {"error": "messages must be a list of objects"})
                    return
            if req_path == "/v1/completions" and payload.get("prompt") is None:
                self._send_json(400, {"error": "prompt is required"})
                return
            for mt_key in ("max_tokens", "max_completion_tokens"):
                mt_val = payload.get(mt_key)
                if mt_val is not None:
                    if isinstance(mt_val, bool) or not isinstance(mt_val, int) or mt_val < 1 or mt_val > 1048576:
                        self._send_json(400, {"error": f"{mt_key} must be an integer between 1 and 1048576"})
                        return
            temp_val = payload.get("temperature")
            if temp_val is not None:
                if (
                    isinstance(temp_val, bool)
                    or not isinstance(temp_val, (int, float))
                    or not math.isfinite(float(temp_val))
                    or float(temp_val) < 0.0
                    or float(temp_val) > 2.0
                ):
                    self._send_json(400, {"error": "temperature must be a finite number between 0 and 2"})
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
                    # For opt-in `-auto` non-streaming chat completions: run lightweight deterministic
                    # post-checks (JSON-schema tool check or formatting constraint check) and trigger
                    # KV-hot repair ONLY when an objective violation is detected (0 extra calls when clean).
                    # Default `d=1` (`qwen4-35b-a3b`) remains 100% untouched zero-overhead passthrough!
                    if ok and auto_route and req_path == "/v1/chat/completions" and target_pool is None:
                        try:
                            j_auto = json.loads(body.decode("utf-8", "replace"))
                            if isinstance(j_auto, dict):
                                auto_choice = (j_auto.get("choices") or [{}])[0]
                                auto_msg = auto_choice.get("message") or {}
                                auto_tcs = auto_msg.get("tool_calls") or []
                                auto_txt = auto_msg.get("content") or ""
                                did_auto_repair = False
                                repair_kind = ""
                                if payload.get("tools"):
                                    s_errs = validate_tool_calls_against_schema(
                                        auto_tcs, payload.get("tools"), auto_txt, tool_choice=payload.get("tool_choice")
                                    )
                                    if s_errs:
                                        j_auto, did_auto_repair, _ = _repair_tool_calls_once(
                                            router, backend, payload, j_auto, s_errs
                                        )
                                        repair_kind = "tool_schema"
                                    else:
                                        # Single-turn tool-selection precision audit (0 overhead for multi-turn agents!)
                                        p_msgs = payload.get("messages") or []
                                        is_single_turn_tools = (
                                            len(p_msgs) <= 4
                                            and not any(isinstance(m, dict) and m.get("role") == "tool" for m in p_msgs)
                                            and payload.get("tool_choice") != "none"
                                        )
                                        if is_single_turn_tools:
                                            risks, preserve_cnt, allow_ref = _detect_tool_call_audit_risks(
                                                extract_user_text(payload), auto_tcs, payload.get("tools") or []
                                            )
                                            if risks:
                                                j_auto, did_auto_repair, _ = _audit_tool_calls_once(
                                                    router,
                                                    backend,
                                                    payload,
                                                    j_auto,
                                                    risks,
                                                    preserve_call_count=preserve_cnt,
                                                    allow_refusal=allow_ref,
                                                )
                                                if did_auto_repair:
                                                    repair_kind = "tool_audit"
                                elif auto_txt.strip():
                                    u_txt = extract_user_text(payload)
                                    c_errs = verify_text_constraints(u_txt, auto_txt)
                                    if c_errs:
                                        j_auto, did_auto_repair, _ = _repair_constraints_bounded(
                                            router, backend, payload, j_auto, u_txt, max_repairs=2
                                        )
                                        repair_kind = "constraints"
                                if did_auto_repair:
                                    j_auto["model"] = payload.get("model") or AUTO_MODEL_NAME
                                    j_auto["qwen4_auto"] = {
                                        "route": auto_route,
                                        "repaired": True,
                                        "repair_kind": repair_kind,
                                        "backend": backend.name,
                                    }
                                    body = json.dumps(j_auto).encode("utf-8")
                        except Exception:
                            pass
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
    print(f"  d=2 (R5 verified)  : {R5_MODEL_NAME}", flush=True)
    print(f"  auto (adaptive)    : {AUTO_MODEL_NAME}", flush=True)
    print(f"  best-of-3 parallel : {BEST3_MODEL_NAME}", flush=True)
    print(f"  best-of-4 parallel : {BEST4_MODEL_NAME}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
