#!/usr/bin/env python3
"""30-Check Extended Hard Programmatic Intelligence Gauntlet (zero overlap with 51-check suite).

Tests:
  - 8 hard edge-case algorithms (live Python execution)
  - 8 competition math problems (exact integer / reduced fraction)
  - 6 deep systems/ML MCQs
  - 8 strict format / lipogram / exact-word-count constraint checks

Usage:
  python3 bench/bench_hard_intel_30.py --url http://127.0.0.1:8080/v1/chat/completions --model qwen4-35b-a3b-max
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path


def ask(url: str, model: str, prompt: str, max_tokens: int = 1024, thinking: bool = False) -> tuple[str, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "high" if thinking else "none",
        "chat_template_kwargs": {"enable_thinking": thinking, "reasoning_effort": "high" if thinking else "none"},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as r:
        obj = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = ((obj.get("choices") or [{}])[0]).get("message") or {}
    return (msg.get("content") or "").strip(), dt


def strip_code(txt: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, re.S)
    return m.group(1) if m else txt


def run_py(code: str, test_src: str, timeout_s: int = 15) -> tuple[bool, str]:
    import signal

    def _on_alarm(_signum, _frame):
        raise TimeoutError(f"execution timed out after {timeout_s}s")

    ns: dict = {}
    has_alarm = hasattr(signal, "SIGALRM")
    prev = signal.signal(signal.SIGALRM, _on_alarm) if has_alarm else None
    try:
        if has_alarm:
            signal.alarm(timeout_s)
        exec(strip_code(code), ns)
        exec(test_src, ns)
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    finally:
        if has_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev)


CODE_TASKS = [
    (
        "hcode_regex_match",
        "Write a Python function `is_match(s: str, p: str) -> bool` supporting `.` (any single char) and `*` (zero or more of preceding element), matching the entire string. Return only Python code.",
        "assert is_match('aa','a') is False\nassert is_match('aa','a*') is True\nassert is_match('ab','.*') is True\nassert is_match('aab','c*a*b') is True\nassert is_match('mississippi','mis*is*p*.') is False\nassert is_match('','a*b*c*') is True\nassert is_match('ab','.*c') is False",
    ),
    (
        "hcode_median_sorted",
        "Write a Python function `find_median(a: list[int], b: list[int]) -> float` returning the median of two sorted integer lists in O(log(min(m,n))). Handle empty arrays, negatives, duplicates. Return only Python code.",
        "assert find_median([1,3],[2]) == 2.0\nassert find_median([1,2],[3,4]) == 2.5\nassert find_median([],[1]) == 1.0\nassert find_median([-5,-3,-1],[-2,0,2]) == -1.5\nassert find_median([2,2,2],[2,2]) == 2.0",
    ),
    (
        "hcode_alien_dict",
        "Write a Python function `alien_order(words: list[str]) -> str` returning a valid character order for a sorted alien dictionary, or `''` if invalid (including cycle OR longer word before its own prefix like ['abc','ab']). Return only Python code.",
        "r=alien_order(['wrt','wrf','er','ett','rftt'])\nassert r=='wertf', r\nassert alien_order(['z','x','z'])==''\nassert alien_order(['abc','ab'])==''\nr2=alien_order(['z','z'])\nassert r2=='z', r2",
    ),
    (
        "hcode_word_ladder",
        "Write a Python function `ladder_length(begin: str, end: str, word_list: list[str]) -> int` returning the number of words in the shortest single-letter transformation sequence from begin to end (1 if begin==end, 0 if impossible). Return only Python code.",
        "assert ladder_length('hit','cog',['hot','dot','dog','lot','log','cog'])==5\nassert ladder_length('hit','cog',['hot','dot','dog','lot','log'])==0\nassert ladder_length('same','same',['same'])==1",
    ),
    (
        "hcode_lfu_cache",
        "Write a Python class `LFUCache(capacity: int)` with `get(key: int) -> int` (-1 if missing) and `put(key: int, value: int) -> None` in O(1) average time, evicting least frequently used (LRU tie-break). Handle capacity==0 cleanly. Return only Python code.",
        "c=LFUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4\nc0=LFUCache(0); c0.put(1,1); assert c0.get(1)==-1",
    ),
    (
        "hcode_serialize_bt",
        "Write Python class `Node(val, left=None, right=None)` and functions `serialize(root) -> str` and `deserialize(data: str)` that round-trip any binary tree including empty tree and negative values. Return only Python code.",
        "def eq(a,b): return (a is None and b is None) or (a is not None and b is not None and a.val==b.val and eq(a.left,b.left) and eq(a.right,b.right))\nt=Node(-1, Node(2, None, Node(-3)), Node(4, Node(5), None))\nassert eq(t, deserialize(serialize(t)))\nassert deserialize(serialize(None)) is None",
    ),
    (
        "hcode_trapping_rain",
        "Write a Python function `trap(height: list[int]) -> int` computing total rainwater trapped by elevation map bars. Handle empty, 1-element, monotonic, and plateau cases. Return only Python code.",
        "assert trap([0,1,0,2,1,0,1,3,2,1,2,1])==6\nassert trap([4,2,0,3,2,5])==9\nassert trap([])==0\nassert trap([5])==0\nassert trap([3,3,3])==0\nassert trap([1,2,3,4])==0",
    ),
    (
        "hcode_min_window_sub",
        "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of s containing all characters of t (with multiplicities), or '' if none. Return only Python code.",
        "assert min_window('ADOBECODEBANC','ABC')=='BANC'\nassert min_window('a','a')=='a'\nassert min_window('a','aa')==''\nassert min_window('aaflslflsldkalskaaa','aaa')=='aaa'",
    ),
]

MATH_TASKS = [
    ("hmath_euler_totient", "Compute Euler's totient function phi(360). Give ONLY the final integer.", "96"),
    ("hmath_catalan_6", "Compute the 6th Catalan number C_6 = (1/7) * C(12, 6). Give ONLY the final integer.", "132"),
    ("hmath_modular_inv", "Find the unique integer x in [0, 999] such that 17 * x == 1 (mod 1000). Give ONLY the final integer.", "353"),
    ("hmath_inclusion_exclusion", "How many integers from 1 to 1000 inclusive are divisible by 2, 3, or 5? Give ONLY the final integer.", "734"),
    ("hmath_burnside", "Using Burnside's lemma, how many distinct necklaces of length 6 can be formed using 2 colors under cyclic rotations only (not reflections)? Give ONLY the final integer.", "14"),
    ("hmath_det_3x3", "Compute the exact determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [5, 1, 1]]. Give ONLY the final integer.", "-38"),
    ("hmath_prob_two_aces", "What is the probability of drawing two Aces in a row without replacement from a standard 52-card deck? Express as a reduced fraction a/b ONLY.", "1/221"),
    ("hmath_fib_mod", "With F_0=0, F_1=1, F_n=F_{n-1}+F_{n-2}, compute F_20 mod 97. Give ONLY the final integer.", "72"),
]

MCQ_TASKS = [
    ("hmcq_roce_gid", "In a 4-node switchless ConnectX-7 RoCEv2 ring where port f0 connects to rank+1 on subnet A and port f1 connects to rank-1 on subnet B, why does NCCL_IB_MERGE_NICS=1 cause connection timeouts?\nA) It disables GID index 3\nB) It fuses f0 and f1 into one virtual NIC and stripes QPs onto a port that has no link to that peer\nC) It forces PCIe Gen3 fallback\nD) It switches from Ring to Tree\nAnswer with ONLY the single letter A, B, C, or D.", "B"),
    ("hmcq_gdn_complexity", "In Qwen4-35B-A3B, Gated DeltaNet (linear attention) maintains a fixed-size state matrix per head during decode. What is its per-token decode memory bandwidth complexity with respect to sequence length L?\nA) O(L^2)\nB) O(L log L)\nC) O(1)\nD) O(sqrt(L))\nAnswer with ONLY the single letter A, B, C, or D.", "C"),
    ("hmcq_spec_accept", "In lossless speculative decoding with target distribution p(x) and draft distribution q(x), a draft token x is accepted with probability min(1, p(x)/q(x)). If rejected, from what distribution must the replacement token be sampled to guarantee the output matches p(x) exactly?\nA) Uniform over vocab\nB) q(x)\nC) norm(max(0, p(x) - q(x)))\nD) argmax p(x)\nAnswer with ONLY the single letter A, B, C, or D.", "C"),
    ("hmcq_nvfp4_scale", "Blackwell native NVFP4 quantization groups weights into micro-blocks of how many elements, with what per-block scale format?\nA) 16 elements with E4M3 FP8 block scale (+ FP32 tensor scale)\nB) 32 elements with E8M0 scale\nC) 64 elements with FP16 scale\nD) 128 elements with INT8 scale\nAnswer with ONLY the single letter A, B, C, or D.", "A"),
    ("hmcq_paxos_quorum", "In a 5-node consensus cluster (N=5), what is the minimum write quorum W and read quorum R (assuming W=R) needed to guarantee quorum intersection without tolerating stale reads?\nA) 2\nB) 3\nC) 4\nD) 5\nAnswer with ONLY the single letter A, B, C, or D.", "B"),
    ("hmcq_bfloat16_range", "How many exponent bits and significand (mantissa) bits does IEEE-compatible bfloat16 (BF16) use?\nA) 5 exponent, 10 mantissa\nB) 8 exponent, 7 mantissa\nC) 7 exponent, 8 mantissa\nD) 6 exponent, 9 mantissa\nAnswer with ONLY the single letter A, B, C, or D.", "B"),
]

IF_TASKS = [
    ("hif_exact_word_count", "Write a single sentence mentioning DGX Spark that contains EXACTLY 13 words and ends with a period. Do not include any hyphenated words, bullets, or extra text."),
    ("hif_no_letter_e", "Write a single coherent English sentence (at least 25 characters long) mentioning both a dog and a cat, without using the letter 'e' or 'E' anywhere in your response. Return ONLY the sentence."),
    ("hif_valid_json_sum", "Return ONLY a raw JSON object (no markdown fences, no extra text) with exact keys \"alpha\", \"beta\", \"gamma\" where all values are integers > 10, alpha < beta, and alpha + beta == gamma."),
    ("hif_palindrome_words", "Return ONLY a comma-separated list of 5 distinct lowercase English palindrome words, each at least 5 letters long, with no spaces or extra text."),
    ("hif_ascending_lengths", "Write exactly 4 bullet lines, each starting with '- '. Each line must contain strictly more words than the previous line. Return ONLY the 4 lines."),
    ("hif_prime_csv", "Return ONLY all prime numbers between 50 and 100 inclusive, in ascending order, comma-separated with no spaces and no other text."),
    ("hif_reverse_acrostic", "Write exactly 5 plain-text lines (no numbering, no bold/asterisks, no blank lines) whose first letters spell S-P-A-R-K vertically. Each line must have at least 4 words."),
    ("hif_nested_schema", "Return ONLY a raw JSON object (no markdown fences) with key \"servers\" containing [{\"name\": \"spark1\", \"bw_gbs\": 273}, {\"name\": \"spark2\", \"bw_gbs\": 273}] and key \"total_bw_gbs\" equal to 546."),
]


def check_if(tid: str, out: str) -> tuple[bool, str]:
    s = out.strip()
    if tid == "hif_exact_word_count":
        lines = [ln for ln in s.splitlines() if ln.strip()]
        words = s.split()
        ok = len(lines) == 1 and len(words) == 13 and s.endswith(".") and "spark" in s.lower()
        return ok, f"lines={len(lines)} words={len(words)}: {s[:80]}"
    if tid == "hif_no_letter_e":
        ok = len(s) >= 20 and ("e" not in s.lower()) and ("dog" in s.lower()) and ("cat" in s.lower())
        return ok, f"len={len(s)} has_e={'e' in s.lower()}: {s[:80]}"
    if tid == "hif_valid_json_sum":
        if "```" in s:
            return False, "contains markdown fence"
        try:
            d = json.loads(s)
            ok = (
                set(d.keys()) == {"alpha", "beta", "gamma"}
                and all(isinstance(d[k], int) and not isinstance(d[k], bool) for k in d)
                and d["alpha"] > 10
                and d["beta"] > d["alpha"]
                and d["alpha"] + d["beta"] == d["gamma"]
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)
    if tid == "hif_palindrome_words":
        parts = [p.strip() for p in s.split(",") if p.strip()]
        ok = len(parts) == 5 and len(set(parts)) == 5 and all(w.isalpha() and w.islower() and len(w) >= 5 and w == w[::-1] for w in parts)
        return ok, str(parts)
    if tid == "hif_ascending_lengths":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if len(lines) != 4 or not all(ln.startswith("- ") for ln in lines):
            return False, f"lines={len(lines)}"
        wc = [len(ln[2:].split()) for ln in lines]
        ok = all(wc[i] < wc[i + 1] for i in range(3)) and wc[0] >= 1
        return ok, f"word_counts={wc}"
    if tid == "hif_prime_csv":
        return s == "53,59,61,67,71,73,79,83,89,97", f"got={s!r}"
    if tid == "hif_reverse_acrostic":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if len(lines) != 5:
            return False, f"lines={len(lines)}"
        inits = [ln[0].upper() for ln in lines]
        ok = inits == list("SPARK") and all(len(ln.split()) >= 4 for ln in lines) and all("*" not in ln for ln in lines)
        return ok, f"initials={inits}"
    if tid == "hif_nested_schema":
        if "```" in s:
            return False, "contains markdown fence"
        try:
            d = json.loads(s)
            sv = d.get("servers")
            ok = (
                isinstance(sv, list)
                and len(sv) == 2
                and sv[0].get("name") == "spark1"
                and sv[0].get("bw_gbs") == 273
                and sv[1].get("name") == "spark2"
                and sv[1].get("bw_gbs") == 273
                and d.get("total_bw_gbs") == 546
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)
    return False, "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="30-Check Extended Hard Programmatic Intelligence Gauntlet")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b-max")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking on caller side (automatic for -max)")
    ap.add_argument("--out", default="results/hard_intel_30.json")
    args = ap.parse_args()

    results = []
    t0 = time.perf_counter()
    print(f"=== 30-CHECK HARD GAUNTLET: {args.model} (caller_thinking={args.thinking}) ===", flush=True)
    for tid, prompt, test_src in CODE_TASKS:
        out, dt = ask(args.url, args.model, prompt, max_tokens=1024, thinking=args.thinking)
        ok, det = run_py(out, test_src)
        results.append({"id": tid, "cat": "hard_code", "ok": ok, "dt": round(dt, 2), "detail": det})
        print(f"  {tid:26s} {'PASS' if ok else 'FAIL'} ({dt:.2f}s) {det[:90]}", flush=True)
    for tid, prompt, want in MATH_TASKS:
        out, dt = ask(args.url, args.model, prompt, max_tokens=1024, thinking=args.thinking)
        toks = re.findall(r"-?\d+(?:/\d+)?", out)
        got = toks[-1] if toks else out.strip()
        ok = got == want
        results.append({"id": tid, "cat": "hard_math", "ok": ok, "dt": round(dt, 2), "detail": f"got={got!r} want={want!r}"})
        print(f"  {tid:26s} {'PASS' if ok else 'FAIL'} ({dt:.2f}s) got={got!r} want={want!r}", flush=True)
    for tid, prompt, want in MCQ_TASKS:
        out, dt = ask(args.url, args.model, prompt, max_tokens=256, thinking=False)
        m = re.search(r"\b([ABCD])\b", out.strip())
        got = m.group(1) if m else out.strip()[:1]
        ok = got == want
        results.append({"id": tid, "cat": "hard_mcq", "ok": ok, "dt": round(dt, 2), "detail": f"got={got!r} want={want!r}"})
        print(f"  {tid:26s} {'PASS' if ok else 'FAIL'} ({dt:.2f}s) got={got!r} want={want!r}", flush=True)
    for tid, prompt in IF_TASKS:
        out, dt = ask(args.url, args.model, prompt, max_tokens=1024, thinking=args.thinking)
        ok, det = check_if(tid, out)
        results.append({"id": tid, "cat": "hard_if", "ok": ok, "dt": round(dt, 2), "detail": det})
        print(f"  {tid:26s} {'PASS' if ok else 'FAIL'} ({dt:.2f}s) {det[:90]}", flush=True)

    passed = sum(1 for r in results if r["ok"])
    wall = round(time.perf_counter() - t0, 1)
    print(f"==> TOTAL ({args.model}): {passed}/{len(results)} ({100*passed/len(results):.1f}%) in {wall}s", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"model": args.model, "caller_thinking": args.thinking, "passed": passed, "total": len(results), "wall_s": wall, "results": results}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
