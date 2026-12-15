#!/usr/bin/env python3
"""Unit & property tests for Wave 22 general-purpose router verifiers:
  - General formatting & instruction constraint verifier + bounded KV-hot repair
  - General isolated prompt-example coding verifier (assert / doctest / stdin-stdout) + -r5
  - General JSON-schema tool-call validator + 1-shot repair
  - 4-Spark parallel Best-of-4 consensus (-best4) + code synthesis monotonicity
  - Zero-overhead d=1 passthrough invariant, OpSec cleanliness, and zero benchmark hardcoding
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "router"))

import qwen4_router as R  # noqa: E402
from sim.sim_memory import audit_opsec  # noqa: E402


class TestGeneralConstraintVerifier(unittest.TestCase):
    def test_word_sentence_paragraph_and_case_constraints(self):
        # Word count + no commas + all lowercase
        prompt = "Write at least 20 words about clouds in all lowercase with no commas."
        self.assertTrue(R.has_verifiable_constraints(prompt))
        bad = "Clouds are Nice, fluffy, and white."
        issues = R.verify_text_constraints(prompt, bad)
        self.assertTrue(any("lowercase" in i.lower() for i in issues), issues)
        self.assertTrue(any("comma" in i.lower() for i in issues), issues)
        self.assertTrue(any("word count" in i.lower() for i in issues), issues)

        good = (
            "clouds drift across wide blue skies above quiet hills and gentle rivers "
            "while soft rain falls down upon green valleys and tall ancient trees today"
        )
        self.assertEqual(R.verify_text_constraints(prompt, good), [])

        # All-caps word frequency must NOT trigger total word count check
        cap_prompt = "Include at least 3 words with all capital letters in your reply."
        cs = R.extract_prompt_constraints(cap_prompt)
        types = {c["type"] for c in cs}
        self.assertIn("capital_word_freq", types)
        self.assertNotIn("word_count", types)
        self.assertNotIn("all_uppercase", types)
        self.assertTrue(R.verify_text_constraints(cap_prompt, "Only ONE cap word here."))
        self.assertEqual(R.verify_text_constraints(cap_prompt, "Now TWO MORE CAPS appear HERE."), [])

        # Exact sentence count with abbreviations & decimals
        sent_prompt = "Write exactly 2 sentences summarizing Dr. Smith's 3.14 ratio."
        self.assertEqual(
            R.verify_text_constraints(sent_prompt, "Dr. Smith measured a ratio of 3.14 today. That result matched theory."),
            [],
        )
        self.assertTrue(R.verify_text_constraints(sent_prompt, "One sentence only."))

        # Paragraph count with *** divider + 2nd paragraph first word
        para_prompt = "Write 3 paragraphs separated by ***. The second paragraph must start with the word However."
        good_p = "First idea here.\n***\nHowever the second part starts right.\n***\nThird part closes."
        bad_p = "First idea.\n***\nWrong start here."
        self.assertEqual(R.verify_text_constraints(para_prompt, good_p), [])
        bad_issues = R.verify_text_constraints(para_prompt, bad_p)
        self.assertGreaterEqual(len(bad_issues), 2, bad_issues)

    def test_json_bullets_lipogram_keywords_and_structural_constraints(self):
        # JSON-only
        jp = "Your entire output should be wrapped in JSON format. You can use markdown ticks such as ```."
        self.assertEqual(R.verify_text_constraints(jp, '```json\n{"ok": true}\n```'), [])
        self.assertTrue(R.verify_text_constraints(jp, "Sure! Here is JSON: {not valid}"))

        raw_jp = "Respond only in raw JSON without any markdown code fences."
        self.assertEqual(R.verify_text_constraints(raw_jp, '{"a": 1}'), [])
        self.assertTrue(R.verify_text_constraints(raw_jp, '```json\n{"a": 1}\n```'))

        # Lipogram + required/forbidden keywords + bullets + title + quotes + postscript + placeholders
        p_combo = (
            "Include a title wrapped in double angular brackets <<title>>. "
            "Include exactly 2 bullet points. "
            "Do not use the letter z. "
            "Include the keywords [river, stone]. "
            "Do not include the keywords [lava, magma]. "
            "Include at least 2 placeholders represented by square brackets. "
            "Add a postscript starting with P.S."
        )
        good_combo = (
            "<<Quiet Valley>>\n"
            "* Follow the [river_name] past smooth stone banks.\n"
            "* Rest near [camp_site] beside the river.\n"
            "P.S. Bring boots."
        )
        self.assertEqual(R.verify_text_constraints(p_combo, good_combo), [])
        bad_combo = "No title\n* Only one bullet with zebra and lava."
        issues = R.verify_text_constraints(p_combo, bad_combo)
        self.assertGreaterEqual(len(issues), 5, issues)

        # Two responses separated by 6 asterisks + exact end phrase
        p_two = "Give two different responses separated by 6 asterisk symbols: ******. End your response with this exact phrase: Is there anything else I can help with?"
        good_two = "Option one.\n******\nOption two. Is there anything else I can help with?"
        self.assertEqual(R.verify_text_constraints(p_two, good_two), [])
        self.assertTrue(R.verify_text_constraints(p_two, "Only one response."))

        # Ordinary prompt without formatting constraints -> zero constraints extracted
        self.assertFalse(R.has_verifiable_constraints("Explain how TCP congestion control works."))
        self.assertEqual(R.verify_text_constraints("Explain how TCP congestion control works.", "TCP uses cwnd."), [])

    def test_v2_ranges_letter_frequency_stanzas_and_repeat_prompt(self):
        # "Avoid using the letter X more than twice" must parse as <= 2, NOT lipogram == 0
        p_lt = "Write a short note. Avoid using the letter i more than twice."
        cs_lt = R.extract_prompt_constraints(p_lt)
        self.assertEqual(cs_lt, [{"type": "letter_freq", "letter": "i", "op": "<=", "target": 2}])
        self.assertEqual(R.verify_text_constraints(p_lt, "this is a good day"), [])
        bad_lt = R.verify_text_constraints(p_lt, "this tiny bird sings inside")
        self.assertTrue(bad_lt and "Replace words containing 'i'" in bad_lt[0], bad_lt)

        # "contains the letter j at least once" & "use the letter a at most once"
        p_once = "Make sure your reply contains the letter j at least once and use the letter 'a' at most once."
        self.assertEqual(R.verify_text_constraints(p_once, "just one box"), [])
        self.assertTrue(R.verify_text_constraints(p_once, "many apples appear"))

        # Range syntax: "N to M" / "N or M" for caps, sentences, and keyword freq
        p_cap_rng = "Include 2 to 4 such capitalized words."
        self.assertEqual(R.verify_text_constraints(p_cap_rng, "TWO BIG words here."), [])
        self.assertTrue(R.verify_text_constraints(p_cap_rng, "ONLY one cap."))

        p_kw_rng = 'The word "echo" should appear 2 or 3 times in your reply.'
        self.assertEqual(R.verify_text_constraints(p_kw_rng, "echo and echo"), [])
        self.assertTrue(R.verify_text_constraints(p_kw_rng, "only one echo"))

        p_sent_rng = "Reply in 2 to 3 sentences."
        self.assertEqual(R.verify_text_constraints(p_sent_rng, "First line. Second line."), [])
        self.assertTrue(R.verify_text_constraints(p_sent_rng, "Only one sentence."))

        # Stanzas with *** divider & all letters capitalized
        p_stanza = "Write exactly 3 stanzas separated by ***. All letters in your entire response should be capitalized."
        self.assertEqual(R.verify_text_constraints(p_stanza, "ONE\n***\nTWO\n***\nTHREE"), [])
        self.assertGreaterEqual(len(R.verify_text_constraints(p_stanza, "one\n***\ntwo")), 2)

        # Verbatim repeat prompt (both above and below phrasings)
        p_rep_above = "Write a haiku about snow.\nFirst repeat the entire request above word for word without change, then give your answer."
        self.assertEqual(R.verify_text_constraints(p_rep_above, "Write a haiku about snow.\nWhite flakes fall softly."), [])
        self.assertTrue(R.verify_text_constraints(p_rep_above, "White flakes fall softly."))

        p_rep_below = "In this task, you need to first repeat the request word by word, without any change, then answer the request.\n\nName two planets."
        self.assertEqual(R.verify_text_constraints(p_rep_below, "Name two planets.\nMars and Venus."), [])
        self.assertTrue(R.verify_text_constraints(p_rep_below, "Mars and Venus."))


class TestGeneralPromptExampleCodingVerifier(unittest.TestCase):
    def test_assert_extraction_and_isolated_execution(self):
        prompt = (
            "Write a function `add_pos(nums)` returning the sum of positive ints.\n"
            "## Test Cases:\n"
            "```python\n"
            "assert add_pos([1, -2, 3]) == 4\n"
            "assert add_pos([-5, 0]) == 0\n"
            "import os  # non-assert line must be ignored\n"
            "```\n"
        )
        asserts = R.extract_prompt_assert_tests(prompt)
        self.assertEqual(len(asserts), 2)
        self.assertTrue(all(a.startswith("assert ") for a in asserts))

        good_code = "```python\ndef add_pos(nums):\n    return sum(x for x in nums if x > 0)\n```"
        res_ok = R.verify_python_candidate(prompt, good_code)
        self.assertTrue(res_ok.ran)
        self.assertEqual(res_ok.kind, "assert")
        self.assertEqual((res_ok.passed, res_ok.total), (2, 2))
        self.assertEqual(res_ok.issues, [])

        bad_code = "```python\ndef add_pos(nums):\n    return sum(nums)\n```"
        res_bad = R.verify_python_candidate(prompt, bad_code)
        self.assertTrue(res_bad.ran)
        self.assertEqual((res_bad.passed, res_bad.total), (0, 2))
        self.assertEqual(len(res_bad.issues), 2)
        self.assertTrue(any("got 2" in i and "expected 4" in i for i in res_bad.issues), res_bad.issues)

        # Infinite loop must be bounded cleanly by timeout
        inf_code = "```python\ndef add_pos(nums):\n    while True:\n        pass\n```"
        res_tle = R.verify_python_candidate(prompt, inf_code)
        self.assertTrue(res_tle.ran)
        self.assertEqual(res_tle.passed, 0)
        self.assertTrue(any("timed out" in i.lower() for i in res_tle.issues), res_tle.issues)

        # Network / subprocess access must be blocked in sandbox
        net_code = "```python\nimport socket\ndef add_pos(nums):\n    socket.socket()\n    return 0\n```"
        res_net = R.verify_python_candidate(prompt, net_code)
        self.assertTrue(res_net.ran)
        self.assertEqual(res_net.passed, 0)
        self.assertTrue(any("PermissionError" in i for i in res_net.issues), res_net.issues)

    def test_doctest_and_stdin_stdout_verification(self):
        doc_prompt = (
            "Implement `double_evens(xs)`:\n"
            "def double_evens(xs: list[int]) -> list[int]:\n"
            '    """\n'
            "    >>> double_evens([1, 2, 3, 4])\n"
            "    [4, 8]\n"
            "    >>> double_evens([])\n"
            "    []\n"
            '    """\n'
        )
        ok_doc = "```python\ndef double_evens(xs):\n    return [x * 2 for x in xs if x % 2 == 0]\n```"
        r_ok = R.verify_python_candidate(doc_prompt, ok_doc)
        self.assertTrue(r_ok.ran)
        self.assertEqual(r_ok.kind, "doctest")
        self.assertEqual((r_ok.passed, r_ok.total), (2, 2))

        bad_doc = "```python\ndef double_evens(xs):\n    return [x * 2 for x in xs]\n```"
        r_bad = R.verify_python_candidate(doc_prompt, bad_doc)
        self.assertEqual((r_bad.passed, r_bad.total), (1, 2))

        io_prompt = (
            "Read two integers and print their product.\n\n"
            "Sample Input 1:\n"
            "3 7\n"
            "Sample Output 1:\n"
            "21\n\n"
            "Sample Input 2:\n"
            "-4 5\n"
            "Sample Output 2:\n"
            "-20\n"
        )
        io_ok = "```python\na, b = map(int, input().split())\nprint(a * b)\n```"
        r_io = R.verify_python_candidate(io_prompt, io_ok)
        self.assertTrue(r_io.ran)
        self.assertEqual(r_io.kind, "stdin_stdout")
        self.assertEqual((r_io.passed, r_io.total), (2, 2))

        io_bad = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        r_io_bad = R.verify_python_candidate(io_prompt, io_bad)
        self.assertEqual((r_io_bad.passed, r_io_bad.total), (0, 2))

        # Single-arg function entry fallback in stdin_stdout mode (e.g. `def solution(s): return ...`)
        fn_ok = "```python\ndef solve(s):\n    a, b = map(int, s.split())\n    return str(a * b)\n```"
        r_fn = R.verify_python_candidate(io_prompt, fn_ok)
        self.assertTrue(r_fn.ran)
        self.assertEqual((r_fn.passed, r_fn.total), (2, 2))

    def test_r5_loop_repairs_failing_code_and_preserves_clean_pass1(self):
        router = R.SparkClusterRouter(["http://s1:8091"])
        backend = router.backends[0]
        prompt = (
            "Write `sq(n)`.\n"
            "```python\nassert sq(3) == 9\nassert sq(-4) == 16\n```"
        )
        req = {
            "model": "qwen4-35b-a3b-r5",
            "reasoning_effort": "xhigh",
            "max_tokens": 16384,
            "messages": [{"role": "user", "content": prompt}],
        }
        # High-effort caller must NOT be downgraded on -r5 / -max
        self.assertEqual(R.is_loop_requested(req, None), 2)
        p1_body = R._build_pass1_body(req)
        self.assertEqual(p1_body["reasoning_effort"], "xhigh")
        self.assertNotIn("reasoning_budget_tokens", p1_body)

        # Pass 1 buggy -> Pass 2 receives failure diagnostic and fixes it
        p1_bad = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n * 2\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 20}}
        p2_good = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n * n\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 90, "completion_tokens": 25}}
        seen_p2_msgs = []

        def _mock_post(url, body, timeout=None):
            seen_p2_msgs.append(body["messages"])
            return (200, json.dumps(p1_bad if len(seen_p2_msgs) == 1 else p2_good).encode(), {})

        with mock.patch.object(R, "_post_json", side_effect=_mock_post):
            code, out = R.run_recurrent_loop(router, backend, req, 2)
        self.assertEqual(code, 200)
        self.assertIn("n * n", out["choices"][0]["message"]["content"])
        self.assertTrue(out["qwen4_loop"]["code_example_repaired"])
        self.assertIn("FAILED (0/2 passed)", seen_p2_msgs[1][-1]["content"])

        # -r5 verified fast-path: if Pass 1 ALREADY passes all public prompt examples cleanly, short-circuit (0 overhead!)
        p1_ok = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n * n\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 20}}
        with mock.patch.object(R, "_post_json", return_value=(200, json.dumps(p1_ok).encode(), {})) as m_sc:
            code_sc, out_sc = R.run_recurrent_loop(router, backend, req, 2)
        self.assertEqual(code_sc, 200)
        self.assertEqual(m_sc.call_count, 1)
        self.assertTrue(out_sc["qwen4_loop"]["verified_clean"])
        self.assertIn("n * n", out_sc["choices"][0]["message"]["content"])

        # Monotonic guard under -max: if Pass 1 passed 2/2 and Pass 2 + Pass 3 broke it, keep Pass 1!
        req_max = dict(req, model="qwen4-35b-a3b-max")
        p2_broken = {"choices": [{"message": {"content": "```python\ndef sq(n):\n    return n + 1\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 90, "completion_tokens": 25}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(p1_ok).encode(), {}),
                (200, json.dumps(p2_broken).encode(), {}),
                (200, json.dumps(p2_broken).encode(), {}),
            ],
        ):
            code2, out2 = R.run_recurrent_loop(router, backend, req_max, 2)
        self.assertEqual(code2, 200)
        self.assertIn("n * n", out2["choices"][0]["message"]["content"])
        self.assertFalse(out2["qwen4_loop"]["revised"])

    def test_self_contained_function_guard_and_expanded_docstring_and_io_extractors(self):
        # 1. Self-contained single-function guard catches top-level imports & leading helpers outside `def fn`
        fn_prompt = (
            "Implement the function below:\n\n"
            "def ceil_sum(xs):\n"
            '    """\n'
            "    For xs = [1.4, 4.2, 0] the output should be 29\n"
            "    >>> ceil_sum([1, 2, 3]) == 14\n"
            "    ceil_sum([-2.4, 1, 1]) ➞ 6\n"
            "    ceil_sum([]) => 0\n"
            '    """\n'
        )
        ds = R.extract_prompt_doctests(fn_prompt)
        self.assertEqual(len(ds), 4, ds)

        non_sc_code = "```python\nimport math\n\ndef ceil_sum(xs):\n    return sum(math.ceil(x) ** 2 for x in xs)\n```"
        vr_non_sc = R.verify_python_candidate(fn_prompt, non_sc_code)
        self.assertTrue(vr_non_sc.ran)
        self.assertEqual((vr_non_sc.passed, vr_non_sc.total), (4, 4))
        self.assertTrue(vr_non_sc.self_contained_issues, "Top-level `import math` outside single function must be flagged")

        sc_code = "```python\ndef ceil_sum(xs):\n    import math\n    return sum(math.ceil(x) ** 2 for x in xs)\n```"
        vr_sc = R.verify_python_candidate(fn_prompt, sc_code)
        self.assertEqual((vr_sc.passed, vr_sc.total), (4, 4))
        self.assertEqual(vr_sc.self_contained_issues, [])

        # 2. Fixed IO extractor preserves leading single-integer line `N` and handles -----Sample Input----- / -----Note-----
        cf_prompt = (
            "-----Input-----\nThe first line contains an integer n.\n"
            "-----Output-----\nPrint the answer.\n"
            "-----Examples-----\n"
            "Input\n4\n2 3 6 7\n\nOutput\nYES\n2 2 1 1\n"
            "Input\n3\n1 2 3\n\nOutput\nNO\n"
            "-----Note-----\nExplanation text here.\n"
        )
        ios = R.extract_prompt_io_examples(cf_prompt)
        self.assertEqual(len(ios), 2, ios)
        self.assertEqual(ios[0][0], "4\n2 3 6 7\n")
        self.assertEqual(ios[0][1], "YES\n2 2 1 1")
        self.assertEqual(ios[1][0], "3\n1 2 3\n")
        self.assertEqual(ios[1][1], "NO")

        at_prompt = (
            "-----Sample Input-----\n2 1000000007\n"
            "-----Sample Output-----\n2\n\n"
            "Let the two kinds of elements be A and B. There are two valid choices.\n"
        )
        at_ios = R.extract_prompt_io_examples(at_prompt)
        self.assertEqual(at_ios, [("2 1000000007\n", "2")])

    def test_competitive_stress_oracle_sanity_gate_and_counterexample_and_tle(self):
        # Candidate has a subtle bug when a == 0 (wrong output) while passing sample `3 4`
        buggy_cand = "def solution(s):\n    a, b = map(int, s.split())\n    return str(a + b if a > 0 else 999) + '\\n'\n"
        public_io = [("3 4\n", "7\n")]

        # A buggy brute-force oracle that FAILS public_io MUST be ignored (0 false counterexamples!)
        bad_oracle = (
            "def brute(inp):\n    return '0\\n'\n"
            "def gen_small():\n    return ['0 5\\n']\n"
        )
        ran_b, issues_b = R._run_sandboxed_competitive_stress(buggy_cand, bad_oracle, public_io, is_func_entry=True)
        self.assertTrue(ran_b)
        self.assertEqual(issues_b, [], "Buggy oracle failing public sample MUST NOT report false mismatch!")

        # A valid brute-force oracle that PASSES public_io catches the subtle `a == 0` counterexample!
        good_oracle = (
            "def brute(inp):\n    a, b = map(int, inp.split())\n    return f'{a + b}\\n'\n"
            "def gen_small():\n    return ['3 4\\n', '0 5\\n']\n"
        )
        ran_g, issues_g = R._run_sandboxed_competitive_stress(buggy_cand, good_oracle, public_io, is_func_entry=True)
        self.assertTrue(ran_g)
        self.assertTrue(any("counterexample" in i.lower() and "0 5" in i for i in issues_g), issues_g)

        # Large-input RecursionError / crash guard catches stack blowup
        rec_cand = "def solution(s):\n    n = int(s.strip())\n    def f(k): return 0 if k <= 0 else 1 + f(k - 1)\n    return str(f(n)) + '\\n'\n"
        rec_stress = (
            "def brute(inp):\n    return inp.strip() + '\\n'\n"
            "def gen_small():\n    return ['5\\n']\n"
            "def gen_large():\n    return '5000\\n'\n"
        )
        ran_r, issues_r = R._run_sandboxed_competitive_stress(rec_cand, rec_stress, [("5\n", "5\n")], is_func_entry=True)
        self.assertTrue(ran_r)
        self.assertTrue(any("RecursionError" in i for i in issues_r), issues_r)

    def test_r5_5_attempt_repair_and_edge_case_synthesis(self):
        router = R.SparkClusterRouter(["http://s1:8091"])
        backend = router.backends[0]
        # Single-function prompt where Pass 1 passes docstring example, Candidate 2 differs on a pure boundary input -> tie-breaker repairs!
        prompt = (
            "Implement:\n\n"
            "def neg_lead(n):\n"
            '    """Return negative of most-significant digit if n<0 else sum.\n'
            "    >>> neg_lead(12) == 3\n"
            '    """\n'
        )
        p1_buggy = {"choices": [{"message": {"content": "```python\ndef neg_lead(n):\n    return sum(int(c) for c in str(abs(n)))\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 30}}
        c2_fixed = {"choices": [{"message": {"content": "```python\ndef neg_lead(n):\n    ds = [int(c) for c in str(abs(n))]\n    if n < 0:\n        ds[0] = -ds[0]\n    return sum(ds)\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 35}}
        boundary_resp = {"choices": [{"message": {"content": "```python\nneg_lead(-12)\nneg_lead(0)\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 20}}
        p2_fixed = {"choices": [{"message": {"content": "```python\ndef neg_lead(n):\n    ds = [int(c) for c in str(abs(n))]\n    if n < 0:\n        ds[0] = -ds[0]\n    return sum(ds)\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 40}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(p1_buggy).encode(), {}),
                (200, json.dumps(c2_fixed).encode(), {}),
                (200, json.dumps(boundary_resp).encode(), {}),
                (200, json.dumps(p2_fixed).encode(), {}),
            ],
        ):
            code, out = R.run_recurrent_loop(
                router,
                backend,
                {"model": "qwen4-35b-a3b-r5", "max_tokens": 16384, "messages": [{"role": "user", "content": prompt}]},
                2,
            )
        self.assertEqual(code, 200)
        self.assertTrue(out["qwen4_loop"]["edge_case_repaired"])
        self.assertIn("ds[0] = -ds[0]", out["choices"][0]["message"]["content"])

        # 64K competitive problem failing Pass 1..3 and succeeding on Attempt 4 (true 5-attempt repair!)
        comp_prompt = (
            "Solve competitive programming task.\n"
            "## Test Cases:\n```python\nassert solution('2 3\\n') == '5\\n'\n```\n"
        )
        bad_sol = {"choices": [{"message": {"content": "```python\ndef solution(s):\n    return '0\\n'\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 200}}
        good_sol = {"choices": [{"message": {"content": "```python\ndef solution(s):\n    a, b = map(int, s.split())\n    return f'{a+b}\\n'\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 200}}
        clean_stress = {"choices": [{"message": {"content": "```python\ndef brute(s):\n    a,b=map(int,s.split())\n    return f'{a+b}\\n'\ndef gen_small():\n    return ['1 2\\n']\n```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 100}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(bad_sol).encode(), {}),
                (200, json.dumps(bad_sol).encode(), {}),
                (200, json.dumps(bad_sol).encode(), {}),
                (200, json.dumps(good_sol).encode(), {}),
                (200, json.dumps(clean_stress).encode(), {}),
            ],
        ):
            code4, out4 = R.run_recurrent_loop(
                router,
                backend,
                {"model": "qwen4-35b-a3b-r5", "reasoning_effort": "xhigh", "max_tokens": 65536, "messages": [{"role": "user", "content": comp_prompt}]},
                2,
            )
        self.assertEqual(code4, 200)
        self.assertEqual(out4["qwen4_loop"]["passes_executed"], 4)
        self.assertTrue(out4["qwen4_loop"]["code_example_repaired"])
        self.assertIn("a+b", out4["choices"][0]["message"]["content"])


class TestGeneralToolSchemaValidator(unittest.TestCase):
    def _sample_tools(self):
        return [{
            "type": "function",
            "function": {
                "name": "schedule_job",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "retries": {"type": "integer", "minimum": 0, "maximum": 5},
                        "mode": {"type": "string", "enum": ["fast", "strict"]},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "retries"],
                },
            },
        }]

    def test_schema_validation_catches_all_error_classes_and_allows_irrelevance(self):
        tools = self._sample_tools()
        # Clean valid call -> 0 errors
        ok_tc = [{"id": "c1", "type": "function", "function": {"name": "schedule_job", "arguments": '{"name":"build","retries":2,"mode":"fast","tags":["ci"]}'}}]
        self.assertEqual(R.validate_tool_calls_against_schema(ok_tc, tools), [])

        # Irrelevance refusal (empty tool_calls, normal text) -> 0 errors
        self.assertEqual(R.validate_tool_calls_against_schema([], tools, "I cannot schedule unrelated tasks."), [])

        # Leaked raw tool markup in text -> flagged (both when tool_calls is empty AND when partially parsed!)
        self.assertTrue(R.validate_tool_calls_against_schema([], tools, "<tool_call>schedule_job()</tool_call>"))
        self.assertTrue(R.validate_tool_calls_against_schema(ok_tc, tools, "Sure!<tool_call><function=schedule_job></tool_call>"))

        # Unknown tool name -> flagged
        bad_name = [{"id": "c1", "type": "function", "function": {"name": "wrong_tool", "arguments": "{}"}}]
        self.assertTrue(any("unknown tool" in e.lower() for e in R.validate_tool_calls_against_schema(bad_name, tools)))

        # Missing required param + bool-for-int + bad enum + unknown arg + wrong array item type
        bad_args = [{
            "id": "c1",
            "type": "function",
            "function": {
                "name": "schedule_job",
                "arguments": json.dumps({"retries": True, "mode": "turbo", "tags": [123], "typo_key": "x"}),
            },
        }]
        errs = R.validate_tool_calls_against_schema(bad_args, tools)
        self.assertGreaterEqual(len(errs), 5, errs)
        self.assertTrue(any("missing required parameter 'name'" in e for e in errs), errs)
        self.assertTrue(any("expected type 'integer'" in e for e in errs), errs)
        self.assertTrue(any("not in allowed enum" in e for e in errs), errs)
        self.assertTrue(any("unknown parameter 'typo_key'" in e for e in errs), errs)
        self.assertTrue(any("tags[0]" in e for e in errs), errs)

        # Draft-07 extended checks: pattern, uniqueItems, exclusiveMinimum, const, tool_choice
        ext_tools = [{
            "type": "function",
            "function": {
                "name": "emit_event",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "pattern": r"^[A-Z]{3}-\d{2}$"},
                        "version": {"const": 2},
                        "weight": {"type": "number", "exclusiveMinimum": 0},
                        "ids": {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
                    },
                    "required": ["code", "version"],
                },
            },
        }]
        bad_ext = [{
            "id": "c2",
            "type": "function",
            "function": {
                "name": "emit_event",
                "arguments": json.dumps({"code": "bad", "version": 1, "weight": 0, "ids": [1, 1]}),
            },
        }]
        ext_errs = R.validate_tool_calls_against_schema(bad_ext, ext_tools)
        self.assertGreaterEqual(len(ext_errs), 4, ext_errs)
        self.assertTrue(R.validate_tool_calls_against_schema([], ext_tools, "", tool_choice="required"))
        self.assertTrue(R.validate_tool_calls_against_schema(bad_ext, ext_tools, "", tool_choice="none"))

        # General tool-call risk detector catches unrequested optional defaults with preserve_call_count=True
        # and NEVER fires on empty tool_calls (preserves valid irrelevance refusals untouched!)
        opt_tools = [{
            "type": "function",
            "function": {
                "name": "run_cmd",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "unit": {"type": "string", "default": "N/A", "enum": ["seconds", "milliseconds"]},
                    },
                    "required": ["command"],
                },
            },
        }]
        self.assertEqual(R._detect_tool_call_audit_risks("Unrelated question", [], opt_tools), ([], False, False))
        clean_call = [{"id": "c1", "type": "function", "function": {"name": "run_cmd", "arguments": '{"command":"ls -la"}'}}]
        self.assertEqual(R._detect_tool_call_audit_risks("Run ls -la please", clean_call, opt_tools), ([], False, False))
        noisy_call = [{"id": "c1", "type": "function", "function": {"name": "run_cmd", "arguments": '{"command":"ls -la","unit":"seconds"}'}}]
        risks, preserve_cnt, allow_ref = R._detect_tool_call_audit_risks("Run ls -la please", noisy_call, opt_tools)
        self.assertTrue(any("Optional parameter" in r for r in risks), risks)
        self.assertTrue(preserve_cnt)
        self.assertFalse(allow_ref)


class TestBest4AndAutoHttpIntegration(unittest.TestCase):
    def test_best4_routing_temperatures_majority_and_code_monotonicity(self):
        router = R.SparkClusterRouter(["http://s1:8091", "http://s2:8091", "http://s3:8091", "http://s4:8091"])
        self.assertEqual(R.requested_best_of_n({"model": "qwen4-35b-a3b-best4"}, None), 4)
        self.assertEqual(R.is_loop_requested({"model": "qwen4-35b-a3b-best4"}, None), 1)

        seen_temps = []
        resps = [
            {"choices": [{"message": {"content": "Thus \\boxed{77}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
            {"choices": [{"message": {"content": "Thus \\boxed{76}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
            {"choices": [{"message": {"content": "ANSWER: 77"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
            {"choices": [{"message": {"content": "Final: \\boxed{77}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
        ]

        def _fake(url, body, timeout=None):
            idx = len(seen_temps)
            seen_temps.append(body.get("temperature"))
            return 200, json.dumps(resps[idx]).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake):
            code, out = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "7*11?"}]},
                4,
                "user:7*11?",
            )
        self.assertEqual(code, 200)
        self.assertEqual(sorted(seen_temps), [0.35, 0.55, 0.75, 0.95])
        self.assertEqual(out["qwen4_best_of_n"]["mode"], "majority_vote")
        self.assertEqual(out["qwen4_best_of_n"]["consensus"], "num:77")
        self.assertEqual(out["qwen4_best_of_n"]["agreement"], "3/4")
        self.assertTrue(all(b.inflight == 0 for b in router.backends))

        # Monotonicity: if synthesis breaks prompt examples while Candidate 2 passed 1/1, keep Candidate 2
        prompt = "Write `inc(x)`.\n```python\nassert inc(2) == 3\n```"
        c_bad = {"choices": [{"message": {"content": "```python\ndef inc(x):\n    return x\n```"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
        c_ok = {"choices": [{"message": {"content": "```python\ndef inc(x):\n    return x + 1\n```"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
        c_synth_bad = {"choices": [{"message": {"content": "```python\ndef inc(x):\n    return x - 1\n```"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(c_bad).encode(), {}),
                (200, json.dumps(c_ok).encode(), {}),
                (200, json.dumps(c_bad).encode(), {}),
                (200, json.dumps(c_bad).encode(), {}),
                (200, json.dumps(c_synth_bad).encode(), {}),
            ],
        ):
            code2, out2 = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": prompt}]},
                4,
                "user:inc",
            )
        self.assertEqual(code2, 200)
        self.assertIn("x + 1", out2["choices"][0]["message"]["content"])
        self.assertEqual(out2["qwen4_best_of_n"]["mode"], "fallback_clean")

    def test_auto_http_repairs_constraints_and_tools_while_d1_stays_untouched(self):
        class _ScriptedBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            calls = []

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                clen = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                _ScriptedBackend.calls.append(body)
                msgs = body.get("messages") or []
                is_repair = len(msgs) >= 3
                if body.get("tools"):
                    if not is_repair:
                        tc = [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"count":"bad"}'}}]
                    else:
                        tc = [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"count":3}'}}]
                    resp = {"id": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "tool_calls": tc}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
                else:
                    txt = "Hello, world!" if not is_repair else "hello world"
                    resp = {"id": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        b_srv = _Srv(("127.0.0.1", 0), _ScriptedBackend)
        b_port = b_srv.server_address[1]
        threading.Thread(target=b_srv.serve_forever, daemon=True).start()
        router = R.SparkClusterRouter([f"http://127.0.0.1:{b_port}"])
        router.check_health_all()
        r_srv = _Srv(("127.0.0.1", 0), R.make_handler(router))
        r_port = r_srv.server_address[1]
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()

        def _req(method: str, path: str, payload: dict | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
            try:
                body_b = json.dumps(payload).encode("utf-8") if payload is not None else None
                hdrs = {"Content-Type": "application/json"} if payload is not None else {}
                conn.request(method, path, body=body_b, headers=hdrs)
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

        try:
            # 1) /v1/models advertises -best4 and -r5
            st_m, models_obj = _req("GET", "/v1/models")
            self.assertEqual(st_m, 200)
            ids = {m["id"] for m in models_obj["data"]}
            self.assertIn(R.BEST4_MODEL_NAME, ids)
            self.assertIn(R.R5_MODEL_NAME, ids)

            # 2) Default d=1 MUST NOT trigger repair even when output violates constraints (0 overhead!)
            _ScriptedBackend.calls.clear()
            st_d1, out_d1 = _req("POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Say hello in all lowercase with no commas."}],
            })
            self.assertEqual(st_d1, 200)
            self.assertEqual(len(_ScriptedBackend.calls), 1)
            self.assertEqual(out_d1["choices"][0]["message"]["content"], "Hello, world!")

            # 3) -auto triggers constraint repair and fixes lowercase + comma violation
            _ScriptedBackend.calls.clear()
            st_ac, out_ac = _req("POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Say hello in all lowercase with no commas."}],
            })
            self.assertEqual(st_ac, 200)
            self.assertEqual(len(_ScriptedBackend.calls), 2)
            self.assertEqual(out_ac["choices"][0]["message"]["content"], "hello world")
            self.assertTrue(out_ac["qwen4_auto"]["repaired"])
            self.assertEqual(out_ac["qwen4_auto"]["repair_kind"], "constraints")

            # 4) -auto triggers tool-schema repair when integer param is passed as string
            #    and sends a protocol-compliant `role="tool"` result matching `tool_call_id`!
            _ScriptedBackend.calls.clear()
            st_at, out_at = _req("POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Ping 3 times"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "parameters": {
                            "type": "object",
                            "properties": {"count": {"type": "integer"}},
                            "required": ["count"],
                        },
                    },
                }],
            })
            self.assertEqual(st_at, 200)
            self.assertEqual(len(_ScriptedBackend.calls), 2)
            rep_msgs = _ScriptedBackend.calls[1]["messages"]
            self.assertEqual(rep_msgs[-1]["role"], "tool")
            self.assertEqual(rep_msgs[-1]["tool_call_id"], "c1")
            args = json.loads(out_at["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["count"], 3)
            self.assertEqual(out_at["qwen4_auto"]["repair_kind"], "tool_schema")

            # 5) Multi-tool requests under -auto use deterministic low effort + temp=0.0
            mod_m, _, tag_m = R.apply_auto_routing({
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Check weather and time"}],
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "function", "function": {"name": "get_time"}},
                ],
            }, router)
            self.assertEqual(tag_m, "auto_tools_low")
            self.assertEqual(mod_m["reasoning_effort"], "low")
            self.assertEqual(mod_m["temperature"], 0.0)
        finally:
            r_srv.shutdown()
            r_srv.server_close()
            b_srv.shutdown()
            b_srv.server_close()

    def test_w24_stdin_entry_helpers_traceback_float_and_stress_multi_output(self):
        io_prompt = (
            "Read input and compute result.\n\n"
            "Sample Input 1:\n"
            "3 7\n"
            "Sample Output 1:\n"
            "10.000000000\n"
        )
        # 1) Module-level helper + optional default arg `def solution(data=None):` + float tolerance
        code_helpers = (
            "```python\n"
            "def _helper(x, y):\n    return x + y\n\n"
            "def solution(data=None):\n"
            "    a, b = map(int, data.split())\n"
            "    return f'{float(_helper(a, b))}\\n'\n"
            "```"
        )
        vr_h = R.verify_python_candidate(io_prompt, code_helpers)
        self.assertTrue(vr_h.ran)
        self.assertEqual((vr_h.passed, vr_h.total), (1, 1), vr_h.issues)

        # 2) Runtime exception inside `solution()` MUST report real exception type & line number (NEVER silent `got ''`)
        code_crash = (
            "```python\n"
            "def _helper(xs):\n    return xs[99]\n\n"
            "def solution(data):\n"
            "    return str(_helper(data.split()))\n"
            "```"
        )
        vr_c = R.verify_python_candidate(io_prompt, code_crash)
        self.assertTrue(vr_c.ran)
        self.assertEqual((vr_c.passed, vr_c.total), (0, 1))
        self.assertTrue(any("IndexError" in i and "line" in i for i in vr_c.issues), vr_c.issues)

        # 3) Competitive stress with `check_valid` + multi-solution `brute_fn`
        cand_multi = (
            "def _ok(): return True\n"
            "def solution(data=None):\n"
            "    n = int(data.strip())\n"
            "    return '0\\n' if n == 5 else '1 2\\n'\n"
        )
        stress_multi = (
            "def check_valid(inp, out):\n"
            "    n = int(inp.strip())\n"
            "    parts = list(map(int, out.split()))\n"
            "    return len(parts) == 2 and sum(parts) == n\n"
            "def brute(inp):\n"
            "    n = int(inp.strip())\n"
            "    return f'0 {n}\\n'\n"
            "def gen_small():\n"
            "    return ['3\\n', '5\\n']\n"
        )
        ran_m, issues_m = R._run_sandboxed_competitive_stress(
            cand_multi, stress_multi, [("3\n", "1 2\n")], is_func_entry=True
        )
        self.assertTrue(ran_m)
        self.assertTrue(any("validator FAILED" in i for i in issues_m), issues_m)

    def test_w24_best4_contradiction_judge_and_plurality_fallback(self):
        # Expanded \boxed{\text{...}} canonicalization
        self.assertEqual(R.extract_canonical_short_answer(r"Therefore \boxed{\text{C}}."), "mcq:C")
        self.assertEqual(R.extract_canonical_short_answer(r"Result: \boxed{\textbf{(H)}}"), "mcq:H")

        router = R.SparkClusterRouter(["http://s1:8091", "http://s2:8091", "http://s3:8091", "http://s4:8091"])
        # 2-2 split where one candidate has terse `ANSWER: B` + reasoning_content -> contradiction judge runs with temp=0.25 & 14336 budget
        c_a1 = {"choices": [{"message": {"content": "By conservation law, ANSWER: A"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 50}}
        c_a2 = {"choices": [{"message": {"content": "Derivation gives ANSWER: A"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 50}}
        c_b1 = {"choices": [{"message": {"content": "ANSWER: B", "reasoning_content": "Sign convention flips factor of 2, giving B."}}], "usage": {"prompt_tokens": 20, "completion_tokens": 60}}
        c_b2 = {"choices": [{"message": {"content": "Checking limits gives ANSWER: B"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 55}}
        judge_ok = {"choices": [{"message": {"content": "Sign check falsifies A.\nANSWER: B"}}], "usage": {"prompt_tokens": 200, "completion_tokens": 120}}

        seen_bodies = []

        def _fake_split(url, body, timeout=None):
            seen_bodies.append(body)
            idx = len(seen_bodies) - 1
            resps = [c_a1, c_a2, c_b1, c_b2, judge_ok]
            return 200, json.dumps(resps[idx]).encode(), {}

        with mock.patch.object(R, "_post_json", side_effect=_fake_split):
            code, out = R.run_best_of_n_consensus(
                router,
                {
                    "model": "qwen4-35b-a3b-best4",
                    "reasoning_effort": "xhigh",
                    "max_tokens": 65536,
                    "messages": [{"role": "user", "content": "Which option A-D holds?"}],
                },
                4,
                "user:mcq",
            )
        self.assertEqual(code, 200)
        self.assertEqual(out["qwen4_best_of_n"]["mode"], "contradiction_judge")
        self.assertIn("ANSWER: B", out["choices"][0]["message"]["content"])
        judge_req = seen_bodies[-1]
        self.assertAlmostEqual(judge_req["temperature"], 0.25)
        self.assertEqual(judge_req["reasoning_budget_tokens"], 14336)
        self.assertEqual(judge_req["max_tokens"], 18432)
        judge_prompt = judge_req["messages"][-1]["content"]
        self.assertIn("CONTRADICTION-AWARE ELIMINATION PROTOCOL", judge_prompt)
        self.assertIn("Sign convention flips factor of 2", judge_prompt)
        self.assertNotIn("[AST clean]", judge_prompt)

        # Plurality fallback on 2-1-1 split if judge fails/returns unparsed text (must pick 2-vote option, NOT Candidate 0!)
        c_x = {"choices": [{"message": {"content": "ANSWER: A"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}
        c_y = {"choices": [{"message": {"content": "ANSWER: C"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}
        c_z = {"choices": [{"message": {"content": "ANSWER: D"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}
        judge_unparsed = {"choices": [{"message": {"content": "Unable to decide."}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        with mock.patch.object(
            R,
            "_post_json",
            side_effect=[
                (200, json.dumps(c_x).encode(), {}),
                (200, json.dumps(c_y).encode(), {}),
                (200, json.dumps(c_y).encode(), {}),
                (200, json.dumps(c_z).encode(), {}),
                (200, json.dumps(judge_unparsed).encode(), {}),
            ],
        ):
            code_fb, out_fb = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:mcq2",
            )
        self.assertEqual(code_fb, 200)
        self.assertEqual(out_fb["qwen4_best_of_n"]["mode"], "fallback_clean")
        self.assertIn("ANSWER: C", out_fb["choices"][0]["message"]["content"])

        # Mathematically exact 3-then-1 early-unanimity short-circuit: 3 unanimous votes skips 4th call & releases backend cleanly
        c_u = {"choices": [{"message": {"content": "Final answer.\nANSWER: D"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 30}}
        with mock.patch.object(R, "_post_json", return_value=(200, json.dumps(c_u).encode(), {})) as m_u:
            code_u, out_u = R.run_best_of_n_consensus(
                router,
                {"model": "qwen4-35b-a3b-best4", "reasoning_effort": "xhigh", "max_tokens": 65536, "messages": [{"role": "user", "content": "Pick A-D"}]},
                4,
                "user:unam",
            )
        self.assertEqual(code_u, 200)
        self.assertEqual(m_u.call_count, 3)
        self.assertEqual(out_u["qwen4_best_of_n"]["mode"], "majority_vote")
        self.assertEqual(out_u["qwen4_best_of_n"]["consensus"], "mcq:D")
        self.assertTrue(all(b.inflight == 0 for b in router.backends))

    def test_w25_r5_adaptive_64k_envelope_and_func_arg_stdin_isolation(self):
        comp_prompt = (
            "Solve competitive programming task.\n"
            "## Test Cases:\n```python\nassert solution('2 3\\n') == '5\\n'\n```\n"
        )
        p1 = R._build_pass1_body({
            "model": "qwen4-35b-a3b-r5",
            "reasoning_effort": "xhigh",
            "max_tokens": 65536,
            "messages": [{"role": "user", "content": comp_prompt}],
        })
        self.assertEqual(p1["reasoning_budget_tokens"], 44032)
        self.assertEqual(p1["max_tokens"], 48128)

        # In stdin_stdout mode, a function accepting an explicit arg `solution(s)` that ignores `s` and reads
        # `sys.stdin` MUST fail (empty stdin guard) instead of accidentally passing!
        io_prompt = "Read two ints.\n\nSample Input 1:\n3 7\nSample Output 1:\n10\n"
        bad_arg_stdin = (
            "```python\nimport sys\n"
            "def solution(s):\n    a, b = map(int, sys.stdin.read().split())\n    return str(a + b)\n```"
        )
        vr_bad = R.verify_python_candidate(io_prompt, bad_arg_stdin)
        self.assertTrue(vr_bad.ran)
        self.assertEqual((vr_bad.passed, vr_bad.total), (0, 1))

    def test_router_source_opsec_and_zero_benchmark_contamination(self):
        src = (ROOT / "router" / "qwen4_router.py").read_text(encoding="utf-8")
        self.assertEqual(audit_opsec(src), [], "OpSec check failed on router/qwen4_router.py")
        low = src.lower()
        for forbidden_tok in ("paddockcore", "4-muster", "vulcanbench", "ifeval", "humaneval", "bfcl", "apps_comp", "gpqa", "mmlu"):
            self.assertNotIn(forbidden_tok, low, f"Benchmark-specific token {forbidden_tok!r} leaked into router!")


if __name__ == "__main__":
    unittest.main()
