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

            # 5) Multi-tool requests under -auto upgrade effort to xhigh (while single-tool stays low)
            mod_m, _, tag_m = R.apply_auto_routing({
                "model": "qwen4-35b-a3b-auto",
                "messages": [{"role": "user", "content": "Check weather and time"}],
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "function", "function": {"name": "get_time"}},
                ],
            }, router)
            self.assertEqual(tag_m, "auto_tools_xhigh")
            self.assertEqual(mod_m["reasoning_effort"], "xhigh")
        finally:
            r_srv.shutdown()
            r_srv.server_close()
            b_srv.shutdown()
            b_srv.server_close()

    def test_router_source_opsec_and_zero_benchmark_contamination(self):
        src = (ROOT / "router" / "qwen4_router.py").read_text(encoding="utf-8")
        self.assertEqual(audit_opsec(src), [], "OpSec check failed on router/qwen4_router.py")
        low = src.lower()
        for forbidden_tok in ("paddockcore", "4-muster", "vulcanbench", "ifeval", "humaneval", "bfcl", "apps_comp"):
            self.assertNotIn(forbidden_tok, low, f"Benchmark-specific token {forbidden_tok!r} leaked into router!")


if __name__ == "__main__":
    unittest.main()
