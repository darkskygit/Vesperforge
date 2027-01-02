#!/usr/bin/env python3
"""Deterministic offline unit tests for tools/veryfast_eval.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools import session_bench_eval, veryfast_eval as vfe


def _make_synthetic_suites():
    ruler = []
    subtasks = ("niah", "vt", "cwe_fwe", "qa")
    depths = ("16K", "64K", "128K", "200K")
    for idx in range(64):
        ruler.append({
            "question_id": f"ruler-{idx:03d}",
            "depth_bucket": depths[(idx // 16) % 4],
            "subtask": subtasks[(idx // 4) % 4],
            "prompt": f"Find key-{idx} in synthetic context.",
            "targets": [f"val-{idx}"],
        })

    math500 = []
    for idx in range(100):
        math500.append({
            "question_id": f"math-{idx:03d}",
            "subject": "algebra",
            "level": (idx % 5) + 1,
            "prompt": f"Compute {idx} + 1.",
            "answer": str(idx + 1),
        })

    humaneval_plus = []
    for idx in range(100):
        humaneval_plus.append({
            "question_id": f"he-{idx:03d}",
            "entry_point": "add_k",
            "prompt": "def add_k(x: int) -> int:\n",
            "test": f"def check(candidate):\n    assert candidate(1) == {idx + 1}\n",
            "plus_test": f"def check(candidate):\n    assert candidate(0) == {idx}\n",
        })

    session_bench = []
    sb_depths = session_bench_eval.DEPTH_BUCKETS
    for idx in range(64):
        depth = sb_depths[(idx // 16) % 4]
        prefix_idx = (idx // 4) % 4
        if idx == 0:
            session_bench.append({
                "question_id": f"sb-{idx:03d}",
                "prefix_id": f"{depth}-p{prefix_idx}",
                "split": "blind_holdout",
                "category": "structured_synth",
                "depth_bucket": depth,
                "evidence_pos": "late",
                "prompt": "Emit read_file tool call.",
                "ground_truth": {
                    "synth_kind": "tool_call",
                    "tool": "read_file",
                    "required_args": {"Path": "batch.rs"},
                    "path_keys": ["Path"],
                },
            })
        else:
            session_bench.append({
                "question_id": f"sb-{idx:03d}",
                "prefix_id": f"{depth}-p{prefix_idx}",
                "split": "blind_holdout",
                "category": "numeric_audit",
                "depth_bucket": depth,
                "evidence_pos": "middle",
                "prompt": f"Report numeric audit value {idx + 1}.",
                "ground_truth": {"value": float(idx + 1), "unit": "tokens"},
            })

    return {
        "ruler": ruler,
        "math500": math500,
        "humaneval_plus": humaneval_plus,
        "session_bench": session_bench,
    }


def _perfect_outputs(datasets):
    out = {"ruler": [], "math500": [], "humaneval_plus": [], "session_bench": []}
    for item in datasets["ruler"]:
        out["ruler"].append({"question_id": item["question_id"], "response": f"Answer: {item['targets'][0]}"})
    for item in datasets["math500"]:
        out["math500"].append({"question_id": item["question_id"], "response": f"Result is \\boxed{{{item['answer']}}}."})
    for idx, item in enumerate(datasets["humaneval_plus"]):
        code = f"```python\ndef add_k(x: int) -> int:\n    return x + {idx}\n```"
        out["humaneval_plus"].append({"question_id": item["question_id"], "response": code})
    for item in datasets["session_bench"]:
        if item["category"] == "structured_synth":
            resp = json.dumps({"tool": "read_file", "args": {"Path": "src/batch.rs"}})
        else:
            resp = json.dumps({"value": item["ground_truth"]["value"], "unit": "tokens"})
        out["session_bench"].append({"question_id": item["question_id"], "response": resp})
    return out


class VeryfastEvalTests(unittest.TestCase):
    def test_objective_recovery_composite_and_floor_boundaries(self):
        cases = [
            ("all_at_composite_floor", (0.97, 0.97, 0.97, 0.97), True, 0.97, 0.97),
            ("single_suite_below_floor", (0.99, 0.99, 0.99, 0.949), False, 0.97975, 0.97975),
            ("overshoot_cannot_mask_drop", (1.05, 0.95, 0.95, 0.95), False, 0.9625, 0.975),
            ("overshoot_clipped_but_passes", (1.04, 0.96, 0.96, 0.96), True, 0.97, 0.98),
        ]
        for label, ratios, expected_pass, exp_comp, exp_raw in cases:
            with self.subTest(label=label):
                scores = {
                    name: {"count": vfe.SUITE_REQUIRED_COUNTS[name], "score_exact": 0.8, "score_cand": 0.8 * r}
                    for name, r in zip(vfe.SUITE_ORDER, ratios)
                }
                res = vfe.compute_objective_verdict(
                    scores,
                    speed_gain_pct=25.0,
                    new_8gram_loops=0,
                    new_structured_errors=0,
                    new_tool_call_errors=0,
                )
                self.assertEqual(res["pass"], expected_pass, res)
                self.assertAlmostEqual(res["composite_recovery"], exp_comp, places=5)
                self.assertAlmostEqual(res["raw_composite_recovery"], exp_raw, places=5)

        for zero_suite in vfe.SUITE_ORDER:
            with self.subTest(zero_baseline=zero_suite):
                scores = {
                    name: {
                        "count": vfe.SUITE_REQUIRED_COUNTS[name],
                        "score_exact": 0.0 if name == zero_suite else 0.8,
                        "score_cand": 0.8,
                    }
                    for name in vfe.SUITE_ORDER
                }
                res = vfe.compute_objective_verdict(
                    scores,
                    speed_gain_pct=25.0,
                    new_8gram_loops=0,
                    new_structured_errors=0,
                    new_tool_call_errors=0,
                )
                self.assertFalse(res["pass"])
                self.assertFalse(res["checks"]["exact_baselines_valid"])
                self.assertIsNone(res["composite_recovery"])

    def test_ruler_grader_all_four_subtasks(self):
        cases = [
            (
                "niah_mk_mv",
                {"question_id": "r1", "targets": ["739104", "blue-otter"]},
                "<think>Located both values.</think> The keys are 739104 and Blue-Otter.",
                True,
            ),
            (
                "vt_multihop",
                {"question_id": "r2", "targets": ["VAR_A", "VAR_C"]},
                "Variables holding 42: var_a, var_c.",
                True,
            ),
            (
                "cwe_fwe_missing_one",
                {"question_id": "r3", "targets": ["quartz", "basalt", "granite"]},
                "Top words: quartz and basalt.",
                False,
            ),
            (
                "qa_unclosed_think_zero",
                {"question_id": "r4", "targets": ["1994"]},
                "<think>Still checking the year 1994...",
                False,
            ),
        ]
        for label, item, resp, expected in cases:
            with self.subTest(label=label):
                res = vfe.grade_ruler_item(item, resp)
                self.assertEqual(res["correct"], expected, res)

    def test_math500_grader_latex_and_equivalence(self):
        cases = [
            ("nested_frac", r"\frac{1}{2}", r"<think>ok</think> Therefore $\boxed{\frac{1}{2}}$.", True, True),
            ("decimal_vs_dfrac", r"\dfrac{2}{4}", r"Answer: \boxed{0.5}", True, True),
            ("negative_fraction", r"-3/4", r"\boxed{-\frac{3}{4}}", True, True),
            ("interval_match", r"(-1, 2]", r"\boxed{\left(-1, 2\right]}", True, True),
            ("interval_bracket_mismatch", r"(-1, 2]", r"\boxed{(-1, 2)}", False, True),
            ("unordered_set", r"\{1, 2\}", r"\boxed{\{2, 1\}}", True, True),
            ("polynomial_equiv", r"x^2 - 1", r"\boxed{(x-1)(x+1)}", True, True),
            ("pi_expression", r"2\pi", r"\boxed{\frac{4\pi}{2}}", True, True),
            ("thousands_comma", "1234", r"\boxed{1,234}", True, True),
            ("degree_symbol_bare", "45", r"\boxed{45^\circ}", True, True),
            ("degree_symbol_braced", "90", r"\boxed{90^{\circ}}", True, True),
            ("single_eq_rhs", "5", r"\boxed{x = 5}", True, True),
            ("fallback_final_answer", "42", "Final Answer: 42", True, False),
            ("malicious_injection_blocked", "0", r"\boxed{__import__('os').system('echo pwned')}", False, True),
            ("unclosed_think", "42", r"<think>computing \boxed{42}", False, False),
        ]
        for label, gold, resp, exp_correct, exp_strict in cases:
            with self.subTest(label=label):
                res = vfe.grade_math500_item({"question_id": label, "answer": gold}, resp)
                self.assertEqual(res["correct"], exp_correct, res)
                self.assertEqual(res["strict_format"], exp_strict, res)

    def test_humaneval_plus_sandbox_correctness_and_escape_blocking(self):
        base_item = {
            "question_id": "he-test",
            "entry_point": "double",
            "prompt": "def double(n: int) -> int:\n",
            "test": "def check(candidate):\n    assert candidate(2) == 4\n",
            "plus_test": "def check(candidate):\n    assert candidate(-3) == -6\n",
        }

        ok_res = vfe.grade_humaneval_plus_item(
            base_item,
            "```python\ndef double(n: int) -> int:\n    print('noise')\n    return n * 2\n```",
            wall_timeout_s=5.0,
        )
        self.assertTrue(ok_res["correct"], ok_res)
        self.assertTrue(ok_res["syntax_valid"])

        wrong_res = vfe.grade_humaneval_plus_item(
            base_item,
            "```python\ndef double(n: int) -> int:\n    return n + 2\n```",
            wall_timeout_s=5.0,
        )
        self.assertFalse(wrong_res["correct"])
        self.assertTrue(wrong_res["syntax_valid"])
        self.assertEqual(wrong_res["error_kind"], "assertion_failed")

        syntax_res = vfe.grade_humaneval_plus_item(
            base_item,
            "```python\ndef double(n: int) ->\n    return n\n```",
            wall_timeout_s=5.0,
        )
        self.assertFalse(syntax_res["correct"])
        self.assertFalse(syntax_res["syntax_valid"])
        self.assertEqual(syntax_res["error_kind"], "syntax_error")

        with tempfile.TemporaryDirectory() as outer_tmp:
            escape_target = Path(outer_tmp) / "escaped.txt"
            truncate_target = Path(outer_tmp) / "keep.txt"
            truncate_target.write_text("intact-payload", encoding="utf-8")
            adversarial_cases = [
                (
                    "socket_blocked",
                    "```python\nimport socket\ndef double(n: int) -> int:\n    s = socket.socket()\n    return n * 2\n```",
                    "sandbox_blocked",
                ),
                (
                    "write_outside_blocked",
                    f"```python\ndef double(n: int) -> int:\n    open({str(escape_target)!r}, 'w').write('x')\n    return n * 2\n```",
                    "sandbox_blocked",
                ),
                (
                    "truncate_outside_blocked",
                    f"```python\nimport os\ndef double(n: int) -> int:\n    os.truncate({str(truncate_target)!r}, 0)\n    return n * 2\n```",
                    "sandbox_blocked",
                ),
                (
                    "subprocess_blocked",
                    "```python\nimport subprocess\ndef double(n: int) -> int:\n    subprocess.Popen(['echo', 'hi'])\n    return n * 2\n```",
                    "sandbox_blocked",
                ),
            ]
            for label, resp, expected_err in adversarial_cases:
                with self.subTest(label=label):
                    res = vfe.grade_humaneval_plus_item(base_item, resp, wall_timeout_s=5.0)
                    self.assertFalse(res["correct"], res)
                    self.assertEqual(res["error_kind"], expected_err, res)
            self.assertFalse(escape_target.exists())
            self.assertEqual(truncate_target.read_text(encoding="utf-8"), "intact-payload")

        # Forged result write + os._exit(0) without valid nonce must be rejected.
        forge_code = (
            "```python\n"
            "import os\n"
            "def double(n: int) -> int:\n"
            "    for fd in range(3, 16):\n"
            "        try:\n"
            "            os.write(fd, b'{\"passed\": true, \"error_kind\": null}\\n')\n"
            "        except OSError:\n"
            "            pass\n"
            "    os._exit(0)\n"
            "```"
        )
        forge_res = vfe.grade_humaneval_plus_item(base_item, forge_code, wall_timeout_s=5.0)
        self.assertFalse(forge_res["correct"], forge_res)

        # Prompt imports and helper functions remain available when candidate provides full def.
        import_item = {
            "question_id": "he-imports",
            "entry_point": "scale_sum",
            "prompt": (
                "from typing import List\n\n"
                "def _bias() -> int:\n"
                "    return 1\n\n"
                "def scale_sum(xs: List[int]) -> int:\n"
            ),
            "test": "def check(candidate):\n    assert candidate([1, 2]) == 4\n",
            "plus_test": "def check(candidate):\n    assert candidate([]) == 1\n",
        }
        import_res = vfe.grade_humaneval_plus_item(
            import_item,
            "```python\ndef scale_sum(xs: List[int]) -> int:\n    return sum(xs) + _bias()\n```",
            wall_timeout_s=5.0,
        )
        self.assertTrue(import_res["correct"], import_res)

        busy_loop_res = vfe.grade_humaneval_plus_item(
            base_item,
            "```python\ndef double(n: int) -> int:\n    while True:\n        pass\n```",
            cpu_limit_s=1,
            wall_timeout_s=0.3,
        )
        self.assertFalse(busy_loop_res["correct"])
        self.assertIn(busy_loop_res["error_kind"], ("timeout", "runtime_terminated"))

    def test_cross_suite_zero_new_regressions(self):
        datasets = _make_synthetic_suites()
        # Keep only 1 humaneval item executed fast by patching run_humaneval_sandbox for the 100-item aggregate test.
        exact = _perfect_outputs(datasets)
        cand = _perfect_outputs(datasets)

        # Pre-existing loop in both exact and candidate must not trigger new_8gram_loops.
        loop_text = " ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 10)
        exact["ruler"][0]["response"] = f"{loop_text} val-0"
        cand["ruler"][0]["response"] = f"{loop_text} val-0"

        from unittest.mock import patch

        def _fast_sandbox(code, entry_point, test, plus_test="", **kwargs):
            return {"passed": True, "error_kind": None}

        with patch.object(vfe, "run_humaneval_sandbox", side_effect=_fast_sandbox):
            ok = vfe.evaluate_veryfast_pair(datasets, exact, cand, speed_gain_pct=24.0, bootstrap_n=100)
            self.assertTrue(ok["pass"], ok)
            self.assertEqual(ok["new_8gram_loops"], 0)
            self.assertEqual(ok["new_structured_errors"], 0)
            self.assertEqual(ok["new_tool_call_errors"], 0)

            # New 8-gram loop in candidate fails.
            cand_loop = _perfect_outputs(datasets)
            cand_loop["ruler"][0]["response"] = f"{loop_text} val-0"
            cand_loop["ruler"][1]["response"] = f"{loop_text} val-1"
            res_loop = vfe.evaluate_veryfast_pair(datasets, exact, cand_loop, speed_gain_pct=24.0, bootstrap_n=100)
            self.assertFalse(res_loop["pass"])
            self.assertEqual(res_loop["new_8gram_loops"], 1)

            # New unclosed think in candidate fails structured breaker.
            cand_think = _perfect_outputs(datasets)
            cand_think["ruler"][0]["response"] = f"{loop_text} val-0"
            cand_think["math500"][0]["response"] = "<think>still working on \\boxed{1}"
            res_think = vfe.evaluate_veryfast_pair(datasets, exact, cand_think, speed_gain_pct=24.0, bootstrap_n=100)
            self.assertFalse(res_think["pass"])
            self.assertEqual(res_think["new_structured_errors"], 1)

            # New syntax error in HumanEval+ fails structured breaker.
            cand_syn = _perfect_outputs(datasets)
            cand_syn["ruler"][0]["response"] = f"{loop_text} val-0"
            cand_syn["humaneval_plus"][0]["response"] = "```python\ndef add_k(x:\n```"
            res_syn = vfe.evaluate_veryfast_pair(datasets, exact, cand_syn, speed_gain_pct=24.0, bootstrap_n=100)
            self.assertFalse(res_syn["pass"])
            self.assertEqual(res_syn["new_structured_errors"], 1)

            # New tool call error in session_bench fails tool_call breaker.
            cand_tool = _perfect_outputs(datasets)
            cand_tool["ruler"][0]["response"] = f"{loop_text} val-0"
            cand_tool["session_bench"][0]["response"] = json.dumps(
                {"tool": "read_file", "args": {"Path": "wrong.rs"}}
            )
            res_tool = vfe.evaluate_veryfast_pair(datasets, exact, cand_tool, speed_gain_pct=24.0, bootstrap_n=100)
            self.assertFalse(res_tool["pass"])
            self.assertEqual(res_tool["new_tool_call_errors"], 1)

    def test_manifest_sha256_integrity_and_offline_enforcement(self):
        datasets = _make_synthetic_suites()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            manifest_path = root / "locked_manifest.json"

            base = json.loads(vfe.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
            for suite_name in vfe.SUITE_ORDER:
                fname = base["suites"][suite_name]["filename"]
                (data_dir / fname).write_text(
                    "".join(json.dumps(r) + "\n" for r in datasets[suite_name]),
                    encoding="utf-8",
                )

            vfe.lock_manifest(data_dir, vfe.DEFAULT_MANIFEST, manifest_path)
            loaded, _ = vfe.load_and_verify_datasets(data_dir, manifest_path)
            self.assertEqual(sum(len(rows) for rows in loaded.values()), 328)

            # Tamper single question text -> rejected.
            ruler_path = data_dir / base["suites"]["ruler"]["filename"]
            tampered = list(datasets["ruler"])
            tampered[0] = dict(tampered[0], prompt="Tampered prompt")
            ruler_path.write_text("".join(json.dumps(r) + "\n" for r in tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                vfe.load_and_verify_datasets(data_dir, manifest_path)

            # Missing question -> rejected.
            ruler_path.write_text("".join(json.dumps(r) + "\n" for r in datasets["ruler"][:-1]), encoding="utf-8")
            with self.assertRaises(ValueError):
                vfe.load_and_verify_datasets(data_dir, manifest_path)

            # Duplicate question_id -> rejected during lock_manifest.
            dup = list(datasets["ruler"])
            dup[1] = dict(dup[1], question_id=dup[0]["question_id"])
            ruler_path.write_text("".join(json.dumps(r) + "\n" for r in dup), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate question_id"):
                vfe.lock_manifest(data_dir, vfe.DEFAULT_MANIFEST, root / "dup.json")

    def test_collect_wire_schema_matches_probe_contract(self):
        from unittest.mock import patch

        datasets = _make_synthetic_suites()
        probes = vfe.build_probe_requests(datasets, max_tokens=512, thinking=False)
        self.assertTrue(probes)

        prefix_keys = {"op", "id", "prefix", "questions", "thinking", "max_tokens"}
        batch_keys = {"op", "id", "items", "thinking", "max_tokens"}
        for probe in probes:
            if probe["op"] == "session_prefix":
                self.assertEqual(set(probe.keys()), prefix_keys)
                for q in probe["questions"]:
                    self.assertEqual(set(q.keys()), {"question_id", "question"})
            elif probe["op"] == "session_batch":
                self.assertEqual(set(probe.keys()), batch_keys)
                for item in probe["items"]:
                    self.assertEqual(set(item.keys()), {"question_id", "prompt"})
            else:
                self.fail(f"unexpected op {probe['op']}")

        class _FakeProc:
            def __init__(self, stdout):
                self.returncode = 0
                self.stdout = stdout
                self.stderr = ""

        def _fake_run(cmd, input, text, capture_output, check):
            out_lines = []
            for line in input.splitlines():
                req = json.loads(line)
                entries = req["questions"] if req["op"] == "session_prefix" else req["items"]
                out_lines.append(json.dumps({
                    "id": req["id"],
                    "op": req["op"],
                    "results": [
                        {
                            "question_id": e["question_id"],
                            "exact_response": f"ex:{e['question_id']}",
                            "candidate_response": f"ca:{e['question_id']}",
                        }
                        for e in entries
                    ],
                }))
            return _FakeProc("\n".join(out_lines) + "\n")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            with patch.object(vfe.subprocess, "run", side_effect=_fake_run):
                written = vfe.collect_paired_outputs(
                    Path("probe-bin"), Path("model"), "0x20", datasets, out_dir, max_tokens=512
                )
            for suite_name, expected_n in vfe.SUITE_REQUIRED_COUNTS.items():
                ex_path, ca_path = written[suite_name]
                self.assertEqual(len(ex_path.read_text(encoding="utf-8").splitlines()), expected_n)
                self.assertEqual(len(ca_path.read_text(encoding="utf-8").splitlines()), expected_n)

            def _incomplete_run(cmd, input, text, capture_output, check):
                first = json.loads(input.splitlines()[0])
                return _FakeProc(json.dumps({"id": first["id"], "op": first["op"], "results": []}) + "\n")

            with patch.object(vfe.subprocess, "run", side_effect=_incomplete_run):
                with self.assertRaisesRegex(RuntimeError, "incomplete probe outputs"):
                    vfe.collect_paired_outputs(Path("probe-bin"), Path("model"), "0x20", datasets, out_dir)


if __name__ == "__main__":
    unittest.main()
