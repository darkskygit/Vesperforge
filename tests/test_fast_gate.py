#!/usr/bin/env python3
"""Deterministic synthetic checks for the fast-precision evaluation gate."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from tools import fast_gate as gate


def fixture(n=gate.MIN_P99_N, width=2, plan="C_TEST"):
    ladder = ["q8", "q6", "q5", "q4"]
    manifest = {
        "quant_ladder": ladder,
        "cells": {
            neighbor: {
                "comparison_case_ids": [f"answer-{index}" for index in range(n)],
                "replay_case_ids": ["tools"],
            }
            for neighbor in gate.NEIGHBORS
        },
    }
    suite = json.dumps(manifest, sort_keys=True).encode()
    normalized_plan = gate.candidate_plan(plan)
    scope = {
        "schema_version": 1, "model_id": "example/test-model", "quant": "q6",
        "lower_quant": "q5", "quant_ladder": ladder,
        "candidate_plan": normalized_plan, "exact_W": width, "commit": "1" * 40,
        "context_bucket": 2, "external_draft": False,
        "suite_sha256": hashlib.sha256(suite).hexdigest(), "sampling_seeds": [1, 2, 3, 4],
    }

    def observations(name):
        return {
            "observed_W": width, "observed_quant": "q5" if name == "lower_quant" else "q6",
            "observed_context_bucket": scope["context_bucket"],
            "observed_external_draft": scope["external_draft"], "applied_plan": "EXACT",
        }

    records = []
    rng = random.Random(19)
    for neighbor in gate.NEIGHBORS:
        for index in range(n):
            exact_nll = rng.uniform(0.8, 1.2)
            exact_correct = index % 10 != 0
            exact_format = index % 23 != 0
            lower_nll_shift = rng.uniform(-0.15, -0.05) if index % 5 == 0 else rng.uniform(0.4, 0.6)
            base_speed = rng.uniform(95, 105)
            arms = {}
            for name, kl, loss, speed_ratio, correct in (
                ("exact", 0, 0, 1, exact_correct),
                ("lower_quant", rng.uniform(0.2, 0.3), lower_nll_shift, 1.1,
                 exact_correct != (index % 100 in (0, 1))),
                ("one_ulp", -1e-7 if index % 7 == 0 else 0.00001, 0.00002, 1,
                 exact_correct != (index % 10 in (0, 1))),
                ("candidate", rng.uniform(0.02, 0.03), rng.uniform(0.02, 0.06), 1.2, exact_correct),
            ):
                # Different decoded outcomes can coexist with small fixed-prefix loss.
                sampled = ["wrong"] * 4 if name == "one_ulp" else ["correct", "wrong", "correct", "wrong"]
                arms[name] = {
                    **observations(name), "kl": kl, "nll": exact_nll + loss, "speed": base_speed * speed_ratio,
                    "task_correct": correct, "format_ok": exact_format, "sampled": sampled,
                }
            arms["candidate"].update(applied_plan=normalized_plan, coverage_hits=2, stock_fallback=False)
            arms["one_ulp"].update(ulp_perturbations=5, max_perturbation_ulp=1)
            records.append({
                "kind": "comparison", "neighbor": neighbor, "case_id": f"answer-{index}",
                "reference_tokens": 64, "arms": arms,
            })
        arms = {
            name: {
                **observations(name), "tokens": 3500, "terminated": True,
                "turns": [{"parsed": True, "args_match": True} for _ in range(20)],
            }
            for name in gate.ARMS
        }
        arms["candidate"].update(applied_plan=normalized_plan, coverage_hits=1, stock_fallback=False)
        arms["one_ulp"].update(ulp_perturbations=20, max_perturbation_ulp=1)
        records.append({"kind": "replay", "neighbor": neighbor, "case_id": "tools", "arms": arms})
    return scope, records, suite


class FastGateTests(unittest.TestCase):
    def test_zero_coverage_veto(self):
        scope, rows, suite = fixture()
        for row in rows:
            row["arms"]["candidate"].update(coverage_hits=0, applied_plan=None)
        verdict = gate.evaluate(scope, rows, suite)
        self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
        self.assertEqual(verdict["coverage_hits"], 0)
        self.assertFalse(verdict["pareto_ok"])

    def test_partial_fallback_plan_mismatch_and_grade_failures_veto(self):
        scope, rows, suite = fixture()
        rows[0]["arms"]["candidate"].update(stock_fallback=True)
        rows[1]["arms"]["candidate"].update(format_ok=False)
        rows[2]["arms"]["one_ulp"].update(format_ok=False)
        rows[3]["arms"]["candidate"].update(applied_plan="C_OTHER")
        verdict = gate.evaluate(scope, rows, suite)
        self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
        self.assertGreater(verdict["coverage_hits"], 0)
        self.assertEqual(len(verdict["issues"]), 4)
        for fault in ("stock fallback", "candidate failed to preserve exact format",
                      "one_ulp failed to preserve exact format", "applied_plan differs"):
            self.assertTrue(any(fault in issue for issue in verdict["issues"]))

    def test_p99_refuses_insufficient_independent_cases(self):
        scope, rows, suite = fixture(298)
        self.assertEqual(gate.MIN_P99_N, 299)
        self.assertIsNone(gate.p99_upper_rank(298))
        self.assertEqual(gate.p99_upper_rank(299), 299)
        self.assertEqual(gate.p99_upper_rank(1000), 996)
        verdict = gate.evaluate(scope, rows, suite)
        self.assertEqual(verdict["p99_n"], 298)
        self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
        self.assertIn("shortfall 1", verdict["issues"][0])
        self.assertEqual(len(verdict["issues"]), len(gate.NEIGHBORS))

    def test_exact_clone_passes_when_lower_quant_sometimes_improves_and_ulp_flips(self):
        scope, rows, suite = fixture()
        comparisons = [row["arms"] for row in rows if row["kind"] == "comparison"]
        for arms in comparisons:
            for metric in ("nll", "task_correct", "format_ok", "sampled"):
                arms["candidate"][metric] = arms["exact"][metric]
            arms["candidate"]["kl"] = -1e-7
        better_nll = sum(a["lower_quant"]["nll"] < a["exact"]["nll"] for a in comparisons)
        self.assertGreater(better_nll / len(comparisons), 0.19)
        self.assertLess(better_nll / len(comparisons), 0.21)
        self.assertTrue(any(a["lower_quant"]["task_correct"] and not a["exact"]["task_correct"]
                            for a in comparisons))
        self.assertTrue(any(not a["exact"]["format_ok"] for a in comparisons))
        verdict = gate.evaluate(scope, rows, suite)
        self.assertEqual(verdict["verdict"], "CERTIFIED", verdict["issues"])
        self.assertEqual(verdict["eql_ub95"], 0)
        accuracy = verdict["cells"]["code"]["task_accuracy"]["one_ulp_vs_exact"]
        self.assertGreater(accuracy["losses"], 0)
        self.assertEqual(accuracy["losses"], accuracy["gains"])

    def test_mcnemar_accepts_isolated_loss_and_rejects_significant_regressions(self):
        one_loss = [{"exact": {"task_correct": True}, "candidate": {"task_correct": False}}]
        for count, p_value, significant in ((1, 0.5, False), (4, 0.0625, False), (5, 0.03125, True)):
            result = gate.task_accuracy(one_loss * count, "exact", "candidate")
            self.assertEqual(result["p_value"], p_value)
            self.assertEqual(result["significant_degradation"], significant)
        scope, rows, suite = fixture()
        for row in rows[:20]:
            row["arms"]["candidate"]["task_correct"] = False
        verdict = gate.evaluate(scope, rows, suite)
        self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
        self.assertTrue(any("regressed against exact" in issue for issue in verdict["issues"]))
        self.assertTrue(any("regressed against lower_quant" in issue for issue in verdict["issues"]))

    def test_one_ulp_decoding_divergence_and_systematic_shift(self):
        scope, rows, suite = fixture()
        passing = gate.evaluate(scope, rows, suite)
        self.assertEqual(passing["verdict"], "CERTIFIED")
        cell = passing["cells"]["code"]
        self.assertEqual(cell["sampling"]["D_seed"], 0)
        self.assertEqual(cell["sampling"]["cross_seed_tv_to_exact"]["one_ulp"], 0.5)
        self.assertLess(cell["comparison"]["one_ulp"]["eql_ub95"], 1)
        for row in rows:
            if row["kind"] == "comparison":
                row["arms"]["candidate"]["nll"] = row["arms"]["exact"]["nll"] + 0.5
        shifted = gate.evaluate(scope, rows, suite)
        self.assertGreaterEqual(shifted["eql_ub95"], 1)
        self.assertEqual(shifted["verdict"], "NOT_CERTIFIED")
        self.assertLess(shifted["cells"]["code"]["comparison"]["one_ulp"]["eql_ub95"], 1)

    def test_paired_bootstrap_propagates_anchor_uncertainty(self):
        _, rows, _ = fixture(299)
        arms = [row["arms"] for row in rows if row["neighbor"] == "code" and row["kind"] == "comparison"]
        for index, row in enumerate(arms):
            row["candidate"]["kl"] = 0.24
            row["lower_quant"]["kl"] = 0.5 if index % 2 else 0.001
        result = gate.comparison_bounds(arms)
        self.assertLess(result["candidate"]["eql"], 1)
        self.assertGreater(result["candidate"]["eql_ub95"], 1)

    def test_deficient_anchor_cannot_certify(self):
        _, records, _ = fixture(10)
        rows = [row["arms"] for row in records if row["neighbor"] == "code" and row["kind"] == "comparison"]
        for row in rows:
            row["lower_quant"]["nll"] = row["exact"]["nll"]
        result = gate.comparison_bounds(rows)
        self.assertFalse(result["anchor_ok"])
        self.assertIsNone(result["candidate"]["eql_ub95"])

    def test_quality_loss_without_speed_dominance_is_rejected(self):
        scope, rows, suite = fixture()
        for row in rows:
            if row["kind"] == "comparison":
                row["arms"]["candidate"]["speed"] = row["arms"]["exact"]["speed"]
        result = gate.evaluate(scope, rows, suite)
        self.assertLess(result["eql_ub95"], 1)
        self.assertFalse(result["pareto_ok"])
        self.assertEqual(result["verdict"], "NOT_CERTIFIED")

    def test_single_worst_neighbor_tail_vetoes(self):
        scope, rows, suite = fixture()
        worst = next(row for row in rows if row["neighbor"] == "multilingual")
        worst["arms"]["candidate"]["kl"] = 0.5
        result = gate.evaluate(scope, rows, suite)
        self.assertEqual(result["verdict"], "NOT_CERTIFIED")
        self.assertTrue(result["pareto_ok"])
        self.assertLess(result["eql_ub95"], 1)
        self.assertEqual([name for name, cell in result["cells"].items() if cell["issues"]], ["multilingual"])
        self.assertGreater(result["cells"]["multilingual"]["comparison"]["candidate"]["p99_kl_gap_ub95"], 0)

    def test_width_two_certificate_cannot_use_other_width_evidence(self):
        scope, rows, suite = fixture()
        result = gate.evaluate(scope, rows, suite)
        self.assertEqual(result["verdict"], "CERTIFIED")
        self.assertEqual(result["exact_W"], 2)
        self.assertEqual(result["commit"], scope["commit"])
        self.assertEqual(result["candidate_plan"], scope["candidate_plan"])
        self.assertEqual(result["model_id"], scope["model_id"])
        self.assertEqual(result["quant"], scope["quant"])
        self.assertEqual(result["context_bucket"], scope["context_bucket"])
        self.assertEqual(result["external_draft"], scope["external_draft"])
        result = gate.evaluate({**scope, "exact_W": 3}, rows, suite)
        self.assertEqual(result["verdict"], "NOT_CERTIFIED")
        self.assertTrue(any("observed width differs" in issue for issue in result["issues"]))
        singleton = {**scope, "exact_W": 1}
        self.assertEqual(gate.evaluate(singleton, [], suite)["verdict"], "NOT_CERTIFIED")
        self.assertEqual(gate.plan_matrix(singleton, gate.parse_suite(suite)[1])["arms"], {
            "exact": {"precision": "exact", "quant": scope["quant"]},
        })

    def test_replay_reports_truncated_and_failed_runs(self):
        scope, rows, suite = fixture()
        replay = next(row for row in rows if row["kind"] == "replay")
        candidate = replay["arms"]["candidate"]
        candidate["terminated"] = False
        candidate["turns"].pop()
        candidate["turns"][0] = {"parsed": True, "args_match": False}
        for name in ("exact", "one_ulp"):
            replay["arms"][name].update(tokens=0, turns=[], terminated=False)
        result = gate.evaluate(scope, rows, suite)
        rates = result["cells"][replay["neighbor"]]["replay"]["candidate"]
        self.assertEqual(rates["parse_rate"], 19 / 20)
        self.assertEqual(rates["args_match_rate"], 18 / 20)
        self.assertEqual(rates["termination_rate"], 0)
        self.assertEqual(result["verdict"], "NOT_CERTIFIED")
        for name in ("exact", "one_ulp"):
            self.assertTrue(any(f"{name} needs a complete" in issue for issue in result["issues"]))
        candidate["tokens"] = 0
        result = gate.evaluate(scope, rows, suite)
        self.assertIn("tokens must be positive", result["issues"][0])

    def test_scope_and_control_observations_match_suite(self):
        scope, rows, suite = fixture()
        judge = rows[0]["arms"]
        judge["lower_quant"]["observed_quant"] = scope["quant"]
        judge["exact"]["observed_context_bucket"] = scope["context_bucket"] + 1
        judge["one_ulp"]["observed_external_draft"] = True
        judge["exact"]["applied_plan"] = "C_TEST"
        result = gate.evaluate(scope, rows, suite)
        self.assertEqual(result["verdict"], "NOT_CERTIFIED")
        self.assertFalse(result["pareto_ok"])
        for issue in ("lower_quant observed_quant", "exact observed_context_bucket",
                      "one_ulp observed_external_draft", "exact applied_plan"):
            self.assertTrue(any(issue in reason for reason in result["issues"]))
        with self.assertRaisesRegex(ValueError, "quant_ladder differs"):
            gate.evaluate({**scope, "quant_ladder": ["q6", "q5", "q4"]}, rows, suite)
        with self.assertRaisesRegex(ValueError, "suite_sha256 differs"):
            gate.evaluate(scope, rows, suite + b" ")

    def test_empty_malformed_duplicate_and_missing_cell_are_refused(self):
        scope, rows, suite = fixture(3)
        with self.subTest("empty"):
            self.assertEqual(gate.evaluate(scope, [], suite)["p99_n"], 0)
            self.assertEqual(gate.evaluate(scope, [], suite)["verdict"], "NOT_CERTIFIED")
        with self.subTest("duplicate"):
            result = gate.evaluate(scope, [rows[0], rows[0]], suite)
            self.assertIn("duplicate", result["issues"][0])
        with self.subTest("nonfinite"):
            rows[0]["arms"]["candidate"]["kl"] = float("nan")
            result = gate.evaluate(scope, rows, suite)
            self.assertIn("finite", result["issues"][0])
            rows[0]["arms"]["candidate"]["kl"] = -2e-6
            self.assertIn("candidate.kl", gate.evaluate(scope, rows, suite)["issues"][0])
            rows[0]["arms"]["exact"]["kl"] = -1e-7
            self.assertIn("exact.kl", gate.evaluate(scope, rows, suite)["issues"][0])
            rows[0]["arms"]["exact"]["kl"] = 0
            rows[0]["arms"]["candidate"]["kl"] = 0.025
        with self.subTest("1-ULP control never applied"):
            rows[0]["arms"]["one_ulp"]["ulp_perturbations"] = 0
            result = gate.evaluate(scope, rows, suite)
            self.assertIn("ulp_perturbations", result["issues"][0])
            rows[0]["arms"]["one_ulp"]["ulp_perturbations"] = 5
        with self.subTest("missing neighbor"):
            result = gate.evaluate(scope, [row for row in rows if row["neighbor"] != "tool_call"], suite)
            self.assertEqual(result["p99_n"], 0)
            self.assertIsNone(result["eql_ub95"])
            self.assertEqual(result["verdict"], "NOT_CERTIFIED")

    def test_plan_and_both_receipt_formats_use_same_scope(self):
        scope, rows, suite = fixture(width=4)
        with tempfile.TemporaryDirectory() as tmp:
            suite_path = Path(tmp) / "suite.json"
            suite_path.write_bytes(suite)
            captured = io.StringIO()
            with redirect_stdout(captured):
                status = gate.main([
                    "plan-matrix", "--model-id", scope["model_id"], "--quant", scope["quant"],
                    "--suite", str(suite_path), "--candidate-plan", scope["candidate_plan"],
                    "--width", str(scope["exact_W"]), "--commit", scope["commit"],
                    "--context-bucket", str(scope["context_bucket"]),
                    "--seed", "1", "--seed", "2", "--seed", "3", "--seed", "4",
                ])
            self.assertEqual(status, 0)
            plan = json.loads(captured.getvalue())
            self.assertEqual(plan["scope"], scope)
            self.assertEqual(plan["context_upper_tokens"], 32768)
            self.assertEqual([cell["neighbor"] for cell in plan["cells"]], list(gate.NEIGHBORS))
            self.assertTrue(all(cell["neighbor_lanes"] == 3 for cell in plan["cells"]))
            self.assertTrue(all(len(cell["comparison_case_ids"]) == gate.MIN_P99_N for cell in plan["cells"]))

            for fmt in ("json", "jsonl"):
                with self.subTest(fmt):
                    path = Path(tmp) / f"test.{fmt}"
                    output = Path(tmp) / "certificate.json"
                    content = json.dumps({"scope": scope, "records": rows})
                    if fmt == "jsonl":
                        content = "\n".join(map(json.dumps, [{"scope": scope}, *rows]))
                    path.write_text(content, encoding="utf-8")
                    status = gate.main(["evaluate", "--suite", str(suite_path),
                                        "--records", str(path), "--out", str(output)])
                    self.assertEqual(status, 0)
                    result = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(result["exact_W"], 4)
                    self.assertEqual(result["p99_n"], gate.MIN_P99_N)
                    self.assertEqual(result["verdict"], "CERTIFIED")
                    self.assertEqual(len(result["records_sha256"]), 64)
        with self.assertRaisesRegex(ValueError, "next level"):
            gate.evaluate({**scope, "lower_quant": "q4"}, rows, suite)

    def test_cli_refuses_missing_failed_case_and_malformed_receipts(self):
        scope, rows, suite = fixture(gate.MIN_P99_N + 1)
        rows[1]["arms"]["candidate"]["format_ok"] = False
        omitted = rows[1]["case_id"]
        rows.pop(1)
        with tempfile.TemporaryDirectory() as tmp:
            records = Path(tmp) / "receipt.json"
            manifest = Path(tmp) / "suite.json"
            output = Path(tmp) / "result.json"
            manifest.write_bytes(suite)
            command = ["evaluate", "--records", str(records), "--suite", str(manifest)]
            envelopes = (
                (json.dumps({"scope": scope, "records": rows}), f"missing 1, first {omitted!r}"),
                ('{"scope": {}, "scope": {}, "records": []}', "duplicate JSON key"),
                (json.dumps({"scope": scope, "records": [], "extra": 1}), "only scope"),
                ('{"scope": {}, "records": []}\n{}', "must start"),
                (json.dumps({"scope": {**scope, "external_draft": 1}}), "external_draft must be a boolean"),
            )
            for raw, reason in envelopes:
                with self.subTest(reason):
                    data = raw.encode()
                    records.write_bytes(data)
                    self.assertEqual(gate.main([*command, "--out", str(output)]), 1)
                    result = json.loads(output.read_bytes())
                    self.assertEqual(result["verdict"], "NOT_CERTIFIED")
                    self.assertTrue(any(reason in issue for issue in result["issues"]), result["issues"])
                    self.assertEqual(result["records_sha256"], hashlib.sha256(data).hexdigest())
                    if reason.startswith("missing"):
                        self.assertEqual(result["p99_n"], gate.MIN_P99_N)
            with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as exited:
                gate.main([*command, "--out", str(records)])
            self.assertEqual(exited.exception.code, 2)
            self.assertIn("--out must differ from --records", error.getvalue())
            self.assertEqual(records.read_bytes(), data)

    def test_singleton_eligibility_separates_trellis_and_wide_verify_plans(self):
        for plan in ("C_DS41_TRELLIS_NAX", "0x0c000000", "0x0c400000"):
            with self.subTest(singleton_plan=plan):
                scope, rows, suite = fixture(width=1, plan=plan)
                matrix = gate.plan_matrix(scope, gate.parse_suite(suite)[1])
                self.assertTrue(matrix["eligible"])
                self.assertEqual(set(matrix["arms"]), set(gate.ARMS))
                self.assertTrue(all(cell["neighbor_lanes"] == 0 for cell in matrix["cells"]))
                verdict = gate.evaluate(scope, rows, suite)
                self.assertEqual(verdict["verdict"], "CERTIFIED", verdict["issues"])
                self.assertEqual(verdict["exact_W"], 1)
                self.assertEqual(verdict["candidate_plan"], gate.candidate_plan(plan))

        for plan in ("C_DS41_TRELLIS_PREFILL", "C_DS41_PREFILL", "0x04400000"):
            for width in (1, 16):
                with self.subTest(prefill_only=plan, width=width):
                    scope, rows, suite = fixture(width=width, plan=plan)
                    matrix = gate.plan_matrix(scope, gate.parse_suite(suite)[1])
                    self.assertFalse(matrix["eligible"])
                    verdict = gate.evaluate(scope, rows, suite)
                    self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
                    self.assertIn("prefill-only DeepSeek plan", verdict["issues"][0])

        for plan in ("C_DS41_VERIFY_NAX", "0x02000000", "0x0e000000"):
            for bad_width in (1, 2, 15):
                with self.subTest(wide_plan=plan, bad_width=bad_width):
                    scope_bad, rows_bad, suite = fixture(width=bad_width, plan=plan)
                    matrix_bad = gate.plan_matrix(scope_bad, gate.parse_suite(suite)[1])
                    self.assertFalse(matrix_bad["eligible"])
                    self.assertEqual(matrix_bad["arms"], {
                        "exact": {"precision": "exact", "quant": scope_bad["quant"]},
                    })
                    verdict_bad = gate.evaluate(scope_bad, rows_bad, suite)
                    self.assertEqual(verdict_bad["verdict"], "NOT_CERTIFIED")

            with self.subTest(wide_plan=plan, width=16):
                scope_w16, rows_w16, suite_w16 = fixture(width=16, plan=plan)
                matrix_w16 = gate.plan_matrix(scope_w16, gate.parse_suite(suite_w16)[1])
                self.assertTrue(matrix_w16["eligible"])
                self.assertTrue(all(cell["neighbor_lanes"] == 15 for cell in matrix_w16["cells"]))
                verdict_w16 = gate.evaluate(scope_w16, rows_w16, suite_w16)
                self.assertEqual(verdict_w16["verdict"], "CERTIFIED", verdict_w16["issues"])
                self.assertEqual(verdict_w16["exact_W"], 16)

        for width in (2, 16):
            with self.subTest(mixed_ds41_mask="0x0e000001", width=width):
                scope_mix, rows_mix, suite_mix = fixture(width=width, plan="0x0e000001")
                matrix_mix = gate.plan_matrix(scope_mix, gate.parse_suite(suite_mix)[1])
                self.assertFalse(matrix_mix["eligible"])
                verdict_mix = gate.evaluate(scope_mix, rows_mix, suite_mix)
                self.assertEqual(verdict_mix["verdict"], "NOT_CERTIFIED")
                self.assertIn("non-DeepSeek bits", verdict_mix["issues"][0])


def self_test():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FastGateTests)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(self_test())
