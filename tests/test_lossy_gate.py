from functools import partial
import json
import math
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import lossy_gate as gate


# Fake probe catalog matching the bundled tools/lossy_gate_plans.json active plans.
C_VERIFY_NAX_QMV = 1 << 20
C_VERIFY_NAX_SDPA = 1 << 21
C_DS41_PREFILL = 1 << 22
CATALOG = {
    "plans": {
        "EXACT": 0,
        "C_BAILING_PREFILL": 0x20,
        "C_ERNIE55_PREFILL": 0x40,
        "C_QWEN_DFLASH_QMM": 0x80,
        "K_QWEN27_ROT4_KV": 0x100,
        "C_VERIFY_NAX_QMV": C_VERIFY_NAX_QMV,
        "C_VERIFY_NAX_SDPA": C_VERIFY_NAX_SDPA,
        "C_DS41_PREFILL": C_DS41_PREFILL,
        "K_DS41_PREFILL_INT8": 0x400,
    },
    "masks": {
        "C": 0x0070_00ff,
        "K": 0x0000_0f00,
        "W": 0x000f_f000,
    },
}

parse_plan = partial(gate.parse_plan, catalog=CATALOG)
plan_class = partial(gate.plan_class, catalog=CATALOG)
receipt_for = partial(gate.receipt, catalog=CATALOG)
summarize = partial(gate.summarize, catalog=CATALOG)
verdict = partial(gate.verdict, catalog=CATALOG)


def run_gate(args):
    with patch.object(gate, "load_plans", return_value=CATALOG):
        return gate.main(args)


def stats(kl=0.0, margin=3.0, exact_top1=7, cand_top1=7, nll_exact=2.0, nll_cand=2.0, finite=1):
    return {
        "kl_full": kl, "kl_top128": kl, "exact_margin": margin, "cand_margin": margin,
        "nll_exact": nll_exact, "nll_cand": nll_cand,
        "exact_top1": exact_top1, "cand_top1": cand_top1, "finite": finite,
    }


def teacher(kls, depth=1000, **overrides):
    return {"id": "t", "op": "teacher",
            "steps": [{"depth": depth + i, "stats": stats(kl=kl, **overrides)} for i, kl in enumerate(kls)]}


def fr256(kls, errors, every=16):
    return {"id": "f", "op": "fr256", "steps": [stats(kl=kl) for kl in kls],
            **({"probe_every": every} if every != 16 else {}),
            "states": [{"step": every * (i + 1), "relative_frobenius": e} for i, e in enumerate(errors)]}


def suite_records(kl=0.0, needle_hits=64, divergence=None, mismatches=0, fr_kls=None, fr_errors=None):
    """A full record set. The defaults describe a lossless candidate."""
    return [
        {"id": "r", "op": "rollback", "steps": 256, "bit_mismatches": mismatches},
        teacher([kl] * 512),
        fr256(fr_kls if fr_kls is not None else [kl] * 256,
              fr_errors if fr_errors is not None else [1e-4] * 16),
        {"id": "w", "op": "width", "steps": 256, "seeds_equal": True, "widths": [2],
         "first_divergence_by_width": {"2": [divergence, None]}},
        {"id": "n", "op": "needles", "hits": [True] * needle_hits + [False] * (64 - needle_hits)},
    ]


def width_record(op, widths=(1, 2, 4), **overrides):
    row = {"op": op, "id": op, "steps": 64, "seeds_equal": True, "widths": list(widths),
           "first_divergence_by_width": {str(width): [None] * width for width in widths}}
    if op == "mtp":
        row["mtp_verify_steps_by_width"] = {str(width): 32 for width in widths}
    return row | overrides


def nax_width_record(op, widths=(1, 2, 4), **overrides):
    return width_record(op, widths, **overrides) | {
        "nax_verify_calls_by_width": {str(width): 100 for width in widths},
        "nax_verify_sdpa_calls_by_width": {str(width): 100 for width in widths},
        "distinct_divergence_by_width": {str(width): [None] * width for width in widths},
        "bit_exact_self_consistent": True,
        "token_trajectory_match": True,
    }


def dflash_suite_records(rows=8, teacher_blocks=64, fr_committed=None):
    if fr_committed is None:
        fr_committed = [rows] * 32
    records = suite_records()
    t_steps = []
    for block in range(teacher_blocks):
        for row_idx in range(rows):
            t_steps.append({"depth": 1000 + block * rows + row_idx, "row_idx": row_idx, "stats": stats()})
    records[1] = {
        "id": "t",
        "op": "teacher",
        "steps": t_steps,
        "dflash_verify_rows": rows,
        "dflash_verify_steps": teacher_blocks,
    }
    fr_steps = []
    states = []
    for count in fr_committed:
        start = len(fr_steps)
        for row_idx in range(count):
            step = stats()
            step["row_idx"] = row_idx
            fr_steps.append(step)
        if start // 16 < min(len(fr_steps), 256) // 16:
            states.append({"step": len(fr_steps), "relative_frobenius": 1e-4})
    records[2] = {
        "id": "f",
        "op": "fr256",
        "steps": fr_steps,
        "committed": list(fr_committed),
        "states": states,
        "dflash_verify_rows": rows,
        "dflash_verify_steps": len(fr_committed),
    }
    records.append({"op": "session_prefix_batch", "id": "prefix_batch"})
    for record in records:
        record.setdefault("dflash_verify_rows", rows)
        default_steps = 2 * ((record["steps"] + rows - 1) // rows) if record["op"] == "rollback" else 3
        record.setdefault("dflash_verify_steps", default_steps)
    return records


class PlanClassTest(unittest.TestCase):
    def test_loosest_class_decides(self):
        self.assertEqual(plan_class(0x20), "C")
        self.assertEqual(plan_class(0x400), "K")
        self.assertEqual(plan_class(0x1000 | 0x20), "W")
        self.assertEqual(plan_class(0x420), "K")
        with self.assertRaises(ValueError):
            plan_class(0)
        with self.assertRaises(ValueError):
            plan_class(1 << 24)
        for retired in ("W_HOT_HI6", "0x1", "0x10", "0x1000", "4096"):
            with self.subTest(retired=retired), self.assertRaises(ValueError):
                parse_plan(retired)
        synthetic_w = {
            "plans": CATALOG["plans"] | {"W_SYNTH": 0x1000},
            "masks": CATALOG["masks"],
        }
        self.assertEqual(gate.parse_plan("0x1000", catalog=synthetic_w), 4096)
        self.assertEqual(gate.parse_plan("4096", catalog=synthetic_w), 4096)
        offline = gate.load_plans(None)
        self.assertEqual(CATALOG, offline)
        for reserved in (1 << 25, 1 << 26, 0x200):
            with self.subTest(reserved=hex(reserved)):
                with self.assertRaises(ValueError):
                    gate.parse_plan(hex(reserved), catalog=offline)
                with self.assertRaises(ValueError):
                    gate.receipt(reserved, "C", [], catalog=offline)


class SummaryTest(unittest.TestCase):
    def test_teacher_metrics(self):
        record = teacher([0.0, 0.01, 0.02, 0.03])
        record["steps"][1]["stats"].update(exact_top1=1, cand_top1=2)            # high-margin flip
        record["steps"][2]["stats"].update(exact_margin=0.5, exact_top1=1, cand_top1=2)  # low margin
        record["steps"][3]["stats"].update(nll_cand=2.2)
        summary = gate.summarize_teacher([record])
        self.assertAlmostEqual(summary["mean_kl"], 0.015)
        self.assertEqual(summary["high_margin_steps"], 3)
        self.assertEqual(summary["high_margin_flips"], 1)
        self.assertAlmostEqual(summary["flip_rate"], 1 / 3)
        self.assertAlmostEqual(summary["delta_nll"], 0.2 / 8.0)

    def test_dflash_row_metrics(self):
        record = teacher([1e-5, 4e-5, 1e-5, 2e-5])
        for i, step in enumerate(record["steps"]):
            step["row_idx"] = i % 2
        record["steps"][1]["stats"]["cand_top1"] = 99
        summary = gate.summarize_teacher([record])
        self.assertEqual(summary["top1_agree"], 0.75)
        self.assertEqual(summary["by_block_row"]["r0"]["steps"], 2)
        self.assertAlmostEqual(summary["r1_mean_kl"], 3e-5)
        self.assertAlmostEqual(summary["r1_to_r0_kl_ratio"], 3)
        self.assertEqual(summary["r1_top1_agree"], 0.5)

    def test_teacher_checks_transition_counts(self):
        cases = (
            ({"requested_transitions": 8, "evaluated_transitions": 8}, True, True),
            ({"requested_transitions": 7, "evaluated_transitions": 7}, True, False),
            ({"requested_transitions": 15, "evaluated_transitions": 8}, False, False),
            ({"requested_transitions": 9, "evaluated_transitions": 9}, False, False),
            ({"requested_transitions": 0, "evaluated_transitions": 0}, False, False),
            ({"requested_transitions": -1, "evaluated_transitions": -1}, False, False),
            ({"requested_transitions": 8, "evaluated_transitions": 8.0}, False, False),
            ({"requested_transitions": True, "evaluated_transitions": True}, False, False),
            ({"requested_transitions": 8}, False, False),
            ({"evaluated_transitions": 8}, False, False),
        )
        for counts, ordinary_pass, dflash_pass in cases:
            with self.subTest(counts=counts):
                for plan, records, expected in (
                    (0x20, [teacher([0.0] * 8)], ordinary_pass),
                    (0x80, dflash_suite_records(teacher_blocks=1), dflash_pass),
                ):
                    record = next(row for row in records if row["op"] == "teacher")
                    record.update(counts)
                    receipt = receipt_for(plan, "C", records, required=("teacher",))
                    self.assertEqual(receipt["summary"]["teacher"]["transitions_complete"], expected)
                    self.assertEqual(receipt["pass"], expected)

        records = dflash_suite_records(teacher_blocks=1)
        records[1].update(requested_transitions=8, evaluated_transitions=8, dflash_verify_steps=2)
        receipt = receipt_for(0x80, "C", records, required=("teacher",))
        self.assertFalse(receipt["summary"]["teacher"]["transitions_complete"])
        self.assertFalse(receipt["pass"])

    def test_dflash_rejects_unexercised_probes(self):
        records = suite_records()
        self.assertTrue(receipt_for(0x20, "C", records)["pass"])
        self.assertFalse(receipt_for(0x80, "C", records)["pass"])
        dflash_records = dflash_suite_records()
        self.assertTrue(receipt_for(0x80, "C", dflash_records)["pass"])
        partial_fr = dflash_suite_records(fr_committed=[8] * 31 + [7, 3])
        self.assertTrue(receipt_for(0x80, "C", partial_fr)["pass"])
        for rows, steps in [(1, 3), (8, 0), (None, 3), (8, None)]:
            dflash_records[-1].update(dflash_verify_rows=rows, dflash_verify_steps=steps)
            receipt = receipt_for(0x80, "C", dflash_records)
            self.assertFalse(receipt["pass"])
            self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["prefix_batch"])

    def test_dflash_rejects_incomplete_or_duplicate_block_rows(self):
        truncated = dflash_suite_records()
        truncated[1]["dflash_verify_steps"] = 4
        truncated[1]["steps"] = truncated[1]["steps"][:1]
        receipt = receipt_for(0x80, "C", truncated)
        self.assertFalse(receipt["pass"])
        self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["t"])
        self.assertFalse(verdict("C", summarize(truncated), required=("teacher",))[1])

        duplicate_row = dflash_suite_records()
        duplicate_row[1]["steps"][1]["row_idx"] = 0
        receipt = receipt_for(0x80, "C", duplicate_row)
        self.assertFalse(receipt["pass"])
        self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["t"])
        self.assertFalse(verdict("C", summarize(duplicate_row), required=("teacher",))[1])

        bad_fr_len = dflash_suite_records(fr_committed=[8] * 31 + [3])
        bad_fr_len[2]["steps"].pop()
        receipt = receipt_for(0x80, "C", bad_fr_len)
        self.assertFalse(receipt["pass"])
        self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["f"])

        bad_fr_dup = dflash_suite_records(fr_committed=[8] * 31 + [3])
        bad_fr_dup[2]["steps"][-1]["row_idx"] = 0
        receipt = receipt_for(0x80, "C", bad_fr_dup)
        self.assertFalse(receipt["pass"])
        self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["f"])
        self.assertFalse(verdict("C", summarize(bad_fr_dup), required=("fr256",))[1])

        reversed_teacher = dflash_suite_records()
        for idx, val in enumerate(reversed(range(8))):
            reversed_teacher[1]["steps"][idx]["row_idx"] = val
        self.assertFalse(receipt_for(0x80, "C", reversed_teacher)["pass"])
        self.assertFalse(verdict("C", summarize(reversed_teacher), required=("teacher",))[1])

        reversed_fr = dflash_suite_records()
        for idx, val in enumerate(reversed(range(8))):
            reversed_fr[2]["steps"][idx]["row_idx"] = val
        self.assertFalse(receipt_for(0x80, "C", reversed_fr)["pass"])
        self.assertFalse(verdict("C", summarize(reversed_fr), required=("fr256",))[1])

        for const_idx in (0, 5):
            const_fr = dflash_suite_records()
            del const_fr[2]["committed"]
            for step in const_fr[2]["steps"]:
                step["row_idx"] = const_idx
            receipt = receipt_for(0x80, "C", const_fr)
            self.assertFalse(receipt["pass"])
            self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["f"])
            self.assertFalse(verdict("C", summarize(const_fr), required=("fr256",))[1])

        bad_fr_oob = dflash_suite_records()
        del bad_fr_oob[2]["committed"]
        bad_fr_oob[2]["steps"][0]["row_idx"] = 8
        receipt = receipt_for(0x80, "C", bad_fr_oob)
        self.assertFalse(receipt["pass"])
        self.assertEqual(receipt["summary"]["dflash_verify_exercised"]["missing"], ["f"])
        self.assertFalse(verdict("C", summarize(bad_fr_oob), required=("fr256",))[1])

    def test_depth_buckets_take_their_own_p99(self):
        shallow = teacher([1e-5] * 100, depth=100)
        deep = teacher([1e-5] * 99 + [0.5], depth=70_000)
        summary = gate.summarize_teacher([shallow, deep])
        self.assertEqual(summary["p99_kl_by_depth"]["<4096"], 1e-5)
        self.assertEqual(summary["p99_kl_by_depth"][">=65536"], 1e-5)
        deep["steps"][-2]["stats"]["kl_full"] = 0.5
        self.assertEqual(gate.summarize_teacher([deep])["max_p99_kl"], 0.5)

    def test_nonfinite_steps_are_counted_not_averaged(self):
        record = teacher([0.0, 0.0])
        record["steps"][0]["stats"]["finite"] = 0
        record["steps"][1]["stats"]["kl_full"] = None
        summary = gate.summarize_teacher([record])
        self.assertEqual(summary["nonfinite"], 2)
        self.assertTrue(math.isnan(summary["mean_kl"]))

    def test_fr256_ratio_and_state_slope(self):
        flat = gate.summarize_fr256(fr256([1e-3] * 256, [1e-3 + 1e-6 * (i % 2) for i in range(16)]))
        self.assertEqual(flat["steps"], 256)
        self.assertEqual(flat["kl_nonfinite"], 0)
        self.assertAlmostEqual(flat["kl_ratio"], 1.0)
        self.assertFalse(flat["state_growth_significant"])
        drifting = gate.summarize_fr256(fr256([1e-3] * 128 + [3e-3] * 128, [1e-3 * (i + 1) for i in range(16)]))
        self.assertAlmostEqual(drifting["kl_ratio"], 3.0)
        self.assertTrue(drifting["state_growth_significant"])
        exact = gate.summarize_fr256(fr256([0.0] * 256, [0.0] * 16))
        self.assertEqual(exact["kl_ratio"], 1.0)
        self.assertFalse(exact["state_growth_significant"])

    def test_linear_slope(self):
        slope, stderr, t = gate.linear_slope([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(slope, 2.0)
        self.assertEqual(stderr, 0.0)
        self.assertEqual(t, math.inf)
        self.assertEqual(gate.linear_slope([1, 2], [1, 2])[0], 0.0)


class VerdictTest(unittest.TestCase):
    def verdict(self, records, lossy_class):
        return verdict(lossy_class, summarize(records))

    def test_lossless_candidate_passes_every_class(self):
        for lossy_class in "CKW":
            checks, passed = self.verdict(suite_records(), lossy_class)
            self.assertTrue(passed, [c for c in checks if not c["pass"]])

    def test_thresholds_differ_by_class(self):
        records = suite_records(kl=3e-3)
        self.assertTrue(self.verdict(records, "W")[1])
        self.assertFalse(self.verdict(records, "K")[1])
        self.assertFalse(self.verdict(records, "C")[1])
        self.assertTrue(self.verdict(suite_records(kl=5e-5), "C")[1])

    def test_known_bad_examples_are_rejected(self):
        # Reverse calibration: compact BF16 selector at 65K lost needles and drifted.
        selector = suite_records(kl=4e-3, needle_hits=61, fr_kls=[2e-3] * 128 + [9e-3] * 128,
                                 fr_errors=[2e-3 * (i + 1) for i in range(16)])
        checks, passed = self.verdict(selector, "W")
        self.assertFalse(passed)
        failed = {c["name"] for c in checks if not c["pass"]}
        self.assertEqual(failed, {"needle_hits", "fr256_kl_ratio", "fr256_state_growth"})
        # Native multi-row QMM forks lanes at W=2.
        self.assertFalse(self.verdict(suite_records(divergence=37), "W")[1])
        # A rollback that is not bit exact fails Stage-0 for every class.
        self.assertFalse(self.verdict(suite_records(mismatches=1), "W")[1])

    def test_high_margin_flips(self):
        records = suite_records()
        records[1]["steps"][0]["stats"].update(exact_top1=1, cand_top1=2)
        self.assertFalse(self.verdict(records, "K")[1])
        # One flip in 512 high-margin steps (0.20%) is above W's 0.05%.
        self.assertFalse(self.verdict(records, "W")[1])
        # One flip in 2560 steps (0.04%) is within it.
        records[1] = teacher([0.0] * 2560)
        records[1]["steps"][0]["stats"].update(exact_top1=1, cand_top1=2)
        self.assertTrue(self.verdict(records, "W")[1])
        self.assertFalse(self.verdict(records, "C")[1])

    def test_all_teacher_top1_flips_fail_with_valid_or_invalid_margins(self):
        missing = object()
        for margin in (3, -1, math.nan, math.inf, None, True, 10**400, missing):
            with self.subTest(margin=margin):
                records = suite_records()
                for step in records[1]["steps"]:
                    stats = step["stats"]
                    stats.update(exact_top1=1, cand_top1=2)
                    if margin is missing:
                        del stats["exact_margin"]
                    else:
                        stats["exact_margin"] = margin
                checks, passed = self.verdict(records, "W")
                self.assertFalse(passed)
                failed = {check["name"] for check in checks if not check["pass"]}
                self.assertIn("high_margin_flip_rate" if margin == 3 else "nonfinite_steps", failed)

    def test_missing_stages_and_errors_fail(self):
        records = suite_records()
        self.assertFalse(self.verdict(records[1:], "W")[1])
        self.assertFalse(self.verdict(records + [{"id": "x", "error": "boom"}], "W")[1])
        summary = summarize(records[1:2])
        _, passed = verdict("W", summary, required=("teacher",))
        self.assertTrue(passed)

    def test_fewer_than_64_needles_fail(self):
        records = suite_records()
        records[-1]["hits"] = [True] * 63
        self.assertFalse(self.verdict(records, "W")[1])

    def test_teacher_requires_finite_nll_for_each_target(self):
        for bad in (None, math.nan, math.inf, -math.inf, True):
            with self.subTest(nll=bad):
                records = suite_records()
                records[1]["steps"][0]["stats"]["nll_cand"] = bad
                checks, passed = self.verdict(records, "C")
                self.assertFalse(passed)
                nll = next(c for c in checks if c["name"] == "teacher_nll_targets")
                self.assertEqual(nll["value"], 511)
                self.assertEqual(nll["limit"], 512)
                self.assertFalse(nll["pass"])

    def test_teacher_rejects_negative_nll_before_aggregation(self):
        for side in ("nll_exact", "nll_cand"):
            with self.subTest(side=side):
                records = suite_records()
                rows = records[1]["steps"]
                rows[0]["stats"][side] = -1.0
                rows[1]["stats"][side] = 5.0
                checks, passed = self.verdict(records, "C")
                self.assertFalse(passed)
                nll = next(c for c in checks if c["name"] == "teacher_nll_targets")
                self.assertEqual((nll["value"], nll["limit"]), (511, 512))
                self.assertFalse(nll["pass"])

    def test_fr256_rejects_truncated_steps_and_invalid_state_positions(self):
        record = fr256([0.0] * 2, [0.0, 0.0, 0.0])
        for state, step in zip(record["states"], (0, 1, 256)):
            state["step"] = step
        summary = summarize([record])
        checks, passed = verdict("C", summary, required=("fr256",))
        self.assertFalse(passed)
        self.assertEqual({c["name"] for c in checks if not c["pass"]},
                         {"fr256_trajectory_length", "fr256_state_positions"})

        record = fr256([0.0] * 3, [0.0] * 3, every=1)
        record.update(requested_steps=3)
        for last, expected in ((3, True), (256, False), (2, False), (-1, False), (3.0, False)):
            with self.subTest(last=last):
                record["states"][-1]["step"] = last
                self.assertEqual(receipt_for(0x20, "C", [record], required=("fr256",))["pass"], expected)

    def test_rejects_malformed_stage_evidence(self):
        for scenario, values, failed_check in (
            ("nonfinite", (0, False, None, "false", 1.0), "fr256_nonfinite_steps"),
            ("missing_state_samples", (slice(3), slice(1, None)), "fr256_state_positions"),
            ("invalid_rollback_steps", (0, -1, True, 256.0, "256", None), "stage0_rollback_evidence"),
            ("invalid_needle_hits", ("false", 1, None), "needle_hits"),
        ):
            for value in values:
                with self.subTest(scenario=scenario, value=value):
                    records = suite_records()
                    if scenario == "nonfinite":
                        records[2]["steps"][127]["finite"] = value
                    elif scenario == "missing_state_samples":
                        records[2]["states"] = records[2]["states"][value]
                    elif scenario == "invalid_rollback_steps":
                        records[0]["steps"] = value
                    else:
                        records[-1]["hits"] = [value] * 64
                    result = receipt_for(0x20, "C", records)
                    self.assertFalse(result["pass"])
                    self.assertIn(failed_check, {c["name"] for c in result["checks"] if not c["pass"]})

    def test_fr256_state_samples_follow_decode_and_draft_boundaries(self):
        ordinary = fr256([0.0] * 55, [0.0] * 3)
        ordinary["requested_steps"] = 55
        self.assertTrue(receipt_for(0x20, "C", [ordinary], required=("fr256",))["pass"])

        records = dflash_suite_records(fr_committed=[7] * 37)
        self.assertEqual(records[2]["states"][-1]["step"], 259)
        self.assertTrue(receipt_for(0x80, "C", records)["pass"])
        records[2]["states"][-1]["step"] = 256
        result = receipt_for(0x80, "C", records)
        self.assertFalse(result["pass"])
        self.assertEqual([c["name"] for c in result["checks"] if not c["pass"]], ["fr256_state_positions"])

    def test_rejects_empty_required_stages(self):
        checks, passed = verdict("C", summarize([]), required=())
        self.assertFalse(passed)
        self.assertEqual([c["name"] for c in checks if not c["pass"]], ["required_stages"])
        result = receipt_for(0x20, "C", [], required=[])
        self.assertFalse(result["pass"])
        self.assertEqual(result["stages"], [])

    def test_fr256_rejects_an_extra_draft_block_after_reaching_the_target(self):
        for tail, expected in (([7, 3], True), ([8, 2], False)):
            with self.subTest(tail=tail):
                records = dflash_suite_records(fr_committed=[8] * 31 + tail)
                self.assertEqual(receipt_for(0x80, "C", records)["pass"], expected)

    def test_width_two_checks_both_lane_results(self):
        for divergence in (None, 37):
            with self.subTest(divergence=divergence):
                record = width_record("width", widths=(2,))
                record["first_divergence_by_width"]["2"][1] = divergence
                result = receipt_for(0x20, "C", [record], required=("width",))
                self.assertEqual(result["summary"]["width"]["invalid"], [])
                self.assertEqual(result["summary"]["width"]["divergent"], [] if divergence is None else ["width"])
                self.assertEqual(result["pass"], divergence is None)

    def test_width_requires_batched_evidence_and_mtp_accepts_one_lane(self):
        for op, widths, passed in (
            ("width", (1,), False),
            ("width", (1, 2), True),
            ("width", (2,), True),
            ("width", (4,), True),
            ("mtp", (1,), True),
        ):
            with self.subTest(op=op, widths=widths):
                record = width_record(op, widths)
                result = receipt_for(0x20, "C", [record], required=(op,))
                self.assertEqual(result["pass"], passed)
                self.assertEqual(result["summary"][op]["invalid"], [] if passed else [op])

    def test_width_and_mtp_divergence_steps_are_zero_based_integers(self):
        for op in ("width", "mtp"):
            for step, valid in ((0, True), (63, True), (-1, False), (64, False), (0.0, False)):
                with self.subTest(op=op, step=step):
                    record = width_record(op, widths=(2,))
                    record["first_divergence_by_width"]["2"][1] = step
                    result = receipt_for(0x20, "C", [record], required=(op,))
                    self.assertFalse(result["pass"])
                    self.assertEqual(result["summary"][op]["invalid"], [] if valid else [op])
                    self.assertEqual(result["summary"][op]["divergent"], [op] if valid else [])

    def test_width_rejects_legacy_only_lane_evidence(self):
        record = {"id": "w", "op": "width", "steps": 256, "seeds_equal": True,
                  "first_divergence": [None, None]}
        result = receipt_for(0x20, "C", [record], required=("width",))
        self.assertFalse(result["pass"])
        self.assertEqual(result["summary"]["width"]["invalid"], ["w"])

    def test_width_requires_two_lane_results_and_a_boolean_seed_comparison(self):
        for fields in ({"first_divergence_by_width": {"2": []}}, {"seeds_equal": 1}, {"seeds_equal": "true"}):
            with self.subTest(fields=fields):
                records = suite_records()
                records[3].update(fields)
                checks, passed = self.verdict(records, "C")
                self.assertFalse(passed)
                width = next(c for c in checks if c["name"] == "width_evidence")
                self.assertEqual(width["value"], ["w"])
                self.assertFalse(width["pass"])

    def test_width_requires_a_positive_integer_step_count(self):
        for steps in (0, -1, True, 1.0, None):
            with self.subTest(steps=steps):
                records = suite_records()
                records[3]["steps"] = steps
                checks, passed = self.verdict(records, "C")
                self.assertFalse(passed)
                width = next(c for c in checks if c["name"] == "width_evidence")
                self.assertEqual(width["value"], ["w"])
                self.assertFalse(width["pass"])

    def test_mtp_is_opt_in_and_requires_parity_and_verification_at_each_width(self):
        record = width_record("mtp", widths=(1, 2, 3, 4))
        self.assertTrue(receipt_for(0x20, "C", [record], required=("mtp",))["pass"])
        self.assertFalse(receipt_for(0x20, "C", [], required=("mtp",))["pass"])
        for width in record["widths"]:
            for change, check in (
                ({"mtp_verify_steps_by_width": record["mtp_verify_steps_by_width"] | {str(width): 0}},
                 "mtp_verify_exercised"),
                ({"first_divergence_by_width": record["first_divergence_by_width"]
                  | {str(width): [None] * (width - 1) + [0]}}, "mtp_invariance_divergent"),
            ):
                with self.subTest(width=width, check=check):
                    changed = record | change
                    result = receipt_for(0x20, "C", [changed], required=("mtp",))
                    self.assertFalse(result["pass"])
                    self.assertIn(check, {c["name"] for c in result["checks"] if not c["pass"]})
                    self.assertTrue(receipt_for(0x20, "C", suite_records() + [changed])["pass"])

    def test_width_and_mtp_reject_missing_or_malformed_lane_evidence(self):
        for op in ("width", "mtp"):
            good = width_record(op)
            self.assertTrue(receipt_for(0x20, "C", [good], required=(op,))["pass"])
            for field in ("widths", "first_divergence_by_width"):
                with self.subTest(op=op, missing=field):
                    record = good.copy()
                    del record[field]
                    result = receipt_for(0x20, "C", [record], required=(op,))
                    self.assertFalse(result["pass"])
                    self.assertEqual(result["summary"][op]["invalid"], [op])
            for change in (
                {"widths": "2"}, {"first_divergence_by_width": [None, None]},
                {"widths": [True, 2, 4]}, {"widths": [1, 2, 4, 4]},
                {"first_divergence_by_width": {"1": [None], "2": [None, None]}},
                {"first_divergence_by_width": good["first_divergence_by_width"] | {"4": [None]}},
                {"first_divergence_by_width": good["first_divergence_by_width"] | {"1": [False]}},
            ):
                with self.subTest(op=op, change=change):
                    result = receipt_for(0x20, "C", [good | change], required=(op,))
                    self.assertFalse(result["pass"])
                    self.assertEqual(result["summary"][op]["invalid"], [op])
        mtp = width_record("mtp")
        for verifies in ({}, {"1": 32, "2": 32, "4": True}, {"1": 32, "2": 32, "4": -1}):
            self.assertFalse(receipt_for(
                0x20, "C", [mtp | {"mtp_verify_steps_by_width": verifies}], required=("mtp",)
            )["pass"])

    def test_fr256_rejects_invalid_kl_steps(self):
        for bad in (None, math.nan, math.inf, -math.inf, -1e-4, -100_000_000.0, "missing"):
            with self.subTest(kl=bad):
                records = suite_records()
                step = records[2]["steps"][128]
                if bad == "missing":
                    del step["kl_full"]
                else:
                    step["kl_full"] = bad
                summary = summarize(records)
                run = summary["fr256"][0]
                self.assertEqual(run["steps"], 256)
                self.assertEqual(run["kl_nonfinite"], 1)
                self.assertEqual(run["kl_ratio"], math.inf)
                checks, passed = verdict("W", summary)
                self.assertFalse(passed)
                self.assertEqual({c["name"] for c in checks if not c["pass"]},
                                 {"fr256_nonfinite_steps", "fr256_kl_ratio"})

    def test_rejects_invalid_teacher_and_negative_state_evidence(self):
        for scenario, mutate, failed_check in (
            ("teacher_finite_str", lambda r: r[1]["steps"][0]["stats"].__setitem__("finite", "false"), "nonfinite_steps"),
            ("teacher_finite_missing", lambda r: r[1]["steps"][0]["stats"].pop("finite", None), "nonfinite_steps"),
            ("teacher_kl_negative", lambda r: r[1]["steps"][0]["stats"].__setitem__("kl_full", -100_000_000.0), "nonfinite_steps"),
            ("fr256_negative_state_error", lambda r: r[2]["states"][-1].__setitem__("relative_frobenius", -4.0), "fr256_state_growth"),
        ):
            with self.subTest(scenario=scenario):
                records = suite_records()
                mutate(records)
                result = receipt_for(0x20, "C", records)
                self.assertFalse(result["pass"])
                self.assertIn(failed_check, {c["name"] for c in result["checks"] if not c["pass"]})

        # Tiny FP32 sum rounding noise around zero still passes and clamps to 0.0.
        records = suite_records()
        records[1]["steps"][0]["stats"]["kl_full"] = -1e-7
        records[2]["steps"][0]["kl_full"] = -1e-7
        self.assertTrue(receipt_for(0x20, "C", records)["pass"])

    def test_recurrent_missing_state_samples_fail(self):
        records = suite_records(fr_errors=[])
        checks, passed = self.verdict(records, "W")
        self.assertFalse(passed)
        failed = {c["name"] for c in checks if not c["pass"]}
        self.assertEqual(failed, {"fr256_state_positions", "fr256_state_growth"})
        # Fewer than 3 samples cannot fit a linear slope and must fail closed.
        records_short = suite_records(fr_errors=[1e-4, 1e-4])
        self.assertFalse(self.verdict(records_short, "W")[1])

    def test_recurrent_mixed_nonfinite_state_sample_fails(self):
        for bad in (math.nan, math.inf, -math.inf, None):
            records = suite_records(fr_errors=[1e-4] * 5 + [bad] + [1e-4] * 10)
            checks, passed = self.verdict(records, "W")
            self.assertFalse(passed)
            failed = {c["name"] for c in checks if not c["pass"]}
            self.assertEqual(failed, {"fr256_state_growth"})
            state_check = next(c for c in checks if c["name"] == "fr256_state_growth")
            self.assertEqual(state_check["value"], ["f(missing_state)"])

    def test_non_recurrent_model_marks_state_growth_na(self):
        records = suite_records(fr_errors=[])
        records[2]["has_recurrent_state"] = False
        checks, passed = self.verdict(records, "W")
        self.assertTrue(passed, [c for c in checks if not c["pass"]])
        state_check = next(c for c in checks if c["name"] == "fr256_state_growth")
        self.assertEqual(state_check["value"], "N/A")


class SuiteAndCliTest(unittest.TestCase):
    def test_evaluate_rejects_empty_stages(self):
        for stages in ("", ",,"):
            with self.subTest(stages=stages):
                result = subprocess.run(
                    [sys.executable, "-B", gate.__file__, "evaluate", "--records", "/dev/null",
                     "--plan", "0x20", "--stages", stages],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("--stages requires at least one stage", result.stderr)

    def test_probes_from_suite_assign_ids_in_stage_order(self):
        probes = gate.probes_from_suite({
            "needles": [{"prompt_ids": [1], "questions": []}],
            "rollback": [{"prompt_ids": [1, 2], "steps": 4}, {"id": "named", "prompt_ids": [3]}],
        })
        self.assertEqual([p["id"] for p in probes], ["rollback-0", "named", "needles-0"])
        self.assertEqual(probes[0], {"op": "rollback", "id": "rollback-0", "prompt_ids": [1, 2], "steps": 4})
        with self.assertRaises(ValueError):
            gate.probes_from_suite({"stage2": []})

    def test_run_rejects_duplicate_probe_ids_before_launch(self):
        duplicate = {"width": [{"id": "width-1"}, {"id": "width-1"}]}
        for suite in (duplicate, {"width": [{"id": "width-1"}, {}]}):
            with self.subTest(suite=suite), self.assertRaisesRegex(ValueError, r"duplicate probe \('width', 'width-1'\)"):
                gate.probes_from_suite(suite)
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "suite.json"
            suite.write_text(json.dumps(duplicate))
            args = ["run", "--binary", "B", "--model", "M", "--suite", str(suite), "--plan", "0x20"]
            with patch.object(gate, "run_probes") as run, patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                run_gate(args)
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
        self.assertEqual(len(gate.probes_from_suite({"width": [{"id": "a"}], "mtp": [{"id": "a"}]})), 2)

    def test_run_rejects_any_missing_requested_response(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            suite.write_text(json.dumps({"rollback": [{"id": "r1"}, {"id": "r2"}]}))
            out = tmp / "receipt.json"
            args = ["run", "--binary", "B", "--model", "M", "--suite", str(suite), "--plan", "0x20",
                    "--stages", "rollback", "--out", str(out)]
            rows = [{"op": "rollback", "id": rid, "steps": 4, "bit_mismatches": 0} for rid in ("r1", "r2")]
            for dropped in rows:
                with self.subTest(dropped=dropped["id"]), patch.object(
                    gate, "run_probes", return_value=[row.copy() for row in rows if row != dropped]
                ):
                    self.assertEqual(run_gate(args), 1)
                    self.assertEqual(json.loads(out.read_text())["summary"]["errors"], [dropped["id"]])

    def test_evaluate_cannot_count_duplicate_needles_twice(self):
        first = {"op": "needles", "id": "half", "hits": [True] * 32}
        records = [first, first.copy()]
        self.assertTrue(receipt_for(0x20, "C", [first, first | {"id": "other"}], required=("needles",))["pass"])
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            log = tmp / "records.jsonl"
            log.write_text("".join(json.dumps(row) + "\n" for row in records))
            out = tmp / "receipt.json"
            self.assertEqual(run_gate(["evaluate", "--records", str(log), "--plan", "0x20",
                                        "--stages", "needles", "--out", str(out)]), 1)
            result = json.loads(out.read_text())
            self.assertEqual(result["summary"]["errors"], ["duplicate needles response: half"])
            self.assertEqual(result["summary"]["needles"]["hits"], 32)

    def test_run_counts_a_typed_probe_error_without_a_missing_response(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            suite.write_text(json.dumps({"width": [{"id": "w", "prompt_ids": [1]}]}))
            log = tmp / "records.jsonl"
            out = tmp / "receipt.json"
            error = {"op": "width", "id": "w", "error": "probe failed"}
            with patch.object(gate, "run_probes", return_value=[error]):
                self.assertEqual(run_gate(["run", "--binary", "B", "--model", "M", "--suite", str(suite),
                                            "--plan", "0x20", "--stages", "width", "--records", str(log),
                                            "--out", str(out)]), 1)
            self.assertEqual(json.loads(out.read_text())["summary"]["errors"], ["w"])
            self.assertEqual([json.loads(line) for line in log.read_text().splitlines()], [error])

    def test_explicit_width_requests_require_matching_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            suite.write_text(json.dumps({
                "width": [{"prompt_ids": [1], "widths": [1, 2, 4], "steps": 64}],
                "mtp": [{"id": "m1", "prompt_ids": [1]}, {"id": "m2", "prompt_ids": [2]}],
            }))
            out = tmp / "receipt.json"
            argv = ["run", "--binary", "B", "--model", "M", "--plan", "0x100000", "--suite", str(suite),
                    "--stages", "width,mtp", "--out", str(out)]
            width = nax_width_record("width", id="width-0")
            m1, m2 = nax_width_record("mtp", id="m1"), nax_width_record("mtp", id="m2")
            for rows, passed in [
                ([width, m1, m2], True), ([width, m1], False),
                ([nax_width_record("width", widths=(1, 2), id="width-0"), m1, m2], False),
                ([width, nax_width_record("mtp", widths=(1, 2), id="m1"), m2], False),
            ]:
                with self.subTest(passed=passed), patch.object(gate, "run_probes", return_value=rows) as run:
                    self.assertEqual(run_gate(argv), 0 if passed else 1)
                    self.assertEqual([key["op"] for key in run.call_args.args[3]], ["width", "mtp", "mtp"])
            with patch.object(gate, "run_probes", return_value=[width]) as run:
                self.assertEqual(run_gate(argv[:-4] + ["--stages", "width", "--out", str(out)]), 0)
                self.assertEqual([probe["op"] for probe in run.call_args.args[3]], ["width"])

    def test_default_width_requests_require_every_response(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            suite.write_text(json.dumps({"width": [{"prompt_ids": [1]}, {"prompt_ids": [2]}]}))
            out = tmp / "receipt.json"
            args = ["run", "--binary", "B", "--model", "M", "--plan", "0x20", "--class", "C",
                    "--suite", str(suite), "--stages", "width", "--out", str(out)]
            first = width_record("width", widths=(1, 2), id="width-0", steps=256)
            second = first | {"id": "width-1"}
            for response in ([], [second], [second | {"steps": 64}], [second | {"widths": [2]}]):
                with self.subTest(response=response), patch.object(gate, "run_probes", return_value=[first] + response):
                    self.assertEqual(run_gate(args), 0 if response == [second] else 1)

    def test_nax_width_and_mtp_reject_zero_hits_and_distinct_lane_divergence(self):
        for op in ("width", "mtp"):
            good = nax_width_record(op)
            self.assertTrue(receipt_for(C_VERIFY_NAX_QMV, "C", [good], required=(op,))["pass"])
            for width in good["widths"]:
                for record, check in (
                    (good | {"nax_verify_calls_by_width": good["nax_verify_calls_by_width"] | {str(width): 0}},
                     f"{op}_nax_verify_exercised"),
                    (good | {"distinct_divergence_by_width": good["distinct_divergence_by_width"]
                             | {str(width): [None] * (width - 1) + [0]}},
                     f"{op}_distinct_invariance_divergent"),
                ):
                    with self.subTest(op=op, width=width, check=check):
                        result = receipt_for(C_VERIFY_NAX_QMV, "C", [record], required=(op,))
                        self.assertEqual([c["name"] for c in result["checks"] if not c["pass"]], [check])
                        self.assertFalse(result["pass"])

    def test_nax_width_and_mtp_reject_bit_inconsistency_with_matching_tokens(self):
        for op in ("width", "mtp"):
            with self.subTest(op=op):
                record = nax_width_record(op) | {"bit_exact_self_consistent": False}
                result = receipt_for(C_VERIFY_NAX_QMV, "C", [record], required=(op,))
                self.assertFalse(result["pass"])
                failures = [c for c in result["checks"] if not c["pass"]]
                self.assertEqual(failures, [gate.check(f"{op}_bit_exact_inconsistent", [op], [], False)])

    def test_nax_sdpa_and_combined_plans_check_per_bit_counters(self):
        combined = C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA
        for op in ("width", "mtp"):
            good = nax_width_record(op)
            sdpa_only = {k: v for k, v in good.items() if k != "nax_verify_calls_by_width"}
            self.assertTrue(receipt_for(C_VERIFY_NAX_SDPA, "C", [sdpa_only], required=(op,))["pass"])
            self.assertTrue(receipt_for(combined, "C", [good], required=(op,))["pass"])
            for width in good["widths"]:
                with self.subTest(op=op, plan="sdpa", width=width):
                    zero_sdpa = sdpa_only | {
                        "nax_verify_sdpa_calls_by_width": sdpa_only["nax_verify_sdpa_calls_by_width"]
                        | {str(width): 0}
                    }
                    result = receipt_for(C_VERIFY_NAX_SDPA, "C", [zero_sdpa], required=(op,))
                    self.assertFalse(result["pass"])
                    self.assertEqual([c["name"] for c in result["checks"] if not c["pass"]],
                                     [f"{op}_nax_sdpa_exercised"])
                for field, check_name in (
                    ("nax_verify_calls_by_width", f"{op}_nax_verify_exercised"),
                    ("nax_verify_sdpa_calls_by_width", f"{op}_nax_sdpa_exercised"),
                ):
                    with self.subTest(op=op, plan="combined", width=width, field=field):
                        zero_one = good | {field: good[field] | {str(width): 0}}
                        result = receipt_for(combined, "C", [zero_one], required=(op,))
                        self.assertFalse(result["pass"])
                        self.assertEqual([c["name"] for c in result["checks"] if not c["pass"]], [check_name])
            with self.subTest(op=op, plan="sdpa_bit_inconsistent"):
                bad_bits = sdpa_only | {"bit_exact_self_consistent": False}
                result = receipt_for(C_VERIFY_NAX_SDPA, "C", [bad_bits], required=(op,))
                self.assertFalse(result["pass"])
                self.assertEqual([c["name"] for c in result["checks"] if not c["pass"]],
                                 [f"{op}_bit_exact_inconsistent"])

    def test_dflash_projection_requires_eight_rows_and_each_selected_kernel(self):
        qmv = C_VERIFY_NAX_QMV
        stack = qmv | C_VERIFY_NAX_SDPA
        row = dict(id="r", op="rollback", steps=16, bit_mismatches=0,
                   dflash_verify_rows=8, dflash_verify_steps=4, dflash_nax_verify_calls=4)
        counts = [0] * 33
        counts[8] = 4
        stacked = row | {"dflash_nax_sdpa_calls_by_rows": counts}
        for plan, record in ((qmv, row), (stack, stacked)):
            self.assertTrue(receipt_for(plan, "C", [record], required=("rollback",), external_draft=True)["pass"])
            for bad in ({"dflash_verify_rows": 7}, {"dflash_nax_verify_calls": 0}, {"dflash_nax_verify_calls": True}):
                self.assertFalse(receipt_for(plan, "C", [record | bad], required=("rollback",),
                                              external_draft=True)["pass"])
            for count in (1, 2, 5, 34, 32):
                replay = record | {"dflash_verify_steps": count, "dflash_nax_verify_calls": count}
                if plan == stack:
                    replay["dflash_nax_sdpa_calls_by_rows"] = [0] * 8 + [count] + [0] * 24
                self.assertEqual(receipt_for(plan, "C", [replay], required=("rollback",),
                                              external_draft=True)["pass"], count == 32)
            incompatible = record | {"op": "mtp", "id": "wide"}
            result = receipt_for(plan, "C", [record, incompatible], required=("rollback",), external_draft=True)
            self.assertIn("wide", result["summary"]["dflash_verify_exercised"]["missing"])
            self.assertFalse(result["pass"])
        self.assertFalse(receipt_for(stack, "C", [row], required=("rollback",), external_draft=True)["pass"])
        counts[7], counts[8] = counts[8], 0
        self.assertFalse(receipt_for(stack, "C", [stacked], required=("rollback",), external_draft=True)["pass"])

    def test_stacked_dflash_sdpa_requires_a_hit_per_verify_step(self):
        stack = C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA
        rollback = dict(id="r", op="rollback", steps=16, bit_mismatches=0,
                        dflash_verify_rows=8, dflash_verify_steps=32, dflash_nax_verify_calls=32)
        for hits in (4, 31, 32, 64):
            row = rollback | {"dflash_nax_sdpa_calls_by_rows": [0] * 8 + [hits] + [0] * 24}
            result = receipt_for(stack, "C", [row], required=("rollback",), external_draft=True)
            self.assertEqual(result["pass"], hits >= 32, result["checks"])

    def test_stacked_dflash_fr256_counts_verify_and_dual_replay_for_each_kernel(self):
        stack = C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA
        fr256 = dflash_suite_records()[2]
        self.assertEqual(fr256["dflash_verify_steps"], 32)
        for qmv_calls, sdpa_calls, passed in ((63, 64, False), (64, 63, False), (64, 64, True)):
            with self.subTest(qmv_calls=qmv_calls, sdpa_calls=sdpa_calls):
                row = fr256 | {"dflash_nax_verify_calls": qmv_calls,
                               "dflash_nax_sdpa_calls_by_rows": [0] * 8 + [sdpa_calls] + [0] * 24}
                result = receipt_for(stack, "C", [row], required=("fr256",), external_draft=True)
                self.assertEqual(result["pass"], passed, result["checks"])

    def test_dflash_sdpa_requires_full_verify_row_buckets(self):
        plan = C_VERIFY_NAX_SDPA
        row = width_record("width", widths=(1, 4),
                           dflash_verify_rows=8, dflash_verify_steps=40,
                           distinct_divergence_by_width={"1": [None], "4": [None] * 4},
                           nax_verify_sdpa_calls_by_width={"1": 16, "4": 16})
        counts = [0] * 33
        counts[8] = counts[32] = 16
        row["dflash_nax_sdpa_calls_by_rows"] = counts
        self.assertTrue(receipt_for(plan, "C", [row], required=("width",), external_draft=True)["pass"])
        for bucket in (8, 32):
            bad_counts = counts.copy()
            bad_counts[bucket] = 0
            bad_counts[bucket // 8] = 16
            bad = row | {"dflash_nax_sdpa_calls_by_rows": bad_counts}
            self.assertFalse(receipt_for(plan, "C", [bad], required=("width",), external_draft=True)["pass"])
        unarmed = {"id": "r", "op": "rollback", "steps": 32, "bit_mismatches": 0}
        self.assertFalse(receipt_for(plan, "C", [unarmed], required=("rollback",), external_draft=True)["pass"])

    def test_run_forwards_dflash_options_and_records_effective_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            suite.write_text(json.dumps({"teacher": [{"id": "t"}], "session_prefix_batch": [{"id": "pb"}]}))
            t_row = teacher([0.0] * 8)
            for idx, step in enumerate(t_row["steps"]):
                step["row_idx"] = idx
            rows = [t_row, {"op": "session_prefix_batch", "id": "pb"}]
            for row in rows:
                row.update(dflash_verify_rows=8, dflash_verify_steps=1)
            out = tmp / "receipt.json"
            with patch.object(gate, "run_probes", return_value=rows) as run:
                self.assertEqual(run_gate(["run", "--binary", "B", "--model", "M", "--plan", "0x80",
                                            "--suite", str(suite), "--stages", "teacher", "--out", str(out),
                                            "--draft-model", "draft", "--draft-quant", "q8", "--dflash-block-rows", "8"]), 0)
                self.assertEqual([p["op"] for p in run.call_args.args[3]], ["teacher", "session_prefix_batch"])
                self.assertEqual(run.call_args.args[4], ["--draft-model", "draft", "--draft-quant", "q8",
                                                        "--dflash-block-rows", "8"])
            result = json.loads(out.read_text())
            self.assertEqual((result["draft_model"], result["draft_quant"], result["dflash_block_rows"]),
                             ("draft", "q8", 8))

    def test_run_and_evaluate_use_explicit_short_fr256_request(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            suite = tmp / "suite.json"
            records = tmp / "records.jsonl"
            out = tmp / "receipt.json"
            suite.write_text(json.dumps({"fr256": [{"id": "f", "prompt_ids": [1], "steps": 4,
                                                   "probe_every": 1}]}))
            row = fr256([0.0] * 4, [0.0] * 4, every=1)
            del row["probe_every"]  # The native probe only reports the requested step count.
            row.update(requested_steps=4, trajectory=[1, 2, 3, 4, 5])
            run = ["run", "--binary", "B", "--model", "M", "--suite", str(suite)]
            options = ["--plan", "0x20", "--stages", "fr256", "--records", str(records), "--out", str(out)]
            with patch.object(gate, "run_probes", return_value=[row]):
                self.assertEqual(run_gate(run + options), 0)
                self.assertEqual(run_gate(["evaluate"] + options), 0)
            self.assertEqual(json.loads(records.read_text())["probe_every"], 1)
            self.assertEqual(json.loads(out.read_text())["stages"], ["fr256"])

            for mismatch in (2, 256):
                with self.subTest(mismatch=mismatch):
                    with patch.object(gate, "run_probes", return_value=[dict(row, requested_steps=mismatch)]):
                        self.assertEqual(run_gate(run + options), 1)
                    result = json.loads(out.read_text())
                    self.assertEqual(result["summary"]["errors"], ["f"])

    def test_evaluate_offline_with_bundled_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            script = tools / "lossy_gate.py"
            script.write_bytes(Path(gate.__file__).read_bytes())
            (tools / "lossy_gate_plans.json").write_bytes(gate.OFFLINE_CATALOG.read_bytes())
            records = root / "records.jsonl"
            records.write_text("".join(json.dumps(row) + "\n" for row in suite_records()))
            result = subprocess.run(
                [sys.executable, "-B", str(script), "evaluate", "--plan", "C_BAILING_PREFILL",
                 "--records", str(records)], cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(result.stdout)
            self.assertTrue(receipt["pass"])
            self.assertEqual(receipt["class"], "auto")
            for retired in (
                "C_QWEN_WIDE_M4", "C_FLASH_WIDE_QMV", "W_HOT_HI6", "W_HOT_HI5", "W_HOT_HI4",
                "0x1", "0x2", "0x4", "0x10", "0x1000", "0x2000", "0x4000",
            ):
                with self.subTest(retired=retired):
                    bad = subprocess.run(
                        [sys.executable, "-B", str(script), "evaluate", "--plan", retired,
                         "--records", str(records)], cwd=root, capture_output=True, text=True,
                    )
                    self.assertNotEqual(bad.returncode, 0)

    def test_evaluate_and_run_with_a_fake_binary(self):
        records = suite_records()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "records.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            out = tmp / "receipt.json"
            # A fake probe binary answers every probe from the canned records by op.
            canned = tmp / "canned.json"
            canned_records = {r["op"]: r for r in records}
            canned_records["width"] = width_record("width", widths=(1, 2), steps=256)
            canned.write_text(json.dumps(canned_records))
            fake = tmp / "fake-gate"
            catalog = {
                "plans": CATALOG["plans"] | {"K_TEST": 0x2, "W_SYNTH": 0x1000},
                "masks": CATALOG["masks"] | {"C": CATALOG["masks"]["C"] & ~0x2, "K": 0x2},
            }
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "if sys.argv[1:] == ['--list-plans']:\n"
                f"    print(json.dumps({catalog!r}))\n"
                "    sys.exit(0)\n"
                f"canned = json.load(open({str(canned)!r}))\n"
                "assert sys.argv[1:5] == ['--model', 'M', '--plan', '2'], sys.argv\n"
                "for line in sys.stdin:\n"
                "    probe = json.loads(line)\n"
                "    print(json.dumps(dict(canned[probe['op']], id=probe['id'])))\n")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(gate.main(["evaluate", "--binary", str(fake), "--plan", "0x1000", "--records", str(path),
                                        "--out", str(out)]), 0)
            receipt = json.loads(out.read_text())
            self.assertTrue(receipt["pass"])
            self.assertEqual(receipt["class"], "auto")
            self.assertEqual(receipt["stages"], list(gate.STAGES))
            self.assertEqual(len(receipt["records_sha256"]), 64)

            self.assertEqual(gate.main(["evaluate", "--binary", str(fake), "--plan", "0x1000", "--class", "W",
                                        "--records", str(path), "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["class"], "W")

            suite = tmp / "suite.json"
            suite.write_text(json.dumps({stage: [{"prompt_ids": [1]}] for stage in gate.STAGES}))
            code = gate.main(["run", "--binary", str(fake), "--model", "M", "--plan", "K_TEST",
                              "--suite", str(suite), "--out", str(out), "--records", str(tmp / "r.jsonl")])
            self.assertEqual(code, 0)
            receipt = json.loads(out.read_text())
            self.assertEqual(receipt["class"], "auto")
            self.assertEqual(len(receipt["suite_sha256"]), 64)
            self.assertEqual(len((tmp / "r.jsonl").read_text().splitlines()), len(gate.STAGES))


class TierAndLedgerTest(unittest.TestCase):
    def _sample_ledger_entry(self, **overrides):
        entry = {
            "schema_version": 1,
            "tier": "fast",
            "model": "Qwen4-MoE-35B",
            "checkpoint": "qwen4-35b-q4",
            "quant": "q4",
            "external_draft": True,
            "draft_model": "dflash2-q4",
            "plan_hex": "0x100000",
            "plan_names": ["C_VERIFY_NAX_QMV"],
            "widths": [1, 2, 4],
            "context_buckets": ["<4096", "<16384"],
            "git_sha": "0123456789abcdef0123456789abcdef01234567",
            "host_chip": "arm64",
            "swapouts_delta": 0,
            "speed_gain_pct": 12.5,
            "other_phase_delta_pct": 0.2,
            "rollback_mismatches": 0,
            "nonfinite_steps": 0,
            "mean_kl": 0.002,
            "max_p99_kl": 0.02,
            "delta_nll": 0.0005,
            "high_margin_flip_rate": 0.0,
            "needles_hits": 63,
            "needles_total": 64,
            "sbench_profile": "fast64",
            "sbench_delta_acc": -0.01,
            "sbench_mcnemar_p": 0.5,
            "pass": True,
            "recorded_utc": "2026-12-31T00:00:00Z",
        }
        entry.update(overrides)
        return entry

    def test_auto_tier_decoupled_from_k_and_w_masks(self):
        records = suite_records(kl=5e-4)
        synthetic_k = {
            "plans": CATALOG["plans"] | {"K_SYNTH": 0x400},
            "masks": CATALOG["masks"],
        }
        self.assertTrue(gate.receipt(0x400, "K", records, catalog=synthetic_k)["pass"])
        self.assertFalse(gate.receipt(0x400, "auto", records, catalog=synthetic_k)["pass"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            out = Path(tmp) / "receipt.json"
            with patch.object(gate, "load_plans", return_value=synthetic_k):
                self.assertEqual(gate.main(["evaluate", "--plan", "K_SYNTH", "--records", str(path),
                                            "--out", str(out)]), 1)
            self.assertEqual(json.loads(out.read_text())["class"], "auto")
            with patch("sys.stderr"), self.assertRaises(SystemExit) as err:
                run_gate(["evaluate", "--plan", "0x20", "--tier", "fast", "--class", "C", "--records", str(path)])
            self.assertEqual(err.exception.code, 2)

    def test_fast_tier_teacher_and_needles_boundaries(self):
        # mean_kl = 0.0049 passes directly.
        ok = suite_records(kl=0.0049)
        self.assertTrue(receipt_for(0x20, "fast", ok)["pass"])

        # mean_kl = 0.008 passes under relaxed rule when delta_nll <= 0.001 and high_margin_flips == 0.
        relaxed = suite_records(kl=0.008)
        relaxed[1] = teacher([0.008] * 512, nll_exact=2.0, nll_cand=2.001)  # delta_nll = 0.0005
        self.assertTrue(receipt_for(0x20, "fast", relaxed)["pass"])

        # Fails relaxed rule if high_margin_flips == 1.
        with_flip = suite_records(kl=0.008)
        with_flip[1] = teacher([0.008] * 512, nll_exact=2.0, nll_cand=2.001)
        with_flip[1]["steps"][0]["stats"].update(exact_top1=1, cand_top1=2)
        res_flip = receipt_for(0x20, "fast", with_flip)
        self.assertFalse(res_flip["pass"])
        self.assertIn("mean_kl", {c["name"] for c in res_flip["checks"] if not c["pass"]})

        # Fails relaxed rule if delta_nll = 0.002 > 0.001.
        high_nll = suite_records(kl=0.008)
        high_nll[1] = teacher([0.008] * 512, nll_exact=2.0, nll_cand=2.004)  # delta_nll = 0.002
        res_nll = receipt_for(0x20, "fast", high_nll)
        self.assertFalse(res_nll["pass"])
        self.assertIn("mean_kl", {c["name"] for c in res_nll["checks"] if not c["pass"]})

        # high_margin_steps: 99 rejected, 100 passes.
        for hm_count, expected in ((99, False), (100, True)):
            with self.subTest(hm_count=hm_count):
                recs = suite_records(kl=0.001)
                for idx, step in enumerate(recs[1]["steps"]):
                    step["stats"]["exact_margin"] = 3.0 if idx < hm_count else 0.5
                res = receipt_for(0x20, "fast", recs)
                self.assertEqual(res["pass"], expected, res["checks"])

        # Needles: 63/64 passes, 62/64 rejected.
        self.assertTrue(receipt_for(0x20, "fast", suite_records(needle_hits=63))["pass"])
        self.assertFalse(receipt_for(0x20, "fast", suite_records(needle_hits=62))["pass"])
        recs_exact = suite_records(needle_hits=63)
        recs_exact[-1]["exact_hits"] = [True] * 64
        self.assertTrue(receipt_for(0x20, "fast", recs_exact)["pass"])
        recs_exact_low = suite_records(needle_hits=62)
        recs_exact_low[-1]["exact_hits"] = [True] * 62 + [False] * 2
        self.assertFalse(receipt_for(0x20, "fast", recs_exact_low)["pass"])

    def test_fr256_noise_floor_and_fast_tier_state_slope_exemption(self):
        # Absolute noise floor: head=1e-7, tail=5e-7 (ratio=5.0, tail<=1e-4) passes.
        noisy = suite_records(fr_kls=[1e-7] * 128 + [5e-7] * 128)
        self.assertTrue(receipt_for(0x20, "auto", noisy)["pass"])
        self.assertTrue(receipt_for(0x20, "fast", noisy)["pass"])

        # Real drift: head=1e-3, tail=3e-3 still rejected.
        drifting = suite_records(fr_kls=[1e-3] * 128 + [3e-3] * 128)
        self.assertFalse(receipt_for(0x20, "auto", drifting)["pass"])
        self.assertFalse(receipt_for(0x20, "fast", drifting)["pass"])

        # Nonfinite still rejected even with tiny tail.
        nonfin = suite_records(fr_kls=[1e-7] * 128 + [5e-7] * 128)
        nonfin[2]["steps"][10]["finite"] = 0
        self.assertFalse(receipt_for(0x20, "fast", nonfin)["pass"])

        # Positive recurrent state slope in fast tier: exempted when kl_tail <= 5e-3, rejected at 6e-3.
        slope_ok = suite_records(fr_kls=[4e-3] * 256, fr_errors=[1e-4 * (i + 1) for i in range(16)])
        self.assertFalse(receipt_for(0x20, "auto", slope_ok)["pass"])
        self.assertTrue(receipt_for(0x20, "fast", slope_ok)["pass"])

        slope_high = suite_records(fr_kls=[6e-3] * 256, fr_errors=[1e-4 * (i + 1) for i in range(16)])
        res_high = receipt_for(0x20, "fast", slope_high)
        self.assertFalse(res_high["pass"])
        self.assertIn("fr256_state_growth", {c["name"] for c in res_high["checks"] if not c["pass"]})

        # Missing state is never exempted in fast tier.
        missing_state = suite_records(fr_kls=[1e-5] * 256, fr_errors=[1e-4] * 5 + [math.nan] + [1e-4] * 10)
        self.assertFalse(receipt_for(0x20, "fast", missing_state)["pass"])

    def test_qwen4_dflash2_qmv_width_probe_w1_to_w4(self):
        row = width_record(
            "width",
            widths=(1, 2, 3, 4),
            dflash_verify_rows=8,
            dflash_verify_steps=40,
            dflash_nax_verify_calls=400,
            distinct_divergence_by_width={str(w): [None] * w for w in (1, 2, 3, 4)},
            nax_verify_calls_by_width={str(w): 100 for w in (1, 2, 3, 4)},
        )
        res = receipt_for(C_VERIFY_NAX_QMV, "fast", [row], required=("width",), external_draft=True)
        self.assertTrue(res["pass"], res["checks"])

        missing_w4 = row | {"nax_verify_calls_by_width": {"1": 100, "2": 100, "3": 100, "4": 0}}
        res_bad = receipt_for(C_VERIFY_NAX_QMV, "fast", [missing_w4], required=("width",), external_draft=True)
        self.assertFalse(res_bad["pass"])
        failed = {c["name"]: c["value"] for c in res_bad["checks"] if not c["pass"]}
        self.assertEqual(failed, {"width_nax_verify_exercised": ["width(M=32)"]})

        mtp_row = width_record("mtp", widths=(1, 2), dflash_verify_rows=8, dflash_verify_steps=10,
                               dflash_nax_verify_calls=100)
        res_mtp = receipt_for(C_VERIFY_NAX_QMV, "fast", [row, mtp_row], required=("width",), external_draft=True)
        self.assertFalse(res_mtp["pass"])
        self.assertIn("mtp", res_mtp["summary"]["dflash_verify_exercised"]["missing"])

    def test_receipts_ledger_canonical_sha256_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "receipts.jsonl"
            entry = self._sample_ledger_entry()
            digest = gate.append_receipt(ledger, entry)
            self.assertEqual(len(digest), 64)
            raw_lines = ledger.read_bytes().splitlines()
            self.assertEqual(len(raw_lines), 1)
            self.assertEqual(gate.receipt_line_sha256(raw_lines[0]), digest)
            self.assertEqual(gate.verify_receipts_ledger(ledger), [digest])

            # Duplicate SHA-256 rejected.
            with self.assertRaisesRegex(ValueError, "duplicate receipt_sha256"):
                gate.append_receipt(ledger, entry)

            # Non-finite float rejected.
            with self.assertRaises(ValueError):
                gate.append_receipt(ledger, self._sample_ledger_entry(mean_kl=math.nan, git_sha="1" * 40))

            # Non-zero swapouts_delta rejected.
            with self.assertRaisesRegex(ValueError, "swapouts_delta == 0"):
                gate.append_receipt(ledger, self._sample_ledger_entry(swapouts_delta=1, git_sha="2" * 40))

            # Failing receipt rejected.
            with self.assertRaisesRegex(ValueError, "failing receipt"):
                gate.append_receipt(ledger, self._sample_ledger_entry(**{"pass": False, "git_sha": "3" * 40}))

            # Private local path rejected (POSIX, Windows escaped backslash, and hidden dot-directories).
            for bad_path in (
                "/Users/alice/model",
                "/Volumes/Data/m",
                "C:\\Users\\alice\\m",
                ".cache/local-model",
                "/tmp/.private/model",
            ):
                with self.subTest(bad_path=bad_path), self.assertRaisesRegex(ValueError, "private paths"):
                    gate.append_receipt(ledger, self._sample_ledger_entry(model=bad_path, git_sha="4" * 40))

            # Benign decimals, versioned model names, and public repo ids must not trigger private-path rejection.
            benign = self._sample_ledger_entry(
                model="Qwen3.8-27B",
                checkpoint="Qwen/Qwen3.8-27B",
                mean_kl=0.002,
                git_sha="6" * 40,
            )
            self.assertEqual(len(gate.receipt_line_sha256(gate.canonical_receipt_line(benign))), 64)

            # verify_receipts_ledger rejects non-canonical line and pass=False line.
            non_canon = Path(tmp) / "non_canon.jsonl"
            non_canon.write_text(json.dumps(entry, indent=None) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-canonical"):
                gate.verify_receipts_ledger(non_canon)

            fail_ledger = Path(tmp) / "fail.jsonl"
            fail_entry = self._sample_ledger_entry(**{"pass": False, "git_sha": "5" * 40})
            fail_ledger.write_bytes(gate.canonical_receipt_line(fail_entry) + b"\n")
            with self.assertRaisesRegex(ValueError, "failing receipt"):
                gate.verify_receipts_ledger(fail_ledger)

            # --class + --append-receipt rejected by CLI.
            recs_path = Path(tmp) / "recs.jsonl"
            recs_path.write_text("".join(json.dumps(r) + "\n" for r in suite_records()), encoding="utf-8")
            with patch("sys.stderr"), self.assertRaises(SystemExit) as err:
                run_gate(["evaluate", "--plan", "0x20", "--class", "C", "--records", str(recs_path),
                          "--append-receipt", str(ledger)])
            self.assertEqual(err.exception.code, 2)

            # summarize_width populates widths so ledger entries record tested widths.
            w_summary = gate.summarize_width([width_record("width", widths=(1, 2, 4))])
            self.assertEqual(w_summary["widths"], [1, 2, 4])

    def test_stacked_qmv_sdpa_still_forbids_wide_probes_and_stages_filters_suite(self):
        stack = C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA
        rollback = dict(id="r", op="rollback", steps=16, bit_mismatches=0,
                        dflash_verify_rows=8, dflash_verify_steps=4, dflash_nax_verify_calls=4,
                        dflash_nax_sdpa_calls_by_rows=[0] * 8 + [4] + [0] * 24)
        wide = rollback | {"op": "width", "id": "w", "widths": [1, 2], "seeds_equal": True,
                           "first_divergence_by_width": {"1": [None], "2": [None, None]},
                           "distinct_divergence_by_width": {"1": [None], "2": [None, None]},
                           "nax_verify_calls_by_width": {"1": 4, "2": 4},
                           "nax_verify_sdpa_calls_by_width": {"1": 4, "2": 4}}
        res = receipt_for(stack, "auto", [rollback, wide], required=("rollback",), external_draft=True)
        self.assertFalse(res["pass"])
        self.assertIn("w", res["summary"]["dflash_verify_exercised"]["missing"])

        # --stages filters out unrequested GATE_STAGES from suite before invoking probe binary.
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "suite.json"
            suite.write_text(json.dumps({
                "rollback": [{"id": "r"}],
                "width": [{"id": "w"}],
                "session_prefix": [{"id": "sp"}],
            }))
            out = Path(tmp) / "out.json"
            with patch.object(gate, "run_probes", return_value=[
                {"op": "rollback", "id": "r", "steps": 4, "bit_mismatches": 0},
                {"op": "session_prefix", "id": "sp"},
            ]) as run:
                self.assertEqual(run_gate(["run", "--binary", "B", "--model", "M", "--plan", "0x20",
                                           "--suite", str(suite), "--stages", "rollback", "--out", str(out)]), 0)
                self.assertEqual([p["op"] for p in run.call_args.args[3]], ["rollback", "session_prefix"])

        # Wide QMV batch probe requires dflash_nax_verify_calls >= ceil(steps / 4).
        low_calls = width_record(
            "width",
            widths=(1, 2, 4),
            dflash_verify_rows=8,
            dflash_verify_steps=40,
            dflash_nax_verify_calls=9,
            distinct_divergence_by_width={str(w): [None] * w for w in (1, 2, 4)},
            nax_verify_calls_by_width={str(w): 3 for w in (1, 2, 4)},
        )
        self.assertFalse(receipt_for(C_VERIFY_NAX_QMV, "fast", [low_calls], required=("width",),
                                     external_draft=True)["pass"])
        self.assertTrue(receipt_for(C_VERIFY_NAX_QMV, "fast", [low_calls | {"dflash_nax_verify_calls": 10}],
                                    required=("width",), external_draft=True)["pass"])

    def _sample_veryfast_objective(self, **overrides):
        report = {
            "schema_version": 1,
            "suites": {
                "ruler": {"count": 64, "score_exact": 0.875, "score_cand": 0.859375, "recovery_rate": 0.982143},
                "math500": {"count": 100, "score_exact": 0.80, "score_cand": 0.78, "recovery_rate": 0.975},
                "humaneval_plus": {"count": 100, "score_exact": 0.84, "score_cand": 0.82, "recovery_rate": 0.97619},
                "session_bench": {"count": 64, "score_exact": 0.875, "score_cand": 0.859375, "recovery_rate": 0.982143},
            },
            "composite_recovery": 0.978869,
            "raw_composite_recovery": 0.978869,
            "speed_gain_pct": 23.5,
            "swapouts_delta": 0,
            "new_8gram_loops": 0,
            "new_structured_errors": 0,
            "new_tool_call_errors": 0,
            "pass": True,
        }
        report.update(overrides)
        return report

    def _sample_v2_ledger_entry(self, **overrides):
        entry = self._sample_ledger_entry(
            schema_version=2,
            tier="veryfast",
            speed_gain_pct=23.5,
            mean_kl=0.19,
            delta_ppl=0.03,
            objective_suites={
                "ruler": {"count": 64, "score_exact": 0.875, "score_cand": 0.859375, "recovery_rate": 0.982143},
                "math500": {"count": 100, "score_exact": 0.80, "score_cand": 0.78, "recovery_rate": 0.975},
                "humaneval_plus": {"count": 100, "score_exact": 0.84, "score_cand": 0.82, "recovery_rate": 0.97619},
                "session_bench": {"count": 64, "score_exact": 0.875, "score_cand": 0.859375, "recovery_rate": 0.982143},
            },
            composite_recovery=0.978869,
            raw_composite_recovery=0.978869,
            new_8gram_loops=0,
            new_structured_errors=0,
            new_tool_call_errors=0,
            git_sha="a" * 40,
        )
        entry.update(overrides)
        return entry

    def test_delta_ppl_formula_and_boundary(self):
        # Verify delta_ppl = exp(mean_nll_cand - mean_nll_exact) - 1, distinct from relative delta_nll.
        exact_nll = 2.0
        cand_pass = exact_nll + math.log(1.0499)
        cand_fail = exact_nll + math.log(1.0501)

        rec_pass = suite_records(kl=0.25)
        rec_pass[1] = teacher([0.25] * 64, nll_exact=exact_nll, nll_cand=cand_pass)
        summary_pass = summarize(rec_pass, plan=0x20)
        self.assertAlmostEqual(summary_pass["teacher"]["delta_ppl"], 0.0499, places=6)
        self.assertNotAlmostEqual(summary_pass["teacher"]["delta_ppl"], summary_pass["teacher"]["delta_nll"], places=3)
        self.assertTrue(
            receipt_for(0x20, "veryfast", rec_pass, objective_report=self._sample_veryfast_objective())["pass"]
        )

        rec_fail = suite_records(kl=0.25)
        rec_fail[1] = teacher([0.25] * 64, nll_exact=exact_nll, nll_cand=cand_fail)
        res_fail = receipt_for(0x20, "veryfast", rec_fail, objective_report=self._sample_veryfast_objective())
        self.assertFalse(res_fail["pass"])
        self.assertIn("delta_ppl", {c["name"] for c in res_fail["checks"] if not c["pass"]})

        # Missing, negative, or non-finite NLL fails closed.
        for bad_nll in (None, -0.1, math.nan):
            with self.subTest(bad_nll=bad_nll):
                rec_bad = suite_records(kl=0.25)
                rec_bad[1] = teacher([0.25] * 16, nll_exact=exact_nll, nll_cand=cand_pass)
                rec_bad[1]["steps"][0]["stats"]["nll_cand"] = bad_nll
                res_bad = receipt_for(0x20, "veryfast", rec_bad, objective_report=self._sample_veryfast_objective())
                self.assertFalse(res_bad["pass"])
                self.assertIsNone(res_bad["summary"]["teacher"]["delta_ppl"])

    def test_veryfast_tier_lifts_kl_veto_but_keeps_hard_breakers(self):
        recs = suite_records(kl=0.25)
        recs[1] = teacher([0.25] * 128, nll_exact=2.0, nll_cand=2.0 + math.log(1.03))
        obj = self._sample_veryfast_objective()

        # High mean_kl passes veryfast but fails fast.
        self.assertTrue(receipt_for(0x20, "veryfast", recs, objective_report=obj)["pass"])
        self.assertFalse(receipt_for(0x20, "fast", recs)["pass"])

        # Missing objective report fails closed.
        self.assertFalse(receipt_for(0x20, "veryfast", recs)["pass"])

        # Breaking nonfinite, rollback, swapouts_delta, or speed_gain_pct fails closed.
        rec_nonfin = suite_records(kl=0.25)
        rec_nonfin[1] = teacher([0.25] * 128, nll_exact=2.0, nll_cand=2.0 + math.log(1.03))
        rec_nonfin[1]["steps"][0]["stats"]["finite"] = 0
        self.assertFalse(receipt_for(0x20, "veryfast", rec_nonfin, objective_report=obj)["pass"])

        rec_rb = suite_records(kl=0.25, mismatches=1)
        rec_rb[1] = teacher([0.25] * 128, nll_exact=2.0, nll_cand=2.0 + math.log(1.03))
        self.assertFalse(receipt_for(0x20, "veryfast", rec_rb, objective_report=obj)["pass"])

        self.assertFalse(receipt_for(0x20, "veryfast", recs, objective_report=obj, swapouts_delta=1)["pass"])
        self.assertFalse(
            receipt_for(0x20, "veryfast", recs, objective_report=self._sample_veryfast_objective(speed_gain_pct=19.9))["pass"]
        )
        self.assertFalse(
            receipt_for(0x20, "veryfast", recs, objective_report=self._sample_veryfast_objective(speed_gain_pct=None))["pass"]
        )
        # Omitting fr256 or width from required stages fails closed for veryfast.
        for omitted in (("rollback", "teacher"), ("rollback", "teacher", "fr256"), ("rollback", "teacher", "width")):
            with self.subTest(required=omitted):
                res_omitted = receipt_for(0x20, "veryfast", recs, required=omitted, objective_report=obj)
                self.assertFalse(res_omitted["pass"])
                self.assertIn("veryfast_required_stages", {c["name"] for c in res_omitted["checks"] if not c["pass"]})

    def test_receipts_ledger_v1_v2_compat_and_sanitization(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "receipts.jsonl"
            d1 = gate.append_receipt(ledger, self._sample_ledger_entry())
            d2 = gate.append_receipt(ledger, self._sample_v2_ledger_entry())
            self.assertEqual(gate.verify_receipts_ledger(ledger), [d1, d2])

            with self.assertRaisesRegex(ValueError, "duplicate receipt_sha256"):
                gate.append_receipt(ledger, self._sample_v2_ledger_entry())

            with self.assertRaisesRegex(ValueError, "schema_version 2"):
                gate.canonical_receipt_line(self._sample_ledger_entry(tier="veryfast"))

            with self.assertRaisesRegex(ValueError, "reserved for veryfast"):
                gate.canonical_receipt_line(self._sample_v2_ledger_entry(tier="fast"))

            with self.assertRaisesRegex(ValueError, "does not match objective_suites"):
                gate.canonical_receipt_line(self._sample_v2_ledger_entry(composite_recovery=0.9999))

            with self.assertRaisesRegex(ValueError, "swapouts_delta == 0"):
                gate.append_receipt(ledger, self._sample_v2_ledger_entry(swapouts_delta=1, git_sha="b" * 40))

            with self.assertRaisesRegex(ValueError, "failing receipt"):
                gate.append_receipt(ledger, self._sample_v2_ledger_entry(**{"pass": False, "git_sha": "c" * 40}))

            with self.assertRaisesRegex(ValueError, "private paths"):
                gate.append_receipt(ledger, self._sample_v2_ledger_entry(model="/Users/lin/model", git_sha="d" * 40))

            with self.assertRaises(ValueError):
                gate.append_receipt(ledger, self._sample_v2_ledger_entry(delta_ppl=math.nan, git_sha="e" * 40))

        repo_ledger = Path(__file__).resolve().parent.parent / "benchmarks" / "precision" / "receipts.jsonl"
        self.assertIsInstance(gate.verify_receipts_ledger(repo_ledger), list)

    def test_lossy_gate_cli_veryfast_end_to_end(self):
        recs = suite_records(kl=0.25)
        recs[1] = teacher([0.25] * 64, nll_exact=2.0, nll_cand=2.0 + math.log(1.03))
        obj = self._sample_veryfast_objective()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recs_path = root / "records.jsonl"
            obj_path = root / "objective.json"
            out_path = root / "receipt.json"
            ledger_path = root / "receipts.jsonl"
            recs_path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
            obj_path.write_text(json.dumps(obj), encoding="utf-8")

            rc = run_gate([
                "evaluate",
                "--plan", "0x20",
                "--tier", "veryfast",
                "--records", str(recs_path),
                "--objective-report", str(obj_path),
                "--append-receipt", str(ledger_path),
                "--out", str(out_path),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(result["pass"])
            self.assertEqual(len(result["receipt_sha256"]), 64)
            self.assertEqual(gate.verify_receipts_ledger(ledger_path), [result["receipt_sha256"]])

            # Reject combining class and veryfast tier options during argument parsing.
            with patch("sys.stderr"), self.assertRaises(SystemExit) as err:
                run_gate([
                    "evaluate",
                    "--plan", "0x20",
                    "--tier", "veryfast",
                    "--class", "C",
                    "--records", str(recs_path),
                ])
            self.assertEqual(err.exception.code, 2)

    def test_rot4_kv_exempts_bf16_sdpa_counts_in_summarize_and_verdict(self):
        base_width = {
            "id": "w0",
            "op": "width",
            "steps": 16,
            "widths": [1, 2],
            "seeds_equal": True,
            "first_divergence_by_width": {"1": [None], "2": [None, None]},
            "distinct_divergence_by_width": {"1": [None], "2": [None, None]},
            "bit_exact_self_consistent": True,
            "token_trajectory_match": True,
            "nax_verify_calls_by_width": {"1": 16, "2": 16},
            "nax_verify_sdpa_calls_by_width": {"1": 0, "2": 0},
        }
        for plan_bits in (0x100, 0x20_0100, 0x30_0100):
            records = [
                {"id": "r0", "op": "rollback", "steps": 16, "bit_mismatches": 0},
                teacher([0.0] * 64),
                {"id": "f0", "op": "fr256", "has_recurrent_state": False, "steps": [stats()] * 256, "states": []},
                dict(base_width),
            ]
            summary = summarize(records, plan=plan_bits)
            checks, passed = verdict(
                "veryfast",
                summary,
                plan=plan_bits,
                objective_report=self._sample_veryfast_objective(),
            )
            by_name = {c["name"]: c for c in checks}
            self.assertTrue(passed, (hex(plan_bits), checks))
            self.assertNotIn("width_nax_sdpa_exercised", by_name)
            if plan_bits == 0x30_0100:
                self.assertIn("width_nax_verify_exercised", by_name)
                self.assertTrue(by_name["width_nax_verify_exercised"]["pass"])
                zero_qmv = dict(base_width, nax_verify_calls_by_width={"1": 0, "2": 0})
                fail_summary = summarize(records[:-1] + [zero_qmv], plan=plan_bits)
                fail_checks, fail_passed = verdict(
                    "veryfast",
                    fail_summary,
                    plan=plan_bits,
                    objective_report=self._sample_veryfast_objective(),
                )
                fail_by_name = {c["name"]: c for c in fail_checks}
                self.assertFalse(fail_passed)
                self.assertFalse(fail_by_name["width_nax_verify_exercised"]["pass"])


if __name__ == "__main__":
    unittest.main()
