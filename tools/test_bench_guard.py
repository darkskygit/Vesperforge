"""Unit tests for tools/bench_guard.py."""

from __future__ import annotations

import math
import unittest

from tools import bench_guard


class BenchGuardTest(unittest.TestCase):
    def test_constants_match_documented_guardrails(self) -> None:
        self.assertEqual(bench_guard.M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB, 218.0)
        self.assertEqual(bench_guard.MAX_SWAP_DELTA_MIB, 0.0)

    def test_decode_union_seconds_handles_empty_and_zero_length(self) -> None:
        self.assertEqual(bench_guard.decode_union_seconds([]), 0.0)
        self.assertEqual(bench_guard.decode_union_seconds([(2.0, 2.0), (5.0, 5.0)]), 0.0)

    def test_decode_union_seconds_merges_overlapping_and_touching_intervals(self) -> None:
        intervals = [(5.0, 10.0), (1.0, 4.0), (3.0, 6.0), (10.0, 12.5)]
        self.assertEqual(bench_guard.merge_intervals(intervals), [(1.0, 12.5)])
        self.assertAlmostEqual(bench_guard.decode_union_seconds(intervals), 11.5)

    def test_decode_union_seconds_excludes_idle_gaps_between_disjoint_windows(self) -> None:
        # Total span max(end) - min(start) is 22.0s, but active union is 4.0s + 6.0s = 10.0s.
        intervals = [(16.0, 22.0), (0.0, 4.0), (1.0, 3.0), (18.0, 20.0)]
        self.assertEqual(bench_guard.merge_intervals(intervals), [(0.0, 4.0), (16.0, 22.0)])
        union_s = bench_guard.decode_union_seconds(intervals)
        self.assertAlmostEqual(union_s, 10.0)
        self.assertLess(union_s, 22.0)
        self.assertAlmostEqual(bench_guard.decode_union_tok_s(500, intervals), 50.0)

    def test_decode_union_rejects_inverted_or_non_finite_intervals(self) -> None:
        with self.assertRaises(ValueError):
            bench_guard.decode_union_seconds([(5.0, 4.0)])
        with self.assertRaises(ValueError):
            bench_guard.decode_union_seconds([(0.0, math.nan)])
        with self.assertRaises(ValueError):
            bench_guard.decode_union_tok_s(128, [])

    def test_prefill_tok_s_subtracts_first_admission_time(self) -> None:
        rate = bench_guard.prefill_tok_s(
            total_prompt_tokens=32768,
            first_admission_s=12.5,
            last_first_token_s=20.5,
        )
        self.assertAlmostEqual(rate, 4096.0)
        with self.assertRaises(ValueError):
            bench_guard.prefill_tok_s(1024, 10.0, 10.0)
        with self.assertRaises(ValueError):
            bench_guard.prefill_tok_s(1024, 10.0, 9.5)

    def test_memory_guard_checks_footprint_and_swap_delta(self) -> None:
        ok, violations = bench_guard.check_memory_guard(216.45, 0.0)
        self.assertTrue(ok)
        self.assertEqual(violations, [])

        # Reclaimed swap (negative delta) passes.
        bench_guard.assert_memory_guard(180.0, -16.0)

        ok, violations = bench_guard.check_memory_guard(218.01, 0.0)
        self.assertFalse(ok)
        self.assertEqual(len(violations), 1)

        ok, violations = bench_guard.check_memory_guard(200.0, 0.25)
        self.assertFalse(ok)
        self.assertEqual(len(violations), 1)

        with self.assertRaises(ValueError):
            bench_guard.assert_memory_guard(220.0, 1.0)


if __name__ == "__main__":
    unittest.main()
