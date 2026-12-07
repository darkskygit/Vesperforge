"""Unit tests for tools/bench_guard.py."""

from __future__ import annotations

import math
import os
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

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

    def run_cell(self, code: str, **overrides):
        options = {
            "interval_s": 0.01,
            "term_grace_s": 5.0,
            "sample_footprint": lambda _: 100.0,
            "sample_swap": lambda: 512.0,
        }
        return bench_guard.run_guarded([sys.executable, "-c", code], **(options | overrides))

    def test_watchdog_reports_a_clean_cell_and_its_exit_code(self) -> None:
        report = self.run_cell("pass")
        self.assertTrue(report.ok)
        self.assertEqual((report.returncode, report.swap_delta_mib, report.violations), (0, 0.0, []))
        failed = self.run_cell("raise SystemExit(3)")
        self.assertFalse(failed.ok)
        self.assertEqual((failed.returncode, failed.violations), (3, []))

    def test_watchdog_stops_a_running_cell_at_the_first_violation(self) -> None:
        def sequence(values):
            remaining = list(values)
            return lambda *_: remaining.pop(0) if len(remaining) > 1 else remaining[0]

        cases = [
            ("footprint", {"sample_footprint": sequence([217.9, 218.01])}, "218.01 GiB exceeds cap 218.00"),
            ("swap", {"sample_swap": sequence([512.0, 512.0, 512.25])}, "swap delta 0.25 MiB"),
            ("unreadable", {"sample_footprint": lambda _: None}, "unavailable"),
        ]
        for name, overrides, message in cases:
            with self.subTest(name):
                started = time.monotonic()
                report = self.run_cell("import time\ntime.sleep(60)", **overrides)
                self.assertLess(time.monotonic() - started, 30.0)
                self.assertEqual(report.returncode, -signal.SIGTERM)
                self.assertFalse(report.ok)
                self.assertIn(message, report.violations[0])

    def test_watchdog_kills_a_cell_that_ignores_sigterm(self) -> None:
        read_end, write_end = os.pipe()
        try:
            def after_ready(_):
                # The cell writes one byte once it ignores SIGTERM.
                os.read(read_end, 1)
                return 300.0

            report = self.run_cell(
                "import os, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"os.write({write_end}, b'x')\n"
                "time.sleep(60)",
                sample_footprint=after_ready,
                term_grace_s=0.2,
                pass_fds=(write_end,),
            )
        finally:
            os.close(read_end)
            os.close(write_end)
        self.assertEqual(report.returncode, -signal.SIGKILL)

    def spawn_child_then_exit(self, child: str) -> str:
        # The leader starts a child in its own process group, passes it the leader pid and exits 0.
        return (
            "import os, subprocess, sys\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}, str(os.getpid())])\n"
        )

    def test_watchdog_waits_for_children_that_outlive_the_leader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "child-done")
            pids: list[int] = []
            report = self.run_cell(
                self.spawn_child_then_exit(
                    f"import time\ntime.sleep(0.5)\nopen({marker!r}, 'w').close()"
                ),
                sample_footprint=lambda pgid: pids.append(pgid) or 100.0,
            )
            self.assertTrue(report.ok, report.violations)
            self.assertEqual(report.returncode, 0)
            self.assertTrue(os.path.exists(marker))
            self.assertFalse(bench_guard.group_alive(pids[0]))

    def test_watchdog_stops_children_that_outlive_the_leader_or_a_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orphaned = os.path.join(tmp, "orphaned")
            # The child marks the moment the leader has exited, then keeps running.
            child = (
                "import os, sys, time\n"
                "while os.getppid() == int(sys.argv[1]):\n"
                "    time.sleep(0.01)\n"
                f"open({orphaned!r}, 'w').close()\n"
                "time.sleep(60)"
            )
            cases = [
                ("linger", lambda: 100.0, {"orphan_grace_s": 0.2}, "outlived the leader"),
                (
                    "footprint",
                    lambda: 218.5 if os.path.exists(orphaned) else 100.0,
                    {},
                    "218.50 GiB exceeds cap 218.00",
                ),
            ]
            for name, sample, overrides, message in cases:
                with self.subTest(name):
                    if os.path.exists(orphaned):
                        os.unlink(orphaned)
                    pids: list[int] = []
                    started = time.monotonic()
                    report = self.run_cell(
                        self.spawn_child_then_exit(child),
                        sample_footprint=lambda pgid, sample=sample: pids.append(pgid) or sample(),
                        **overrides,
                    )
                    self.assertLess(time.monotonic() - started, 30.0)
                    self.assertEqual(report.returncode, 0)
                    self.assertFalse(report.ok)
                    self.assertIn(message, report.violations[0])
                    self.assertFalse(bench_guard.group_alive(pids[0]))

    def test_group_footprint_rejects_an_unreadable_live_member_and_skips_an_exited_one(self) -> None:
        gib = 1 << 30
        cases = [
            # (members as (pid, rusage or None, alive), expected GiB or None)
            ([(11, (gib, gib), True), (12, None, True)], None),
            ([(11, (gib, gib), True), (12, None, False)], 1.0),
            ([(11, (gib, 2 * gib), True), (12, (gib, gib), True)], 2.0),
            ([(11, None, False), (12, None, False)], None),
        ]
        for members, expected in cases:
            with self.subTest(members=members):
                usage = {pid: rusage for pid, rusage, _ in members}
                alive = {pid: live for pid, _, live in members}
                with (
                    mock.patch.object(bench_guard, "group_pids", return_value=list(usage)),
                    mock.patch.object(bench_guard, "pid_rusage", side_effect=usage.__getitem__),
                    mock.patch.object(bench_guard, "pid_alive", side_effect=alive.__getitem__),
                ):
                    self.assertEqual(bench_guard.group_phys_footprint_gib(10), expected)

    def test_pid_alive_tells_a_live_process_from_an_exited_one(self) -> None:
        self.assertTrue(bench_guard.pid_alive(os.getpid()))
        child = os.fork()
        if child == 0:
            os._exit(0)
        os.waitpid(child, 0)
        self.assertFalse(bench_guard.pid_alive(child))

    @unittest.skipUnless(sys.platform == "darwin", "reads macOS process accounting")
    def test_watchdog_counts_the_real_footprint_of_an_orphaned_child(self) -> None:
        report = self.run_cell(
            self.spawn_child_then_exit(
                "import os, sys, time\n"
                "while os.getppid() == int(sys.argv[1]):\n"
                "    time.sleep(0.01)\n"
                "block = bytearray(b'x' * (192 << 20))\n"
                "time.sleep(1.0)"
            ),
            sample_footprint=bench_guard.group_phys_footprint_gib,
        )
        self.assertTrue(report.ok, report.violations)
        self.assertGreater(report.peak_phys_footprint_gib, 0.125)

    @unittest.skipUnless(sys.platform == "darwin", "reads macOS process accounting")
    def test_watchdog_samples_the_real_footprint_and_swap(self) -> None:
        self.assertGreaterEqual(bench_guard.swap_used_mib(), 0.0)
        report = self.run_cell(
            "import time\nblock = bytearray(b'x' * (192 << 20))\ntime.sleep(60)",
            sample_footprint=bench_guard.group_phys_footprint_gib,
            max_phys_footprint_gib=0.125,
        )
        self.assertEqual(report.returncode, -signal.SIGTERM)
        self.assertGreater(report.peak_phys_footprint_gib, 0.125)
        self.assertLess(report.peak_phys_footprint_gib, 2.0)


if __name__ == "__main__":
    unittest.main()
