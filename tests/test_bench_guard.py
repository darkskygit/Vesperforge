"""Unit tests for tools/bench_guard.py."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tools import bench_guard


class BenchGuardTest(unittest.TestCase):
    def test_constants_match_documented_guardrails(self) -> None:
        self.assertEqual(bench_guard.M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB, 218.0)
        self.assertEqual(bench_guard.MAX_SWAP_DELTA_MIB, 0.0)

    def test_swap_usage_parses_supported_units_and_rejects_malformed_fields(self) -> None:
        for field, expected in (
            ("512K", 0.5), ("0.125M", 0.125), ("1.50 G", 1536.0), ("1T", 1048576.0),
        ):
            with self.subTest(field=field):
                output = f"total = 2.0T  used = {field}  free = 1.0T  (encrypted)"
                self.assertEqual(bench_guard.parse_swap_used_mib(output), expected)
        for field in ("", "1.X", "1B", "3.4.5M", "-1M", "1MB", "infG"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench_guard.parse_swap_used_mib(f"total = 2G  used = {field}  free = 1G")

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

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
    def test_watchdog_reports_a_clean_cell_and_its_exit_code(self) -> None:
        report = self.run_cell("pass")
        self.assertTrue(report.ok)
        self.assertEqual((report.returncode, report.swap_delta_mib, report.violations), (0, 0.0, []))
        failed = self.run_cell("raise SystemExit(3)")
        self.assertFalse(failed.ok)
        self.assertEqual((failed.returncode, failed.violations), (3, []))

    def test_timeout_uses_monotonic_deadline_and_stops_the_cell(self) -> None:
        with (
            mock.patch.object(bench_guard.subprocess, "Popen") as popen,
            mock.patch.object(bench_guard, "_stop_group") as stop,
            mock.patch.object(bench_guard.time, "monotonic", side_effect=[0.0, 2.0]),
        ):
            process = popen.return_value
            process.pid = 42
            process.poll.return_value = None
            process.returncode = -signal.SIGTERM
            report = self.run_cell("pass", timeout_s=2)
        self.assertEqual(report.violations, ["Cell exceeded its 2 s timeout"])
        stop.assert_called_once_with(process, 5.0)
        for timeout in (0, -1, math.inf, math.nan):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.run_cell("pass", timeout_s=timeout)

    def test_process_guards_refuse_nonpositive_ids_without_signalling(self) -> None:
        with mock.patch.object(os, "kill") as kill, mock.patch.object(os, "killpg") as killpg:
            for pid in (0, -1):
                with self.subTest(pid=pid):
                    self.assertFalse(bench_guard.pid_alive(pid))
                    with self.assertRaisesRegex(ValueError, "Invalid benchmark process group"):
                        bench_guard._stop_group(mock.Mock(pid=pid), 0)
            kill.assert_not_called()
            killpg.assert_not_called()

    def test_verify_plan_rejects_retired_plans_and_accepts_active_plans(self) -> None:
        for retired in (
            "C_QWEN_WIDE_M4",
            "C_FLASH_WIDE_QMV",
            "W_HOT_HI6",
            "W_HOT_HI5",
            "W_HOT_HI4",
            "C_VERIFY_NAX_QMV|C_QWEN_WIDE_M4",
            "C_VERIFY_NAX_SDPA|W_HOT_HI6",
            "0x1",
            "0x2",
            "0x4",
            "0x10",
            "0x800",
            "0x1000",
            "0x2000",
            "0x4000",
            "0x10_0004",
            "0x40_0800",
        ):
            with self.subTest(retired=retired):
                ok, bits, reason = bench_guard._parse_verify_plan(retired)
                self.assertFalse(ok)
                self.assertIsNone(bits)
                self.assertTrue(reason)
        for plan, bits in (
            ("C_BAILING_PREFILL", 0x20),
            ("C_VERIFY_NAX_QMV|C_VERIFY_NAX_SDPA", 0x30_0000),
            ("Plan(0x30_0000: C_VERIFY_NAX_QMV|C_VERIFY_NAX_SDPA)", 0x30_0000),
            ("C_DS41_PREFILL", 0x40_0000),
            ("K_QWEN27_ROT4_KV", 0x100),
            ("K_DS41_PREFILL_INT8", 0x400),
            ("C_DS41_PREFILL|K_DS41_PREFILL_INT8", 0x40_0400),
        ):
            with self.subTest(plan=plan):
                self.assertEqual(bench_guard._parse_verify_plan(plan)[:2], (True, bits))
        catalog_path = Path(__file__).resolve().parent.parent / "tools" / "lossy_gate_plans.json"
        with catalog_path.open(encoding="utf-8") as handle:
            active_plans = {k: v for k, v in json.load(handle)["plans"].items() if v != 0}
        self.assertEqual(bench_guard.KNOWN_PLAN_BITS, active_plans)

    def test_swap_uses_the_system_sysctl(self) -> None:
        with mock.patch.object(bench_guard.subprocess, "run", return_value=mock.Mock(stdout="used = 2G")) as run:
            self.assertEqual(bench_guard.swap_used_mib(), 2048.0)
        self.assertEqual(run.call_args.args[0], ["/usr/sbin/sysctl", "-n", "vm.swapusage"])

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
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

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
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

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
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

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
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


def _valid_online_receipt(**overrides):
    receipt = {
        "track": "online_serving",
        "scheduler_mode": "unified_mixed",
        "concurrency": 4,
        "num_prompts": 16,
        "total_output_tokens": 2048,
        "bench_wall_seconds": 16.0,
        "output_throughput_tok_s": 128.0,
        "ttft_min_s": 0.25,
        "ttft_max_s": 1.20,
        "e2e_seconds": 16.0,
        "ignore_eos": True,
        "target_max_tokens": 128,
        "prefix_cache_mode": "uncached",
        "cached_tokens": 0,
        "peak_phys_footprint_gib": 120.0,
        "swap_delta_mib": 0.0,
        "rounds": 3,
        "aggregation": "mean",
        "requests": [
            {
                "output_tokens": 128,
                "completion_tokens": 128,
                "sse_chunks": 64,
                "token_count_source": "usage",
                "retokenized_tokens": 128,
            }
            for _ in range(16)
        ],
    }
    receipt.update(overrides)
    return receipt


def _valid_offline_receipt(**overrides):
    receipt = {
        "track": "offline_microbench",
        "scheduler_mode": "lockstep",
        "tg_union_tok_s": 101.6,
        "tg_active_tok_s": 140.0,
        "ttft_min_s": 2.0,
        "ttft_max_s": 2.5,
        "e2e_seconds": 4.5,
        "ignore_eos": True,
        "target_max_tokens": 128,
        "prefix_cache_mode": "uncached",
        "cached_tokens": 0,
        "peak_phys_footprint_gib": 96.0,
        "swap_delta_mib": 0.0,
        "requests": [
            {
                "input_tokens": 8192,
                "output_tokens": 128,
                "first_token_s": 2.0,
                "last_token_s": 4.0,
            },
            {
                "input_tokens": 8192,
                "output_tokens": 128,
                "first_token_s": 2.5,
                "last_token_s": 4.5,
            },
        ],
    }
    receipt.update(overrides)
    return receipt


class ReceiptGuardrailTest(unittest.TestCase):
    def test_valid_online_and_offline_receipts_pass_all_guardrails(self) -> None:
        for receipt in (_valid_online_receipt(), _valid_offline_receipt()):
            ok, violations = bench_guard.validate_benchmark_receipt(receipt)
            self.assertTrue(ok, violations)
            self.assertEqual(violations, [])

    def test_guardrail_1_online_conservation_rejects_wall_trimming(self) -> None:
        ok, violations = bench_guard.check_conservation(
            _valid_online_receipt(output_throughput_tok_s=128.05)
        )
        self.assertTrue(ok, violations)

        # Excluding prefill time inflates throughput above the 0.1% tolerance.
        bad = _valid_online_receipt(output_throughput_tok_s=128.2)
        ok, violations = bench_guard.check_conservation(bad)
        self.assertFalse(ok)
        self.assertTrue(any("CONSERVATION_MISMATCH" in v for v in violations), violations)

        missing = _valid_online_receipt()
        del missing["bench_wall_seconds"]
        ok, violations = bench_guard.check_conservation(missing)
        self.assertFalse(ok)
        self.assertTrue(any("MISSING_CONSERVATION_FIELDS" in v for v in violations), violations)

        # Warmup and failed requests are excluded from online total_output_tokens cross-check.
        with_warmup = _valid_online_receipt(
            total_output_tokens=256,
            bench_wall_seconds=2.0,
            output_throughput_tok_s=128.0,
            requests=[
                {"output_tokens": 128},
                {"output_tokens": 128},
                {"output_tokens": 64, "warmup": True},
                {"output_tokens": 32, "status": "failed"},
            ],
        )
        ok, violations = bench_guard.check_conservation(with_warmup)
        self.assertTrue(ok, violations)

        inflated_total = _valid_online_receipt(
            total_output_tokens=512,
            bench_wall_seconds=4.0,
            output_throughput_tok_s=128.0,
            requests=[
                {"output_tokens": 128},
                {"output_tokens": 128},
            ],
        )
        ok, violations = bench_guard.check_conservation(inflated_total)
        self.assertFalse(ok)
        self.assertTrue(any("TOTAL_OUTPUT_TOKENS_MISMATCH" in v for v in violations), violations)

        bad_req = _valid_online_receipt(
            total_output_tokens=256,
            bench_wall_seconds=2.0,
            output_throughput_tok_s=128.0,
            requests=[{"output_tokens": 128}, {"output_tokens": -1}],
        )
        ok, violations = bench_guard.check_conservation(bad_req)
        self.assertFalse(ok)
        self.assertTrue(any("INVALID_REQUEST_OUTPUT_TOKENS" in v for v in violations), violations)

    def test_incomplete_receipt_requests_distinguish_failure_from_token_limits(self) -> None:
        for details, valid in (
            ({"reason": "cancelled"}, False),
            ({"incomplete_details": {"reason": "cancelled"}}, False),
            ({"incomplete_details": {"reason": "memory_pressure"}}, False),
            ({}, False),
            ({"reason": "length", "incomplete_details": {"reason": "cancelled"}}, False),
            ({"reason": "cancelled", "incomplete_details": {"reason": "max_output_tokens"}}, False),
            ({"reason": "length", "incomplete_details": {"reason": "max_output_tokens"}}, False),
            ({"reason": "length", "incomplete_details": {"reason": ""}}, False),
            ({"reason": "length", "incomplete_details": "cancelled"}, False),
            ({"incomplete_details": "cancelled"}, False),
            ({"reason": "length", "incomplete_details": []}, False),
            ({"reason": "max_tokens"}, True),
            ({"reason": "length"}, True),
            ({"reason": "length", "incomplete_details": {"reason": "length"}}, True),
            ({"incomplete_details": {"reason": "max_output_tokens"}}, True),
        ):
            with self.subTest(details=details):
                receipt = _valid_online_receipt()
                receipt["requests"][0].update(status="incomplete", **details)
                ok, violations = bench_guard.validate_benchmark_receipt(receipt)
                self.assertEqual(ok, valid, violations)
                if not valid:
                    self.assertTrue(any("SHALLOW_WAVE_DEPTH" in v for v in violations), violations)

    def test_non_terminal_and_cancelled_request_statuses_are_rejected(self) -> None:
        for bad_status in ("cancelled", "queued", "in_progress", "unknown_status", "", "   "):
            with self.subTest(status=bad_status):
                receipt = _valid_online_receipt()
                receipt["requests"][0]["status"] = bad_status
                ok, violations = bench_guard.validate_benchmark_receipt(receipt)
                self.assertFalse(ok, violations)
                self.assertTrue(any("SHALLOW_WAVE_DEPTH" in v for v in violations), violations)

        for ok_status in ("completed", "ok", "succeeded"):
            with self.subTest(status=ok_status):
                receipt = _valid_online_receipt()
                receipt["requests"][0]["status"] = ok_status
                ok, violations = bench_guard.validate_benchmark_receipt(receipt)
                self.assertTrue(ok, violations)

    def test_guardrail_1_offline_enforces_n_minus_1_and_metric_bounds(self) -> None:
        # 2 streams * 128 tokens over union [2.0, 4.5] (2.5s):
        # N-1 gives (127 + 127) / 2.5 = 101.6 tok/s, while N gives 256 / 2.5 = 102.4 (+0.79%).
        reqs = [
            {"output_tokens": 128, "first_token_s": 2.0, "last_token_s": 4.0},
            {"output_tokens": 128, "first_token_s": 2.5, "last_token_s": 4.5},
            {"output_tokens": 64, "first_token_s": 0.1, "last_token_s": 1.0, "warmup": True},
        ]
        good = _valid_offline_receipt(requests=reqs, tg_union_tok_s=101.6, tg_active_tok_s=110.0)
        ok, violations = bench_guard.check_conservation(good)
        self.assertTrue(ok, violations)

        using_n = _valid_offline_receipt(requests=reqs, tg_union_tok_s=102.4, tg_active_tok_s=110.0)
        ok, violations = bench_guard.check_conservation(using_n)
        self.assertFalse(ok)
        self.assertTrue(any("DECODE_UNION" in v for v in violations), violations)

        # Even at N=2048 where (N / (N - 1) - 1) < 0.001, exact N usage is caught.
        large_reqs = [{"output_tokens": 2048, "first_token_s": 1.0, "last_token_s": 3.0}]
        large_n = _valid_offline_receipt(
            requests=large_reqs,
            tg_union_tok_s=2048 / 2.0,
            tg_active_tok_s=1100.0,
            target_max_tokens=2048,
        )
        ok, violations = bench_guard.check_conservation(large_n)
        self.assertFalse(ok)
        self.assertTrue(any("N_INSTEAD_OF_N_MINUS_1" in v for v in violations), violations)

        # Mathematical bounds: tg_union <= tg_active + 1e-6 and ttft_min <= ttft_max <= e2e_seconds + 1e-6.
        inverted_tg = _valid_offline_receipt(
            requests=reqs, tg_union_tok_s=101.6, tg_active_tok_s=100.0
        )
        ok, violations = bench_guard.check_conservation(inverted_tg)
        self.assertFalse(ok)
        self.assertTrue(any("TG_UNION_EXCEEDS_ACTIVE" in v for v in violations), violations)

        bad_ttft = _valid_offline_receipt(
            requests=reqs, tg_union_tok_s=101.6, ttft_min_s=3.0, ttft_max_s=2.5
        )
        ok, violations = bench_guard.check_conservation(bad_ttft)
        self.assertFalse(ok)
        self.assertTrue(any("TTFT_ORDER_VIOLATION" in v for v in violations), violations)

        bad_e2e = _valid_offline_receipt(
            requests=reqs, tg_union_tok_s=101.6, ttft_max_s=5.0, e2e_seconds=4.5
        )
        ok, violations = bench_guard.check_conservation(bad_e2e)
        self.assertFalse(ok)
        self.assertTrue(any("TTFT_EXCEEDS_E2E" in v for v in violations), violations)

    def test_guardrail_2_online_wave_depth_enforcement(self) -> None:
        for conc, prompts, expected in (
            (1, 1, True),
            (2, 16, True),
            (2, 8, False),
            (4, 16, True),
            (4, 4, False),
            (8, 32, True),
            (8, 31, False),
        ):
            with self.subTest(concurrency=conc, num_prompts=prompts):
                ok, violations = bench_guard.check_wave_depth(
                    {"track": "online_serving", "concurrency": conc, "num_prompts": prompts}
                )
                self.assertEqual(ok, expected, violations)

        ok, _ = bench_guard.check_wave_depth(
            {"track": "offline_microbench", "concurrency": 4, "num_prompts": 4}
        )
        self.assertTrue(ok)

        ok, violations = bench_guard.check_wave_depth({"track": "online_serving", "num_prompts": 16})
        self.assertFalse(ok)
        self.assertTrue(any("MISSING_CONCURRENCY" in v for v in violations), violations)

        for bad_conc in (4.5, True, 0, -2):
            ok, violations = bench_guard.check_wave_depth(
                {"track": "online_serving", "concurrency": bad_conc, "num_prompts": 32}
            )
            self.assertFalse(ok, bad_conc)
            self.assertTrue(any("INVALID_CONCURRENCY" in v for v in violations), violations)

        # Declared num_prompts cannot mask missing or failed per-request records.
        spoofed = {
            "track": "online_serving",
            "concurrency": 4,
            "num_prompts": 16,
            "requests": [{"output_tokens": 128}],
        }
        ok, violations = bench_guard.check_wave_depth(spoofed)
        self.assertFalse(ok)
        self.assertTrue(any("NUM_PROMPTS_MISMATCH" in v for v in violations), violations)
        self.assertTrue(any("SHALLOW_WAVE_DEPTH" in v for v in violations), violations)

        insufficient_ok = {
            "track": "online_serving",
            "concurrency": 4,
            "num_prompts": 16,
            "requests": [{"output_tokens": 128} for _ in range(15)]
            + [{"output_tokens": 0, "status": "failed"}]
            + [{"output_tokens": 64, "warmup": True}],
        }
        ok, violations = bench_guard.check_wave_depth(insufficient_ok)
        self.assertFalse(ok)
        self.assertTrue(any("SHALLOW_WAVE_DEPTH" in v for v in violations), violations)

        with_warmup_ok = {
            "track": "online_serving",
            "concurrency": 4,
            "num_prompts": 16,
            "requests": [{"output_tokens": 128} for _ in range(16)]
            + [{"output_tokens": 64, "warmup": True}],
        }
        ok, violations = bench_guard.check_wave_depth(with_warmup_ok)
        self.assertTrue(ok, violations)

    def test_guardrail_3_chunked_prefill_itl_starvation_gate(self) -> None:
        healthy = _valid_online_receipt(
            itl_max_s=0.35,
            single_long_prefill_s=1.0,
            itl_p99_s=0.12,
            tpot_p50_s=0.04,
        )
        ok, violations = bench_guard.check_chunked_prefill_health(healthy)
        self.assertTrue(ok, violations)
        self.assertAlmostEqual(bench_guard.itl_p99_tpot_p50_ratio(healthy), 3.0)

        starved = _valid_online_receipt(itl_max_ms=850.0, single_long_prefill_s=1.0)
        ok, violations = bench_guard.check_chunked_prefill_health(starved)
        self.assertFalse(ok)
        self.assertTrue(
            any("PREFILL_STARVES_DECODE / BARRIER_DETECTED" in v for v in violations),
            violations,
        )

        ok, violations = bench_guard.check_chunked_prefill_health(
            healthy, max_itl_p99_tpot_ratio=2.5
        )
        self.assertFalse(ok)
        self.assertTrue(any("ITL_TPOT_SPIKE_RATIO" in v for v in violations), violations)

    def test_guardrail_4_real_token_counting_rejects_sse_chunks_and_drift(self) -> None:
        good = _valid_online_receipt(
            requests=[
                {
                    "completion_tokens": 128,
                    "sse_chunks": 32,
                    "token_count_source": "usage",
                    "retokenized_tokens": 126,
                }
            ]
        )
        ok, violations = bench_guard.check_token_counting(good)
        self.assertTrue(ok, violations)

        sse_est = _valid_online_receipt(
            requests=[
                {
                    "completion_tokens": 32,
                    "sse_chunks": 32,
                    "token_count_source": "sse_chunks",
                }
            ]
        )
        ok, violations = bench_guard.check_token_counting(sse_est)
        self.assertFalse(ok)
        self.assertTrue(any("SSE_CHUNK_TOKEN_ESTIMATE" in v for v in violations), violations)

        drifted = _valid_online_receipt(
            requests=[
                {
                    "completion_tokens": 128,
                    "token_count_source": "usage",
                    "retokenized_tokens": 160,
                }
            ]
        )
        ok, violations = bench_guard.check_token_counting(drifted)
        self.assertFalse(ok)
        self.assertTrue(any("TOKEN_COUNT_DRIFT" in v for v in violations), violations)

        ok, violations = bench_guard.check_token_counting(
            {"total_output_tokens": 128, "retokenized_tokens": 128}
        )
        self.assertTrue(ok, violations)

        ok, violations = bench_guard.check_token_counting({"retokenized_tokens": 128})
        self.assertFalse(ok)
        self.assertTrue(any("MISSING_COMPLETION_TOKENS" in v for v in violations), violations)

        for bad_comp in (-5, True, "128"):
            ok, violations = bench_guard.check_token_counting(
                {"completion_tokens": bad_comp, "retokenized_tokens": 128}
            )
            self.assertFalse(ok, bad_comp)
            self.assertTrue(any("INVALID_COMPLETION_TOKENS" in v for v in violations), violations)

    def test_guardrail_5_output_length_completeness(self) -> None:
        early_stop = _valid_online_receipt(
            ignore_eos=True,
            target_max_tokens=128,
            requests=[
                {"output_tokens": 128},
                {"output_tokens": 64},
                {"output_tokens": 10, "status": "failed"},
            ],
        )
        ok, violations = bench_guard.check_output_lengths(early_stop)
        self.assertFalse(ok)
        self.assertTrue(any("OUTPUT_LENGTH_MISMATCH" in v for v in violations), violations)

        exact_eos = _valid_online_receipt(
            ignore_eos=True,
            target_max_tokens=128,
            requests=[
                {"output_tokens": 128},
                {"output_tokens": 128},
                {"output_tokens": 10, "status": "failed"},
            ],
        )
        ok, violations = bench_guard.check_output_lengths(exact_eos)
        self.assertTrue(ok, violations)

        null_req_override_ok = _valid_online_receipt(
            ignore_eos=True,
            target_max_tokens=128,
            requests=[{"output_tokens": 128, "ignore_eos": None}],
        )
        ok, violations = bench_guard.check_output_lengths(null_req_override_ok)
        self.assertTrue(ok, violations)

        null_req_override_bad = _valid_online_receipt(
            ignore_eos=True,
            target_max_tokens=128,
            requests=[{"output_tokens": 64, "ignore_eos": None}],
        )
        ok, violations = bench_guard.check_output_lengths(null_req_override_bad)
        self.assertFalse(ok)
        self.assertTrue(any("OUTPUT_LENGTH_MISMATCH" in v for v in violations), violations)

        natural_ok = _valid_online_receipt(
            ignore_eos=False,
            requests=[
                {"output_tokens": 90, "reference_output_tokens": 100},
                {"output_tokens": 110, "reference_output_tokens": 100},
            ],
        )
        ok, violations = bench_guard.check_output_lengths(natural_ok)
        self.assertTrue(ok, violations)

        for bad_out in (89, 111):
            natural_bad = _valid_online_receipt(
                ignore_eos=False,
                requests=[{"output_tokens": bad_out, "reference_output_tokens": 100}],
            )
            ok, violations = bench_guard.check_output_lengths(natural_bad)
            self.assertFalse(ok)
            self.assertTrue(
                any("NATURAL_OUTPUT_LENGTH_OUT_OF_RANGE" in v for v in violations),
                violations,
            )

        for ignore_flag in (False, True):
            zero_completed = _valid_online_receipt(
                ignore_eos=ignore_flag,
                target_max_tokens=128 if ignore_flag else None,
                requests=[
                    {"output_tokens": 128, "status": "completed"},
                    {"output_tokens": 0, "status": "completed"},
                ],
            )
            ok, violations = bench_guard.check_output_lengths(zero_completed)
            self.assertFalse(ok, ignore_flag)
            self.assertTrue(any("ZERO_OUTPUT_TOKENS" in v for v in violations), violations)
            self.assertFalse(any("OUTPUT_LENGTH_MISMATCH" in v for v in violations), violations)

        zero_failed_only = _valid_online_receipt(
            ignore_eos=False,
            requests=[
                {"output_tokens": 1, "status": "completed"},
                {"output_tokens": 0, "status": "failed"},
            ],
        )
        ok, violations = bench_guard.check_output_lengths(zero_failed_only)
        self.assertTrue(ok, violations)

        missing_completed = _valid_online_receipt(
            ignore_eos=False,
            requests=[{"status": "completed"}],
        )
        ok, violations = bench_guard.check_output_lengths(missing_completed)
        self.assertFalse(ok)
        self.assertTrue(any("MISSING_OUTPUT_TOKENS" in v for v in violations), violations)

        zero_aggregate = {"ignore_eos": False, "total_output_tokens": 0}
        ok, violations = bench_guard.check_output_lengths(zero_aggregate)
        self.assertFalse(ok)
        self.assertTrue(any("ZERO_OUTPUT_TOKENS" in v for v in violations), violations)

        for conflicting_req in (
            {"output_tokens": 128, "completion_tokens": 0},
            {"output_tokens": 0, "completion_tokens": 128},
            {"output_tokens": 128, "completion_tokens": 64},
            {"output_tokens": 128, "retokenized_tokens": 0},
            {"output_tokens": 0, "retokenized_tokens": 128},
        ):
            with self.subTest(conflicting_req=conflicting_req):
                receipt = _valid_online_receipt(ignore_eos=False, requests=[conflicting_req])
                for checker in (
                    bench_guard.check_conservation,
                    bench_guard.check_token_counting,
                    bench_guard.check_output_lengths,
                ):
                    ok, violations = checker(receipt)
                    self.assertFalse(ok, (checker.__name__, conflicting_req))
                    self.assertTrue(any("CONFLICTING_OUTPUT_TOKENS" in v for v in violations), violations)

        consistent_req = _valid_online_receipt(
            ignore_eos=False,
            total_output_tokens=128,
            bench_wall_seconds=1.0,
            output_throughput_tok_s=128.0,
            requests=[{"output_tokens": 128, "completion_tokens": 128, "retokenized_tokens": 128}],
        )
        for checker in (
            bench_guard.check_conservation,
            bench_guard.check_token_counting,
            bench_guard.check_output_lengths,
        ):
            ok, violations = checker(consistent_req)
            self.assertTrue(ok, (checker.__name__, violations))

    def test_guardrail_6_prefix_cache_transparency(self) -> None:
        ok, violations = bench_guard.check_prefix_cache(
            {"prefix_cache_mode": "uncached", "cached_tokens": 0}
        )
        self.assertTrue(ok, violations)

        ok, violations = bench_guard.check_prefix_cache(
            {"prefix_cache_mode": "uncached", "cached_tokens": 512}
        )
        self.assertFalse(ok)
        self.assertTrue(any("UNCACHED_PREFIX_CACHE_HIT" in v for v in violations), violations)

        ok, violations = bench_guard.check_prefix_cache(
            {"prefix_cache_mode": "cached", "cached_tokens": 4096, "cache_hit_rate": 0.75}
        )
        self.assertTrue(ok, violations)

        for bad in (
            {"prefix_cache_mode": "cached", "cached_tokens": 4096},
            {"prefix_cache_mode": "cached", "cached_tokens": 4096, "cache_hit_rate": 1.2},
            {"prefix_cache_mode": "cached", "cached_tokens": 4096, "cache_hit_rate": math.nan},
        ):
            ok, _ = bench_guard.check_prefix_cache(bad)
            self.assertFalse(ok, bad)

    def test_guardrail_7_environment_memory_swap_and_rounds(self) -> None:
        ok, violations = bench_guard.check_environment_guard(
            {"peak_phys_footprint_gib": 180.0, "swap_delta_mib": 0.0, "rounds": 3, "aggregation": "mean"}
        )
        self.assertTrue(ok, violations)

        ok, violations = bench_guard.check_environment_guard(
            {"physical_peak_bytes": 128 << 30, "swap_increase_bytes": 0}
        )
        self.assertTrue(ok, violations)

        ok, violations = bench_guard.check_environment_guard(
            {"peak_phys_footprint_gib": 219.0, "swap_delta_mib": 1.5}
        )
        self.assertFalse(ok)
        self.assertEqual(len(violations), 2)

        for bad_agg in ("best_of_n", "min_only"):
            ok, violations = bench_guard.check_environment_guard(
                {"peak_phys_footprint_gib": 100.0, "swap_delta_mib": 0.0, "rounds": 3, "aggregation": bad_agg}
            )
            self.assertFalse(ok)
            self.assertTrue(any("CHERRY_PICK_AGGREGATION" in v for v in violations), violations)

        ok, violations = bench_guard.check_environment_guard(
            {"peak_phys_footprint_gib": 100.0, "swap_delta_mib": 0.0, "rounds": 1}
        )
        self.assertFalse(ok)
        self.assertTrue(any("CHERRY_PICK_SINGLE_RUN" in v for v in violations), violations)

        for clean_metal in (False, 0, [], ()):
            ok, violations = bench_guard.check_environment_guard(
                {"peak_phys_footprint_gib": 100.0, "swap_delta_mib": 0.0, "other_metal_processes": clean_metal}
            )
            self.assertTrue(ok, (clean_metal, violations))

        for bad_metal in (True, 1, ["srv"], math.nan, math.inf, -1, 0.0, "oMLX", "", {"pid": 1}):
            ok, violations = bench_guard.check_environment_guard(
                {"peak_phys_footprint_gib": 100.0, "swap_delta_mib": 0.0, "other_metal_processes": bad_metal}
            )
            self.assertFalse(ok, bad_metal)
            self.assertTrue(
                any(
                    "DIRTY_METAL_ENVIRONMENT" in v or "INVALID_OTHER_METAL_PROCESSES" in v
                    for v in violations
                ),
                violations,
            )

    def test_guardrail_8_track_isolation_and_comparable_series(self) -> None:
        ok, violations = bench_guard.check_track_isolation(
            {"track": "online_serving", "scheduler_mode": "interleaved_chunked"}
        )
        self.assertTrue(ok, violations)

        ok, violations = bench_guard.check_track_isolation(
            {"track": "unknown", "scheduler_mode": "bad"}
        )
        self.assertFalse(ok)
        self.assertEqual(len(violations), 2)

        bench_guard.assert_comparable_series(
            [
                {"engine": "a", "track": "online_serving"},
                {"engine": "b", "track": "online_serving"},
            ]
        )
        with self.assertRaises(ValueError):
            bench_guard.assert_comparable_series(
                [
                    {"engine": "a", "track": "offline_microbench"},
                    {"engine": "b", "track": "online_serving"},
                ]
            )
        with self.assertRaises(ValueError):
            bench_guard.assert_comparable_series([{"engine": "a"}])

    def test_cli_validate_command_reports_pass_and_violations(self) -> None:
        script = str(Path(bench_guard.__file__).resolve())
        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "good.json"
            bad_path = Path(tmp) / "bad.json"
            good_path.write_text(
                json.dumps(_valid_online_receipt(itl_p99_s=0.09, tpot_p50_s=0.03)),
                encoding="utf-8",
            )
            bad_path.write_text(
                json.dumps(_valid_online_receipt(concurrency=4, num_prompts=4, swap_delta_mib=4.0)),
                encoding="utf-8",
            )

            res_ok = subprocess.run(
                [sys.executable, script, "validate", str(good_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            self.assertIn("OK:", res_ok.stdout)
            self.assertIn("itl_p99/tpot_p50=3.000", res_ok.stdout)

            res_bad = subprocess.run(
                [sys.executable, script, "validate", "--json", str(bad_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_bad.returncode, 1, res_bad.stdout + res_bad.stderr)
            payload = json.loads(res_bad.stdout)
            self.assertFalse(payload["ok"])
            self.assertTrue(any("SHALLOW_WAVE_DEPTH" in v for v in payload["violations"]))
            self.assertTrue(any("swap delta" in v for v in payload["violations"]))

            res_missing = subprocess.run(
                [sys.executable, script, "validate", str(Path(tmp) / "missing.json")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_missing.returncode, 2)

    def test_external_draft_sdpa_requires_isolated_qwen27_plan(self) -> None:
        plan = 0x200000
        draft = {
            "enabled": True,
            "kind": "dflash2",
            "architecture": "DFlash2DraftModel",
            "repo_or_path": "example/qwen27-dflash",
            "safetensors_sha256": "a" * 64,
            "license_spdx": "MIT",
            "disk_bytes": 20,
            "resident_quant": "oq4_g64_bf16_codebooks",
            "resident_bytes": 10,
            "block_size": 8,
            "verify_steps": 2,
            "committed_tokens": 5,
            "lossless_mode": "lossy_plan_verify",
            "verify_plan": "0x200000 (C_VERIFY_NAX_SDPA)",
            "verify_plan_bits": plan,
        }
        receipt = {
            "model": "example/Qwen3.8-27B",
            "precision": "auto",
            "external_draft": draft,
            "requests": [{"plan": plan}, {"plan_bits": plan}],
        }
        ok, violations = bench_guard.check_external_draft(receipt)
        self.assertTrue(ok, violations)

        for qmv_plan, name in ((0x100000, "C_VERIFY_NAX_QMV"),
                               (0x300000, "C_VERIFY_NAX_QMV|C_VERIFY_NAX_SDPA")):
            variant = receipt | {
                "external_draft": dict(draft, verify_plan=f"{qmv_plan:#x} ({name})", verify_plan_bits=qmv_plan),
                "requests": [{"verify_plan_bits": qmv_plan}, {"verify_plan_bits": 0}],
                "max_active_sessions": 1,
                "nax_verify_qmv_calls_by_width": [0] * 8 + [4],
                "nax_verify_qmv_calls_8": 4,
                "nax_verify_sdpa_calls_by_width": [0] * 8 + [3] + [0] * 24,
            }
            ok, violations = bench_guard.check_external_draft(variant)
            self.assertTrue(ok, violations)
            for bad in ({"model": "example/Qwen4-27B"}, {"requests": [{"plan_bits": plan}]},
                        {"requests": [{"verify_plan_bits": 0}]}, {"max_active_sessions": 2}, {"streams": 2},
                        {"external_draft": dict(variant["external_draft"], verify_plan_bits=None)},
                        {"external_draft": dict(variant["external_draft"], block_size=4)},
                        {"external_draft": dict(variant["external_draft"], resident_quant="oq8_g64_bf16_codebooks")},
                        {"nax_verify_qmv_calls_by_width": [0] * 9}, {"nax_verify_qmv_calls_8": 5}):
                ok, violations = bench_guard.check_external_draft(variant | bad)
                self.assertFalse(ok, violations)
            if qmv_plan == 0x300000:
                ok, violations = bench_guard.check_external_draft(variant | {
                    "nax_verify_sdpa_calls_by_width": [0] * 33,
                })
                self.assertFalse(ok, violations)
                ok, violations = bench_guard.check_external_draft(variant | {
                    "requests": [{"verify_plan_bits": qmv_plan}, {"verify_plan_bits": plan, "plan": plan}],
                })
                self.assertTrue(ok, violations)
                for bad_requests in (
                    [{"verify_plan_bits": 0x100000}, {"verify_plan_bits": 0x200000}],
                    [{"verify_plan_bits": qmv_plan}, {"plan": 0x80}],
                ):
                    ok, violations = bench_guard.check_external_draft(variant | {"requests": bad_requests})
                    self.assertFalse(ok)
                    self.assertTrue(any(v.startswith("EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH:")
                                        for v in violations), violations)
                for committed in (16, 17):
                    expanded = dict(variant["external_draft"], block_size=16, committed_tokens=committed)
                    ok, violations = bench_guard.check_external_draft(variant | {"external_draft": expanded})
                    self.assertEqual(ok, committed == 16, violations)
                    if not ok:
                        self.assertTrue(any(v.startswith("INVALID_EXTERNAL_DRAFT_CONSERVATION:")
                                            for v in violations), violations)
        short_only = receipt | {
            "requests": [{"verify_plan_bits": plan, "plan": plan, "final_plan_bits": 0x300000}],
        }
        ok, violations = bench_guard.check_external_draft(short_only)
        self.assertTrue(ok, violations)

        combined = dict(draft, verify_plan="0x200080 (C_QWEN_DFLASH_QMM|C_VERIFY_NAX_SDPA)",
                        verify_plan_bits=0x200080)
        for override, code in (
            (dict(external_draft=combined), "MISSING_EXTERNAL_DRAFT_VERIFY_PLAN"),
            (dict(external_draft=dict(draft, verify_plan_bits=0x80)), "EXTERNAL_DRAFT_VERIFY_PLAN_MISMATCH"),
            (dict(model="example/Qwen3.8-9B"), "INCOMPATIBLE_EXTERNAL_DRAFT_MODEL"),
            (dict(target_repo="example/Gemma-27B"), "INCOMPATIBLE_EXTERNAL_DRAFT_MODEL"),
            (dict(model_id="example/Qwen4-27B"), "INCOMPATIBLE_EXTERNAL_DRAFT_MODEL"),
            (dict(precision="exact"), "LOSSY_EXTERNAL_DRAFT_ON_EXACT_TRACK"),
            (dict(requests=[{"plan": 0x200080}]), "EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH"),
            (dict(requests=[{"plan": plan, "plan_bits": 0x80}]), "EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH"),
            (dict(requests=[{"plan_bits": "0x200000"}]), "EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH"),
        ):
            with self.subTest(override=override):
                ok, violations = bench_guard.check_external_draft(receipt | override)
                self.assertFalse(ok)
                self.assertTrue(any(v.startswith(code + ":") for v in violations), violations)

    def test_guardrail_9_external_draft_license_and_lossless_hash_gate(self) -> None:
        base_ext = {
            "enabled": True,
            "architecture": "DFlash2DraftModel",
            "repo_or_path": "example/Qwen3.8-27B-DFlash2",
            "safetensors_sha256": "a" * 64,
            "license_spdx": "Apache-2.0",
            "disk_bytes": 3848817896,
            "resident_quant": "oq4_g64_bf16_codebooks",
            "resident_bytes": 1307516928,
            "block_size": 8,
            "verify_steps": 1024,
            "committed_tokens": 4918,
            "mean_acceptance_length": 4.8027,
            "lossless_mode": "greedy_0ulp_certified",
            "output_hash_version": 2,
            "output_tokens_sha256": "b" * 64,
            "baseline_output_tokens_sha256": "b" * 64,
        }
        good = _valid_offline_receipt(external_draft=base_ext)
        ok, violations = bench_guard.validate_benchmark_receipt(good)
        self.assertTrue(ok, violations)

        for version in (1, 0, "bad", True, 2.0):
            with self.subTest(output_hash_version=version):
                ok, violations = bench_guard.check_external_draft(
                    {"external_draft": dict(base_ext, output_hash_version=version)}
                )
                self.assertFalse(ok)
                self.assertTrue(any(v.startswith("INVALID_EXTERNAL_DRAFT_OUTPUT_HASH_VERSION:") for v in violations))

        legacy = base_ext.copy()
        del legacy["output_hash_version"]
        receipt = _valid_offline_receipt(external_draft=legacy)
        ok, violations = bench_guard.check_external_draft(receipt)
        self.assertFalse(ok)
        self.assertTrue(any(v.startswith("INVALID_EXTERNAL_DRAFT_OUTPUT_HASH_VERSION:") for v in violations))
        receipt["requests"][1]["warmup"] = True
        ok, violations = bench_guard.check_external_draft(receipt)
        self.assertTrue(ok, violations)

        mit_ext = dict(base_ext, license_spdx="MIT")
        ok, violations = bench_guard.check_external_draft(
            {"external_draft": mit_ext}
        )
        self.assertTrue(ok, violations)

        # Disabled external draft passes regardless of missing fields.
        ok, violations = bench_guard.validate_benchmark_receipt(
            _valid_offline_receipt(external_draft={"enabled": False})
        )
        self.assertTrue(ok, violations)

        for bad_lic in ("cc-by-nc-nd-4.0", "CC-BY-NC-4.0", "GPL-3.0", "AGPL-3.0-only", "", None):
            bad_ext = dict(base_ext, license_spdx=bad_lic)
            ok, violations = bench_guard.check_external_draft({"external_draft": bad_ext})
            self.assertFalse(ok, bad_lic)
            self.assertTrue(any("DISALLOWED_EXTERNAL_DRAFT_LICENSE" in v for v in violations), violations)

        bad_sha = dict(base_ext, safetensors_sha256="not-a-sha256")
        ok, violations = bench_guard.check_external_draft({"external_draft": bad_sha})
        self.assertFalse(ok)
        self.assertTrue(any("INVALID_EXTERNAL_DRAFT_SHA256" in v for v in violations), violations)

        for key, bad_val, code in (
            ("resident_bytes", 0, "INVALID_EXTERNAL_DRAFT_RESIDENT_BYTES"),
            ("block_size", 1, "INVALID_EXTERNAL_DRAFT_BLOCK_SIZE"),
            ("verify_steps", 0, "INVALID_EXTERNAL_DRAFT_VERIFY_STEPS"),
            ("committed_tokens", 0, "INVALID_EXTERNAL_DRAFT_COMMITTED_TOKENS"),
        ):
            bad_num = dict(base_ext)
            bad_num[key] = bad_val
            ok, violations = bench_guard.check_external_draft({"external_draft": bad_num})
            self.assertFalse(ok, key)
            self.assertTrue(any(code in v for v in violations), violations)

        missing_base = dict(base_ext)
        del missing_base["baseline_output_tokens_sha256"]
        ok, violations = bench_guard.validate_benchmark_receipt(
            _valid_offline_receipt(external_draft=missing_base)
        )
        self.assertFalse(ok)
        self.assertTrue(any("MISSING_EXTERNAL_DRAFT_BASELINE_HASH" in v for v in violations), violations)

        mismatch = dict(base_ext, baseline_output_tokens_sha256="c" * 64)
        ok, violations = bench_guard.validate_benchmark_receipt(
            _valid_offline_receipt(external_draft=mismatch)
        )
        self.assertFalse(ok)
        self.assertTrue(any("EXTERNAL_DRAFT_HASH_MISMATCH" in v for v in violations), violations)

        # Case-insensitive 64-hex hash parity and stochastic_unbiased_certified pass.
        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, output_tokens_sha256="B" * 64)}
        )
        self.assertTrue(ok, violations)
        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, lossless_mode="stochastic_unbiased_certified")}
        )
        self.assertTrue(ok, violations)

        lossy = dict(missing_base, lossless_mode="lossy_plan_verify", verify_plan="0x80 (C_QWEN_DFLASH_QMM)")
        ok, violations = bench_guard.validate_benchmark_receipt(
            _valid_offline_receipt(external_draft=lossy, precision="auto")
        )
        self.assertTrue(ok, violations)
        for good_plan in (
            "0x80 (C_QWEN_DFLASH_QMM)",
            "C_QWEN_DFLASH_QMM",
            "0x80",
            "Plan(0x80:C_QWEN_DFLASH_QMM)",
        ):
            with self.subTest(good_verify_plan=good_plan):
                ok, violations = bench_guard.check_external_draft(
                    {"external_draft": dict(lossy, verify_plan=good_plan)}
                )
                self.assertTrue(ok, violations)

        for bad_plan in (
            None, 0x80, "", "   ", "exact", "Plan::EXACT", "0x000 (EXACT)", "0",
            "Plan(0x0)", "Plan(0x0:EXACT)", "0x80 (EXACT)", "0x80 (0x0)", "Plan(0x00_00)",
            "0x_", "Plan(0x_)", "0x_ (EXACT)", "0x80 (C_QWEN_DFLASH_QMM|C_QWEN_DFLASH_QMM)",
            "unknown", "N/A", "0x80 (UNKNOWN_PLAN)", "0x80 (C_BAILING_PREFILL)",
            "0x1", "0x200", "0x20 (C_BAILING_PREFILL)", "0xa0 (C_BAILING_PREFILL|C_QWEN_DFLASH_QMM)",
        ):
            with self.subTest(verify_plan=bad_plan):
                ok, violations = bench_guard.check_external_draft(
                    {"external_draft": dict(lossy, verify_plan=bad_plan)}
                )
                self.assertFalse(ok)
                self.assertTrue(any("MISSING_EXTERNAL_DRAFT_VERIFY_PLAN" in v for v in violations), violations)

        # Validate kind whitelist, optional verify_plan_bits, and model/request plan consistency.
        ok, violations = bench_guard.validate_benchmark_receipt(
            _valid_offline_receipt(
                model="mlx-community/Qwen3.8-27B-4bit",
                external_draft=dict(lossy, kind="dflash2", verify_plan_bits=0x80),
                requests=[
                    {
                        "input_tokens": 8192,
                        "output_tokens": 128,
                        "first_token_s": 2.0,
                        "last_token_s": 4.0,
                        "plan": 0x80,
                    },
                    {
                        "input_tokens": 8192,
                        "output_tokens": 128,
                        "first_token_s": 2.5,
                        "last_token_s": 4.5,
                        "plan_bits": 0x80,
                    },
                ],
            )
        )
        self.assertTrue(ok, violations)

        for bad_kind in ("other_draft", "", 123):
            ok, violations = bench_guard.check_external_draft(
                {"external_draft": dict(base_ext, kind=bad_kind)}
            )
            self.assertFalse(ok, bad_kind)
            self.assertTrue(any("INVALID_EXTERNAL_DRAFT_KIND" in v for v in violations), violations)

        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, architecture="Eagle-2")}
        )
        self.assertFalse(ok)
        self.assertTrue(any("INVALID_EXTERNAL_DRAFT_KIND" in v for v in violations), violations)

        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(lossy, verify_plan_bits=0x1)}
        )
        self.assertFalse(ok)
        self.assertTrue(any("EXTERNAL_DRAFT_VERIFY_PLAN_MISMATCH" in v for v in violations), violations)

        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, verify_plan_bits=0x80)}
        )
        self.assertFalse(ok)
        self.assertTrue(any("LOSSY_EXTERNAL_DRAFT_VERIFY_PLAN_ON_CERTIFIED_MODE" in v for v in violations), violations)

        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, verify_plan_bits=0)}
        )
        self.assertTrue(ok, violations)

        for non_qwen27 in ("zai-org/GLM-5.3", "Qwen4-MoE-35B", "inclusionAI/Ling-3.2", "deepseek-v4"):
            ok, violations = bench_guard.check_external_draft(
                {"model": non_qwen27, "external_draft": lossy}
            )
            self.assertFalse(ok, non_qwen27)
            self.assertTrue(any("INCOMPATIBLE_EXTERNAL_DRAFT_MODEL" in v for v in violations), violations)

        bad_req_receipt = _valid_offline_receipt(
            model="sampling-qwen27",
            external_draft=lossy,
            requests=[
                {"input_tokens": 8192, "output_tokens": 128, "first_token_s": 2.0, "last_token_s": 4.0, "plan": 0},
                {"input_tokens": 8192, "output_tokens": 128, "first_token_s": 2.5, "last_token_s": 4.5, "plan": 0x80},
            ],
        )
        ok, violations = bench_guard.check_external_draft(bad_req_receipt)
        self.assertFalse(ok)
        self.assertTrue(any("EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH" in v for v in violations), violations)
        for precision in (
            {"precision": "exact"},
            {"precision_mode": " EXACT "},
            {"precision": {"default": "exact", "certification_version": 2}},
            {"precision_mode": {"default": "auto", "mode": " Exact "}},
        ):
            with self.subTest(precision=precision):
                ok, violations = bench_guard.validate_benchmark_receipt(
                    _valid_offline_receipt(external_draft=lossy, **precision)
                )
                self.assertFalse(ok)
                self.assertTrue(any("LOSSY_EXTERNAL_DRAFT_ON_EXACT_TRACK" in v for v in violations), violations)

        for mode in ("greedy_0ulp_certified", "stochastic_unbiased_certified"):
            for plan in ("0x80 (C_QWEN_DFLASH_QMM)", "0x80 (EXACT)", 0x80):
                with self.subTest(certified_mode=mode, verify_plan=plan):
                    ok, violations = bench_guard.check_external_draft(
                        {"external_draft": dict(base_ext, lossless_mode=mode, verify_plan=plan)}
                    )
                    self.assertFalse(ok)
                    self.assertTrue(any("LOSSY_EXTERNAL_DRAFT_VERIFY_PLAN_ON_CERTIFIED_MODE" in v for v in violations))
            ok, violations = bench_guard.check_external_draft(
                {"external_draft": dict(base_ext, lossless_mode=mode, verify_plan="Plan(0x0:EXACT)")}
            )
            self.assertTrue(ok, violations)

        # Strict bool check for enabled (missing/None/int/str rejected).
        for bad_enabled_obj in ({}, {"enabled": None}, {"enabled": 1}, {"enabled": "true"}):
            ok, violations = bench_guard.check_external_draft({"external_draft": bad_enabled_obj})
            self.assertFalse(ok, bad_enabled_obj)
            self.assertTrue(any("INVALID_EXTERNAL_DRAFT_ENABLED" in v for v in violations), violations)

        # Unknown or missing lossless_mode rejected.
        for bad_mode in (None, "", "lossy", "unverified"):
            ok, violations = bench_guard.check_external_draft(
                {"external_draft": dict(base_ext, lossless_mode=bad_mode)}
            )
            self.assertFalse(ok, bad_mode)
            self.assertTrue(any("INVALID_EXTERNAL_DRAFT_LOSSLESS_MODE" in v for v in violations), violations)

        # Non-hex output_tokens_sha256 / baseline_output_tokens_sha256 rejected under greedy_0ulp_certified.
        ok, violations = bench_guard.check_external_draft(
            {"external_draft": dict(base_ext, output_tokens_sha256="not-hex", baseline_output_tokens_sha256="not-hex")}
        )
        self.assertFalse(ok)
        self.assertTrue(any("INVALID_EXTERNAL_DRAFT_OUTPUT_HASH" in v for v in violations), violations)
        self.assertTrue(any("INVALID_EXTERNAL_DRAFT_BASELINE_HASH" in v for v in violations), violations)

        # Missing disk_bytes / empty provenance strings / conservation / mean_acceptance_length bounds.
        for bad_key, bad_val, code in (
            ("disk_bytes", 0, "INVALID_EXTERNAL_DRAFT_DISK_BYTES"),
            ("architecture", " ", "INVALID_EXTERNAL_DRAFT_ARCHITECTURE"),
            ("repo_or_path", "", "INVALID_EXTERNAL_DRAFT_REPO_OR_PATH"),
            ("resident_quant", None, "INVALID_EXTERNAL_DRAFT_RESIDENT_QUANT"),
            ("committed_tokens", 100, "INVALID_EXTERNAL_DRAFT_CONSERVATION"),
            ("committed_tokens", 9000, "INVALID_EXTERNAL_DRAFT_CONSERVATION"),
            ("mean_acceptance_length", 7.5, "INVALID_EXTERNAL_DRAFT_MEAN_ACCEPTANCE"),
            ("mean_acceptance_length", float("nan"), "INVALID_EXTERNAL_DRAFT_MEAN_ACCEPTANCE"),
        ):
            ok, violations = bench_guard.check_external_draft(
                {"external_draft": dict(base_ext, **{bad_key: bad_val})}
            )
            self.assertFalse(ok, (bad_key, bad_val))
            self.assertTrue(any(code in v for v in violations), violations)

    def test_dflash_rot4_kv_stacked_plan_exempts_bf16_sdpa_and_checks_request_plan(self) -> None:
        stacked_rot4 = 0x30_0100
        receipt = {
            "max_active_sessions": 1,
            "nax_verify_qmv_calls_by_width": [0, 0, 0, 0, 0, 0, 0, 0, 12],
            "nax_verify_qmv_calls_8": 12,
            "nax_verify_sdpa_calls_by_width": [0] * 33,
        }
        ext = {"resident_quant": "oq4_g64_bf16_codebooks", "block_size": 8}
        self.assertEqual(bench_guard._dflash_qmv_evidence(receipt, ext, stacked_rot4), [])
        self.assertTrue(
            any(
                "MISSING_EXTERNAL_DRAFT_NAX_SDPA" in v
                for v in bench_guard._dflash_qmv_evidence(receipt, ext, 0x30_0000)
            )
        )
        self.assertEqual(
            bench_guard._dflash_request_plan_violations(
                [{"verify_plan_bits": stacked_rot4, "plan_bits": stacked_rot4}],
                stacked_rot4,
            ),
            [],
        )
        split_violations = bench_guard._dflash_request_plan_violations(
            [
                {"verify_plan_bits": 0x10_0100, "plan_bits": 0x10_0100},
                {"verify_plan_bits": 0x20_0100, "plan_bits": 0x20_0100},
            ],
            stacked_rot4,
        )
        self.assertTrue(
            any("full stacked plan 0x300100" in v for v in split_violations),
            split_violations,
        )


if __name__ == "__main__":
    unittest.main()
