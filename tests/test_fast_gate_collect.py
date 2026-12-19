#!/usr/bin/env python3
"""Exercise receipt collection and the evaluator at their CLI boundaries."""

import copy
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools import fast_gate as gate
from tools import fast_gate_collect as collector

ROOT = Path(__file__).resolve().parents[1]


class FastGateCollectTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.suite = self.root / "suite.json"
        self.output = self.root / "receipt.jsonl"
        self.manifest = {
            "quant_ladder": ["q8", "q6", "q5", "q4"],
            "cells": {neighbor: {
                "comparison_case_ids": [f"answer-{n}" for n in range(gate.MIN_P99_N)],
                "replay_case_ids": ["tools"],
            } for neighbor in gate.NEIGHBORS},
            "fixture": {"expected_answer": "example"},
        }
        self.write_suite()
        self.args = ["--suite", str(self.suite), "--model-id", "test-model", "--quant", "q6",
                     "--candidate-plan", "C_TEST", "--width", "32", "--context-bucket", "2",
                     "--commit", "a" * 40, "--seed", "11", "--seed", "23",
                     "--model", "better model", "--lower-model", "lower model"]

    def write_suite(self):
        self.suite.write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8")

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", "tools/fast_gate_collect.py", *args],
                              cwd=ROOT, text=True, capture_output=True)

    def evaluate(self):
        result = subprocess.run([sys.executable, "-B", "tools/fast_gate.py", "evaluate", "--suite",
                                 str(self.suite), "--records", str(self.output)], cwd=ROOT,
                                text=True, capture_output=True)
        return result.returncode, json.loads(result.stdout)

    def executable(self, name, script):
        path = self.root / name
        path.write_text(f"#!{sys.executable}\n" + script, encoding="utf-8")
        path.chmod(0o700)
        return str(path)

    def test_dry_run_validates_scope_and_displays_paired_commands_without_running_binaries(self):
        run = self.cli("--dry-run", *self.args, "--vf-bin", "/missing vf", "--gate-bin", "/missing gate",
                       "--draft-model", "draft model", "--draft-quant", "q8", "--out", str(self.output))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertFalse(self.output.exists())
        plan = json.loads(run.stdout)
        matrix = plan["matrix"]
        self.assertEqual(plan["gate_command"], ["/missing gate", collector.PROBE_FLAG])
        self.assertEqual(matrix["scope"]["suite_sha256"], hashlib.sha256(self.suite.read_bytes()).hexdigest())
        self.assertEqual(matrix["scope"]["lower_quant"], "q5")
        self.assertTrue(matrix["scope"]["external_draft"])
        self.assertEqual(matrix["scope"]["sampling_seeds"], [11, 23])
        self.assertEqual(matrix["arms"]["one_ulp"]["logit_perturbation_ulp"], 1)
        self.assertEqual(plan["case_counts"], {"comparison": 5 * gate.MIN_P99_N, "replay": 5})
        self.assertEqual(plan["arm_runs"], 4 * sum(plan["case_counts"].values()))
        for name, arm in matrix["arms"].items():
            with self.subTest(arm=name):
                model = "lower model" if name == "lower_quant" else "better model"
                precision = "fast" if name == "candidate" else "exact"
                self.assertEqual(arm["argv"], ["/missing vf", "--model", model, "--precision", precision,
                                               "--requests", "-", "--streams", "32", "--draft-model",
                                               "draft model", "--draft-quant", "q8"])
                self.assertEqual(arm["environment"], {collector.CANDIDATE_ENV:
                                 "C_TEST" if name == "candidate" else None})
        self.assertTrue(all(cell["neighbor_lanes"] == 31 and cell["replay_rounds"] == 20
                            for cell in matrix["cells"]))

    def test_dry_run_accepts_singleton_trellis_plans_and_rejects_wide_plans_at_width_one(self):
        for plan, normalized in (
            ("0x0c000000", "0xc000000"),
            ("C_DS41_TRELLIS_NAX", "C_DS41_TRELLIS_NAX"),
        ):
            with self.subTest(singleton_plan=plan):
                run = self.cli("--dry-run", *self.args, "--candidate-plan", plan, "--width", "1")
                self.assertEqual(run.returncode, 0, run.stderr)
                matrix = json.loads(run.stdout)["matrix"]
                self.assertTrue(matrix["eligible"])
                self.assertEqual(matrix["scope"]["exact_W"], 1)
                self.assertEqual(matrix["scope"]["candidate_plan"], normalized)
                self.assertTrue(all(cell["neighbor_lanes"] == 0 for cell in matrix["cells"]))
                self.assertEqual(matrix["arms"]["candidate"]["argv"][-2:], ["--streams", "1"])
                self.assertEqual(matrix["arms"]["candidate"]["environment"],
                                 {collector.CANDIDATE_ENV: normalized})
        for plan in ("C_DS41_TRELLIS_PREFILL", "C_DS41_PREFILL"):
            with self.subTest(prefill_only=plan):
                run = self.cli("--dry-run", *self.args, "--candidate-plan", plan, "--width", "1")
                self.assertEqual(run.returncode, 2)
                self.assertIn("prefill-only DeepSeek plan", run.stderr)
        for plan in ("C_DS41_VERIFY_NAX", "0x0e000000"):
            with self.subTest(wide_plan=plan):
                run = self.cli("--dry-run", *self.args, "--candidate-plan", plan, "--width", "1")
                self.assertEqual(run.returncode, 2)
                self.assertIn("W = 1 uses exact precision", run.stderr)
                run_w2 = self.cli("--dry-run", *self.args, "--candidate-plan", plan, "--width", "2")
                self.assertEqual(run_w2.returncode, 2)
                self.assertIn("C_DS41_VERIFY_NAX requires exact_W >= 16", run_w2.stderr)
                run_w16 = self.cli("--dry-run", *self.args, "--candidate-plan", plan, "--width", "16")
                self.assertEqual(run_w16.returncode, 0, run_w16.stderr)
                matrix_w16 = json.loads(run_w16.stdout)["matrix"]
                self.assertTrue(matrix_w16["eligible"])
                self.assertTrue(all(cell["neighbor_lanes"] == 15 for cell in matrix_w16["cells"]))

    def test_dry_run_rejects_invalid_manifest_and_scope(self):
        checkpoint = self.root / "model"
        checkpoint.mkdir()
        alias = self.root / "model-link"
        alias.symlink_to(checkpoint)
        for setting, reason in ((["--width", "1"], "W = 1 uses exact precision"),
                                (["--width", "33"], "--width must be at most 32"),
                                (["--lower-model", "better model"], "--lower-model must point to a different checkpoint"),
                                (["--model", str(checkpoint), "--lower-model", str(alias)],
                                 "--lower-model must point to a different checkpoint"),
                                (["--quant", "q4"], "contain a level below quant")):
            with self.subTest(setting=setting):
                run = self.cli("--dry-run", *self.args, *setting)
                self.assertEqual(run.returncode, 2)
                self.assertIn(reason, run.stderr)
        self.manifest["cells"].pop("tool_call")
        self.write_suite()
        run = self.cli("--dry-run", *self.args)
        self.assertEqual(run.returncode, 2)
        self.assertIn("all five neighbor classes", run.stderr)

    def test_dry_run_rejects_empty_paths_and_requires_a_draft_for_draft_quant(self):
        for option in ("--suite", "--model", "--lower-model", "--draft-model", "--gate-bin", "--vf-bin", "--out"):
            with self.subTest(option=option):
                run = self.cli("--dry-run", *self.args, option, "")
                self.assertEqual(run.returncode, 2)
                self.assertIn(option + " must not be empty", run.stderr)
        run = self.cli("--dry-run", *self.args, "--draft-quant", "q4")
        self.assertEqual(run.returncode, 2)
        self.assertIn("--draft-quant requires --draft-model", run.stderr)
        run = self.cli("--dry-run", *self.args, "--draft-model", "draft")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["matrix"]["arms"]["exact"]["argv"][-2:], ["--draft-quant", "q4"])

    def test_self_test_certifies_and_refuses_mock_receipts(self):
        run = self.cli("--self-test")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ["gate_pass=True (CERTIFIED)",
                                                   "gate_pass=False (NOT_CERTIFIED)"])

    def test_subprocess_collection_preserves_route_evidence_and_evaluator_vetoes(self):
        overrides = {
            "MLX_ENABLE_TF32": "1",
            "VESPERFORGE_DSV41_STOCK_INDEXER": "1",
            "METAL_FAST_GATE_TEST": "1",
            "MTL_FAST_GATE_TEST": "1",
        }
        vf = self.executable("vf mock", f'''import json, os, sys
assert all(key not in os.environ for key in {tuple(overrides)!r})
print(json.dumps([sys.argv[1:], os.environ.get({collector.CANDIDATE_ENV!r})]))
''')
        probe = self.executable("gate mock", f'''import hashlib, json, os, subprocess, sys
sys.path.insert(0, {str(ROOT)!r})
from tools import fast_gate_collect as collector
assert sys.argv[1:] == [collector.PROBE_FLAG]
assert collector.CANDIDATE_ENV not in os.environ
assert all(key not in os.environ for key in {tuple(overrides)!r})
request = json.load(sys.stdin)
matrix = request["matrix"]
assert hashlib.sha256(request["suite_json"].encode()).hexdigest() == matrix["scope"]["suite_sha256"]
assert json.loads(request["suite_json"])["fixture"]["expected_answer"] == "example"
for name, arm in matrix["arms"].items():
    env = os.environ.copy()
    if name == "candidate":
        env.update(arm["environment"])
    argv, candidate = json.loads(subprocess.check_output(arm["argv"], env=env, text=True))
    assert candidate == ("C_TEST" if name == "candidate" else None)
    assert argv[1] == ("lower model" if name == "lower_quant" else "better model")
for row in collector.mock_rows(matrix):
    print(json.dumps(row))
''')
        with patch.dict(os.environ, {collector.CANDIDATE_ENV: "STALE", **overrides}):
            run = self.cli(*self.args, "--vf-bin", vf, "--gate-bin", probe, "--out", str(self.output))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, "")
        raw = self.output.read_bytes()
        scope, rows = gate.read_receipt(raw)
        self.assertEqual(len(rows), 5 * (gate.MIN_P99_N + 1))
        status, verdict = self.evaluate()
        self.assertEqual(status, 0, verdict["issues"])
        self.assertEqual(verdict["verdict"], "CERTIFIED")
        self.assertEqual(verdict["records_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(verdict["exact_W"], 32)
        for fault, issue in (("missing", "missing 1, first 'answer-0'"),
                             ("width", "observed width differs"), ("fallback", "stock fallback observed")):
            with self.subTest(fault=fault):
                modified = copy.deepcopy(rows)
                if fault == "missing":
                    self.assertEqual(modified.pop(0)["case_id"], "answer-0")
                else:
                    arm = modified[0]["arms"]["candidate"]
                    arm.update({"observed_W": 16} if fault == "width" else {"stock_fallback": True})
                if fault == "missing":
                    self.output.write_text("\n".join(map(json.dumps, [{"scope": scope}, *modified])) + "\n",
                                           encoding="utf-8")
                else:
                    matrix = json.loads(self.cli("--dry-run", *self.args).stdout)["matrix"]
                    collector.write_receipt(self.output, collector.collect(matrix, modified))
                status, verdict = self.evaluate()
                self.assertEqual(status, 1)
                self.assertEqual(verdict["verdict"], "NOT_CERTIFIED")
                self.assertTrue(any(issue in error for error in verdict["issues"]), verdict["issues"])

    def test_probe_rejects_missing_duplicate_and_invalid_cases(self):
        matrix = json.loads(self.cli("--dry-run", *self.args).stdout)["matrix"]
        rows = list(collector.mock_rows(matrix))
        with self.assertRaisesRegex(ValueError, "omitted 1 cases"):
            collector.collect(matrix, rows[1:])
        with self.assertRaisesRegex(ValueError, "unexpected or duplicate case"):
            collector.collect(matrix, [rows[0], *rows])
        del rows[0]["arms"]["one_ulp"]["ulp_perturbations"]
        with self.assertRaisesRegex(ValueError, "one_ulp.ulp_perturbations"):
            collector.collect(matrix, rows)

    def test_legacy_or_incomplete_probe_leaves_existing_receipt_intact(self):
        self.output.write_bytes(b"old receipt\n")
        for name, script, reason in (
            ("old", f"import sys\nsys.exit('unknown option {collector.PROBE_FLAG}')\n", "lacks --fast-gate-v1"),
            ("partial", "pass\n", "probe omitted"),
        ):
            with self.subTest(name=name):
                probe = self.executable(name, script)
                run = self.cli(*self.args, "--gate-bin", probe, "--out", str(self.output))
                self.assertEqual(run.returncode, 2)
                self.assertIn(reason, run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertEqual(self.output.read_bytes(), b"old receipt\n")

    def test_receipt_cannot_overwrite_a_binary_or_its_path_alias(self):
        for option in ("--gate-bin", "--vf-bin"):
            binary = Path(self.executable(option.lstrip("-"), "raise SystemExit('unexpected launch')\n"))
            original = binary.read_bytes()
            alias = self.root / (binary.name + "-link")
            alias.symlink_to(binary)
            for dest in (binary, alias):
                with self.subTest(option=option, dest=dest):
                    run = self.cli(*self.args, option, str(binary), "--out", str(dest))
                    self.assertEqual(run.returncode, 2)
                    self.assertIn("--out must differ from " + option, run.stderr)
                    self.assertEqual(binary.read_bytes(), original)
            with patch.dict(os.environ, {"PATH": str(self.root) + os.pathsep + os.environ["PATH"]}):
                run = self.cli(*self.args, option, binary.name, "--out", str(binary))
            self.assertEqual(run.returncode, 2)
            self.assertIn("--out must differ from " + option, run.stderr)
            self.assertEqual(binary.read_bytes(), original)

    def test_invalid_output_is_refused_before_starting_the_probe(self):
        probe = self.executable("unreachable", "raise SystemExit('unexpected launch')\n")
        cases = [(self.suite, (), "--out must differ from --suite"),
                 ("", (), "--out must not be empty"),
                 (self.root, (), "--out must point to a file"),
                 (self.root / "missing" / "out", (), "--out parent directory must exist")]
        for option in ("--model", "--lower-model", "--draft-model"):
            source = self.root / option.lstrip("-")
            source.write_text("checkpoint", encoding="utf-8")
            alias = source.with_suffix(".link")
            alias.symlink_to(source)
            cases.append((alias, (option, str(source)), f"--out must differ from {option}"))
        for dest, flags, error in cases:
            with self.subTest(dest=dest):
                run = self.cli(*self.args, "--gate-bin", probe, "--out", str(dest), *flags)
                self.assertEqual(run.returncode, 2)
                self.assertIn(error, run.stderr)
                self.assertNotIn("unexpected launch", run.stderr)

    def test_probe_preserves_dynamic_library_settings(self):
        pinned_lib = str(self.root / "mlx" / "lib")

        class FakeProc:
            def __init__(self):
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(b"")
                self.returncode = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def kill(self):
                pass

            def wait(self):
                return self.returncode

        with patch.dict(os.environ, {"DYLD_LIBRARY_PATH": pinned_lib, "DYLD_FALLBACK_LIBRARY_PATH": pinned_lib}):
            with patch.object(collector.subprocess, "Popen", return_value=FakeProc()) as popen:
                list(collector.run_probe(["probe"], {}, b"{}"))
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["DYLD_LIBRARY_PATH"], pinned_lib)
        self.assertEqual(env["DYLD_FALLBACK_LIBRARY_PATH"], pinned_lib)

    def test_run_probe_streams_stderr_live_before_process_exit(self):
        gate_fifo = self.root / "release.fifo"
        os.mkfifo(gate_fifo)
        probe = self.executable("live probe", f'''import json, os, select, sys
json.load(sys.stdin)
gate_fd = os.open({str(gate_fifo)!r}, os.O_RDONLY | os.O_NONBLOCK)
try:
    sys.stderr.write("fast-gate progress: phase=exact done=25/100\\n")
    sys.stderr.flush()
    ready, _, _ = select.select([gate_fd], [], [], 10.0)
    assert ready, "timed out waiting for release signal"
    assert os.read(gate_fd, 64) == b"release\\n"
finally:
    os.close(gate_fd)
sys.stderr.write("fast-gate progress: phase=lower_quant done=100/100\\n")
sys.stderr.flush()
sys.stdout.write(json.dumps({{"ok": True}}) + "\\n")
sys.stdout.flush()
''')
        first_seen = threading.Event()
        captured = []
        flushes = [0]

        class LiveStderr:
            def write(self, text):
                captured.append(text)
                return len(text)

            def flush(self):
                flushes[0] += 1
                if any("done=25/100" in chunk for chunk in captured):
                    first_seen.set()

        result = []
        errors = []

        def worker():
            try:
                result.extend(collector.run_probe([probe], {}, b"{}"))
            except BaseException as exc:
                errors.append(exc)

        with patch.object(collector.sys, "stderr", LiveStderr()):
            thread = threading.Thread(target=worker)
            thread.start()
            seen = False
            try:
                seen = first_seen.wait(timeout=10)
                self.assertTrue(
                    seen,
                    f"expected live stderr before probe exit, captured={captured!r}",
                )
                self.assertTrue(thread.is_alive())
            finally:
                try:
                    fd = os.open(gate_fifo, os.O_WRONLY | os.O_NONBLOCK)
                except OSError as exc:
                    if seen or exc.errno != errno.ENXIO:
                        raise
                else:
                    try:
                        os.write(fd, b"release\n")
                    finally:
                        os.close(fd)
                thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, [{"ok": True}])
        self.assertGreaterEqual(flushes[0], 2)
        self.assertEqual(
            "".join(captured),
            "fast-gate progress: phase=exact done=25/100\n"
            "fast-gate progress: phase=lower_quant done=100/100\n",
        )

    def test_run_probe_reports_unknown_option_even_on_early_exit(self):
        probe = self.executable(
            "legacy probe",
            f"import sys\nsys.stderr.write('unknown option {collector.PROBE_FLAG}\\n')\nsys.exit(2)\n",
        )
        large_suite = json.dumps({"pad": "x" * 200_000}).encode("utf-8")
        stderr_buf = io.StringIO()
        with patch.object(collector.sys, "stderr", stderr_buf):
            with self.assertRaisesRegex(ValueError, f"lacks {collector.PROBE_FLAG}"):
                list(collector.run_probe([probe], {}, large_suite))
        self.assertIn(f"unknown option {collector.PROBE_FLAG}", stderr_buf.getvalue())

    def test_run_probe_handles_invalid_utf8_on_stderr(self):
        probe = self.executable(
            "invalid utf8 probe",
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            "sys.stderr.buffer.write(b'progress \\xff\\xfe invalid\\nfatal: bad bytes\\n')\n"
            "sys.stderr.buffer.flush()\n"
            "sys.exit(1)\n",
        )
        stderr_buf = io.StringIO()
        with patch.object(collector.sys, "stderr", stderr_buf):
            with self.assertRaises(ValueError) as ctx:
                list(collector.run_probe([probe], {}, b"{}"))
        message = str(ctx.exception)
        self.assertIn("exited 1:", message)
        self.assertIn("\ufffd", message)
        self.assertIn("fatal: bad bytes", message)

    def test_run_probe_drains_stderr_when_host_stderr_breaks(self):
        probe = self.executable(
            "noisy probe",
            "import json, sys\n"
            "json.load(sys.stdin)\n"
            "line = 'x' * 1024 + '\\n'\n"
            "for _ in range(200):\n"
            "    sys.stderr.write(line)\n"
            "sys.stderr.flush()\n"
            "sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n"
            "sys.stdout.flush()\n",
        )

        class BrokenStderr:
            def write(self, _text):
                raise BrokenPipeError("host stderr closed")

            def flush(self):
                raise BrokenPipeError("host stderr closed")

        with patch.object(collector.sys, "stderr", BrokenStderr()):
            rows = list(collector.run_probe([probe], {}, b"{}"))
        self.assertEqual(rows, [{"ok": True}])

    def test_run_probe_kills_child_when_stdout_read_fails(self):
        killed = threading.Event()
        unblocked_by_kill = []

        class BlockingStderr:
            def readline(self):
                unblocked_by_kill.append(killed.wait(timeout=10))
                return b""

            def close(self):
                pass

        class FailingStdout:
            def read(self):
                raise RuntimeError("stdout read failed")

            def close(self):
                pass

        class FakeProc:
            def __init__(self):
                self.stdin = io.BytesIO()
                self.stdout = FailingStdout()
                self.stderr = BlockingStderr()
                self.returncode = -9

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def kill(self):
                killed.set()

            def wait(self):
                return self.returncode

        with patch.object(collector.subprocess, "Popen", return_value=FakeProc()):
            with self.assertRaisesRegex(RuntimeError, "stdout read failed"):
                list(collector.run_probe(["probe"], {}, b"{}"))
        self.assertTrue(killed.is_set())
        self.assertEqual(unblocked_by_kill, [True])

    def test_chunked_and_resumed_collection_matches_single_shot_evaluation(self):
        log_path = self.root / "probe_calls.jsonl"
        probe = self.executable("chunk probe", f'''import json, os, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from tools import fast_gate_collect as collector
request = json.load(sys.stdin)
matrix = request["matrix"]
case_filter = request.get("case_filter")
with open({str(log_path)!r}, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(case_filter) + "\\n")
selected = None if case_filter is None else {{
    (item["neighbor"], item["kind"], item["case_id"]) for item in case_filter
}}
for row in collector.mock_rows(matrix):
    key = (row["neighbor"], row["kind"], row["case_id"])
    if selected is None or key in selected:
        print(json.dumps(row))
''')
        single_out = self.root / "single.jsonl"
        run_single = self.cli(*self.args, "--gate-bin", probe, "--out", str(single_out))
        self.assertEqual(run_single.returncode, 0, run_single.stderr)
        single_eval = subprocess.run(
            [sys.executable, "-B", "tools/fast_gate.py", "evaluate", "--suite",
             str(self.suite), "--records", str(single_out)],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertEqual(single_eval.returncode, 0, single_eval.stderr)
        single_result = json.loads(single_eval.stdout)
        single_result.pop("records_sha256")

        log_path.unlink()
        run_chunked = self.cli(*self.args, "--gate-bin", probe, "--chunk-cases", "400", "--out", str(self.output))
        self.assertEqual(run_chunked.returncode, 0, run_chunked.stderr)
        calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(calls), 4)
        self.assertEqual([len(chunk) for chunk in calls], [400, 400, 400, 300])
        status, chunked_result = self.evaluate()
        self.assertEqual(status, 0, chunked_result["issues"])
        self.assertEqual(chunked_result["verdict"], "CERTIFIED")
        chunked_compare = dict(chunked_result)
        chunked_compare.pop("records_sha256")
        self.assertEqual(chunked_compare, single_result)

        # Truncate to header + first 500 cases without a trailing newline and resume.
        lines = self.output.read_text(encoding="utf-8").splitlines()
        self.output.write_text("\n".join(lines[:501]), encoding="utf-8")
        log_path.unlink()
        run_resumed = self.cli(*self.args, "--gate-bin", probe, "--chunk-cases", "400", "--resume", "--out", str(self.output))
        self.assertEqual(run_resumed.returncode, 0, run_resumed.stderr)
        resumed_calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([len(chunk) for chunk in resumed_calls], [400, 400, 200])
        status, resumed_result = self.evaluate()
        self.assertEqual(status, 0, resumed_result["issues"])
        resumed_compare = dict(resumed_result)
        resumed_compare.pop("records_sha256")
        self.assertEqual(resumed_compare, single_result)

        # Chunk-0 failure never overwrites an existing receipt or creates a partial file.
        failing_probe = self.executable("failing chunk probe", "import sys\nsys.exit('boom')\n")
        existing = self.root / "existing.jsonl"
        existing.write_bytes(b"preserve existing\n")
        run_fail_existing = self.cli(*self.args, "--gate-bin", failing_probe, "--chunk-cases", "10",
                                     "--out", str(existing))
        self.assertEqual(run_fail_existing.returncode, 2)
        self.assertEqual(existing.read_bytes(), b"preserve existing\n")
        fresh_out = self.root / "fresh.jsonl"
        run_fail_fresh = self.cli(*self.args, "--gate-bin", failing_probe, "--chunk-cases", "10",
                                  "--out", str(fresh_out))
        self.assertEqual(run_fail_fresh.returncode, 2)
        self.assertFalse(fresh_out.exists())

        # A second --resume on a complete receipt does not invoke the probe.
        log_path.unlink()
        run_noop = self.cli(*self.args, "--gate-bin", probe, "--resume", "--out", str(self.output))
        self.assertEqual(run_noop.returncode, 0, run_noop.stderr)
        self.assertFalse(log_path.exists())

        # --resume refuses a mismatched scope without modifying the receipt.
        before = self.output.read_bytes()
        run_bad = self.cli(*self.args, "--width", "16", "--gate-bin", probe, "--resume", "--out", str(self.output))
        self.assertEqual(run_bad.returncode, 2)
        self.assertIn("existing receipt scope differs", run_bad.stderr)
        self.assertEqual(self.output.read_bytes(), before)

        # --resume refuses a receipt containing a row with a top-level error field.
        poisoned = self.root / "poisoned.jsonl"
        first_row = json.loads(lines[1])
        first_row["error"] = "corrupted probe row"
        poisoned.write_text("\n".join([lines[0], json.dumps(first_row)]) + "\n", encoding="utf-8")
        poisoned_before = poisoned.read_bytes()
        run_poisoned = self.cli(*self.args, "--gate-bin", probe, "--resume", "--out", str(poisoned))
        self.assertEqual(run_poisoned.returncode, 2)
        self.assertIn("probe failed: corrupted probe row", run_poisoned.stderr)
        self.assertEqual(poisoned.read_bytes(), poisoned_before)

        for bad_args, reason in (
            (["--chunk-cases", "0"], "--chunk-cases must be an integer >= 1"),
            (["--resume"], "--resume requires --out to name a file"),
        ):
            with self.subTest(bad_args=bad_args):
                run = self.cli(*self.args, *bad_args)
                self.assertEqual(run.returncode, 2)
                self.assertIn(reason, run.stderr)


if __name__ == "__main__":
    unittest.main()
