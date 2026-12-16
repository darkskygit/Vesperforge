#!/usr/bin/env python3
"""Exercise receipt collection and the evaluator at their CLI boundaries."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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
        result = subprocess.CompletedProcess(["probe"], 0, stdout="", stderr="")
        with patch.dict(os.environ, {"DYLD_LIBRARY_PATH": pinned_lib, "DYLD_FALLBACK_LIBRARY_PATH": pinned_lib}):
            with patch.object(collector.subprocess, "run", return_value=result) as run:
                list(collector.run_probe(["probe"], {}, b"{}"))
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["DYLD_LIBRARY_PATH"], pinned_lib)
        self.assertEqual(env["DYLD_FALLBACK_LIBRARY_PATH"], pinned_lib)


if __name__ == "__main__":
    unittest.main()
