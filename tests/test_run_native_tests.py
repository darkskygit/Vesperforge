from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import run_native_tests as runner


class RunNativeTestsCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mlx = self.root / "mlx"
        (self.mlx / "lib").mkdir(parents=True)
        self.out = self.root / "out"
        self.suites = [
            runner.Suite(name="native_metal_kernel", path=Path("tests/native_metal_kernel.cpp"),
                         runs=[([], {})]),
            runner.Suite(name="native_attention", path=Path("tests/native_attention.cpp"),
                         runs=[(["--cache-cpu"], {})],
                         needs_weights=runner.NEEDS_WEIGHTS["native_attention"]),
            runner.Suite(name="native_qwen35", path=Path("tests/native_qwen35.cpp"),
                         runs=[([], {})],
                         needs_weights=runner.NEEDS_WEIGHTS["native_qwen35"]),
        ]

    def invoke(self, argv, failing_suites=()):
        executed = []

        def fake_build_objects(sources, out, include, jobs):
            return {src: {"object": out / "obj" / f"{src}.o", "ok": True, "seconds": 0.1, "log": ""}
                    for src in sources}

        def fake_build_suite(suite, out, include, link, objects):
            return {"ok": True, "seconds": 0.1, "log": "", "binary": out / "bin" / suite.name}

        def fake_run_suite(suite, binary, timeout, limit_mib):
            runs = []
            for run_args, env in suite.synthetic_runs:
                executed.append((suite.name, run_args))
                code = 2 if suite.name in failing_suites else 0
                runs.append({
                    "argv": run_args,
                    "env": env,
                    "code": code,
                    "seconds": 0.01,
                    "peak_mib": 1.0,
                    "swap_delta_mib": 0.0,
                    "log_tail": "failed run\n" if code else "ok\n",
                })
            return runs

        stdout = io.StringIO()
        with patch.object(runner, "discover", return_value=self.suites), \
             patch.object(runner.shutil, "which", return_value="/usr/bin/clang++"), \
             patch.object(runner, "build_objects", side_effect=fake_build_objects), \
             patch.object(runner, "build_suite", side_effect=fake_build_suite), \
             patch.object(runner, "run_suite", side_effect=fake_run_suite), \
             patch.object(runner, "swap_used_mib", return_value=0.0), \
             redirect_stdout(stdout):
            code = runner.main([
                "--mlx-root", str(self.mlx),
                "--out", str(self.out),
                *argv,
            ])
        report = json.loads((self.out / "report.json").read_text())
        return code, stdout.getvalue(), report, executed

    def test_compile_only_marks_all_suites_compile_only_and_executes_none(self):
        code, text, report, executed = self.invoke(["--compile-only"])
        self.assertEqual(code, 0, text)
        self.assertEqual(executed, [])
        self.assertEqual(report["summary"], {
            "total": 3, "passed": 3, "failed": 0, "executed": 0, "compile_only": 3,
        })
        for name in ("native_metal_kernel", "native_attention", "native_qwen35"):
            self.assertEqual(report["suites"][name]["status"], "COMPILE_ONLY")
            self.assertIn(f"COMPILE_ONLY {name}", text)
        self.assertIn("3/3 passed (0 executed, 3 compile_only)", text)

    def test_all_synthetic_marks_weights_only_suites_compile_only(self):
        code, text, report, executed = self.invoke(["--all-synthetic"])
        self.assertEqual(code, 0, text)
        self.assertEqual(executed, [
            ("native_metal_kernel", []),
            ("native_attention", ["--cache-cpu"]),
        ])
        self.assertEqual(report["suites"]["native_metal_kernel"]["status"], "PASS")
        self.assertEqual(report["suites"]["native_attention"]["status"], "PASS")
        self.assertEqual(report["suites"]["native_qwen35"]["status"], "COMPILE_ONLY")
        self.assertEqual(report["summary"], {
            "total": 3, "passed": 3, "failed": 0, "executed": 2, "compile_only": 1,
        })
        self.assertIn("COMPILE_ONLY native_qwen35", text)
        self.assertIn("3/3 passed (2 executed, 1 compile_only)", text)

    def test_explicit_suite_needing_weights_fails_closed_without_compile_only(self):
        code, text, report, executed = self.invoke(["--suite", "native_qwen35"])
        self.assertEqual(code, 1, text)
        self.assertEqual(executed, [])
        entry = report["suites"]["native_qwen35"]
        self.assertEqual(entry["status"], "FAIL")
        self.assertIn("external weights", entry["error"])
        self.assertIn("FAIL native_qwen35", text)
        self.assertIn("--compile-only", text)

    def test_explicit_suite_with_compile_only_succeeds(self):
        code, text, report, executed = self.invoke(["--suite", "native_qwen35", "--compile-only"])
        self.assertEqual(code, 0, text)
        self.assertEqual(executed, [])
        self.assertEqual(report["suites"]["native_qwen35"]["status"], "COMPILE_ONLY")

    def test_failing_synthetic_run_reports_fail_and_nonzero_exit(self):
        code, text, report, _ = self.invoke(["--suite", "native_metal_kernel"], failing_suites={"native_metal_kernel"})
        self.assertEqual(code, 1, text)
        self.assertEqual(report["suites"]["native_metal_kernel"]["status"], "FAIL")
        self.assertEqual(report["summary"], {
            "total": 1, "passed": 0, "failed": 1, "executed": 1, "compile_only": 0,
        })
        self.assertIn("failed run", text)


if __name__ == "__main__":
    unittest.main()
