from contextlib import redirect_stderr, redirect_stdout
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
        self.root = Path(self.tmp.name).resolve()
        self.mlx = self.root / "mlx"
        (self.mlx / "lib").mkdir(parents=True)
        self.out = self.root / "out"
        files = {
            "tests/native_metal_kernel.cpp": (
                '// clang++ tests/native_metal_kernel.cpp native/link.cpp\n'
                '#include "../native/shared/entry.hpp"\n'
            ),
            "tests/native_attention.cpp": '#include <weights.hpp>\n',
            "tests/native_qwen35.cpp": '#include "weights.hpp"\n',
            "native/shared/entry.hpp": '# include "choice.hpp"\n',
            "native/shared/choice.hpp": '#include "details.inl"\n',
            "native/shared/details.inl": '#include "entry.hpp"\n#include "../inlined.cpp"\n',
            "native/inlined.cpp": "",
            "native/choice.hpp": "",
            "native/link.cpp": '#include "link_impl.hpp"\n',
            "native/weights.hpp": "",
            "tests/link_impl.hpp": "",
            "tests/unrelated.hpp": "",
        }
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        paths = patch.multiple(runner, ROOT=self.root,
                               NATIVE=self.root / "native", TESTS=self.root / "tests")
        paths.start()
        self.addCleanup(paths.stop)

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
        with patch.object(runner.shutil, "which", return_value="/usr/bin/clang++"), \
             patch.object(runner, "build_objects", side_effect=fake_build_objects), \
             patch.object(runner, "build_suite", side_effect=fake_build_suite), \
             patch.object(runner, "run_suite", side_effect=fake_run_suite), \
             patch.object(runner, "swap_used_mib", return_value=0.0), \
             patch.object(runner.subprocess, "Popen", side_effect=AssertionError("unexpected subprocess")), \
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
        self.assert_runs_synthetic_modes(executed)
        self.assertEqual(report["suites"]["native_metal_kernel"]["status"], "PASS")
        self.assertEqual(report["suites"]["native_attention"]["status"], "PASS")
        self.assertEqual(report["suites"]["native_qwen35"]["status"], "COMPILE_ONLY")
        self.assertEqual(report["summary"], {
            "total": 3, "passed": 3, "failed": 0, "executed": 2, "compile_only": 1,
        })
        self.assertIn("COMPILE_ONLY native_qwen35", text)
        self.assertIn("3/3 passed (2 executed, 1 compile_only)", text)

    def assert_runs_synthetic_modes(self, executed):
        self.assertEqual(executed, [
            ("native_attention", ["--cache-cpu"]),
            ("native_attention", ["--qsa-simdgroup"]),
            ("native_metal_kernel", []),
        ])

    def test_affected_list_follows_test_and_link_includes(self):
        for path in (
            "tests/native_metal_kernel.cpp", "native/shared/entry.hpp", "native/shared/choice.hpp",
            "native/shared/details.inl", "native/inlined.cpp", "native/link.cpp", "tests/link_impl.hpp",
        ):
            with self.subTest(path=path), redirect_stdout(io.StringIO()) as stdout, \
                 patch.object(runner.subprocess, "Popen", side_effect=AssertionError("unexpected subprocess")):
                self.assertEqual(runner.main(["--affected", path, "--list"]), 0)
                lines = stdout.getvalue().splitlines()
                self.assertEqual([line for line in lines if not line.startswith(" ")], ["native_metal_kernel"])
                self.assertIn("  link: link.cpp", lines)

    def test_affected_runs_synthetic_modes_and_builds_weights_only_suites(self):
        selection = [
            "--affected", "native/weights.hpp",
            "--affected", "native/shared/details.inl",
            "--affected", "native/link.cpp",
            "--affected", "tests/unrelated.hpp",
        ]
        for flags, expected in (([], ["PASS", "PASS", "COMPILE_ONLY"]),
                                (["--compile-only"], ["COMPILE_ONLY"] * 3)):
            with self.subTest(flags=flags):
                code, text, report, executed = self.invoke([*selection, *flags])
                self.assertEqual(code, 0, text)
                self.assertEqual(list(report["suites"]), ["native_attention", "native_metal_kernel", "native_qwen35"])
                self.assertEqual([s["status"] for s in report["suites"].values()], expected)
                if flags:
                    self.assertEqual(executed, [])
                else:
                    self.assert_runs_synthetic_modes(executed)

    def test_affected_rejects_empty_selection_invalid_paths_and_mixed_selectors(self):
        cases = [
            ("tests/unrelated.hpp", [], "no native suites depend"),
            ("native/choice.hpp", [], "no native suites depend"),
            ("native/missing.hpp", [], "existing source file"),
            ("native", [], "existing source file"),
            ("../outside.hpp", [], "repository-relative path"),
            (str(self.root / "native/weights.hpp"), [], "repository-relative path"),
            ("native/weights.hpp", ["--suite", "metal_kernel"], "cannot be combined"),
            ("native/weights.hpp", ["--all-synthetic"], "cannot be combined"),
        ]
        for path, flags, error in cases:
            with self.subTest(path=path, flags=flags), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as failure:
                    runner.main(["--affected", path, "--list", *flags])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(error, stderr.getvalue())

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
