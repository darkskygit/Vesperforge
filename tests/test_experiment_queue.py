import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "experiment_queue.py"


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def plan(self, jobs):
        path = self.root / "plan.json"
        path.write_text(json.dumps({"jobs": jobs}))
        return path

    def run_plan(self, plan, *flags):
        result = subprocess.run([sys.executable, "-B", SCRIPT, "--state", self.root / "queue",
                                 "run", plan, *flags], text=True, capture_output=True)
        return result.returncode, [json.loads(line) for line in result.stdout.splitlines()]

    def cpu(self, name, code, **extra):
        return {"id": name, "kind": "cpu", "revision": "test", "argv": [sys.executable, "-c", code],
                **extra}

    def test_resume_and_deduplicate_identical_jobs(self):
        counter = self.root / "count"
        code = f"open({str(counter)!r}, 'a').write('x')"
        path = self.plan([self.cpu("one", code), self.cpu("alias", code)])
        status, rows = self.run_plan(path, "--dry-run")
        self.assertEqual(status, 0)
        self.assertFalse(counter.exists())
        for _ in range(2):
            status, rows = self.run_plan(path)
            self.assertEqual(status, 0)
            self.assertEqual(rows[0]["key"], rows[1]["key"])
            self.assertEqual([row["status"] for row in rows], ["passed", "passed"])
        self.assertEqual(counter.read_text(), "x")

    def test_block_dependents_until_retry_passes(self):
        flag = self.root / "flag"
        base = self.cpu("first", f"import os,sys; sys.exit(not os.path.exists({str(flag)!r}))")
        after = self.cpu("after", "pass", after=["first"])
        plan = self.plan([base, after])
        status, rows = self.run_plan(plan)
        self.assertEqual(status, 1)
        self.assertEqual([row["status"] for row in rows], ["failed", "blocked"])
        flag.touch()
        status, rows = self.run_plan(plan, "--retry", "first")
        self.assertEqual(status, 0)
        self.assertEqual([row["status"] for row in rows], ["passed", "passed"])
        self.assertEqual(rows[0]["attempts"], 2)

    def test_compatibility_and_missing_evidence(self):
        marker = self.root / "not-executed"
        gpu = {"id": "unsupported", "kind": "gpu", "revision": "test",
               "argv": [sys.executable, "-c", f"open({str(marker)!r}, 'w')"],
               "workload": {"runtime": "reference", "model": "fixture", "context": 1000000, "lanes": 1},
               "compatible": False, "reason": "context limit"}
        no_result = self.cpu("evidence", "pass", verify=[{"path": str(marker), "equals": {}}])
        status, rows = self.run_plan(self.plan([gpu, no_result]))
        self.assertEqual(status, 1)
        self.assertEqual([row["status"] for row in rows], ["unsupported", "failed"])
        self.assertFalse(marker.exists())
        self.assertEqual(rows[1]["reason"], "result verification failed")

    def test_requires_report_before_passing(self):
        report = self.root / "report.json"
        first = self.cpu("report", f"open({str(report)!r}, 'w').write('{{\"status\":\"pass\"}}')",
                         verify=[{"path": str(report), "fields": ["status"], "equals": "pass"}])
        status, rows = self.run_plan(self.plan([first]))
        self.assertEqual(status, 0)
        self.assertEqual(rows[0]["status"], "passed")
