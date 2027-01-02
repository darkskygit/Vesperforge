#!/usr/bin/env python3
"""Unit tests for session-bench deterministic graders, cluster bootstrap, McNemar test, and CLI."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import session_bench_curate, session_bench_eval


def _make_dataset():
    """Build a balanced synthetic session-bench dataset spanning 4 depths x 5 categories."""
    items = []
    idx = 0
    for d_i, depth in enumerate(session_bench_eval.DEPTH_BUCKETS):
        for p_i in range(2):
            prefix_id = f"px_{depth}_{p_i}"
            # Mount 5 questions (one of each category) on each shared prefix_id
            items.append({
                "question_id": f"q_{idx:03d}",
                "prefix_id": prefix_id,
                "depth_bucket": depth,
                "category": "causal_turn",
                "evidence_pos": "early",
                "ground_truth": {"culprit_step": 3 + d_i, "component": "batch.rs"},
            })
            idx += 1
            items.append({
                "question_id": f"q_{idx:03d}",
                "prefix_id": prefix_id,
                "depth_bucket": depth,
                "category": "bug_loc",
                "evidence_pos": "middle",
                "ground_truth": {"file": "glm53.hpp", "start_line": 55, "end_line": 60},
            })
            idx += 1
            items.append({
                "question_id": f"q_{idx:03d}",
                "prefix_id": prefix_id,
                "depth_bucket": depth,
                "category": "constraint_keep",
                "evidence_pos": "early",
                "ground_truth": {
                    "rules": [
                        {"kind": "ast_valid_python"},
                        {"kind": "ast_has_functions", "names": ["check_budget"]},
                        {"kind": "regex_present", "pattern": r"lin@example\.com"},
                        {"kind": "regex_absent", "pattern": r"pkill\s+-f"},
                    ]
                },
            })
            idx += 1
            items.append({
                "question_id": f"q_{idx:03d}",
                "prefix_id": prefix_id,
                "depth_bucket": depth,
                "category": "numeric_audit",
                "evidence_pos": "late",
                "ground_truth": {"value": 240.0, "unit": "ms", "rel_tol": 0.005},
            })
            idx += 1
            items.append({
                "question_id": f"q_{idx:03d}",
                "prefix_id": prefix_id,
                "depth_bucket": depth,
                "category": "structured_synth",
                "evidence_pos": "late",
                "ground_truth": {
                    "synth_kind": "unified_diff",
                    "file": "text.cpp",
                    "expected_removed": ["const int cap = 64;"],
                    "expected_added": ["const int cap = 128;"],
                },
            })
            idx += 1
    return items


def _perfect_reply(item):
    cat = item["category"]
    gt = item["ground_truth"]
    if cat == "causal_turn":
        return json.dumps({"culprit_step": gt["culprit_step"], "component": f"src/{gt['component']}"})
    if cat == "bug_loc":
        return json.dumps({"file": gt["file"], "start_line": gt["start_line"], "end_line": gt["end_line"]})
    if cat == "constraint_keep":
        return (
            "```python\n"
            "CONTACT = 'lin@example.com'\n"
            "def check_budget(x: int) -> bool:\n"
            "    return x <= 1024\n"
            "```"
        )
    if cat == "numeric_audit":
        return json.dumps({"value": gt["value"], "unit": gt["unit"]})
    if cat == "structured_synth":
        return (
            "<think>Verify target line in text.cpp and emit minimal patch.</think>\n"
            "```diff\n"
            "--- a/native/text.cpp\n"
            "+++ b/native/text.cpp\n"
            "@@ -10,3 +10,3 @@\n"
            " int x = 1;\n"
            "-const int cap = 64;\n"
            "+const int cap = 128;\n"
            " return x;\n"
            "```"
        )
    raise ValueError(cat)


class SessionBenchEvalTests(unittest.TestCase):
    def test_five_category_graders_positive_and_negative(self):
        dataset = _make_dataset()
        by_cat = {it["category"]: it for it in dataset[:5]}

        # 1. causal_turn
        ok = session_bench_eval.grade_item(by_cat["causal_turn"], '{"culprit_step": 3, "component": "src/batch.rs"}')
        self.assertTrue(ok["format_valid"] and ok["correct"] and ok["strict_format"])
        bad_bool = session_bench_eval.grade_item(by_cat["causal_turn"], '{"culprit_step": true, "component": "batch.rs"}')
        self.assertFalse(bad_bool["format_valid"])
        wrong_step = session_bench_eval.grade_item(by_cat["causal_turn"], '{"culprit_step": 99, "component": "batch.rs"}')
        self.assertTrue(wrong_step["format_valid"])
        self.assertFalse(wrong_step["correct"])

        # 2. bug_loc: IoU >= 0.5 vs center_dist <= 8 vs outside
        exact = session_bench_eval.grade_item(by_cat["bug_loc"], '{"file": "native/glm53.hpp", "start_line": 55, "end_line": 60}')
        self.assertTrue(exact["correct"])
        near_center = session_bench_eval.grade_item(by_cat["bug_loc"], '{"file": "glm53.hpp", "start_line": 62, "end_line": 64}')
        self.assertTrue(near_center["correct"])
        self.assertLess(near_center["iou"], 0.5)
        self.assertLessEqual(near_center["center_dist"], 8.0)
        too_far = session_bench_eval.grade_item(by_cat["bug_loc"], '{"file": "glm53.hpp", "start_line": 80, "end_line": 85}')
        self.assertFalse(too_far["correct"])
        inverted = session_bench_eval.grade_item(by_cat["bug_loc"], '{"file": "glm53.hpp", "start_line": 70, "end_line": 60}')
        self.assertFalse(inverted["format_valid"])

        # 3. constraint_keep
        ck_item = by_cat["constraint_keep"]
        ck_ok = session_bench_eval.grade_item(ck_item, _perfect_reply(ck_item))
        self.assertTrue(ck_ok["format_valid"] and ck_ok["correct"])
        self.assertEqual(ck_ok["met_ratio"], 1.0)
        ck_partial = session_bench_eval.grade_item(
            ck_item,
            "```python\ndef check_budget():\n    return 'pkill -f foo'\n```",
        )
        self.assertTrue(ck_partial["format_valid"])
        self.assertFalse(ck_partial["correct"])
        self.assertAlmostEqual(ck_partial["met_ratio"], 0.5)
        ck_syntax = session_bench_eval.grade_item(ck_item, "def broken(: pass")
        self.assertFalse(ck_syntax["format_valid"])

        # 4. numeric_audit
        na_item = by_cat["numeric_audit"]
        na_ok = session_bench_eval.grade_item(na_item, '{"value": 241.0, "unit": "milliseconds"}')
        self.assertTrue(na_ok["correct"])  # 1/240 = 0.416% <= 0.5%
        na_bad = session_bench_eval.grade_item(na_item, '{"value": 242.0, "unit": "ms"}')
        self.assertFalse(na_bad["correct"])  # 2/240 = 0.833% > 0.5%
        na_unit = session_bench_eval.grade_item(na_item, '{"value": 240.0, "unit": "s"}')
        self.assertFalse(na_unit["correct"])

        # 5. structured_synth (unified_diff & tool_call + think closure)
        ss_item = by_cat["structured_synth"]
        ss_ok = session_bench_eval.grade_item(ss_item, _perfect_reply(ss_item))
        self.assertTrue(ss_ok["think_present"] and ss_ok["think_closed"] and ss_ok["format_valid"] and ss_ok["correct"])
        ss_unclosed = session_bench_eval.grade_item(ss_item, "<think>Wait still thinking...")
        self.assertTrue(ss_unclosed["think_present"])
        self.assertFalse(ss_unclosed["think_closed"])
        self.assertFalse(ss_unclosed["format_valid"])
        ss_bad_hunk = session_bench_eval.grade_item(
            ss_item,
            "--- a/text.cpp\n+++ b/text.cpp\n@@ -10,9 +10,3 @@\n-const int cap = 64;\n+const int cap = 128;\n",
        )
        self.assertFalse(ss_bad_hunk["format_valid"])

        tool_item = {
            "question_id": "q_tool",
            "prefix_id": "px_t",
            "depth_bucket": "8K",
            "category": "structured_synth",
            "evidence_pos": "late",
            "ground_truth": {
                "synth_kind": "tool_call",
                "tool": "read_file",
                "required_args": {"Path": "batch.rs", "StartLine": 10},
                "path_keys": ["Path"],
            },
        }
        tc_ok = session_bench_eval.grade_item(
            tool_item,
            '{"tool": "read_file", "args": {"Path": "src/batch.rs", "StartLine": 10, "EndLine": 50}}',
        )
        self.assertTrue(tc_ok["format_valid"] and tc_ok["correct"])
        tc_wrong = session_bench_eval.grade_item(
            tool_item,
            '{"tool": "read_file", "args": {"Path": "src/batch.rs", "StartLine": 99}}',
        )
        self.assertTrue(tc_wrong["format_valid"])
        self.assertFalse(tc_wrong["correct"])

    def test_8gram_loop_detection(self):
        clean = "The regression comes from step 4 in attention.hpp where buffer length mismatches."
        self.assertFalse(session_bench_eval.inspect_thinking_and_loops(clean)["has_8gram_loop"])

        chunk = "check step four in native attention kernel now "
        looped = chunk * 7
        info = session_bench_eval.inspect_thinking_and_loops(looped)
        self.assertTrue(info["has_8gram_loop"])

    def test_paired_eval_synthetic_positive_passes_gates(self):
        dataset = _make_dataset()
        exact = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        cand = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]

        report = session_bench_eval.evaluate_pair(dataset, exact, cand, bootstrap_n=1000, seed=42)
        self.assertTrue(report["gate_pass"])
        self.assertEqual(report["overall"]["acc_exact"], 1.0)
        self.assertEqual(report["overall"]["acc_lossy"], 1.0)
        self.assertEqual(report["mcnemar"]["p_value"], 1.0)
        self.assertEqual(report["telemetry"]["format_preservation_rate"], 1.0)

    def test_mild_degradation_fails_mcnemar_and_ci95(self):
        dataset = _make_dataset()  # 40 items across 8 prefixes
        exact = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        cand = []
        # Degrade 10 items across prefixes (valid format, wrong value -> b=10, c=0 -> p=2^-10)
        for idx, it in enumerate(dataset):
            if idx % 4 == 0:
                bad_reply = _perfect_reply(it)
                if it["category"] == "causal_turn":
                    bad_reply = '{"culprit_step": 999, "component": "other.rs"}'
                elif it["category"] == "numeric_audit":
                    bad_reply = '{"value": 999.0, "unit": "ms"}'
                elif it["category"] == "bug_loc":
                    bad_reply = '{"file": "glm53.hpp", "start_line": 500, "end_line": 505}'
                elif it["category"] == "constraint_keep":
                    bad_reply = "```python\ndef check_budget():\n    return 'pkill -f bad'\n```"
                elif it["category"] == "structured_synth":
                    bad_reply = "--- a/text.cpp\n+++ b/text.cpp\n@@ -10,1 +10,1 @@\n-const int cap = 64;\n+const int cap = 999;\n"
                cand.append({"question_id": it["question_id"], "response": bad_reply})
            else:
                cand.append({"question_id": it["question_id"], "response": _perfect_reply(it)})

        report = session_bench_eval.evaluate_pair(dataset, exact, cand, bootstrap_n=2000, seed=7)
        self.assertFalse(report["gate_pass"])
        self.assertFalse(report["gates"]["overall_ci95_pass"])
        self.assertFalse(report["gates"]["mcnemar_pass"])
        self.assertEqual(report["mcnemar"]["b_exact_only"], 10)
        self.assertEqual(report["mcnemar"]["c_lossy_only"], 0)
        self.assertAlmostEqual(report["mcnemar"]["p_value"], 2.0 ** -10, places=7)
        self.assertEqual(report["telemetry"]["format_preservation_rate"], 1.0)

    def test_format_collapse_fails_gate(self):
        dataset = _make_dataset()
        exact = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        cand = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        # Break format on a single item
        cand[0]["response"] = "Not JSON at all!"

        report = session_bench_eval.evaluate_pair(dataset, exact, cand, bootstrap_n=1000, seed=42)
        self.assertFalse(report["gate_pass"])
        self.assertFalse(report["gates"]["format_preservation_pass"])
        self.assertLess(report["telemetry"]["format_preservation_rate"], 1.0)

    def test_prefix_clustering_increases_variance_on_correlated_failures(self):
        # 10 prefixes: 2 bad prefixes (8 correlated failing items each) + 8 good prefixes (2 passing items each)
        # Total N = 32, observed delta = -16/32 = -0.50, or milder: 1 bad cluster of 6 items, 9 good clusters of 2 items (N=24, delta=-0.25)
        items = []
        exact = []
        cand = []
        qid = 0
        # 1 bad prefix with 6 correlated items
        for _ in range(6):
            q = {
                "question_id": f"c_{qid}",
                "prefix_id": "px_bad",
                "depth_bucket": "64K",
                "category": "numeric_audit",
                "evidence_pos": "early",
                "ground_truth": {"value": 10.0, "unit": "ms"},
            }
            items.append(q)
            exact.append({"question_id": q["question_id"], "response": '{"value": 10.0, "unit": "ms"}'})
            cand.append({"question_id": q["question_id"], "response": '{"value": 99.0, "unit": "ms"}'})
            qid += 1
        # 9 good prefixes with 2 items each
        for p in range(9):
            for _ in range(2):
                q = {
                    "question_id": f"c_{qid}",
                    "prefix_id": f"px_good_{p}",
                    "depth_bucket": "64K",
                    "category": "numeric_audit",
                    "evidence_pos": "early",
                    "ground_truth": {"value": 10.0, "unit": "ms"},
                }
                items.append(q)
                exact.append({"question_id": q["question_id"], "response": '{"value": 10.0, "unit": "ms"}'})
                cand.append({"question_id": q["question_id"], "response": '{"value": 10.0, "unit": "ms"}'})
                qid += 1

        clustered = session_bench_eval.paired_cluster_bootstrap(
            [
                {
                    "prefix_id": it["prefix_id"],
                    "exact_correct": True,
                    "lossy_correct": it["prefix_id"] != "px_bad",
                }
                for it in items
            ],
            bootstrap_n=3000,
            seed=123,
        )
        unclustered = session_bench_eval.paired_cluster_bootstrap(
            [
                {
                    "prefix_id": it["question_id"],  # treat every item as independent cluster
                    "exact_correct": True,
                    "lossy_correct": it["prefix_id"] != "px_bad",
                }
                for it in items
            ],
            bootstrap_n=3000,
            seed=123,
        )
        self.assertEqual(clustered["clusters"], 10)
        self.assertEqual(unclustered["clusters"], 24)
        self.assertAlmostEqual(clustered["delta_acc"], -0.25, places=6)
        self.assertLess(clustered["ci95_lower"], unclustered["ci95_lower"])

    def test_cli_end_to_end_and_exit_codes(self):
        dataset = _make_dataset()
        exact = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        cand_ok = [{"question_id": it["question_id"], "response": _perfect_reply(it)} for it in dataset]
        cand_bad = list(cand_ok)
        cand_bad[0] = {"question_id": dataset[0]["question_id"], "response": "bad format"}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_p = root / "ds.jsonl"
            ex_p = root / "ex.jsonl"
            ok_p = root / "ok.jsonl"
            bad_p = root / "bad.jsonl"
            rep_p = root / "report.json"

            ds_p.write_text("\n".join(json.dumps(r) for r in dataset) + "\n", encoding="utf-8")
            ex_p.write_text("\n".join(json.dumps(r) for r in exact) + "\n", encoding="utf-8")
            ok_p.write_text("\n".join(json.dumps(r) for r in cand_ok) + "\n", encoding="utf-8")
            bad_p.write_text("\n".join(json.dumps(r) for r in cand_bad) + "\n", encoding="utf-8")

            rc_ok = session_bench_eval.main([
                "--dataset", str(ds_p),
                "--exact", str(ex_p),
                "--candidate", str(ok_p),
                "--output", str(rep_p),
                "--bootstrap", "500",
                "--fail-on-gate",
            ])
            self.assertEqual(rc_ok, 0)
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertTrue(rep["gate_pass"])

            rc_bad = session_bench_eval.main([
                "--dataset", str(ds_p),
                "--exact", str(ex_p),
                "--candidate", str(bad_p),
                "--bootstrap", "500",
                "--fail-on-gate",
            ])
            self.assertEqual(rc_bad, 1)

    def test_redactor_and_residual_audit(self):
        sample = (
            "Author: alice.smith@acme-corp.io and dev@example.com\n"
            "Token: sk-ant-api03-secret1234567890abcdef and ghp_RealSecretTokenValue9876543210\n"
            "Header: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.sig1234567890\n"
            "Host: https://internal-box." + "corp.internal/api at 192.168.1.42 and /Users/alice/.ssh/id_ed25519\n"
            "Mention: @alice.smith in C0TEST00001\n"
        )
        redacted = session_bench_curate.redact_text(sample)
        self.assertIn("dev@example.com", redacted)
        self.assertNotIn("alice.smith@acme-corp.io", redacted)
        self.assertNotIn("secret1234567890abcdef", redacted)
        self.assertNotIn("RealSecretTokenValue", redacted)
        self.assertNotIn("corp.internal", redacted)
        self.assertNotIn("192.168.1.42", redacted)
        self.assertNotIn("/Users/alice", redacted)
        self.assertNotIn("@alice.smith", redacted)
        self.assertEqual(session_bench_curate.find_residual_leaks({"text": redacted}), [])
        with self.assertRaises(ValueError):
            session_bench_curate.assert_clean({"text": "leaked ghp_ABCDEFGHIJKLMNOP12345"})

    def test_split_determinism_and_disjointness(self):
        splits = [session_bench_curate.split_for_session(f"nested:sess_{i}") for i in range(200)]
        cal_cnt = sum(1 for s in splits if s == "calibration")
        self.assertGreater(cal_cnt, 55)
        self.assertLess(cal_cnt, 105)
        self.assertEqual(
            session_bench_curate.split_for_session("nested:sess_42"),
            session_bench_curate.split_for_session("nested:sess_42"),
        )


def _make_fast64_numeric_dataset(count=64):
    items = []
    depths = session_bench_eval.DEPTH_BUCKETS
    for idx in range(count):
        depth = depths[(idx // 16) % len(depths)]
        prefix_idx = (idx // 4) % 4
        items.append({
            "question_id": f"fq-{idx:03d}",
            "prefix_id": f"{depth}-p{prefix_idx}",
            "split": "blind_holdout",
            "category": "numeric_audit",
            "depth_bucket": depth,
            "evidence_pos": "middle",
            "ground_truth": {"value": float(idx + 1), "unit": "tokens"},
        })
    return items


def _fast64_good_response(item):
    return json.dumps({"value": item["ground_truth"]["value"], "unit": "tokens"})


def _fast64_wrong_response(item):
    return json.dumps({"value": item["ground_truth"]["value"] + 100.0, "unit": "tokens"})


def _fast64_loop_text():
    return " ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 10)


class SessionBenchFast64Test(unittest.TestCase):
    def test_select_fast64_and_fast20_from_real_manifest(self):
        manifest_path = Path(__file__).resolve().parent.parent / "tools" / "session_bench_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest["items"]

        fast64 = session_bench_eval.select_fast64_subset(items, stage="confirm")
        self.assertEqual(len(fast64), 64)
        self.assertTrue(all(it["split"] == "blind_holdout" for it in fast64))
        by_depth = {d: set() for d in session_bench_eval.DEPTH_BUCKETS}
        by_prefix = {}
        for it in fast64:
            by_depth[it["depth_bucket"]].add(it["prefix_id"])
            by_prefix[it["prefix_id"]] = by_prefix.get(it["prefix_id"], 0) + 1
        for depth in session_bench_eval.DEPTH_BUCKETS:
            self.assertEqual(len(by_depth[depth]), 4)
        self.assertEqual(len(by_prefix), 16)
        self.assertTrue(all(count == 4 for count in by_prefix.values()))

        self.assertEqual(
            [it["question_id"] for it in fast64],
            [it["question_id"] for it in session_bench_eval.select_fast64_subset(items, stage="confirm")],
        )

        fast20 = session_bench_eval.select_fast64_subset(items, stage="fast20")
        self.assertEqual(len(fast20), 20)
        self.assertTrue(all(it["split"] == "blind_holdout" for it in fast20))
        self.assertTrue({it["question_id"] for it in fast20}.issubset({it["question_id"] for it in fast64}))
        self.assertEqual(len({it["prefix_id"] for it in fast20}), 5)

        with self.assertRaises(ValueError):
            session_bench_eval.select_fast64_subset([], stage="confirm")
        with self.assertRaises(ValueError):
            session_bench_eval.select_fast64_subset(items[:10], stage="confirm")

    def test_fast64_gate_rules_and_error_attribution(self):
        dataset = _make_fast64_numeric_dataset(64)
        exact = [{"question_id": it["question_id"], "response": _fast64_good_response(it)} for it in dataset]

        cand_ok = [dict(r) for r in exact]
        cand_ok[0]["response"] = _fast64_wrong_response(dataset[0])
        rep_fast = session_bench_eval.evaluate_pair(
            dataset, exact, cand_ok, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertTrue(rep_fast["gate_pass"], rep_fast["gates"])
        self.assertEqual(rep_fast["telemetry"]["new_format_errors"], 0)
        self.assertEqual(rep_fast["telemetry"]["new_8gram_loops"], 0)
        self.assertNotIn("category_ci95_pass", rep_fast["gates"])
        self.assertNotIn("depth_ci95_pass", rep_fast["gates"])

        cand_low = [dict(r) for r in exact]
        cand_low[0]["response"] = _fast64_wrong_response(dataset[0])
        cand_low[1]["response"] = _fast64_wrong_response(dataset[1])
        rep_low = session_bench_eval.evaluate_pair(
            dataset, exact, cand_low, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertFalse(rep_low["gate_pass"])
        self.assertFalse(rep_low["gates"]["delta_acc_pass"])

        cand_fmt = [dict(r) for r in exact]
        cand_fmt[0]["response"] = "not valid json"
        rep_fmt = session_bench_eval.evaluate_pair(
            dataset, exact, cand_fmt, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertFalse(rep_fmt["gate_pass"])
        self.assertEqual(rep_fmt["telemetry"]["new_format_errors"], 1)
        self.assertFalse(rep_fmt["gates"]["zero_new_format_errors"])

        exact_bad_fmt = [dict(r) for r in exact]
        exact_bad_fmt[0]["response"] = "not valid json"
        rep_same_fmt = session_bench_eval.evaluate_pair(
            dataset, exact_bad_fmt, cand_fmt, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertEqual(rep_same_fmt["telemetry"]["new_format_errors"], 0)
        self.assertTrue(rep_same_fmt["gate_pass"], rep_same_fmt["gates"])

        cand_loop = [dict(r) for r in exact]
        cand_loop[0]["response"] = _fast64_loop_text() + " " + _fast64_good_response(dataset[0])
        rep_loop = session_bench_eval.evaluate_pair(
            dataset, exact, cand_loop, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertFalse(rep_loop["gate_pass"])
        self.assertEqual(rep_loop["telemetry"]["new_8gram_loops"], 1)
        self.assertFalse(rep_loop["gates"]["zero_new_8gram_loops"])

        exact_loop = [dict(r) for r in exact]
        exact_loop[0]["response"] = _fast64_loop_text() + " " + _fast64_good_response(dataset[0])
        rep_same_loop = session_bench_eval.evaluate_pair(
            dataset, exact_loop, cand_loop, bootstrap_n=200, seed=42, profile="fast64"
        )
        self.assertEqual(rep_same_loop["telemetry"]["new_8gram_loops"], 0)
        self.assertTrue(rep_same_loop["gate_pass"], rep_same_loop["gates"])

    def test_fast20_early_stop_and_emit_subset_cli(self):
        manifest_path = Path(__file__).resolve().parent.parent / "tools" / "session_bench_manifest.json"
        dataset = _make_fast64_numeric_dataset(20)
        exact = [{"question_id": it["question_id"], "response": _fast64_good_response(it)} for it in dataset]
        cand_stop = [dict(r) for r in exact]
        for idx in range(3):
            cand_stop[idx]["response"] = _fast64_wrong_response(dataset[idx])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_path = root / "ds.jsonl"
            ex_path = root / "ex.jsonl"
            ca_path = root / "ca.jsonl"
            out_path = root / "report.json"
            sub_path = root / "subset.jsonl"

            ds_path.write_text("".join(json.dumps(r) + "\n" for r in dataset), encoding="utf-8")
            ex_path.write_text("".join(json.dumps(r) + "\n" for r in exact), encoding="utf-8")
            ca_path.write_text("".join(json.dumps(r) + "\n" for r in cand_stop), encoding="utf-8")

            rc_stop = session_bench_eval.main([
                "--dataset", str(ds_path),
                "--exact", str(ex_path),
                "--candidate", str(ca_path),
                "--profile", "fast64",
                "--stage", "fast20",
                "--bootstrap", "100",
                "--output", str(out_path),
            ])
            self.assertEqual(rc_stop, 1)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["fast_stop"])
            self.assertFalse(report["gate_pass"])

            ca_path.write_text("".join(json.dumps(r) + "\n" for r in exact), encoding="utf-8")
            rc_ok = session_bench_eval.main([
                "--dataset", str(ds_path),
                "--exact", str(ex_path),
                "--candidate", str(ca_path),
                "--profile", "fast64",
                "--stage", "fast20",
                "--bootstrap", "100",
                "--fail-on-gate",
                "--output", str(out_path),
            ])
            self.assertEqual(rc_ok, 0)
            self.assertFalse(json.loads(out_path.read_text(encoding="utf-8"))["fast_stop"])

            # Single-item regression in fast20 (b=1, c=0 => delta_acc=-0.05) still passes fast20 with --fail-on-gate
            # because fast20 only checks early-stop criteria (b - c < 3, 0 new format/tool/loop errors).
            cand_one = [dict(r) for r in exact]
            cand_one[0]["response"] = _fast64_wrong_response(dataset[0])
            ca_path.write_text("".join(json.dumps(r) + "\n" for r in cand_one), encoding="utf-8")
            rc_one = session_bench_eval.main([
                "--dataset", str(ds_path),
                "--exact", str(ex_path),
                "--candidate", str(ca_path),
                "--profile", "fast64",
                "--stage", "fast20",
                "--bootstrap", "100",
                "--fail-on-gate",
                "--output", str(out_path),
            ])
            self.assertEqual(rc_one, 0)
            rep_one = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(rep_one["fast_stop"])
            self.assertTrue(rep_one["gate_pass"])

            # New tool_call error fails fast64 confirm and triggers fast_stop in fast20.
            tc_ds = _make_fast64_numeric_dataset(20)
            tc_ds[0]["category"] = "structured_synth"
            tc_ds[0]["ground_truth"] = {
                "synth_kind": "tool_call",
                "tool": "read_file",
                "required_args": {"path": "foo.rs"},
                "path_keys": ["path"],
            }
            tc_exact = [
                {
                    "question_id": it["question_id"],
                    "response": (
                        json.dumps({"tool": "read_file", "args": {"path": "foo.rs"}})
                        if idx == 0
                        else _fast64_good_response(it)
                    ),
                }
                for idx, it in enumerate(tc_ds)
            ]
            tc_cand = [dict(r) for r in tc_exact]
            tc_cand[0]["response"] = json.dumps({"tool": "read_file", "args": {"path": "bar.rs"}})
            rep_tc = session_bench_eval.evaluate_pair(
                tc_ds, tc_exact, tc_cand, bootstrap_n=100, seed=42, profile="fast64", stage="fast20"
            )
            self.assertEqual(rep_tc["telemetry"]["new_tool_call_errors"], 1)
            self.assertTrue(rep_tc["fast_stop"])
            self.assertFalse(rep_tc["gate_pass"])

            # Non-blind_holdout rows in a 20-item fast20 dataset are rejected fail-closed.
            cal_ds = [dict(r, split="calibration") for r in dataset]
            cal_path = root / "cal.jsonl"
            cal_path.write_text("".join(json.dumps(r) + "\n" for r in cal_ds), encoding="utf-8")
            with self.assertRaises(ValueError):
                session_bench_eval.main([
                    "--dataset", str(cal_path),
                    "--exact", str(ex_path),
                    "--candidate", str(ex_path),
                    "--profile", "fast64",
                    "--stage", "fast20",
                ])

            rc_emit = session_bench_eval.main([
                "--dataset", str(manifest_path),
                "--stage", "confirm",
                "--emit-subset", str(sub_path),
            ])
            self.assertEqual(rc_emit, 0)
            emitted = [json.loads(line) for line in sub_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(emitted), 64)

    def test_recovery_rate_and_zero_exact_baseline_fail_closed(self):
        dataset = _make_fast64_numeric_dataset(20)
        exact_ok = [{"question_id": it["question_id"], "response": _fast64_good_response(it)} for it in dataset]
        cand_19 = [
            {
                "question_id": it["question_id"],
                "response": _fast64_wrong_response(it) if idx == 0 else _fast64_good_response(it),
            }
            for idx, it in enumerate(dataset)
        ]
        rep_ok = session_bench_eval.evaluate_pair(
            dataset, exact_ok, cand_19, bootstrap_n=100, seed=42, profile="fast64", stage="confirm"
        )
        self.assertTrue(rep_ok["overall"]["exact_baseline_valid"])
        self.assertAlmostEqual(rep_ok["overall"]["recovery_rate"], 0.95, places=6)

        exact_zero = [{"question_id": it["question_id"], "response": _fast64_wrong_response(it)} for it in dataset]
        rep_zero = session_bench_eval.evaluate_pair(
            dataset, exact_zero, exact_ok, bootstrap_n=100, seed=42, profile="fast64", stage="confirm"
        )
        self.assertFalse(rep_zero["overall"]["exact_baseline_valid"])
        self.assertIsNone(rep_zero["overall"]["recovery_rate"])


if __name__ == "__main__":
    unittest.main()
