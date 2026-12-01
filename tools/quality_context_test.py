import copy
import json
from pathlib import Path
import tempfile
import unittest

from long_quality import Fixture, Probe, digest
from quality_context import SIZES, compare, load_fixtures, score_native_output, write_new_json


class QualityContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.fixtures = load_fixtures(SIZES)

    def test_fixture_identity_and_boundaries(self):
        expected = (7544, 15968, 31886, 65273)
        self.assertEqual(tuple(len(self.fixtures[size][1]) for size in SIZES), expected)
        for size in SIZES:
            with self.subTest(size=size):
                fixture, ids = self.fixtures[size]
                metadata = fixture.metadata
                self.assertTrue(metadata["input_sha256"] == digest(fixture.prompt.encode()))
                self.assertTrue(metadata["prompt_ids_sha256"] == digest(json.dumps(ids).encode()))
                self.assertEqual(metadata["archived_ending_role"], "tool")
                self.assertEqual(len(fixture.probes), 3)
                self.assertLessEqual(len(ids) + metadata["decode_limit"], metadata["max_context_tokens"])
                if size in ("16k", "32k"):
                    for key in ("early", "middle", "late"):
                        self.assertEqual(metadata["probe_positions"][key]["role"], "tool")
                elif size == "8k":
                    self.assertEqual(metadata["answer_order"], ["early", "middle", "absent"])
                    self.assertTrue(fixture.probes[-1].current == "MISSING")

    def test_score_sanitizes_transport_and_separates_format(self):
        probes = (Probe("present", "", "MINT-17", "", ""), Probe("absent", "", "MISSING", "", ""))
        fixture = Fixture("", probes, {"input_tokens": 7})
        output = '["MINT-17","MISSING"]'
        generated = self.source.encode("```json\n" + output + "\n```").ids
        payload = {"input_tokens": 7, "generated_ids": generated, "finish_reason": "eos",
                   "ignored": "SENSITIVE_GENERATION_SENTINEL"}
        row = score_native_output(json.dumps(payload), fixture, self.source)
        self.assertEqual(row["score"]["correct"], 2)
        self.assertFalse(row["score"]["strict_format"])
        self.assertEqual(row["finish_reason"], "eos")
        serialized = json.dumps(row)
        self.assertNotIn("MINT-17", serialized)
        self.assertNotIn("SENSITIVE_GENERATION_SENTINEL", serialized)
        payload["input_tokens"] = 8
        with self.subTest("count mismatch"):
            row = score_native_output(json.dumps(payload), fixture, self.source)
            self.assertEqual(row["status"], "token_count_mismatch")
            self.assertNotIn("score", row)

    def test_compare_rejects_a_lost_slot_even_if_total_matches(self):
        fixture = {"input_tokens": 7544, "answer_order": ["early", "middle", "absent"]}
        baseline = {
            "schema": 1,
            "fixtures": {"8k": fixture},
            "results": {"8k": {"status": "scored", "score": {
                "strict_format": True, "probes": {
                    "early": "wrong_value", "middle": "correct", "absent": "correct",
                },
            }}},
        }
        candidate = copy.deepcopy(baseline)
        score = candidate["results"]["8k"]["score"]
        score["strict_format"] = False
        score["probes"].update(early="correct", absent="wrong_value")
        result = compare(baseline, candidate)["8k"]
        self.assertEqual(result["status"], "regression")
        self.assertEqual(result["lost_slots"], [3])
        self.assertTrue(result["strict_format_lost"])
        self.assertEqual(result["baseline_correct"], result["candidate_correct"])
        candidate["fixtures"]["8k"]["input_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "different_input_or_checkpoint"):
            compare(baseline, candidate)

    def test_private_output_excludes_overwrites(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "report.json"
            write_new_json(file, {"score": 3})
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                write_new_json(file, {"score": 0})
            self.assertEqual(json.loads(file.read_bytes()), {"score": 3})


if __name__ == "__main__":
    unittest.main()
