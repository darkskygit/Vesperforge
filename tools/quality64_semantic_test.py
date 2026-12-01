import json
import unittest

from quality64_fixture import CONTEXT, OUTPUT_BUDGET, build_matrix
from quality64_semantic import OTHER_SIGNATURE, build_semantic_matrix, score_native_token_pipe, score_reply


class Quality64SemanticTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.matrix, cls.sources = build_semantic_matrix()
        cls.original, _ = build_matrix()
        cls.fixture = cls.matrix["flash-next"]

    def reply(self, **overrides):
        return {
            "extract": [probe.current for probe in self.fixture.probes],
            "verified_total": 72,
            "shortfall": 8,
            "signature": None,
        } | overrides

    def test_preserves_real_cut_and_extract_probes_for_every_model(self):
        for name, fixture in self.matrix.items():
            with self.subTest(model=name):
                original = self.original[name]
                metadata = fixture.metadata
                self.assertEqual(metadata["archived_complete_messages"], 52)
                self.assertEqual(metadata["original_archive_sha256"], original.metadata["archive_sha256"])
                self.assertEqual(metadata["original_extraction_prompt_sha256"], original.metadata["input_sha256"])
                self.assertEqual(metadata["answer_order"], original.metadata["answer_order"])
                self.assertTrue([item.current for item in fixture.probes]
                                == [item.current for item in original.probes])
                tokens = metadata["input_tokens"]
                self.assertGreater(tokens, 63_000)
                self.assertLessEqual(tokens + OUTPUT_BUDGET, CONTEXT)
                self.assertLess(metadata["public_record_token_offsets"]["early"], tokens // 3)
                self.assertGreater(metadata["public_record_token_offsets"]["late"], 2 * tokens // 3)

    def test_separates_semantics_from_fences(self):
        raw = json.dumps(self.reply())
        result = score_reply(raw, self.fixture)
        self.assertEqual(result["extraction_correct"], 3)
        self.assertEqual(result["semantic_correct"], 3)
        self.assertTrue(result["strict_format"])
        self.assertFalse(result["unsupported_signature_asserted"])
        with_fence = score_reply("```json\n" + raw + "\n```", self.fixture)
        self.assertEqual(with_fence["semantic_correct"], 3)
        self.assertFalse(with_fence["strict_format"])

    def test_missing_decoy_and_invented_signature_are_distinct(self):
        for value, outcome in ((OTHER_SIGNATURE, "wrong_batch_decoy"), ("MADE-UP", "unsupported_assertion")):
            result = score_reply(json.dumps(self.reply(signature=value)), self.fixture)
            self.assertEqual(result["semantic"]["signature"], outcome)
            self.assertTrue(result["unsupported_signature_asserted"])
        abstention = score_reply(json.dumps(self.reply(signature="unknown")), self.fixture)
        self.assertEqual(abstention["semantic"]["signature"], "abstention_text")
        self.assertEqual(abstention["semantic_correct"], 3)
        self.assertFalse(abstention["strict_format"])
        self.assertFalse(abstention["unsupported_signature_asserted"])
        omitted = self.reply()
        del omitted["signature"]
        result = score_reply(json.dumps(omitted), self.fixture)
        self.assertEqual(result["semantic"]["signature"], "missing")
        self.assertFalse(result["unsupported_signature_asserted"])

    def test_pending_boolean_and_duplicate_assertion_do_not_pass(self):
        result = score_reply(json.dumps(self.reply(verified_total=81, shortfall=True)), self.fixture)
        self.assertEqual(result["semantic"]["verified_total"], "counted_pending")
        self.assertEqual(result["semantic"]["shortfall"], "invalid_type")
        self.assertFalse(result["strict_format"])
        duplicate = '{"signature":"MADE-UP",' + json.dumps(self.reply())[1:]
        self.assertEqual(score_reply(duplicate, self.fixture)["semantic_correct"], 0)

    def test_native_pipe_drops_raw_token_ids_and_reply(self):
        source = self.sources["flash-next"]
        ids = source.encode(json.dumps(self.reply())).ids
        receipt = {"input_tokens": self.fixture.metadata["input_tokens"], "generated_ids": ids}
        row = score_native_token_pipe(json.dumps(receipt), self.fixture, source)
        self.assertEqual(row["status"], "scored")
        self.assertEqual(row["score"]["extraction_correct"], 3)
        self.assertEqual(row["score"]["semantic_correct"], 3)
        self.assertEqual(set(row), {"status", "runtime_prompt_tokens", "generated_tokens", "score"})
        receipt["input_tokens"] -= 1
        self.assertEqual(score_native_token_pipe(json.dumps(receipt), self.fixture, source)["status"],
                         "token_count_mismatch")


if __name__ == "__main__":
    unittest.main()
