import json
import unittest

from quality64 import compare, eos_ids, native_scores
from quality64_fixture import CONTEXT, MODELS, OUTPUT_BUDGET, build_matrix


class Quality64Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.matrix, cls.sources = build_matrix()

    def test_shared_source_and_complete_boundary(self):
        metadata = [fixture.metadata for fixture in self.matrix.values()]
        self.assertEqual(len({entry["archive_sha256"] for entry in metadata}), 1)
        for fixture in self.matrix.values():
            with self.subTest(model=fixture.metadata["model"]):
                info = fixture.metadata
                self.assertEqual(info["archived_complete_messages"], 52)
                self.assertEqual(info["archived_ending_role"], "tool")
                self.assertLessEqual(info["input_tokens"] + OUTPUT_BUDGET, CONTEXT)
                self.assertGreater(info["input_tokens"], 63_000)
                self.assertEqual(info["answer_order"], ["middle", "early", "late"])
                self.assertEqual(len({probe.current for probe in fixture.probes}), 3)
        expected = [p.current for p in self.matrix["flash-next"].probes]
        for fixture in self.matrix.values():
            self.assertEqual([p.current for p in fixture.probes], expected)

    def test_tokenizers_and_eos(self):
        checkpoints = {name: fixture.metadata["checkpoint"] for name, fixture in self.matrix.items()}
        self.assertEqual(checkpoints["flash-next"]["tokenizer_sha256"],
                         checkpoints["qwen27"]["tokenizer_sha256"])
        self.assertNotEqual(checkpoints["flash-next"]["tokenizer_sha256"],
                            checkpoints["glm53"]["tokenizer_sha256"])
        self.assertEqual(self.matrix["flash-next"].metadata["input_sha256"],
                         self.matrix["qwen27"].metadata["input_sha256"])
        for name, path in MODELS.items():
            source = self.sources[name]
            self.assertGreater(len(eos_ids(path, source)), 0)
            self.assertEqual(len(source.encode(self.matrix[name].prompt).ids),
                             self.matrix[name].metadata["input_tokens"])

    def test_checkpoint_adapter_matches_installed_tokenizer(self):
        from transformers import AutoTokenizer

        marker = "TEMPLATE_CROSSCHECK_SENTINEL"
        for name, path in MODELS.items():
            with self.subTest(model=name):
                fixture = self.matrix[name]
                source = self.sources[name]
                prefix, suffix = source.render(marker).split(marker)
                content = fixture.prompt[len(prefix):len(fixture.prompt) - len(suffix)]
                reference = AutoTokenizer.from_pretrained(
                    str(path), local_files_only=True, trust_remote_code=False
                )
                rendered = reference.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False,
                    enable_thinking=False, add_generation_prompt=True,
                )
                # Boolean assertions keep source text and tokens out of failure output.
                self.assertTrue(rendered == fixture.prompt)
                self.assertTrue(reference.encode(rendered, add_special_tokens=False)
                                == source.encode(fixture.prompt).ids)

    def test_checker_metrics_and_control_comparison(self):
        fixture = self.matrix["flash-next"]
        payload = {
            "case": "text", "status": "scored", "runtime_prompt_tokens": fixture.metadata["input_tokens"],
            "generated_tokens": 25, "strict_format": True, "slot_correct": [True, False, True],
            "extra": "discarded",
        }
        native = native_scores(json.dumps(payload), fixture)
        self.assertEqual(native["score"]["correct"], 2)
        self.assertEqual(native["score"]["probes"]["early"], "wrong_value")
        self.assertNotIn("extra", native)
        baseline = native_scores(json.dumps(dict(payload, slot_correct=[True, True, True])), fixture)
        comparison = compare({"vesperforge": native, "omlx": baseline})
        self.assertEqual((comparison["vesperforge"], comparison["omlx"]), (2, 3))
        self.assertEqual(comparison["positions"]["early"], {"vesperforge": False, "omlx": True})

    def test_qwen_followup_scoring_and_original_evidence(self):
        from quality64_followup import build_followup, score_answer

        fixtures, _ = build_followup()
        short, long = fixtures["short"], fixtures["64k"]
        self.assertEqual(short.metadata["question_sha256"], long.metadata["question_sha256"])
        self.assertEqual(short.metadata["archive_sha256"], long.metadata["archive_sha256"])
        self.assertLess(short.metadata["input_tokens"], 1000)
        self.assertGreater(long.metadata["input_tokens"], 64_000)
        values = [probe.current for probe in long.probes]
        conclusion = "same" if values[1].casefold() == values[2].casefold() else "different"
        answer = "\n".join(f"{label}: {value}" for label, value in zip("ABC", values))
        answer += f"\nConclusion: {conclusion}\nReceipt: not recorded"
        grade = score_answer(answer, long.probes)
        self.assertEqual(grade["fields_present"], 3)
        self.assertEqual(grade["conclusion"], "correct")
        self.assertEqual(grade["missing_receipt"], "abstained")
        self.assertTrue(grade["quality_pass"])

        bad = score_answer(answer.replace("not recorded", "receipt-X99"), long.probes)
        self.assertEqual(bad["missing_receipt"], "unsupported_claim")
        self.assertFalse(bad["quality_pass"])

        hidden = score_answer("<think>" + answer + "</think>I did not find them.", long.probes)
        self.assertEqual(hidden["fields_present"], 0)
        self.assertFalse(hidden["quality_pass"])

        undecided = score_answer(answer.replace(f"Conclusion: {conclusion}",
                                               "Conclusion: unsure whether same or different"), long.probes)
        self.assertEqual(undecided["conclusion"], "unresolved")
        self.assertFalse(undecided["quality_pass"])

    def test_checker_rejects_wrong_input_count(self):
        fixture = self.matrix["flash-next"]
        payload = {
            "case": "text", "status": "scored", "runtime_prompt_tokens": 60_000,
            "generated_tokens": 25, "strict_format": True, "slot_correct": [True, True, True],
        }
        outcome = native_scores(json.dumps(payload), fixture)
        self.assertEqual(outcome["status"], "token_count_mismatch")
        self.assertNotIn("score", outcome)


if __name__ == "__main__":
    unittest.main()
