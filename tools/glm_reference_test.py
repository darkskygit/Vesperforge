import unittest

from glm_reference import NATIVE, prepare_cases, score_case, score_cutoff, verdict


class GLMReferenceChecks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cases = prepare_cases(NATIVE)

    def test_preregistered_template_and_expanded_tokens(self):
        expected = {"short_text": 31, "image_ab": 75, "image_ba": 75, "64k": 64040, "semantic": 64122}
        self.assertEqual({key: len(case.ids) for key, case in self.cases.items()}, expected)
        ab, ba = self.cases["image_ab"], self.cases["image_ba"]
        self.assertEqual(ab.metadata["prompt_sha256"], ba.metadata["prompt_sha256"])
        self.assertEqual(ab.metadata["model_ids_sha256"], ba.metadata["model_ids_sha256"])
        self.assertEqual(ab.metadata["image_file_sha256"], list(reversed(ba.metadata["image_file_sha256"])))

    def test_short_scoring_only_counts_final_visible_array(self):
        case = self.cases["image_ab"]
        correct = score_case('<think>["blue", "red"]</think>Final: ["Red", " BLUE "]', case)
        self.assertEqual(correct["correct"], 2)
        self.assertFalse(correct["strict_format"])
        wrong = score_case('<think>["red", "blue"]</think>["blue", "red"]', case)
        self.assertEqual(wrong["correct"], 0)

    def test_exact_token_cutoff_keeps_open_reasoning_unscored(self):
        import json
        from quality64_semantic import ADDED, INITIAL, TARGET, build_semantic_matrix

        matrix, sources = build_semantic_matrix()
        fixture, source = matrix["glm53"], sources["glm53"]
        close = source.tokenizer.token_to_id("</think>")
        self.assertEqual(close, 154842)
        self.assertTrue(fixture.prompt.endswith("<think>"))
        prelude = [source.encode(" note").ids[0]] * 140
        answer = json.dumps({"extract": [probe.current for probe in fixture.probes],
                             "verified_total": INITIAL + ADDED,
                             "shortfall": TARGET - INITIAL - ADDED, "signature": None})
        generated = prelude + [close] + source.encode(answer).ids
        scored = score_cutoff(generated, len(generated), "stop", fixture, source)
        self.assertEqual(scored["first_close_token"], 141)
        self.assertEqual(scored["at_120"]["tokens_observed"], 120)
        self.assertFalse(scored["at_120"]["closed_reasoning"])
        self.assertEqual(scored["at_120"]["visible_characters"], 0)
        self.assertEqual(scored["final"]["score"]["semantic_correct"], 3)

    def test_missing_or_different_render_does_not_pass(self):
        case = self.cases["image_ab"]
        meta = case.metadata
        generation = {"event": "generate", "ids_sha256": meta["model_ids_sha256"],
                      "prompt_tokens": meta["model_prompt_tokens"]}
        vision = {"event": "vision", "raw_prompt_sha256": meta["prompt_sha256"],
                  "ids_sha256": meta["model_ids_sha256"],
                  "image_rgb_sha256": meta["image_rgb_sha256"], "grids": meta["image_grids_thw"]}
        self.assertTrue(verdict(case, [vision, generation]))
        self.assertFalse(verdict(case, [generation]))
        self.assertFalse(verdict(case, [dict(vision, image_rgb_sha256=vision["image_rgb_sha256"][::-1]), generation]))
        self.assertFalse(verdict(case, [dict(vision, raw_prompt_sha256="different"), generation]))
        self.assertFalse(verdict(case, [vision, dict(generation, prompt_tokens=74)]))


if __name__ == "__main__":
    unittest.main()
