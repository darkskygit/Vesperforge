from contextlib import redirect_stdout
import ctypes
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import long_quality as quality


class LongQualityTests(unittest.TestCase):

    def test_all_fixture_lengths_and_probe_depths(self):
        source = quality.Fixtures(quality.BASE_MODEL)
        for size, target in quality.TARGETS.items():
            with self.subTest(size=size):
                fixture = source.make(size)
                self.assertEqual(fixture.metadata["input_tokens"], target)
                self.assertEqual(len(fixture.probes), 6)
                self.assertEqual(len({probe.key for probe in fixture.probes}), 6)
                self.assertEqual(len(fixture.metadata["probe_token_offsets"]), 5)
                for label, offset in fixture.metadata["probe_token_offsets"].items():
                    self.assertAlmostEqual(offset / target, int(label[-2:]) / 100, delta=0.02)
                self.assertEqual(quality.digest(fixture.prompt.encode()), fixture.metadata["input_sha256"])

    def test_scoring_and_reply_disposal(self):
        fixture = quality.Fixtures(quality.BASE_MODEL).make("short")
        answers = [probe.current for probe in fixture.probes]
        reply = json.dumps({
            "choices": [{"text": json.dumps(answers), "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8192, "completion_tokens": 36},
        }).encode()

        with patch.object(quality, "request", return_value=(200, reply)):
            result = quality.completion(18567, "test", fixture, 10)
        self.assertEqual(result["score"]["correct"], 6)
        self.assertTrue(result["score"]["strict_format"])
        self.assertNotIn("VX-", json.dumps(result))

        guesses = answers.copy()
        guesses[0] = fixture.probes[0].retired
        guesses[2] = fixture.probes[2].neighbor
        score = quality.score(json.dumps(guesses), fixture.probes)
        self.assertEqual(score["correct"], 4)
        self.assertEqual(list(score["probes"].values())[0], "retired_decoy")
        self.assertEqual(list(score["probes"].values())[2], "near_key_decoy")
        fenced = quality.score("```json\n" + json.dumps(answers) + "\n```", fixture.probes)
        self.assertEqual(fenced["correct"], 6)
        self.assertFalse(fenced["strict_format"])

    def test_real_fixtures_and_native_pipe_score(self):
        source = quality.Fixtures(quality.BASE_MODEL)
        for size, messages, end, tokens in (
                ("200k", 224, "tool", 200505), ("1m", 463, "user", 995746)):
            with self.subTest(size=size):
                fixture = quality.build_real(
                    source, quality.EXPERIMENT, quality.digest, quality.Fixture, size
                )
                meta = fixture.metadata
                self.assertEqual(meta["historical_complete_messages"], messages)
                self.assertEqual(meta["historical_ending_role"], end)
                self.assertEqual(meta["input_tokens"], tokens)
                self.assertEqual(set(meta["probe_positions"]), {"early", "middle", "late"})
                anchors = {lookup.anchor for lookup in fixture.probes}
                self.assertEqual(len(anchors), 3)
                expected = json.dumps([lookup.current for lookup in fixture.probes])
                ids = source.encode(expected).ids
                raw = json.dumps({"input_tokens": tokens, "generated_ids": ids}).encode("ascii")
                result = quality.score_native(raw, fixture, source)
                self.assertEqual(result["score"]["correct"], 3)
                self.assertTrue(result["score"]["strict_format"])
                self.assertNotIn("generated_ids", result)
                for anchor_text in anchors:
                    self.assertNotIn(anchor_text, json.dumps(meta))

    def test_mismatched_or_cached_input_is_unscored(self):
        fixture = quality.Fixture("synthetic", (), {"input_tokens": 100})
        for tokens, cached, reason in ((99, 0, "token_count_mismatch"), (100, 1, "cached_input")):
            reply = json.dumps({
                "choices": [{"text": "sample", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 1,
                          "prompt_tokens_details": {"cached_tokens": cached}},
            }).encode()
            with patch.object(quality, "request", return_value=(200, reply)):
                result = quality.completion(18567, "test", fixture, 10)
            self.assertEqual(result["status"], reason)
            self.assertNotIn("score", result)
            self.assertNotIn("sample", json.dumps(result))

    def test_resume_skips_recorded_cells(self):
        def make(size):
            return quality.Fixture("synthetic", (), {"size": size, "input_tokens": quality.TARGETS[size]})

        def run(backend, size, fixtures, args, directory, short_control):
            return {"engine": backend, "size": size, "status": "scored"}

        quality.RESULTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".test-", dir=quality.RESULTS) as scratch:
            with (patch.object(quality, "RESULTS", Path(scratch)),
                  patch.object(quality, "build_real",
                               side_effect=lambda source, root, digest, fixture, size: make(size)),
                  patch.object(quality, "runtime_info", return_value={"version": "test"}),
                  patch.object(quality, "run_reference", side_effect=run) as backend,
                  redirect_stdout(io.StringIO())):
                with patch.object(sys, "argv", ["long_quality.py", "run", "--engine", "omlx",
                                               "--size", "200k"]):
                    self.assertEqual(quality.main(), 0)
                pointer = json.loads((Path(scratch) / "current.json").read_bytes())
                report = Path(scratch) / pointer["report"]
                with patch.object(sys, "argv", ["long_quality.py", "run", "--engine", "omlx",
                                               "--resume", str(report)]):
                    self.assertEqual(quality.main(), 0)
            self.assertEqual([call.args[:2] for call in backend.call_args_list],
                             [("omlx", "200k"), ("omlx", "1m")])
            self.assertFalse(backend.call_args_list[0].kwargs["short_control"])
            self.assertFalse(backend.call_args_list[1].kwargs["short_control"])
            self.assertEqual(len(json.loads(report.read_bytes())["results"]), 2)

    def test_darwin_memory_and_known_context_limit(self):
        self.assertEqual(ctypes.sizeof(quality.Footprint.Info), 296)
        self.assertEqual(quality.Footprint.Info.lifetime_peak.offset, 240)
        memory = quality.Footprint(os.getpid())
        memory.sample()
        self.assertGreater(memory.values["lifetime_physical_footprint_peak_bytes"], 0)
        absent = quality.known_context_limit("tensorfold", "200k", quality.identity(quality.BASE_MODEL))
        self.assertIsNone(absent)
        unavailable = quality.known_context_limit("tensorfold", "1m", quality.identity(quality.LONG_MODEL))
        self.assertEqual(unavailable["status"], "unsupported")
        self.assertFalse(unavailable["rerun"])


if __name__ == "__main__":
    unittest.main()
