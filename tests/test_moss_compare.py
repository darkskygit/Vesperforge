import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise unittest.SkipTest(f"optional image evaluation dependencies missing: {exc}")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from moss_compare import compare, edge_roi, visual_gate, visual_metrics


class MossCompareTest(unittest.TestCase):
    def setUp(self):
        self.lines = np.zeros((128, 128, 3))
        self.lines[12:116, 16:112:8] = 1

    def test_identical_images(self):
        for image in (self.lines, np.full((1, 4, 3), 0.5)):
            with self.subTest(shape=image.shape):
                report = visual_metrics(image, image)
                self.assertIsNone(report["psnr_db"])
                self.assertIsNone(report["edge_roi_psnr_db"])
                self.assertIsNone(report["block_p05_psnr_db"])
                self.assertEqual(report["mean_absolute_error"], 0)
                self.assertEqual(report["ssim"], 1)
                self.assertEqual(report["laplacian_energy_ratio"], 1)

    def test_weak_lines_and_ringing_fail_energy_gate(self):
        ref = self.lines * 0.7 + 0.15
        weak = self.lines * 0.63 + 0.15
        ringing = ref - (np.roll(self.lines, 1, axis=1) + np.roll(self.lines, -1, axis=1)) * 0.1
        for output, limit, check in ((weak, 0.95, self.assertLess), (ringing, 1.05, self.assertGreater)):
            report = visual_metrics(ref, output)
            check(report["laplacian_energy_ratio"], limit)
            self.assertLess(report["edge_roi_psnr_db"], report["psnr_db"])
            self.assertFalse(visual_gate(report)["passes"])

    def test_new_edges_on_flat_reference_fail_energy_gate(self):
        report = visual_metrics(np.zeros_like(self.lines), self.lines)
        self.assertIsNone(report["laplacian_energy_ratio"])
        self.assertFalse(visual_gate(report)["passes"])

    def test_roi_has_exact_size_and_deterministic_ties(self):
        gradient = np.ones((5, 5))
        gradient[-1, -1] = 2
        np.testing.assert_array_equal(edge_roi(gradient), [24, 0, 1])

    def test_worst_block_coordinates_and_partial_tile(self):
        ref = np.zeros((79, 127, 3))
        candidate = ref.copy()
        candidate[64:, 64:] = 0.5
        metrics = visual_metrics(ref, candidate)
        self.assertAlmostEqual(metrics["block_p05_psnr_db"], -10 * np.log10(0.25))
        self.assertEqual(metrics["worst_block"], {
            "x": 64, "y": 64, "height": 15, "width": 63, "psnr_db": metrics["block_p05_psnr_db"],
        })
        self.assertLess(metrics["ssim"], 1)

    def test_relative_baseline_and_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            files = [directory / (name + ".png") for name in ("sequential", "paired", "candidate")]
            for path, offset in zip(files, (0, 1, 4), strict=True):
                Image.fromarray((40 + 160 * self.lines + offset).astype(np.uint8)).save(path)
            args = SimpleNamespace(reference=files[1], native=files[0],
                                   baseline_sequential=files[0], baseline_paired=files[1])
            self.assertTrue(compare(args)["gate"]["passes"])
            args.native = files[2]
            result = compare(args)
            self.assertFalse(result["gate"]["passes"])
            self.assertTrue(result["gate"]["checks"]["laplacian_energy_ratio"])
            self.assertFalse(result["gate"]["checks"]["edge_roi_psnr_db"])
            args.noise_multiplier = 5
            self.assertTrue(compare(args)["gate"]["passes"])

            script = Path(__file__).resolve().parents[1] / "tools" / "moss_compare.py"
            command = [sys.executable, str(script), "compare", "--reference", str(files[1]),
                       "--baseline-sequential", str(files[0]), "--baseline-paired", str(files[1]), "--gate"]
            for candidate, expected in ((files[0], 0), (files[2], 1)):
                completed = subprocess.run([*command, "--native", str(candidate)], capture_output=True)
                self.assertEqual(completed.returncode, expected, completed.stderr)
                self.assertEqual(json.loads(completed.stdout)["gate"]["passes"], expected == 0)

    def test_p05_uses_rank_across_tiles(self):
        ref = np.zeros((256, 384, 3))
        candidate = ref.copy()
        candidate[:64, :64] = 0.50
        candidate[:64, 64:128] = 0.25
        report = visual_metrics(ref, candidate)
        self.assertAlmostEqual(report["worst_block"]["psnr_db"], -10 * np.log10(0.5 ** 2))
        self.assertAlmostEqual(report["block_p05_psnr_db"], -10 * np.log10(0.25 ** 2))

    def test_clean_baseline_preserves_exact_floors(self):
        baseline = visual_metrics(self.lines, self.lines)
        altered = self.lines * 0.99
        gate = visual_gate(visual_metrics(self.lines, altered), baseline)
        self.assertTrue(gate["checks"]["laplacian_energy_ratio"])
        self.assertFalse(gate["checks"]["psnr_db"])
        self.assertIsNone(gate["limits"]["psnr_db"])


if __name__ == "__main__":
    unittest.main()
