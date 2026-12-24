import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = Image = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import image_quality_gate as gate


class ManifestTest(unittest.TestCase):
    def test_public_manifest_has_two_cases_in_each_category(self):
        cases = gate.load_manifest(gate.MANIFEST)
        categories = [case["category"] for case in cases]
        self.assertEqual(len(cases), 16)
        self.assertEqual({name: categories.count(name) for name in categories}, dict.fromkeys((
            "portrait_hands", "english_text", "chinese_text", "count_color_position",
            "fine_texture", "gradient_low_light", "illustration_lines", "long_prompt",
        ), 2))
        self.assertEqual(len({case["seed"] for case in cases}), 16)
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["expected_text"] is not None, case["category"].endswith("_text"))
                if case["expected_text"]:
                    self.assertTrue(all(word in case["prompt"] for word in case["expected_text"].split()))
                if case["category"] == "long_prompt":
                    self.assertGreaterEqual(len(case["prompt"].split()), 80)

    def test_manifest_rejects_unsafe_or_incomplete_cases(self):
        good = {"id": "a", "category": "c", "prompt": "p", "expected_text": None, "seed": 1}
        for change in ({"id": "../a"}, {"seed": True}, {"seed": -1}, {"prompt": " "},
                       {"expected_text": ""}, {"extra": 1}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "manifest.json"
                path.write_text(json.dumps({"schema_version": 1, "cases": [good | change]}))
                with self.assertRaises(ValueError):
                    gate.load_manifest(path)


class StatisticsTest(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_brackets_the_mean(self):
        values = [float(value) for value in range(16)]
        stats = gate.summarize(values)
        self.assertEqual(stats, gate.summarize(values))
        self.assertEqual((stats["n"], stats["mean"], stats["min"], stats["max"]), (16, 7.5, 0, 15))
        self.assertAlmostEqual(stats["p95"], 14.25)
        self.assertAlmostEqual(stats["p05"], 0.75)
        # The normal approximation gives 7.5 +/- 1.96 * 4.61 / 4.
        self.assertAlmostEqual(stats["lb95"], 5.24, delta=0.25)
        self.assertAlmostEqual(stats["ub95"], 9.76, delta=0.25)
        constant = gate.summarize([2.0] * 16)
        self.assertEqual((constant["lb95"], constant["ub95"]), (2, 2))

    def test_character_accuracy_ignores_case_width_and_spacing(self):
        for expected, actual, accuracy in (
            ("OPEN ALL NIGHT", "Open all\nnight", 1), ("城市书店 CITY", "城市书店\nＣＩＴＹ", 1),
            ("平安茶馆", "平安荼馆", 0.75), ("OPEN", "", 0), ("OPEN", "OPENED", 4 / 6),
        ):
            with self.subTest(expected=expected, actual=actual):
                self.assertAlmostEqual(gate.character_accuracy(expected, actual), accuracy)

    def test_ocr_counts_flips_in_both_directions(self):
        rows = [{"id": str(index), "expected_text": "AB", "metrics": {}} for index in range(4)]
        texts = ["AB", "AC", "AC", "AB", "AB", "AB", "", "A"]
        result = gate.add_ocr(rows, Path("r"), Path("c"), lambda jobs: texts[:len(jobs)])
        self.assertEqual(result, {"cases": 4, "reference_correct": 2, "candidate_correct": 2,
                                  "correct_to_wrong": 1, "wrong_to_correct": 1})
        self.assertEqual(rows[0]["metrics"]["ocr_accuracy_delta"], -0.5)

    def test_lpips_requirement_fails_without_the_package(self):
        with mock.patch.dict(sys.modules, {"lpips": None}):
            with self.assertRaisesRegex(RuntimeError, "packages"):
                gate.load_lpips()

    def test_lpips_loads_only_the_named_and_verified_local_files(self):
        current, old = "alexnet-owt-7be5be79.pth", "alexnet-owt-4df8aa71.pth"
        linear = b"linear weights"
        for case, cached, digest, message in (
            ("empty cache", None, None, "needs the AlexNet weights alexnet-owt-7be5be79"),
            ("old file", old, None, "needs the AlexNet weights alexnet-owt-7be5be79"),
            ("changed linear weights", current, "0" * 64, "unknown AlexNet linear weights"),
            ("valid", current, hashlib.sha256(linear).hexdigest(), None),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "checkpoints").mkdir()
                (root / "weights/v0.1").mkdir(parents=True)
                (root / "weights/v0.1/alex.pth").write_bytes(linear)
                if cached:
                    (root / "checkpoints" / cached).touch()
                torch, vision, package = mock.Mock(), mock.Mock(), mock.Mock(__file__=str(root / "__init__.py"))
                torch.hub.get_dir.return_value = directory
                vision.models.AlexNet_Weights.IMAGENET1K_V1.url = f"https://example.com/models/{current}"

                def build(**_):
                    # Match the hub loader, which downloads the named file when it is absent.
                    if not (root / "checkpoints" / current).is_file():
                        torch.hub.download_url_to_file()
                    return mock.DEFAULT

                package.LPIPS.side_effect = build
                loaded = package.LPIPS.return_value.eval.return_value.load_state_dict.return_value
                loaded.unexpected_keys, loaded.missing_keys = [], ["net.slice1.0.weight", "lins.0.model.1.weight"]
                modules = {"lpips": package, "torch": torch, "torchvision": vision}
                with mock.patch.dict(sys.modules, modules), \
                        mock.patch.object(gate, "LPIPS_LINEAR_SHA256", digest):
                    if message is None:
                        gate.load_lpips()
                        self.assertEqual(torch.load.call_args.args[0].read(), linear)
                    else:
                        with self.assertRaisesRegex(RuntimeError, message):
                            gate.load_lpips()
                        package.LPIPS.assert_not_called()
                        torch.load.assert_not_called()
                torch.hub.download_url_to_file.assert_not_called()


@unittest.skipIf(np is None, "NumPy and Pillow are not installed")
class ImageMetricsTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:128, :192]
        noise = np.random.default_rng(7).normal(0, 0.02, (128, 192, 3))
        base = np.stack((x / 192, y / 128, 0.5 + 0.3 * np.sin(x / 9)), axis=-1)
        self.ref = np.clip(base * 0.7 + 0.15 + noise, 0, 1)

    def test_ciede2000_matches_published_pairs(self):
        # Sharma, Wu and Dalal 2005, table 1.
        for first, second, expected in (
            ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
            ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
            ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
            ((50, 0, 0), (50, -1, 2), 2.3669),
            ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
            ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
            ((50, 2.5, 0), (73, 25, -18), 27.1492),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ):
            with self.subTest(first=first, second=second):
                self.assertAlmostEqual(float(gate.ciede2000(first, second)), expected, places=4)

    def test_lab_white_and_gray_are_neutral(self):
        np.testing.assert_allclose(gate.srgb_to_lab(np.ones(3)), [100, 0, 0], atol=1e-9)
        np.testing.assert_allclose(gate.srgb_to_lab(np.full(3, 0.18))[1:], [0, 0], atol=1e-9)

    def test_gaussian_mean_matches_direct_window_sum(self):
        kernel = np.exp(-((np.arange(11) - 5) ** 2) / 4.5)
        window = np.outer(kernel, kernel) / kernel.sum() ** 2
        result = gate.gaussian_mean(self.ref)
        self.assertEqual(result.shape, (118, 182, 3))
        np.testing.assert_allclose(result[3, 5], (self.ref[3:14, 5:16] * window[..., None]).sum((0, 1)))

    def test_identical_images_score_perfectly(self):
        metrics = gate.image_metrics(self.ref, self.ref)
        self.assertTrue(metrics["pixel_identical"])
        self.assertIsNone(metrics["psnr_db"])
        self.assertIsNone(metrics["worst_block_psnr_db"])
        self.assertIsNone(metrics["lpips"])
        self.assertEqual(metrics["delta_e00"], 0)
        for name in ("ssim", "ms_ssim", "sharpness_ratio", "grid16_ratio"):
            self.assertAlmostEqual(metrics[name], 1)

    def test_each_defect_moves_its_metric(self):
        blurred = (self.ref + np.roll(self.ref, 1, 0) + np.roll(self.ref, 1, 1)) / 3
        grid = self.ref.copy()
        grid[::16] += 0.03
        grid[:, ::16] += 0.03
        shifted = self.ref + np.array([0.04, 0, -0.04])
        block = self.ref.copy()
        block[64:, 128:] = 0.5
        clean, blur, tiled, tint, local = (
            gate.image_metrics(self.ref, np.clip(image, 0, 1))
            for image in (self.ref, blurred, grid, shifted, block)
        )
        self.assertLess(blur["sharpness_ratio"], 0.8)
        self.assertGreater(tiled["grid16_ratio"], 2)
        self.assertLess(blur["grid16_ratio"], 1.5)
        self.assertGreater(tint["delta_e00"], 2)
        self.assertGreater(clean["ssim"], blur["ssim"])
        self.assertEqual((local["worst_block"]["x"], local["worst_block"]["y"]), (128, 64))
        self.assertLess(local["worst_block_psnr_db"], local["psnr_db"])

    def test_grid_peak_is_defined_for_flat_images(self):
        flat = np.full((64, 64, 3), 0.5)
        self.assertEqual(gate.grid_peak(flat), 1)
        with self.assertRaisesRegex(ValueError, "at least 48 pixels"):
            gate.grid_peak(flat[:32, :32])

    def write_inputs(self, root):
        manifest = {"schema_version": 1, "cases": [
            {"id": name, "category": "sample", "prompt": "A sample", "expected_text": None, "seed": seed}
            for seed, name in enumerate(("clean", "mild", "severe"))
        ]}
        (root / "manifest.json").write_text(json.dumps(manifest))
        for side in ("reference", "candidate"):
            (root / side).mkdir()
            for seed, (name, level) in enumerate((("clean", 0), ("mild", 0.02), ("severe", 0.2))):
                noise = np.random.default_rng(seed).normal(0, level, self.ref.shape) if side == "candidate" else 0
                pixels = np.rint(np.clip(self.ref + noise, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(pixels).save(root / side / f"{name}.png")
                if name != "clean":
                    (root / side / f"{name}.json").write_text(json.dumps(
                        {"seconds": 20 if side == "reference" else 10, "seed": seed}))
        return ["--reference-dir", str(root / "reference"), "--candidate-dir", str(root / "candidate"),
                "--manifest", str(root / "manifest.json"), "--candidate-name", "sample v1",
                "--panel-size", "256"]

    def test_command_writes_deterministic_reports_with_worst_case_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = self.write_inputs(root)
            for name in ("first", "second"):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(gate.main([*command, "--output-dir", str(root / name)]), 0)
            for name in ("receipt.json", "summary.md", "comparison.png"):
                self.assertEqual((root / "first" / name).read_bytes(), (root / "second" / name).read_bytes())
            receipt = json.loads((root / "first/receipt.json").read_text())
            self.assertEqual([row["id"] for row in receipt["cases"]], ["severe", "mild", "clean"])
            self.assertEqual(receipt["lpips_status"], "not requested")
            self.assertIsNone(receipt["aggregate"]["lpips"])
            self.assertEqual(receipt["aggregate"]["psnr_db"]["max"], gate.PSNR_CAP_DB)
            self.assertEqual((receipt["aggregate"]["speedup"]["n"], receipt["aggregate"]["speedup"]["mean"]), (2, 2))
            self.assertIn("| clean | sample | n/a | n/a | identical |", (root / "first/summary.md").read_text())
            with Image.open(root / "first/comparison.png") as sheet:
                self.assertEqual(sheet.width, 3 * 256 + 4 * 12)
                self.assertGreater(sheet.height, 3 * 256 * 128 // 192)

    def test_evaluation_rejects_unpaired_inputs(self):
        for name, change, message in (
            ("missing", lambda root: (root / "candidate/mild.png").unlink(), "Missing images"),
            ("size", lambda root: Image.new("RGB", (64, 64)).save(root / "candidate/mild.png"),
             "Case mild: PNG dimensions differ"),
            ("seed", lambda root: (root / "candidate/mild.json").write_text('{"seconds": 1, "seed": 9}'),
             "used seed 9"),
            ("seconds", lambda root: (root / "candidate/mild.json").write_text('{"seconds": 0}'), "positive finite"),
        ):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                command = self.write_inputs(root)
                change(root)
                with self.assertRaisesRegex(ValueError, message):
                    gate.main([*command, "--output-dir", str(root / "output")])
                self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
