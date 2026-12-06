import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest(f"optional numpy dependency missing: {exc}")

from tools import repack_hot_overlay as overlay


GLM = "model.language_model.layers."
FLASH = "language_model.model.layers."


class RepackHotOverlayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()

    def make_source(self, model_type, specs):
        quant = {"bits": 8, "group_size": 64, "mode": "affine"}
        names = {}
        rng = np.random.default_rng(539)
        for i, (prefix, bits, group, dtype) in enumerate(specs):
            codes = rng.integers(0, 1 << bits, (9, 256), dtype=np.uint32)
            scale = overlay.store_float(np.full((9, 256 // group), 0.015625, np.float32), dtype)
            bias = overlay.store_float(np.full((9, 256 // group), -0.75, np.float32), dtype)
            arrays = (overlay.pack_codes(codes, bits), scale, bias)
            names_i = [prefix + "." + part for part in overlay.PARTS]
            header = {}
            offset = 0
            for name, kind, array in zip(names_i, ("U32", dtype, dtype), arrays):
                header[name] = {"dtype": kind, "shape": array.shape,
                                "data_offsets": [offset, offset + array.nbytes]}
                offset += array.nbytes
            filename = f"original-{i}.safetensors"
            body = json.dumps(header).encode()
            body += b" " * (-len(body) % 8)
            with (self.source / filename).open("wb") as out:
                out.write(len(body).to_bytes(8, "little") + body)
                for array in arrays:
                    out.write(array.tobytes())
            names.update(dict.fromkeys(names_i, filename))
            quant[prefix] = {"bits": bits, "group_size": group}
        (self.source / overlay.INDEX_NAME).write_text(json.dumps({"weight_map": names}))
        (self.source / "config.json").write_text(json.dumps({
            "model_type": model_type, "quantization": quant,
            "text_config": {"num_hidden_layers": 45 if model_type == "glm5_next" else 48},
        }))
        (self.source / "tokenizer.json").write_text("{}")
        (self.source / "generation_config.json").write_text("{}")
        return names

    @staticmethod
    def read_projection(path, names, prefix, bits, group):
        parts = []
        for suffix in overlay.PARTS:
            name = prefix + "." + suffix
            parts.append(overlay.read_tensor(path / names[name], name, {}))
        return overlay.dequantize(*(part.mmap() for part in parts), bits, group, parts[1].dtype)

    def test_glm_profiles_symlinks_layout_and_error(self):
        attn = GLM + "0.self_attn.q_proj"
        mla_q = GLM + "3.self_attn.q_b_proj"
        dense = GLM + "0.mlp.gate_proj"
        protected = [GLM + "3.mlp.experts.0.gate_proj",
                     GLM + "3.mlp.switch_mlp.gate_proj", GLM + "3.mlp.gate",
                     GLM + "3.mlp.shared_experts.up_proj", GLM + "3.self_attn.kv_b_proj",
                     GLM + "0.self_attn.g_b_proj", GLM + "45.self_attn.q_proj",
                     "model.language_model.embed_tokens", "lm_head"]
        src = self.make_source("glm5_next", [
            (attn, 8, 64, "BF16"), (mla_q, 6, 64, "F16"),
            (dense, 8, 64, "F32"),
            *((prefix, 8, 64, "BF16") for prefix in protected),
        ])
        errors = []
        for profile, bits in overlay.PROFILES.items():
            with self.subTest(profile=profile):
                out = self.root / profile
                with mock.patch.object(overlay, "CHUNK_ELEMENTS", 256 * 2):
                    manifest = overlay.repack(self.source, out, profile, shard_limit=3000)
                weight_map = json.loads((out / overlay.INDEX_NAME).read_text())["weight_map"]
                self.assertEqual({name: weight_map[name] for name in src}, src)
                self.assertEqual(set(manifest["tensors"]),
                                 {attn, dense} | ({mla_q} if bits < 6 else set()))
                for shard in set(src.values()):
                    self.assertTrue((out / shard).is_symlink())
                    self.assertTrue((out / shard).samefile(self.source / shard))
                self.assertGreater(len(list(out.glob("overlay-hot-*"))), 1)
                for shard in out.glob("overlay-hot-*"):
                    self.assertLessEqual(shard.stat().st_size, 3000)
                actual_bytes = sum(p.stat().st_size for p in out.iterdir() if not p.is_symlink())
                self.assertEqual(manifest["total_bytes_added"], actual_bytes)
                self.assertEqual((out / "config.json").read_bytes(),
                                 (self.source / "config.json").read_bytes())
                self.assertTrue((out / "tokenizer.json").is_file())
                self.assertTrue((out / "generation_config.json").is_file())
                for prefix, stats in manifest["tensors"].items():
                    self.assertEqual(stats["new_bits"], bits)
                    before = self.read_projection(self.source, src, prefix, stats["original_bits"], 64)
                    after = self.read_projection(out, weight_map, prefix + ".fast", bits, 64)
                    diff = after - before
                    self.assertAlmostEqual(stats["frobenius_rel_err"],
                                           np.linalg.norm(diff) / np.linalg.norm(before), places=6)
                    self.assertAlmostEqual(stats["max_abs_err"], np.abs(diff).max(), places=6)
                    self.assertLess(stats["frobenius_rel_err"], 0.1)
                errors.append(manifest["tensors"][attn]["frobenius_rel_err"])
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], errors[2])

    def test_flash_include_exclude_and_g128_source(self):
        q = FLASH + "0.self_attn.q_proj"
        gdn = FLASH + "1.linear_attn.in_proj_qkv"
        gdn_out = FLASH + "1.linear_attn.out_proj"
        shared = FLASH + "0.mlp.shared_expert.gate_proj"
        selector = FLASH + "0.mlp.shared_expert_gate"
        conv = FLASH + "1.linear_attn.conv1d"
        self.make_source("qwen4_exp", [
            (q, 4, 64, "BF16"), (gdn, 6, 64, "BF16"), (gdn_out, 5, 128, "BF16"),
            (shared, 8, 128, "BF16"), (selector, 8, 64, "BF16"), (conv, 8, 64, "BF16"),
        ])
        manifest = overlay.repack(self.source, self.root / "flash4", "hi4", "flash",
                                  include="linear_attn|shared_expert", exclude="in_proj_qkv")
        self.assertEqual(set(manifest["tensors"]), {gdn_out})
        self.assertEqual(manifest["tensors"][gdn_out]["original_group_size"], 128)
        self.assertEqual(manifest["tensors"][gdn_out]["group_size"], 64)
        self.assertEqual(set(overlay.repack(self.source, self.root / "all4", "hi4")["tensors"]),
                         {gdn, gdn_out})

    def test_budget_and_failed_selection_leave_no_output(self):
        self.make_source("glm5_next", [(GLM + "0.self_attn.q_proj", 8, 64, "F32")])
        out = self.root / "overlay"
        with self.assertRaisesRegex(ValueError, "disk budget"):
            overlay.repack(self.source, out, "hi4", overlay_limit=100)
        with self.assertRaisesRegex(ValueError, "shard limit"):
            overlay.repack(self.source, out, "hi4", shard_limit=100)
        with self.assertRaisesRegex(ValueError, "no hot affine tensors"):
            overlay.repack(self.source, out, "hi4", include="routed_experts")
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob(".hot-overlay-*")))

    def test_packed_bytes_across_word_boundaries(self):
        for bits in (4, 5, 6, 8):
            with self.subTest(bits=bits):
                codes = (np.arange(64, dtype=np.uint32) * 13) % (1 << bits)
                expected = sum(int(code) << (i * bits) for i, code in enumerate(codes))
                packed = overlay.pack_codes(codes[None, :], bits)
                self.assertEqual(packed.tobytes(), expected.to_bytes(64 * bits // 8, "little"))
                np.testing.assert_array_equal(overlay.unpack_codes(packed, bits)[0], codes)

    def test_mlx_0325_reference(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX wheel is optional")
        if mx.__version__ != "0.32.5":
            self.skipTest("packing reference is pinned to MLX 0.32.5")
        prefix = GLM + "0.self_attn.q_proj"
        self.make_source("glm5_next", [(prefix, 8, 64, "BF16")])
        output = self.root / "mlx-load"
        overlay.repack(self.source, output, "hi5")
        tensors = mx.load(str(next(output.glob("overlay-hot-*"))), stream=mx.cpu)
        self.assertEqual(tensors[prefix + ".fast.weight"].shape, (9, 40))
        self.assertEqual(tensors[prefix + ".fast.scales"].dtype, mx.bfloat16)

        dense = np.random.default_rng(901).normal(size=(32, 256)).astype(np.float32)
        x = np.random.default_rng(38).normal(size=(4, 256)).astype(np.float32)
        for bits in (4, 5, 6):
            with self.subTest(bits=bits):
                packed, scale, bias = overlay.quantize(dense, bits, "F32")
                expected = mx.quantize(mx.array(dense), group_size=64, bits=bits, stream=mx.cpu)
                np.testing.assert_array_equal(packed, np.array(expected[0]))
                np.testing.assert_allclose(scale, np.array(expected[1]), rtol=1e-6, atol=0)
                np.testing.assert_array_equal(bias, np.array(expected[2]))
                decoded = overlay.dequantize(packed, scale, bias, bits, 64, "F32")
                for device in (mx.cpu, mx.gpu):
                    actual = mx.quantized_matmul(mx.array(x), mx.array(packed), mx.array(scale),
                                                 mx.array(bias), group_size=64, bits=bits,
                                                 stream=device)
                    np.testing.assert_allclose(np.array(actual), x @ decoded.T,
                                               rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
