# Third-party notices

Vesperforge is licensed under `AGPL-3.0-only` (see [LICENSE](LICENSE)). The
components below keep their own licenses and copyright notices. Apache-2.0 and
MIT code may be combined into an AGPL-3.0 work; the combined binaries are
distributed under `AGPL-3.0-only`, and the original notices travel with the
source.

## License boundary

| Path | License | What |
| --- | --- | --- |
| everything not listed below | AGPL-3.0-only | Rust runtime, C++20/Metal operators, tests and tools |
| `native/vendor/omlx_glm/` | Apache-2.0 | GLM KDA prework, NAX indexer, sparse MLA, router and HC mix kernels from oMLX |
| `native/vendor/omlx_qsa/` | Apache-2.0; parts MIT | QSA dispatch, NAX, simdgroup, decode-select and indexed-decode kernels from oMLX; indexed reduction adapts Apple MLX `sdpa_vector.h` (MIT, `MLX_LICENSE.txt`); MLX-Serve notice in `MLX_SERVE_LICENSE.txt` |
| `native/vendor/omlx_hc/` | Apache-2.0 | Singleton hyper-connection kernels from oMLX |
| `native/vendor/omlx_router/` | Apache-2.0 | MoE router GEMV and precise softmax from oMLX |
| `native/vendor/omlx_gdn/` | Apache-2.0; parts MIT | Fused GDN decode prework (MLX-Serve MIT notice kept in the header) and 12-token staging; license text in `native/vendor/omlx_qsa/` |
| `native/vendor/omlx_moe/` | Apache-2.0 | Split gate/up expert prefill tile (`split_gate_up.hpp`), and the segmented / double-buffered sorted NAX gather schedules (`seg_nax.hpp`, 64/96/128-row tiles, 64/128-deep K steps, tile-on-x layout, extended locally with 2/3/5/6-bit unpacking and weighted SwiGLU) used in GLM-5.3, Qwen4-35B-A3B and Qwen3.8-Flash-Next prefill gate/up and down projections and DeepSeek-V4.1 prefill gate/up, license text in `native/vendor/omlx_qsa/` |
| `native/vendor/omlx_row_exact_qmv/` | Apache-2.0 | Row-exact quantized projection and affine packing helpers; license text in `native/vendor/omlx_hc/` |
| `native/vendor/kq_verify_nax.hpp` | MIT | Split-K affine projection with FP32 scaling after each quantization group and the `16×32×16` cooperative tensor mapping adapted from [asher/mlx-kquant](https://github.com/asher/mlx-kquant/blob/b871506d95d97344b486cfe038ee8fb5273e1f00/metal/mlx/backend/metal/kernels/kq_verify_nax.h), SHA-256 `66222cfdfacc9bcf8b86b280388fa10418665cc7eab61a22da23e4acc73084cf` and full MIT notice in the header |
| `native/trellis_reference.hpp` and `tests/native_trellis_reference.cpp` | AGPL-3.0-only implementation with CC BY 4.0 FITQ constants and vectors | Tile order and decode arithmetic from [oMLX codes.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/codes.py) and [gemv.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/gemv.py) (Apache-2.0, copyright oMLX contributors). Arithmetic and test checksums from [FITQ FORMAT.md §6](https://github.com/Morrowmake/fitq/blob/6d336d2949a39e998f2ec47851d812f8d427322a/FORMAT.md#6-code-types) (copyright 2026 Morrowmake, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). |
| `native/trellis_linear.hpp` and `tests/native_trellis_linear.cpp` | AGPL-3.0-only implementation following CC BY 4.0 FITQ code types | [FITQ FORMAT.md §6](https://github.com/Morrowmake/fitq/blob/6d336d2949a39e998f2ec47851d812f8d427322a/FORMAT.md#6-code-types) (Morrowmake, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), SHA-256 `19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0`. Tile order and projection conventions follow oMLX (oMLX contributors, Apache-2.0) [codes.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/codes.py) `bf407591b5aaa5bdf6ca29cc621332d5b18d3fd1093b4bb540a13dea5fdf52fc` and [gemv.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/gemv.py) `9a8de41a4ef56eab292900e3794e4a703b3280ba22d21ec4fa05c14b007b194a`, using the same pairwise per-segment reduction order across scalar and NAX kernels. The NAX row kernels adapt [nax_rows.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/nax_rows.py) from [oMLX #6574](https://github.com/jundot/omlx/pull/6574) (oMLX contributors, Apache-2.0), SHA-256 `a66903705033a289c7098ed5dc8a177c134dc84b1b28203d015a2c080e9e282d`, with adaptive split-K scheduling and sibling projection stacking adapted from [oMLX #7036](https://github.com/jundot/omlx/pull/7036) (oMLX contributors, Apache-2.0). |
| `native/trellis_moe.hpp` and `tests/native_trellis_moe.cpp` | AGPL-3.0-only implementation following CC BY 4.0 FITQ code types | Tile and projection conventions follow [oMLX moe.py](https://github.com/jundot/omlx/blob/d8c48494de3badf4d949cd89399e78819dc1545a/omlx/custom_kernels/trellis/moe.py) (oMLX contributors, Apache-2.0), SHA-256 `97b1f695a3dff63ff9ad860a30e2e98a1876a02e8d46dd1b7acaf43c6e9ff0a6`. Code types follow [FITQ FORMAT.md §6](https://github.com/Morrowmake/fitq/blob/6d336d2949a39e998f2ec47851d812f8d427322a/FORMAT.md#6-code-types) (Morrowmake, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), SHA-256 `19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0`. |
| `tests/fixtures/deepseek41/chat_template_0909.jinja` | MIT | Chat template from `deepseek-ai/DeepSeek-V4.1-Flash` at revision `314113f8a7`, copyright DeepSeek, license text in `tests/fixtures/deepseek41/LICENSE` |
| `tests/fixtures/deepseek41/chat_template_1017.jinja` | MIT | Chat template from `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `08c8657f02`, copyright DeepSeek, license text in `tests/fixtures/deepseek41/LICENSE` |
| `tests/fixtures/deepseek41/chat_template_1214.jinja`, `tests/fixtures/deepseek41/1214/` | MIT | Chat template and encoder test cases (`encoding/tests/`) from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `8108c1f4`, copyright DeepSeek, license text in `tests/fixtures/deepseek41/LICENSE` |

Vendored kernel headers identify their Apache-2.0 or MIT license and record
their upstream source hashes.
Files outside `native/vendor/` that adapt an upstream algorithm say so in a
header comment and are listed under [Numerical references](#numerical-references).

## Linked libraries

| Component | Version | License | Use |
| --- | --- | --- | --- |
| [Apple MLX](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) | `0.32.5` | [MIT](https://github.com/ml-explore/mlx/blob/v0.32.5/LICENSE) | Arrays, quantized matmul, SDPA and Metal kernel JIT; `libmlx.dylib` and its `libjaccl.dylib` are linked from `MLX_ROOT` |
| [metal-cpp](https://developer.apple.com/metal/cpp/) | bundled with MLX `0.32.5` | Apache-2.0 | Header-only C++ Metal bindings compiled into the native layer |
| macOS frameworks | system | Apple SDK | Foundation, CoreFoundation, CoreGraphics, ImageIO, Metal, Accelerate |

Release archives redistribute the unmodified `libmlx.dylib`, `libjaccl.dylib`
and `mlx.metallib` from the `mlx-metal` `0.32.5` wheel
(`macosx_26_0_arm64`) in `lib/`, with the MLX MIT license as
`lib/MLX-LICENSE` and the metal-cpp Apache-2.0 license as
`lib/METAL-CPP-LICENSE`.

## Cargo dependencies

| Crate | Locked version | License | Use |
| --- | --- | --- | --- |
| `minijinja`, `minijinja-contrib` | `2.24.0` | Apache-2.0 | Chat template rendering with Python compatibility helpers |
| `tokenizers` | `0.22.2` | Apache-2.0 | Checkpoint tokenizer (`onig` feature) |
| `serde`, `serde_json` | `1.0.229`, `1.0.154` | MIT OR Apache-2.0 | Config, request and report serialization |
| `rayon` | `1.12.0` | MIT OR Apache-2.0 | Host-side parallel weight packing |
| `libc` | `0.2.191` | MIT OR Apache-2.0 | Mach memory statistics and private pipes |
| `rquickjs`, `rquickjs-core`, `rquickjs-sys` | `0.15.0` | MIT | QuickJS bindings for the harness worker |
| QuickJS-NG | `0.18.0` | MIT | JavaScript engine bundled by `rquickjs-sys` |
| `cc` | `1.13.0` | MIT OR Apache-2.0 | Build-time C++ driver |

`Cargo.lock` records the full graph, including the transitive `onig` and
`onig_sys` crates.

## Numerical references

The native ports were checked against these Python implementations. None of
them is linked; the hashes identify the exact files the parity probes used.

oMLX `0.8.4` (app build `3980`, commit
[`bc55984a`](https://github.com/jundot/omlx/tree/bc55984ab090682c2ea90876f5e64afe5cfd67a4),
[Apache-2.0](https://github.com/jundot/omlx/blob/v0.8.4/LICENSE)) bundles
[MLX-VLM `0.8.1`](https://github.com/Neywa-Labs/mlx-vlm/releases/tag/v0.8.1)
([MIT](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.1/LICENSE)) and
[MLX-LM `0.32.3.dev8+g0d4d3d04f`](https://github.com/ml-explore/mlx-lm/commit/0d4d3d04f)
([MIT](https://github.com/ml-explore/mlx-lm/blob/0d4d3d04f/LICENSE)). oMLX
`0.8.4` also served the end-to-end reference responses.

| Native port | Reference |
| --- | --- |
| Vision tower and preprocessing, `native/vision.cpp`, `src/vision.rs`, `src/vision/preprocess.rs`, `src/dialect.rs` | `qwen4_exp/vision.py`, `qwen3_vl/vision.py`, `Qwen3VLImageProcessor`, Qwen2-VL smart resize, `processing_qwen4.py` / `Qwen3VLProcessor` temporal-pair video frame packing and per-pair `<X.X seconds>` timestamp expansion from Hugging Face Transformers ([processor](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/qwen3_vl/processing_qwen3_vl.py), [resize](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)), Pillow `13.0.0` bicubic, and `Ling-3.2-air@adde58c1` (`modeling_bailing_moe_v3_vl.py:326-352,665-677,1071-1092,2085-2179,2480-2484`, `processing_bailingmm2.py:596-644`, `chat_template.jinja:37,45`), plus `Inkling-2-Mini@5703cc20` vision tower, image preprocessing, post-`embed_norm` visual injection, and chat framing following `mlx_vlm/models/inkling2/{vision.py,processing_inkling2.py,config.py,inkling2.py:399-413,language.py:718-740}` (MIT) and `Inkling-2-Mini@5703cc20 chat_template.jinja:50-94`, and `DeepSeek-V4.1-Flash@6da9c4e4` vision tower, aligner, delimiter packing, image preprocessing, Engram `image_token_id` (`129264`) masking, `"\n\n"` content-part joining, and `<tool_result>` multimodal wrapping following `mlx_vlm/models/deepseek_v41/{vision.py,deepseek_v41.py,processing_deepseek_v41.py}`, `mlx_vlm/models/deepseek_v4/vision.py` (MIT), and `tests/fixtures/deepseek41/chat_template_1017.jinja:37-48,101` (MIT) |
| Gated DeltaNet and QSA, `native/attention.hpp` | oMLX `mlx_vlm_qwen4_exp_compat` `language.py`, `attn_fused.py`, `qsa_fast.py`; scan follows `qwen3_5/gated_delta.py` (credits MLX-LM `0.31.3`) |
| Per-layer embeddings, `native/ple.hpp` | `qwen4_exp/language.py`: `Qwen4ExpNGramEmbedding`, `ShardedEmbedding`, `Qwen4ExpPLELayer` |
| Hyper-connections and MoE, `native/text.cpp`, `native/text_weights.hpp` | `qwen4_exp/language.py`, `qwen3_5_moe/language.py`, MLX-LM `switch_layers.py` |
| Q/K preparation, `native/flash_qk_prep.hpp` | oMLX `attn_fused.py` (Apache-2.0) |
| MOSS-Image, `native/moss*.cpp`, `native/moss_sampler.hpp` | ComfyUI `comfy/ldm/moss_image/model.py`, `comfy/text_encoders/moss_image.py`, `comfy/text_encoders/qwen35.py`, FLUX.2 latent unpacking in `comfy/ldm/models/autoencoder.py`, SGM Uniform Euler schedule with flow shift 5, and clean-room UniPC-style second-order flow predictor-corrector adapting Zhao et al. (NeurIPS 2023, UniPC `bh2`, MIT). Model and training configuration by [OpenMOSS](https://github.com/OpenMOSS/MOSS-Image) |
| MiniMax-H3-Image, `native/h3_*.{hpp,cpp}`, `tools/h3_export_reference.py` | `huggingface/diffusers` at commit `9e047a04` (Apache-2.0), Hugging Face Transformers `Qwen3-VL` text backbone (Apache-2.0), and `sgl-project/sglang` at commit `4c7038ea` (Apache-2.0, AdaLN precomputation cache) |
| Anima, `native/image_text_encoder.{hpp,cpp}`, `native/image_vae_qwen16.{hpp,cpp}`, `native/anima.{hpp,cpp}`, `src/anima.rs`, `src/image_flow.rs`, `tools/anima_export_reference.py` | `huggingface/diffusers` at commit `e502c0c5da` (Apache-2.0, `AnimaPipeline`, `AnimaTextConditioner`, `CosmosTransformer3DModel`, `AutoencoderKLQwenImage`, `FlowMatchEulerDiscreteScheduler`), Hugging Face Transformers `Qwen3` text backbone (Apache-2.0), `filipstrand/mflux` at commit `a2874f24d1` (MIT, `AnimaScheduler` and `AnimaErSdeSampler` mathematical formulation), and ER-SDE-Solver-3 (Cui et al., arXiv:2309.06169) |
| Krea 2 and Conference-4 `W8A8 INT8` projection engine, `native/image_projection.{hpp,cpp}`, `native/krea2.{hpp,cpp}`, `src/krea2.rs`, `tools/krea2_export_reference.py` | `huggingface/diffusers` at commit `e502c0c5da` (Apache-2.0, `Krea2Pipeline`, `Krea2Transformer2DModel`, `AutoencoderKLQwenImage`, dynamic exponential time shift), Hugging Face Transformers `Qwen3-VL` text backbone (Apache-2.0), Paley order-4 Conference orthogonal block transform $H_{256} = \frac{1}{16} H_4^{\otimes 4}$, `Comfy-Org/comfy-kitchen` (Apache-2.0, NVFP4 `hi_first` nibble order and cuBLAS `to_blocked`/`from_blocked` scale layout specification), and Apple MLX `0.32.5` (MIT, Metal 4 `mpp::tensor_ops::matmul2d` NAX primitives) |
| DeepSeek-V4.1-Flash model graph, sparse attention, MoE (`native/dsv41_moe_fused.hpp` affine unpacking, MXFP4 E2M1/E8M0 decode and `qdot` reduction adapted from Apple MLX `0.32.5` `quantized.h`, `fp4.h`, `fp8.h`, `fp_quantized.h`), BOS sink routing guard table (`native/deepseek41.hpp`), Engram and DSML parser, `native/deepseek41*.{hpp,cpp}`, `src/deepseek41_*.rs`, `src/stream_parser.rs`, and the checkpoint layout `src/quantize/deepseek41.rs` reads (FP4 codes low nibble first, as `inference/convert.py`) | `deepseek-ai/DeepSeek-V4.1-Flash` at revision `314113f8a7` (MIT), `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `08c8657f02` (MIT), the `deepseek-ai/DeepSeek-V4.1-Flash-1214` chat template and `encoding/encoding.py` control-token spans (`tokenize_prompt`, `_assistant_content`) at revision `8108c1f4` (MIT), the 19-layer 22-expert BOS sink table from `sgl-project/sglang#58929` and `jundot/omlx#6571` (`a95da1d6`, Apache-2.0), and Apple MLX `0.32.5` (MIT) |
| Analytic rounded-box Gaussian shadow, `web/crates/vf-desktop/src/shader.metal` | Evan Wallace, [Fast Rounded Rectangle Shadows](https://madebyevan.com/shaders/fast-rounded-rectangle-shadows/) (CC0 / public domain) |
| Offline image metrics, `tools/image_quality_gate.py` | Independent implementations of the published formulas: Wang et al., SSIM (2004) and MS-SSIM (2003), and Sharma, Wu and Dalal, CIEDE2000 (2005). LPIPS-Alex runs from the optional [`lpips` `0.1.4`](https://github.com/richzhang/PerceptualSimilarity) package (BSD-2-Clause), which is not redistributed |

### Source hashes

Paths are relative to `Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages/`
inside the oMLX `0.8.4` app bundle.

| Path | SHA-256 |
| --- | --- |
| `mlx/include/mlx/mlx.h` | `aa56f7087ad501c5575081752b0da4b7494df0cdc485c5a28bcf57dd870184a2` |
| `mlx/lib/libmlx.dylib` | `19abd11f9eeed70931098cb2eec5c62517a7131f0bba4c29f91c07af512ece71` |
| `mlx_vlm/models/qwen4_exp/language.py` | `ecfb59d24d7b40ed4b2e16f16a20a92752859ef99d1cfaf79539eb3ad6f57f88` |
| `mlx_vlm/models/qwen4_exp/config.py` | `50db0f30861901e7a49883feda9bf3eb1b528149216fae80c56f2f8719b41867` |
| `mlx_vlm/models/qwen4_exp/vision.py` | `a1db23800b564caaedcc79d6a27d76e3186b9315cb68b612d61afbfa69487600` |
| `mlx_vlm/models/qwen3_vl/vision.py` | `9885d83cf85e037a88f8364817007094a82b5941d49e909d2d9fe11b5e03bf6c` |
| `mlx_vlm/models/qwen3_vl/processing_qwen3_vl.py` | `bbd3c89872bef5741865ba8397aad184466cdf5a36d84c0b0a48cc5bb5f5fb5d` |
| `mlx_vlm/models/qwen3_5/language.py` | `2e45aedaa9a85755c7072f9e40e7376810a2309484f1dbe0e5fe7603b19e42c1` |
| `mlx_vlm/models/qwen3_5/gated_delta.py` | `71da97ef25a013e185c4d19168b39c452b90f40d5462f4d08ff084a82e922d2f` |
| `mlx_vlm/models/qwen3_5_moe/language.py` | `863d237b23a7178a978a7fcada8bdde8a743e26c47a2da01d671796324b9ae9a` |
| `mlx_lm/models/switch_layers.py` | `438e000aa28c69f1ec9b0862e015355c36ef033d7f4bbabada577792b4217673` |

Paths relative to oMLX
[`omlx/patches/mlx_vlm_qwen4_exp_compat/`](https://github.com/jundot/omlx/tree/v0.8.4/omlx/patches/mlx_vlm_qwen4_exp_compat):

| Path | SHA-256 |
| --- | --- |
| `__init__.py` | `d2d163805cef11cec869cbbe281fb51bd2dc93603b79f0424e50744e7b7b175c` |
| `vendor/mlx_vlm/models/qwen4_exp/language.py` | `b981f8bdd2c6dff6981150089095e35f4ff711d34cd38351e5997bba9d903bf0` |
| `vendor/mlx_vlm/models/qwen4_exp/config.py` | `e388b50803d06ec368a328fd77113d7a6e5c4f2bb71f8554d161521c075df412` |
| `vendor/mlx_vlm/models/qwen4_exp/attn_fused.py` | `6ff5d5c5246c945df74a6f7fc04e8c309652848af9632e3b4148149faea3c893` |
| `vendor/mlx_vlm/models/qwen4_exp/qsa_fast.py` | `72e5dba28c36cd6a4d25682cbb96acd3097111465e7d4c797be0a28fabbc96e3` |
| `vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py` | `a9329b45bcff249297c902b83c919488aeda4a820125ce983bae99d1373b8857` |

Chat templates and encoder test cases copied verbatim from `deepseek-ai/DeepSeek-V4.1-Flash` (`314113f8a7`, MIT), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`08c8657f02`, MIT) and `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f4`, MIT):

| Path | SHA-256 |
| --- | --- |
| `tests/fixtures/deepseek41/chat_template_0909.jinja` | `d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3` |
| `tests/fixtures/deepseek41/chat_template_1017.jinja` | `95b7033a693b321ceaefb6f89ad07d1e0cf2b095305711f934a4ac649456739d` |
| `tests/fixtures/deepseek41/chat_template_1214.jinja` | `fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910` |
| `tests/fixtures/deepseek41/1214/test_input_1.json` | `6a5a86694e47169c8f0c9243a7e24cc5db05447be0d3d3a9891034e913c518de` |
| `tests/fixtures/deepseek41/1214/test_input_2.json` | `fd985cda88e8640b8e2404d8e659f7006cad204eb41f73c9e6662b1f218c01aa` |
| `tests/fixtures/deepseek41/1214/test_input_3.json` | `4207613f15c79b95ad92074bdb8b2b81c5ce9cfdf15b7a67f58ded6bb3ec4fa5` |
| `tests/fixtures/deepseek41/1214/test_input_4.json` | `4c3890a7bc042ec6396d98d024a39a73cdcffbe1d0253e852da0c35e65296f3e` |
| `tests/fixtures/deepseek41/1214/test_input_5.json` | `88289b0aac8d650aa55c4ffeb392818fff3a0ac83c2293ddfd90546804d5e5c4` |
| `tests/fixtures/deepseek41/1214/test_output_1.txt` | `91f79aa955717b414a82aabfb38bcd83ab5a998bd47db89d2a26338e8d3de550` |
| `tests/fixtures/deepseek41/1214/test_output_2.txt` | `9fa162587b73ab9b315be5c88d433f9e0e681b4b36926952f289099ed9bc1dab` |
| `tests/fixtures/deepseek41/1214/test_output_3.txt` | `cf2b801d0738c88abb691bf4a096000c0e0737faab8a54a4ba5243c5513a3711` |
| `tests/fixtures/deepseek41/1214/test_output_4.txt` | `94433b68370dcc69fa61efc5011b5d0e28685e4716fee1ee77fbbfc0c9935b54` |
| `tests/fixtures/deepseek41/1214/test_output_5.txt` | `4d673091746553d1cb2e40a3fc01dc09a7c53c40627096a3e49c97a269a81f64` |

### Vendored kernels

| Header | Upstream source (oMLX `0.8.4`) | Upstream SHA-256 |
| --- | --- | --- |
| `omlx_qsa/dispatch.hpp` | [`sparse_index/csrc/dsa_indexer.cpp`](https://github.com/jundot/omlx/blob/bc55984ab090682c2ea90876f5e64afe5cfd67a4/omlx/custom_kernels/sparse_index/csrc/dsa_indexer.cpp), [`attention/csrc/sparse_gqa_attention.cpp`](https://github.com/jundot/omlx/blob/bc55984ab090682c2ea90876f5e64afe5cfd67a4/omlx/custom_kernels/attention/csrc/sparse_gqa_attention.cpp); resolves oMLX metallibs next to the loaded `libmlx.dylib` | — |
| `omlx_qsa/nax_source.hpp` | `qwen4_exp/qsa_nax.py`, compiled unmodified on NAX GPUs | `a9329b45…8857` |
| `omlx_qsa/simdgroup_source.hpp` | Adapted from `qwen4_exp/qsa_nax.py` for non-NAX `simdgroup_matrix<float, 8, 8>` | `a9329b45…8857` |
| `omlx_qsa/decode_select_source.hpp`, `omlx_qsa/indexed_decode_source.hpp` | `qwen4_exp/qsa_fast.py` | `72e5dba2…96e3` |
| `omlx_gdn/decode_source.hpp` | `omlx/patches/qwen35_gdn_prework.py` | `60062ff1…298ef9d` |
| `omlx_gdn/tb12_source.hpp` | `custom_kernels/attention/gated_delta.py` | `ed383cc5…62a6c` |
| `omlx_moe/split_gate_up.hpp` | `omlx/patches/m5_gather_qmm_nax.py` | `a5ca8e9f…b557` |
| `omlx_moe/seg_nax.hpp` | `omlx/patches/m5_gather_qmm_nax.py` (segmented / double-buffered sorted NAX gather shared across GLM-5.3, Qwen4-35B-A3B, Qwen3.8-Flash-Next and DeepSeek-V4.1, locally extended with 2/3/5/6-bit unpacking and weighted SwiGLU) | `a5ca8e9f…b557` |
| `omlx_hc/v2_source.hpp` | `hc_fused.py`, `hc_projection.py` | in header |
| `omlx_row_exact_qmv/source.hpp` | `omlx/patches/row_exact_qmv.py`, `omlx/patches/moe_verify_gather.py` | in header |
| `omlx_router/*.hpp` | `omlx/patches/qwen35_moe_router.py` | `7ae83d75…9d72` |
| `omlx_glm/kda_prework.hpp` | `omlx/patches/glm53_kda_prework.py` | in header |
| `omlx_glm/indexer_nax.hpp` | `omlx/patches/glm_moe_dsa/indexer_nax.py` (with threadgroup-staged `64x128` BF16 pool-key variant `indexer_nax_score_staged` keeping upstream reduction order) | in header |
| `omlx_glm/sparse_mla_nax.hpp` | `omlx/patches/glm_moe_dsa/sparse_mla_nax.py` | in header |
| `omlx_glm/router_source.hpp`, `omlx_glm/hc_mix_source.hpp` | `omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py` | in header |

The adaptations keep upstream arithmetic and reduction order unless the header
says otherwise (for example the double-buffered tile and plain SwiGLU in
`split_gate_up.hpp`). Keep the `LICENSE`, `MLX_LICENSE.txt` and
`MLX_SERVE_LICENSE.txt` files and the header notices when editing these files.
