# Vesperforge

Native long-context, multimodal and multi-stream inference for Apple silicon.

Vesperforge runs frontier MoE and dense language models, diffusion image
generation and super-resolution natively on Apple unified memory. Install the
prebuilt CLI with Homebrew. Start its OpenAI-compatible server with
`vesperforge serve --config serve.toml` in Homebrew v0.0.56 or later.

<!-- benchmarks:hero -->
On a single 256 GB Mac Studio, Vesperforge runs Qwen4-35B-A3B at 1M context.
It prefills at `7,668 tok/s` and decodes at `216.2 tok/s` in one session.
Four 1M-token sessions reach `332.1 tok/s`, `28.1×` the throughput of [oMLX Lightning](https://github.com/jundot/omlx).
Built on [Apple MLX](https://github.com/ml-explore/mlx) with select Metal kernels adapted
from [oMLX](https://github.com/jundot/omlx) (see [THIRD_PARTY.md](THIRD_PARTY.md)),
Vesperforge runs bit-exact fused kernels by default (`--precision auto`), with
a small set of verified fast paths documented under
[Precision and fallback](#precision-and-fallback) and
[`docs/benchmarks.md`](docs/benchmarks.md). Pass `--precision exact` to enforce
canonical reference arithmetic everywhere.
<!-- /benchmarks:hero -->

## Why Vesperforge

- **Shared-weight batching with `2W` speculative verification.** Concurrent
  sessions read each weight matrix once per decode step and verify two-token
  speculative drafts together in one forward pass, instead of queuing requests
  or disabling multi-token prediction when batching.
- **Zero-mirror 1M sparse and recurrent attention.** Custom Metal and Apple M5
  NAX kernels score sparse attention directly on resident BF16 blocks without
  allocating multi-gigabyte FP32 index mirrors, and keep linear-attention
  recurrent state in GPU registers across steps. Four 1M-token sessions run in
  `131.7 GiB` instead of aborting past `218 GiB`.
- **Zero-padding interleaved prefill.** In `vesperforge serve`, prompts of
  different lengths pack into ragged cohorts without padding using fair
  short-priority scheduling (`CohortOrder::Fair`, prioritizing prompts with
  `<= 2048` remaining tokens for at most `3` consecutive steps before forcing
  a long-prompt turn so short tails pack without stalling and long prompts
  never starve), and interleave chunk by chunk with active generation with no
  sibling hold. Offline CLI `--streams` batch mode keeps
  `CohortOrder::LongestRemaining` with a bounded `sibling_converge` window
  (`4096` or `8192` tokens on supported families, see `docs/runtime.md`) to align near-matched lanes
  into shared decode steps.
- **Zero double-residency memory management.** Large embedding and Engram PLE
  tables (SafeTensors and GGUF `BF16`, `F16`, `IQ4_NL`, `Q4_0`, `Q4_1`,
  `Q5_0`, `Q5_1`, `Q8_0`) stay resident while memory headroom allows and automatically stream
  the original rows from disk via `F_NOCACHE` async lookahead or evict
  mid-run without dropping active sessions when unified memory tightens.
  Multi-turn context snapshots stream chunk by
  chunk into `F_NOCACHE` segment files so unified memory never holds a second
  copy in the OS page cache. Subsystem details live in
  [`docs/architecture.md`](docs/architecture.md) and [`docs/`](docs).

## Supported models

| Model | Type | Context / resolution | Inputs | Weights |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | Mixture of experts | 1M tokens | Text, images | SafeTensors, GGUF |
| Qwen3.8-Flash-Next | Mixture of experts | 1M tokens | Text, images | SafeTensors, GGUF |
| GLM-5.3-Flash | Mixture of experts | 200K to 1M tokens | Text, images | SafeTensors, GGUF |
| DeepSeek-V4.1-Flash | Mixture of experts | 200K to 1M tokens | Text | SafeTensors |
| Ling-3.2-air | Mixture of experts | 1M tokens | Text | SafeTensors |
| Inkling-2-Mini | Looped mixture of experts | 1M tokens | Text | SafeTensors |
| ERNIE-5.5-Flash-Preview | Mixture of experts | 200K to 1M tokens | Text | SafeTensors |
| Qwen3.8-27B | Dense | 262K to 1M tokens | Text, images | SafeTensors, GGUF |
| MOSS-Image | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| MiniMax-H3-Image | Image generation | 1024 × 1024 | Text to image | SafeTensors |
| Anima (Base, Turbo, 2.9B) | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| Krea 2 (Raw, Turbo) | Image generation | 1024 × 1024 | Text to image | SafeTensors, LoRA |
| Real-ESRGAN, Real-CUGAN | Super-resolution | 2×, 3×, 4× upscale | Image to image | SafeTensors, PyTorch |

Image input (`--image`) requires SafeTensors checkpoints. GGUF checkpoints are text-only. Image generation models default to `1024 × 1024` and accept custom dimensions (`16` to `4096` in multiples of `16` for MOSS-Image, Anima and Krea 2, `32` to `4096` in multiples of `32` for MiniMax-H3-Image, and `256` to `2048` for MOSS-Image in `vesperforge serve`).

Official `MiniMax-H3-Image` weights are governed by the MiniMax Model License (including regional and commercial or hosted-service restrictions), and Vesperforge does not distribute model weights (see the [official model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)).

Each format loads every variant except these:

- GGUF matrix types `Q2_K`, `Q3_K`, `Q8_1`, `Q8_K`, `IQ4_XS`, `IQ3`, `IQ2`,
  `IQ1`, `TQ1_0`, `TQ2_0`, `Q2_0`, `NVFP4`, `Q1_0`, `F8_E4M3`, `I8`, `I16`,
  `I64` and `F64` are unsupported. Loading reports the
  count for each unsupported type across all shards. `IQ4_NL` works for
  embedding lookup tables, and GGUF files must be little-endian.
- GGUF `MXFP4` matrix weights keep their packed codes and scales and use
  stock MLX quantized projections. PLE uses the resident lookup path.
  Dense tensor transforms and mixed-layout projection joins require other
  GGUF encodings.
- Hugging Face `AWQ` loads 4-bit `GEMM` and `GEMV` layouts with zero points
  and `group_size` 32, 64 or 128, and `GPTQ` loads 2, 4 and 8-bit with
  `group_size` 32, 64 or 128. Other `quant_method` values, such as
  `bitsandbytes`, fail at load.
- MLX checkpoints with block Hadamard rotated routed experts (`"omlx_oqh"`
  version 1, rotation block 64, 128 or 256, 2/3/4/5/6/8-bit affine groups with
  `group_size` 32, 64 or 128) load on Qwen4-35B-A3B, Qwen3.8-Flash-Next,
  GLM-5.3-Flash (trunk and NextN layers) and DeepSeek-V4.1-Flash (trunk and
  DSpark stages) when every rotated tensor is a routed expert projection
  (`switch_mlp.{gate,up,down}_proj`, or DeepSeek `ffn.experts.{w1,w3,w2}`).
  Rotated dense or shared expert projections, per-row scales (`.rscale`, as in
  `oQ3h`) and rotated GGUF checkpoints fail at load.
- A GLM-5.3-Flash SafeTensors checkpoint needs `model.safetensors.index.json`.
  It loads in the canonical layout or the mlx-vlm layout (`language_model.model.*`,
  `language_model.lm_head`, NextN under `language_model.mtp.0.*`, joined KDA
  `conv1d.weight`, and MLA `embed_q` / `unembed_out` in place of `kv_b_proj`).
  Vision tower tensors stay unloaded. Any other text tensor stops the load.
  Official `FP8` snapshots convert during load, while headline benchmarks run
  the 4-bit quantized MLX SafeTensors checkpoint.
- DeepSeek-V4.1-Flash loads MLX `affine` at 2, 3, 4, 5, 6 or 8 bits (`g64`
  with `BF16` scales and biases), `mxfp8` and `mxfp4` (`g32`), and `BF16`
  SafeTensors, plus the `"omlx_oqh"` rotated routed experts above. Without
  `model.safetensors.index.json`, it reads `model.safetensors`. Every
  checkpoint, including a `BF16` one, needs packed Engram tensors: main shards
  hold the `mxfp8` projection `engram.wkv.weight` (`U32`) with
  `engram.wkv.scales` (`U8`). Both tables can use sidecar shards under `engram/`
  with `engram.embed.weight` (`F8_E4M3`) and `engram.embed.scale` (`F8_E8M0`),
  main shards with the same FP8 rows as `engram.embed.weight` (`F8_E4M3`) and
  `engram.embed.scales` (`F8_E8M0`), or main shards with affine
  `engram.embed.weight` (`U32`), `engram.embed.scales` and `engram.embed.biases`
  (both `BF16`). Affine tables
  share the same bit width (2, 4 or 8) and group size (32, 64 or 128).
  Official upstream `FP8`/`FP4` snapshots do not load directly:
  convert them once with `vesperforge quantize` (see
  [Convert a checkpoint](#convert-a-checkpoint)).
- Ling-3.2-air loads the native block-`FP8` SafeTensors checkpoint (`120.4 GiB`,
  `bailing_moe_v3_vl` / `bailing_hybrid`) directly without offline conversion,
  activates its native `NextN` speculative head by default in batch runs and
  with `--mtp` in single-prompt runs when wired memory headroom allows
  (`--no-mtp` or `VESPERFORGE_MTP=0` disables it), switches automatically to
  `4x` YaRN scaling past `256K` through `1M`, and supports optional `Q8` KV
  caching (`VESPERFORGE_BAILING_KV_Q8=1`) and streaming disk prompt snapshots
  (`--context-cache`). In v0.0.23 through v0.0.35, Ling-3.2's
  shared block-`FP8` prefill and batched decode code can read the original
  projections after packing frees them. The same code also serves prompts beyond
  the nominal `8K` used in diagnostics. See the
  [fix on main](https://github.com/darkskygit/Vesperforge/commit/873c0449ed764611cf2b559f0dbdb8e80d86e165).
- Inkling-2-Mini uses the checkpoint's packed NVFP4 and MXFP8 expert weights
  directly. The loader validates `hf_quant_config.json` and skips the vision
  tower. The optional `mtp.safetensors` draft head uses DSpark by default at
  `W=1..4` when wired memory permits (`--no-mtp` or `VESPERFORGE_MTP=0` disables it).
  With the head loaded, a step that repeats an earlier span of the session verifies
  the tokens that followed that span instead of DSpark drafts
  (`VESPERFORGE_COPY_DRAFT=0` turns this off). Inkling-2-Mini supports text input,
  in-memory session rollback and streaming disk prompt snapshots (`--context-cache`),
  and does not support `--mtp-probe`.
- ERNIE-5.5-Flash-Preview loads the native `154.5 GiB` SafeTensors checkpoint
  directly (packed `MXFP4` routed experts, `BF16` HCA-C128 and sparse MLA-DSA
  attention, and by default its optional 3-layer DSpark speculative head, disabled with
  `--no-mtp` or `VESPERFORGE_MTP=0`) for text input. The head drafts for a single
  stream. With the head loaded, one to four streams also verify tokens copied from an
  earlier span of the session (`VESPERFORGE_COPY_DRAFT=0` turns this off). Disk prompt
  snapshots (`--context-cache`) and `--mtp-probe` are not supported.

Fused Metal and M5 NAX kernels accelerate `4-bit`, `5-bit`, `6-bit` and `8-bit`
profiles across `g32`, `g64` and `g128` group sizes (including block Hadamard
rotated routed experts), while other valid MLX `affine` settings
fall back automatically to stock MLX operators. The `"quantization"` entries of
`config.json` apply to the longest matching module prefix, and `false` keeps a
module unquantized. MLX `mxfp4`, `nvfp4` and `mxfp8` layers run as stored, and
unquantized `BF16` and `FP16` checkpoints load directly. Hugging Face
SafeTensors (`AWQ`, `GPTQ`, `FP8`, packed `NVFP4`/`MXFP4`) and single-file or
split-shard `.gguf` (`v2`/`v3`: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`,
`Q5_K`, `Q6_K`, `MXFP4`, plus native `IQ4_NL` embedding/PLE row lookup decoded directly
into `BF16` through the exact 16-entry LUT without re-quantizing, with embedded
tokenizer and Jinja chat template) convert before inference into native MLX
layouts with no per-token runtime conversion overhead. `Q6_K` re-quantizes to
`Q8_g64`/`Q6_g32`, and fused MoE decode kernels activate where checkpoint layer
layouts match. Pass `--quant-cache DIR` (or `quant_cache_dir` in
`serve.toml`) to reuse converted shards across runs.

For a Qwen3.8-Flash-Next or Qwen4-35B-A3B GGUF without an embedded MTP head,
pass `--mtp-file PATH` to enable a standalone single-layer GGUF head in
`--prompt` or `--requests` mode. Keep the tokenizer in the main GGUF.

## Performance

Primary text tables below report **Offline CLI Microbench** runs (`vesperforge
--streams W`) alongside HTTP and CLI baselines. Text runs use greedy
decoding and share checkpoints where supported. When a series includes new
external receipts, its table rows show known versions.
See the [benchmark site](https://vesperforge.dev/#benchmarks) for the version at
each measured Vesperforge curve point and the collapsed
[historical runtime settings](docs/benchmarks.md#per-machine-ttft-and-e2e-tables)
for imported baselines such as oMLX, oMLX Lightning and inferd. Each cell's
`engineVersion` in [`benchmarks/results/`](benchmarks/results/) gives the
recorded version when known. The tables also cover vllm-metal, SGLang-MLX and ComfyUI.
Historical `llama.cpp b13132` runs on M5 Ultra and M5
Pro used `-kvu` for unified KV, and the [M5 Ultra `1M W=4` stall](docs/benchmark-history.md#additional-runtimes-on-apple-m5-ultra-256-gib)
was recorded with `b13019`.

On M5 Ultra, the Vesperforge v0.0.49 SafeTensors sweep for Qwen4-35B-A3B cuts
prompts at natural conversation boundaries at every stop, with 1,039,578 to
1,039,916 tokens per stream at `1M`. Historical competitor rows at the
shorter stops use fixed-length prompts. Context labels indicate target
depths. See the [prompt and checkpoint rules](docs/benchmarks.md#precision-and-fairness-rules)
for the other models and hosts.

`W` is the number of submitted concurrent streams. The active decode width
can vary with runtime scheduling. `TG` is generated tokens (`out - 1`) over the union of
active `[first_token, last_token]` decode intervals, `E2E` is
batch wall time from admission to last token, `TTFT` is `min / max` time to
first token (`n/a` when upstream receipts omitted per-stream first tokens), and
memory is peak process physical footprint (`0.0 MiB` host swap delta across every
Vesperforge cell). See [`docs/benchmarks.md`](docs/benchmarks.md) for the full
[per-machine TTFT and E2E tables](docs/benchmarks.md#per-machine-ttft-and-e2e-tables)
(with collapsed runtime commands and flags),
continuous-batching tradeoffs, reproduction commands and full `8K` to `1M`
scaling curves.

Engine timing is measured inside the runtime, while SSE timing uses the first
and last token-bearing events received by the client and includes transport.
For new external receipts, steady decode (`tg_active`) appears in parentheses
only with complete native decode-step timing that excludes warm-up. Historical
imports retain upstream values. Missing step timings prevent independent
recalculation of some of those values.

### Apple M5 Ultra (256 GiB): language models

DeepSeek-V4.1-Flash v0.0.49 covers `8K` to `200K` at `W=1` and `W=4`.

Qwen3.8-Flash-Next v0.0.49 cuts prompts at natural conversation boundaries
within the native 262,144-token context. It covers `8K` to `256K` at `W=1`
and `W=4`. The other four points retain v0.0.14 and fixed-length prompts.
The retained `512K` and `1M` points use 4× YaRN, with 998,000 tokens per
stream at `1M`.

<!-- benchmarks:m5-ultra-text -->
| Model | Format | Ctx | W | Runtime | Prefill tok/s | TG tok/s | E2E s | TTFT s | Memory GiB |
| --- | --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | SafeTensors | 1M | 1 | Vesperforge | 7,667.5 | 216.2 (222.5) | 136.2 | 135.6 | 65.0 |
| Qwen4-35B-A3B | SafeTensors | 1M | 1 | oMLX | 6,522.6 | 90.5 | 160.8 | 159.4 | 96.4 |
| Qwen4-35B-A3B | SafeTensors | 1M | 1 | oMLX Lightning | 6,147.1 | 61.3 | 171.3 | 169.2 | 84.0 |
| Qwen4-35B-A3B | SafeTensors | 1M | 1 | `inferd 0.7.3` (`exact`, BF16 KV) | 2,208.1 | 114.6 | 472.1 | 471.0 | 187.2 |
| Qwen4-35B-A3B | SafeTensors | 1M | 1 | `inferd 0.7.3` (`fast`, 8-bit KV) | 2,214.9 | 114.8 | 470.7 | 469.6 | 181.7 |
| Qwen4-35B-A3B | SafeTensors | 1M | 4 | Vesperforge | 7,617.7 | 332.1 (336.6) | 547.5 | 545.9 / 545.9 | 132.6 |
| Qwen4-35B-A3B | SafeTensors | 1M | 4 | oMLX | n/a | n/a | n/a | n/a | >218 (aborted) |
| Qwen4-35B-A3B | SafeTensors | 1M | 4 | oMLX Lightning | 6,041.8 | 11.8 (16.9) | 715.0 | 672.0 / 688.5 | 183.7 |
| Qwen4-35B-A3B | GGUF | 1M | 1 | Vesperforge | 6,522.5 | 90.8 (92.5) | 160.8 | 159.4 | 63.6 |
| Qwen4-35B-A3B | GGUF | 1M | 1 | `llama.cpp b13132` (`-kvu`) | 1,599.3 | 33.4 | 653.9 | 650.1 | 57.5 |
| Qwen4-35B-A3B | GGUF | 1M | 4 | Vesperforge | 6,118.6 | 196.3 (198.9) | 682.3 | 679.7 / 679.7 | 125.3 |
| Qwen4-35B-A3B | GGUF | 1M | 4 | `llama.cpp b13019` | stalled | stalled | n/a | n/a | 122.7 (0% GPU) |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 1 | Vesperforge | 4,115.7 | 146.5 (148.0) | 243.4 | 242.5 | 134.1 |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 1 | oMLX | 3,951.7 | 65.6 | 254.5 | 252.5 | 163.5 |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 1 | oMLX Lightning | 3,782.6 | 34.4 | 267.5 | 263.8 | 153.1 |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 4 | Vesperforge | 3,833.9 | 169.6 (178.4) | 1,044.2 | 1,041.2 / 1,041.2 | 210.2 |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 4 | oMLX | n/a | n/a | n/a | n/a | >218 (aborted) |
| Qwen3.8-Flash-Next | SafeTensors | 1M | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | >218 (aborted) |
| GLM-5.3-Flash | SafeTensors | 200K | 1 | Vesperforge | 1,919.2 | 68.7 (68.7) | 106.1 | 104.2 | 179.5 |
| GLM-5.3-Flash | SafeTensors | 200K | 1 | oMLX | 1,936.5 | 55.2 | 104.4 | 102.1 | 180.1 |
| GLM-5.3-Flash | SafeTensors | 200K | 4 | Vesperforge | 1,930.2 | 108.5 (108.8) | 419.4 | 414.7 / 414.7 | 187.2 |
| GLM-5.3-Flash | SafeTensors | 200K | 4 | oMLX | 1,949.7 | 23.7 (65.6) | 395.3 | 373.9 / 390.0 | 193.1 |
| DeepSeek-V4.1-Flash | SafeTensors | 200K | 1 | Vesperforge | 2,972.1 | 144.2 (146.9) | 67.5 | 66.7 | 207.6 |
| DeepSeek-V4.1-Flash | SafeTensors | 200K | 4 | Vesperforge | 2,436.1 | 137.5 (137.7) | 333.1 | 329.4 / 329.4 | 209.2 |
| Ling-3.2-air | SafeTensors (`FP8`) | 1M | 1 | Vesperforge | 771.1 | 45.6 (45.6) | 1,299.4 | 1,296.6 | 134.1 |
| Ling-3.2-air | SafeTensors (`FP8`) | 1M | 4 | Vesperforge | 777.4 | 50.6 (51.1) | 5,158.9 | 5,148.8 / 5,148.8 | 160.9 |
| Inkling-2-Mini | SafeTensors (`NVFP4`/`MXFP8`) | 1M | 1 | Vesperforge | 1,188.2 | 28.5 (28.5) | 847.5 | 843.0 | 54.4 |
| Inkling-2-Mini | SafeTensors (`NVFP4`/`MXFP8`) | 200K | 4 | Vesperforge | 3,194.5 | 63.7 (64.1) | 259.6 | 251.7 / 251.7 | 49.8 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | Vesperforge | 864.6 | 45.9 (45.9) | 234.0 | 231.3 | 33.6 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | oMLX | 862.0 | 26.6 | 237.3 | 232.5 | 34.0 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | `vllm-metal 0.34.0` | 646.5 | 27.4 | 314.6 | 310.0 | 71.7 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | `SGLang-MLX` | 815.5 | 29.4 | 250.1 | 245.7 | 58.1 |
| Qwen3.8-27B | SafeTensors | 200K | 4 | Vesperforge | 868.2 | 72.7 (73.5) | 917.3 | 910.3 / 910.3 | 72.4 |
| Qwen3.8-27B | SafeTensors | 200K | 4 | oMLX | 833.1 | 5.2 (21.9) | 1,028.8 | 931.2 / 1,015.3 | 105.6 |
| Qwen3.8-27B | SafeTensors | 200K | 4 | `vllm-metal 0.34.0` | 548.1 | 0.4 (1.6) | 1,548.7 | 397.5 / 1,543.5 | 97.8 |
| Qwen3.8-27B | SafeTensors | 200K | 4 | `SGLang-MLX` | n/a | n/a | n/a | n/a | >218 (aborted) |
<!-- /benchmarks:m5-ultra-text -->

### Apple M5 Max (64 GiB): language models

On 64 GiB unified memory (`52 GiB` safety guard), automatic `F_NOCACHE` disk
streaming saves `7.5` to `13.5 GiB` against oMLX default (up to `14.2 GiB` vs
oMLX Lightning).

<!-- benchmarks:m5-max-text -->
| Model | Format | Ctx | W | Runtime | Prefill tok/s | TG tok/s | E2E s | TTFT s | Memory GiB |
| --- | --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | Vesperforge | 3,269.4 | 104.0 | 81.4 | 80.2 | 35.3 |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | oMLX | 5,162.8 | 96.7 | 52.1 | 50.8 | 45.3 |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | oMLX Lightning | 4,914.6 | 91.9 | 54.7 | 53.3 | 45.3 |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | Vesperforge | 3,843.1 | 229.2 | 138.6 | 136.4 / 136.4 | 41.1 |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | oMLX | 5,443.4 | 46.7 (87.6) | n/a | n/a / 96.3 | 52.0 |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | >52 (aborted) |
| Qwen4-35B-A3B | GGUF | 128K | 1 | Vesperforge | 4,374.8 | 69.5 | 31.8 | 30.0 | 34.0 |
| Qwen4-35B-A3B | GGUF | 128K | 4 | Vesperforge | 4,497.5 | 105.1 | n/a | n/a / 116.7 | 41.8 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | Vesperforge | 482.4 | 18.1 | 421.6 | 414.6 | 28.2 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | oMLX | 486.0 | 16.9 | 419.0 | 411.5 | 31.3 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | Vesperforge | 679.8 | 40.1 | 398.3 | 385.6 / 385.6 | 32.8 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | oMLX | 670.8 | 9.2 (13.8) | n/a | n/a / 390.8 | 42.9 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | `inferd 0.7.0` (`exact`) | 916.9 | 1.7 | n/a | n/a / 286.1 | 51.4 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | `inferd 0.7.0` (`fast`) | n/a | n/a | n/a | n/a | stopped at 51.4 |
<!-- /benchmarks:m5-max-text -->

### Apple M5 Pro (64 GiB): language models

<!-- benchmarks:m5-pro-text -->
| Model | Format | Ctx | W | Runtime | Prefill tok/s | TG tok/s | E2E s | TTFT s | Memory GiB |
| --- | --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | Vesperforge | 1,892.0 | 80.9 (82.9) | 148.9 | 147.4 | 38.4 |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | oMLX `0.8.6rc1` | 1,761.8 | 54.3 | 160.6 | 158.2 | 47.6 |
| Qwen4-35B-A3B | SafeTensors | 256K | 1 | oMLX Lightning `0.8.6rc1` | 1,624.6 | 50.0 | 174.1 | 171.6 | 48.4 |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | Vesperforge | 2,098.3 | 80.2 (106.2) | 272.9 | 266.5 / 268.0 | 42.2 |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | oMLX `0.8.6rc1` | n/a | n/a | n/a | n/a | >52 (aborted) |
| Qwen4-35B-A3B | SafeTensors | 128K | 4 | oMLX Lightning `0.8.6rc1` | n/a | n/a | n/a | n/a | >52 (aborted) |
| Qwen4-35B-A3B | GGUF (`Q4_K_M`) | 256K | 1 | Vesperforge | 1,994.3 | 51.0 (51.9) | 142.3 | 139.8 | 38.4 |
| Qwen4-35B-A3B | GGUF (`Q4_K_M`) | 256K | 1 | `llama.cpp b13132` (`-kvu`) | 758.7 | 39.1 | 370.7 | 367.4 | 36.7 |
| Qwen4-35B-A3B | GGUF (`Q4_K_M`) | 128K | 4 | Vesperforge | 2,132.2 | 81.4 (110.4) | 268.4 | 262.2 / 263.7 | 42.7 |
| Qwen4-35B-A3B | GGUF (`Q4_K_M`) | 128K | 4 | `llama.cpp b13132` (`-kvu`) | 779.2 | 0.9 | 725.2 | 184.7 / 721.6 | 43.7 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | Vesperforge | 199.8 | 8.7 | 1,113.1 | 1,098.5 | 29.7 |
| Qwen3.8-27B | SafeTensors | 200K | 1 | oMLX `0.8.5` | 207.5 | 8.5 | 1,072.4 | 1,057.7 | 32.2 |
| Qwen3.8-27B | GGUF (`Q4_0`) | 200K | 1 | Vesperforge | 205.8 | 11.5 | 1,051.5 | 1,040.5 | 32.3 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | Vesperforge | 314.9 | 16.6 (16.6) | 895.6 | 865.0 / 865.0 | 35.4 |
| Qwen3.8-27B | SafeTensors | 64K | 4 | oMLX `0.8.5` | 302.5 | 6.0 (24.5) | 910.3 | 825.6 / 900.3 | 38.4 |
| Qwen3.8-27B | GGUF (`Q4_0`) | 64K | 4 | Vesperforge | 325.0 | 18.3 (18.3) | 865.8 | 838.1 / 838.1 | 40.1 |
<!-- /benchmarks:m5-pro-text -->

### Apple M6 (16 GiB): language models

<!-- benchmarks:m6-text -->
| Model | Format | Ctx | W | Runtime | Prefill tok/s | TG tok/s | E2E s | TTFT s | Memory GiB |
| --- | --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Qwen3.8-27B | SafeTensors | 16K | 1 | Vesperforge | 297.8 | 14.0 (14.0) | 63.8 | 54.7 | 10.2 |
| Qwen3.8-27B | SafeTensors | 16K | 1 | oMLX `0.8.7` | 99.0 | 13.8 | 173.7 | 164.5 | 12.1 |
<!-- /benchmarks:m6-text -->

### Image generation (M5 Ultra, M5 Max, M5 Pro and M6)

<!-- benchmarks:images -->
| Host | Model | Format | Size | W | Runtime | s/image | Memory GiB |
| --- | --- | --- | --- | --: | --- | --: | --: |
| M5 Ultra (256 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 58.4 | 16.0 |
| M5 Ultra (256 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` (`BF16`) | 64.8 | 25.6 |
| M5 Ultra (256 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | ComfyUI | 90.1 | 33.0 |
| M5 Ultra (256 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 4 | Vesperforge | 57.5 | 20.6 |
| M5 Ultra (256 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 4 | ComfyUI | 90.2 | 34.8 |
| M5 Ultra (256 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | Vesperforge | 9.3 | 14.8 |
| M5 Ultra (256 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | Vesperforge | 12.6 | 25.8 |
| M5 Ultra (256 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | `mflux 0.24.0` | 20.3 | 59.3 |
| M5 Ultra (256 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | `stable-diffusion.cpp` | 77.6 | 14.7 |
| M5 Ultra (256 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | Diffusers MPS `0.43.0` | 29.5 | 28.5 |
| M5 Ultra (256 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 2.7 | 5.0 |
| M5 Ultra (256 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` | 5.6 | 50.3 |
| M5 Ultra (256 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 43.8 | 8.3 |
| M5 Ultra (256 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 13.5 | 5.1 |
| M5 Ultra (256 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` | 17.0 | 50.3 |
| M5 Ultra (256 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 61.7 | 8.3 |
| M5 Max (64 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 122.9 | 17.0 |
| M5 Max (64 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` (`BF16`) | 112.7 | 25.5 |
| M5 Max (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | Vesperforge | 14.3 | 14.9 |
| M5 Max (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | Vesperforge | 22.6 | 25.8 |
| M5 Max (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | `stable-diffusion.cpp` | 99.8 | 14.2 |
| M5 Max (64 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 4.1 | 9.9 |
| M5 Max (64 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 57.6 | 8.0 |
| M5 Max (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 22.1 | 9.9 |
| M5 Max (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` | n/a | 49.2 (swap guard) |
| M5 Max (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 92.1 | 4.7 |
| M5 Pro (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | Vesperforge | 33.4 | 14.6 |
| M5 Pro (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | Vesperforge | 46.6 | 25.6 |
| M5 Pro (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`8-bit`) | 1024×1024 | 1 | `mflux 0.24.0` | 74.3 | 49.5 |
| M5 Pro (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | `mflux 0.24.0` | 83.6 | 50.0 |
| M5 Pro (64 GiB) | Krea 2 Turbo, 8 steps | SafeTensors (`BF16`) | 1024×1024 | 1 | `stable-diffusion.cpp` | 218.3 | 27.0 |
| M5 Pro (64 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 9.3 | 4.8 |
| M5 Pro (64 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` | 13.6 | 49.1 |
| M5 Pro (64 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 86.0 | 8.0 |
| M5 Pro (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 52.3 | 4.8 |
| M5 Pro (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` | 60.4 | 49.1 |
| M5 Pro (64 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 189.3 | 8.0 |
| M5 Pro (64 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 230.6 | 15.9 |
| M5 Pro (64 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | `mflux 0.24.0` (`BF16`) | 255.5 | 25.4 |
| M6 (16 GiB) | Krea 2 Turbo, 8 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 50.0 | 8.6 |
| M6 (16 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 12.1 | 4.5 |
| M6 (16 GiB) | Anima Turbo, 10 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 157.4 | 7.7 |
| M6 (16 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 68.7 | 4.5 |
| M6 (16 GiB) | Anima Base, 30 steps | SafeTensors | 1024×1024 | 1 | `stable-diffusion.cpp` | 263.0 | 7.8 |
| M6 (16 GiB) | MOSS-Image, 50 steps | SafeTensors | 1024×1024 | 1 | Vesperforge | 439.1 | 8.6 |
<!-- /benchmarks:images -->

All rows run the release binaries with default flags (`--precision auto`) and
no environment overrides. The [benchmark panels and full table](https://vesperforge.dev/#benchmarks)
label checkpoints using the public repository recorded for each run or the
measured weight format when the source is unrecorded. The SafeTensors rows
for `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `GLM-5.3-Flash` and `Qwen3.8-27B`
describe the 4-bit MLX weights measured in those runs.

The `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` and `GLM-5.3-Flash` SafeTensors
checkpoints include a speculative head.
`DeepSeek-V4.1-Flash` runs the 3-bit mixed-precision MLX checkpoint with its
native 3-layer DSpark speculative drafter at `W=1` (`0 ULP` verification). The original v0.0.22
`Ling-3.2-air` runs used `inclusionAI/Ling-3.2-air` in native block-`FP8` SafeTensors
(`120.4 GiB`) with its `NextN` speculative head at `W=1`. The original v0.0.22
`Inkling-2-Mini` runs used `thinkingmachines/Inkling-2-Mini` in native `NVFP4`/`MXFP8`
SafeTensors (`18.3 GiB`) with its 3-layer DSpark speculative head at `W=1`.
On M5 Ultra, the v0.0.36 `Inkling-2-Mini` `200K` runs at `W=1` and `W=4`
cut prompts at natural conversation boundaries. The v0.0.35 `8K` runs and
the v0.0.22 `1M` run used concatenation and truncation.
From v0.0.33 through v0.0.42, Inkling skipped DSpark for prompts of 262,144 tokens
or more. Since v0.0.43, it drafts at every prompt length.
`Qwen3.8-27B` GGUF rows run
`unsloth/Qwen3.8-27B-GGUF` in `Q4_0` (where Vesperforge automatically activates the embedded
speculative head at `82.6%` to `87.4%` acceptance). `Qwen4-35B-A3B` GGUF rows run
`ggml-org/Qwen4-35B-A3B-GGUF` in three-shard `Q4_K_M` without a speculative head.
With the speculative head in `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`), Vesperforge reaches `194.9 tok/s` (`W=1`,
`69.0 GiB`) and `234.6 tok/s` (`W=4`, `136.7 GiB`) at `1M` context. `inferd 0.7.3` ran a fresh server per cell (`186.7` to `187.2 GiB` exact, `181.2` to `181.7 GiB` fast) and exceeded its default `1,800 s` `INFERD_EVENT_TIMEOUT` on the fourth stream at `1M W=4` (`188.9 GiB` exact, `183.4 GiB` fast). `MOSS-Image` runs native `BF16` block projections with an `FP32` residual trunk and direct Diffusers compact VAE loading, leading `mflux 0.24.0` across all measured single-image resolutions on both M5 Ultra (`-7.4%` to `-12.7%` time, `-21%` to `-38%` memory across `512×512` to `2048×2048`) and M5 Pro (`-9.7%` to `-12.3%` time, `-36.9%` to `-41.9%` memory across `512×512` to `1536×1536`).
The M5 Ultra `W=4` row reports a separate four-image queue. Full [per-machine TTFT and E2E tables](docs/benchmarks.md#per-machine-ttft-and-e2e-tables), `8K` to `1M` curves, `unsloth` `UD-Q4_K_XL` GGUF results
and reproduction steps live in [`docs/benchmarks.md`](docs/benchmarks.md) and
interactively on [vesperforge.dev](https://vesperforge.dev/).

## Install

Prebuilt releases target Apple silicon on macOS 26.2 or newer and bundle Apple
MLX `0.32.5` (`libmlx.dylib`, `libjaccl.dylib`, `mlx.metallib`, runtime Metal
kernel headers and bundled license files). No Python or MLX install is needed.

Vesperforge is optimized for Apple M5-series chips. It also runs on M1 to M4,
with lower performance on some paths.

```sh
brew tap darkskygit/vesperforge https://github.com/darkskygit/Vesperforge
brew install vesperforge
```

Starting with v0.0.56, each
[GitHub release](https://github.com/darkskygit/Vesperforge/releases) includes
one `vesperforge-<version>-aarch64-apple-darwin.tar.gz` archive. Verify its
companion `.tar.gz.sha256` with `shasum -a 256 -c` before unpacking. The
`bin/` directory holds the inference binaries and `vesperforge-harness`.
The inference binaries find the bundled MLX in `lib/` through
`@executable_path/../lib` and compile custom kernels with the runtime Metal
headers in `include/`. You can move the unpacked directory as a unit.

### Harness

Starting with v0.0.56, `brew install vesperforge` also installs
`vesperforge-harness`. The executable serves the bundled Web client and
Recovery and also supports ACP and JavaScript worker mode.
It runs without Apple MLX and connects to a model endpoint you provide.
If that endpoint serves one request at a time, pass `--streams N` to `serve` or
`acp` so team runs share `N` model streams fairly. Without it, team model steps
go to the endpoint as they come.
See the [harness startup and source build instructions](docs/harness/architecture.md#12-distribution-and-source-builds).

### From source

Requirements: macOS on Apple silicon, Rust 1.92 or newer, and Apple MLX
`0.32.5` headers and `libmlx.dylib`. NAX kernels need an M5-class GPU. Non-NAX
Apple silicon GPUs use the `simdgroup_matrix` sparse QSA prefill kernel and
portable fallback paths.

```sh
export MLX_ROOT=/path/to/mlx   # contains include/mlx/mlx.h and lib/libmlx.dylib
cargo build --workspace --bins --release --locked
DYLD_LIBRARY_PATH="$MLX_ROOT/lib" cargo test --workspace --lib --bins --tests --release --locked
```

`tools/release.sh mlx <dir>` fetches the pinned MLX `0.32.5` headers and
libraries from the `mlx-metal` wheel into `<dir>/mlx`. Without `MLX_ROOT`,
`build.rs` also checks for the MLX framework bundled with an installed
[oMLX](https://github.com/jundot/omlx) app; all sparse-attention, sampling,
diffusion and super-resolution Metal kernels compile inline and run on any
standard MLX `0.32.5` installation without external `.metallib` files.
Pushing a `v*` tag runs `.github/workflows/release.yml`. It builds the inference
binary and the harness with its embedded Web client, verifies both from the
relocated archive, and publishes that archive. Engine CI runs the engine,
CLI and server tests. Harness CI runs the harness, Web and desktop checks.

## Usage

```sh
flash=/path/to/models/Qwen3.8-Flash-Next
qwen4=/path/to/models/Qwen4-35B-A3B
glm=/path/to/models/GLM-5.3-Flash
qwen27=/path/to/models/Qwen3.8-27B

./target/release/vesperforge --model "$flash" --prompt 'What is 17 plus 25?'
./target/release/vesperforge --model "$glm" --image first.png --image second.png \
  --prompt 'Give the main color of each photo in input order.'
./target/release/vesperforge --model "$qwen27" --mtp --json --prompt 'Name the capital of Japan.'
```

`--prompt` (or `-p`, plus piped stdin when non-interactive, or `--prompt-file -`) generates until EOS (up to the model's `max_position_embeddings`) unless `--max-tokens` / `-n` sets a cap or `--context-length` overrides the runtime KV budget. `--model` accepts `-m` and `--flag=value` syntax. `--image` may be repeated in order, `--system` sets a system message, `--thinking` enables the checkpoint's reasoning mode, `--hide-thinking` hides `<think>...</think>` blocks on stdout, `--raw` skips chat-template formatting for base-model continuation, `--quiet` (`-q`) suppresses non-fatal stderr diagnostics and `--dry-run` renders and tokenizes without loading weights. Text runs support stateless sampling via `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` (`[-2, 2]`, subtracted from logits of committed output tokens only), `--seed` (`u64` or `random`, which samples from the OS CSPRNG when `temperature > 0`) and repeatable `--stop` sequences (`1..=4` strings). `--json` prints one result object with `text`, `prompt_tokens`, `cached_tokens`, `generated_tokens`, `stop_reason`, `prefill_seconds` and `generation_seconds`, plus `reasoning` when reasoning events are emitted, `seed` when sampling, and `glm_wired`, `mtp` and `dspark` when applicable. Flash route counters print to stderr on single-prompt runs, while process memory and route counters are reported in the final summary record of `--requests` batch mode. `--context-cache DIR` works with text-only `--prompt` and `--requests` runs and restores the longest cached prefix of a text prompt from `DIR` before storing the new prefix, so a repeated or extended prompt skips the prefill of its cached part with the same output bits. Pass `--context-cache-max-gib N` alongside `--context-cache DIR` to collect old segments above `N` GiB at the end of the run. If another process already holds the lock on `DIR`, the CLI prints a note on stderr and continues without disk caching. It is not supported on `ERNIE-5.5-Flash-Preview`. Use `-V` / `--version` to print the build version and `--glm-sparse-nax` to force the GLM sparse NAX route. Replace a checkpoint file with an atomic rename while a model runs. Writing into a file that the model streams makes every later request fail until a restart.

For text prompts without an external draft, `--json` includes `output_tokens_sha256`. Compare it with the digest in the external draft receipt to verify token parity.

Use `--wired-gib N` to override the text model's Metal wired budget in GiB. Set
`VESPERFORGE_ENGRAM_STREAM=auto|always|never` to control table placement.
`VESPERFORGE_STREAM_CACHE_MIB` overrides the PLE hot-row cache limit, which
defaults to 256 MiB and can grow to 1024 MiB on hosts with sufficient memory
outside the wired pool. Prompt JSON and batch summaries include `ple_stream`
for models with PLE tables. See [table streaming and memory](docs/operations.md#table-streaming-and-memory).

### Concurrent streams

`--requests` reads one JSON object per line and serves them on `1`, `2`
(default) or `4` stream slots (`--streams`). DeepSeek-V4.1-Flash accepts
any slot count from `1` to `32` and prefills up to four streams per cohort.
Each request needs a unique `id`
and either `prompt` or `prompt_ids`. Optional fields are `system`, `thinking`,
`max_tokens` (default `128`), `ignore_eos`, `precision`, `contract`, `stream`
(or pass `--stream` / `VESPERFORGE_BATCH_STREAM=1` for all requests),
`sampling` (`temperature`, `top_p`, `top_k`, `presence_penalty`, `seed`, `stop_token_ids`),
`output` (`json_object` or `json_schema`), `tools`, `parallel_tool_calls`,
`strict_tools`, `warmup` and `return_token_ids`. Set `return_token_ids` to include the generated IDs as
`token_ids` in the completed request row. `prompt_ids` cannot be combined with `system`,
`thinking` or `tools`, and `strict_tools` requires `tools`. A request with
`"warmup": true` stays out of the `timed_*` fields of the summary.

```sh
printf '%s\n' \
  '{"id":"a","prompt":"Name the capital of Japan.","max_tokens":32}' \
  '{"id":"b","prompt":"What is 17 plus 25?","max_tokens":64}' |
  ./target/release/vesperforge --model "$flash" --requests - --streams 4
```

Results are JSONL in completion order. Failed request lines preserve `"status": "error"` and `"stop_reason"`, and include `"error_detail"` with the 1-based input line number and reason. When `--requests -` reads from a pipe or stdin without `--context-length`, the CLI prefetches through the first valid request before model load so YaRN scaling matches seekable request files. The last record reports active-step decode throughput (`native_tg_active` and `timed_native_tg_active`), process memory, route counters and optional `sentinel` counts (when `--sentinel` is not `off`). Batch requests are text-only.

### Precision and fallback

| Flag | Values | Effect |
| --- | --- | --- |
| `--precision` | `auto` (default), `exact`, `fast` | `exact` runs canonical exact kernels (`TF32`/`FP32` for `MOSS-Image`). `auto` enables ragged cohort prefill sharing, `AUTO_CERTIFIED` plans in `src/precision.rs`, the approved sparse QSA prefill attention kernel with bit-exact block selection, `Ling-3.2` fused Metal kernels, `ERNIE-5.5` prefill kernels, and native `BF16` block projections with an `FP32` residual trunk for `MOSS-Image`. `fast` adds plans in `FAST_CERTIFIED`, which is currently empty so text runs match `auto`. Set `VESPERFORGE_CANDIDATE_PLAN` to select a candidate plan for gating. A request's `"precision"` overrides the flag, and while an exact request is active, new `auto` requests also run exact. |
| `--sentinel` | `off`, `shadow` (default), `active` | Batch mode only. Watches each lane for non-finite logits, repeated-token loops and a broken output `"contract"` (`"json"` or `{"json_schema": ...}`). `shadow` counts only. `active` replays a lossy lane once with the exact plan when a prompt frontier is available and nothing was streamed yet (subject to a 2% wall-clock token bucket with a 60 s burst, recording `fallback_suppressed` when exhausted), otherwise marks it `fallback_recommended`. Exact lanes are only counted. |
| `--mtp` / `--no-mtp` | | In `--requests` batch mode, `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` MTP (at `--streams` 1, 2 or 4), `GLM-5.3-Flash` NextN and `Ling-3.2-air` NextN (at `--streams` 1, 2 or 4) load by default. DSpark loads by default when wired memory headroom allows in single-prompt (`W=1`) and `--requests --streams 1` runs on `DeepSeek-V4.1-Flash`, and in both single-prompt (`W=1`) and `--requests` (`--streams` 1, 2 or 4) runs on `Inkling-2-Mini` and `ERNIE-5.5-Flash-Preview`. DeepSeek Trellis checkpoints also default to three DSpark drafts per lane for two to four streams on GPUs with more than 32 cores and at least 192 GiB of physical memory and a recommended Metal working set of at least 160 GiB. Set `VESPERFORGE_DSV41_DSPARK_BATCH_K=0` to disable batched DeepSeek DSpark or `1..5` to set the cap for two to 32 streams when memory permits. From position 262,144, Inkling-2-Mini verifies at most two DSpark drafts per lane at one or two streams and one at three or four, and at most three copied tokens. Single-prompt runs enable MTP or NextN with `--mtp` (not allowed with `--image`). A single Flash-Next, Qwen4 MoE or Ling-3.2-air stream also verifies up to six tokens copied from a 6-gram history match anchored on the draft (`VESPERFORGE_COPY_DRAFT=0` turns this off). One to four Inkling-2-Mini streams verify up to seven copied tokens per lane in place of DSpark drafts under the same switch. ERNIE-5.5-Flash-Preview streams verify up to seven copied tokens at one stream, three per lane at two and one per lane at three or four under the same switch. `--no-mtp` disables MTP, NextN, and `Inkling-2-Mini` or `ERNIE-5.5-Flash-Preview` DSpark, while `VESPERFORGE_MTP=0` (or `VESPERFORGE_DSV41_DSPARK=0` for DeepSeek, `VESPERFORGE_FLASH_MTP=0` for Flash-Next/Qwen4, `VESPERFORGE_GLM_MTP=0` for GLM) disables speculative heads including `DeepSeek-V4.1-Flash` DSpark. `--mtp-probe` reports the head's hit rate without using it (single-prompt only, unsupported on `DeepSeek-V4.1-Flash`, `Inkling-2-Mini` and `ERNIE-5.5-Flash-Preview`). |
| `--mtp-file` | GGUF file | Enable the matching single-layer Flash-Next or Qwen4 MoE MTP head for a GGUF `--model` without embedded MTP. Requires greedy unconstrained decoding and an MTP-compatible precision plan. Conflicts with `--no-mtp` and `--draft-model`. |
| `--draft-model` | directory | Opt-in external Apache-2.0/MIT DFlash2 speculative draft model directory (`Qwen3.8-27B` `W=1..4`, `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` `W=1`). Supports greedy and unconstrained sampled decoding with `presence_penalty == 0`. On a NAX GPU, `auto` and `fast` use NAX projections for eligible eight-row Qwen3.8-27B verification at `W=1`. Requests with an output grammar or nonzero `presence_penalty` use ordinary decoding. Unsupported with `--image`, `--mtp` or `--mtp-probe`. |
| `--draft-quant` | `q4` (default), `q8`, `bf16` | Weight layout for `--draft-model`. Requires `--draft-model`. Eight-row NAX projection verification requires a Q4 draft with a block size of at least eight and supported affine target projections. |
| `--convert-target` | `auto` (default), `bf16`, `q8`, `oq4` | Layout of Hugging Face `FP8` and activation-order `GPTQ` weights. `auto` picks the widest layout whose weights fit in half of the host memory. `oq4` packs routed experts at `4-bit` and the other weights at `8-bit`. |
| `--quant-cache` | directory | Keeps converted Hugging Face or GGUF checkpoints as MLX shards and loads them from there next time. Set `VESPERFORGE_QUANT_CACHE_DIR` to opt in without passing `--quant-cache` (an explicit `--quant-cache` takes precedence, and there is no default directory). |

Model-specific switches are `VESPERFORGE_*` environment variables; the
defaults are the qualified configuration and each switch exists to select
the stock control in an A/B run. They are documented next to the code that
reads them and in [`docs/`](docs).

### Images (`vesperforge image`)

```sh
./target/release/vesperforge image --model /path/to/models/MOSS-Image \
  --prompt 'A red sphere to the left of a blue cube on a matte gray surface.' \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output sphere.png

./target/release/vesperforge image --model /path/to/models/MiniMax-H3-Image \
  --prompt 'A red sphere to the left of a blue cube on a matte gray surface.' \
  --width 1024 --height 1024 --seed 42 --output h3_sphere.png

./target/release/vesperforge image --model /path/to/models/Anima-Base-v1.0-Diffusers \
  --prompt 'A serene sunlit anime courtyard with cherry blossoms.' \
  --width 1024 --height 1024 --steps 30 --cfg 4 --shift 3 --sampler er_sde \
  --seed 42 --output anima_courtyard.png

./target/release/vesperforge image --model /path/to/models/Krea-2 \
  --variant turbo --prompt 'A stone lighthouse overlooking calm turquoise cliffs at sunrise.' \
  --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 --output krea2_lighthouse.png
```

`vesperforge image` detects `MOSS-Image`, `MiniMax-H3-Image`, `Anima` and `Krea 2`
automatically from `-m` / `--model` or explicit component paths,
prints a JSON result to stdout, accepts `--flag=value` syntax, `-p` / `--prompt-file`, `-o` / `--output`, piped stdin prompts,
`--seed random` (defaulting to `42` when omitted), `-q` / `--quiet`, and
writes a UTF-8 `vesperforge` JSON metadata `iTXt` chunk into each PNG before `IEND`
unless `--no-metadata` is set. Prompt truncation (above `512` tokens on Anima or
`473` user tokens on Krea 2) and `--negative` ignored at `cfg <= 1.0` emit stderr
warnings (and `"prompt_truncated": true` in JSON). A `MOSS-Image` root holds
`DiffusionModels/moss_image_sft_bf16.safetensors` (or a single unique `.safetensors`
weight under `DiffusionModels/`, `TextEncoders/`, `VAE/`),
`DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json` (or `tokenizer.json`),
`TextEncoders/qwen3.5_9b_bf16.safetensors` and `VAE/flux2-vae.safetensors`
(or Diffusers compact `VAE/flux2-vae_small.safetensors` / `vae/diffusion_pytorch_model.safetensors`). A
`MiniMax-H3-Image` root holds the official Diffusers `text_encoder/`,
`transformer_diffusers/`, `vae_diffusers/` and `tokenizer/` directories and
runs staged 6-step PDD inference with 256px tiled ViT-VAE decoding (tested at
`1024 × 1024` and non-square `1280 × 768` against the Diffusers BF16 reference
with matching composition and geometry, accepting multiples of 32 from 32 to
4096). An `Anima` root accepts either the official 6-directory Diffusers layout
(`text_encoder/`, `text_conditioner/`, `transformer/`, `vae/`, `tokenizer/`,
`t5_tokenizer/`) or single-file `.safetensors` checkpoints (`net.*` or
`model.diffusion_model.*`, including 28-layer Base/Turbo, 40-layer 2.9B, and
Conference-4 `W8A8` `int8_convrot` weights) with `--t5-tokenizer`,
`--schedule simple|linspace`, `--sampler euler|er_sde`, and dual-domain
`--lora path[:scale]` adapters targeting both DiT blocks and `llm_adapter`.
A `Krea 2` root accepts either Diffusers directories or single-file /
`split_files/` `.safetensors` checkpoints (`BF16`, Conference-4 `W8A8`
`int8_convrot`, scaled `F8_E4M3`, `MXFP4`, or `NVFP4` DiT weights for Raw and Turbo variants) with `--variant raw|turbo`,
`--sampler euler|er_sde`, unified `--cfg >= 1.0` (mapped to Krea guidance
`cfg - 1.0`), and `--lora path[:scale]` adapters. `--transformer`,
`--text-encoder`, `--tokenizer`, `--t5-tokenizer` and `--vae` override single
components. For `MOSS-Image`, `--precision auto` (default) uses native `BF16`
block projections with an `FP32` residual trunk (pass `--precision exact` for full `TF32`/`FP32`
weights), `--sampler euler` (default, 50 steps) keeps exact Euler integration,
while `--sampler unipc` selects a UniPC-style
second-order predictor-corrector (30 steps recommended, with trajectories that
differ from 50-step Euler). `--queue jobs.json` renders a list of
`{output, seed, noise?}` jobs with one shared prompt and schedule, and
`--lora path[:scale]` fuses one or more `.safetensors` LoRA adapters in FP32
(`0 ULP` pristine restoration between variant swaps, encoding text before
loading DiT weights to lower peak memory). `--noise` injects a
float32 initial noise tensor for reference parity comparisons,
`--dump-stages DIR` exports per-stage tensors for `MiniMax-H3-Image`, `Anima`
and `Krea 2`, and `--dry-run` prints token IDs and the sigma schedule.
`vesperforge serve` image jobs serve `MOSS-Image` (resident with bounded
conditioning reuse), `Anima`, `Krea 2` and `MiniMax-H3-Image` (staged streaming
residency), with optional upscaler chaining.

### Super-resolution (`vesperforge upscale`)

```sh
./target/release/vesperforge upscale --weights /path/to/RealESRGAN_x4plus.safetensors \
  --input input.png --output output_4x.png --tile 512
./target/release/vesperforge upscale --self-test
```

Accepts `--flag=value` options and exits cleanly on downstream `BrokenPipe`. Loads `.safetensors`, PyTorch ZIP `.pth` and legacy `.pth` (Real-CUGAN only)
checkpoints directly in Rust without Python (`Real-ESRGAN` `x4plus` / `x2plus`
/ `anime_6B` / `realesr-general-x4v3`, and `Real-CUGAN` `2x` / `3x` / `4x`
standard plus `2x` / `3x` `pro`), defaulting to FP16 (`--fp32` for FP32) and
preserving exact receptive-field halos and global SE statistics across tiles.

### Production serving daemon (`vesperforge serve`)

With Homebrew v0.0.56 or later, run `vesperforge serve --config serve.toml`.
For a local source build, use the binary under `target/release`.

```sh
./target/release/vesperforge serve --config serve.toml
# Or launch a single model without a config file:
./target/release/vesperforge serve --model /path/to/models/Qwen4-35B-A3B --port 8080
# Or read ~/.vesperforge/vesperforge.toml, which the first start creates:
./target/release/vesperforge serve
```

`VESPERFORGE_HOME` (default `~/.vesperforge`) holds `vesperforge.toml`, the
default checkpoint directory `models/`, `workspace/`, the rebuildable `cache/`
and the private `state/` with the daemon database. Time Machine skips `models/`
and `cache/`. `brew services start vesperforge`
runs the daemon this way under launchd.

Exposes OpenAI-compatible `POST /v1/responses` (SSE), `GET /v1/responses`
(WebSocket mode with `generate: false` prewarm, `store: false` encrypted
ephemeral state when `context_store_dir` is configured and connection-scoped
memory snapshots otherwise, and
`response.interrupt`), `GET` / `DELETE /v1/responses/{id}`,
`POST /v1/chat/completions`, `GET /v1/models`, `GET /v1/models/{id}`,
`/health`, `/readyz`, model
lifecycle controls (`POST /vf/v1/models/{id}/load`,
`POST /vf/v1/models/{id}/unload`), concurrent batched text scheduling (shared
ragged cohort prefill, `2W` MTP decode verification, GPU-batched sampled and
grammar-masked decode across concurrent lanes, per-lane non-finite
isolation on plain decode and Flash/Qwen4 MTP, and incremental lane memory
reservation), streaming parallel tool calls across all seven text dialects
(including DeepSeek DSML, Bailing V3, Inkling 2 and ERNIE 5.5), JSON Schema
constrained decoding (including `$defs` and `$ref`), `POST /v1/images/generations`,
`POST /vf/v1/images/upscale`, asynchronous `/vf/v1/image-jobs` (including
`DELETE /vf/v1/image-jobs/{id}` and `GET /vf/v1/assets/{id}`), and
`POST /v1/images/edits` (routed, though no bundled image backend supports
base-image editing yet). See [`docs/text-api.md`](docs/text-api.md),
[`docs/runtime.md`](docs/runtime.md) and [`docs/operations.md`](docs/operations.md)
for the wire contract and daemon configuration.

## Verification

- `tests/native_*.cpp`: operator parity suites. Each fused Metal kernel is
  compared against the stock MLX graph on synthetic weights (`0 ULP` unless the
  header says otherwise). Build commands are in each file header.
- `cargo test`: Rust unit tests, including the precision-certification tables.
- `python3 -B -m unittest discover -s tests -p 'test_*.py'`: harness tests.
- `tools/lossy_gate.py` and `tools/session_bench_eval.py`: the two offline gates a
  lossy plan must pass before it may enter `auto` (KL, flip, ΔNLL, drift,
  width-invariance and needle checks, then a paired non-inferiority benchmark
  on held-out real sessions). Width probes require at least one width of two or
  greater and default to `[1, 2]`. Add an `mtp` probe and include `mtp` in
  `--stages` to check greedy token parity with the native draft head and
  confirm verification at each requested width. MTP probes default to 64 steps
  at widths `[1, 2, 4]`.

## Measure your Mac

`vesperforge probe` measures memory bandwidth, GEMM, quantized, MoE and
attention kernels on synthetic data and writes one JSON result. Pass
`--model PATH` to measure a local checkpoint through the single-stream CLI batch
path with the same report schema.

```sh
vesperforge probe
vesperforge probe --model /path/to/model
vesperforge probe compare before.json after.json
```

See [`docs/probe.md`](docs/probe.md) for the cases, the timing protocol and the
result fields.

## Convert a checkpoint

`vesperforge quantize` repacks the official DeepSeek-V4.1-Flash checkpoint into
the layout above, bit for bit: dense `FP8` weights become `mxfp8`,
`attn.wo_a` becomes `BF16`, the `FP4` routed experts become stacked `mxfp4`
banks and the Engram shards move to `engram/` without a copy. It reads a local
directory or fetches a Hugging Face repository shard by shard, pinned to one
commit and checked against each file's LFS SHA-256 (`HF_ENDPOINT` and
`HF_TOKEN` apply).

```sh
vesperforge quantize --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --out ~/models/dsv41-1214 --dry-run
vesperforge quantize --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --out ~/models/dsv41-1214
vesperforge quantize --model ~/models/DeepSeek-V4.1-Flash-1214 --in-place
```

The lossless output of DeepSeek-V4.1-Flash-1214 takes about 477 GiB on disk:
288 GiB of main shards that stay resident and 189 GiB of Engram tables that
stream from disk. It does not fit a 256 GB Mac, which needs the calibrated
recipe.

`--recipe oqe --calib corpus.jsonl` calibrates the routed experts to MLX
affine 2 and 3 bits in groups of 64 after the lossless repack, one layer at a
time, so only one layer's weights are resident. The corpus is JSON lines with
a `"text"` field (`.jsonl`) or plain text, tokenized with the checkpoint's
tokenizer, and `--calib-tokens` (default 1048576) sets how much of it runs in
windows of up to 4096 tokens. GPTQ quantizes each group of experts against
Gram matrices of its routed inputs on the training windows. Every down
projection takes 3 bits. Gate and up take 3 bits in the layers where the 3-bit
candidate lowers the MoE output error on the evaluation windows (the last
sixteenth) the most, and 2 bits elsewhere. `--bpw` (default 3.0) counts bits
per routed expert weight with scales and biases and sets how many layers keep
3 bits: a quarter of them at 3.0. Each layer becomes
`model-layer-LL-base.safetensors` with its other tensors and the down
projection, plus a 2-bit or 3-bit gate and up file. `--verify` runs the result
over the evaluation windows and writes `quantize_report.json`: the KL
divergence to the teacher over its top 128 tokens and one bucket for the rest
(`kld_top128_tail_bucket`, a lower bound), an upper bound of the full KL
divergence (`kld_strict_upper_bound`), top 1 agreement, top 5 recall and the
gain of each layer. The calibrated recipes repack the lossless shards of each
layer when the layer needs them and delete them once the layer is done, and the
window states of only one layer stay on disk, so the extra disk stays near the
calibrated output plus one layer. `--dry-run` prints that estimate.

`--recipe oqh` runs the same calibration on rotated routed experts
(`"omlx_oqh"`). The input of every routed projection turns by fixed signs and
a normalized block Hadamard transform, in blocks of 256 columns (128 or 64
when the width calls for it), which spreads outlier weights and channels
before GPTQ. The signs follow from the layer and the projection role, gate and
up share theirs, and each rotated projection stores `.oqh_scales`,
`.oqh_biases` and `.oqh_signs` beside its weight. The DSpark draft stage keeps
its unrotated MXFP4 experts.

The run stages its output in `<target>.vf-quantize.work/` on the same volume
and commits each finished shard to a journal there. Run the same command again
after an interruption to continue. `--in-place` deletes each source shard once
every output that reads it is durable, so the peak disk use stays near the size
of the checkpoint, and the original weights are gone afterwards. The output
passes the loader's checkpoint check before one `rename` puts it in place.
`--reuse-engram DIR` takes the Engram shards from DIR instead of fetching them,
and `--dry-run` prints the steps with the disk and memory budget. An
interrupted calibrated run continues from the first layer its journal does not
hold and writes the same bytes. The run checks the corpus before it touches a
source shard. `--verify` scores the result before the cleaning, and a
non-finite score stops the run. Until the cleaning, a rerun with other
calibration settings or another corpus calibrates again, and a rerun without
`--recipe oqe` or `oqh` drops the calibration and finishes the lossless
checkpoint. Both repack the lossless layers the stream already deleted from the
source again, which an `--in-place` run no longer has: once its stream deleted
a layer, it only resumes with the same settings. After the cleaning, only the
same `--recipe`, `--bpw` and `--calib-tokens` finish the run, and they no
longer read the corpus.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Rust runtime: dialects, streaming tool-call parser, grammar masks, `F_NOCACHE` context store, MOSS LoRA, upscaler, `ImageFrame` pipeline, `quantize` checkpoint conversion |
| `src/bin/` | `vesperforge-lossy-gate` |
| `crates/vf-cli/` | `vesperforge` command-line entry point, subcommands and CLI integration tests |
| `crates/vf-serve/` | HTTP/SSE and WebSocket Responses API, image jobs and server startup |
| `native/` | C++20 model graphs and Metal kernels behind a small C ABI |
| `native/vendor/` | Adapted third-party Metal kernels (Apache-2.0) |
| `docs/` | Subsystem architecture, benchmark methodology and protocol specifications (`architecture.md`, `benchmarks.md`, `probe.md`, `text-api.md`, `context-store.md`, `images.md`, `runtime.md`, `operations.md`) |
| `tests/` | Native operator parity suites, Rust integration tests and Python harness tests |
| `tools/` | Validation and benchmark harnesses and `release.sh` packaging |
| `Formula/` | Homebrew formula for the prebuilt release |
| `site/` | `vesperforge.dev` landing page and Cloudflare Worker |

## License

Vesperforge is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). Code under `native/vendor/` keeps
its upstream Apache-2.0 or MIT license. Dependencies, numerical references and
license boundaries are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
