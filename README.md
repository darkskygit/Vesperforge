# Vesperforge

Native long-context, multimodal and multi-stream inference for Apple silicon.

Vesperforge runs frontier MoE and dense language models, diffusion image
generation and super-resolution natively on Apple unified memory. One
`brew install` puts self-contained Rust and Metal binaries plus the
`vesperforge-serve` OpenAI-compatible daemon on your `PATH`, with no Python
interpreter or virtual environment.

On a single 256 GB Mac Studio, Vesperforge prefills 1M-token prompts at over
`6,900 tok/s`, delivers up to `8.3×` higher four-stream `200K`-token concurrent
decode throughput than [oMLX](https://github.com/jundot/omlx), and stays tens of
gigabytes inside unified memory where other runtimes abort. Built on
[Apple MLX](https://github.com/ml-explore/mlx) with select Metal kernels adapted
from [oMLX](https://github.com/jundot/omlx) (see [THIRD_PARTY.md](THIRD_PARTY.md)),
Vesperforge runs bit-exact fused kernels (`0 ULP`) across all models and contexts
by default (`--precision auto`), with three documented exceptions: one
blind-tested certification plan in `src/precision.rs` (`AUTO_CERTIFIED`:
`Qwen3.8-27B` four-stream decode up to `64K`), QSA sparse prefill attention on
NAX and non-NAX GPUs (bit-exact block selection and bit-exact chunk and cohort
self-consistency, attention output verified against stock within tolerance), and
`MOSS-Image` denoising (`--precision auto` runs single-copy prescaled `FP16`
block projections on NAX GPUs and prescaled `FP16` SDPA, averaging `43.75 dB`
PSNR / `0.99100` MS-SSIM vs `TF32=0` FP32). Pass `--precision exact` to enforce
deterministic canonical execution (`TF32`/`FP32` on `MOSS-Image`) without
`AUTO_CERTIFIED` plans.

## Why it outruns oMLX

- **Shared-weight batching with `2W` speculative verification.** Concurrent
  sessions read each weight matrix once per decode step and verify two-token
  speculative drafts together in one forward pass, instead of queuing requests
  or disabling multi-token prediction when batching.
- **Zero-mirror 1M sparse and recurrent attention.** Custom Metal and Apple M5
  NAX kernels score sparse attention directly on resident BF16 blocks without
  allocating multi-gigabyte FP32 index mirrors, and keep linear-attention
  recurrent state in GPU registers across steps. Four 1M-token sessions run in
  `131.7 GiB` instead of aborting past `218 GiB`.
- **Zero-padding interleaved prefill.** Prompts of different lengths pack into
  ragged cohorts without padding, schedule longest remaining work first so
  concurrent streams converge together, and interleave chunk by chunk with
  active generation so a 1M-token prompt never stalls live streams.
- **Zero double-residency memory management.** Large embedding and Engram PLE
  tables (SafeTensors and GGUF `IQ4_NL`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `Q8_0`) stay resident while memory headroom allows, and automatically stream
  the original packed blocks from disk via `F_NOCACHE` async lookahead or evict
  mid-run without dropping active sessions when unified memory tightens.
  Multi-turn context snapshots stream chunk by
  chunk into `F_NOCACHE` segment files so unified memory never holds a second
  copy in the OS page cache. Subsystem details live in
  [`docs/architecture.md`](docs/architecture.md) and [`docs/`](docs).

## Supported models

| Model | Type | Context / resolution | Inputs | Weights |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | Mixture of experts | 1M tokens | Text, images | MLX, Hugging Face SafeTensors, GGUF |
| Qwen3.8-Flash-Next | Mixture of experts | 1M tokens | Text, images | MLX, Hugging Face SafeTensors, GGUF |
| GLM-5.3-Flash | Mixture of experts | 200K to 1M tokens | Text, images | MLX, Hugging Face SafeTensors, GGUF |
| DeepSeek-V4.1-Flash | Mixture of experts | 200K to 1M tokens | Text | MLX |
| Qwen3.8-27B | Dense | 262K to 1M tokens | Text, images | MLX, Hugging Face SafeTensors, GGUF |
| MOSS-Image | Image generation | 1024 × 1024 | Text to image | `BF16` transformer and text encoder, `FP32` VAE, `LoRA` |
| MiniMax-H3-Image | Image generation | 1024 × 1024 | Text to image | Official Diffusers `BF16` transformer and 50-layer Qwen3-VL encoder, `FP32` ViT-VAE |
| Anima (Base, Turbo, 2.9B) | Image generation | 1024 × 1024 | Text to image | Official Diffusers or single-file `BF16` Cosmos DiT (28 or 40 layers) + Qwen3-0.6B + conditioner, `BF16`/`FP32` z16 VAE, dual-domain `LoRA` |
| Real-ESRGAN, Real-CUGAN | Super-resolution | 2×, 3×, 4× upscale | Image to image | `F32`, `F16` or `BF16` (`.safetensors`, `.pth`) |

Official `MiniMax-H3-Image` weights are governed by the MiniMax Model License (including regional and commercial or hosted-service restrictions), and Vesperforge does not distribute model weights (see the [official model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)).

Each format loads every variant except these:

- GGUF matrix types `Q2_K`, `Q3_K`, `Q8_1`, `Q8_K`, `IQ4_XS`, `IQ3`, `IQ2`,
  `IQ1`, `TQ1_0`, `TQ2_0`, `MXFP4` and matrix-layer `IQ4_NL` (embedding lookup
  tables are supported) fail fast with their GGML type name, and so do
  big-endian GGUF files.
- Hugging Face `AWQ` loads 4-bit `GEMM` and `GEMV` layouts with zero points
  and `group_size` 32, 64 or 128, and `GPTQ` loads 2, 4 and 8-bit with
  `group_size` 32, 64 or 128. Other `quant_method` values, such as
  `bitsandbytes`, fail at load.
- MLX checkpoints with block Hadamard rotated routed experts (`"omlx_oqh"`
  version 1) load on Qwen4-35B-A3B and Qwen3.8-Flash-Next when every rotated
  tensor is a `switch_mlp` projection with affine groups (`group_size` 32, 64
  or 128). Rotated dense projections and per-row scales (`.rscale`) fail at
  load, and so do GLM-5.3-Flash and DeepSeek-V4.1-Flash rotated checkpoints.
- A GLM-5.3-Flash SafeTensors checkpoint needs `model.safetensors.index.json`.
- DeepSeek-V4.1-Flash loads MLX `affine` 2-bit and 3-bit (`g64`), `mxfp8` and
  `mxfp4` (`g32`), and `BF16` SafeTensors only (without
  `model.safetensors.index.json`, it reads `model.safetensors`). Every checkpoint, including a
  `BF16` one, needs packed Engram tensors. For each Engram layer, the main shards
  hold the `mxfp8` projection `engram.wkv.weight` (`U32`) with
  `engram.wkv.scales` (`U8`), and the sidecar shards under `engram/` hold the
  table `engram.embed.weight` (`F8_E4M3`) with `engram.embed.scale`
  (`F8_E8M0`). A checkpoint that stores these tensors as `BF16` does not load.

Fused Metal and M5 NAX kernels accelerate `4-bit`, `5-bit`, `6-bit` and `8-bit`
profiles across `g32`, `g64` and `g128` group sizes (including block Hadamard
rotated routed experts), while other valid MLX `affine` settings
fall back automatically to stock MLX operators. The `"quantization"` entries of
`config.json` apply to the longest matching module prefix, and `false` keeps a
module unquantized. MLX `mxfp4`, `nvfp4` and `mxfp8` layers run as stored, and
unquantized `BF16` and `FP16` checkpoints load directly. Hugging Face
SafeTensors (`AWQ`, `GPTQ`, `FP8`, packed `NVFP4`/`MXFP4`) and single-file or
split-shard `.gguf` (`v2`/`v3`: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`,
`Q5_K`, `Q6_K`, plus native `IQ4_NL` embedding/PLE row lookup decoded directly
into `BF16` through the exact 16-entry LUT without re-quantizing, with embedded
tokenizer and Jinja chat template) convert before inference into native MLX
layouts with no per-token runtime conversion overhead. `Q6_K` re-quantizes to
`Q8_g64`/`Q6_g32`, and fused MoE decode kernels activate where checkpoint layer
layouts match. Pass `--quant-cache DIR` (or `quant_cache_dir` in
`serve.toml`) to reuse converted shards across runs.

## Performance

Apple M5 Ultra, 256 GiB. Fast-prefill models (`Qwen4-35B-A3B` and
`Qwen3.8-Flash-Next`) are measured at their full 1M-token context window on
real multi-turn engineering sessions (`1,040,000` and `998,000` tokens per
stream). `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash` and `Qwen3.8-27B` are measured
on 200K-token real engineering sessions. `MOSS-Image` is measured at `1024×1024` (50 steps). `W`
is the number of concurrent streams, and decode (`TG`) at `W=4` is total tokens
over the union of decode windows, with the active-step rate in parentheses.
Memory is peak process physical footprint. Same checkpoints, prompts and greedy
settings for every runtime, against oMLX (`0.8.5` at 1M, `0.8.4` at 200K, using
its default server settings without Lightning MTP), `vllm-metal` (`0.34.0`),
`SGLang-MLX` and ComfyUI. See [`docs/benchmarks.md`](docs/benchmarks.md) for
reproduction commands, full `8K` to `1M` scaling curves and oMLX Lightning MTP
notes.

| Model | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB | oMLX prefill | oMLX TG | oMLX memory |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | 1M | 1 | 6,934.9 | 235.27 | 64.07 | 5,325.7 | 90.57 | 96.53 |
| Qwen4-35B-A3B | 1M | 4 | 6,082.2 | 314.28 (320.10) | 131.70 | — | — | >218 (aborted) |
| Qwen3.8-Flash-Next | 1M | 1 | 4,115.7 | 146.52 | 134.11 | 3,408.0 | 65.41 | 163.46 |
| Qwen3.8-Flash-Next | 1M | 4 | 3,833.9 | 169.61 (178.42) | 210.18 | — | — | >218 (aborted) |
| GLM-5.3-Flash | 200K | 1 | 1,906.3 | 64.76 | 178.89 | 1,936.5 | 55.20 | 180.10 |
| GLM-5.3-Flash | 200K | 4 | 1,936.1 | 96.52 (96.94) | 185.70 | 1,949.7 | 23.67 (65.61) | 193.06 |
| DeepSeek-V4.1-Flash | 200K | 1 | 1,332.9 | 28.40 | 210.05 | — | — | — |
| DeepSeek-V4.1-Flash | 200K | 4 | 1,398.0 | 53.24 (57.99) | 215.70 | — | — | — |
| Qwen3.8-27B | 200K | 1 | 870.6 | 39.90 | 30.42 | 862.0 | 26.62 | 33.95 |
| Qwen3.8-27B | 200K | 4 | 839.4 | 43.09 (42.98) | 75.39 | 833.1 | 5.21 (21.90) | 105.61 |

Same-machine `vllm-metal` and `SGLang-MLX` comparison on Qwen3.8-27B at 200K
(Qwen4-35B-A3B, Qwen3.8-Flash-Next and GLM-5.3-Flash are not supported by
either upstream runtime on Apple silicon):

| Runtime | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB |
| --- | --- | --: | --: | --: | --: |
| Vesperforge | 200K | 1 | 870.6 | 39.90 | 30.42 |
| `vllm-metal` `0.34.0` | 200K | 1 | 646.5 | 27.41 | 71.74 |
| `SGLang-MLX` | 200K | 1 | 815.5 | 29.41 | 58.12 |
| Vesperforge | 200K | 4 | 839.4 | 43.09 (42.98) | 75.39 |
| `vllm-metal` `0.34.0` | 200K | 4 | 548.1 | 0.44 (1.60) | 97.82 |
| `SGLang-MLX` | 200K | 4 | — | — | >218 (aborted) |

| Model | Size | W | Vesperforge s/image | Memory GiB | ComfyUI s/image | ComfyUI memory GiB |
| --- | --- | --: | --: | --: | --: | --: |
| MOSS-Image, 50 steps | 1024×1024 | 1 | 65.29 | 16.01 | 90.09 | 33.04 |
| MOSS-Image, 50 steps | 1024×1024 | 4 | 64.24 | 23.31 | 90.20 | 34.81 |

Additional like-for-like runtimes on Apple M5 Ultra (256 GiB) at `1M` context
(`Qwen4-35B-A3B` `oQ4e-mtp` across `Vesperforge`, `oMLX Lightning` with
speculative decoding enabled and `inferd 0.7.0` under `--agents 4 --context
1048576 --spill off`, plus `Vesperforge` vs `llama.cpp b13019` on the exact
same three-shard `ggml-org` `Q4_K_M` GGUF). Direct `proc_pid_rusage` probing of
`inferd 0.7.0` at `8K` and `128K` measured a static startup pool of `186.6` to
`186.7 GiB` (`exact`) and `181.0` to `181.2 GiB` (`fast`), while `1M` memory
cells were not separately probed (`—`).

| Checkpoint | Runtime | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB |
| --- | --- | --- | --: | --: | --: | --: |
| Qwen4-35B-A3B (`oQ4e`) | Vesperforge | 1M | 1 | 6,934.9 | 235.3 | 64.1 |
| Qwen4-35B-A3B (`oQ4e`) | oMLX Lightning | 1M | 1 | 4,989.7 | 43.1 | 83.6 |
| Qwen4-35B-A3B (`oQ4e`) | `inferd 0.7.0` (`exact`, BF16 KV) | 1M | 1 | 2,205.3 | 157.0 | — |
| Qwen4-35B-A3B (`oQ4e`) | `inferd 0.7.0` (`fast`, 8-bit KV) | 1M | 1 | 2,222.2 | 158.0 | — |
| Qwen4-35B-A3B (`oQ4e`) | Vesperforge | 1M | 4 | 6,082.2 | 314.3 (320.1) | 131.7 |
| Qwen4-35B-A3B (`oQ4e`) | oMLX Lightning | 1M | 4 | 4,903.6 | 11.9 (17.5) | 183.2 |
| Qwen4-35B-A3B (`oQ4e`) | `inferd 0.7.0` (`exact`, BF16 KV) | 1M | 4 | 2,944.5 | 2.5 | — |
| Qwen4-35B-A3B (`oQ4e`) | `inferd 0.7.0` (`fast`, 8-bit KV) | 1M | 4 | 2,883.4 | 3.5 | — |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | Vesperforge | 1M | 1 | 5,077.1 | 61.3 | 62.7 |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | `llama.cpp b13019` Metal | 1M | 1 | 1,580.5 | 33.5 | 56.5 |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | Vesperforge | 1M | 4 | 4,648.0 | 158.3 (160.2) | 124.0 |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | `llama.cpp b13019` Metal | 1M | 4 | stalled | stalled | 122.7 (0% GPU) |

Cross-hardware comparison on Apple M5 Max (64 GiB unified memory, `0.0 MiB`
Vesperforge swap delta, `52 GiB` safety guard). On `Qwen4-35B-A3B`, automatic
`F_NOCACHE` disk streaming saves `7.5` to `13.5 GiB` against oMLX default (up
to `14.2 GiB` vs oMLX Lightning) while prefill ran at `3,269` to `3,843 tok/s`
against oMLX `5,163` to `5,443 tok/s`:

| Model | Ctx | W | Vesperforge PP / TG / GiB | oMLX PP / TG / GiB | Other runtime PP / TG / GiB |
| --- | --- | --: | --: | --: | --: |
| Qwen4-35B-A3B | 256K | 1 | 3,269.4 / 104.0 / 35.3 | 5,162.8 / 96.7 / 45.3 | oMLX Lightning: 4,914.6 / 91.9 / 45.3 |
| Qwen4-35B-A3B | 128K | 4 | 3,843.1 / 229.2 / 41.1 | 5,443.4 / 46.7 / 52.0 | oMLX Lightning: >52 (aborted) |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | 128K | 1 | 4,374.8 / 69.5 / 34.0 | — | — |
| Qwen4-35B-A3B (`Q4_K_M` GGUF) | 128K | 4 | 4,497.5 / 105.1 (128.8) / 41.8 | — | — |
| Qwen3.8-27B | 200K | 1 | 482.4 / 18.1 / 28.2 | 486.0 / 16.9 / 31.3 | — |
| Qwen3.8-27B | 64K | 4 | 679.8 / 40.1 / 32.8 | 670.8 / 9.2 / 42.9 | `inferd` exact: 916.9 / 1.7 / 51.4 (`fast`: stopped at 51.4) |
| MOSS-Image, 50 steps | 1024×1024 | 1 / 4 | 163.3s / 14.9 GiB, 169.5s / 14.1 GiB | — | — |

All rows run the release binaries with default flags (`--precision auto`) and
no environment overrides (the M5 Max `MOSS-Image` row was measured under the
pre-`0.0.17` exact default). Full `8K` to `1M` curves, `unsloth` `UD-Q4_K_XL`
GGUF results and reproduction steps live in
[`docs/benchmarks.md`](docs/benchmarks.md) and interactively on
[vesperforge.dev](https://vesperforge.dev/).

## Install

Prebuilt releases target Apple silicon on macOS 26.2 or newer and bundle Apple
MLX `0.32.5` (`libmlx.dylib`, `mlx.metallib` and runtime Metal kernel headers);
no Python or MLX install is needed.

Vesperforge is optimized for Apple M5-series chips. It also runs on M1 to M4,
with lower performance on some paths.

```sh
brew tap darkskygit/vesperforge https://github.com/darkskygit/Vesperforge
brew install vesperforge
```

The archives are also attached to each
[GitHub release](https://github.com/darkskygit/Vesperforge/releases):
`bin/` holds the binaries, `lib/` the bundled MLX they load through
`@executable_path/../lib`, and `include/` the runtime Metal headers compiled
inline by custom kernels, so the unpacked directory can live anywhere.

### From source

Requirements: macOS on Apple silicon, Rust 1.85 or newer, and Apple MLX
`0.32.5` headers and `libmlx.dylib`. NAX kernels need an M5-class GPU. Non-NAX
Apple silicon GPUs use the `simdgroup_matrix` sparse QSA prefill kernel and
portable fallback paths.

```sh
export MLX_ROOT=/path/to/mlx   # contains include/mlx/mlx.h and lib/libmlx.dylib
cargo build --workspace --bins --release --locked
cargo test --workspace --release --locked
```

`tools/release.sh mlx <dir>` fetches the pinned MLX `0.32.5` headers and
libraries from the `mlx-metal` wheel into `<dir>/mlx`. Without `MLX_ROOT`,
`build.rs` also checks for the MLX framework bundled with an installed
[oMLX](https://github.com/jundot/omlx) app; all sparse-attention, sampling,
diffusion and super-resolution Metal kernels compile inline and run on any
standard MLX `0.32.5` installation without external `.metallib` files.
Pushing a `v*` tag runs `.github/workflows/release.yml`, which builds, tests,
packages and publishes the release archive.

## Usage

```sh
flash=/path/to/models/Qwen3.8-Flash-Next-oQ4e-mtp
qwen4=/path/to/models/Qwen4-35B-A3B-oQ4e-mtp
glm=/path/to/models/GLM-5.3-Flash-oQ4
qwen27=/path/to/models/Qwen3.8-27B-4bit

./target/release/vesperforge --model "$flash" --prompt 'What is 17 plus 25?'
./target/release/vesperforge --model "$glm" --image first.png --image second.png \
  --prompt 'Give the main color of each photo in input order.'
./target/release/vesperforge --model "$qwen27" --mtp --json --prompt 'Name the capital of Japan.'
```

`--prompt` generates until EOS (up to the model's `max_position_embeddings`)
unless `--max-tokens` sets a cap, with KV caches growing on demand. `--image`
may be repeated in order, `--prompt-file -` reads the prompt from stdin,
`--system` sets a system message, `--thinking` enables the checkpoint's
reasoning mode and `--dry-run` renders and tokenizes without loading weights.
`--json` prints one result object with timings, memory and route counters.
`--context-cache DIR` restores the longest cached prefix of a text prompt from
`DIR` and stores the new prefix there, so a repeated or extended prompt skips
the prefill of its cached part with the same output bits.
Replace a checkpoint file with an atomic rename while a model runs. Writing into
a file that the model streams makes every later request fail until a restart.

### Concurrent streams

`--requests` reads one JSON object per line and serves them on 1, 2 or 4
stream slots. Each request needs a unique `id` and either `prompt` or
`prompt_ids`. The fields `system`, `thinking`, `max_tokens`, `ignore_eos`,
`precision`, `contract` and `warmup` are optional. A request with
`"warmup": true` stays out of the `timed_*` fields of the summary.

```sh
printf '%s\n' \
  '{"id":"a","prompt":"Name the capital of Japan.","max_tokens":32}' \
  '{"id":"b","prompt":"What is 17 plus 25?","max_tokens":64}' |
  ./target/release/vesperforge --model "$flash" --requests - --streams 4
```

Results are JSONL in completion order. The last record reports throughput
(active-step and union-window decode rates), process memory and sentinel
counts. Batch requests are text-only.

### Precision and fallback

| Flag | Values | Effect |
| --- | --- | --- |
| `--precision` | `auto` (default), `exact`, `fast` | `exact` runs only canonical exact kernels (plus the approved sparse QSA prefill attention kernel with bit-exact block selection). `auto` adds ragged cohort prefill sharing and plans listed in `AUTO_CERTIFIED` in `src/precision.rs`. `fast` allows any implemented lossy plan. A request's `"precision"` overrides the flag, and while an exact request is active, new `auto` requests also run exact. |
| `--sentinel` | `off`, `shadow` (default), `active` | Watches each lane for non-finite logits, repeated-token loops and a broken output `"contract"` (`"json"` or `{"json_schema": …}`). `shadow` counts; `active` replays a lossy lane with the exact plan from its prompt frontier if nothing was streamed yet, otherwise marks it `fallback_recommended`. |
| `--mtp` | | Draft and verify two tokens per trunk step (Qwen, Flash-Next, GLM). A single Flash-Next or Qwen4 MoE stream also verifies up to six tokens copied from a 6-gram history match anchored on the draft (`VESPERFORGE_COPY_DRAFT=0` turns this off). `--mtp-probe` reports the head's hit rate without using it. |
| `--convert-target` | `auto` (default), `bf16`, `q8`, `oq4` | Layout of Hugging Face `FP8` and activation-order `GPTQ` weights. `auto` picks the widest layout whose weights fit in half of the host memory. `oq4` packs routed experts at `4-bit` and the other weights at `8-bit`. |
| `--quant-cache` | directory | Keeps converted Hugging Face checkpoints as MLX shards and loads them from there next time. |

Model-specific switches are `VESPERFORGE_*` environment variables; the
defaults are the qualified configuration and each switch exists to select
the stock control in an A/B run. They are documented next to the code that
reads them and in [`docs/`](docs).

### Images (`vesperforge-image`)

```sh
./target/release/vesperforge-image --model-root /path/to/models/MOSS-Image \
  --prompt 'A red sphere to the left of a blue cube on a matte gray surface.' \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output sphere.png

./target/release/vesperforge-image --model-root /path/to/models/MiniMax-H3-Image \
  --prompt 'A red sphere to the left of a blue cube on a matte gray surface.' \
  --width 1024 --height 1024 --seed 42 --output h3_sphere.png

./target/release/vesperforge-image --model-root /path/to/models/Anima-Base-v1.0-Diffusers \
  --prompt 'A serene sunlit anime courtyard with cherry blossoms.' \
  --width 1024 --height 1024 --steps 30 --cfg 4 --shift 3 --sampler er_sde \
  --seed 42 --output anima_courtyard.png
```

`vesperforge-image` detects `MOSS-Image`, `MiniMax-H3-Image` and `Anima` automatically
from `--model-root` or explicit component paths. A `MOSS-Image` root holds
`DiffusionModels/moss_image_sft_bf16.safetensors`,
`DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json`,
`TextEncoders/qwen3.5_9b_bf16.safetensors` and `VAE/flux2-vae.safetensors`. A
`MiniMax-H3-Image` root holds the official Diffusers `text_encoder/`,
`transformer_diffusers/`, `vae_diffusers/` and `tokenizer/` directories and
runs staged 6-step PDD inference with 256px tiled ViT-VAE decoding (tested at
`1024 × 1024` and non-square `1280 × 768` against the Diffusers BF16 reference
with matching composition and geometry, accepting multiples of 32 from 32 to
4096). An `Anima` root accepts either the official 7-directory Diffusers layout
(`text_encoder/`, `text_conditioner/`, `transformer/`, `vae/`, `tokenizer/`,
`t5_tokenizer/`) or single-file `.safetensors` checkpoints (`net.*` or
`model.diffusion_model.*`, including 28-layer Base/Turbo and 40-layer 2.9B
variants) with `--t5-tokenizer`, `--schedule simple|linspace`,
`--sampler euler|er_sde`, and dual-domain `--lora path[:scale]` adapters
targeting both DiT blocks and `llm_adapter`. `--transformer`, `--text-encoder`,
`--tokenizer`, `--t5-tokenizer` and `--vae` override single components. For
`MOSS-Image`, `--precision auto` (default) uses single-copy prescaled `FP16`
denoising (pass `--precision exact` for full `TF32`/`FP32` weights), `--sampler euler`
(default, 50 steps) keeps exact Euler integration, while `--sampler unipc` selects a UniPC-style
second-order predictor-corrector (30 steps recommended, with trajectories that
differ from 50-step Euler). `--queue jobs.json` renders a list of
`{output, seed, noise?}` jobs with one shared prompt and schedule, and
`--lora path[:scale]` fuses one or more `.safetensors` LoRA adapters in FP32
(`0 ULP` pristine restoration between variant swaps, encoding text before
loading DiT weights to lower peak memory). `--noise` injects a
float32 initial noise tensor for reference parity comparisons,
`--dump-stages DIR` exports per-stage tensors for `MiniMax-H3-Image` and `Anima`, and
`--dry-run` prints token IDs and the sigma schedule. `vesperforge-serve` image
jobs currently serve `MOSS-Image` (with bounded conditioning reuse) only.

### Super-resolution (`vesperforge-upscale`)

```sh
./target/release/vesperforge-upscale --weights /path/to/RealESRGAN_x4plus.safetensors \
  --input input.png --output output_4x.png --tile 512
./target/release/vesperforge-upscale --self-test
```

Loads `.safetensors`, PyTorch ZIP `.pth` and legacy `.pth` checkpoints directly
in Rust without Python (`Real-ESRGAN` `x4plus` / `x2plus` / `anime_6B` /
`realesr-general-x4v3` and `Real-CUGAN` `2x` / `3x` / `4x` standard and `pro`),
preserving exact receptive-field halos and global SE statistics across tiles.

### Production serving daemon (`vesperforge-serve`)

```sh
./target/release/vesperforge-serve --config serve.toml
```

Exposes OpenAI-compatible `POST /v1/responses` (SSE), `GET /v1/responses`
(WebSocket mode with `generate: false` prewarm, `store: false` encrypted
ephemeral state and `response.interrupt`), `POST /v1/chat/completions`,
concurrent batched text scheduling (shared ragged cohort prefill, `2W` MTP
decode verification, per-lane non-finite isolation on plain decode and
Flash/Qwen4 MTP, and incremental lane memory reservation), streaming parallel
tool calls across all five text dialects (including DeepSeek DSML),
JSON Schema constrained decoding, `POST /v1/images/generations`,
`POST /vf/v1/images/upscale` and asynchronous `/vf/v1/image-jobs`. See
[`docs/text-api.md`](docs/text-api.md), [`docs/runtime.md`](docs/runtime.md)
and [`docs/operations.md`](docs/operations.md) for the wire contract and daemon
configuration.

## Verification

- `tests/native_*.cpp`: operator parity suites. Each fused Metal kernel is
  compared against the stock MLX graph on synthetic weights (`0 ULP` unless the
  header says otherwise). Build commands are in each file header.
- `cargo test`: Rust unit tests, including the precision-certification tables.
- `python3 -B -m unittest discover -s tests -p 'test_*.py'`: harness tests.
- `tools/lossy_gate.py` and `tools/session_bench_eval.py`: the two offline gates a
  lossy plan must pass before it may enter `auto` (KL, flip, ΔNLL, drift,
  width-invariance and needle checks, then a paired non-inferiority benchmark
  on held-out real sessions).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Rust runtime: CLI, dialects, streaming tool-call parser, grammar masks, `F_NOCACHE` context store, MOSS LoRA, upscaler, `ImageFrame` pipeline |
| `src/bin/` | `vesperforge-image`, `vesperforge-upscale`, benchmark, quality, lossy-gate and checkpoint tools |
| `crates/vf-serve/` | `vesperforge-serve` HTTP/SSE + WebSocket `Responses API` and image-job daemon |
| `native/` | C++20 model graphs and Metal kernels behind a small C ABI |
| `native/vendor/` | Adapted third-party Metal kernels (Apache-2.0) |
| `docs/` | Subsystem architecture, benchmark methodology and protocol specifications (`architecture.md`, `benchmarks.md`, `text-api.md`, `context-store.md`, `images.md`, `runtime.md`, `operations.md`) |
| `tests/` | Native operator parity suites, Rust integration tests and Python harness tests |
| `tools/` | Validation, quality and benchmark harnesses; `release.sh` release packaging |
| `Formula/` | Homebrew formula for the prebuilt release |
| `site/` | `vesperforge.dev` landing page and Cloudflare Worker |

## License

Vesperforge is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). Code under `native/vendor/` keeps
its upstream Apache-2.0 or MIT license. Dependencies, numerical references and
license boundaries are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
