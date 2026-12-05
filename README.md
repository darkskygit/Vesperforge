# Vesperforge

Native long-context, multimodal and multi-stream inference for Apple silicon.

Vesperforge runs hybrid-attention MoE language models, a diffusion image
model and native super-resolution networks directly on Apple's unified memory,
from 1M-token prompts to 1024×1024+ images, with one to four concurrent
streams sharing the same weights. Rust owns request admission, tokenization,
multi-dialect tool templates, grammar-constrained streaming, `F_NOCACHE` disk
context caching, continuous batching, transactional rollback and the
`vesperforge-serve` HTTP/SSE + WebSocket daemon. C++20 and Metal own the
numerics: fused quantized projections, zero-mirror BF16 sparse attention,
linear-attention recurrences, Gumbel-max masked readout, FP32 LoRA DiT
denoising and tiled super-resolution, built on Apple MLX and Metal 4 NAX
tensor operations.

The default precision is exact: every fused kernel is checked against the
stock MLX operator it replaces and only activates when it matches bit for bit.
Lossy plans exist, but are opt-in or individually certified.

## How it works

```
 JSONL requests / CLI prompt / images
        │
 Rust   ├─ admission: precision plan, KV and wired-memory budget, stream slot
        ├─ chat template (minijinja) + tokenizer, vision patch layout
        ├─ scheduler: ragged cohort prefill ⇄ time-sliced decode, 1–4 streams
        ├─ SessionTransaction: O(1) rollback of KV, conv tails, recurrent state
        └─ VfHealth sentinel: non-finite / loop / contract checks per lane
        │  one FFI crossing per prefill chunk, decode tick or denoise group
 C++20  ├─ model graphs: Qwen hybrid GDN/QSA, GLM KDA/MLA, MOSS DiT + VAE
 Metal  └─ fused kernels: MoE gate/up/down, QSA select, GDN/KDA scans,
           sparse MLA, hyper-connections, PLE gather, row-exact QMV
        │
 Apple MLX (arrays, quantized matmul, SDPA, kernel JIT) on unified memory
```

- **Ragged cohort prefill.** Prompts of different lengths from different
  streams are packed into one prefill batch without materializing padded
  tensors; projections and MoE run once over the cohort, attention and
  recurrent state stay per request. Prefill is chunked (1,024–2,048 rows by default)
  and interleaved with decode, so a long prompt never stalls running streams.
- **Time-sliced continuous batching.** Decode ticks share every weight read
  across ready lanes while keeping each lane's KV cache, convolution tail and
  recurrent state independent. Lanes that finish early drain without blocking
  the cohort; outputs stream back over a private pipe as they are produced.
- **Native 2W-row MTP.** Checkpoints with a multi-token-prediction head draft
  one token per active lane and verify `2W` rows in a single trunk step (`W = 1..4`).
  The output is the greedy sequence of plain decoding; rejected drafts and
  mid-pair stop tokens roll back through `SessionTransaction` marks in O(1)
  without copying caches.
- **Full 1M sparse and linear attention.** Qwen Sparse Attention scores the
  resident BF16 index bank directly into `uint32` rank keys with multi-word
  selection masks supporting full `1,000,000–1,048,576` `max_position_embeddings`
  without FP32 index mirrors; Gated DeltaNet and Kimi Delta Attention keep
  FP32 recurrent state register-resident through staged scans, and GLM's
  sparse MLA scales across 262,144+ pools.
- **Dual-track `F_NOCACHE` context cache.** Content-addressed attention blocks
  and recurrent anchors spill and restore via 16 KiB page-aligned vectored I/O
  (`F_NOCACHE`, zero UBC double-residency), with AES-256-CTR ephemeral segments
  for `store: false` sessions unlinked on disconnect.
- **Unified-memory residency.** Per-layer embedding tables stay resident or map
  read-only from the checkpoint according to host memory and stream count;
  large checkpoints negotiate Metal wired budgets automatically, and process
  footprint is measured with Mach `task_info`.
- **Precision plans.** A request carries a `Plan(u32)` of opt-in lossy
  transforms. `auto` only admits plans certified by the offline gates (see
  [Verification](#verification)); `exact` never deviates from the stock
  reduction order.

## Supported models

| Model | `model_type` | Architecture | Inputs |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4_moe` | MoE with shared experts, GDN + QSA, hyper-connections, per-layer embeddings (PLE), MTP | text, images |
| Qwen3.8-Flash-Next | `qwen4_exp` | MoE with shared experts, GDN + QSA, hyper-connections, per-layer embeddings (PLE), MTP | text, images |
| GLM-5.3-Flash | `glm5_next` | MoE with sigmoid router, KDA linear attention + sparse MLA, hyper-connections, NextN MTP | text, images |
| Qwen3.8-27B | `qwen3_5` | Dense, hybrid GDN + full attention, MTP | text, images |
| MOSS-Image | — | Flow-matching DiT, Qwen3.5-9B text encoder, FLUX.2 VAE, paired CFG | text → image |

Language models load MLX-format affine-quantized SafeTensors checkpoints
(`config.json`, `model.safetensors.index.json`, tokenizer and chat template).
MOSS-Image loads the BF16 ComfyUI weights.

## Performance

Apple M5 Ultra, 256 GiB. Fast-prefill models (`Qwen4-35B-A3B` and
`Qwen3.8-Flash-Next`) are measured at their full 1M-token context window on
real multi-turn engineering sessions (`1,040,000` and `998,000` tokens per
stream); `GLM-5.3-Flash` and `Qwen3.8-27B` are measured on 200K-token real
engineering sessions; `MOSS-Image` is measured at `1024×1024` (50 steps). `W`
is the number of concurrent streams; decode (`TG`) at `W=4` is total tokens
over the union of decode windows, with the active-step rate in parentheses.
Memory is peak process physical footprint. Same checkpoints, prompts and greedy
settings for every runtime; oMLX (`0.8.5` at 1M, `0.8.4` at 200K),
`vllm-metal` (`0.34.0`), `SGLang-MLX` and ComfyUI are the external baselines.

| Model | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB | oMLX prefill | oMLX TG | oMLX memory |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | 1M | 1 | 5,361.4 | 128.78 | 63.89 | 5,325.7 | 90.57 | 96.53 |
| Qwen4-35B-A3B | 1M | 4 | 4,856.0 | 260.51 (279.59) | 131.63 | — | — | >218 (aborted) |
| Qwen3.8-Flash-Next | 1M | 1 | 3,431.3 | 95.09 | 133.70 | 3,408.0 | 65.41 | 163.46 |
| Qwen3.8-Flash-Next | 1M | 4 | 3,244.6 | 140.97 (146.95) | 180.33 | — | — | >218 (aborted) |
| GLM-5.3-Flash | 200K | 1 | 1,872.4 | 64.17 | 178.49 | 1,936.5 | 55.20 | 180.10 |
| GLM-5.3-Flash | 200K | 4 | 1,823.4 | 68.64 (71.32) | 186.14 | 1,949.7 | 23.67 (65.61) | 193.06 |
| Qwen3.8-27B | 200K | 1 | 863.0 | 37.17 | 30.39 | 862.0 | 26.62 | 33.95 |
| Qwen3.8-27B | 200K | 4 | 803.7 | 39.77 (40.03) | 73.34 | 833.1 | 5.21 (21.90) | 105.61 |

Same-machine `vllm-metal` and `SGLang-MLX` comparison on Qwen3.8-27B at 200K
(Qwen4-35B-A3B, Qwen3.8-Flash-Next and GLM-5.3-Flash are not supported by
either upstream runtime on Apple silicon):

| Runtime | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB |
| --- | --- | --: | --: | --: | --: |
| Vesperforge | 200K | 1 | 863.0 | 37.17 | 30.39 |
| `vllm-metal` `0.34.0` | 200K | 1 | 646.5 | 27.41 | 71.74 |
| `SGLang-MLX` | 200K | 1 | 815.5 | 29.41 | 58.12 |
| Vesperforge | 200K | 4 | 803.7 | 39.77 (40.03) | 73.34 |
| `vllm-metal` `0.34.0` | 200K | 4 | 548.1 | 0.44 (1.60) | 97.82 |
| `SGLang-MLX` | 200K | 4 | — | — | >218 (aborted) |

| Model | Size | W | Vesperforge s/image | Memory GiB | ComfyUI s/image | ComfyUI memory GiB |
| --- | --- | --: | --: | --: | --: | --: |
| MOSS-Image, 50 steps | 1024×1024 | 1 | 83.72 | 32.56 | 90.09 | 33.04 |
| MOSS-Image, 50 steps | 1024×1024 | 4 | 83.88 | 32.56 | 90.20 | 34.81 |

All rows run the release binaries with default flags (`--precision auto`)
and no environment overrides.

## Install

Prebuilt releases target Apple silicon on macOS 26.2 or newer and bundle Apple
MLX `0.32.5` (`libmlx.dylib`, `mlx.metallib`); no Python or MLX install is
needed.

```sh
brew tap darkskygit/vesperforge https://github.com/darkskygit/Vesperforge
brew install vesperforge
```

The archives are also attached to each
[GitHub release](https://github.com/darkskygit/Vesperforge/releases):
`bin/` holds the binaries and `lib/` the bundled MLX they load through
`@executable_path/../lib`, so the unpacked directory can live anywhere.

### From source

Requirements: macOS on Apple silicon, Rust 1.85 or newer, and Apple MLX
`0.32.5` headers and `libmlx.dylib`. NAX kernels need an M5-class GPU; other
GPUs take the portable paths.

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

`--image` may be repeated; images are attached in order. `--prompt-file -`
reads the prompt from stdin, `--system` sets a system message, `--thinking`
enables the checkpoint's reasoning mode and `--dry-run` renders and tokenizes
without loading weights. `--json` prints one result object with timings,
memory and route counters.

### Concurrent streams

`--requests` reads one JSON object per line and serves them on 1, 2 or 4
stream slots. Each request needs a unique `id` and either `prompt` or
`prompt_ids`; `system`, `thinking`, `max_tokens`, `ignore_eos`, `precision`
and `contract` are optional.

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
| `--precision` | `auto` (default), `exact`, `fast` | `exact` runs only bit-exact kernels. `auto` adds plans listed in `AUTO_CERTIFIED` in `src/precision.rs`. `fast` allows any implemented lossy plan. A request's `"precision"` overrides the flag; while an exact request is active, new `auto` requests also run exact. |
| `--sentinel` | `off`, `shadow` (default), `active` | Watches each lane for non-finite logits, repeated-token loops and a broken output `"contract"` (`"json"` or `{"json_schema": …}`). `shadow` counts; `active` replays a lossy lane with the exact plan from its prompt frontier if nothing was streamed yet, otherwise marks it `fallback_recommended`. |
| `--mtp` | | Draft and verify two tokens per trunk step (Qwen, Flash-Next, GLM). `--mtp-probe` reports the head's hit rate without using it. |

Model-specific switches are `VESPERFORGE_*` environment variables; the
defaults are the qualified configuration and each switch exists to select
the stock control in an A/B run. They are documented next to the code that
reads them and in [`docs/`](docs).

### Images

```sh
./target/release/vesperforge-moss --model-root /path/to/models/MOSS-Image \
  --prompt 'A red sphere to the left of a blue cube on a matte gray surface.' \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output sphere.png
```

The model root holds `DiffusionModels/moss_image_sft_bf16.safetensors`,
`DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json`,
`TextEncoders/qwen3.5_9b_bf16.safetensors` and `VAE/flux2-vae.safetensors`;
`--transformer`, `--text-encoder`, `--tokenizer` and `--vae` override single
files. `--queue jobs.json` renders a list of `{output, seed, noise?}` jobs
with one shared prompt and schedule. `--lora path[:scale]` fuses one or more
`.safetensors` LoRA adapters in FP32 (`0 ULP` pristine restoration between
variant swaps). `--noise` takes the float32 initial noise of a ComfyUI run for
pixel-matched comparisons, and `--dry-run` prints token IDs and the sigma
schedule.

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
streaming parallel tool calls across all four text dialects, JSON Schema
constrained decoding, `POST /v1/images/generations`,
`POST /vf/v1/images/upscale` and asynchronous `/vf/v1/image-jobs`. See
[`docs/text-api.md`](docs/text-api.md), [`docs/runtime.md`](docs/runtime.md)
and [`docs/operations.md`](docs/operations.md) for the wire contract and daemon
configuration.

## Verification

- `tests/native_*.cpp` — operator parity suites. Each fused Metal kernel is
  compared against the stock MLX graph on synthetic weights (`0 ULP` unless the
  header says otherwise); build commands are in each file's header.
- `cargo test` — Rust unit tests, including the precision-certification tables.
- `python3 -B -m unittest discover -s tests -p 'test_*.py'` — harness tests.
- `tools/lossy_gate.py` and `tools/session_bench_eval.py` — the two offline gates a
  lossy plan must pass before it may enter `auto`: KL, flip, ΔNLL, drift,
  width-invariance and needle checks, then a paired non-inferiority benchmark
  on held-out real sessions.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Rust runtime: CLI, dialects, streaming tool-call parser, grammar masks, `F_NOCACHE` context store, MOSS LoRA, upscaler, `ImageFrame` pipeline |
| `src/bin/` | `vesperforge-moss`, `vesperforge-upscale`, benchmark, quality, lossy-gate and checkpoint tools |
| `crates/vf-serve/` | `vesperforge-serve` HTTP/SSE + WebSocket `Responses API` and image-job daemon |
| `native/` | C++20 model graphs and Metal kernels behind a small C ABI |
| `native/vendor/` | Adapted third-party Metal kernels (Apache-2.0) |
| `docs/` | Subsystem architecture and protocol specifications (`architecture.md`, `text-api.md`, `context-store.md`, `images.md`, `runtime.md`, `operations.md`) |
| `tests/` | Native operator parity suites, Rust integration tests and Python harness tests |
| `tools/` | Validation, quality and benchmark harnesses; `release.sh` release packaging |
| `Formula/` | Homebrew formula for the prebuilt release |
| `site/` | `vesperforge.dev` landing page and Cloudflare Worker |

## License

Vesperforge is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). Code under `native/vendor/` keeps
its upstream Apache-2.0 or MIT license. Dependencies, numerical references and
license boundaries are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
