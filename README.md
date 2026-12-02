# Vesperforge

Native long-context, multimodal and multi-stream inference for Apple silicon.

Vesperforge runs hybrid-attention MoE language models and a diffusion image
model directly on Apple's unified memory, from 200K-token prompts to
1024×1024 images, with one to four concurrent streams sharing the same
weights. Rust owns request admission, tokenization and chat templates,
continuous batching and transactional rollback. C++20 and Metal own the
numerics: fused quantized projections, sparse attention, linear-attention
recurrences and DiT denoising, built on Apple MLX and Metal 4 NAX tensor
operations.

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
- **Native MTP.** Checkpoints with a multi-token-prediction head draft one
  token and verify two rows per trunk step. The output is the greedy sequence
  of plain decoding; rejected drafts roll back through `SessionTransaction`
  marks, which swap state handles in O(1) instead of copying caches.
- **Sparse and linear attention.** Qwen Sparse Attention selects KV blocks
  with a 64-bit low-register top-k that covers 262K tokens; Gated DeltaNet and
  Kimi Delta Attention keep their FP32 recurrent state register-resident
  through 12-token staged scans. GLM's sparse MLA selects its top-512 blocks
  with a 16-bit radix select.
- **Unified-memory residency.** Per-layer embedding tables are packed on the
  host and stay resident (or are mapped read-only from the checkpoint);
  hot-weight overlays and wired-memory budgets are explicit, and process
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

## Building

Requirements: macOS on Apple silicon, Rust 1.85 or newer, and Apple MLX
`0.32.5` headers and `libmlx.dylib`. NAX kernels need an M5-class GPU; other
GPUs take the portable paths.

```sh
export MLX_ROOT=/path/to/mlx   # contains include/mlx/mlx.h and lib/libmlx.dylib
cargo build --release --locked
cargo test --release --locked
```

Without `MLX_ROOT`, `build.rs` looks for the MLX bundled with an installed
[oMLX](https://github.com/jundot/omlx) app, which also provides the
precompiled QSA metallibs used by the native sparse-attention path.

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
reads them.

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
with one shared prompt and schedule. `--noise` takes the float32 initial
noise of a ComfyUI run for pixel-matched comparisons, and `--dry-run` prints
token IDs and the sigma schedule.

## Performance

Apple M5 Ultra, 256 GiB. 200K-token real engineering-session prompts and
1024×1024 images; `W` is the number of concurrent streams. Decode (TG) at
`W=4` is total tokens over the union of decode windows, with the active-step
rate in parentheses. Memory is peak process physical footprint. Same
checkpoints, prompts and greedy settings for every runtime; oMLX (`0.8.5` for
Qwen4-35B-A3B, `0.8.4` for the other language models; oMLX runs Qwen4-35B-A3B
without the 41st MTP layer), `vllm-metal` (`0.34.0`), `SGLang-MLX` and ComfyUI
are the external baselines.

| Model | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB | oMLX prefill | oMLX TG | oMLX memory |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | 200K | 1 | 7,065.8 | 160.94 | 29.35 | 7,985.6 | 115.56 | 43.19 |
| Qwen4-35B-A3B | 200K | 4 | 6,939.8 | 125.40 (126.48) | 45.63 | 8,119.4 | 35.43 (127.35) | 63.58 |
| Qwen3.8-Flash-Next | 200K | 1 | 3,385.6 | 97.68 | 107.56 | 3,487.9 | 93.95 | 115.13 |
| Qwen3.8-Flash-Next | 200K | 4 | 3,449.7 | 77.51 (88.74) | 126.62 | 3,412.8 | 26.41 (87.91) | 164.10 |
| GLM-5.3-Flash | 200K | 1 | 1,714.5 | 45.38 | 175.34 | 1,936.5 | 55.20 | 180.10 |
| GLM-5.3-Flash | 200K | 4 | 1,707.0 | 52.30 (53.62) | 182.04 | 1,949.7 | 23.67 (65.61) | 193.06 |
| Qwen3.8-27B | 200K | 1 | 841.7 | 34.93 | 32.86 | 862.0 | 26.62 | 33.95 |
| Qwen3.8-27B | 200K | 4 | 798.5 | 35.23 (35.31) | 75.10 | 833.1 | 5.21 (21.90) | 105.61 |

Same-machine `vllm-metal` and `SGLang-MLX` comparison on Qwen3.8-27B at 200K
(Qwen4-35B-A3B, Qwen3.8-Flash-Next and GLM-5.3-Flash are not supported by
either upstream runtime on Apple silicon):

| Runtime | Ctx | W | Prefill tok/s | TG tok/s | Memory GiB |
| --- | --- | --: | --: | --: | --: |
| Vesperforge | 200K | 1 | 841.7 | 34.93 | 32.86 |
| `vllm-metal` `0.34.0` | 200K | 1 | 646.5 | 27.41 | 71.74 |
| `SGLang-MLX` | 200K | 1 | 815.5 | 29.41 | 58.12 |
| Vesperforge | 200K | 4 | 798.5 | 35.23 (35.31) | 75.10 |
| `vllm-metal` `0.34.0` | 200K | 4 | 548.1 | 0.44 (1.60) | 97.82 |
| `SGLang-MLX` | 200K | 4 | — | — | >218 (aborted) |

| Model | Size | W | Vesperforge s/image | Memory GiB | ComfyUI s/image | ComfyUI memory GiB |
| --- | --- | --: | --: | --: | --: | --: |
| MOSS-Image, 50 steps | 1024×1024 | 1 | 89.13 | 32.08 | 90.09 | 33.04 |
| MOSS-Image, 50 steps | 1024×1024 | 4 | 89.44 | 32.08 | 90.20 | 34.81 |

All rows run the release binaries with default flags (`--precision auto`)
and no environment overrides.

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
| `src/` | Rust runtime: CLI, scheduler and batching, precision plans, sentinel, model loaders, vision preprocessing |
| `src/bin/` | `vesperforge-moss`, benchmark, quality, lossy-gate and checkpoint tools |
| `native/` | C++20 model graphs and Metal kernels behind a small C ABI |
| `native/vendor/` | Adapted third-party Metal kernels (Apache-2.0) |
| `tests/` | Native operator parity suites and Python harness tests |
| `tools/` | Validation, quality and benchmark harnesses |

## License

Vesperforge is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). Code under `native/vendor/` keeps
its upstream Apache-2.0 or MIT license. Dependencies, numerical references and
license boundaries are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
