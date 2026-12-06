# Benchmarks and reproduction

This document records the hardware, checkpoints, runtime configurations and
commands behind the numbers in [`README.md`](../README.md) and
[`site/src/data/benchmarks.js`](../site/src/data/benchmarks.js).

## Hardware

- **Primary reference host:** Apple Mac Studio (`Mac17,15`), Apple M5 Ultra
  (30-core CPU, 64-core GPU), 256 GiB unified memory, macOS 27.2. Measured
  sustained GPU memory bandwidth is `979.5 GB/s` (peak `1.2 TB/s`).
- **Mid-range reference host:** Apple Mac Studio (`Mac17,14`), Apple M5 Max
  (18-core CPU, 40-core GPU), 64 GiB unified memory, macOS 27.0.1.

Every published Vesperforge cell verifies `0.0 MiB` (or negative) host swap
delta (`vm.swapusage` before and after each cell). No Vesperforge run is
accepted if host swap increases. On the 64 GiB M5 Max host, every Vesperforge
cell recorded `0.0 MiB` swap delta, while the baseline `oMLX 0.8.5` default
`8K W=1` cell recorded `+0.50 MiB` host swap delta.

## Precision and fairness rules

1. **Same checkpoint and greedy decoding:** Every compared runtime loads the
   exact same weights where the format is shared, with greedy decoding
   (`temperature = 0`, `top_p = 1`). When a runtime only accepts a different
   weight or KV format (such as `GGUF` or quantized KV caches), that difference
   is disclosed next to the table.
2. **Default flags only:** Published Vesperforge rows run release binaries with
   default `--precision auto` and no `VESPERFORGE_*` environment overrides.
3. **`AUTO_CERTIFIED` disclosure:** In `src/precision.rs`, `AUTO_CERTIFIED`
   contains a single certified plan: `C_QWEN_WIDE_M4` for `Qwen3.8-27B`
   four-stream decode up to `64K` context. Every other model, context length and
   batch width runs bit-exact (`0 ULP`) fused kernels under `--precision auto`,
   including all `1M` and `200K` headline benchmarks. Pass `--precision exact`
   to enforce `0 ULP` reference execution across every width and context length.
4. **Real multi-turn sessions:** Text prompts come from long multi-turn
   engineering sessions truncated to each target token length (`8K` to `1M`),
   never repeated filler tokens. Each stream in a `W=4` run receives a distinct
   session so prefix caching cannot collapse the four prompts into one.
5. **oMLX baseline configuration:** The main `oMLX` (`0.8.5` at `8K` to `1M`,
   `0.8.4` at `200K`) columns run oMLX with its default server settings
   (Lightning MTP disabled). Notes below record the separate comparison with
   oMLX Lightning MTP enabled.

## Metric definitions

- **Prefill (`tok/s`):** Total prompt tokens across active streams divided by
  the prefill wall time to first token.
- **Generation (`TG`, `tok/s`):** At `W=1`, generated tokens divided by decode
  wall time. At `W=4`, total generated tokens across all four streams divided by
  the union of decode windows (`last_token - min(first_token)`). The parenthetical
  value in `README.md` reports the active-step rate while decode steps execute.
- **Peak memory (`GiB`):** Maximum process `phys_footprint` (`task_vm_info`)
  observed over the full lifetime of the run, in binary gibibytes (`1024^3`).
- **Memory safety abort (`>218 GiB`):** On the 256 GiB Mac Studio, a benchmark
  cell is halted when process physical footprint crosses `218 GiB` to protect
  the host from swap collapse.

## Reproduction commands

Build release binaries from source (or install via Homebrew):

```sh
export MLX_ROOT=/path/to/mlx
RUSTFLAGS="-D warnings" cargo build --workspace --bins --release --locked
```

### Single-stream (`W=1`) text run

```sh
./target/release/vesperforge \
  --model /path/to/Qwen4-35B-A3B \
  --prompt-file session_1m.txt \
  --max-tokens 128 \
  --json
```

Pass `--precision exact` to force pure reference execution with `0 ULP` width
invariance:

```sh
./target/release/vesperforge \
  --model /path/to/GLM-5.3-Flash \
  --prompt-file session_200k.txt \
  --max-tokens 128 \
  --precision exact \
  --json
```

### Four-stream (`W=4`) concurrent text run

Create a JSONL file with four distinct sessions (`id`, `prompt` or `prompt_ids`,
`max_tokens: 128`, `ignore_eos: true`) and run:

```sh
./target/release/vesperforge \
  --model /path/to/Qwen4-35B-A3B \
  --requests batch_4x1m.jsonl \
  --streams 4
```

The final JSONL summary object reports `prefill_tok_s`, `decode_union_tok_s`,
`decode_active_tok_s`, peak `phys_footprint` and sentinel counters.

### Diffusion image generation (`MOSS-Image`)

Single image (`1024x1024`, 50 steps):

```sh
./target/release/vesperforge-moss \
  --model-root /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output image_01.png
```

Four-image hot-weight queue (`--queue jobs.json`):

```sh
./target/release/vesperforge-moss \
  --model-root /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 \
  --queue jobs.json
```

### Native operator parity and memory-streaming checks

Each `tests/native_*.cpp` file contains its exact `clang++` build line in its
top comment and asserts `0 ULP` parity against Apple MLX reference operators.
Run the full Rust and Python test suites with:

```sh
DYLD_LIBRARY_PATH="$MLX_ROOT/lib" cargo test --workspace --lib --bins --tests --release --locked
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

## Multi-context scaling policy

Any supported language model whose prefill exceeds `3,000 tok/s` (or whose full
common-context sweep completes within 5 minutes) is measured across all common
context sizes (`8K`, `32K`, `64K`, `128K`, `256K`, `512K`, `1M`) at both `W=1`
and `W=4` on real engineering sessions, and rendered interactively in
[`vesperforge.dev`](https://vesperforge.dev/). Slower prefill models
(`GLM-5.3-Flash` and `Qwen3.8-27B`) are measured at `200K`.

## oMLX 0.8.5 Lightning MTP (`mtp_enabled=True`) comparison

The headline tables in [`README.md`](../README.md) and `vesperforge.dev` compare
against oMLX (`0.8.5`) with its default server settings (`mtp_enabled=False`)
because enabling oMLX Lightning MTP (`mtp_enabled=True`) reduces decode speed on
both 1M-context models on real engineering sessions (Apple M5 Ultra, 256 GiB,
same checkpoints and prompts, `0.0 MiB` swap delta):

| Model | Ctx | W | Vesperforge TG | oMLX default TG | oMLX MTP TG | Vesperforge GiB | oMLX default GiB | oMLX MTP GiB |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | 8K | 1 | 177.1 | 122.4 | 43.0 | 34.6 | 36.1 | 36.8 |
| Qwen4-35B-A3B | 128K | 1 | 168.6 | 140.5 | 83.7 | 43.8 | 40.5 | 41.4 |
| Qwen4-35B-A3B | 512K | 1 | 141.4 | 108.7 | 71.8 | 52.4 | 59.0 | 54.8 |
| Qwen4-35B-A3B | 1M | 1 | 136.2 | 90.6 | 43.1 | 64.0 | 96.5 | 83.6 |
| Qwen4-35B-A3B | 8K | 4 | 385.6 | 110.3 | 90.5 | 37.1 | 36.4 | 38.0 |
| Qwen4-35B-A3B | 128K | 4 | 346.2 | 78.7 | 55.5 | 53.2 | 55.6 | 56.0 |
| Qwen4-35B-A3B | 512K | 4 | 293.3 | 36.9 | 26.0 | 86.9 | 118.5 | 116.8 |
| Qwen4-35B-A3B | 1M | 4 | 249.6 | >218 (aborted) | 11.9 | 131.6 | >218 | 183.2 |
| Qwen3.8-Flash-Next | 8K | 1 | 122.6 | 117.3 | 48.0 | 103.2 | 103.3 | 105.0 |
| Qwen3.8-Flash-Next | 128K | 1 | 116.1 | 94.8 | 86.3 | 111.4 | 107.9 | 109.9 |
| Qwen3.8-Flash-Next | 1M | 1 | 95.7 | 65.4 | 33.5 | 133.7 | 163.5 | 152.7 |
| Qwen3.8-Flash-Next | 8K | 4 | 204.4 | 58.9 | 42.1 | 106.0 | 103.2 | 105.3 |
| Qwen3.8-Flash-Next | 128K | 4 | 196.1 | 47.0 | 38.8 | 121.5 | 124.6 | 126.1 |
| Qwen3.8-Flash-Next | 1M | 4 | 158.2 | >218 (aborted) | >218 (aborted) | 180.4 | >218 | >218 |

Across every measured point, oMLX default (`mtp_enabled=False`) is faster than
oMLX Lightning MTP (`mtp_enabled=True`). At `Qwen4-35B-A3B 1M W=4`, oMLX with
MTP finishes within memory (`183.2 GiB`) at `11.9 tok/s`, where Vesperforge runs
at `249.6 tok/s` (`20.9x` faster) in `131.6 GiB` (`51.6 GiB` less memory).

## Additional runtimes on Apple M5 Ultra (256 GiB)

### `inferd 0.7.0` (`exact` and `fast`, MTP=1) on `Qwen4-35B-A3B-oQ4e-mtp`

Same machine (`Apple M5 Ultra, 256 GiB`), same `Qwen4-35B-A3B-oQ4e-mtp` weights
and same real multi-turn sessions (`0.0 MiB` swap delta). `inferd 0.7.0` runs
with its checkpoint MTP drafter enabled (`MTP=1`), `INFERD_PRESET=exact` (BF16
KV) or `INFERD_PRESET=fast` (8-bit KV), `--agents 4 --context 1048576 --spill off`,
via a read-only symlink view pointing root tokenizer files to `tokenizer-compat/`
and `/v1/completions` (its Python frontend does not pass `trust_remote_code=True`
and `tokenizer-compat/` has no `chat_template`). Because `inferd 0.7.0` does not
return `prompt_tokens` in its `/v1/completions` response, `inferd` prefill
throughput (`PP`) across all 12 M5 Ultra cells (`exact` and `fast` at `8K`,
`128K` and `1M`, `W=1` and `W=4`) divides the target prompt lengths (`8,192`,
`131,072` and `1,040,000` tokens) by prefill wall time. On a 256 GiB Mac Studio, `inferd` statically sizes its pool at `32.0 GiB`
weights plus `140 GiB` KV. Direct `proc_pid_rusage` (`ri_phys_footprint`)
probing of `./build/inferd` plus `frontend/serve.py` under `--agents 4 --context
1048576 --spill off` measured **`186.6` to `186.7 GiB`** (`exact`) and
**`181.0` to `181.2 GiB`** (`fast`) at startup, `8K W=1`, `128K W=1` and
`8K W=4`. Longer cells (`1M W=1`, `128K W=4`, `1M W=4`) were not directly
probed with the footprint monitor and are left blank (`—`) rather than
extrapolated.

| Ctx | W | Vesperforge PP | `inferd` exact PP | `inferd` fast PP | Vesperforge TG | `inferd` exact TG | `inferd` fast TG | Vesperforge GiB | `inferd` exact GiB | `inferd` fast GiB |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | **8,747.6** | 5,263.3 | 6,232.5 | 177.1 | **311.1** | **337.4** | **34.6** | 186.6 | 181.0 |
| 128K | 1 | **8,920.8** | 5,979.4 | 6,000.8 | 168.6 | 146.1 | **178.7** | **43.8** | 186.6 | 181.0 |
| 1M | 1 | **5,363.7** | 2,205.3 | 2,222.2 | 136.2 | **157.0** | **158.0** | **64.0** | — | — |
| 8K | 4 | **9,756.8** | 8,847.3 | 9,250.3 | **385.6** | 153.8 | 163.6 | **37.1** | 186.7 | 181.2 |
| 128K | 4 | **8,960.6** | 7,021.6 | 6,994.5 | **346.2** | 6.84 | 6.82 | **53.2** | — | — |
| 1M | 4 | **4,836.2** | 2,944.5 | 2,883.4 | **249.6** | 2.50 | 3.51 | **131.6** | — | — |

Trade-offs observed on the same checkpoint:

- **Single-stream (`W=1`):** `inferd 0.7.0` leads short-context `8K W=1` decode
  (`311.1` exact / `337.4` fast vs Vesperforge `177.1 tok/s`) and edges ahead on
  `1M W=1` decode (`157.0` / `158.0` vs `136.2 tok/s`), while Vesperforge
  prefills faster at every stop (`1.66x` at `8K`, `1.49x` at `128K`, `2.43x` at
  `1M`) and grows memory on demand (`34.6` to `64.0 GiB` vs `186.6 GiB` static
  startup allocation).
- **Concurrent (`W=4`):** Vesperforge batches prefill and `2W` MTP decode across
  all four streams, leading prefill at every stop (`9,756.8` / `8,960.6` /
  `4,836.2 tok/s`) and delivering `2.51x` (`8K`), `50.6x` (`128K`) and `99.8x`
  (`1M`, `249.6` vs `2.50 tok/s` exact / `71.1x` vs `3.51 tok/s` fast) higher
  union-window concurrent decode throughput while keeping `8K W=4` at `37.1 GiB`
  vs `186.7 GiB` (`-149.6 GiB`).

### `llama.cpp b13019` Metal on `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards)

Both runtimes load the exact same three-shard community GGUF (`Q4_K_M` with
`IQ4_NL` per-layer embeddings, no MTP weights), greedy decoding, `0.0 MiB` swap
delta. `llama-server` runs with `-ngl 99 -fa on -np W --cache-ram 0 --no-context-shift`.
Vesperforge loads the GGUF directly with `--quant-cache` (`2.45 s` warm reload
and 64-token factual response, bit-exact across reloads).

| Ctx | W | Vesperforge GGUF PP | `llama.cpp` PP | Vesperforge GGUF TG | `llama.cpp` TG | Vesperforge GiB | `llama.cpp` GiB |
| --- | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | **5,160.2** | 2,621.2 | 88.6 | **99.1** | — | **21.4** |
| 128K | 1 | **8,241.7** | 2,402.7 | **83.4** | 77.5 | — | **29.0** |
| 1M | 1 | **5,099.8** | 1,580.5 | **61.6** | 33.5 | — | 56.5 |
| 8K | 4 | **8,258.5** | 2,606.9 | **207.9** (207.8) | 51.0 | 37.3 | **24.1** |
| 128K | 4 | **8,263.4** | 2,362.9 | **187.7** (189.5) | 3.04 | 52.6 | **44.0** |
| 1M | 4 | **4,648.0** | stalled | **158.3** (160.2) | stalled | **124.0** | 122.7 (0% GPU) |

On the same `Q4_K_M` GGUF without MTP, Vesperforge prefills `1.97x` to `3.50x`
faster, decodes `1.84x` faster at `1M W=1` and `61.7x` faster at `128K W=4`, and
completes `1M W=4` (`4.19M` total tokens) at `158.3 tok/s` in `124.0 GiB` where
`llama-server` stalled at `122.7 GiB` with `0%` GPU utilization. At `8K W=1`,
`llama.cpp` leads decode (`99.1` vs `88.6 tok/s`) and uses lower resident memory
at short contexts because GGUF `IQ4_NL` PLE tables remained resident in that
`0.0.3` run (`0.0.4` adds `F_NOCACHE` disk streaming and mid-run eviction for
GGUF PLE tables under memory pressure).
Single-session Vesperforge GGUF physical footprint is omitted (`—`) because that
pass sampled `ps` RSS rather than Mach `task_vm_info` `phys_footprint`.

### `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, 2 shards, `--mtp`)

Tested directly from the two-shard Unsloth Dynamic GGUF (`IQ4_NL` on both
`token_embd.weight` and `per_layer_token_embd.weight`, plus bundled MTP
weights) on `Apple M5 Ultra (256 GiB)` with `--quant-cache` and `--mtp`
(`0.0 MiB` swap delta). Cold import plus `--quant-cache` write and a 64-token
factual TLB response completed in `10.22 s`, and warm cache reload completed in
`2.59 s` with bit-identical output (`warm_exact = true`).

| Ctx | W | Vesperforge `UD-Q4_K_XL` PP | Vesperforge `UD-Q4_K_XL` TG | Peak GiB |
| --- | --: | --: | --: | --: |
| 8K | 1 | 6,632.0 | 132.2 | 39.4 |
| 128K | 1 | 7,809.5 | 118.4 | 48.9 |
| 1M | 1 | 4,900.4 | 96.7 | 68.7 |
| 8K | 4 | 8,474.0 | 238.5 (238.3) | 42.2 |
| 128K | 4 | 7,832.9 | 216.1 (218.3) | 57.9 |

## Cross-hardware comparison on Apple M5 Max (64 GiB)

Measured on an idle `Apple Mac Studio (Apple M5 Max, 18-core CPU, 40-core GPU,
64 GiB unified memory, macOS 27.0.1)` with `0.0 MiB` swap delta across every
Vesperforge cell (`oMLX default 8K W=1` recorded `+0.50 MiB` swap delta). A
safety guard halts any cell exceeding `52.0 GiB` physical footprint or `64 MiB`
host swap delta.

### `Qwen4-35B-A3B-oQ4e-mtp` (dynamic `F_NOCACHE` Engram streaming vs `oMLX 0.8.5`)

On 64 GiB unified memory, Vesperforge automatically streams the `11.9 GiB`
Engram PLE table from disk via `F_NOCACHE`, cutting peak memory by `7.5` to
`13.5 GiB` against `oMLX 0.8.5` default (up to `14.2 GiB` against `oMLX` MTP)
with zero swap and delivering `3.06x` to `4.91x` higher four-stream decode
throughput. On this 64 GiB host, prefill ran at `2,862.8` to `3,843.1 tok/s`
against `oMLX` `5,162.8` to `6,131.6 tok/s`.

| Ctx | W | VF PP | oMLX PP | oMLX MTP PP | VF TG | oMLX TG | oMLX MTP TG | VF GiB | oMLX GiB | oMLX MTP GiB |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | 2,862.8 | **6,131.6** | 5,922.7 | 148.3 | 72.7 | **156.1** | **22.7** | 36.2 | 36.6 |
| 32K | 1 | 3,028.8 | **5,980.2** | 5,762.2 | **150.3** | 106.4 | 149.4 | **23.7** | 37.2 | 37.9 |
| 128K | 1 | 3,458.1 | **5,667.6** | 5,423.1 | **143.1** | 104.0 | 116.7 | **32.5** | 40.0 | 40.8 |
| 256K | 1 | 3,269.4 | **5,162.8** | 4,914.6 | **104.0** | 96.7 | 91.9 | **35.3** | 45.3 | 45.3 |
| 8K | 4 | 3,352.1 | **5,317.4** | 4,556.4 | **246.1** (246.3) | 80.4 (163.8) | 68.4 (141.8) | **25.3** | 36.2 | 37.3 |
| 32K | 4 | 3,565.4 | **5,781.9** | 5,404.2 | **241.9** (243.6) | 73.2 (152.0) | 61.5 (124.8) | **27.8** | 40.6 | 42.1 |
| 128K | 4 | 3,843.1 | **5,443.4** | — | **229.2** (223.4) | 46.7 (87.6) | >52.0 (aborted) | **41.1** | 52.0 | 52.7 (aborted) |

Cross-format reference on 64 GiB M5 Max (different checkpoint, not apples to
apples with `oQ4e-mtp` above): on `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, no
MTP weights), `llama.cpp` measured `1,684.8 PP / 84.1 TG` (`21.4 GiB`) at
`8K W=1`, `1,798.2 PP / 72.3 TG` (`30.5 GiB`) at `128K W=1`, `1,926.9 PP /
39.8 TG` (`25.2 GiB`) at `8K W=4`, and `1,638.2 PP / 2.13 TG` (`44.2 GiB`) at
`128K W=4`. A clean-idle Vesperforge pass on the same `Q4_K_M` GGUF on 64 GiB
M5 Max is not yet measured (an earlier pass ran under host GPU contention and
triggered the 64 GiB swap guard at `128K W=4`).

### `Qwen3.8-27B-MLX-4bit` (`Vesperforge` vs `oMLX 0.8.5` vs `inferd 0.7.0`)

| Ctx | W | Vesperforge PP / TG | oMLX PP / TG | `inferd` exact PP / TG | Vesperforge GiB | oMLX GiB | `inferd` GiB (host-monitored) |
| --- | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | **1,130.4 / 32.7** | 932.8 / 30.8 | 1,036.7 / 30.2 | **16.1** | 19.3 | 51.1 |
| 64K | 1 | 847.8 / **26.7** | 817.6 / 24.7 | **908.5** / 22.4 | **19.6** | 22.9 | 51.1 |
| 200K | 1 | 482.4 / **18.1** | **486.0** / 16.9 | — | **28.2** | 31.3 | — |
| 8K | 4 | 878.7 / **94.6** | 737.3 / 28.2 | **1,188.5** / 15.7 | **18.8** | 21.7 | 51.4 |
| 64K | 4 | 679.8 / **40.1** | 670.8 / 9.24 | **916.9** / 1.73 | **32.8** | 42.9 | 51.4 |

On 64 GiB unified memory, `inferd 0.7.0` statically pre-allocates `50.2` to
`51.4 GiB` (whole-job physical footprint recorded by the host memory monitor:
`51.1 GiB` exact at `W=1` and `51.4 GiB` exact at `W=4`, and `50.2 GiB` fast at
`W=1` and `51.4 GiB` fast at `W=4`) even for the `15 GiB` `Qwen3.8-27B`
checkpoint. These M5 Max `inferd` memory figures reflect the host-observed static
pool footprint for each stream-width phase (`W=1` and `W=4`) rather than separate
per-context-length memory re-measurements. `inferd-fast` ran `24.0 / 18.4 / 13.7 tok/s` at
`8K W=1 / 64K W=1 / 8K W=4` and was stopped by the host memory pressure guard
at `64K W=4` using `51.4 GiB`. Vesperforge sustains `40.1 tok/s` at `64K W=4`
(`4.33x` oMLX, `23.2x` `inferd` exact) in `32.8 GiB`.

### `MOSS-Image` (`1024x1024`, 50 steps, lossless `--precision auto`) on 64 GiB M5 Max

- **`W=1`:** `163.26 s/image` (steady `3.12 s/step`) at **`14.94 GiB`** peak
  physical footprint (`0.0 MiB` swap delta).
- **`W=4` (`--queue` serial reuse):** `678.02 s` total (`169.51 s/image`) at
  **`14.11 GiB`** peak physical footprint (`0.0 MiB` swap delta, byte-identical
  seed 42 output).

## Daemon batching and exact width-invariance (`0.0.4`)

Measured on `Apple M5 Ultra (256 GiB)` with `0.0 MiB` swap delta:

- **`vesperforge-serve` concurrent HTTP/SSE (`Qwen4-35B-A3B`):**
  - `precision = "exact"`: `16K W=1` HTTP/SSE decodes at `206.2 tok/s`
    (`1.70 s` TTFT), and `16K W=4` lane 0 matches `W=1` bit for bit.
  - `precision = "auto"`: `16K W=4` reaches `8,592.0 PP / 203.0 tok/s` union
    (`98.7%` of CLI `205.6 tok/s` on the same prompts, `39.7 GiB`), and
    `128K W=4` reaches `8,584.2 PP / 268.1 tok/s` union (`49.3 GiB`). Mixed
    concurrent batches (greedy, sampled, JSON Schema constrained and early
    client disconnect) drain cleanly to `0` active lanes.
  - Cold process restart `.seg` restore: a `125,979`-token prompt restores
    `122,880` tokens (`97.5%`) from disk in `2.32 s` TTFT while a live decoding
    sibling holds `8.21 ms` median and `10.84 ms` max inter-token latency.
- **`GLM-5.3-Flash` `200K` `--precision exact` full-length parity:** across the
  four real sessions (`[197774, 180672, 194868, 187052]` tokens, `--glm-wired-gib 184`),
  `W=4` (`181.1 GiB`) matches standalone `W=1` bit for bit on all four lanes,
  including lane 4 (`187,052` tokens).

## Third-party attribution

Vesperforge links unmodified Apple MLX (`0.32.5`, MIT) and adapts select Metal
kernels from oMLX (Apache-2.0) under `native/vendor/`. See
[`THIRD_PARTY.md`](../THIRD_PARTY.md) for exact commit hashes, file lists and
licenses.
