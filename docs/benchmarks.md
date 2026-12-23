# Benchmarks and reproduction

This document records the hardware, checkpoints, runtime configurations and
commands behind the numbers in [`README.md`](../README.md) and
[`benchmarks/`](../benchmarks/).

## Hardware

- **Primary reference host:** Apple Mac Studio (`Mac17,15`), Apple M5 Ultra
  (30-core CPU, 64-core GPU), 256 GiB unified memory, macOS 27.2. Measured
  sustained GPU memory bandwidth is `979.5 GB/s` (peak `1.2 TB/s`).
- **Mid-range reference host:** Apple Mac Studio (`Mac17,14`), Apple M5 Max
  (18-core CPU, 40-core GPU), 64 GiB unified memory, macOS 27.0.1.
- **Entry reference host:** Apple Mac mini, Apple M5 Pro, 64 GiB unified memory,
  macOS 27.2.

Every published Vesperforge cell verifies zero host swap increase (`<= 0.0 MiB`
delta in `vm.swapusage` before and after each cell). No Vesperforge run is
accepted if host swap increases. On the 64 GiB M5 Max host, every Vesperforge
cell recorded zero host swap increase (`<= 0.0 MiB` delta, including `-16.0 MiB`
swap reclaimed in `Qwen3.8-27B 200K W=1`). The historical `oMLX 0.8.5`
default `8K W=1` run recorded `+0.50 MiB` host swap delta.

## Precision and fairness rules

1. **Matched inputs and greedy decoding:** For a direct comparison, match
   weights and prompts where supported, match image resolution and step count,
   and use greedy text decoding (`temperature = 0`, `top_p = 1`). Document any
   weight or KV format differences next to the table. Cells can be refreshed
   independently. A legacy format label gives only the format. A public
   repository name identifies the declared source. Verify revisions,
   quantization and prompts from the run records.
2. **Default flags only:** Published Vesperforge rows run release binaries with
   default `--precision auto` and no `VESPERFORGE_*` environment overrides.
3. **`AUTO_CERTIFIED` and approved `--precision auto` exceptions:** In
   `src/precision.rs`, `AUTO_CERTIFIED` enables `C_VERIFY_NAX_QMV` for two to
   four greedy streams on `Qwen3.8-27B` or `Qwen4-35B-A3B` and enables
   `C_VERIFY_NAX_SDPA` for one to four greedy streams on `Qwen3.8-27B`
   (combining `C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA` at `W = 2..4`) at every
   context length on NAX GPUs. Both plans keep native `2W` MTP verification
   active. On NAX GPUs, one to four greedy Qwen27 streams with `--draft-model`
   use `C_VERIFY_NAX_SDPA` for external DFlash2 verification. At `W = 1`,
   a Q4 draft with a block size of at least eight and supported affine target
   projections also uses `C_VERIFY_NAX_QMV` for eight-row verification. Under
   `--precision auto`, concurrent streams (`W > 1`) share ragged cohort
   prefill tails and preserve exact batched decode outside these routes.
   DeepSeek-V4.1 without an external draft uses `Plan::C_DS41_PREFILL` at every
   context length and width. On NAX GPUs the plan uses compatible sparse
   attention kernels for prefill chunks of at least 16 rows. The kernels
   qualify as a named FP32 reference tolerance exception. Shorter chunks
   and decode keep exact kernels.
   Sampled or constrained streams, Qwen4 MoE at width one and GPUs without
   NAX use `Plan::EXACT` on these models. Flash Next uses exact decode by
   default and uses `C_VERIFY_NAX_QMV` only as an explicit candidate.
   Use `--precision exact` to guarantee identical output across widths. Every
   other model, context length and batch width runs bit-exact (`0 ULP`) fused kernels under `--precision auto`, with seven
   approved exceptions: QSA
   sparse prefill attention on NAX and non-NAX GPUs keeps bit-exact block
   selection and chunk/cohort self-consistency while verifying attention output
   against stock within tolerance, `MOSS-Image` `--precision auto` defaults to
   native `BF16` block projections with an `FP32` residual trunk (while
   `--precision exact` keeps `TF32`/`FP32`), `Ling-3.2` fused Metal kernels
   (paged Flash-MLA prefill, block-`FP8` matrix MoE prefill and 2-pass paged
   MLA decode) keep bit-exact single-row, batched-decode and `NextN` verify
   self-consistency while verifying output against the `FP32` reference within
   tolerance (and in `--precision exact`, Ling-3.2 uses reference attention for
   long prefill chunks while keeping the same row-exact decode path),
   `ERNIE-5.5` prefill kernels (`Plan::C_ERNIE55_PREFILL`) use Metal 4 NAX
   4-SG Split-D prefill attention and `BF16` absorbed MLA matmul in `auto` and
   `fast` verified within tolerance against the `FP32` reference (while
   `--precision exact`, single-row and batched decode, and DSpark verification
   keep bit-exact `FP32`/reference paths), DeepSeek-V4.1 sparse prefill
   attention (`Plan::C_DS41_PREFILL`), `C_VERIFY_NAX_QMV` affine NAX
   decode projections on `Qwen3.8-27B` and `Qwen4-35B-A3B` verify against the
   `FP32` reference within tolerance for two to four greedy streams on NAX
   GPUs and for eligible single-stream Qwen3.8-27B DFlash2 eight-row verification.
   `C_VERIFY_NAX_SDPA` Metal 4 NAX 4-SG Split-D `BF16` decode SDPA
   on `Qwen3.8-27B` verifies against the `FP32` reference within tolerance for
   one to four greedy streams on NAX GPUs.
4. **Prompt sources:** On M5 Pro, input lengths inferred from Vesperforge
   timings fit public code-review prompts for the v0.0.24 `Qwen4-35B-A3B`
   SafeTensors and GGUF points and the `Qwen3.8-27B` SafeTensors sweep.
   The original prompts are unconfirmed. Prompt sources for the older short
   `Qwen4-35B-A3B` points and `Qwen3.8-27B` GGUF points are unknown.
   On M5 Max, Vesperforge's `Qwen3.8-27B` timings fit fixed lengths.
   The prompt source is unknown.

   On M5 Ultra, the `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash` and
   `Qwen3.8-27B` sweeps cut prompts at natural conversation boundaries,
   as did the v0.0.8 Vesperforge `Qwen4-35B-A3B` GGUF sweep on M5 Max.

   On M5 Ultra, the Vesperforge v0.0.49 SafeTensors `Qwen4-35B-A3B` sweep uses
   natural conversation boundaries at every stop, with 1,039,578 to 1,039,916
   tokens per stream at `1M`. Historical M5 Ultra competitors
   used fixed lengths at the shorter stops. The M5 Max SafeTensors
   `Qwen4-35B-A3B` sweep uses fixed target lengths.

   The M5 Ultra `Qwen3.8-Flash-Next` v0.0.49 sweep cuts prompts at natural
   conversation boundaries within the native 262,144-token context. It
   covers `8K` to `256K` at `W=1` and `W=4`. The four remaining Vesperforge
   points use the fixed-length v0.0.14 measurements. The retained `512K` and
   `1M` points use 4× YaRN, with 998,000 tokens per stream at `1M`.

   M5 Ultra `DeepSeek-V4.1-Flash` has v0.0.57 measurements from `8K` to
   `200K` at `W=1` and `W=4`.

   The original v0.0.22 `Ling-3.2-air` and `Inkling-2-Mini` runs used
   re-tokenized prompts capped at `target - 256` (`7,936`, `199,744`, `999,744`).
   Ling truncates longer transcripts without repetition. Inkling concatenates shorter transcripts
   as `ids + ids` before truncation. Each stream in a `W=4` run receives a
   distinct session so prefix caching cannot collapse the four prompts into
   one.

   On M5 Ultra, the v0.0.49 `Ling-3.2-air` runs cut prompts at natural
   conversation boundaries at every stop.

   On M5 Ultra, the v0.0.35 `Inkling-2-Mini` `8K` runs at `W=1` and `W=4`
   use the same concatenation and truncation, with 7,936 input tokens and
   128 output tokens per stream. The v0.0.36 `200K` runs end at natural
   conversation boundaries. The single stream uses 195,473 input tokens.
   The four streams use 195,473, 186,250, 194,393 and 193,160 input tokens,
   respectively. Both runs generate 128 output tokens per stream. The `1M`
   point uses the original v0.0.22 prompt cut. The
   [v0.0.22 results](benchmark-history.md#0022-verification-ling-32-air-inkling-2-mini-and-m5-ultra--m5-max--m5-pro-5-stop-image-scaling)
   record the earlier `200K` measurements on concatenated prompts.

   On M5 Ultra, both v0.0.35 diagnostics with native block-`FP8`
   `inclusionAI/Ling-3.2-air` failed at the first prefill step before decoding.
   They used nominal `8K` inputs, `max_tokens: 8` and `--requests --precision auto`
   at `W=1` and `W=4`. Both diagnostics passed under the same conditions with the
   [prefill and batched decode fix](https://github.com/darkskygit/Vesperforge/commit/873c0449ed764611cf2b559f0dbdb8e80d86e165),
   which landed on main after the v0.0.35 package. The benchmark tables retain
   the original v0.0.22 Ling results because these runs served as diagnostics.

   The original v0.0.22 `Inkling-2-Mini` `1M W=1` run used DSpark.
   From v0.0.33 through v0.0.42, Inkling skipped DSpark for prompts of 262,144
   tokens or more. Since v0.0.43, it drafts at every prompt length.
5. **Historical oMLX baselines:** The default server runs disabled Lightning
   MTP. The separate oMLX Lightning runs enabled it.
6. **Historical weight sources:** On M5 Ultra, Vesperforge used modified weights
   for the 4-bit MLX SafeTensors runs without a repository label in the v0.0.35
   `Qwen3.8-27B` and `Qwen4-35B-A3B` sweeps and the v0.0.32 `Qwen3.8-Flash-Next`
   sweep at natural conversation boundaries. For v0.0.35 `DeepSeek-V4.1-Flash`,
   only the iQ-MLX 3.0 bpw SafeTensors format is confirmed.

## Metric definitions

- **Harness scope (Offline CLI Microbench):** Primary scaling curves and
  headline text tables below measure **Offline CLI Microbench** runs via
  `vesperforge --streams W`, which closes over bounded `sibling_converge`
  alignment (`docs/runtime.md`). Multi-turn continuous-batch HTTP serving via
  `vesperforge serve` (no sibling hold window) is documented in the
  [daemon batching results in the benchmark history](benchmark-history.md#daemon-batching-and-exact-width-invariance-004).
  The "Historical runtime versions and settings" table below records the versions
  and settings for the historical competitor HTTP servers and image pipelines.
  oMLX can also be measured through its release's in-process batching engine.
  Text runs use greedy decoding and image runs use fixed seeds.
  Checkpoints and prompt cuts follow the rules above. The historical M5 Ultra
  Qwen4 competitor rows at shorter contexts use different prompt lengths from
  the Vesperforge v0.0.35 refresh.
- **Prefill (`tok/s`):** Total prompt tokens across active streams divided by
  the prefill wall time from first admission to last first-token timestamp
  (`tools/bench_guard.py: prefill_tok_s`).
- **Generation (`TG union`, `tok/s`):** At `W=1`, `output_tokens - 1` generated
  tokens divided by decode wall time (`[first_token, last_token]`). At `W=4`,
  `sum(output_tokens - 1)` across all four streams divided by the strict union
  of per-stream `[first_token, last_token]` decode intervals with idle gaps
  excluded (`tools/bench_guard.py: decode_union_seconds`,
  `decode_union_tok_s`). The first token of each stream comes from its prefill
  and does not count. On continuous-batching runtimes that release an earlier
  stream into decode while sibling prefill still runs, `TG union` spans one
  decoding lane alongside much heavier concurrent prefill compute, which
  lowers `TG union` relative to right-aligned CLI cohorts even when steady
  per-step decode rate is high, in exchange for earlier first-lane TTFT on
  heterogeneous prompts (the TTFT versus TPOT scheduling tradeoff).
- **Steady Decode (`tg_active`, `tok/s`)** divides all tokens after each stream's
  first token in the same run by the wall time of the native decode steps that
  produced them. Count overlapping batch time once and exclude prefill, convergence
  waits and warm-up. Compute one rate across all streams from these totals
  (`timed_native_tg_active`, or `tg_active_tok_s` on continuous-batch servers).
- **Batch Wall Time (`E2E`, `s`) and TTFT (`Min / Max`, `s`):** Elapsed time
  from batch admission to final token completion (`E2E`) and time to first
  token of the earliest (`TTFT Min`) and latest (`TTFT Max`) stream. Where
  upstream continuous-batch receipts only recorded aggregate prefill throughput
  (`total_in / ttft_max`) without per-stream timestamps, `TTFT Max` is shown
  and unrecorded `TTFT Min` / `E2E` cells are left blank (`n/a` / `null`).
- **Warm-up isolation:** A request with `"warmup": true` stays out of the
  `timed_*` summary fields. A decode call that carries at least one other
  request counts once at its full wall time in `timed_decode_ticks_by_width` and
  `timed_decode_seconds_by_width`. `timed_native_tg_active` divides the tokens
  those other requests committed by that time, and it equals `native_tg_active`
  without warm-up requests. The `decode_seconds_by_width` of a request row is
  that request's even share of each call, which is a cost split and not a rate
  denominator. `0.0.9` introduced `"warmup": true` (`timed_native_tg_active`,
  used in the `0.0.9` and `0.0.10` `DeepSeek-V4.1-Flash` tables in the
  [benchmark history](benchmark-history.md)), while
  earlier pre-`0.0.12` CLI `native_tg_active` measurements without warm-up
  isolation are omitted from steady `tg_active` summaries (`n/a` / `null`).
  Later Vesperforge measurements use `timed_native_tg_active`.
- **Peak memory (`GiB`):** Maximum process `phys_footprint` (`task_vm_info`)
  observed over the full lifetime of the run, in binary gibibytes (`1024^3`).
- **Memory safety abort (`>218 GiB`):** On the 256 GiB Mac Studio, a benchmark
  cell is halted when process physical footprint crosses `218 GiB`
  (`tools/bench_guard.py: M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB`) or host swap grows
  above `0.0 MiB` (`MAX_SWAP_DELTA_MIB`) to protect the host from swap collapse.
  `tools/bench_guard.py: run_guarded` runs one cell under both limits, watches
  its process group until every member exits and stops the group at the first
  violation. Members that outlive the leader by more than `WATCH_ORPHAN_GRACE_S`
  count as a violation. A sample in which a live member cannot be read also
  counts as a violation, because a partial sum would understate the peak. A
  member that exits before its read drops out of the sample.

## Per-machine TTFT and E2E tables

The tables below mirror language-model measurements from `benchmarks/results/` across all three
reference hosts, stream widths (`W=1` and `W=4`), context depths and runtimes. For series with new
external receipts, rows show the version where known. See the
[benchmark site](https://vesperforge.dev/#benchmarks) for the version at each measured Vesperforge
curve point and the collapsed **Historical runtime versions and settings** below for imported
baselines. Each cell's `engineVersion` in [`benchmarks/results/`](../benchmarks/results/) gives the
recorded version when known.

- In completed historical runs, missing `TTFT min (s)` and `Batch E2E (s)` values reflect receipts
  with aggregate throughput and `TTFT max` but no per-stream first-token or completion timestamps.
  New external receipts report `Steady Decode (TG_active)` only with complete
  native decode-step timing that excludes warm-up. Historical imports retain
  upstream values. Missing step timings prevent independent recalculation of
  some of those values.
- Idle-host reruns use the latest competitor releases with lossless acceleration enabled.
  Each refreshed cell uses one run for its metrics or guard-stop evidence.

<!-- benchmarks:per-machine-ttft-e2e -->
### Apple M5 Ultra (256 GB)

#### Qwen4-35B-A3B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 0.8 | 0.8 | 1.3 | 229.5 | 226.1 | 36.0 |
| 8K | 1 | Vesperforge (GGUF) | 0.9 | 0.9 | 2.1 | 105.6 | 105.2 | 35.8 |
| 8K | 1 | oMLX | 0.9 | 0.9 | 1.6 | 181.8 | 181.8 | 36.2 |
| 8K | 1 | oMLX Lightning | 0.9 | 0.9 | 2.3 | 93.8 | 93.8 | 37.2 |
| 8K | 1 | inferd exact | 1.3 | 1.3 | 1.7 | n/a | 337.8 | 186.7 |
| 8K | 1 | llama.cpp (GGUF) | 3.1 | 3.1 | 4.4 | n/a | 97.9 | 21.3 |
| 32K | 1 | Vesperforge (SafeTensors) | 3.7 | 3.7 | 4.2 | 248.5 | 244.8 | 36.7 |
| 32K | 1 | oMLX | 3.4 | 3.4 | 4.1 | 170.1 | 170.1 | 37.1 |
| 64K | 1 | Vesperforge (SafeTensors) | 6.8 | 6.8 | 7.3 | 237.0 | 232.5 | 40.0 |
| 64K | 1 | oMLX | 6.8 | 6.8 | 7.6 | 161.2 | 161.2 | 38.2 |
| 128K | 1 | Vesperforge (SafeTensors) | 14.0 | 14.0 | 14.6 | 230.4 | 226.3 | 44.3 |
| 128K | 1 | Vesperforge (GGUF) | 15.1 | 15.1 | 16.4 | 100.6 | 99.0 | 45.1 |
| 128K | 1 | oMLX | 13.8 | 13.8 | 14.7 | 141.1 | 141.1 | 40.5 |
| 128K | 1 | oMLX Lightning | 14.4 | 14.4 | 15.7 | 98.5 | 98.5 | 41.7 |
| 128K | 1 | inferd exact | 22.8 | 22.8 | 23.6 | n/a | 159.4 | 186.7 |
| 128K | 1 | llama.cpp (GGUF) | 54.3 | 54.3 | 56.0 | n/a | 77.4 | 29.0 |
| 256K | 1 | Vesperforge (SafeTensors) | 28.6 | 28.6 | 29.3 | 183.0 | 179.3 | 47.0 |
| 256K | 1 | oMLX | 28.9 | 28.9 | 29.9 | 130.2 | 130.2 | 46.0 |
| 512K | 1 | Vesperforge (SafeTensors) | 61.6 | 61.6 | 62.3 | 201.5 | 195.4 | 53.3 |
| 512K | 1 | oMLX | 64.6 | 64.6 | 65.7 | 112.0 | 112.0 | 58.6 |
| 512K | 1 | oMLX Lightning | 68.0 | 68.0 | 69.7 | 75.7 | 75.7 | 55.4 |
| 1M | 1 | Vesperforge (SafeTensors) | 135.6 | 135.6 | 136.2 | 222.5 | 216.2 | 65.0 |
| 1M | 1 | Vesperforge (GGUF) | 159.4 | 159.4 | 160.8 | 92.5 | 90.8 | 63.6 |
| 1M | 1 | oMLX | 159.4 | 159.4 | 160.8 | 90.5 | 90.5 | 96.4 |
| 1M | 1 | oMLX Lightning | 169.2 | 169.2 | 171.3 | 61.3 | 61.3 | 84.0 |
| 1M | 1 | inferd exact | 471.0 | 471.0 | 472.1 | n/a | 114.6 | 187.2 |
| 1M | 1 | inferd fast | 469.6 | 469.6 | 470.7 | n/a | 114.8 | 181.7 |
| 1M | 1 | llama.cpp (GGUF) | 650.1 | 650.1 | 653.9 | n/a | 33.4 | 57.5 |
| 8K | 4 | Vesperforge (SafeTensors) | 4.2 | 4.2 | 5.4 | 426.2 | 420.5 | 41.0 |
| 8K | 4 | Vesperforge (GGUF) | 3.6 | 3.6 | 5.6 | 247.0 | 246.1 | 36.7 |
| 8K | 4 | oMLX | 3.4 | 7.7 | 9.0 | 216.9 | 90.5 | 36.5 |
| 8K | 4 | oMLX Lightning | 1.1 | 5.4 | 6.6 | 198.8 | 92.7 | 38.2 |
| 8K | 4 | inferd exact | 2.3 | 4.6 | 5.6 | n/a | 153.7 | 186.7 |
| 8K | 4 | llama.cpp (GGUF) | 5.4 | 12.5 | 14.5 | n/a | 55.6 | 23.8 |
| 32K | 4 | Vesperforge (SafeTensors) | 13.3 | 13.3 | 14.5 | 428.7 | 421.6 | 43.3 |
| 32K | 4 | oMLX | 11.2 | 14.5 | 15.8 | 226.6 | 108.6 | 41.7 |
| 64K | 4 | Vesperforge (SafeTensors) | 26.8 | 26.8 | 28.0 | 419.9 | 414.2 | 47.3 |
| 64K | 4 | oMLX | 24.6 | 28.4 | 29.9 | 204.3 | 96.4 | 46.8 |
| 128K | 4 | Vesperforge (SafeTensors) | 56.1 | 56.1 | 57.3 | 408.5 | 403.1 | 53.0 |
| 128K | 4 | Vesperforge (GGUF) | 60.6 | 60.6 | 62.9 | 230.1 | 225.7 | 53.1 |
| 128K | 4 | oMLX | 52.6 | 56.9 | 59.0 | 154.1 | 79.8 | 55.9 |
| 128K | 4 | oMLX Lightning | 54.8 | 60.1 | 63.2 | 105.3 | 60.6 | 56.1 |
| 128K | 4 | inferd exact | 24.2 | 102.2 | 103.3 | n/a | 6.4 | 186.9 |
| 128K | 4 | llama.cpp (GGUF) | 57.4 | 231.0 | 233.5 | n/a | 2.9 | 44.1 |
| 256K | 4 | Vesperforge (SafeTensors) | 117.8 | 117.8 | 119.1 | 415.4 | 409.2 | 64.6 |
| 256K | 4 | oMLX | 113.3 | 118.8 | 121.7 | 110.8 | 60.5 | 74.3 |
| 512K | 4 | Vesperforge (SafeTensors) | 249.4 | 249.4 | 250.8 | 367.7 | 362.7 | 87.3 |
| 512K | 4 | oMLX | 256.2 | 264.4 | 268.8 | 73.8 | 40.2 | 118.1 |
| 512K | 4 | oMLX Lightning | 269.0 | 279.6 | 286.8 | 49.4 | 28.6 | 118.2 |
| 1M | 4 | Vesperforge (SafeTensors) | 545.9 | 545.9 | 547.5 | 336.6 | 332.1 | 132.6 |
| 1M | 4 | Vesperforge (GGUF) | 679.7 | 679.7 | 682.3 | 198.9 | 196.3 | 125.3 |
| 1M | 4 | oMLX | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |
| 1M | 4 | oMLX Lightning | 672.0 | 688.5 | 715.0 | 16.9 | 11.8 | 183.7 |
| 1M | 4 | llama.cpp (GGUF) | n/a | n/a | n/a | stalled | stalled | 122.7 (0% GPU) |

#### Qwen3.8-Flash-Next

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 1.5 | 1.5 | 2.2 | 185.7 | 184.3 | 104.5 |
| 8K | 1 | oMLX | 1.7 | 1.7 | 2.7 | 117.6 | 117.6 | 103.1 |
| 8K | 1 | oMLX Lightning | 1.7 | 1.7 | 3.4 | 77.1 | 77.1 | 105.4 |
| 32K | 1 | Vesperforge | 6.4 | 6.4 | 7.2 | 150.4 | 148.8 | 109.6 |
| 32K | 1 | oMLX | 6.4 | 6.4 | 7.5 | 111.5 | 111.5 | 104.1 |
| 64K | 1 | Vesperforge | 12.2 | 12.2 | 13.2 | 128.2 | 126.2 | 111.0 |
| 64K | 1 | oMLX | 12.8 | 12.8 | 14.0 | 105.2 | 105.2 | 105.2 |
| 128K | 1 | Vesperforge | 25.6 | 25.6 | 26.5 | 135.5 | 134.2 | 113.2 |
| 128K | 1 | oMLX | 25.8 | 25.8 | 27.2 | 95.1 | 95.1 | 107.9 |
| 128K | 1 | oMLX Lightning | 26.7 | 26.7 | 28.1 | 87.2 | 87.2 | 110.4 |
| 256K | 1 | Vesperforge | 52.4 | 52.4 | 53.4 | 125.1 | 123.5 | 116.9 |
| 256K | 1 | oMLX | 53.3 | 53.3 | 54.7 | 88.7 | 88.7 | 113.8 |
| 512K | 1 | Vesperforge | 115.2 | 115.2 | 116.2 | 129.0 | 127.1 | 122.0 |
| 512K | 1 | oMLX | 115.2 | 115.2 | 116.8 | 77.8 | 77.8 | 127.6 |
| 1M | 1 | Vesperforge | 242.5 | 242.5 | 243.4 | 148.0 | 146.5 | 134.1 |
| 1M | 1 | oMLX | 252.5 | 252.5 | 254.5 | 65.6 | 65.6 | 163.5 |
| 1M | 1 | oMLX Lightning | 263.8 | 263.8 | 267.5 | 34.4 | 34.4 | 153.1 |
| 8K | 4 | Vesperforge | 7.4 | 7.4 | 9.8 | 217.7 | 216.3 | 110.4 |
| 8K | 4 | oMLX | 3.7 | 11.9 | 13.6 | 144.7 | 51.5 | 103.6 |
| 8K | 4 | oMLX Lightning | 2.1 | 11.3 | 13.3 | 109.0 | 45.3 | 105.4 |
| 32K | 4 | Vesperforge | 24.8 | 24.8 | 27.1 | 215.5 | 213.9 | 112.6 |
| 32K | 4 | oMLX | 20.9 | 27.2 | 29.2 | 138.9 | 61.2 | 108.7 |
| 64K | 4 | Vesperforge | 51.8 | 51.8 | 54.2 | 211.6 | 209.9 | 116.3 |
| 64K | 4 | oMLX | 46.3 | 53.1 | 55.3 | 128.1 | 56.7 | 112.5 |
| 128K | 4 | Vesperforge | 109.4 | 109.4 | 111.8 | 216.7 | 215.2 | 123.2 |
| 128K | 4 | oMLX | 98.7 | 106.3 | 109.2 | 102.4 | 48.1 | 124.9 |
| 128K | 4 | oMLX Lightning | 101.5 | 110.8 | 114.4 | 81.1 | 39.6 | 126.6 |
| 256K | 4 | Vesperforge | 223.9 | 223.9 | 226.3 | 211.4 | 209.7 | 136.5 |
| 256K | 4 | oMLX | 208.3 | 217.7 | 221.6 | 77.8 | 38.2 | 147.2 |
| 512K | 4 | Vesperforge | 497.2 | 497.2 | 500.2 | 176.6 | 171.7 | 161.6 |
| 512K | 4 | oMLX | 454.6 | 467.4 | 473.2 | 54.0 | 27.2 | 194.4 |
| 1M | 4 | Vesperforge | 1,041.2 | 1,041.2 | 1,044.2 | 178.4 | 169.6 | 210.2 |
| 1M | 4 | oMLX | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |
| 1M | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |

#### GLM-5.3-Flash

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 4.2 | 4.2 | 6.0 | 70.1 | 70.1 | 176.9 |
| 8K | 1 | oMLX | 3.4 | 3.4 | 5.6 | 60.0 | 60.0 | 180.2 |
| 32K | 1 | Vesperforge | 16.6 | 16.6 | 18.3 | 72.0 | 72.0 | 177.2 |
| 32K | 1 | oMLX | 15.8 | 15.8 | 17.9 | 59.1 | 59.1 | 180.2 |
| 64K | 1 | Vesperforge | 33.1 | 33.1 | 35.0 | 67.4 | 67.4 | 177.2 |
| 64K | 1 | oMLX | 33.0 | 33.0 | 35.2 | 57.9 | 57.9 | 180.2 |
| 128K | 1 | Vesperforge | 67.2 | 67.2 | 69.1 | 66.2 | 66.2 | 178.5 |
| 128K | 1 | oMLX | 65.4 | 65.4 | 67.6 | 55.9 | 55.9 | 180.2 |
| 200K | 1 | Vesperforge | 104.2 | 104.2 | 106.1 | 68.7 | 68.7 | 179.5 |
| 200K | 1 | oMLX | 102.1 | 102.1 | 104.4 | 55.2 | 55.2 | 180.1 |
| 8K | 4 | Vesperforge | 16.5 | 16.5 | 21.3 | 105.3 | 105.2 | 177.3 |
| 8K | 4 | oMLX | 9.8 | 19.3 | 22.5 | 88.2 | 40.3 | 180.2 |
| 32K | 4 | Vesperforge | 63.9 | 63.9 | 68.8 | 105.5 | 105.4 | 179.1 |
| 32K | 4 | oMLX | 57.5 | 70.7 | 73.7 | 87.6 | 31.3 | 180.2 |
| 64K | 4 | Vesperforge | 130.9 | 130.9 | 135.6 | 107.3 | 106.9 | 180.3 |
| 64K | 4 | oMLX | 125.7 | 130.6 | 134.6 | 89.9 | 57.4 | 182.8 |
| 128K | 4 | Vesperforge | 265.6 | 265.6 | 270.3 | 108.2 | 107.7 | 183.6 |
| 128K | 4 | oMLX | 255.8 | 266.7 | 270.5 | 73.7 | 34.6 | 187.1 |
| 200K | 4 | Vesperforge | 414.7 | 414.7 | 419.4 | 108.8 | 108.5 | 187.2 |
| 200K | 4 | oMLX | 373.9 | 390.0 | 395.3 | 65.6 | 23.7 | 193.1 |

#### DeepSeek-V4.1-Flash

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 4.5 | 4.5 | 6.5 | 64.4 | 64.3 | 206.8 |
| 32K | 1 | Vesperforge | 13.1 | 13.1 | 14.2 | 113.6 | 113.2 | 207.3 |
| 64K | 1 | Vesperforge | 22.7 | 22.7 | 24.4 | 74.0 | 73.9 | 207.3 |
| 128K | 1 | Vesperforge | 43.9 | 43.9 | 45.7 | 70.9 | 70.8 | 207.6 |
| 200K | 1 | Vesperforge | 66.7 | 66.7 | 67.5 | 146.9 | 144.2 | 207.6 |
| 8K | 4 | Vesperforge | 18.8 | 18.8 | 23.1 | 118.6 | 118.5 | 208.1 |
| 32K | 4 | Vesperforge | 50.0 | 50.0 | 53.2 | 158.5 | 158.3 | 208.7 |
| 64K | 4 | Vesperforge | 104.1 | 104.1 | 107.6 | 142.2 | 142.1 | 208.6 |
| 128K | 4 | Vesperforge | 200.2 | 200.2 | 204.3 | 121.9 | 121.8 | 208.9 |
| 200K | 4 | Vesperforge | 329.4 | 329.4 | 333.1 | 137.7 | 137.5 | 209.2 |

#### Ling-3.2-air

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 2.5 | 2.5 | 3.9 | 90.6 | 90.6 | 128.4 |
| 200K | 1 | Vesperforge | 93.5 | 93.5 | 95.2 | 71.3 | 71.3 | 128.5 |
| 1M | 1 | Vesperforge | 1,293.5 | 1,293.5 | 1,296.6 | 41.5 | 41.5 | 134.8 |
| 8K | 4 | Vesperforge | 9.4 | 9.4 | 12.7 | 152.4 | 152.2 | 128.3 |
| 200K | 4 | Vesperforge | 374.2 | 374.2 | 378.7 | 114.0 | 113.4 | 132.6 |
| 1M | 4 | Vesperforge | 5,176.6 | 5,176.6 | 5,187.1 | 48.8 | 48.3 | 161.1 |

#### Inkling-2-Mini

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 1.8 | 1.8 | 3.4 | 77.0 | 77.0 | 24.0 |
| 200K | 1 | Vesperforge | 65.6 | 65.6 | 68.9 | 38.9 | 38.9 | 29.8 |
| 1M | 1 | Vesperforge | 843.0 | 843.0 | 847.5 | 28.5 | 28.5 | 54.4 |
| 8K | 4 | Vesperforge | 6.6 | 6.6 | 10.4 | 132.0 | 131.7 | 25.9 |
| 200K | 4 | Vesperforge | 251.7 | 251.7 | 259.6 | 64.1 | 63.7 | 49.8 |

#### Qwen3.8-27B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 4.3 | 4.3 | 6.1 | 73.7 | 73.7 | 19.1 |
| 8K | 1 | oMLX | 4.3 | 4.3 | 7.2 | 45.0 | 45.0 | 20.2 |
| 32K | 1 | Vesperforge | 20.7 | 20.7 | 22.5 | 71.0 | 71.0 | 22.2 |
| 32K | 1 | oMLX | 21.9 | 21.9 | 25.0 | 40.9 | 40.9 | 21.7 |
| 64K | 1 | Vesperforge | 46.1 | 46.1 | 48.1 | 64.1 | 64.1 | 24.7 |
| 64K | 1 | oMLX | 50.0 | 50.0 | 53.4 | 37.4 | 37.4 | 23.6 |
| 128K | 1 | Vesperforge | 122.6 | 122.6 | 124.9 | 55.5 | 55.5 | 29.0 |
| 128K | 1 | oMLX | 130.0 | 130.0 | 134.0 | 32.1 | 32.1 | 27.8 |
| 200K | 1 | Vesperforge | 231.3 | 231.3 | 234.0 | 45.9 | 45.9 | 33.6 |
| 200K | 1 | oMLX | 232.5 | 232.5 | 237.3 | 26.6 | 26.6 | 34.0 |
| 200K | 1 | vllm-metal | 310.0 | 310.0 | 314.6 | 27.4 | 27.4 | 71.7 |
| 200K | 1 | SGLang-MLX | 245.7 | 245.7 | 250.1 | 29.4 | 29.4 | 58.1 |
| 8K | 4 | Vesperforge | 18.1 | 18.1 | 21.2 | 163.8 | 163.5 | 23.2 |
| 8K | 4 | oMLX | 15.9 | 22.1 | 26.1 | 86.3 | 49.8 | 23.5 |
| 32K | 4 | Vesperforge | 74.6 | 74.6 | 78.2 | 139.9 | 139.4 | 28.8 |
| 32K | 4 | oMLX | 83.1 | 92.8 | 97.4 | 68.5 | 35.6 | 32.1 |
| 64K | 4 | Vesperforge | 183.3 | 183.3 | 187.3 | 125.8 | 125.0 | 37.3 |
| 64K | 4 | oMLX | 196.4 | 207.5 | 213.1 | 56.7 | 30.5 | 42.6 |
| 128K | 4 | Vesperforge | 491.6 | 491.6 | 497.0 | 94.9 | 94.0 | 54.8 |
| 128K | 4 | oMLX | 510.4 | 522.7 | 531.4 | 41.4 | 24.2 | 69.7 |
| 200K | 4 | Vesperforge | 910.3 | 910.3 | 917.3 | 73.5 | 72.7 | 72.4 |
| 200K | 4 | oMLX | 931.2 | 1,015.3 | 1,028.8 | 21.9 | 5.2 | 105.6 |
| 200K | 4 | vllm-metal | 397.5 | 1,543.5 | 1,548.7 | 1.6 | 0.4 | 97.8 |
| 200K | 4 | SGLang-MLX | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |

### Apple M5 Max (64 GB)

#### Qwen4-35B-A3B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 2.9 | 2.9 | 3.7 | n/a | 148.3 | 22.7 |
| 8K | 1 | Vesperforge (GGUF) | 1.7 | 1.7 | 3.4 | n/a | 77.2 | 25.3 |
| 8K | 1 | oMLX | 1.3 | 1.3 | 3.1 | 72.7 | 72.7 | 36.2 |
| 8K | 1 | oMLX Lightning | 1.4 | 1.4 | 2.2 | 156.1 | 156.1 | 36.6 |
| 32K | 1 | Vesperforge (SafeTensors) | 10.8 | 10.8 | 11.7 | n/a | 150.3 | 23.7 |
| 32K | 1 | oMLX | 5.5 | 5.5 | 6.7 | 106.4 | 106.4 | 37.2 |
| 32K | 1 | oMLX Lightning | 5.7 | 5.7 | 6.5 | 149.4 | 149.4 | 37.9 |
| 128K | 1 | Vesperforge (SafeTensors) | 37.9 | 37.9 | 38.8 | n/a | 143.1 | 32.5 |
| 128K | 1 | Vesperforge (GGUF) | 30.0 | 30.0 | 31.8 | n/a | 69.5 | 34.0 |
| 128K | 1 | oMLX | 23.1 | 23.1 | 24.3 | 104.0 | 104.0 | 40.0 |
| 128K | 1 | oMLX Lightning | 24.2 | 24.2 | 25.3 | 116.7 | 116.7 | 40.8 |
| 256K | 1 | Vesperforge (SafeTensors) | 80.2 | 80.2 | 81.4 | n/a | 104.0 | 35.3 |
| 256K | 1 | oMLX | 50.8 | 50.8 | 52.1 | 96.7 | 96.7 | 45.3 |
| 256K | 1 | oMLX Lightning | 53.3 | 53.3 | 54.7 | 91.9 | 91.9 | 45.3 |
| 8K | 4 | Vesperforge (SafeTensors) | 9.8 | 9.8 | 11.8 | n/a | 246.1 | 25.3 |
| 8K | 4 | Vesperforge (GGUF) | 10.3 | 10.3 | 17.0 | n/a | 76.0 | 30.4 |
| 8K | 4 | oMLX | n/a | 6.2 | n/a | 163.8 | 80.4 | 36.2 |
| 8K | 4 | oMLX Lightning | n/a | 7.2 | n/a | 141.8 | 68.4 | 37.3 |
| 32K | 4 | Vesperforge (SafeTensors) | 36.8 | 36.8 | 38.9 | n/a | 241.9 | 27.8 |
| 32K | 4 | oMLX | n/a | 22.7 | n/a | 152.0 | 73.2 | 40.6 |
| 32K | 4 | oMLX Lightning | n/a | 24.3 | n/a | 124.8 | 61.5 | 42.1 |
| 128K | 4 | Vesperforge (SafeTensors) | 136.4 | 136.4 | 138.6 | n/a | 229.2 | 41.1 |
| 128K | 4 | Vesperforge (GGUF) | n/a | 116.7 | n/a | n/a | 105.1 | 41.8 |
| 128K | 4 | oMLX | n/a | 96.3 | n/a | 87.6 | 46.7 | 52.0 |
| 128K | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | n/a | >52 (aborted) |

#### Qwen3.8-27B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 7.2 | 7.2 | 11.1 | n/a | 32.7 | 16.1 |
| 8K | 1 | oMLX | 8.8 | 8.8 | 12.9 | 30.8 | 30.8 | 19.3 |
| 8K | 1 | inferd exact | 8.0 | 8.0 | 12.2 | n/a | 30.2 | 51.1 |
| 8K | 1 | inferd fast | 9.7 | 9.7 | 15.0 | n/a | 24.0 | 50.2 |
| 64K | 1 | Vesperforge | 77.3 | 77.3 | 82.1 | n/a | 26.7 | 19.6 |
| 64K | 1 | oMLX | 80.2 | 80.2 | 85.3 | 24.7 | 24.7 | 22.9 |
| 64K | 1 | inferd exact | 72.2 | 72.2 | 77.8 | n/a | 22.4 | 51.1 |
| 64K | 1 | inferd fast | 83.7 | 83.7 | 90.6 | n/a | 18.4 | 50.2 |
| 200K | 1 | Vesperforge | 414.6 | 414.6 | 421.6 | n/a | 18.1 | 28.2 |
| 200K | 1 | oMLX | 411.5 | 411.5 | 419.0 | 16.9 | 16.9 | 31.3 |
| 8K | 4 | Vesperforge | 37.3 | 37.3 | 42.7 | n/a | 94.6 | 18.8 |
| 8K | 4 | oMLX | n/a | 44.4 | n/a | 58.2 | 28.2 | 21.7 |
| 8K | 4 | inferd exact | n/a | 27.7 | n/a | n/a | 15.7 | 51.4 |
| 8K | 4 | inferd fast | n/a | 30.3 | n/a | n/a | 13.7 | 51.4 |
| 64K | 4 | Vesperforge | 385.6 | 385.6 | 398.3 | n/a | 40.1 | 32.8 |
| 64K | 4 | oMLX | n/a | 390.8 | n/a | 13.8 | 9.2 | 42.9 |
| 64K | 4 | inferd exact | n/a | 286.1 | n/a | n/a | 1.7 | 51.4 |
| 64K | 4 | inferd fast | n/a | n/a | n/a | n/a | n/a | 51.4 (aborted) |

### Apple M5 Pro (64 GB)

#### Qwen4-35B-A3B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 4.5 | 4.5 | 5.9 | 94.1 | 93.0 | 35.6 |
| 8K | 1 | Vesperforge (GGUF) | 4.0 | 4.0 | 6.3 | 54.8 | 54.6 | 35.7 |
| 8K | 1 | oMLX | 5.8 | 5.8 | 7.5 | 73.7 | 73.7 | 36.9 |
| 8K | 1 | oMLX Lightning | 4.7 | 4.7 | 6.5 | 68.1 | 68.1 | 37.8 |
| 8K | 1 | llama.cpp (GGUF) | 10.4 | 10.4 | 12.7 | n/a | 54.2 | 21.8 |
| 32K | 1 | Vesperforge (SafeTensors) | 14.2 | 14.2 | 15.6 | 91.5 | 88.0 | 37.3 |
| 32K | 1 | Vesperforge (GGUF) | 14.8 | 14.8 | 17.1 | 54.6 | 54.2 | 37.2 |
| 32K | 1 | oMLX | 16.8 | 16.8 | 18.6 | 70.7 | 70.7 | 37.9 |
| 32K | 1 | oMLX Lightning | 17.6 | 17.6 | 19.2 | 75.7 | 75.7 | 38.8 |
| 32K | 1 | llama.cpp (GGUF) | 38.2 | 38.2 | 40.7 | n/a | 52.4 | 24.6 |
| 128K | 1 | Vesperforge (SafeTensors) | 65.4 | 65.4 | 66.9 | 87.6 | 86.1 | 32.4 |
| 128K | 1 | Vesperforge (GGUF) | 63.6 | 63.6 | 66.0 | 53.4 | 52.7 | 38.7 |
| 128K | 1 | oMLX | 69.1 | 69.1 | 71.0 | 64.1 | 64.1 | 41.1 |
| 128K | 1 | oMLX Lightning | 72.2 | 72.2 | 74.0 | 68.9 | 68.9 | 42.2 |
| 128K | 1 | llama.cpp (GGUF) | 156.8 | 156.8 | 159.6 | n/a | 46.3 | 30.6 |
| 256K | 1 | Vesperforge (SafeTensors) | 147.4 | 147.4 | 148.9 | 82.9 | 80.9 | 38.4 |
| 256K | 1 | Vesperforge (GGUF) | 139.8 | 139.8 | 142.3 | 51.9 | 51.0 | 38.4 |
| 256K | 1 | oMLX | 158.2 | 158.2 | 160.6 | 54.3 | 54.3 | 47.6 |
| 256K | 1 | oMLX Lightning | 171.6 | 171.6 | 174.1 | 50.0 | 50.0 | 48.4 |
| 256K | 1 | llama.cpp (GGUF) | 367.4 | 367.4 | 370.7 | n/a | 39.1 | 36.7 |
| 8K | 4 | Vesperforge (SafeTensors) | 17.0 | 17.0 | 21.5 | 113.0 | 112.0 | 28.1 |
| 8K | 4 | Vesperforge (GGUF) | 15.7 | 15.7 | 20.1 | 118.1 | 116.2 | 29.3 |
| 8K | 4 | oMLX | 8.1 | 20.0 | 22.1 | 103.4 | 36.3 | 37.2 |
| 8K | 4 | oMLX Lightning | 7.7 | 21.9 | 24.0 | 96.3 | 31.2 | 39.9 |
| 8K | 4 | llama.cpp (GGUF) | 17.1 | 35.6 | 39.6 | n/a | 22.6 | 25.0 |
| 32K | 4 | Vesperforge (SafeTensors) | 64.1 | 64.1 | 68.8 | 109.1 | 107.9 | 31.6 |
| 32K | 4 | Vesperforge (GGUF) | 60.3 | 60.3 | 64.6 | 117.0 | 116.3 | 30.6 |
| 32K | 4 | oMLX | 55.9 | 67.7 | 70.2 | 93.6 | 35.5 | 42.2 |
| 32K | 4 | oMLX Lightning | 59.0 | 73.2 | 75.5 | 91.4 | 30.8 | 43.2 |
| 32K | 4 | llama.cpp (GGUF) | 44.8 | 146.4 | 150.4 | n/a | 4.8 | 31.1 |
| 128K | 4 | Vesperforge (SafeTensors) | 266.5 | 268.0 | 272.9 | 106.2 | 80.2 | 42.2 |
| 128K | 4 | Vesperforge (GGUF) | 262.2 | 263.7 | 268.4 | 110.4 | 81.4 | 42.7 |
| 128K | 4 | oMLX | n/a | n/a | n/a | n/a | n/a | >52 (aborted) |
| 128K | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | n/a | >52 (aborted) |
| 128K | 4 | llama.cpp (GGUF) | 184.7 | 721.6 | 725.2 | n/a | 0.9 | 43.7 |

#### Qwen3.8-27B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 21.9 | 21.9 | 29.2 | 17.3 | 17.3 | 17.1 |
| 8K | 1 | Vesperforge (GGUF) | 21.9 | 21.9 | 27.7 | 22.1 | 22.1 | 20.0 |
| 8K | 1 | oMLX | 24.3 | 24.3 | 31.9 | 16.9 | 16.9 | 19.2 |
| 8K | 1 | llama.cpp (GGUF) | 32.3 | 32.3 | 40.4 | n/a | 15.5 | 16.0 |
| 64K | 1 | Vesperforge (SafeTensors) | 193.0 | 193.0 | 202.1 | 13.9 | 13.9 | 20.5 |
| 64K | 1 | Vesperforge (GGUF) | 188.0 | 188.0 | 195.1 | 17.9 | 17.9 | 23.2 |
| 64K | 1 | oMLX | 198.5 | 198.5 | 207.8 | 13.6 | 13.6 | 22.6 |
| 64K | 1 | llama.cpp (GGUF) | 293.6 | 293.6 | 307.5 | n/a | 9.1 | 20.1 |
| 200K | 1 | Vesperforge (SafeTensors) | 1,098.5 | 1,098.5 | 1,113.1 | 8.7 | 8.7 | 29.7 |
| 200K | 1 | Vesperforge (GGUF) | 1,040.5 | 1,040.5 | 1,051.5 | 11.5 | 11.5 | 32.3 |
| 200K | 1 | oMLX | 1,057.7 | 1,057.7 | 1,072.4 | 8.5 | 8.5 | 32.2 |
| 8K | 4 | Vesperforge (SafeTensors) | 78.4 | 78.4 | 88.0 | 52.7 | 52.7 | 21.0 |
| 8K | 4 | Vesperforge (GGUF) | 77.6 | 77.6 | 98.8 | 24.0 | 24.0 | 24.3 |
| 8K | 4 | oMLX | 71.0 | 92.4 | 102.0 | 33.0 | 16.4 | 22.7 |
| 8K | 4 | llama.cpp (GGUF) | 45.9 | 110.0 | 124.4 | n/a | 6.5 | 19.2 |
| 64K | 4 | Vesperforge (SafeTensors) | 865.0 | 865.0 | 895.6 | 16.6 | 16.6 | 35.4 |
| 64K | 4 | Vesperforge (GGUF) | 838.1 | 838.1 | 865.8 | 18.3 | 18.3 | 40.1 |
| 64K | 4 | oMLX | 825.6 | 900.3 | 910.3 | 24.5 | 6.0 | 38.4 |

### Apple M6 (16 GB)

#### Qwen3.8-27B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 25.0 | 25.0 | 33.5 | 14.9 | 14.9 | 9.8 |
| 8K | 1 | oMLX `0.8.7` | 74.3 | 74.3 | 82.9 | n/a | 14.8 | 11.7 |
| 16K | 1 | Vesperforge (SafeTensors) | 54.7 | 54.7 | 63.8 | 14.0 | 14.0 | 10.2 |
| 16K | 1 | oMLX `0.8.7` | 164.5 | 164.5 | 173.7 | n/a | 13.8 | 12.1 |
<!-- /benchmarks:per-machine-ttft-e2e -->

<details>
<summary>Historical runtime versions and settings</summary>

The competitor versions and flags below describe the historical imported baselines.

| Runtime | Version / build | Key flags and configuration |
| --- | --- | --- |
| Vesperforge | Release binary | Default `--precision auto`, zero `VESPERFORGE_*` overrides, `--requests <file> --streams W` for text (`--quant-cache <dir>` for GGUF), `vesperforge-image --steps 50 --cfg 3 --shift 5 --seed 42` for MOSS-Image on `v0.0.55` |
| oMLX | `0.8.6rc1` (M5 Ultra `1M`, M5 Pro `Qwen4`), `0.8.5` (M5 Max, M5 Pro `Qwen27`, M5 Ultra `Qwen27` `8K` to `128K` and `GLM` `8K/32K/64K W=1` and `128K W=4`), `0.8.4` (M5 Ultra `200K` `GLM`/`Qwen27` and `GLM` `8K/32K/64K W=4` and `128K W=1`) | Default continuous-batching server engine (`mtp_enabled=False`, `--max-num-seqs 4`, `--paged-ssd-cache-dir` disabled / fresh server per cell) |
| oMLX Lightning | `0.8.6rc1` (M5 Ultra, M5 Pro), `0.8.5` (M5 Max) | Same oMLX server with `mtp_enabled=True` |
| inferd exact | `0.7.3` (M5 Ultra), `0.7.0` (M5 Max) | `INFERD_PRESET=exact` (`BF16` KV), `MTP=1`, `--agents 4 --context 1048576 --spill off`, fresh server per cell (256 GB host) |
| inferd fast | `0.7.3` (M5 Ultra), `0.7.0` (M5 Max) | `INFERD_PRESET=fast` (`8-bit` KV), `MTP=1`, `--agents 4 --context 1048576 --spill off`, fresh server per cell (256 GB host) |
| llama.cpp | `b13132` (M5 Ultra, M5 Pro), `b13019` (`1M W=4` stall) | `llama-server -ngl 99 -fa on -kvu -np W --cache-ram 0 --no-context-shift` (unified KV buffer `-kvu` on `b13132`) |
| vllm-metal | `0.34.0` | Default Apple silicon Metal HTTP server with 4-bit SafeTensors weights |
| SGLang-MLX | Upstream MLX build | Default MLX HTTP server with 4-bit SafeTensors weights |
| mflux | `0.24.0` | Unscaled `BF16` with `--uncond-skip-layers` empty on MOSS-Image (all 84 layers), `8-bit` and `BF16` on Krea 2 and Anima |
| stable-diffusion.cpp | `baf0da07+` (`-DSD_METAL=ON`) | `--attn-type flash --vae-on-cpu` on Anima and Krea 2 (`--attn-type flash` on M5 Pro Krea 2) |
| ComfyUI / Diffusers MPS | ComfyUI / Diffusers `0.43.0` | Default `BF16` image pipelines |

</details>

## MOSS-Image scaling (Apple M5 Ultra and Apple M5 Pro)

Single-image 50-step Euler scaling (`CFG 3`, all 84 layers per step, `0.0 MiB` host swap delta across every measured resolution) using native `BF16` block projections with an `FP32` residual trunk, staged unloading and direct Diffusers compact VAE loading (`VAE/flux2-vae.safetensors`, `VAE/flux2-vae_small.safetensors` or `vae/diffusion_pytorch_model.safetensors`).

Time and memory deltas compare Vesperforge with mflux. The [README image tables](../README.md#image-generation-m5-ultra-m5-max-and-m5-pro) cover all image models and hosts.

<!-- benchmarks:moss-image-scaling -->
### Apple M5 Ultra (256 GB)

| Resolution | Vesperforge (s/image) | Vesperforge (GiB) | `mflux 0.24.0` (`BF16`) (s/image) | `mflux 0.24.0` (`BF16`) (GiB) | Time delta | Memory delta |
| --- | --: | --: | --: | --: | --: | --: |
| 512×512 | 17.2 | 16.0 | 19.1 | 25.3 | -9.9% | -36.8% |
| 768×768 | 31.6 | 16.0 | 36.2 | 25.3 | -12.7% | -36.8% |
| 1024×1024 | 58.4 | 16.0 | 64.8 | 25.6 | -9.9% | -37.5% |
| 1536×1536 | 156.3 | 31.6 | 177.8 | 40.2 | -12.1% | -21.4% |
| 2048×2048 | 357.3 | 43.9 | 385.7 | 66.0 | -7.4% | -33.5% |

Four-image queue baseline (W=4).

| Resolution | Vesperforge (s/image) | Vesperforge (GiB) | ComfyUI (s/image) | ComfyUI (GiB) |
| --- | --: | --: | --: | --: |
| 1024×1024 | 57.5 | 20.6 | 90.2 | 34.8 |

### Apple M5 Pro (64 GB)

| Resolution | Vesperforge (s/image) | Vesperforge (GiB) | `mflux 0.24.0` (`BF16`) (s/image) | `mflux 0.24.0` (`BF16`) (GiB) | Time delta | Memory delta |
| --- | --: | --: | --: | --: | --: | --: |
| 512×512 | 51.4 | 15.9 | 58.6 | 25.2 | -12.3% | -36.9% |
| 768×768 | 120.3 | 15.8 | 134.7 | 25.2 | -10.7% | -37.3% |
| 1024×1024 | 230.6 | 15.9 | 255.5 | 25.4 | -9.7% | -37.4% |
| 1536×1536 | 656.6 | 23.3 | 735.2 | 40.1 | -10.7% | -41.9% |

The single-image wall cap at 2048×2048 was 1,200 s.
<!-- /benchmarks:moss-image-scaling -->

Both runtimes exceeded the wall cap in the M5 Pro sweep, which used the official
Diffusers compact VAE (249 MB). Against
`--precision exact`, the quality checks across two prompts measured 42.06 to
42.95 dB PSNR and 0.9940 to 0.9984 SSIM at 512×512, and 31.78 to 40.05 dB PSNR
and 0.9830 to 0.9971 SSIM at 1024×1024. The seed 42 prompt below measured
42.95 dB and 40.05 dB at those sizes.

## Refresh published benchmarks

The site build reads `benchmarks/catalog.json` and `benchmarks/results/<machine>/<model>.json`.
The catalog defines the hardware, public checkpoint labels, model IDs, series and eligible cells.
Ingest updates the result JSON. With `--sync-docs` it also updates the generated blocks in
`README.md` and this guide. Commit the result JSON, generated Markdown and any refreshed link preview.
Receipts contain public IDs, metrics and evidence such as release and binary hashes, measurement time and
guard results. Transfer the receipt JSON for ingest. Keep weights, fixtures, raw logs, release and quantization
caches, and generated sample images out of Git. Use public checkpoint labels and keep private paths,
hostnames, credentials and prompts out of receipts and published data.

From the repository root on a supported, idle Mac, set `release` to the official tag to measure.
The examples assume you verified the local weights came from `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`
and prepared fixtures alongside the checkout. Omit `--cells` to run the whole curve. Use
`run --dry-run` with the same arguments to list the selected cells.

After you verify the Hugging Face source of the local weights, pass `--checkpoint` with
the exact `owner/repo` entry approved for the selected panel and series in `publicCheckpoints`.
The benchmark site shows the recorded repository for successful points that have one.
Quote combined entries with names separated by ` + `. The runner checks the catalog and records
the declared source in the receipt. Omit the flag if the source is unconfirmed. Repeat the value
when resuming a receipt that records it.
When the CLI writes successful Vesperforge results without a repository label, it reminds you to
pass `--checkpoint` to `tools/bench run` after verifying the source.

```sh
release=v0.0.35
tools/bench preflight
tools/bench run --release "$release" --model qwen4 \
  --checkpoint mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --model-path ../weights/qwen4 --fixtures-dir ../fixtures/qwen4 \
  --out ../qwen4-receipt.json --ingest-repo . --sync-docs
```

On a measurement Mac without Xcode Command Line Tools or Node, use `uv` with Python 3.12
or an installed Python 3.11 or newer. The official archive supplies the runtime and Metal library.
Run the same command through `--out`.

```sh
release=v0.0.35
tools/bench preflight
tools/bench run --release "$release" --model qwen4 \
  --checkpoint mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --model-path ../weights/qwen4 --fixtures-dir ../fixtures/qwen4 \
  --out ../qwen4-receipt.json
```

Copy `qwen4-receipt.json` alongside the checkout with Node and ingest it there.

```sh
tools/bench ingest ../qwen4-receipt.json --sync-docs
```

Use `tools/bench fetch-release --release "$release"` to download and verify the archive once.
Pass its printed `cache_dir` as `run --release-cache <dir>`. To run offline, copy that directory to
the measurement Mac first. The runner rechecks the archive and checksum and unpacks into its own
working directory. Pass `--expected-tar-sha256` to pin a known archive digest.

### Fixtures and measurement

- For text, put exactly `W` measured JSONL rows in `<stop>/w<W>.jsonl` inside the fixture directory
  (for example, `8K/w4.jsonl`). If that file is absent, the runner reads the first `W` measured rows
  from `<stop>.jsonl`. Each row supplies one distinct `prompt` or `prompt_ids`. The runner skips
  rows marked `warmup: true` and adds its own warm-ups. For multi-turn inputs, cut prompts at natural
  turn boundaries near the target. Use actual input token counts for throughput.
- Official text runs use `--precision auto`, ignore EOS and require exactly 128 output tokens per measured
  request. Timings exclude warm-up and use the [metric definitions](#metric-definitions) above.
  For `--series vf_gguf`, pass a GGUF file or a directory containing one. The runner warms up conversion
  before measuring.
- For each successful text cell, the receipt puts `inputTokens` and `outputTokens` beside `metrics`.
  Each array holds one positive integer per stream in submission order, taken from the CLI's actual counts.
  Use fixture targets to prepare requests and CLI counts to record them. Ingest stores the arrays in
  `measured` provenance, which the site projection omits. History marked `legacy_imported` keeps its
  original evidence. Image and stopped cells omit token counts.
- The catalog's top-level `promptTokenRanges` gives an inclusive `[min, max]` per text stop.
  A panel can set `fixedInputTokens` to require an exact count at selected stops for `vf`.
  GGUF retokenizes the input and uses the shared ranges. These rules catch requests in the wrong stop.
  The checkpoint defines the engine's context limit, and distinct prompts can meet the same count rule.
- For images, put the prompt in `prompt.txt`, pass the model ID and weights, and select resolutions with
  `--cells` (for example, `--model moss --cells 1:1024x1024`). The image adapter sets seed 42 and the
  model's schedule. It records seconds per image and peak physical memory, then removes each sample image.
- Use `--cells 4:1024x1024` only for the MOSS-Image four-image queue on M5 Ultra.
  One process renders images serially with seeds 42 through 45 and reuses the loaded weights.
  Use the same top-level CLI `seconds` field as in the single-image run. Divide the queue total,
  including the first image, by four for seconds per image. Record peak physical memory for the
  whole queue. The Vesperforge `v0.0.35` queue measurement uses the `BF16` transformer and
  text encoder from `Comfy-Org/MOSS-Image` and the tokenizer and compact Diffusers VAE
  from `OpenMOSS-Team/MOSS-Image-SFT`.
- Runs use the official release with a clean engine environment. The guard requires zero host swap growth
  and peak physical memory within the catalog limit. Preflight checks host load and competing processes.
  During measurement, the runner pauses and restores an idle oMLX launch agent it can identify. A
  single standalone listener may stay online if it has no active or queued requests, models loaded
  or loading, or model memory in use. The runner checks it before and after each cell using read-only
  health and status requests. A listener change, restart or request activity stops the run before the
  cell is saved. Use `--omlx-url` with a loopback health URL to select the endpoint if needed.

### Resume and publish

The runner saves each successful cell to the receipt. After an interruption or guard failure, pass the same
inputs and `--out` to skip saved cells. Use a fresh output for changed inputs. `--overwrite` reruns the
selected cells and replaces the receipt when the first cell succeeds. Ingest can take a receipt with a subset of cells.
For a failed same-machine run, `--allow-partial-ingest` opts in to importing cells already saved.

To refresh an existing competitor text cell, use `tools/bench ingest <receipt.json> --sync-docs`
with an `externalText` receipt. Record the engine version, the panel and series' approved checkpoint,
clock, measurement time, `wallNs` and `peakBytes` from one run. Include `artifactSha256`,
`modelSha256`, `fixtureSha256` and `configSha256`.

For a successful run, set `benchGuardOk` to `true` and `swapDeltaMib` to `0`. Record each lane's
admission, first and last token times in nanoseconds from the earliest admission. Admit every lane
before any produces a token. Each lane must report a prompt count in the catalog range, 128 output
tokens and zero cached tokens.

Use `clock: "engine"` for engine-side times. Use `clock: "sse"` for client-side times, marking token
arrival when the client receives a complete event carrying generated tokens. This includes transport
time. For SSE, discard a run if any lane's first token-bearing event contains multiple generated
tokens. Ingest derives TTFT, E2E and throughput from the lane evidence.

Successful engine-clock receipts may include `evidence.activeDecodeNs`. This must be a positive
integer no greater than the union of the lanes' first-to-last token intervals. Ingest computes
`tg_active` as `127 * W` divided by active decode time in seconds. Without native timing evidence,
`tg_active` stays `null`.

For a guard stop, keep the same receipt kind, identity and run evidence. Set `benchGuardOk` to
`false` and record the observed `swapDeltaMib`. Peak footprint must exceed the host's memory cap
or swap growth must be positive. Omit `lanes` and `activeDecodeNs`. If both limits are exceeded,
ingest records `swap_guard`. Guard stops show peak footprint and leave timing and throughput blank.

To add or refresh a competitor image cell, use `tools/bench ingest <receipt.json> --sync-docs`
with an `externalImage` receipt. Record the engine version, the panel and series' approved checkpoint,
`streams: 1`, the resolution stop, measurement time, `wallNs`, `peakBytes`, `artifactSha256`,
`modelSha256` and `configSha256`. For a successful run, set `benchGuardOk` to `true`, `swapDeltaMib`
to `0` and record `generationNs` no greater than `wallNs`. For a guard stop, set `benchGuardOk` to
`false`, omit `generationNs` and record the peak footprint or positive swap growth.

Ingest skips identical evidence and rejects older releases or conflicting measurements for the same release.
Review the stored cell before replacing it. For an intentional single-cell replacement use
`ingest --expected-prev <cellDigest>`. Use `--force` only for an intentional downgrade or conflict override.
An invalid batch fails before any result is written. If ingest fails after measurement, keep the receipt and
retry ingest. If generated Markdown falls out of sync, run `tools/bench sync-docs`.

After ingest, regenerate the link preview with Chrome available and check the site from the same checkout.

```sh
(cd site && npm ci && npm run og && npm run build && npm test && npm run check)
tools/bench verify --release "$release" --machine m5-ultra --model qwen4 --series vf
tools/bench status --release "$release" --machine m5-ultra --model qwen4 --series vf
```

Use the IDs for the run you are checking. Both commands validate all result files, generated Markdown and
the OG PNG stamp before reporting release gaps for the selected scope. `status` exits nonzero if an eligible
cell is missing or uses a different release. `verify` reports gaps and exits nonzero if validation fails.
After the gap count, `status` also lists successful points from the requested release on stderr when
their series has approved public checkpoint candidates and their cells have no recorded repository.
Omit the scope flags to report the whole matrix. Add `--online` to check recorded versions against published tags.
After deployment, verify the refreshed values and version in the matching machine and model panel on
[vesperforge.dev](https://vesperforge.dev/) and check the live link preview if its figures changed.

## Reproduction commands

To ingest and verify an existing receipt directly with Node, use these commands from the repository root.

```sh
node benchmarks/ingest.mjs ../qwen4-receipt.json --sync-docs
node benchmarks/verify.mjs
```

The examples below run individual binaries. Build them from source or install via Homebrew.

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

The final JSONL summary object (`crates/vf-cli/src/batch.rs`) reports `completed`, `failed`,
`decode_steps`, `decode_seconds` / `tg_active_seconds`, `native_tg_active`,
`timed_decode_steps`, `timed_native_tg_active`, `wall_seconds`,
`physical_peak_bytes`, `mlx_peak_bytes`, `swap_increase_bytes` and sentinel
counters, while per-request JSONL records emit `input_tokens`, `output_tokens`,
`first_token_s` and `last_token_s` from which `tools/bench_guard.py` derives
`prefill_tok_s` and `decode_union_tok_s` (`sum(output_tokens - 1)` over the
strict interval union).

### Diffusion image generation (`MOSS-Image`)

Single image (`1024x1024`, 50 steps):

```sh
./target/release/vesperforge image \
  --model /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output image_01.png
```

Four-image hot-weight queue (`--queue jobs.json`):

```sh
./target/release/vesperforge image \
  --model /path/to/MOSS-Image \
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

### Kernel probe

`vesperforge probe` times the memory system, stock MLX operators and the
engine's kernels with synthetic inputs and no model. Use it to compare a kernel
change across releases or one release across Macs. It does not produce the
published model numbers. See [`probe.md`](probe.md).

## Multi-context scaling policy

Fast-prefill models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`) are measured
across all common context sizes (`8K`, `32K`, `64K`, `128K`, `256K`, `512K`,
`1M`) at both `W=1` and `W=4`. Slower
prefill models (`GLM-5.3-Flash`, `DeepSeek-V4.1-Flash` and `Qwen3.8-27B`) are
measured across `8K`, `32K`, `64K`, `128K` and `200K` at both `W=1` and `W=4`.
The prompt rules above describe each sweep's prompt source and cuts.
Receipts record exact input token counts. Every curve is available at
[`vesperforge.dev`](https://vesperforge.dev/).

See [benchmark history](benchmark-history.md) for earlier release experiments
and runtime comparisons.

## Third-party attribution

Vesperforge links unmodified Apple MLX (`0.32.5`, MIT) and adapts select Metal
kernels from oMLX (Apache-2.0) under `native/vendor/`. See
[`THIRD_PARTY.md`](../THIRD_PARTY.md) for exact commit hashes, file lists and
licenses.
