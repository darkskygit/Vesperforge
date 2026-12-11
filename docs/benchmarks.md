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
- **Entry reference host:** Apple Mac mini, Apple M5 Pro, 64 GiB unified memory,
  macOS 27.2.

Every published Vesperforge cell verifies zero host swap increase (`<= 0.0 MiB`
delta in `vm.swapusage` before and after each cell). No Vesperforge run is
accepted if host swap increases. On the 64 GiB M5 Max host, every Vesperforge
cell recorded zero host swap increase (`<= 0.0 MiB` delta, including `-16.0 MiB`
swap reclaimed in `Qwen3.8-27B 200K W=1`), while the baseline `oMLX 0.8.5`
default `8K W=1` cell recorded `+0.50 MiB` host swap delta.

## Precision and fairness rules

1. **Same checkpoint and greedy decoding:** Every compared runtime loads the
   exact same weights where the format is shared, with greedy decoding
   (`temperature = 0`, `top_p = 1`). When a runtime only accepts a different
   weight or KV format (such as `GGUF` or quantized KV caches), that difference
   is disclosed next to the table.
2. **Default flags only:** Published Vesperforge rows run release binaries with
   default `--precision auto` and no `VESPERFORGE_*` environment overrides.
3. **`AUTO_CERTIFIED` and approved `--precision auto` exceptions:** In
   `src/precision.rs`, `AUTO_CERTIFIED` enables `C_VERIFY_NAX_QMV` for two to
   four greedy streams on `Qwen3.8-27B` or `Qwen4-35B-A3B` and enables
   `C_VERIFY_NAX_SDPA` for one to four greedy streams on `Qwen3.8-27B`
   (combining `C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA` at `W = 2..4`) at every
   context length on NAX GPUs. Both keep `2W` MTP verification active. Under
   `--precision auto`, concurrent streams (`W > 1`) also share ragged cohort
   prefill tails while keeping batched decode row-exact outside these
   certified routes. Sampled or constrained streams, external `--draft-model`
   at `W = 1`, `Qwen4-35B-A3B` at `W = 1` and GPUs without NAX use
   `Plan::EXACT` on these models. Flash-Next keeps exact decode by
   default and uses `C_VERIFY_NAX_QMV` only as an explicit candidate. Exact
   width-invariance across `W=1` and `W > 1` is only guaranteed under
   `--precision exact`. Every other model, context length and batch width runs
   bit-exact (`0 ULP`) fused kernels under `--precision auto`, with six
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
   keep bit-exact `FP32`/reference paths), `C_VERIFY_NAX_QMV` affine NAX
   decode projections on `Qwen3.8-27B` and `Qwen4-35B-A3B` verify against the
   `FP32` reference within tolerance for two to four greedy streams on NAX
   GPUs, and `C_VERIFY_NAX_SDPA` Metal 4 NAX 4-SG Split-D `BF16` decode SDPA
   on `Qwen3.8-27B` verifies against the `FP32` reference within tolerance for
   one to four greedy streams on NAX GPUs.
4. **Real multi-turn sessions:** Text prompts come from long multi-turn
   engineering sessions: (1) `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`,
   `Qwen3.8-27B`, M5 Pro `Qwen4-35B-A3B` and M5 Max `Qwen4-35B-A3B` GGUF cut at
   natural conversation turn boundaries (`~8K` to `1M` tokens), (2) M5 Ultra
   and M5 Max SafeTensors `Qwen4-35B-A3B` (`8192` through `524288`, plus
   `1,040,000` at `1M`) and `Qwen3.8-Flash-Next` (`8192` through `524288`, plus
   `998,000` at `1M`) slice transcripts to fixed target token lengths, and (3)
   re-tokenized and `target - 256` capped (`7,936`, `199,744`, `999,744`) sets
   are used by `Ling-3.2-air` (upper-bound truncation of longer transcripts
   without repetition) and `Inkling-2-Mini` (all `8K`, `200K` and `1M` stops
   concatenate shorter transcripts as `ids + ids` before truncating to
   `target - 256`). Each stream in a `W=4` run receives a distinct session so
   prefix caching cannot collapse the four prompts into one.
5. **oMLX baseline configuration:** The main `oMLX` (`0.8.6rc1` on M5 Ultra `1M`
   and M5 Pro `Qwen4-35B-A3B`, `0.8.5` on M5 Max, M5 Pro `Qwen3.8-27B`, M5 Ultra
   `Qwen3.8-27B` `8K` to `128K` and M5 Ultra `GLM-5.3-Flash` `8K/32K/64K W=1`
   and `128K W=4`, and `0.8.4` on M5 Ultra `200K` `GLM-5.3-Flash` and
   `Qwen3.8-27B` plus `GLM-5.3-Flash` `8K/32K/64K W=4` and `128K W=1`) columns
   run oMLX with its default server settings (Lightning MTP disabled). Notes
   below record the separate comparison with oMLX Lightning MTP enabled.

## Metric definitions

- **Harness scope (Offline CLI Microbench):** Primary scaling curves and
  headline text tables below measure **Offline CLI Microbench** runs via
  `vesperforge --streams W`, which closes over bounded `sibling_converge`
  alignment (`docs/runtime.md`). Multi-turn continuous-batch HTTP serving via
  `vesperforge-serve` (no sibling hold window) is documented in the `0.0.4`
  daemon batching section below rather than a separate head-to-head serving
  table. Competitor HTTP servers (`oMLX`, `inferd`, `llama-server`,
  `vllm-metal 0.34.0`, `SGLang-MLX`) and image pipelines (`mflux`,
  `stable-diffusion.cpp`, `ComfyUI`, `Diffusers MPS`) use the exact versions
  and configurations listed in the "Exact runtime commands and flags" table
  below on the same checkpoints, prompts and greedy or fixed-seed settings.
- **Prefill (`tok/s`):** Total prompt tokens across active streams divided by
  the prefill wall time from first admission to last first-token timestamp
  (`tools/bench_guard.py: prefill_tok_s`).
- **Generation (`TG union`, `tok/s`):** At `W=1`, `output_tokens - 1` generated
  tokens divided by decode wall time (`[first_token, last_token]`). At `W=4`,
  `sum(output_tokens - 1)` across all four streams divided by the strict union
  of per-stream `[first_token, last_token]` decode intervals with idle gaps
  excluded (`tools/bench_guard.py: decode_union_seconds`,
  `decode_union_tok_s`). The first token of each stream comes from its prefill
  and does not count. On continuous-batch HTTP servers that release an earlier
  stream into decode while sibling prefill still runs, `TG union` spans one
  decoding lane alongside much heavier concurrent prefill compute, which
  lowers `TG union` relative to right-aligned CLI cohorts even when steady
  per-step decode rate is high, in exchange for earlier first-lane TTFT on
  heterogeneous prompts (the TTFT versus TPOT scheduling tradeoff).
- **Steady Decode (`tg_active`, `tok/s`):** Sum of generated tokens (`out - 1`)
  divided by GPU decode-step time while decode steps are executing
  (`timed_native_tg_active`, or `tg_active_tok_s` on continuous-batch servers),
  excluding prefill and convergence waits (`TG union <= tg_active`).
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
  used in the `0.0.9` and `0.0.10` `DeepSeek-V4.1-Flash` tables below), while
  earlier pre-`0.0.12` CLI `native_tg_active` measurements without warm-up
  isolation are omitted from steady `tg_active` summaries (`n/a` / `null`).
  Later measurements use `timed_native_tg_active`.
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

The tables below mirror every language-model measurement in `site/src/data/benchmarks.js` across all three reference hosts, stream widths (`W=1` and `W=4`), context depths and runtimes.

- Missing `n/a` values in `TTFT min (s)` and `Batch E2E (s)` come from historical `W=4` competitor runs and a small set of earlier receipts that logged aggregate throughput and `TTFT max` without per-stream first-token or completion timestamps. Missing `Steady Decode (TG_active)` cells mark pre-`0.0.12` receipts without warm-up-isolated active-step counters or external runtimes that do not report active-step decode separately.
- Future idle-host reruns refresh every field together in one same-run pass (`PP`, `TG`, `Peak Memory`, `TTFT min/max` and `Batch E2E`) with all lossless acceleration flags enabled on the latest competitor releases, and never splice metrics across separate runs.

### Apple M5 Ultra (256 GB)

#### Qwen4-35B-A3B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge (SafeTensors) | 0.8 | 0.8 | 1.2 | 295.7 | 293.6 | 35.1 |
| 8K | 1 | Vesperforge (GGUF) | 0.9 | 0.9 | 2.1 | 105.6 | 105.2 | 35.8 |
| 8K | 1 | oMLX | 0.9 | 0.9 | 1.6 | 181.8 | 181.8 | 36.2 |
| 8K | 1 | oMLX Lightning | 0.9 | 0.9 | 2.3 | 93.8 | 93.8 | 37.2 |
| 8K | 1 | inferd exact | 1.3 | 1.3 | 1.7 | n/a | 337.8 | 186.7 |
| 8K | 1 | llama.cpp (GGUF) | 3.1 | 3.1 | 4.4 | n/a | 97.9 | 21.3 |
| 32K | 1 | Vesperforge (SafeTensors) | 3.3 | 3.3 | 3.9 | 219.3 | 216.5 | 35.8 |
| 32K | 1 | oMLX | 3.4 | 3.4 | 4.1 | 170.1 | 170.1 | 37.1 |
| 64K | 1 | Vesperforge (SafeTensors) | 6.7 | 6.7 | 7.3 | 224.2 | 220.1 | 38.1 |
| 64K | 1 | oMLX | 6.8 | 6.8 | 7.6 | 161.2 | 161.2 | 38.2 |
| 128K | 1 | Vesperforge (SafeTensors) | 13.9 | 13.9 | 14.5 | 220.2 | 211.8 | 44.0 |
| 128K | 1 | Vesperforge (GGUF) | 15.1 | 15.1 | 16.4 | 100.6 | 99.0 | 45.1 |
| 128K | 1 | oMLX | 13.8 | 13.8 | 14.7 | 141.1 | 141.1 | 40.5 |
| 128K | 1 | oMLX Lightning | 14.4 | 14.4 | 15.7 | 98.5 | 98.5 | 41.7 |
| 128K | 1 | inferd exact | 22.8 | 22.8 | 23.6 | n/a | 159.4 | 186.7 |
| 128K | 1 | llama.cpp (GGUF) | 54.3 | 54.3 | 56.0 | n/a | 77.4 | 29.0 |
| 256K | 1 | Vesperforge (SafeTensors) | 29.3 | 29.3 | 29.8 | 299.0 | 279.5 | 46.9 |
| 256K | 1 | oMLX | 28.9 | 28.9 | 29.9 | 130.2 | 130.2 | 46.0 |
| 512K | 1 | Vesperforge (SafeTensors) | 64.4 | 64.4 | 65.0 | 233.2 | 221.7 | 52.6 |
| 512K | 1 | oMLX | 64.6 | 64.6 | 65.7 | 112.0 | 112.0 | 58.6 |
| 512K | 1 | oMLX Lightning | 68.0 | 68.0 | 69.7 | 75.7 | 75.7 | 55.4 |
| 1M | 1 | Vesperforge (SafeTensors) | 150.0 | 150.0 | 150.5 | 248.7 | 235.3 | 64.1 |
| 1M | 1 | Vesperforge (GGUF) | 159.4 | 159.4 | 160.8 | 92.5 | 90.8 | 63.6 |
| 1M | 1 | oMLX | 159.4 | 159.4 | 160.8 | 90.5 | 90.5 | 96.4 |
| 1M | 1 | oMLX Lightning | 169.2 | 169.2 | 171.3 | 61.3 | 61.3 | 84.0 |
| 1M | 1 | inferd exact | 471.0 | 471.0 | 472.1 | n/a | 114.6 | 187.2 |
| 1M | 1 | inferd fast | 469.6 | 469.6 | 470.7 | n/a | 114.8 | 181.7 |
| 1M | 1 | llama.cpp (GGUF) | 650.1 | 650.1 | 653.9 | n/a | 33.4 | 57.5 |
| 8K | 4 | Vesperforge (SafeTensors) | 3.3 | 3.3 | 4.7 | 356.1 | 353.0 | 37.2 |
| 8K | 4 | Vesperforge (GGUF) | 3.6 | 3.6 | 5.6 | 247.0 | 246.1 | 36.7 |
| 8K | 4 | oMLX | 3.4 | 7.7 | 9.0 | 216.9 | 90.5 | 36.5 |
| 8K | 4 | oMLX Lightning | 1.1 | 5.4 | 6.6 | 198.8 | 92.7 | 38.2 |
| 8K | 4 | inferd exact | 2.3 | 4.6 | 5.6 | n/a | 153.7 | 186.7 |
| 8K | 4 | llama.cpp (GGUF) | 5.4 | 12.5 | 14.5 | n/a | 55.6 | 23.8 |
| 32K | 4 | Vesperforge (SafeTensors) | 13.3 | 13.3 | 14.7 | 353.1 | 349.7 | 39.8 |
| 32K | 4 | oMLX | 11.2 | 14.5 | 15.8 | 226.6 | 108.6 | 41.7 |
| 64K | 4 | Vesperforge (SafeTensors) | 27.0 | 27.0 | 28.4 | 357.2 | 350.5 | 44.2 |
| 64K | 4 | oMLX | 24.6 | 28.4 | 29.9 | 204.3 | 96.4 | 46.8 |
| 128K | 4 | Vesperforge (SafeTensors) | 56.0 | 56.0 | 57.5 | 352.1 | 342.9 | 53.4 |
| 128K | 4 | Vesperforge (GGUF) | 60.6 | 60.6 | 62.9 | 230.1 | 225.7 | 53.1 |
| 128K | 4 | oMLX | 52.6 | 56.9 | 59.0 | 154.1 | 79.8 | 55.9 |
| 128K | 4 | oMLX Lightning | 54.8 | 60.1 | 63.2 | 105.3 | 60.6 | 56.1 |
| 128K | 4 | inferd exact | 24.2 | 102.2 | 103.3 | n/a | 6.4 | 186.9 |
| 128K | 4 | llama.cpp (GGUF) | 57.4 | 231.0 | 233.5 | n/a | 2.9 | 44.1 |
| 256K | 4 | Vesperforge (SafeTensors) | 121.9 | 121.9 | 123.5 | 327.8 | 315.5 | 64.1 |
| 256K | 4 | oMLX | 113.3 | 118.8 | 121.7 | 110.8 | 60.5 | 74.3 |
| 512K | 4 | Vesperforge (SafeTensors) | 280.8 | 280.8 | 282.4 | 334.8 | 321.5 | 86.9 |
| 512K | 4 | oMLX | 256.2 | 264.4 | 268.8 | 73.8 | 40.2 | 118.1 |
| 512K | 4 | oMLX Lightning | 269.0 | 279.6 | 286.8 | 49.4 | 28.6 | 118.2 |
| 1M | 4 | Vesperforge (SafeTensors) | 684.0 | 684.0 | 685.6 | 320.1 | 314.3 | 131.7 |
| 1M | 4 | Vesperforge (GGUF) | 679.7 | 679.7 | 682.3 | 198.9 | 196.3 | 125.3 |
| 1M | 4 | oMLX | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |
| 1M | 4 | oMLX Lightning | 672.0 | 688.5 | 715.0 | 16.9 | 11.8 | 183.7 |
| 1M | 4 | llama.cpp (GGUF) | n/a | n/a | n/a | stalled | stalled | 122.7 (0% GPU) |

#### Qwen3.8-Flash-Next

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 1.6 | 1.6 | 2.6 | 123.4 | 122.8 | 103.4 |
| 8K | 1 | oMLX | 1.7 | 1.7 | 2.7 | 117.6 | 117.6 | 103.1 |
| 8K | 1 | oMLX Lightning | 1.7 | 1.7 | 3.4 | 77.1 | 77.1 | 105.4 |
| 32K | 1 | Vesperforge | 6.4 | 6.4 | 7.4 | 123.6 | 122.6 | 105.0 |
| 32K | 1 | oMLX | 6.4 | 6.4 | 7.5 | 111.5 | 111.5 | 104.1 |
| 64K | 1 | Vesperforge | 12.9 | 12.9 | 13.9 | 126.2 | 124.8 | 107.2 |
| 64K | 1 | oMLX | 12.8 | 12.8 | 14.0 | 105.2 | 105.2 | 105.2 |
| 128K | 1 | Vesperforge | 26.2 | 26.2 | 27.3 | 122.0 | 121.0 | 111.9 |
| 128K | 1 | oMLX | 25.8 | 25.8 | 27.2 | 95.1 | 95.1 | 107.9 |
| 128K | 1 | oMLX Lightning | 26.7 | 26.7 | 28.1 | 87.2 | 87.2 | 110.4 |
| 256K | 1 | Vesperforge | 54.2 | 54.2 | 55.3 | 120.8 | 119.8 | 115.3 |
| 256K | 1 | oMLX | 53.3 | 53.3 | 54.7 | 88.7 | 88.7 | 113.8 |
| 512K | 1 | Vesperforge | 115.2 | 115.2 | 116.2 | 129.0 | 127.1 | 122.0 |
| 512K | 1 | oMLX | 115.2 | 115.2 | 116.8 | 77.8 | 77.8 | 127.6 |
| 1M | 1 | Vesperforge | 242.5 | 242.5 | 243.4 | 148.0 | 146.5 | 134.1 |
| 1M | 1 | oMLX | 252.5 | 252.5 | 254.5 | 65.6 | 65.6 | 163.5 |
| 1M | 1 | oMLX Lightning | 263.8 | 263.8 | 267.5 | 34.4 | 34.4 | 153.1 |
| 8K | 4 | Vesperforge | 6.9 | 6.9 | 9.4 | 202.8 | 201.8 | 105.7 |
| 8K | 4 | oMLX | 3.7 | 11.9 | 13.6 | 144.7 | 51.5 | 103.6 |
| 8K | 4 | oMLX Lightning | 2.1 | 11.3 | 13.3 | 109.0 | 45.3 | 105.4 |
| 32K | 4 | Vesperforge | 27.7 | 27.7 | 30.3 | 196.2 | 194.7 | 108.4 |
| 32K | 4 | oMLX | 20.9 | 27.2 | 29.2 | 138.9 | 61.2 | 108.7 |
| 64K | 4 | Vesperforge | 55.9 | 55.9 | 58.5 | 193.4 | 191.7 | 113.4 |
| 64K | 4 | oMLX | 46.3 | 53.1 | 55.3 | 128.1 | 56.7 | 112.5 |
| 128K | 4 | Vesperforge | 113.9 | 113.9 | 116.6 | 184.6 | 183.0 | 121.6 |
| 128K | 4 | oMLX | 98.7 | 106.3 | 109.2 | 102.4 | 48.1 | 124.9 |
| 128K | 4 | oMLX Lightning | 101.5 | 110.8 | 114.4 | 81.1 | 39.6 | 126.6 |
| 256K | 4 | Vesperforge | 234.9 | 234.9 | 237.8 | 183.5 | 180.2 | 134.8 |
| 256K | 4 | oMLX | 208.3 | 217.7 | 221.6 | 77.8 | 38.2 | 147.2 |
| 512K | 4 | Vesperforge | 497.2 | 497.2 | 500.2 | 176.6 | 171.7 | 161.6 |
| 512K | 4 | oMLX | 454.6 | 467.4 | 473.2 | 54.0 | 27.2 | 194.4 |
| 1M | 4 | Vesperforge | 1,041.2 | 1,041.2 | 1,044.2 | 178.4 | 169.6 | 210.2 |
| 1M | 4 | oMLX | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |
| 1M | 4 | oMLX Lightning | n/a | n/a | n/a | n/a | n/a | >218 (aborted) |

#### GLM-5.3-Flash

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 3.8 | 3.8 | 5.6 | 72.5 | 72.5 | 176.5 |
| 8K | 1 | oMLX | 3.4 | 3.4 | 5.6 | 60.0 | 60.0 | 180.2 |
| 32K | 1 | Vesperforge | 16.7 | 16.7 | 18.5 | 70.0 | 70.0 | 176.6 |
| 32K | 1 | oMLX | 15.8 | 15.8 | 17.9 | 59.1 | 59.1 | 180.2 |
| 64K | 1 | Vesperforge | 33.3 | 33.3 | 35.2 | 67.5 | 67.5 | 177.1 |
| 64K | 1 | oMLX | 33.0 | 33.0 | 35.2 | 57.9 | 57.9 | 180.2 |
| 128K | 1 | Vesperforge | 67.5 | 67.5 | 69.3 | 68.1 | 68.1 | 177.9 |
| 128K | 1 | oMLX | 65.4 | 65.4 | 67.6 | 55.9 | 55.9 | 180.2 |
| 200K | 1 | Vesperforge | 103.7 | 103.7 | 105.7 | 64.8 | 64.8 | 178.9 |
| 200K | 1 | oMLX | 102.1 | 102.1 | 104.4 | 55.2 | 55.2 | 180.1 |
| 8K | 4 | Vesperforge | 18.1 | 18.1 | 23.1 | n/a | 101.9 | 176.6 |
| 8K | 4 | oMLX | 9.8 | 19.3 | 22.5 | 88.2 | 40.3 | 180.2 |
| 32K | 4 | Vesperforge | 69.2 | 69.2 | 74.1 | n/a | 104.4 | 177.9 |
| 32K | 4 | oMLX | 57.5 | 70.7 | 73.7 | 87.6 | 31.3 | 180.2 |
| 64K | 4 | Vesperforge | 134.3 | 134.3 | 139.3 | n/a | 103.3 | 179.4 |
| 64K | 4 | oMLX | 125.7 | 130.6 | 134.6 | 89.9 | 57.4 | 182.8 |
| 128K | 4 | Vesperforge | 270.7 | 270.7 | 275.6 | n/a | 103.4 | 182.6 |
| 128K | 4 | oMLX | 255.8 | 266.7 | 270.5 | 73.7 | 34.6 | 187.1 |
| 200K | 4 | Vesperforge | 392.7 | 392.7 | 398.0 | 96.9 | 96.5 | 185.7 |
| 200K | 4 | oMLX | 373.9 | 390.0 | 395.3 | 65.6 | 23.7 | 193.1 |

#### DeepSeek-V4.1-Flash

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 5.7 | 5.7 | 7.7 | 65.2 | 65.1 | 210.8 |
| 32K | 1 | Vesperforge | 24.2 | 24.2 | 26.1 | 68.1 | 67.8 | 211.1 |
| 64K | 1 | Vesperforge | 48.0 | 48.0 | 51.1 | 41.7 | 41.5 | 211.4 |
| 128K | 1 | Vesperforge | 95.0 | 95.0 | 98.6 | 35.3 | 35.2 | 212.1 |
| 200K | 1 | Vesperforge | 147.3 | 147.3 | 150.5 | 40.5 | 40.5 | 212.7 |
| 8K | 4 | Vesperforge | 39.3 | 39.3 | 45.6 | 80.2 | 80.2 | 205.7 |
| 32K | 4 | Vesperforge | 97.9 | 97.9 | 104.6 | 75.6 | 75.6 | 205.8 |
| 64K | 4 | Vesperforge | 187.3 | 187.3 | 194.3 | 72.3 | 72.2 | 205.9 |
| 128K | 4 | Vesperforge | 365.2 | 365.2 | 372.8 | 67.0 | 67.0 | 207.2 |
| 200K | 4 | Vesperforge | 567.9 | 567.9 | 576.4 | 60.4 | 60.4 | 208.7 |

#### Ling-3.2-air

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 2.3 | 2.3 | 3.9 | 82.3 | 82.3 | 126.2 |
| 200K | 1 | Vesperforge | 99.3 | 99.3 | 101.6 | 54.4 | 54.4 | 126.7 |
| 1M | 1 | Vesperforge | 1,338.8 | 1,338.8 | 1,345.5 | 19.0 | 19.0 | 132.7 |
| 8K | 4 | Vesperforge | 9.3 | 9.3 | 13.0 | 137.4 | 137.4 | 123.3 |
| 200K | 4 | Vesperforge | 423.8 | 423.8 | 430.4 | 78.0 | 78.0 | 127.3 |
| 1M | 4 | Vesperforge | 6,133.6 | 6,133.6 | 6,151.6 | 28.1 | 28.1 | 152.2 |

#### Inkling-2-Mini

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 2.8 | 2.8 | 4.5 | 71.1 | 71.1 | 23.9 |
| 200K | 1 | Vesperforge | 78.4 | 78.4 | 80.7 | 54.8 | 54.8 | 30.0 |
| 1M | 1 | Vesperforge | 1,019.9 | 1,019.9 | 1,038.9 | 6.7 | 6.7 | 58.2 |
| 8K | 4 | Vesperforge | 6.5 | 6.5 | 12.1 | 90.8 | 90.7 | 24.8 |
| 200K | 4 | Vesperforge | 284.9 | 284.9 | 294.9 | 51.0 | 51.0 | 47.5 |

#### Qwen3.8-27B

| Context | W | Engine | TTFT min (s) | TTFT max (s) | Batch E2E (s) | Steady Decode (TG_active) | TG_union | Peak Memory (GiB) |
| --- | --: | --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | Vesperforge | 4.0 | 4.0 | 5.8 | 69.7 | 69.7 | 18.5 |
| 8K | 1 | oMLX | 4.3 | 4.3 | 7.2 | 45.0 | 45.0 | 20.2 |
| 32K | 1 | Vesperforge | 20.8 | 20.8 | 22.6 | 67.6 | 67.6 | 21.7 |
| 32K | 1 | oMLX | 21.9 | 21.9 | 25.0 | 40.9 | 40.9 | 21.7 |
| 64K | 1 | Vesperforge | 47.6 | 47.6 | 49.6 | 65.4 | 65.4 | 24.3 |
| 64K | 1 | oMLX | 50.0 | 50.0 | 53.4 | 37.4 | 37.4 | 23.6 |
| 128K | 1 | Vesperforge | 124.1 | 124.1 | 126.4 | 54.6 | 54.6 | 28.7 |
| 128K | 1 | oMLX | 130.0 | 130.0 | 134.0 | 32.1 | 32.1 | 27.8 |
| 200K | 1 | Vesperforge | 230.9 | 230.9 | 233.6 | 46.8 | 46.8 | 33.1 |
| 200K | 1 | oMLX | 232.5 | 232.5 | 237.3 | 26.6 | 26.6 | 34.0 |
| 200K | 1 | vllm-metal | 310.0 | 310.0 | 314.6 | 27.4 | 27.4 | 71.7 |
| 200K | 1 | SGLang-MLX | 245.7 | 245.7 | 250.1 | 29.4 | 29.4 | 58.1 |
| 8K | 4 | Vesperforge | 18.1 | 18.1 | 21.4 | 150.2 | 150.1 | 22.8 |
| 8K | 4 | oMLX | 15.9 | 22.1 | 26.1 | 86.3 | 49.8 | 23.5 |
| 32K | 4 | Vesperforge | 84.3 | 84.3 | 88.3 | 128.0 | 127.1 | 29.3 |
| 32K | 4 | oMLX | 83.1 | 92.8 | 97.4 | 68.5 | 35.6 | 32.1 |
| 64K | 4 | Vesperforge | 193.0 | 193.0 | 197.2 | 121.9 | 121.4 | 37.6 |
| 64K | 4 | oMLX | 196.4 | 207.5 | 213.1 | 56.7 | 30.5 | 42.6 |
| 128K | 4 | Vesperforge | 494.8 | 494.8 | 500.4 | 91.7 | 91.0 | 54.6 |
| 128K | 4 | oMLX | 510.4 | 522.7 | 531.4 | 41.4 | 24.2 | 69.7 |
| 200K | 4 | Vesperforge | 1,012.7 | 1,012.7 | 1,019.8 | 71.9 | 71.4 | 75.5 |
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

<details>
<summary>Exact runtime commands and flags</summary>

| Runtime | Version / build | Key flags and configuration |
| --- | --- | --- |
| Vesperforge | Release binary | Default `--precision auto`, zero `VESPERFORGE_*` overrides, `--requests <file> --streams W` for text (`--quant-cache <dir>` for GGUF), `vesperforge-image --steps 50 --cfg 3 --shift 5 --seed 42` for MOSS-Image |
| oMLX | `0.8.6rc1` (M5 Ultra `1M`, M5 Pro `Qwen4`), `0.8.5` (M5 Max, M5 Pro `Qwen27`, M5 Ultra `Qwen27` `8K` to `128K` and `GLM` `8K/32K/64K W=1` and `128K W=4`), `0.8.4` (M5 Ultra `200K` `GLM`/`Qwen27` and `GLM` `8K/32K/64K W=4` and `128K W=1`) | Default continuous-batching server engine (`mtp_enabled=False`, `--max-num-seqs 4`, `--paged-ssd-cache-dir` disabled / fresh server per cell) |
| oMLX Lightning | `0.8.6rc1` (M5 Ultra, M5 Pro), `0.8.5` (M5 Max) | Same oMLX server with `mtp_enabled=True` |
| inferd exact | `0.7.3` (M5 Ultra), `0.7.0` (M5 Max) | `INFERD_PRESET=exact` (`BF16` KV), `MTP=1`, `--agents 4 --context 1048576 --spill off`, fresh server per cell (256 GB host) |
| inferd fast | `0.7.3` (M5 Ultra), `0.7.0` (M5 Max) | `INFERD_PRESET=fast` (`8-bit` KV), `MTP=1`, `--agents 4 --context 1048576 --spill off`, fresh server per cell (256 GB host) |
| llama.cpp | `b13132` (M5 Ultra, M5 Pro), `b13019` (`1M W=4` stall) | `llama-server -ngl 99 -fa on -kvu -np W --cache-ram 0 --no-context-shift` (unified KV buffer `-kvu` on `b13132`) |
| vllm-metal | `0.34.0` | Default Apple silicon Metal HTTP server on the same 4-bit SafeTensors checkpoint |
| SGLang-MLX | Upstream MLX build | Default MLX HTTP server on the same 4-bit SafeTensors checkpoint |
| mflux | `0.24.0` | Unscaled `BF16` with `--uncond-skip-layers` empty on MOSS-Image (all 84 layers), `8-bit` and `BF16` on Krea 2 and Anima |
| stable-diffusion.cpp | `baf0da07+` (`-DSD_METAL=ON`) | `--attn-type flash --vae-on-cpu` on Anima and Krea 2 (`--attn-type flash` on M5 Pro Krea 2) |
| ComfyUI / Diffusers MPS | ComfyUI / Diffusers `0.43.0` | Default `BF16` pipelines on the same checkpoints, prompts, resolutions and step counts |

</details>

## MOSS-Image scaling (Apple M5 Ultra and Apple M5 Pro)

Single-image 50-step Euler scaling (`CFG 3`, all 84 layers per step, `0.0 MiB` host swap delta across every measured resolution) using native `BF16` block projections with an `FP32` residual trunk, staged unloading and direct Diffusers compact VAE loading (`VAE/flux2-vae.safetensors`, `VAE/flux2-vae_small.safetensors` or `vae/diffusion_pytorch_model.safetensors`).

### Apple M5 Ultra (256 GB)

Vesperforge beats `mflux 0.24.0` in speed by `7.4%` to `12.7%` and cuts peak physical footprint by `21%` to `38%` across all five resolutions:

| Resolution | Vesperforge (s) | Vesperforge (GiB) | mflux 0.24.0 (s) | mflux 0.24.0 (GiB) | Speed delta vs mflux | Memory delta vs mflux |
| --- | --: | --: | --: | --: | --: | --: |
| 512×512 | 17.2 | 16.0 | 19.1 | 25.3 | -9.9% | -36.8% |
| 768×768 | 31.6 | 16.0 | 36.2 | 25.3 | -12.7% | -36.8% |
| 1024×1024 | 58.4 | 16.0 | 64.8 | 25.6 | -9.9% | -37.5% |
| 1536×1536 | 156.3 | 31.6 | 177.8 | 40.2 | -12.1% | -21.4% |
| 2048×2048 | 357.3 | 43.9 | 385.7 | 66.0 | -7.4% | -33.5% |

The M5 Ultra four-image queue baseline (`1024×1024`, `64.2 s/image` at `23.3 GiB` vs ComfyUI `90.2 s/image` at `34.8 GiB`) was not re-run in this sweep and keeps its prior measurement.

### Apple M5 Pro (64 GB)

Using the official Diffusers compact VAE (`249 MB`) with `0.0 MiB` host swap delta across all four resolutions, Vesperforge beats `mflux 0.24.0` in speed by `9.7%` to `12.3%` and cuts peak physical footprint by `36.9%` to `41.9%` (matching `--precision exact` at `42.06` to `42.95 dB` PSNR / `0.9940` to `0.9984` SSIM at `512×512` and `31.78` to `40.05 dB` PSNR / `0.9830` to `0.9971` SSIM at `1024×1024` across two validation prompts, with `42.95 dB` and `40.05 dB` on the `seed=42` scaling prompt below). Both runtimes exceeded the `1200 s` single-image wall cap at `2048×2048`:

| Resolution | Vesperforge (s) | Vesperforge (GiB) | mflux 0.24.0 (s) | mflux 0.24.0 (GiB) | Speed delta vs mflux | Memory delta vs mflux |
| --- | --: | --: | --: | --: | --: | --: |
| 512×512 | 51.4 | 15.9 | 58.6 | 25.2 | -12.3% | -36.9% |
| 768×768 | 120.3 | 15.8 | 134.7 | 25.2 | -10.7% | -37.3% |
| 1024×1024 | 230.6 | 15.9 | 255.5 | 25.4 | -9.7% | -37.4% |
| 1536×1536 | 656.6 | 23.3 | 735.2 | 40.1 | -10.7% | -41.9% |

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

The final JSONL summary object (`src/batch.rs`) reports `completed`, `failed`,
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
./target/release/vesperforge-image \
  --model /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output image_01.png
```

Four-image hot-weight queue (`--queue jobs.json`):

```sh
./target/release/vesperforge-image \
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

## Multi-context scaling policy

Fast-prefill models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`) are measured
across all common context sizes (`8K`, `32K`, `64K`, `128K`, `256K`, `512K`,
`1M`) at both `W=1` and `W=4` on real multi-turn engineering sessions. Slower
prefill models (`GLM-5.3-Flash`, `DeepSeek-V4.1-Flash` and `Qwen3.8-27B`) are
measured across `8K`, `32K`, `64K`, `128K` and `200K` at both `W=1` and `W=4`.
Starting in `0.0.8`, new and refreshed curves cut prompts at natural
conversation turn boundaries nearest each target depth (recording exact input
token counts) rather than mid-message fixed token offsets, and every curve is
rendered interactively in [`vesperforge.dev`](https://vesperforge.dev/).

## oMLX 0.8.6rc1 Lightning MTP (`mtp_enabled=True`) comparison

The headline tables in [`README.md`](../README.md) and `vesperforge.dev` compare
against oMLX (`0.8.6rc1`) with its default server settings (`mtp_enabled=False`)
because enabling oMLX Lightning MTP (`mtp_enabled=True`) remains slower than
oMLX default across almost every 1M-context point on real engineering sessions
(Apple M5 Ultra, 256 GiB, same checkpoints and prompts, `0.0 MiB` swap delta):

| Model | Ctx | W | Vesperforge TG | oMLX default TG | oMLX MTP TG | Vesperforge GiB | oMLX default GiB | oMLX MTP GiB |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| Qwen4-35B-A3B | 8K | 1 | 293.6 | 181.8 | 93.8 | 35.1 | 36.2 | 37.2 |
| Qwen4-35B-A3B | 128K | 1 | 211.8 | 141.1 | 98.5 | 44.0 | 40.5 | 41.7 |
| Qwen4-35B-A3B | 512K | 1 | 221.7 | 112.0 | 75.7 | 52.6 | 58.6 | 55.4 |
| Qwen4-35B-A3B | 1M | 1 | 235.3 | 90.5 | 61.3 | 64.1 | 96.4 | 84.0 |
| Qwen4-35B-A3B | 8K | 4 | 353.0 | 90.5 | 92.7 | 37.2 | 36.5 | 38.2 |
| Qwen4-35B-A3B | 128K | 4 | 342.9 | 79.8 | 60.6 | 53.4 | 55.9 | 56.1 |
| Qwen4-35B-A3B | 512K | 4 | 321.5 | 40.2 | 28.6 | 86.9 | 118.1 | 118.2 |
| Qwen4-35B-A3B | 1M | 4 | 314.3 | >218 (aborted) | 11.8 | 131.7 | >218 | 183.7 |
| Qwen3.8-Flash-Next | 8K | 1 | 122.8 | 117.6 | 77.1 | 103.4 | 103.1 | 105.4 |
| Qwen3.8-Flash-Next | 128K | 1 | 121.0 | 95.1 | 87.2 | 111.9 | 107.9 | 110.4 |
| Qwen3.8-Flash-Next | 1M | 1 | 146.5 | 65.6 | 34.4 | 134.1 | 163.5 | 153.1 |
| Qwen3.8-Flash-Next | 8K | 4 | 201.8 | 51.5 | 45.3 | 105.7 | 103.6 | 105.4 |
| Qwen3.8-Flash-Next | 128K | 4 | 183.0 | 48.1 | 39.6 | 121.6 | 124.9 | 126.6 |
| Qwen3.8-Flash-Next | 1M | 4 | 169.6 | >218 (aborted) | >218 (aborted) | 210.2 | >218 | >218 |

At `Qwen4-35B-A3B 1M W=4`, `oMLX 0.8.6rc1` with Lightning MTP finishes within
memory (`183.7 GiB`) at `11.8 tok/s` (`16.9` active, `715.0 s` E2E), where
Vesperforge runs at `314.3 tok/s` (`320.1` active, `685.6 s` E2E, `26.6x`
higher union generation throughput) in `131.7 GiB` (`52.0 GiB` less memory).

## Additional runtimes on Apple M5 Ultra (256 GiB)

### `inferd 0.7.3` (`exact` and `fast`, MTP=1) on `Qwen4-35B-A3B-oQ4e-mtp`

Same machine (`Apple M5 Ultra, 256 GiB`), same `Qwen4-35B-A3B-oQ4e-mtp` weights
and same real multi-turn sessions (`0.0 MiB` swap delta). `inferd 0.7.3` runs
with its checkpoint MTP drafter enabled (`MTP=1`), `INFERD_PRESET=exact` (BF16
KV) or `INFERD_PRESET=fast` (8-bit KV), `--agents 4 --context 1048576 --spill off`,
starting a **fresh server process per cell** so prefix snapshots from `W=1`
cannot leak into `W=4` (an earlier `0.7.0` sweep reused one process across
widths, causing 1 of 4 streams at `128K`/`1M W=4` to hit the prior `W=1` cache).
Direct `proc_pid_rusage` (`max(ri_phys_footprint, ri_resident_size)`) monitoring
of `./build/inferd` plus `frontend/serve.py` recorded **`186.7` to `187.2 GiB`**
(`exact`) and **`181.2` to `181.7 GiB`** (`fast`) across all completed cells.
At uncached `1M W=4`, the fourth concurrent stream hit `inferd`'s default
`1,800 s` `INFERD_EVENT_TIMEOUT` and returned `0` output tokens (`188.9 GiB`
exact / `183.4 GiB` fast). Per `tools/bench_guard.py` (`ZERO_OUTPUT_TOKENS`),
those timed-out cells are reported as timed out rather than valid throughput.

| Ctx | W | Vesperforge PP | `inferd` exact PP | `inferd` fast PP | Vesperforge TG | `inferd` exact TG | `inferd` fast TG | Vesperforge GiB | `inferd` exact GiB | `inferd` fast GiB |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | **10,110.9** | 6,102.5 | 6,873.3 | 293.6 | **337.8** | **340.2** | **35.1** | 186.7 | 181.2 |
| 128K | 1 | **9,423.7** | 5,745.9 | 5,708.4 | **211.8** | 159.4 | 191.9 | **44.0** | 186.7 | 181.2 |
| 1M | 1 | **6,934.9** | 2,208.1 | 2,214.9 | **235.3** | 114.6 | 114.8 | **64.1** | 187.2 | 181.7 |
| 8K | 4 | **9,959.5** | 7,156.2 | 7,066.5 | **353.0** | 153.7 | 160.3 | **37.2** | 186.7 | 181.2 |
| 128K | 4 | **9,358.4** | 5,128.5 | 5,140.0 | **342.9** | 6.4 | 6.5 | **53.4** | 186.9 | 181.3 |
| 1M | 4 | **6,082.2** | timeout (`1,800 s`) | timeout (`1,800 s`) | **314.3** | timeout | timeout | **131.7** | 188.9 | 183.4 |

Trade-offs observed on the same checkpoint:

- **Single-stream (`W=1`):** `inferd 0.7.3` leads short-context `8K W=1`
  session decode (`337.8` exact / `340.2` fast vs Vesperforge `293.6 tok/s`),
  while Vesperforge leads both prefill (`1.64x` at `128K`, `3.14x` at `1M`) and
  long-context decode at `128K` (`211.8` vs `159.4` exact / `191.9` fast) and
  `1M` (`235.3` vs `114.6` exact / `114.8` fast) while growing memory on demand
  (`35.1` to `64.1 GiB` vs `181.2` to `187.2 GiB` static startup allocation).
- **Concurrent (`W=4`):** Vesperforge batches prefill and `2W` MTP decode across
  all four streams, leading prefill at every stop (`9,959.5` / `9,358.4` /
  `6,082.2 tok/s`) and delivering `2.30x` (`8K`) and `53.6x` (`128K`, `342.9` vs
  `6.4 tok/s` exact / `52.8x` vs `6.5 tok/s` fast) higher union-window
  concurrent decode throughput while keeping `8K W=4` at `37.2 GiB` vs
  `186.7 GiB` (`-149.5 GiB`) and completing `1M W=4` in `685.6 s` (`131.7 GiB`)
  where `inferd 0.7.3` hit its default `1,800 s` event timeout on the fourth
  stream.

### `llama.cpp b13132` (`-kvu`) Metal on `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards)

Both runtimes load the exact same three-shard community GGUF (`Q4_K_M` with
`IQ4_NL` per-layer embeddings, no MTP weights), greedy decoding, `0.0 MiB` swap
delta. `llama-server` (`b13132`) runs with `-ngl 99 -fa on -kvu -np W --cache-ram 0 --no-context-shift`
(enabling unified KV buffers `-kvu` alongside Metal flash attention, while `1M W=4`
retains the `b13019` stall measurement at `122.7 GiB` with `0%` GPU utilization).
Vesperforge loads the GGUF directly with `--quant-cache` (`2.45 s` warm reload
and 64-token factual response, bit-exact across reloads).

| Ctx | W | Vesperforge GGUF PP | `llama.cpp` PP | Vesperforge GGUF TG | `llama.cpp` TG | Vesperforge GiB | `llama.cpp` GiB |
| --- | --: | --: | --: | --: | --: | --: | --: |
| 8K | 1 | **8,968.9** | 2,658.5 | **105.2** (105.6) | 97.9 | 35.8 | **21.3** |
| 128K | 1 | **8,698.1** | 2,412.6 | **99.0** (100.6) | 77.4 | 45.1 | **29.0** |
| 1M | 1 | **6,522.5** | 1,599.3 | **90.8** (92.5) | 33.4 | 63.6 | **57.5** |
| 8K | 4 | **9,211.1** | 2,617.4 | **246.1** (247.0) | 55.6 | 36.7 | **23.8** |
| 128K | 4 | **8,648.5** | 2,269.0 | **225.7** (230.1) | 2.9 | 53.1 | **44.1** |
| 1M | 4 | **6,118.6** | stalled | **196.3** (198.9) | stalled | 125.3 | 122.7 (0% GPU) |

On the same `Q4_K_M` GGUF without MTP (measured on release `v0.0.29`), Vesperforge prefills `3.37x` to `4.08x`
faster, leads decode at every depth (`1.07x` at `8K W=1`, `2.72x` at `1M W=1` and `77.8x` at `128K W=4`), and
completes `1M W=4` (`4.19M` total tokens) at `196.3 tok/s` (`198.9` active) in `125.3 GiB` where
`llama-server` stalled at `122.7 GiB` with `0%` GPU utilization. `llama.cpp` uses lower resident memory
when Vesperforge keeps GGUF `IQ4_NL` PLE tables resident on a 256 GiB host.
Enabling `VESPERFORGE_ENGRAM_STREAM=always` on the same `Q4_K_M` GGUF streams
packed `IQ4_NL` PLE rows from disk via `F_NOCACHE` at `0 ULP` (`0.0 MiB` swap
delta), cutting peak physical footprint by `10.4` to `10.6 GiB` across every
tested depth (measured in a paired resident vs streaming run, where `128K W=4`
resident footprint was `50.1 GiB` vs `52.6 GiB` in the earlier `llama.cpp`
comparison pass):

| Ctx | W | Resident GiB | Streaming GiB (`F_NOCACHE`) | Memory delta | PP delta | TG delta |
| --- | --: | --: | --: | --: | --: | --: |
| 8K | 1 | 34.7 | **24.2** | -10.5 GiB | -6.4% | -0.6% |
| 128K | 1 | 44.9 | **34.3** | -10.6 GiB | -1.6% | -0.8% |
| 128K | 4 | 50.1 | **39.6** | -10.5 GiB | -4.0% | +0.1% |
| 1M | 1 | 62.7 | **52.3** | -10.4 GiB | -1.8% | +0.2% |

### `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, 2 shards, MTP)

Tested directly from the two-shard Unsloth Dynamic GGUF (`IQ4_NL` on both
`token_embd.weight` and `per_layer_token_embd.weight`, plus bundled MTP
weights) on `Apple M5 Ultra (256 GiB)` with `--quant-cache` (`0.0 MiB` swap
delta, using `--mtp` on single-prompt runs and default MTP on `--requests`
batch runs). Cold import plus `--quant-cache` write and a 64-token factual
TLB response completed in `10.22 s`, and warm cache reload completed in
`2.59 s` with bit-identical output (`warm_exact = true`). `1M` figures below
reflect the post-`0.0.19` GGUF fusion pass (`README.md` and `site`), while
`8K` and `128K` keep the earlier sweep:

| Ctx | W | Vesperforge `UD-Q4_K_XL` PP | Vesperforge `UD-Q4_K_XL` TG | Peak GiB |
| --- | --: | --: | --: | --: |
| 8K | 1 | 6,632.0 | 132.2 | 39.4 |
| 128K | 1 | 7,809.5 | 118.4 | 48.9 |
| 1M | 1 | 6,577.5 | 194.9 (202.7) | 69.0 |
| 8K | 4 | 8,474.0 | 238.5 (238.3) | 42.2 |
| 128K | 4 | 7,832.9 | 216.1 (218.3) | 57.9 |
| 1M | 4 | 5,659.0 | 234.6 (237.9) | 136.7 |

## Cross-hardware comparison on Apple M5 Max (64 GiB)

Measured on an idle `Apple Mac Studio (Apple M5 Max, 18-core CPU, 40-core GPU,
64 GiB unified memory, macOS 27.0.1)` with zero host swap increase (`<= 0.0 MiB`
delta, including `-16.0 MiB` in `Qwen3.8-27B 200K W=1`) across every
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

### `Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards, no MTP) on 64 GiB M5 Max

Clean-idle 64 GiB `0.0.8` measurement loading `ggml-org/Qwen4-35B-A3B-GGUF`
(`Q4_K_M`, 3 shards, warm `--quant-cache`, default flags, `-8.0 MiB` host swap
delta across the sweep) on real multi-turn engineering sessions cut at natural
conversation turn boundaries:

| Ctx | W | Input tokens | Vesperforge PP | Vesperforge TG (active) | Peak GiB | Swap delta |
| --- | --: | --- | --: | --: | --: | --: |
| 8K | 1 | `7,620` | 4,456.1 | 77.15 (57.23) | 25.26 | `0.0 MiB` |
| 8K | 4 | `7,620 / 11,057 / 9,940 / 10,870` | 3,825.6 | 75.99 (84.76) | 30.38 | `0.0 MiB` |
| 128K | 1 | `131,040` | 4,374.8 | 69.53 (59.72) | 33.97 | `0.0 MiB` |
| 128K | 4 | `131,040 / 131,713 / 128,697 / 133,530` | 4,497.5 | 105.08 (128.84) | 41.76 | `-8.0 MiB` |

Earlier fixed-length reference on the same `Q4_K_M` GGUF and 64 GiB M5 Max host
(not apples to apples with the natural-boundary prompt slices above):
`llama.cpp` measured `1,684.8 PP / 84.1 TG` (`21.4 GiB`) at `8K W=1`,
`1,798.2 PP / 72.3 TG` (`30.5 GiB`) at `128K W=1`, `1,926.9 PP / 39.8 TG`
(`25.2 GiB`) at `8K W=4`, and `1,638.2 PP / 2.13 TG` (`44.2 GiB`) at `128K W=4`.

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
(`4.34x` oMLX, `23.2x` `inferd` exact) in `32.8 GiB`.

### `MOSS-Image` (`1024x1024`, 50 steps, pre-`0.0.17` exact default) on 64 GiB M5 Max

- **`W=1`:** `163.26 s/image` (steady `3.12 s/step`) at **`14.94 GiB`** peak
  physical footprint (`0.0 MiB` swap delta).
- **`W=4` (`--queue` serial reuse):** `678.02 s` total (`169.51 s/image`) at
  **`14.11 GiB`** peak physical footprint (`0.0 MiB` swap delta, byte-identical
  seed 42 output).

## Daemon batching and exact width-invariance (`0.0.4`)

Measured on `Apple M5 Ultra (256 GiB)` with `0.0 MiB` swap delta:

- **`vesperforge-serve` concurrent HTTP/SSE (`Qwen4-35B-A3B`):**
  - `precision = "exact"`: `16K W=4` runs at `165.1 tok/s` union, and lane 0
    output matches `W=1` byte for byte.
  - `precision = "auto"`: `16K W=1` (`15,504` input and `128` output tokens)
    decodes at `206.2 tok/s` (`1.70 s` TTFT). `16K W=4` reaches
    `8,592.0 PP / 203.0 tok/s` union (`98.7%` of CLI `205.6 tok/s` on the same
    prompts, `39.7 GiB`, with 16 fewer chat-template wrapper tokens per lane
    than CLI: `62,016` vs `62,080` total input tokens), and `128K W=4` reaches
    `8,584.2 PP / 268.1 tok/s` union (`49.3 GiB`). Mixed concurrent batches
    (greedy, sampled, JSON Schema constrained and early client disconnect)
    drain cleanly to `0` active lanes.
  - Cold process restart `.seg` restore: a `125,979`-token prompt restores
    `122,880` tokens (`97.5%`) from disk in `2.32 s` TTFT while a live decoding
    sibling holds `8.21 ms` median and `10.84 ms` max inter-token latency.
- **`GLM-5.3-Flash` `200K` `--precision exact` full-length parity:** across the
  four real sessions (`[197774, 180672, 194868, 187052]` tokens, `--glm-wired-gib 184`),
  the 0.0.4 check ran full-length `W=4` (`181.1 GiB`, `1,861.7 PP / 46.6 tok/s`)
  and a same-build standalone `W=1` run on lane 4 (`187,052` tokens). Their
  output text digests match byte for byte, and all four `W=4` lane output
  digests match the previously archived `W=1` baseline.

## Single-stream speculative decoding and daemon verification (`0.0.5`)

Measured on `Apple M5 Ultra (256 GiB)` with `0.0 MiB` swap delta. All six
whole-model edit and prose arms and the `1M` toggle runs verify matching
output-text `SHA-256` digests against their stock controls, while the native
operator suite (`tests/native_flash_batch_mtp.cpp`) checks `4/4` `0 ULP`
numerical parity on the multi-row verification kernels:

- **Single-stream MTP speculative drafting and 6-gram anchored copy rows:**
  Narrow checkpoints (`hidden_size <= 2048`, such as `Qwen4-35B-A3B`) overlap
  the accept-branch MTP draft with the trunk verification readout, eliminating
  one host synchronization per accepted pair (`+2.9%` to `+5.0%` interleaved
  median on `8K` code and prose, gated off by default for `hidden_size > 2048`
  such as `Flash-Next 80B`). Single-stream `6-gram` anchored copy drafting
  (`R in {4, 6, 8}`, `VESPERFORGE_COPY_DRAFT=0` disables) yields workload-dependent
  results measured by 3-rep interleaved `AB / BA / AB` medians across three
  synthetic prompt shapes (`code_edit` verbatim Rust source edits, `tool_json`
  structured JSON edits and `prose_floor` adversarial pure narrative prose) and
  real long-context multi-turn sessions:
  - `Qwen4-35B-A3B` (short-window `W=1`, resident `34.1` to `34.9 GiB`):
    `+0.49%` on `prose_floor` (`186.8` to `187.7 tok/s`), `+26.1%` on
    `tool_json` (`213.0` to `268.6 tok/s`) and `+50%` to `+69%` on
    `code_edit` (`206.8` to `232.8 tok/s` across control runs vs `349.6 tok/s`
    with copy drafting, verify steps `144` to `55`).
  - `Qwen4-35B-A3B` (short-window `W=1`, `VESPERFORGE_ENGRAM_STREAM=always`,
    `23.1` to `23.2 GiB`): `+0.53%` on `prose_floor` (`176.2` to `177.1 tok/s`)
    and `+62.9%` on `code_edit` (`232.7` to `379.1 tok/s`).
  - `Qwen4-35B-A3B` (`32K` to `128K W=1`, real multi-turn sessions): `+0.69%`
    at `32K` (`222.1` to `223.6 tok/s`), `-0.02%` at `64K` (`220.6` to
    `220.5 tok/s`) and `-1.8%` at `128K` (`184.8` to `181.5 tok/s`, where
    fewer verify steps `76` to `67` are offset by wider multi-row step cost,
    while `181.5 tok/s` remains `+7.7%` above `0.0.4` `168.6 tok/s`).
  - `Qwen3.8-Flash-Next` (`code_edit` `W=1`, `101.8 GiB`): `+56.3%` on
    verbatim source edits (`139.9` to `218.7 tok/s`, verify steps `144` to `55`).
  - Real `1M W=1` multi-turn sessions: `Qwen4-35B-A3B` reaches a 3-rep median
    of `161.9 tok/s` (`161.0`, `161.9`, `163.5 tok/s` across three runs,
    `5,367.6 tok/s` prefill, `64.0 GiB`, `+17.6%` over `137.7 tok/s` without
    copy drafting), and `Qwen3.8-Flash-Next` improves from `95.7` to
    `112.9 tok/s` (`+18.0%`, `134.0 GiB`).
- **CLI `--prompt-file` and `--image` kernel unification:** Single-prompt CLI
  loads now activate the same fused flash kernels (`scoped_batch_defaults`) as
  `--requests --streams 1` and `vesperforge-serve`. Because `0.0.4` omitted
  `flash_hc_v2` on `--prompt-file`, `0.0.5` `--prompt-file` now matches
  `--requests --streams 1` byte for byte (`e96df837d7fe334b` on the 8K prompt,
  `73` tokens at `157.6 tok/s` no MTP and `188.6 tok/s` `--mtp`), whereas
  `0.0.4` `--prompt-file` took the unfused HC path (`825999a5112964a1`, `256`
  tokens at `81.4` and `110.1 tok/s`). Pass `VESPERFORGE_FLASH_HC_V2=0` to
  reproduce the `0.0.4` `--prompt-file` token sequence bit for bit. On
  `Qwen3.8-Flash-Next` `--prompt --image` (single run, `14` generated tokens),
  decode improved from `45.5` to `75.1 tok/s` (`+64.9%`, bit-identical output).
- **Full-shard digest caching and daemon lease boundary:** On a short prompt
  (`34` input tokens, `8` output tokens), the first cold-start CLI run without
  a digest sidecar takes `5.13 s` total wall time (`0.83 s` prefill), covering
  checkpoint loading, full-shard `F_NOCACHE` `CommonCrypto` `CC_SHA256` hashing
  over a 35 GiB checkpoint, prefill and generation. Subsequent runs on the same
  prompt reuse `.vf-weight-digests-v1` in `1.77 s` total wall time. Because
  this short-prompt wall clock includes loading and prefill on a different input
  than earlier `16K` trials, their ratio is not a standalone SHA-256 algorithm
  speedup. In `vesperforge-serve` (`precision = "exact"`, `73`-token prompt), a
  `4,200`-token response crossing the default `4,096`-token reservation step
  completes in `15.49 s` (`15.90 ms` p99 and `16.79 ms` max inter-token
  latency) with byte-identical output to an `8,192`-token static reservation.

## Wide-row sparse verification, coalesced streaming and admission hardening (`0.0.6`)

Measured on `Apple M5 Ultra (256 GiB)`. The three `1M` repetitions, raw
`128K` runs, four-family verification and deployment each recorded a swap
delta of `0.0 MiB` (`525.19` to `525.19 MiB`). The restored `.seg 128K` and
`code_edit` trials recorded a delta of `-8.00 MiB` (`533.19` to `525.19 MiB`).
The `16K` streaming A/B trials recorded `525.19 MiB` at the start and
observed no swap growth. The final reading is unavailable.

Whole-model runs verify matching output-text `SHA-256` digests against their
`0.0.5` and stock controls, while the native C++20 operator suites
(`tests/native_flash_batch_mtp.cpp` and `tests/native_qwen27_batch_mtp.cpp`)
verify `0 ULP` numerical parity and direct-ABI `max_rows < 2` rejection without
mutating any session frontier:

- **Wide-row QSA bank sharing and `R in {4, 6, 8}` single-sync speculative
  drafting:** The NAX sparse-index scorer (`native/qsa_block_keys.hpp`) now
  scores up to four verification queries per BF16 index-bank tile (`R=4` in one
  pass, `R=6` as `4 + 2` passes and `R=8` as `4 + 4` passes, keeping `R=2` on
  the paired path), paired with single-KV multi-row QSA attention
  (`native/flash_batch_qsa.hpp`) and extended single-sync accept-branch draft
  overlap across `R in {2, 4, 6, 8}` for narrow checkpoints
  (`hidden_size <= 2048`):
  - Real `1M W=1` multi-turn sessions (3-rep medians, `0.0 MiB` swap delta):
    `Qwen4-35B-A3B` reaches **`185.2 tok/s`** (`182.1`, `185.2`, `186.4 tok/s`,
    `5,367.3 tok/s` prefill, `64.0 GiB`, `+14.4%` over `0.0.5` `161.9 tok/s`,
    `+34.5%` over `137.7 tok/s` without copy drafting, `2.04x` `oMLX 90.6`,
    matching output-text `SHA-256` `e78b386b58f1f1c3`), and
    `Qwen3.8-Flash-Next` reaches **`129.5 tok/s`** (`129.5`, `128.3`,
    `129.9 tok/s`, `3,433.3 tok/s` prefill, `133.9 GiB`, `+14.7%` over `0.0.5`
    `112.9 tok/s`, `+35.3%` over `95.7 tok/s` without copy drafting, `1.98x`
    `oMLX 65.4`, matching output-text `SHA-256` `0a5e6a543513a874`).
  - `Qwen4-35B-A3B` `128K W=1` (3-rep interleaved medians): raw `w4.jsonl`
    `128K` rises from `181.0` to **`184.0 tok/s`** (`+1.64%`, closing `83%` of
    the gap to `R=2` `184.6 tok/s`, matching output-text `SHA-256`
    `cdf187347ffb7b43`), `.seg`-restored `128K` improves `+2.00%` (`193.4` to
    `197.3 tok/s`), and synthetic `code_edit` rises `+2.54%` (`397.1` to
    `407.2 tok/s`).
- **Coalesced `32 KiB` gap-bridging `F_NOCACHE` streaming (`src/engram_stream.rs`):**
  Bridging page gaps up to `32 KiB` within the `256 KiB` coalesced `pread`
  budget (`VESPERFORGE_ENGRAM_COALESCE_GAP=0` selects the contiguous stock
  control) yields whole-model streaming prefill gains measured by 3-rep
  interleaved `AB / BA / AB` medians under `VESPERFORGE_ENGRAM_STREAM=always`:
  - `Qwen4-35B-A3B` (`16K W=1`, `23.1 GiB`): prefill **`+5.06%`** (`8,054.9` to
    `8,462.5 tok/s`, decode `310.0` to `308.9 tok/s`, `-0.35%`, matching
    output-text `SHA-256` `2edc21ca4747c343`).
  - `Qwen3.8-Flash-Next` (`16K W=1`, `74.4 GiB`): prefill **`+7.38%`**
    (`3,304.4` to `3,548.1 tok/s`, decode `117.3` to `116.9 tok/s`, `-0.32%`,
    matching output-text `SHA-256` `1afff7783e10c3dc`).
- **Daemon admission, GGUF cache integrity and four-family verification:**
  `vesperforge-serve` now calibrates resident memory directly from deduplicated
  native MLX tensor bytes (`vf_text_model_weight_bytes`) after model check,
  computes pre-load lower bounds from mutually exclusive HF/GPTQ and GGUF
  output layouts filtered by the checkpoint's accepted text tensors, binds
  `vesperforge-gguf-affine-v3` cache paths to full-shard content digests
  (`src/weight_digest.rs`), enforces `max_rows >= 2` uniformly before mutating
  any lane across Rust and native C ABI MTP entry points, and verifies all four
  text families at `W=4` plus same-build `W=1` exact lane-0 parity on
  `Qwen3.8-27B` (`09dfa5d3bd626fef`) and `GLM-5.3-Flash` (`fcd90e991bdca312`).

## DeepSeek-V4.1-Flash, same-version 1M curves and five-family verification (`0.0.7`)

Measured on `Apple M5 Ultra (256 GiB)` with the `0.0.7` release binary (`0.0 MiB`
swap delta across all 27 cells, `509.19` to `509.19 MiB`). Whole-model runs
verify output-text `SHA-256` digests. All four batch and cohort C++20 GPU suites
(`tests/native_glm_cohort_prefill.cpp`, `tests/native_glm_batch_mtp.cpp`,
`tests/native_flash_batch_mtp.cpp` and `tests/native_qwen27_batch_mtp.cpp`) plus
the fused-vs-stock, cross-width, chunked, cone, ragged, snapshot and rollback
checks in `tests/native_deepseek41.cpp` (Gates A to F) pass bitwise `0 ULP`
assertions. Standalone scalar FP32 mathematical reference checks in Gate A of
`tests/native_deepseek41.cpp` (`mHC` pre/post/Sinkhorn, `hc_pre`/`hc_post`,
`SwiGLU` clamp, router normalization and `Engram`) use explicit numerical
tolerances (`1e-6` for FP32 references and `1e-2` for BF16-rounded outputs).

- **Same-version `W=1` `8K` to `1M` curves (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`):**
  All seven stops on each model ran on the same `0.0.7` binary (`PP`, `TG` and
  peak `phys_footprint` bound to one receipt, `0.0 MiB` swap delta). Non-monotonic
  decode rate across stops reflects real prompt-dependent 6-gram copy-draft hit
  rates across distinct multi-turn engineering session tails:
  - `Qwen4-35B-A3B` (`8K / 32K / 64K / 128K / 256K / 512K / 1M W=1`):
    PP `9,194.9 / 9,608.9 / 9,421.2 / 8,947.7 / 8,155.4 / 6,939.7 / 5,367.3 tok/s`,
    TG `201.2 / 192.4 / 194.5 / 172.2 / 215.6 / 160.3 / 191.7 tok/s`,
    peak memory `34.6 / 35.6 / 37.9 / 43.8 / 46.7 / 52.5 / 64.0 GiB` (`1M` digest `e78b386b58f1f1c3`).
  - `Qwen3.8-Flash-Next` (`8K / 32K / 64K / 128K / 256K / 512K / 1M W=1`):
    PP `4,912.4 / 5,085.6 / 5,010.8 / 4,842.3 / 4,556.1 / 4,080.7 / 3,431.0 tok/s`,
    TG `120.1 / 123.9 / 124.5 / 118.7 / 111.5 / 103.0 / 129.2 tok/s`,
    peak memory `103.2 / 104.9 / 107.1 / 111.0 / 115.1 / 121.4 / 134.0 GiB` (`1M` digest `0a5e6a543513a874`).
- **`DeepSeek-V4.1-Flash` (`iQ-MLX-3.0bpw`, 40-layer no-draft checkpoint, default flags):**
  Full native GPU model graph (`FP4` packed KV at `890 B/tok`, `1M+` capacity,
  MQA shared-KV attention, NAX tiled indexer, sorted grouped MoE prefill,
  `ContextStore` `8192`-aligned snapshots, built-in `1017` template and DSML
  streaming tool parser). Installed `oMLX 0.8.4` returned `HTTP 404` and did not
  discover or serve this checkpoint. Warmed steady-state results (`0.0 MiB` swap delta):

| Ctx | W | Prefill tok/s | TG tok/s | Peak GiB | Output digest (lane 0) |
| --- | --: | --: | --: | --: | --- |
| 8K | 1 | 745.7 | 18.57 | 207.03 | `ee7bc498fed8247e` |
| 32K | 1 | 764.6 | 18.67 | 207.30 | `44422a2c5ae04e04` |
| 64K | 1 | 755.3 | 17.97 | 207.61 | `5d0f90b1e605934b` |
| 128K | 1 | 718.2 | 17.33 | 207.83 | `1a3eb1002aa2f041` |
| 200K | 1 | 671.8 | 16.62 | 208.52 | `b6b58f4e8529a8c2` |
| 8K | 4 | 859.5 | 42.68 (42.65) | 211.03 | `ee7bc498fed8247e` (matches `W=1`) |
| 200K | 4 | 697.5 | 31.83 (32.00) | 216.45 | `b6b58f4e8529a8c2` (matches `W=1`) |

  - `ContextStore` cold/warm `.seg` restore on a `33,805`-token prompt restored
    `32,768` tokens (`96.9%`) with byte-identical output (`07379f1346870102`,
    `0.0 MiB` swap delta).
  - Live `vesperforge-serve` HTTP `/v1/responses` DSML tool-call verification
    passed end to end.
  - Opt-in `VESPERFORGE_DSV41_CONE=1` measured `+14.00%` `W=1` prefill
    (`363.9` to `414.8 tok/s`) and `+25.54%` `W=4` prefill (`663.4` to
    `832.8 tok/s`, `-1.52 GiB`) at `16K` with matching output digests and remains
    opt-in while chunked cone replay and admission accounting land in the next release.
- **Unified five-family `W=4` and exact-parity verification (`0.0 MiB` swap delta):**
  All five families ran through the unified `W=4` runner recording exact
  `native_tg_active`, per-lane timestamps and per-cell swap deltas. The paired
  `span` figures below come from the `0.0.7` runner's `[min(first_token), max(last_token)]`
  window (equal to the strict interval union when all four decode windows overlap,
  and all subsequent runs compute strict gap-excluded interval unions through
  `tools/bench_guard.py: decode_union_seconds`): `Qwen4-35B-A3B`
  `8K W=4` (`352.4` span / `358.8` active, `37.14 GiB`), `Qwen3.8-Flash-Next`
  `8K W=4` (`191.9` / `194.2` active, `106.48 GiB`), and same-build `W=4 lane 0 == W=1`
  exact parity on `Qwen3.8-27B` (`55.1` / `74.8` active, `19.45 GiB`, `09dfa5d3bd626fef`),
  `GLM-5.3-Flash` (`51.1` / `69.7` active, `175.14 GiB`, `fcd90e991bdca312`) and
  `DeepSeek-V4.1-Flash` (`42.9` / `42.9` active, `206.15 GiB`, `58d0002760264696`).

## Default decoder cone, fused DeepSeek-V4.1 decode, multi-context curves and bundled headers (`0.0.8`)

Measured on `Apple M5 Ultra (256 GiB)` with the `0.0.8` release binary (`0.0 MiB`
swap delta across all 26 curve cells and all 5 Gate 2 exact-parity checks,
`751.0` to `751.0 MiB`). Release validation passed all 7 native C++20 GPU suites
(`native_qwen4_a3b`, `native_flash_compile`, `native_dsv41_gemv`,
`native_dsv41_sparse_split`, `native_deepseek41`, `moss_fp16_nax`,
`native_moss_advance_parity`), all Python harness suites (`tests/` and `tools/`),
and `341/341` Rust release tests under `-D warnings`.

Verification scope in `0.0.8`:
- **Native operator parity (`0 ULP`):** All fused DeepSeek-V4.1 decode kernels
  (`mqa8`, two-pass parallel split sparse attention including the
  `2^24, 1, -2^24` cancellation test across 746 cases, shared-read BF16 `head`
  and grouped `wo_a`, and shared-read `mxfp8` across all 7 shapes and all
  `256 x 256` E4M3/E8M0 codes), the `Qwen4`/`Flash-Next` compiled PLE island
  (`native_flash_compile`), and `MOSS-Image` exact clipping
  (`native_moss_advance_parity`) assert bitwise `0 ULP` parity against stock
  MLX graphs.
- **Whole-model text runs:** CLI and Gate 2 runs verify output-text `SHA-256`
  digests. Gate 2 compares `W=4` lane 0 with one separate `W=1` run under
  `--precision exact` on short prompts (`804` to `1,107` tokens, 64 generated
  tokens) for each of the five model families. Lanes 1 to 3 have no separate
  `W=1` run, and Gate 2 does not cover `W=2` or longer contexts.
- **Opt-in `MOSS-Image` FP16 NAX (`VESPERFORGE_MOSS_FP16_PROJ` / `SDPA`):**
  Evaluated against `--precision exact` with `tools/moss_compare.py` visual
  tolerances (`PSNR >= 35.0 dB`, `RGB8 P99 <= 8`, `MS-SSIM >= 0.98`,
  `nonfinite_pixels == 0`, `laplacian_energy_ratio` in `[0.95, 1.05]`);
  default `--precision auto` remains bitwise identical to `--precision exact`.

- **`DeepSeek-V4.1-Flash` (`iQ-MLX-3.0bpw`, default flags, natural turn-boundary sessions, `0.0 MiB` swap delta):**
  `0.0.8` adds the default decoder cone (`VESPERFORGE_DSV41_CONE=1`), the
  single-stream decode routing fix, `mqa8`, two-pass parallel split sparse
  attention, shared-read BF16 `head`/`wo_a` and `mxfp8` GEMV, and
  `sibling_converge(4096)`. Between the `0.0.7` and `0.0.8` measurements, `200K`
  prefill moves from `671.8` to `1,327.0 tok/s` (`+97.5%` `W=1`) and `697.5` to
  `1,358.5 tok/s` (`+94.8%` `W=4`), and `200K` decode moves from `16.62` to
  `23.41 tok/s` (`+40.9%` `W=1`) and `31.83 (32.00 active)` to
  `50.61 (55.24 active) tok/s` (`+59.0%` union / `+72.6%` active `W=4`). These are
  cross-version measurement differences and not kernel speedups, because the
  load also changed from four equal `204,800`-token prompts to unequal prompts cut
  at natural turn boundaries. The kernel speedup comes from the same-input short
  window: `W=4` exact decode of the Gate 2 prompts rises from `42.9` to
  `78.36 tok/s` (`1.83x`) with the same output digest. Across
  all five `W=4` depths, `130/130` decode ticks run at full width `4`
  (`55.24` to `71.82 tok/s` active), while unequal natural turn-boundary prompt
  lengths (`1,000` to `4,747` token spread) widen the `[first_token, last_token]`
  union window when the shortest lane enters decode before sibling prefill
  finishes. Under default `--precision auto`, lane 0 matches `W=1` output text
  byte for byte at `8K`, `32K` and `64K`, while ragged `W=4` cohorts at `128K`
  and `200K` diverge in `auto` mode. Gate 2 below checks lane 0 under
  `--precision exact` on `813` to `1,062`-token prompts only:

| Ctx | W | Input tokens (natural turn boundaries) | Prefill tok/s | TG union (active) tok/s | Peak GiB | Output digest (lane 0) |
| --- | --: | --- | --: | --: | --: | --- |
| 8K | 1 | `6,116` | 854.6 | 26.79 (26.14) | 207.64 | `1a749a0460027177` |
| 8K | 4 | `6,116 / 9,037 / 8,274 / 9,234` | 952.2 | 31.54 (71.82) | 211.70 | `1a749a0460027177` (matches `W=1`) |
| 32K | 1 | `33,170` | 1,203.7 | 25.63 (25.62) | 207.47 | `b0fa5be99c17df29` |
| 32K | 4 | `33,170 / 31,300 / 33,391 / 34,051` | 1,329.4 | 48.43 (69.92) | 211.95 | `b0fa5be99c17df29` (matches `W=1`) |
| 64K | 1 | `67,916` | 1,271.8 | 24.76 (24.69) | 208.47 | `e662d90e0f6a56a0` |
| 64K | 4 | `67,916 / 63,169 / 64,755 / 65,987` | 1,308.7 | 26.71 (66.77) | 212.28 | `e662d90e0f6a56a0` (matches `W=1`) |
| 128K | 1 | `132,322` | 1,336.6 | 23.69 (23.71) | 209.81 | `21c8d193105db845` |
| 128K | 4 | `132,322 / 131,474 / 130,526 / 133,059` | 1,382.2 | 35.17 (59.81) | 214.58 | `6bdf18da6591f095` (`auto` ragged) |
| 200K | 1 | `199,752` | 1,327.0 | 23.41 (23.37) | 211.45 | `a28e8b6dedae3d28` |
| 200K | 4 | `199,752 / 200,879 / 198,822 / 199,484` | 1,358.5 | 50.61 (55.24) | 216.94 | `9067d28e5521d51f` (`auto` ragged) |

- **`GLM-5.3-Flash` and `Qwen3.8-27B` intermediate scaling curves (`8K` to `128K`, natural turn-boundary sessions):**
  Every Vesperforge cell recorded `0.0 MiB` swap delta. Cached `oMLX` baselines
  ran on the exact same natural-boundary prompts (`oMLX 0.8.5` for all eight
  `Qwen3.8-27B` cells with `0.0 MiB` swap delta, `oMLX 0.8.5` for `GLM-5.3-Flash`
  `8K/32K/64K W=1` and `128K W=4`, and `oMLX 0.8.4` for `GLM-5.3-Flash`
  `8K/32K/64K W=4` and `128K W=1`, where `oMLX` recorded `+1.07` to `+33.31 MiB`
  host swap delta across the 8 `GLM-5.3-Flash` cells):

| Model | Ctx | W | Input tokens | VF PP | oMLX PP | VF TG (active) | oMLX TG (active) | VF GiB | oMLX GiB |
| --- | --- | --: | --- | --: | --: | --: | --: | --: | --: |
| GLM-5.3-Flash | 8K | 1 | `6,980` | 1,574.9 | 2,030.0 | **70.34** | 59.95 | **175.56** | 180.18 |
| GLM-5.3-Flash | 8K | 4 | `6,811..8,170` | **1,652.6** | 1,553.3 | **101.86** (98.05) | 40.27 (88.21) | **176.58** | 180.18 |
| GLM-5.3-Flash | 32K | 1 | `32,594` | 1,851.3 | 2,065.2 | **70.71** | 59.08 | **176.53** | 180.18 |
| GLM-5.3-Flash | 32K | 4 | `32,594..34,714` | **1,937.7** | 1,896.8 | **104.42** (102.64) | 31.34 (87.63) | **177.88** | 180.18 |
| GLM-5.3-Flash | 64K | 1 | `65,632` | 1,924.8 | 1,990.9 | **68.32** | 57.92 | **176.26** | 180.18 |
| GLM-5.3-Flash | 64K | 4 | `64,422..66,600` | 1,951.0 | 2,007.4 | **103.25** (101.69) | 57.41 (89.91) | **179.38** | 182.77 |
| GLM-5.3-Flash | 128K | 1 | `130,914` | 1,907.6 | 2,002.7 | **67.09** | 55.88 | **177.71** | 180.18 |
| GLM-5.3-Flash | 128K | 4 | `129,903..132,210` | 1,933.6 | 1,962.5 | **103.43** (101.81) | 34.59 (73.70) | **182.56** | 187.09 |
| Qwen3.8-27B | 8K | 1 | `7,063` | **1,769.7** | 1,624.8 | **76.02** | 44.98 | **18.21** | 20.18 |
| Qwen3.8-27B | 8K | 4 | `7,063..8,945` | **1,760.4** | 1,446.4 | **94.82** (93.66) | 49.84 (86.30) | **23.00** | 23.46 |
| Qwen3.8-27B | 32K | 1 | `32,758` | **1,571.4** | 1,495.2 | **63.57** | 40.91 | **20.00** | 21.66 |
| Qwen3.8-27B | 32K | 4 | `32,758..33,617` | **1,567.7** | 1,426.9 | **78.72** (78.62) | 35.58 (68.50) | **29.33** | 32.14 |
| Qwen3.8-27B | 64K | 1 | `64,995` | **1,363.0** | 1,299.9 | **60.42** | 37.39 | **22.00** | 23.63 |
| Qwen3.8-27B | 64K | 4 | `64,995..66,467` | **1,358.7** | 1,263.7 | **69.68** (69.69) | 30.46 (56.73) | **37.71** | 42.55 |
| Qwen3.8-27B | 128K | 1 | `131,884` | **1,064.2** | 1,014.3 | **49.03** | 32.14 | **26.29** | 27.83 |
| Qwen3.8-27B | 128K | 4 | `130,556..131,884` | **1,057.8** | 1,004.0 | **54.42** (54.79) | 24.23 (41.36) | **55.00** | 69.66 |

- **`Qwen4` / `Flash-Next` compiled PLE island (`VESPERFORGE_FLASH_COMPILE_ISLAND=1` default, `0 ULP`):**
  Warm interleaved ABBA on `Apple M5 Ultra` (`0.0 MiB` swap delta, matching
  output-text `SHA-256` on every arm) measured `+2.49%` union (`+2.45%` active,
  `352.96` to `361.74 tok/s`) on `Qwen4-35B-A3B 8K W=4`, `+0.80%` union
  (`202.41` to `204.02 tok/s`) on `Qwen3.8-Flash-Next 8K W=4`, and `+0.23%`
  (`211.15` to `211.63 tok/s`) on `Qwen4-35B-A3B 8K W=1`.
- **Opt-in `MOSS-Image` `64x64` prescaled FP16 NAX (`VESPERFORGE_MOSS_FP16_PROJ=1` and `VESPERFORGE_MOSS_FP16_SDPA=1`):**
  Default `--precision auto` stays bitwise identical to `--precision exact`.
  Enabling both opt-in flags on `1024x1024` 50-step runs (`0.0 MiB` swap delta)
  accelerates the studio photograph prompt from `84.72 s` to `70.84 s`
  (`1.196x`, `PSNR 54.22 dB`, `RGB8 P99 2.0`, `MS-SSIM 0.99988`, worst `64x64`
  block `45.11 dB`, `0` fallbacks, gate `PASS`) and a `LoRA`-fused prompt from
  `87.59 s` to `74.94 s` (`1.169x`, `PSNR 51.47 dB`, `RGB8 P99 2.0`,
  `MS-SSIM 0.99972`, gate `PASS`). A high-contrast watercolor prompt drops from
  `85.64 s` to `70.67 s` (`1.212x`) with `PSNR 28.52 dB` when `FP16_SDPA` is
  enabled (while `FP16_PROJ` alone passes at `45.57 dB`, `P99 4.0`,
  `MS-SSIM 0.99978`), so both flags stay explicit opt-ins in `0.0.8`.
- **Unified five-family `--precision exact` Gate 2 (`0.0 MiB` swap delta):**
  All five families passed same-build `W=4` lane 0 == `W=1` output-text
  `SHA-256` parity on `0.0.8` with `804` to `1,107`-token prompts and 64 generated
  tokens for each lane. Only lane 0 has a separate `W=1` run. The union rates come
  from the recorded per-lane timestamps through
  `tools/bench_guard.py: decode_union_tok_s`, which excludes the idle gaps between
  decode windows:
  - `Qwen4-35B-A3B`: `W=4` `158.57` union (`160.22` active), `35.19 GiB`, `d6516590f1ca21da` (`parity = true`).
  - `Qwen3.8-Flash-Next`: `W=4` `91.66` union (`128.26` active), `102.41 GiB`, `7386f1dc92376075` (`parity = true`).
  - `Qwen3.8-27B`: `W=4` `55.56` union (`63.26` active), `19.09 GiB`, `09dfa5d3bd626fef` (`parity = true`).
  - `GLM-5.3-Flash`: `W=4` `55.30` union (`55.35` active), `171.19 GiB`, `fcd90e991bdca312` (`parity = true`).
  - `DeepSeek-V4.1-Flash`: `W=4` `78.36` union (`78.41` active, `1.83x` `0.0.7` `42.9`), `206.85 GiB`, `58d0002760264696` (`parity = true`).
- **Release packaging and security hardening:**
  `tools/release.sh` and `Formula/vesperforge.rb` now bundle Apple MLX `0.32.5`
  runtime Metal headers (`include/mlx/backend/metal/kernels/`, 98 headers) so
  portable and Homebrew builds compile inline NAX kernels without falling back
  to scalar paths, and DeepSeek-V4.1 shard loading pins single-open file
  descriptors across header inspection, Engram I/O and MLX loading with atomic
  snapshot validation.

## Fused DeepSeek-V4.1 MoE and WOA8, 4/4 exact parity, and pinned aligned loaders (`0.0.9`)

Measured on `Apple M5 Ultra (256 GiB)` with the `0.0.9` release binary (`0.0 MiB`
swap delta on every curve cell and every Gate 2 check, with overall host swap
falling from `2,098.5` to `2,074.5 MiB`). Release validation passed all 10 native
C++20 GPU suites (`native_dsv41_moe_fused`, `native_dsv41_gemv`,
`native_deepseek41`, `moss_fp16_nax`, `native_moss_advance_parity`,
`native_flash_compile`, `native_qwen4_a3b`, `native_dsv41_sparse_split`,
`native_gguf_repack`, `native_qwen27_mtp_parity`), both Python harness suites
(`tests/` and `tools/`, 14 tests in `tools/`), and `362/362` Rust release tests
across 25 suites under `-D warnings`.

- **`DeepSeek-V4.1-Flash` (`iQ-MLX-3.0bpw`, default flags, natural turn-boundary sessions, `0.0 MiB` swap delta):**
  `0.0.9` adds the `0 ULP` fused single-stream `moe_routed` kernel, per-shard
  RAII `WOA8` weight folding, and `"warmup": true` active-step metric isolation.
  Across the exact same `8K` to `200K` natural-boundary prompts as `0.0.8`,
  single-stream decode speeds up by `+4.8%` to `+5.9%` (`200K W=1`: `23.41` to
  `24.68 tok/s`), four-stream `200K` prefill rises from `1,358.5` to
  `1,410.6 tok/s`, and peak physical memory drops by `1.06` to `1.58 GiB` at
  every depth. The cross-version four-stream active decode change uses the
  whole-process `native_tg_active` of both versions, with the same window and
  warm-up steps included: `+8.23%`, `+3.48%`, `+3.18%`, `+2.51%` and `+2.72%` at
  `8K`, `32K`, `64K`, `128K` and `200K` (`200K W=4`: `55.24` to `56.74 tok/s`).
  The parenthetical values in the table below are the `timed_native_tg_active`
  rates that `0.0.9` adds (`56.39 tok/s` at `200K`, `127/127` full-width timed
  ticks across all five depths). They exclude warm-up requests and have no
  `0.0.8` counterpart, so do not compare them with the `0.0.8` active column.
  The four-stream `8K` union rate stays flat at `31.54` to `31.50 tok/s`
  (`-0.13%`):

| Ctx | W | Input tokens (natural turn boundaries) | Prefill tok/s | TG union (timed active) tok/s | Peak GiB | Output digest (lane 0) |
| --- | --: | --- | --: | --: | --: | --- |
| 8K | 1 | `6,116` | 872.2 | 28.37 (28.37) | 206.40 | `1a749a0460027177` |
| 8K | 4 | `6,116 / 9,037 / 8,274 / 9,234` | 951.7 | 31.50 (77.74) | 210.64 | `1a749a0460027177` (matches `W=1`) |
| 32K | 1 | `33,170` | 1,212.0 | 26.90 (26.90) | 206.37 | `b0fa5be99c17df29` |
| 32K | 4 | `33,170 / 31,300 / 33,391 / 34,051` | 1,331.4 | 49.56 (72.25) | 210.87 | `b0fa5be99c17df29` (matches `W=1`) |
| 64K | 1 | `67,916` | 1,295.4 | 25.96 (25.96) | 207.35 | `e662d90e0f6a56a0` |
| 64K | 4 | `67,916 / 63,169 / 64,755 / 65,987` | 1,393.3 | 26.94 (68.70) | 211.05 | `e662d90e0f6a56a0` (matches `W=1`) |
| 128K | 1 | `132,322` | 1,351.7 | 24.87 (24.87) | 208.51 | `21c8d193105db845` |
| 128K | 4 | `132,322 / 131,474 / 130,526 / 133,059` | 1,446.0 | 35.70 (61.01) | 213.36 | `6bdf18da6591f095` (`auto` ragged) |
| 200K | 1 | `199,752` | 1,333.0 | 24.68 (24.68) | 210.14 | `a28e8b6dedae3d28` |
| 200K | 4 | `199,752 / 200,879 / 198,822 / 199,484` | 1,410.6 | 52.10 (56.39) | 215.36 | `9067d28e5521d51f` (`auto` ragged) |

- **Unified five-family `4/4`-lane `--precision exact` Gate 2 (`0.0 MiB` swap delta):**
  `0.0.9` removes the batched-prefill exception for `DeepSeek-V4.1-Flash` under
  `--precision exact` so all five model families follow the same single-lane
  exact prefill and row-exact batched decode contract. All `20/20` lanes across
  the five families matched their separate `W=1` outputs on `799` to
  `1,107`-token prompts (64 generated tokens per lane, union rates from
  `tools/bench_guard.py: decode_union_tok_s`). The automatic comparison and the
  digests below use the first 16 hexadecimal digits of the output text
  `SHA-256`. Single-lane exact prefill staggers the lanes on these short
  prompts, so few decode ticks ran at full width `4`: `0` for `Qwen4-35B-A3B`,
  `34` for `Qwen3.8-Flash-Next`, `0` for `Qwen3.8-27B`, `0` for `GLM-5.3-Flash`
  and `63` for `DeepSeek-V4.1-Flash`. For three families this check covers
  narrower batched decode widths only:
  - `Qwen4-35B-A3B`: `W=4` `161.23` union (`197.62` timed active), `36.24 GiB`, `4/4` match (`d6516590f1ca21da`, `5a9ef4ae8c8acb1f`, `22b4b7e82f43b4f5`, `228dd26be33418fe`).
  - `Qwen3.8-Flash-Next`: `W=4` `101.47` union (`169.29` timed active), `102.65 GiB`, `4/4` match (`7386f1dc92376075`, `4a5709f3e0acf506`, `d9b8fd09ee6e76dc`, `7b2ebd5ab907ea78`).
  - `Qwen3.8-27B`: `W=4` `55.41` union (`63.02` timed active), `19.24 GiB`, `4/4` match (`09dfa5d3bd626fef`, `c338fa93251939d4`, `00fa79d8406c4dae`, `a5b3c36de7fe97e2`).
  - `GLM-5.3-Flash`: `W=4` `55.44` union (`55.45` timed active), `172.98 GiB`, `4/4` match (`fcd90e991bdca312`, `8c090af85edbef7d`, `bbd10f662b21a5db`, `daa7704534ce3cec`).
  - `DeepSeek-V4.1-Flash`: `W=4` `30.86` union (`79.26` timed active, single-lane exact prefill), `205.62 GiB`, `4/4` match (`58d0002760264696`, `bf4736948fd1f324`, `71be85e368e34aca`, `64c726470199831e`).
  - Long-context `128K` `DeepSeek-V4.1-Flash` `--precision exact` check (`130,526`
    to `133,059` tokens, `0.0 MiB` swap delta): all four lanes matched their
    separate `W=1` outputs byte for byte (`21c8d193105db845`, `e3523b435c6c8c5c`,
    `90c3065e76d05e38`, `27c738d6bec7c29e`), with `W=1` at `24.81 tok/s`
    (`208.67 GiB`) and `W=4` at `59.57 tok/s` timed active (`127` full-width
    ticks, `209.07 GiB`). This check ran on a candidate build with the same
    algorithms before the release was sealed, not on the final `0.0.9` package.
- **Loader, streaming and watchdog hardening:**
  `PinnedSource` and `PinnedFdReader` keep open file descriptors pinned across
  header parsing, tensor materialization, streaming reads and snapshot
  validation with `fstat` and unlink-triggered `SHA-256` verification. On macOS,
  large-shard SafeTensors loads, weight digests and `WOA8` source reads use
  16 KiB-aligned `F_NOCACHE` I/O to avoid double-buffering weights in the OS
  page cache. GGUF streaming cache misses load backbone tensors directly from
  pinned shards without materializing PLE tables. `tools/bench_guard.py` tracks
  process-group peak physical footprint (`<= 218 GiB`) and host swap (`0.0 MiB`)
  until every process in the group exits.

## Lossless DeepSeek-V4.1 copy drafting, W=4 fused MoE, and staged GLM indexer (`0.0.10`)

Measured on `Apple M5 Ultra (256 GiB)` with the benchmark binary built from the
`0.0.10` release commit (`sha256: af544befbffbfc7aed0f87d4b97701345aeda0ffc901303067fb6fa7038f9558`,
`0.0 MiB` swap delta on every curve cell and Gate 2 check, with overall host
swap falling from `2,018.5` to `1,986.5 MiB`). Release validation passed all 12
native C++20 GPU suites (`native_dsv41_moe_fused`, `native_dsv41_gemv`,
`native_deepseek41`, `moss_fp16_nax`, `native_moss_advance_parity`,
`native_flash_compile`, `native_qwen4_a3b`, `native_dsv41_sparse_split`,
`native_glm_prefill`, `native_glm_cohort_prefill`, `native_gguf_repack`,
`native_qwen27_mtp_parity`), both Python suites (`tests/` and `tools/`, 16
tests in `tools/`), and all 25 Rust release test suites under `-D warnings`.

- **`DeepSeek-V4.1-Flash` (`iQ-MLX-3.0bpw`, default flags, natural turn-boundary sessions, `0.0 MiB` swap delta):**
  `0.0.10` enables lossless single-stream n-gram copy drafting (`K=3`, 3-gram
  over a bounded 128K-token ring, 1.5 MiB host overhead per lane) and
  barrier-free `W=2..4` fused `w1 + w3 + SwiGLU` routed MoE by default. Because
  each `K=3` verify step evaluates up to four rows, it hits the same `W=2..4`
  fused MoE kernel and stays inside the `M <= 4` fast-kernel boundary. Across
  the exact same `8K` to `200K` natural-boundary prompts as `0.0.9`,
  single-stream decode speeds up by `+97.4%` at `8K` (`28.37` to `56.01 tok/s`),
  `+27.3%` at `32K` (`26.90` to `34.24 tok/s`), `+41.1%` at `64K` (`25.96` to
  `37.05 tok/s`), `+1.6%` at `128K` (`24.87` to `25.41 tok/s`) and `+15.1%` at
  `200K` (`24.68` to `28.41 tok/s`), with full 64-hex text `SHA-256` matching
  `0.0.9` at every depth. Four-stream timed active decode (`127/127` full-width
  ticks at every depth) increases across all five depths (`77.74` to
  `80.45 tok/s` at `8K`, `72.25` to `74.19` at `32K`, `68.70` to `70.83` at
  `64K`, `61.01` to `62.15` at `128K` and `56.39` to `57.99` at `200K`):

| Ctx | W | Input tokens (natural turn boundaries) | Prefill tok/s | TG union (timed active) tok/s | Peak GiB | Output digest (lane 0, full 64-hex prefix) |
| --- | --: | --- | --: | --: | --: | --- |
| 8K | 1 | `6,116` | 871.2 | 56.00 (56.01) | 206.39 | `1a749a0460027177` (`2.29 tok/step`) |
| 8K | 4 | `6,116 / 9,037 / 8,274 / 9,234` | 961.9 | 32.09 (80.45) | 210.57 | `1a749a0460027177` (64-hex match `W=1`) |
| 32K | 1 | `33,170` | 1,214.0 | 34.24 (34.24) | 206.37 | `b0fa5be99c17df29` (`1.35 tok/step`) |
| 32K | 4 | `33,170 / 31,300 / 33,391 / 34,051` | 1,328.5 | 50.31 (74.19) | 210.79 | `b0fa5be99c17df29` (64-hex match `W=1`) |
| 64K | 1 | `67,916` | 1,294.7 | 37.05 (37.05) | 207.24 | `e662d90e0f6a56a0` (`1.61 tok/step`) |
| 64K | 4 | `67,916 / 63,169 / 64,755 / 65,987` | 1,396.0 | 27.18 (70.83) | 211.01 | `e662d90e0f6a56a0` (64-hex match `W=1`) |
| 128K | 1 | `132,322` | 1,350.6 | 25.41 (25.41) | 208.58 | `21c8d193105db845` (`1.09 tok/step`) |
| 128K | 4 | `132,322 / 131,474 / 130,526 / 133,059` | 1,438.9 | 35.97 (62.15) | 213.46 | `6bdf18da6591f095` (`auto` ragged) |
| 200K | 1 | `199,752` | 1,332.9 | 28.40 (28.41) | 210.05 | `a28e8b6dedae3d28` (`1.31 tok/step`) |
| 200K | 4 | `199,752 / 200,879 / 198,822 / 199,484` | 1,398.0 | 53.24 (57.99) | 215.70 | `9067d28e5521d51f` (`auto` ragged) |

- **Raw `u32` token ID parity vs FP32 logits `0 ULP` parity (`0.0.10` final binary, `0.0 MiB` swap delta):**
  On the final `0.0.10` binary via `VESPERFORGE_BATCH_COMPARE_FD` (comparing
  every raw `u32` token ID per lane without decoding special tokens):
  - `DeepSeek-V4.1-Flash` `8K W=1` (`256` tokens): `VESPERFORGE_DSV41_COPY_DRAFT_K=0`
    (`27.81 tok/s`) vs default `K=3` + fused MoE (`56.40 tok/s`, `+102.8%`, `63`
    draft steps, `145` accepted tokens, `2.330 tok/step`) matched `256/256` raw
    `u32` token IDs identically.
  - `DeepSeek-V4.1-Flash` `8K W=4` (`4 x 128 = 512` tokens, `127/127` full-width
    ticks): `VESPERFORGE_DSV41_MOE_FUSED_BATCH=0` (`77.69` timed active) vs
    default (`80.52` timed active, `+3.64%`) matched all `512/512` raw `u32`
    token IDs identically.
  - `DeepSeek-V4.1-Flash` `128K` `--precision exact` (`130,526` to `133,059`
    tokens, `4 x 128` tokens): all four lanes matched their separate `W=1` raw
    `u32` token ID sequences identically on the final `0.0.10` binary, with
    `W=4` at `62.22 tok/s` timed active (`127/127` full-width ticks,
    `209.44 GiB`) and `W=1` at `29.72 tok/s` (`0.0 MiB` swap).
  - Full-row FP32 logits bit-for-bit (`0 ULP`) parity for both `forward_verify_step`
    and `W=2..4` fused MoE is verified on synthetic `mini_4` weights in
    `tests/native_deepseek41.cpp` and `tests/native_dsv41_moe_fused.cpp`.
- **Unified five-family `4/4`-lane `--precision exact` raw `u32` Gate 2 (`0.0.10` final binary, `0.0 MiB` swap delta):**
  All `20/20` lanes (`128` generated tokens per lane, `2,560` raw `u32` token
  IDs total) matched their separate `W=1` raw `u32` token ID sequences
  identically on the final `0.0.10` binary:
  - `Qwen4-35B-A3B`: `W=4` `165.50` union (`166.37` timed active, `ticks=[0, 508, 0, 0, 0]`, `34.74 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-Flash-Next`: `W=4` `101.84` union (`114.45` timed active, `ticks=[0, 254, 127, 0, 0]`, `100.38 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-27B`: `W=4` `87.88` union (`94.80` timed active, `ticks=[0, 8, 12, 0, 119]`, `17.39 GiB`), `4/4` raw `u32` match.
  - `GLM-5.3-Flash`: `W=4` `63.03` union (`67.85` timed active, `ticks=[0, 254, 127, 0, 0]`, `172.57 GiB`), `4/4` raw `u32` match.
  - `DeepSeek-V4.1-Flash`: `W=4` `61.12` union (`84.40` timed active, `ticks=[0, 0, 0, 0, 127]`, `203.79 GiB`), `4/4` raw `u32` match.
- **`GLM-5.3-Flash` (`0.0.10` staged pool-key indexer NAX kernel, `0.0 MiB` swap delta):**
  `0.0.10` stages `64x128` BF16 pool-key tiles once in threadgroup memory inside
  the long-context sparse indexer (`native/vendor/omlx_glm/indexer_nax.hpp`,
  reducing `mla_score` by `16.1%` at `64K` and `12.0%` to `15.4%` in
  `tests/native_glm_prefill.cpp`) and removes dead prefill paths. On the
  natural turn-boundary fixtures, `8K W=1` prefill rises from `1,574.9` to
  `1,616.4 tok/s` (`72.52 tok/s` decode, `176.65 GiB`), `64K W=1` hits
  `1,925.5 tok/s` (`67.51` decode, `176.83 GiB`), `128K W=1` hits
  `1,916.4 tok/s` (`66.47` decode, `177.72 GiB`), `200K W=1` runs at
  `1,874.4 tok/s` (`64.58` decode, `178.55 GiB`) and `200K W=4` rises to
  `1,921.7 tok/s` prefill and `89.53 tok/s` union decode (`89.72` timed active,
  `185.55 GiB`, lane 0 digest matches `W=1`).

## Vectorized GLM transition-band indexer and FP16/multi-bit PLE streaming (`0.0.12`)

All measurements below ran on the benchmark binary built from the `0.0.12` release commit (`sha256: ccf9bf90bdc660f7572c43d9aee7f75bb1fb7186dbf441f666d72b839142df50`)
with `0.0 MiB` swap delta per run (`-16.0 MiB` net host swap across the full
verification sweep) and `oMLX` healthy before and after.

- **`GLM-5.3-Flash` vectorized transition-band sparse indexer (`native/glm53.hpp`):**
  Batching short-context (`past < 8192`) sparse indexer scoring in a single
  tiled launch removes per-8-row dispatch overhead on early prefill chunks
  while matching stock exact scores bit for bit (`0 ULP` in
  `tests/native_glm_cohort_prefill.cpp` up to `4096` rows). On natural
  turn-boundary engineering sessions on Apple M5 Ultra (`256 GiB`):

| Context | W | Prompt tokens | Prefill tok/s | TG union (timed active) | Peak GiB | Lane 0 digest |
| --- | --: | --- | --: | --: | --: | --- |
| 8K | 1 | `6,980` | **1,815.0** (`+12.3%` vs `0.0.10`) | 72.46 (72.47) | 176.49 | `40ac5934ce9bc3b4` |
| 32K | 1 | `32,594` | **1,951.3** (`+6.7%` vs `0.0.10`) | 70.02 (70.03) | 176.60 | `36b8f06d56c196c2` |
| 64K | 1 | `65,632` | **1,969.5** (`+2.3%` vs `0.0.10`) | 67.49 (67.50) | 177.11 | `3b4a97454db44b0a` |
| 128K | 1 | `130,914` | **1,940.4** (`+1.3%` vs `0.0.10`) | 68.05 (68.06) | 177.90 | `afcaf10b99d2d352` |
| 200K | 1 | `197,774` | **1,906.3** (`+1.7%` vs `0.0.10`) | 64.76 (64.77) | 178.89 | `06406759e6fe6139` |
| 200K | 4 | `197,774 / 180,672 / 194,868 / 187,052` | **1,936.1** (`+0.8%` vs `0.0.10`) | **96.52** (96.94) | 185.70 | `06406759e6fe6139` (`W=1` match) |

- **SafeTensors `FP16` and multi-bit affine PLE SSD (`F_NOCACHE`) streaming (`src/ple.rs`, `native/ple.hpp`):**
  SafeTensors PLE streaming now accepts all divisible affine layouts
  (`2/3/4/5/6/8`-bit x `g32/g64/g128`) with either `BF16` or `FP16` group
  scales/biases, with per-layer dtype latching across shards and exact
  `FP16 -> BF16` round-to-nearest-even conversion (`65,536/65,536` bit patterns
  and `24/24` streamed layouts verified `0` diff against GPU `mx::astype` in
  `tests/native_flash_ple.cpp`, plus partial-layer streaming verified `0 ULP`
  in `tests/native_engram_stream.cpp`).
  - **Apple M5 Max (`64 GiB`, Hugging Face `chimpanzeetaxidriver/Qwen4-35B-A3B-oQ4e-fp16-mtp`, `F16` scales, short prompt, `64` tokens, `--precision exact`):**
    `VESPERFORGE_ENGRAM_STREAM=never` (`33.26 GiB` physical peak, `32.33 GiB`
    MLX peak, `ple_packed_decode_calls=63`) vs `always` (`21.41 GiB` physical
    peak, **`-11.85 GiB`**, `20.59 GiB` MLX peak, **`-11.74 GiB`**,
    `ple_packed_decode_calls=0`, `0.0 MiB` swap) matched all `64/64` raw `u32`
    token IDs identically (`sha256: 3a496191cf2a4142`).
  - **Apple M5 Ultra (`256 GiB`, `Qwen4-35B-A3B` `BF16` 4-bit PLE, short prompt, `64` tokens, `--precision exact`):**
    `never` (`33.43 GiB` physical peak, `32.52 GiB` MLX peak,
    `ple_packed_decode_calls=63`) vs `always` (`21.57 GiB` physical peak,
    **`-11.86 GiB`**, `20.59 GiB` MLX peak, **`-11.93 GiB`**,
    `ple_packed_decode_calls=0`, `0.0 MiB` swap) matched all `64/64` raw `u32`
    token IDs identically.

- **Unified five-family `4/4`-lane `--precision exact` raw `u32` Gate 2 (`0.0.12` final binary, `0.0 MiB` swap delta):**
  All `20/20` lanes (`128` generated tokens per lane, `2,560` raw `u32` token
  IDs total) matched their separate `W=1` raw `u32` token ID sequences
  identically on the final `0.0.12` binary:
  - `Qwen4-35B-A3B`: `W=4` `201.39` union (`212.34` timed active, `ticks=[0, 254, 127, 0, 0]`, `34.85 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-Flash-Next`: `W=4` `148.75` union (`174.55` timed active, `ticks=[0, 20, 24, 0, 110]`, `100.50 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-27B`: `W=4` `90.05` union (`97.37` timed active, `ticks=[0, 8, 12, 0, 119]`, `17.39 GiB`), `4/4` raw `u32` match.
  - `GLM-5.3-Flash`: `W=4` `63.13` union (`67.94` timed active, `ticks=[0, 254, 127, 0, 0]`, `172.42 GiB`), `4/4` raw `u32` match.
  - `DeepSeek-V4.1-Flash`: `W=4` `61.21` union (`84.43` timed active, `ticks=[0, 0, 0, 0, 127]`, `203.72 GiB`), `4/4` raw `u32` match.

## Simdgroup sparse QSA prefill and tiled 1M decode selection (`0.0.13`)

All measurements below ran on the benchmark binary built from the `0.0.13`
release commit with `0.0 MiB` swap delta per cell (`-24.07 MiB` net host swap
across Tier 3 validation and `-8.0 MiB` across the full curve sweep) and `oMLX`
healthy before and after. Release validation passed 23 explicit native C++20 GPU
test invocations (`native_dsv41_moe_fused`, `native_dsv41_gemv`,
`native_deepseek41`, `moss_fp16_nax`, `native_moss_advance_parity`,
`native_flash_compile`, `native_qwen4_a3b`, `native_dsv41_sparse_split`,
`native_glm_prefill`, `native_glm_cohort_prefill`,
`native_glm_cohort_prefill_hc`, `native_gguf_repack`, `native_flash_ple`,
`native_engram_stream`, `native_qwen27_batch_mtp`, `native_qwen27_mtp_parity`,
`native_attention_qsa_simdgroup`, `native_qsa_policy_metal`,
`native_1m_qsa_turbo`, `native_flash_batch_mtp_qsa`,
`native_flash_batch_mtp_wide_qsa`, `native_flash_qwen`,
`native_decode_jit_prewarm`), both Python suites (`tests/` and `tools/`, 16
tests in `tools/`), and all 25 Rust release test suites under `-D warnings`.

- **Two-stage tiled `1M` QSA decode selection (`native/qsa_block_keys.hpp`, `native/flash_batch_qsa.hpp`):**
  Contexts above `32,768` QSA blocks (`>131,072` tokens) switch from a single
  threadgroup per row to `8,192`-block parallel tiles (`TG=512`, up to `64`
  tiles covering `2M` tokens) followed by an exact merge kernel, while contexts
  at or below `32,768` blocks keep the single-stage `TG=1024` kernel. In
  isolated `1M` single-stream ablation without MTP or copy drafting (`0 ULP`
  raw `u32` parity, `+0.00 GiB` MLX memory), decode rises by `+36.8%` on
  `Qwen4-35B-A3B` (`89.60` to `122.58 tok/s`) and `+43.5%` on
  `Qwen3.8-Flash-Next` (`67.91` to `97.44 tok/s`). Across the full default
  `8K` to `1M` scaling curves on Apple M5 Ultra (`256 GiB`, same release build,
  sparse lockstep warmup, `0.0 MiB` swap delta per cell, `1M W=4` from Tier 3
  on the same commit. `8K` to `512K` use exact power-of-two lengths
  `8,192..524,288` as a paired-baseline exception to match the cached `oMLX`
  and `inferd` curve stops, and `W=4` `Lane 0 digest` values reflect `--precision auto`
  ragged cohort prefill):

### `Qwen4-35B-A3B` (`8K` to `1M`, `0.0.13` release build)

| Context | W | Input tokens | Prefill tok/s | TG union (timed active) | Peak GiB | Lane 0 digest |
| --- | --: | --: | --: | --: | --: | --- |
| 8K | 1 | `8,192` | 10,034.2 | 211.91 (213.72) | 35.13 | `02e3b1eb04c3bc60` |
| 32K | 1 | `32,768` | 9,779.8 | 198.41 (199.97) | 35.79 | `90e3f2fffd5fb285` |
| 64K | 1 | `65,536` | 9,504.4 | 202.05 (205.38) | 38.08 | `018218c32e21045d` |
| 128K | 1 | `131,072` | 8,988.7 | 204.58 (212.63) | 44.08 | `cdf187347ffb7b43` |
| 256K | 1 | `262,144` | 8,171.2 | 276.16 (294.36) | 46.91 | `7f984cbbb805cb79` |
| 512K | 1 | `524,288` | 6,949.5 | 198.91 (208.26) | 52.58 | `7c63b4e8f8b648c3` |
| 1M | 1 | `1,040,000` | 5,371.1 | **240.74** (262.17) | 63.95 | `e78b386b58f1f1c3` |
| 8K | 4 | `8,192` | 9,913.2 | 358.26 (361.51) | 37.27 | `c16e8fc10101a1dc` |
| 32K | 4 | `32,768` | 9,739.7 | 357.60 (361.89) | 39.81 | `859d7b824d952d2e` |
| 64K | 4 | `65,536` | 9,470.9 | 352.68 (359.66) | 44.22 | `018218c32e21045d` |
| 128K | 4 | `131,072` | 8,950.8 | 351.31 (361.54) | 53.37 | `0d4970d915079335` |
| 256K | 4 | `262,144` | 7,924.7 | 318.71 (331.68) | 64.16 | `257ac23626bb7687` |
| 512K | 4 | `524,288` | 6,477.6 | 315.86 (329.70) | 86.92 | `053cecf794553f41` |
| 1M | 4 | `1,040,000` | 4,869.9 | **285.85** (309.96) | 131.69 | `e78b386b58f1f1c3` |

### `Qwen3.8-Flash-Next` (`8K` to `1M`, `0.0.13` release build)

| Context | W | Input tokens | Prefill tok/s | TG union (timed active) | Peak GiB | Lane 0 digest |
| --- | --: | --: | --: | --: | --: | --- |
| 8K | 1 | `8,192` | 5,179.6 | 121.74 (122.31) | 103.41 | `e245b12b18f2d326` |
| 32K | 1 | `32,768` | 5,101.6 | 123.67 (124.72) | 105.06 | `2b735595a84e3ce2` |
| 64K | 1 | `65,536` | 5,018.9 | 124.36 (125.13) | 107.25 | `c42a3da877d86070` |
| 128K | 1 | `131,072` | 4,845.1 | 123.37 (124.37) | 111.48 | `a14aec58cf698473` |
| 256K | 1 | `262,144` | 4,556.9 | 121.47 (122.33) | 114.83 | `bf91f6e46eb8239a` |
| 512K | 1 | `524,288` | 4,081.5 | 121.29 (122.73) | 121.52 | `0a038cc725311dda` |
| 1M | 1 | `998,000` | 3,433.1 | **156.00** (159.49) | 133.77 | `0a5e6a543513a874` |
| 8K | 4 | `8,192` | 4,723.3 | 203.86 (204.86) | 105.77 | `7cc4e2add169c08c` |
| 32K | 4 | `32,768` | 4,694.6 | 199.10 (200.32) | 108.42 | `ef147b1202c134eb` |
| 64K | 4 | `65,536` | 4,620.2 | 194.34 (196.01) | 113.14 | `43d74a7790e95fcc` |
| 128K | 4 | `131,072` | 4,475.2 | 184.83 (186.82) | 121.57 | `5115d9d4f64f365c` |
| 256K | 4 | `262,144` | 4,226.0 | 183.75 (186.71) | 134.75 | `f9d65939fe1d6d6c` |
| 512K | 4 | `524,288` | 3,812.6 | 171.72 (176.22) | 161.64 | `41efe25ed4a2a789` |
| 1M | 4 | `998,000` | 3,236.9 | **161.06** (169.64) | 210.12 | `0a5e6a543513a874` |

  Note on `Qwen3.8-Flash-Next 1M W=4` memory: the earlier `180.38 GiB` figure
  came from a pre-`0.0.3` policy that unconditionally mmapped the `29.12 GiB`
  per-layer embedding tables on multi-stream hosts under `384 GiB`. Since
  `0.0.3`, `StreamMode::Auto` keeps those tables resident while headroom stays
  below the `240 GiB` recommended ceiling (`210.12 GiB` physical peak,
  `202.30 GiB` MLX peak, `0.0 MiB` swap) to preserve full `3,236.9 tok/s`
  prefill and `169.64 tok/s` active decode, and automatically streams or evicts
  back to `~180.7 GiB` under memory pressure or with
  `VESPERFORGE_ENGRAM_STREAM=always`.

- **Simdgroup sparse QSA prefill on non-NAX Apple silicon and M5 short appends (`native/qsa_native.hpp`, `native/qsa_block_keys.hpp`, `src/session_cache.rs`):**
  - **Apple M4 (`16 GiB`, non-NAX):** Replacing the gathered per-query sparse
    fallback with a `simdgroup_matrix<float, 8, 8>` kernel accelerates the QSA
    sparse attention operator by `13.25x` at `8K` and `12.26x` at `24K`
    (`max_abs = 0.000122`, deterministic `0 ULP` self-consistency, lifting a
    synthetic 40-layer `24K` pass from `189.2` to `429.3 tok/s`). Non-NAX
    hosts use context-snapshot epoch `v2-non-nax` (leaving M5 `v1` snapshots
    unchanged).
  - **Apple M5 Max (`64 GiB`, NAX):** Switching `qsa_block_keys` prefill
    scoring to unified `float8x8` improves scoring by `0.77%` to `3.42%` bit
    for bit, and routing short `2` to `31`-row sparse appends at `64K` through
    NAX accelerates those appends by `1.30x` to `3.86x`.

- **Unified five-family `4/4`-lane `--precision exact` raw `u32` Gate 2 (`0.0.13` benchmark binary, `0.0 MiB` swap delta):**
  All `20/20` lanes (`128` generated tokens per lane, `2,560` raw `u32` token
  IDs total) matched their separate `W=1` raw `u32` token ID sequences
  identically:
  - `Qwen4-35B-A3B`: `W=4` `201.46` union (`212.31` timed active, `ticks=[0, 254, 127, 0, 0]`, `35.01 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-Flash-Next`: `W=4` `165.67` union (`198.28` timed active, `ticks=[0, 20, 24, 0, 110]`, `100.66 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-27B`: `W=4` `89.92` union (`97.21` timed active, `ticks=[0, 8, 12, 0, 119]`, `17.38 GiB`), `4/4` raw `u32` match.
  - `GLM-5.3-Flash`: `W=4` `63.00` union (`67.79` timed active, `ticks=[0, 254, 127, 0, 0]`, `172.41 GiB`), `4/4` raw `u32` match.
  - `DeepSeek-V4.1-Flash`: `W=4` `61.61` union (`84.43` timed active, `ticks=[0, 0, 0, 0, 127]`, `203.80 GiB`), `4/4` raw `u32` match.

## M5 NAX sparse prefill scoring, block Hadamard `oQ4h` and non-64 MoE prefill (`0.0.14`)

All measurements below ran on the `0.0.14` release binary on Apple M5 Ultra
(`256 GiB`, `0.0 MiB` host swap delta across every cell and suite), after
passing `32` explicit native C++20 GPU test invocations (including `native_oqh_fwht`,
`native_1m_qsa_turbo --prefill --tiled` under both default TF32 and
`MLX_ENABLE_TF32=0`, `native_flash_batch_qsa`, `native_flash_batch_mtp seg`, and
`native_flash_prefill_moe` reuse/verify/rows checks), both Python suites
(`tests/` and `tools/`), and all `25` Rust release test suites under `-D warnings`.

- **M5 NAX sparse QSA prefill index scoring (`native/qsa_block_keys.hpp`, `native/qsa_native.hpp`, `src/session_cache.rs`):**
  On M5 NAX GPUs with TF32 enabled, QSA prefill block scoring above `2,051`
  tokens runs a TF32 NAX matrix kernel that is bit-exact (`0 ULP`) against stock
  `mx::matmul` (`0/266,240,000` element mismatches at `1,024 x 260,000`), replacing
  the FP32 simdgroup scorer used in `0.0.13`. Because TF32 rounding can alter
  near-tie block order relative to `0.0.13`, greedy outputs on prompts longer
  than `2,051` tokens may differ from `0.0.13` while remaining deterministic and
  reproducible within `0.0.14`. Context snapshots isolate this dialect under
  epoch `v2-nax` (legacy `v1` snapshots miss cleanly and rewrite under `v2-nax`).
  Setting `MLX_ENABLE_TF32=0` restores the `0.0.13` FP32 simdgroup scorer: on
  real `Qwen4-35B-A3B` `8K W=4` (`128` tokens per lane), `0.0.13` and `0.0.14`
  under `MLX_ENABLE_TF32=0` matched across all `4/4` lanes and `512/512` raw
  `u32` token IDs (`380.08` vs `379.17 tok/s`, `PP 9,962.2` vs `9,969.9 tok/s`,
  `0.0 MiB` swap).
- **Block Hadamard `oQ4h` Phase 3a and Phase 2 (`src/oqh.rs`, `native/oqh_fwht.hpp`, `native/flash_decode_moe.hpp`, `native/flash_prefill_seg.hpp`):**
  Loads and accelerates MLX checkpoints with `"omlx_oqh"` version 1 block
  Walsh-Hadamard rotated routed experts (5-bit and 6-bit packed kernels, `g32`
  to `g128`, decoupled down-projection geometry, and multi-profile prefill
  prewarm). On real Hugging Face `pedroberaldo/Qwen4-35B-A3B-oQ4h-fp16-mtp`
  (`33.6 GiB`, `0.0 MiB` swap), Phase 2 lifts `8K W=1` (`256` tokens) from
  `128.66` to `160.19 tok/s` (`+24.5%`, active `128.80` to `160.43`), lifts
  `8K W=4` (`128` tokens) from `319.00` to `372.86 tok/s` (`+16.9%`, active
  `321.22` to `375.92`), lifts steady prefill by `+6.3%` to `+6.9%` (`9,287.5`
  to `9,869.5` at `W=1`, `9,172.3` to `9,807.9` at `W=4`), and cuts first-request
  cold prefill latency penalty from `+1,160 ms` (`W=1`) and `+640 ms` (`W=4`) to
  `+26.6 ms` and `+28.4 ms`, with `4/4` raw `u32` parity. On non-rotated `oQ4e`
  `8K` interleaved ABBA runs, `Flash-Next` decode is unchanged (`+0.20%` at `W=1`,
  `0.00%` at `W=4`), `Qwen4-35B-A3B` `W=4` is within noise (`-0.57%`), and
  `Qwen4-35B-A3B` `W=1` shows an unattributed `-0.56%` decode residual (`164.50`
  to `163.58 tok/s`) offset in wall time by the `+0.9%` prefill gain.
- **Non-64-aligned MoE prefill and sparse prewarm (`native/flash_prefill_moe.hpp`, `native/flash_batch_qsa.hpp`, `native/qsa_block_keys.hpp`):**
  Relaxes `flash_prefill_moe` to cover non-64-aligned row counts above `1,024`
  (`0 ULP` raw parity) and extends load-time sparse prewarm. Warm process load
  time stays flat (`Qwen4-35B-A3B` `1.939` to `1.957s`, `Qwen3.8-Flash-Next`
  `12.119` to `12.240s`, `+0.00 GiB` MLX peak), `Flash-Next` first-request TTFT
  drops by `21` to `28 ms`, and `3,438`-token non-power-of-two prefill improves
  by `+6.3%` cold / `+9.1%` warm on `Qwen4-35B-A3B` and `+12.1%` cold / `+12.5%`
  warm on `Qwen3.8-Flash-Next`.
- **Same-version `0.0.14` scaling curves (`8K` to `1M` plus non-power-of-two `3,438` and `23,918` checkpoints, `0.0 MiB` swap delta per cell):**
  `8K` to `512K` use exact power-of-two lengths `8,192..524,288` to stay paired
  with the cached `oMLX` and `inferd` curve stops, while `3,438` and `23,918`
  verify non-power-of-two prompt lengths. Single-session `W=1` decode swings
  between `0.0.13` and `0.0.14` (such as `Qwen4 8K W=1` `211.91` to `293.61` and
  `Flash-Next 1M W=1` `156.00` to `146.52`, where verified tick count moved from
  `33` to `35` on identical greedy output text) reflect single-prompt speculative
  draft trajectory variance rather than decode-kernel speedup or regression.

### `Qwen4-35B-A3B` (`3,438` to `1M`, `0.0.14` release build)

| Context | W | Input tokens | Prefill tok/s | TG union (timed active) | Peak GiB | Lane 0 digest |
| --- | --: | --: | --: | --: | --: | --- |
| 3438 | 1 | `3,438` | 10,002.1 | 241.29 (243.53) | 35.06 | `b7ef8afa5386da89` |
| 8K | 1 | `8,192` | 10,110.9 | 293.61 (295.70) | 35.06 | `3247e056022faa9e` |
| 23918 | 1 | `23,918` | 9,891.9 | 274.55 (280.33) | 36.77 | `c22d99e77cf1992b` |
| 32K | 1 | `32,768` | 9,910.8 | 216.49 (219.30) | 35.76 | `df7694ee5d0cd97e` |
| 64K | 1 | `65,536` | 9,739.5 | 220.05 (224.21) | 38.06 | `2f9a34aebf35cc88` |
| 128K | 1 | `131,072` | 9,423.7 | 211.76 (220.22) | 43.96 | `95d307568f177ac9` |
| 256K | 1 | `262,144` | 8,936.7 | 279.46 (299.03) | 46.92 | `ac26f3474a578144` |
| 512K | 1 | `524,288` | 8,136.0 | 221.73 (233.18) | 52.58 | `bb870ee44a2f88f4` |
| 1M | 1 | `1,040,000` | **6,934.9** | 235.27 (248.74) | 64.07 | `e78b386b58f1f1c3` |
| 8K | 4 | `8,192` | 9,959.5 | 353.01 (356.08) | 37.24 | `a04472413a1965a0` |
| 32K | 4 | `32,768` | 9,867.0 | 349.67 (353.13) | 39.78 | `bc451be7834cf798` |
| 64K | 4 | `65,536` | 9,714.2 | 350.48 (357.18) | 44.20 | `018218c32e21045d` |
| 128K | 4 | `131,072` | 9,358.4 | 342.94 (352.13) | 53.37 | `4cd7219066059ce9` |
| 256K | 4 | `262,144` | 8,603.7 | 315.51 (327.82) | 64.10 | `7f984cbbb805cb79` |
| 512K | 4 | `524,288` | 7,468.7 | 321.48 (334.79) | 86.94 | `b179b2036dd093a5` |
| 1M | 4 | `1,040,000` | **6,082.2** | **314.28** (320.10) | 131.70 | `e78b386b58f1f1c3` |

### `Qwen3.8-Flash-Next` (`3,438` to `1M`, `0.0.14` release build)

| Context | W | Input tokens | Prefill tok/s | TG union (timed active) | Peak GiB | Lane 0 digest |
| --- | --: | --: | --: | --: | --: | --- |
| 3438 | 1 | `3,438` | 4,693.0 | 129.48 (130.06) | 102.04 | `b931af2dcada3b31` |
| 8K | 1 | `8,192` | 5,175.6 | 122.84 (123.42) | 103.36 | `ad3ceff4b75030f1` |
| 23918 | 1 | `23,918` | 4,994.2 | 122.09 (123.13) | 107.79 | `b906dde53eb0f649` |
| 32K | 1 | `32,768` | 5,145.6 | 122.64 (123.59) | 105.02 | `917768434e1b2689` |
| 64K | 1 | `65,536` | 5,098.8 | 124.76 (126.20) | 107.20 | `1262778cc0f4ea90` |
| 128K | 1 | `131,072` | 4,994.2 | 121.00 (121.99) | 111.94 | `6bf0b8da4eee1582` |
| 256K | 1 | `262,144` | 4,832.8 | 119.84 (120.75) | 115.29 | `9815f9454feb5e22` |
| 512K | 1 | `524,288` | 4,551.1 | 127.13 (129.02) | 121.99 | `d232a404d6624112` |
| 1M | 1 | `998,000` | **4,115.7** | 146.52 (148.03) | 134.11 | `0a5e6a543513a874` |
| 8K | 4 | `8,192` | 4,738.5 | 201.80 (202.78) | 105.74 | `affd932d1541274d` |
| 32K | 4 | `32,768` | 4,730.6 | 194.71 (196.18) | 108.37 | `330b6e7052596c56` |
| 64K | 4 | `65,536` | 4,690.5 | 191.66 (193.36) | 113.36 | `786dca2af28b0e1d` |
| 128K | 4 | `131,072` | 4,604.7 | 182.99 (184.55) | 121.62 | `b2cad4bd56d9a707` |
| 256K | 4 | `262,144` | 4,463.1 | 180.17 (183.54) | 134.82 | `c9018baf19a68315` |
| 512K | 4 | `524,288` | 4,217.7 | 171.74 (176.63) | 161.56 | `95e6563eacbdd003` |
| 1M | 4 | `998,000` | **3,833.9** | 169.61 (178.42) | 210.18 | `0a5e6a543513a874` |

  Note on `Qwen3.8-Flash-Next 1M W=4` (`0.0.14`): the other `31` cells above
  ran sequentially in one sweep, while this `1M W=4` row (the sole cell whose
  `202.30 GiB` MLX peak exceeds the `188 GiB` default Metal wired budget) is a
  standalone run with zero environment overrides on the identical `0.0.14`
  release binary (`3,833.9 tok/s` prefill, `169.61` union, `178.42` timed
  active, `41.07 ms/tick`, `4/4` bit-identical text and `ticks=[0, 3, 0, 5, 64]`,
  `0.0 MiB` swap). Inside the sequential sweep right after `512K W=4`, the same
  binary and trajectory recorded `3,829.8 tok/s` prefill and `149.72` union
  (`158.30` active), an in-matrix dip that did not reproduce in standalone runs
  (cause unattributed, with standalone diagnostic runs on the same binary
  measuring `3,832.5` prefill / `168.06` union / `177.67` active at `128`
  tokens and `3,834.5` prefill / `175.45` union / `177.09` active at `512`
  tokens). Because `0.0.13` only ran this cell in-matrix (`3,236.9` prefill,
  `161.06` union), no standalone decode delta against `0.0.13` is claimed, while
  the `+18.4%` prefill gain reproduced consistently across all four runs.

- **Unified five-family `4/4`-lane `--precision exact` raw `u32` Gate 2 (`0.0.14` release binary, `0.0 MiB` swap delta):**
  All `20/20` lanes (`128` generated tokens per lane, `2,560` raw `u32` token
  IDs total) matched their separate `W=1` raw `u32` token ID sequences
  identically:
  - `Qwen4-35B-A3B`: `W=4` `200.39` union (`211.36` timed active, `ticks=[0, 254, 127, 0, 0]`, `35.04 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-Flash-Next`: `W=4` `165.72` union (`198.20` timed active, `ticks=[0, 20, 24, 0, 110]`, `100.70 GiB`), `4/4` raw `u32` match.
  - `Qwen3.8-27B`: `W=4` `89.96` union (`97.26` timed active, `ticks=[0, 8, 12, 0, 119]`, `17.40 GiB`), `4/4` raw `u32` match.
  - `GLM-5.3-Flash`: `W=4` `50.57` union (`53.61` timed active on cold first-load run after 1M sweep, `W=1` warm `56.67`, `ticks=[0, 254, 127, 0, 0]`, `172.52 GiB`), `4/4` raw `u32` match.
  - `DeepSeek-V4.1-Flash`: `W=4` `61.58` union (`84.37` timed active, `ticks=[0, 0, 0, 0, 127]`, `203.79 GiB`), `4/4` raw `u32` match.

## `0.0.16` Verification (`MOSS-Image` QK-RoPE Fusion, LoRA Peak Memory, UniPC Sampler, and Deferred 1M Teardown)

All measurements below ran on the `0.0.16` release binaries on Apple M5 Ultra
(`256 GiB`, `0.0 MiB` host swap delta across every cell and suite), after
compiling all `69` native C++20 `-Werror` suites (`65/65` synthetic GPU suites
executed and passed via `tools/run_native_tests.py --all-synthetic`, plus
`4/4` checkpoint-only suites compiled cleanly), passing both explicit
`--timing-gate` suites (`native_decode_jit_prewarm` and `native_gdn_multistep`),
all `35` Python unit tests, all `25` Rust workspace release test suites under
`-D warnings`, and a live `vesperforge-serve` co-residency smoke test serving
concurrent `Qwen4-35B-A3B` `/v1/responses` (`3.42s`, HTTP 200) and `MOSS-Image`
`/v1/images/generations` (`9.76s`, HTTP 200).

- **`MOSS-Image` `1024x1024` default 50-step Euler (`--precision auto`, bit-exact vs `0.0.15`):**
  Fused stride-aware `QK-RMSNorm + 3-axis RoPE` (`head_dim = 128`, `0 ULP`
  against stock MLX) and standalone CLI cache clearing after text encoding
  preserve the exact `0.0.15` PNG `SHA-256` (`20ed1dd8afeec659...`):
  - **`W=1` (`seed=42`):** `80.32 s/image` (`80.55 s` wall) at `23.22 GiB` peak
    physical footprint, `5.30 s` (`+6.6%`) faster than the stock QK-RoPE path on
    the same binary (`85.62 s/image`, identical PNG `SHA-256`) and `9.77 s`
    faster than ComfyUI (`90.09 s @ 33.04 GiB`, saving `9.82 GiB`).
  - **`W=4` (`--queue`, seeds `42..45`):** `79.19 s/image` (`316.75 s` total,
    per-image `80.46 / 78.67 / 78.59 / 78.93 s`) at `32.12 GiB` peak physical
    footprint (`seed=42` PNG `SHA-256` identical to `W=1`), `11.01 s/image`
    faster than ComfyUI (`90.20 s/image @ 34.81 GiB`).
  - **Real `FP32` LoRA (`W=1`, `--lora ...:0.8`):** `82.86 s/image` at
    `25.55 GiB` peak physical footprint (down from `37.49 GiB` in `0.0.15`,
    saving `11.94 GiB` / `31.8%` with bit-identical PNG `SHA-256`
    `bdd14ae1d3bea0cd...`).
  - **Opt-in `FP16` (`VESPERFORGE_MOSS_FP16_PROJ=1 VESPERFORGE_MOSS_FP16_SDPA=1`):**
    `65.76 s/image` at `31.46 GiB` (`0` nonfinite fallbacks, identical PNG
    `SHA-256` `f1c7ec7fd1d18e10...`).
- **Opt-in `--sampler unipc` (`MOSS-Image` `1024x1024`, excluded from the 50-step Euler headline table):**
  Clean-room UniPC-style second-order predictor-corrector (`--sampler unipc`,
  default remains `--sampler euler`) renders finite outputs with `0` nonfinite
  fallbacks on both `--precision auto` (`41.77 s` at 25 steps and `49.35 s` at
  30 steps, `23.22 GiB` peak) and `--precision fast` (`37.29 s` at 25 steps,
  `16.02 GiB` peak). Against 200-step Euler reference renders on three
  `1024x1024` scenes (portrait, watercolor, and mixed Latin/CJK typography),
  30-step UniPC (`49.0` to `49.5 s`) matched or exceeded 50-step Euler
  (`30.54` vs `31.07 dB` portrait, `20.38` vs `17.83 dB` watercolor, `23.56` vs
  `19.67 dB` text).
- **Deferred same-thread session teardown (`Retired`, `1M W=4` zero-override default runs):**
  Keeping ended `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` sessions queued on the
  device thread until idle, admission, prefill, cache growth or memory pressure
  moves session teardown stalls out of the active decode window without changing
  decode arithmetic or raising steady peak memory (when queued requests wait for
  admission, teardown runs before admission on the device thread):
  - `Qwen4-35B-A3B` `1M W=4`: `6,054.4 tok/s` prefill, `317.99 tok/s` union
    (`324.38` timed active, `24.47 ms/tick`, `ticks=[0, 0, 0, 0, 64]`),
    `131.73 GiB` physical (`123.82 GiB` MLX), lane-0 digest `e78b386b58f1...`,
    `retired_releases = {"idle": {"sessions": 8, "total_ms": 185.733}}`.
  - `Qwen3.8-Flash-Next` `1M W=4`: `3,826.8 tok/s` prefill, `174.33 tok/s` union
    (`175.92` timed active, `41.91 ms/tick`, `ticks=[0, 3, 0, 5, 64]`),
    `210.17 GiB` physical (`202.30 GiB` MLX), lane-0 digest `0a5e6a543513...`,
    `retired_releases = {"idle": {"sessions": 8, "total_ms": 219.283}}`.
- **Unified five-family `4/4`-lane `--precision exact` raw `u32` Gate 2 (`0.0.16`, `0.0 MiB` swap delta):**
  All `20/20` lanes (`2,560/2,560` raw `u32` token IDs across `Qwen4-35B-A3B`,
  `Qwen3.8-Flash-Next`, `Qwen3.8-27B`, `GLM-5.3-Flash`, and
  `DeepSeek-V4.1-Flash`) matched their `W=1` runs identically (`W=4` union /
  timed active: `171.14 / 172.13`, `142.77 / 191.45`, `80.96 / 95.93`,
  `60.86 / 67.77`, `54.64 / 83.36`).

## `0.0.17` Verification (`MOSS-Image` Single-Copy `FP16` Default, `GLM-5.3-Flash` Zero-Copy Donation Hardening, and Serving Drain)

All measurements below ran on Apple M5 Ultra (`256 GiB`, `0.0 MiB` host swap
delta across every run, `0` nonfinite fallbacks).

- **`MOSS-Image` `1024x1024` default 50-step Euler (`--precision auto` single-copy `FP16` `64x64x64` NAX projections + `FP16` SDPA, pre-VAE DiT release):**
  - **`W=1` (`seed=42`):** `65.29 s/image` at `16.01 GiB` peak physical
    footprint (`-18.6%` time and `-31.1%` peak RAM vs `0.0.16` `80.32 s @ 23.22 GiB`,
    `-27.5%` time and `-51.5%` peak RAM vs ComfyUI `90.09 s @ 33.04 GiB`,
    bit-identical PNG `SHA-256` `f1c7ec7fd1d18e10...` to `0.0.16` dual-copy opt-in `FP16`).
  - **`W=4` (`--queue`, seeds `42..45`):** `64.24 s/image` (`257.15 s` total) at
    `23.31 GiB` peak physical footprint (`-18.9%` time and `-27.4%` peak RAM vs
    `0.0.16` `79.19 s/image @ 32.12 GiB`, `-28.8%` time and `-33.0%` peak RAM vs
    ComfyUI `90.20 s/image @ 34.81 GiB`).
  - **Real `FP32` LoRA (`W=1`, 50 steps):** `67.74 s/image` at `16.01 GiB` peak
    physical footprint (`-18.2%` time and `-37.3%` peak RAM vs `0.0.16`
    `82.86 s @ 25.55 GiB`).
  - **Opt-in `--sampler unipc` (30 steps):** `40.26 s/image` at `16.01 GiB` peak
    physical footprint (`-18.4%` time and `-31.1%` peak RAM vs `0.0.16`
    `49.35 s @ 23.22 GiB`).
  - **Symmetric 6-scene IEEE FP32 (`MLX_ENABLE_TF32=0`) reference quality check (`1024x1024`, 50-step Euler):**
    Across six diverse scenes (two portraits, two botanical watercolors, mixed
    Latin/CJK typography, and night architecture), default single-copy
    `FP16_PROJ + FP16_SDPA` averaged **`43.75 dB` PSNR / `0.99100` MS-SSIM**
    against true `TF32=0` FP32 (`0` fallbacks), exceeding both `Exact (TF32=1)`
    (`42.39 dB` / `0.98884` at `80.3 s @ 23.22 GiB`) and legacy BF16 `--precision fast`
    (`40.65 dB` / `0.98608` at `73.2 s @ 16.01 GiB`). `--precision exact` retains
    the full `TF32`/`FP32` path verbatim.
- **`GLM-5.3-Flash` decode donation hardening (`VERIFY_DONATION=1`, `0.0 MiB` swap):**
  Draining the decode readout completion handler once per step and isolating the
  pool probe eliminated intermittent latent-bank donation copies (`200/200`
  stress pass on M4 and M5 Max) and passed real M5 Ultra `8K W=1/W=4` (`0-ULP`
  raw `u32`) and `200K W=1/W=4` (`52.08 / 104.20 tok/s` at `174.32 / 181.09 GiB`).
- **Runtime and tooling fixes:**
  `vesperforge-serve` drains retired leases before restoring cached snapshots
  (`read_bytes == 0` under cancelled drain), `tools/run_native_tests.py` marks
  checkpoint-only suites `COMPILE_ONLY` and fails closed on explicit `--suite`
  invocations.

## `0.0.18` Verification (`Anima` Family, Shared Qwen3 Encoder + `z16` 3D->2D VAE, and `vesperforge-serve` MOSS Conditioning Cache)

Measured on Apple M5 Max (`64 GiB`, `0.0 MiB` host swap delta across all seven real-weight runs) against official PyTorch Diffusers MPS BF16 reference runs on the same prompt and initial noise:

- **`Anima-Base-v1.0-Diffusers` (`1024x1024`, 30-step Euler, `CFG=4.5`, `shift=3`):**
  `29.10 s` total at `10.24 GiB` peak physical footprint vs Diffusers MPS BF16 `48.32 s` at `20.91 GiB` (**`1.66x` faster, `-51.0%` peak RAM**, `24.58 dB` PNG PSNR vs Diffusers, `39.71 dB` conditioner SNR, `32.60 dB` step-0 velocity SNR). Single-file `.safetensors` (`28.57 s` at `10.23 GiB`) matches Diffusers layout at `0 ULP`.
- **Additional `Anima` coverage (`0.0 MiB` swap):**
  - Non-square `1280x768` (`20` steps, `CFG=4.5`): `17.82 s` at `9.25 GiB` vs Diffusers `28.70 s` at `19.44 GiB` (`33.53 dB` PNG PSNR vs Diffusers).
  - `Anima-Turbo` `ER-SDE-3` (`10` steps, `CFG=1.0`): `5.29 s` at `10.23 GiB`.
  - Official dual-domain LoRA (`4` steps, DiT + `llm_adapter`): `2.91 s` at `10.24 GiB`.
  - `2048x2048` 2-step end-to-end with tiled `z16` VAE decode (`256px` / `64px` feathered overlap): `8.03 s` total (`0.12 s` encode, `5.84 s` denoise, `2.07 s` tiled VAE decode) at `7.78 GiB`.
- **`vesperforge-serve` MOSS conditioning cache:**
  Bounded 4-entry / `64 MiB` cache (`crates/vf-serve/src/moss_cond_cache.rs`) keyed by text encoder and tokenizer file fingerprints, positive and negative prompt tokens, guidance, and precision avoids redundant `Qwen3.5-9B` text encoding across repeated image requests.

## `0.0.19` Verification (`Krea 2` Family and Conference-4 `W8A8` NAX Kernels)

Measured on Apple M5 Ultra (`64`-core GPU, `256 GiB`, `0.0 MiB` swap across all runs) and Apple M5 Max (`40`-core GPU, `64 GiB`, `0.0 MiB` swap across all runs) against official PyTorch Diffusers (`0.43.0`) MPS BF16 reference runs on the same prompt and external noise tensor:

- **`Comfy-Org/Krea-2` Turbo on M5 Ultra (`1024x1024`, 8-step Euler, `CFG=1.0`, `mu=1.15`):**
  - Diffusers `0.43.0` MPS BF16 reference: `29.48 s` total (`1.05 s` encode, `16.84 s` denoise, `11.59 s` decode) at `28.46 GiB` peak physical footprint.
  - Vesperforge BF16: `12.80 s` total (`0.53 s` encode, `11.93 s` denoise, `0.31 s` decode) at `25.87 GiB` (**`2.30x` faster than Diffusers MPS**, `33.73 dB` PNG PSNR vs Diffusers, `35.60 dB` step-0 velocity SNR).
  - Vesperforge Conference-4 `W8A8` (`int8_convrot` DiT + text encoder): `10.48 s` total (`1.05 s` encode, `9.11 s` denoise, `0.30 s` decode) at `15.02 GiB` (**`2.81x` faster and `-47.2%` peak RAM vs Diffusers MPS**, **`1.31x` faster denoise and `-42.0%` peak RAM vs Vesperforge BF16**, `34.03 dB` PNG PSNR vs Diffusers, `33.25 dB` vs Vesperforge BF16).
  - Vesperforge hybrid (`int8_convrot` DiT + BF16 text encoder): `9.76 s` total (`0.36 s` encode, `9.07 s` denoise, `0.30 s` decode) at `15.02 GiB` (`34.63 dB` PNG PSNR vs Vesperforge BF16).
  - `2048x2048` 8-step `int8_convrot` with tiled `z16` VAE decode: `49.70 s` total (`47.92 s` denoise, `1.56 s` tiled VAE decode) at `20.06 GiB`.
- **Conference-4 `W8A8` Metal 4 NAX microbench and M5 Max coverage (`0.0 MiB` swap):**
  - M5 Ultra (`64` GPU cores) shared-activation NAX throughput reaches `110.2` to `167.5 TOPS` (`1.34x` to `1.69x` over BF16 NAX across `Krea 2` and `Anima` projection shapes). M5 Max (`40` GPU cores) reaches `70.9` to `111.8 TOPS` (`1.45x` to `2.40x` over BF16 NAX).
  - M5 Max real-weight `Krea 2` Turbo (`1024x1024`, 8 steps): BF16 `23.38 s` (`21.99 s` denoise) at `25.79 GiB` vs `int8_convrot` `14.77 s` (`13.86 s` denoise, **`1.59x` denoise speedup**) at `14.91 GiB` (`-42.2%` peak RAM, `33.25 dB` PNG PSNR vs BF16). Official Diffusers/Comfy LoRAs (including `.diff_b` bias adapters) ran in `18.76` to `19.10 s` at `17.20` to `17.22 GiB`, `Krea 2` Raw `1280x768` (`20`-step `er_sde`) ran in `67.49 s` at `16.07 GiB`, and `2048x2048` tiled VAE decode ran in `107.00 s` (`2.13 s` decode) at `19.95 GiB`.
  - M5 Max real-weight `Anima-2.9B` (`40`-layer DiT, `1024x1024`, `20`-step `er_sde`, `CFG=4.0`): BF16 `31.09 s` (`30.43 s` denoise) at `10.23 GiB` vs `int8_convrot` `24.86 s` (`24.29 s` denoise, **`1.25x` denoise speedup**) at `10.16 GiB`.

## Post-`0.0.19` GGUF Fusion, Checkpoint Layout Compatibility and Multi-Machine Resolution Scaling

### Same-binary `1M` GGUF paired benchmark on M5 Ultra (`256 GiB`, `0.0 MiB` swap)

Adding `BF16` `shared_expert_gate` fusion (`native/flash_decode_moe.hpp`), `Q8/g32` prefill hyper-connection `up-mix` (`native/flash_hc_bulk.hpp`), `qwen4moe` PLE streaming aliases, Hugging Face `ngram_embedding.shard_N` normalization, and official `Qwen3.8-27B` `mtp.*` auto-detection improved both `Q4_K_M` and `UD-Q4_K_XL` at `0 ULP` exact token parity against `0.0.19` (`16/16` `BF16` selector cases and `4/4` M5 Ultra NAX `Q8/g32` `TF32=1` cases bitwise exact):

| Checkpoint | Mode | W | `0.0.19` PP / TG (act) | Updated PP / TG (act) | TG delta | Peak GiB | Raw IDs |
| --- | --- | --: | --- | --- | --: | --: | --- |
| `Qwen4-35B-A3B` SafeTensors (`oQ4e-mtp`) | MTP + Copy6 | 1 | `6,932.4 / 231.8 (242.2)` | `6,932.4 / 231.8 (242.2)` | ref | `64.0` | exact |
| `Qwen4-35B-A3B` SafeTensors (`oQ4e-mtp`) | MTP (`COPY=0`) | 1 | `6,932.4 / 194.0 (201.9)` | `6,932.4 / 194.0 (201.9)` | ref | `64.1` | exact |
| `Qwen4-35B-A3B` SafeTensors (`oQ4e-mtp`) | `MTP=0` | 1 | `6,960.1 / 136.4 (140.1)` | `6,960.1 / 136.4 (140.1)` | ref | `61.9` | exact |
| `Qwen4-35B-A3B` SafeTensors (`oQ4e-mtp`) | MTP | 4 | `5,996.6 / 314.7 (320.7)` | `5,996.6 / 314.7 (320.7)` | ref | `131.7` | exact |
| `ggml-org` `Q4_K_M` GGUF (no MTP) | default | 1 | `6,512.4 / 86.8 (88.4)` | `6,565.2 / 91.2 (92.9)` | `+5.0%` | `63.0` | exact |
| `ggml-org` `Q4_K_M` GGUF (no MTP) | default | 4 | `5,646.2 / 183.2 (185.4)` | `5,711.3 / 198.2 (200.9)` | `+8.2%` | `124.2` | exact |
| `Unsloth` `UD-Q4_K_XL` GGUF (MTP) | MTP + Copy6 | 1 | `6,472.3 / 192.0 (199.8)` | `6,577.5 / 194.9 (202.7)` | `+1.5%` | `69.0` | exact |
| `Unsloth` `UD-Q4_K_XL` GGUF (MTP) | `MTP=0` | 1 | n/a | `6,584.0 / 108.4 (111.1)` | n/a | `66.3` | exact |
| `Unsloth` `UD-Q4_K_XL` GGUF (MTP) | MTP | 4 | `5,497.0 / 226.3 (229.9)` | `5,659.0 / 234.6 (237.9)` | `+3.7%` | `136.7` | exact |
| `Unsloth` `UD-Q4_K_XL` GGUF (MTP) | `MTP=0` | 4 | n/a | `5,877.6 / 214.7 (217.6)` | n/a | `127.9` | exact |

### Multi-resolution image scaling on M5 Pro and M5 Max (`64 GiB`, `0.0 MiB` Vesperforge swap)

All runs below use public checkpoints and a single-image resolution sweep (`512x512` to `2048x2048`):

- **Apple M5 Pro (`64 GiB`) `Krea 2` Turbo (`8` steps, `CFG=1`):**
  - Vesperforge `int8_convrot`: `512^2 7.83 s (14.0 GiB)`, `768^2 18.10 s (14.2 GiB)`, `1024^2 33.78 s (14.8 GiB)`, `1536^2 105.84 s (16.9 GiB)`, `2048^2 227.66 s (19.9 GiB)`.
  - Vesperforge `BF16`: `512^2 12.62 s (24.8 GiB)`, `768^2 26.42 s (25.0 GiB)`, `1024^2 47.53 s (25.7 GiB)`, `1536^2 120.41 s (27.6 GiB)`, `2048^2 245.25 s (30.5 GiB)`.
  - `mflux 0.24.0` `8-bit`: `512^2 17.77 s (32.9 GiB)`, `768^2 38.57 s (40.3 GiB)`, `1024^2 74.33 s (49.5 GiB)`, `1536^2 201.48 s (49.9 GiB)`, `2048^2` aborted at `53.1 GiB` (`>52 GiB` memory guard, `0.0 MiB` swap). `mflux 0.24.0` `BF16`: `512^2 29.42 s (44.1 GiB)`, `768^2 50.49 s (49.8 GiB)`, `1024^2 83.57 s (50.0 GiB)`, `1536^2 203.30 s (51.3 GiB, +0.25 MiB swap)`, `2048^2` aborted on swap guard.
  - `stable-diffusion.cpp` `BF16` (`--attn-type flash`): `512^2 67.17 s (26.8 GiB)`, `768^2 140.31 s (26.9 GiB)`, `1024^2 218.26 s (27.0 GiB)`, `1536^2` timed out past `900 s`.
- **Apple M5 Pro (`64 GiB`) `Anima` (`Euler`, `shift=3`):**
  - `Anima Turbo` (`10` steps, `CFG=1`): Vesperforge `2.57 / 6.22 / 11.28 / 31.26 / 70.82 s` (`4.9 / 5.5 / 10.1 / 6.0 / 7.6 GiB`, tiled VAE above `1024^2`) vs `mflux 0.24.0` `4.33 / 8.02 / 13.63 / 32.21 / 74.10 s` (`24.1 / 31.4 / 49.1 / 51.2 / 49.7 GiB`) vs `stable-diffusion.cpp` (`--attn-type flash --vae-on-cpu`) `19.89 / 46.55 / 85.97 / 542.66 s` (`4.4 / 4.8 / 8.0 / 4.9 GiB`, `2048^2` timed out past `900 s`, default Metal 3D VAE fallback was `33.53 / 74.25 / 133.81 s`).
  - `Anima Base` (`30` steps, `CFG=4`): Vesperforge `13.89 / 33.14 / 64.06 / 176.12 / 405.72 s` (`4.9 / 5.7 / 10.1 / 6.0 / 7.6 GiB`) vs `mflux 0.24.0` `13.69 / 30.55 / 60.38 / 161.33 / 382.07 s` (`24.1 / 31.4 / 49.1 / 51.4 / 49.6 GiB`) vs `stable-diffusion.cpp` (`--attn-type flash --vae-on-cpu`) `40.34 / 93.90 / 189.34 / 831.83 s` (`4.4 / 4.8 / 8.0 / 4.9 GiB`, `2048^2` timed out past `900 s`, default Metal 3D VAE fallback was `53.26 / 120.76 / 221.78 s`).
- **Apple M5 Max (`64 GiB`) `Krea 2` and `Anima` (`0.0 MiB` swap):**
  - `Krea 2` Turbo (`8` steps, `CFG=1`): Vesperforge `int8_convrot` `3.51 / 7.81 / 14.27 / 40.79 / 96.67 s` (`14.1 / 14.4 / 14.9 / 17.0 / 20.0 GiB`), Vesperforge `BF16` `8.12 / 13.60 / 22.56 / 54.26 / 114.54 s` (`24.9 / 25.1 / 25.8 / 27.7 / 30.6 GiB`), vs `stable-diffusion.cpp` (`--attn-type flash`) `8-bit` `24.45 / 54.43 / 99.84 s` (`14.0 / 14.1 / 14.2 GiB`, `1536^2` timed out past `600 s`) and `BF16` `60.16 / 100.32 / 355.68 s` (`27.0 / 27.1 / 27.2 GiB`, `1536^2` timed out past `600 s`).
  - `Anima Turbo` (`10` steps, `CFG=1`): Vesperforge `1.28 / 2.76 / 5.12 / 13.58 / 30.26 s` (`5.0 / 5.8 / 10.2 / 6.1 / 7.8 GiB`) vs `stable-diffusion.cpp` (`--attn-type flash --vae-on-cpu`) `15.19 / 31.92 / 57.61 s` (`4.5 / 4.8 / 8.0 GiB`, default Metal VAE `17.82 / 41.88 / 66.01 / 379.89 / 700.38 s`).
  - `Anima Base` (`30` steps, `CFG=4`): Vesperforge `6.25 / 14.78 / 28.31 / 76.86 / 192.35 s` (`5.1 / 5.8 / 10.2 / 6.1 / 7.8 GiB`) vs `stable-diffusion.cpp` `23.35 / 50.35 / 92.14 / 477.80 s` (`4.5 / 4.5 / 4.7 / 5.0 GiB`, `2048^2` timed out past `900 s`, `--vae-on-cpu` `22.64 / 49.58 / 103.72 s`).
- **Apple M5 Pro (`64 GiB`) language models (`0.0 MiB` swap across all published cells, `52 GiB` memory guard):**
  - `Qwen4-35B-A3B` `W=1` (`8K / 32K / 128K / 256K`):
    - Vesperforge SafeTensors: `2,322.2/88.9 (35.3 GiB)`, `2,009.4/83.9 (24.8 GiB)`, `2,106.2/79.2 (39.1 GiB)`, `1,766.3/76.8 (40.2 GiB)`.
    - Vesperforge GGUF `Q4_K_M` (no MTP): `2,119.2/54.6 (24.9 GiB)`, `2,143.0/53.7 (26.1 GiB)`, `2,069.9/51.3 (33.8 GiB)`, `1,973.8/49.4 (37.1 GiB)`.
    - Vesperforge GGUF `UD-Q4_K_XL` (MTP): `2,163.2/71.8 (29.5 GiB)`, `2,155.1/73.1 (30.6 GiB)`, `2,080.0/68.2 (38.5 GiB)`, `1,952.8/68.0 (41.8 GiB)`.
    - `oMLX 0.8.5`: `1,662.4/69.7 (37.0 GiB)`, `2,056.4/65.6 (38.0 GiB)`, `1,912.4/57.9 (41.2 GiB)`, `1,748.0/55.1 (47.7 GiB)`.
    - `oMLX Lightning 0.8.5`: `2,119.3/51.2 (37.8 GiB)`, `1,974.3/73.2 (38.7 GiB)`, `1,761.2/54.5 (42.1 GiB)`, `1,642.7/39.0 (48.3 GiB)`.
    - `llama.cpp b13077` (`Q4_K_M`): `924.3/54.1 (21.6 GiB)`, `889.7/51.3 (24.6 GiB)`, `808.0/45.7 (30.6 GiB)`, `744.9/38.6 (36.7 GiB)`.
  - `Qwen4-35B-A3B` `W=4` (`8K / 32K / 128K`):
    - Vesperforge SafeTensors: `1,917.2/111.5 (28.0 GiB)`, `1,947.4/109.0 (29.5 GiB)`, `2,100.0/81.0 (105.7 act, 41.9 GiB)`.
    - Vesperforge GGUF `Q4_K_M`: `2,125.8/116.2 (29.3 GiB)`, `2,141.7/116.3 (30.6 GiB)`, `2,130.4/80.7 (111.8 act, 42.5 GiB)`.
    - Vesperforge GGUF `UD-Q4_K_XL`: `2,154.0/101.7 (33.9 GiB)`, `2,144.9/99.1 (35.4 GiB)`, `2,149.4/73.7 (97.9 act, 47.9 GiB)`.
    - `oMLX 0.8.5`: `1,563.2/33.2 (95.0 act, 37.4 GiB)`, `1,898.6/33.7 (81.4 act, 42.3 GiB)`, `128K` aborted (`52.8 GiB > 52 GiB` guard).
    - `oMLX Lightning 0.8.5`: `32K 1,752.8/29.0 (74.4 act, 43.4 GiB)`, `128K` aborted (`52.04 GiB > 52 GiB` guard, `8K` omitted after `+0.31 MiB` swap).
    - `llama.cpp b13077` (`Q4_K_M`): `920.7/20.1 (25.0 GiB)`, `873.2/4.8 (31.1 GiB)`, `801.3/0.9 (44.3 GiB)`.
  - `Qwen3.8-27B` (`8K / 64K / 200K` `W=1`, `8K / 64K` `W=4`):
    - Vesperforge SafeTensors: `W=1` `453.3/17.3 (17.1 GiB)`, `333.4/13.9 (20.5 GiB)`, `199.8/8.7 (29.7 GiB)`, `W=4` `425.6/52.7 (21.0 GiB)`, `314.9/16.6 (35.4 GiB)`.
    - `oMLX 0.8.5`: `W=1` `407.7/16.9 (19.2 GiB)`, `324.1/13.6 (22.6 GiB)`, `207.5/8.5 (32.2 GiB)`, `W=4` `360.6/16.4 (33.0 act, 22.7 GiB)`, `302.5/6.0 (24.5 act, 38.4 GiB)`.
    - `llama.cpp b13077` (`Q4_0` GGUF): `W=1` `306.9/16.0 (16.0 GiB)`, `221.1/12.4 (20.1 GiB)`, `200K` timed out past `1200 s`, `W=4` `8K 302.5/7.3 (19.2 GiB)`, `64K` HTTP 400 error.
- **Apple M5 Max and M5 Pro (`64 GiB`) `MOSS-Image-SFT` (`50` steps, `CFG=3`, all `84` layers per step with `--uncond-skip-layers` empty on `mflux`):**
  Vesperforge `--precision auto` runs an `FP32` residual trunk with dynamically prescaled `FP16` projections and staged model unloading (`15.8` to `23.5 GiB`), while `mflux 0.24.0` runs unscaled `BF16` keeping the `9B` text encoder resident (`25.2` to `40.1 GiB`).
  - M5 Max (`64 GiB`): Vesperforge `25.98 / 61.36 / 131.96 s` (`15.9 / 15.9 / 15.9 GiB`, `0.0 MiB` swap across `512^2` to `1024^2`). Higher-resolution `1536^2` and `mflux` comparisons on M5 Max are deferred for a clean zero-swap host run because background host swap (`7.02 GiB` pre-existing) induced memory compression and cold weight reloads during that sweep.
  - M5 Pro (`64 GiB`, clean `0.0 MiB` baseline swap): Vesperforge `59.40 / 154.36 / 317.15 / 891.12 s` (`15.8 / 15.8 / 15.8 / 23.5 GiB`, `0.0 MiB` swap, `2048^2` timed out past `1200 s`) vs `mflux 0.24.0` `58.60 / 134.66 / 255.51 / 735.19 s` (`25.2 / 25.2 / 25.4 / 40.1 GiB`, `2048^2` timed out past `1200 s`).

## `0.0.20` Verification (`DeepSeek-V4.1` `0-ULP` Cohort Right-Alignment, `WOA8` Prefill, `GLM-5.3` `1R+1W` KDA and Multi-Machine Coverage)

Measured on Apple M5 Ultra (`64`-core GPU, `256 GiB`, `0.0 MiB` swap across every run, default `--precision auto` with zero `VESPERFORGE_*` environment overrides) after `cargo test --release --workspace` and all `7/7` touched native C++20 `-Werror` NAX suites (`native_dsv41_gemv`, `native_deepseek41`, `native_glm_decode`, `native_decode_jit_prewarm`, `native_glm_mla_dense`, `native_glm_batch_mtp`, `native_attention`) passed with `0.0 MiB` swap:

- **`DeepSeek-V4.1-Flash` (`3`-bit MLX SafeTensors, default `--precision auto` running `Plan::EXACT` with operator-level `0-ULP` parity verified in `native_dsv41_gemv` `M=32..8192` and `native_deepseek41`, `1024`-row bounded LRCF cohort right-alignment, stable `W >= 2` dual-table Engram prefetch, `0-ULP` `WOA8` `mxfp8` prefill, compact candidate cone, `2`-bit/`3`-bit `w13` byte LUT, and `1 GiB` decode cache. The end-to-end throughput table below records per-run combined output SHA-256 and `0.0 MiB` swap):**

| Context | W | Prefill tok/s | TG union (active) tok/s | First-token spread | Peak GiB | Host swap delta |
| --- | --: | --: | --: | --: | --: | --: |
| `8K` (`6.1K`) | 1 | `1,072.0` | `55.2 (55.3)` | `0.000 s` | `203.3` | `0.0 MiB` |
| `32K` (`33.2K`) | 1 | `1,362.6` | `50.5 (50.7)` | `0.000 s` | `203.6` | `0.0 MiB` |
| `64K` (`67.9K`) | 1 | `1,415.9` | `27.6 (27.7)` | `0.000 s` | `203.9` | `0.0 MiB` |
| `128K` (`132.3K`) | 1 | `1,392.9` | `26.6 (26.6)` | `0.000 s` | `204.6` | `0.0 MiB` |
| `200K` (`199.8K`) | 1 | `1,355.6` | `27.8 (27.8)` | `0.000 s` | `205.2` | `0.0 MiB` |
| `8K` (`6.1K` to `9.2K`) | 4 | `831.1` | `80.2 (80.2)` | `0.000 s` | `205.7` | `0.0 MiB` |
| `32K` (`31.3K` to `34.1K`) | 4 | `1,347.4` | `75.6 (75.6)` | `0.000 s` | `205.8` | `0.0 MiB` |
| `64K` (`63.2K` to `67.9K`) | 4 | `1,397.8` | `72.2 (72.3)` | `0.000 s` | `205.9` | `0.0 MiB` |
| `128K` (`130.5K` to `133.1K`) | 4 | `1,444.0` | `67.0 (67.0)` | `0.000 s` | `207.2` | `0.0 MiB` |
| `200K` (`198.8K` to `200.9K`) | 4 | `1,453.1` | `60.2 (60.3)` | `0.000 s` | `208.6` | `0.0 MiB` |

  Relative to `0.0.19` (`200K W=4`: `1,398.0` PP, `53.2 (58.0)` TG, `215.7 GiB`), four-stream `200K` improves union generation throughput by `+13.2%` (`53.2` to `60.2 tok/s`), prefill by `+3.9%`, and peak physical memory by `-7.1 GiB`, while `8K` to `128K` four-stream union throughput rises `+50.3%` to `+165.6%` (`spread = 0.000 s` across every depth).
- **`GLM-5.3-Flash` (`4`-bit MLX SafeTensors, default `--precision auto` with auto-MTP, `W=2..4` `1R+1W` rank-1 KDA `step_pairs`, `max_pools=512`, `rows<=8` `glm_mla_proj`, and `sibling_converge(4096)`. The `8K` and `200K` spot-checks below verify no `200K` regression while the README and site keep the full five-stop scaling curve from the `0.0.8` (`W=4` `8K` to `128K`) and `0.0.12` (`W=1` `8K` to `200K` and `W=4` `200K`) sweeps):**
  - `8K W=1`: `1,852.5` PP, `71.1 (71.1)` TG (`82.7%` MTP acceptance), `177.3 GiB`, `0.0 MiB` swap.
  - `8K W=4`: `1,946.5` PP (`+17.8%` vs `0.0.19`), `112.2 (112.3)` TG (`+10.1%` vs `0.0.19`, `84.3%` MTP acceptance, `0.000 s` spread), `178.0 GiB`, `0.0 MiB` swap.
  - `200K W=1`: `1,910.8` PP, `63.6 (63.6)` TG (`71.6%` MTP acceptance), `178.4 GiB` (`-0.5 GiB`), `0.0 MiB` swap.
  - `200K W=4`: `1,917.2` PP, `95.9 (96.2)` TG (`76.6%` MTP acceptance, `0.000 s` spread), `185.6 GiB` (`-0.1 GiB`), `0.0 MiB` swap.
- **`Qwen4-35B-A3B` sanity (`8K W=1` zero-env):** `9,916.9` PP, `231.8 (235.4)` TG (`85.5%` MTP acceptance), `36.2 GiB`, `0.0 MiB` swap.
- **Additional compatibility and tooling fixes included in `0.0.20`:** GGUF `post_attention_norm.weight` alias support for `Qwen3.8-27B` GGUF checkpoints, `resolve_krea2_paths` explicit `--transformer` directory resolution, `vesperforge-lossy-gate` automatic DeepSeek wired-pool setup and lazy weight loading, and the `20` zero-swap Apple M5 Pro and M5 Max benchmark sweeps summarized above.

## `0.0.21` Verification (`DeepSeek-V4.1` Native 3-Layer DSpark Speculative Drafting, Image Pipeline Fusions, and Paginated KV / GDN Replay Foundations)

Measured on Apple M5 Ultra (`64`-core GPU, `256 GiB`, `0.0 MiB` host swap delta across every cell, default `--precision auto` with zero `VESPERFORGE_*` environment overrides) after full `cargo test --release --workspace` (`52.59 s`), all `15/15` touched native C++20 `-Werror` NAX suites (`113.75 s`: `native_dsv41_dspark`, `native_deepseek41`, `native_dsv41_gemv`, `native_dsv41_moe_fused`, `native_dsv41_sparse_split`, `native_row_exact_qmv`, `moss_fp16_nax`, `native_moss_residual`, `native_image_projection`, `native_anima`, `native_krea2`, `native_image_vae_qwen16`, `native_bounded_kv_capacity`, `native_gdn_multistep`, `native_flash_batch_mtp`), and `17/17` `tests/test_lossy_gate.py` passed with `0.0 MiB` swap:

- **`DeepSeek-V4.1-Flash` (`3`-bit MLX SafeTensors, native 3-layer DSpark speculative drafter + async prefill Engram, cursor-adaptive default `K=4` below `64K` and `K=3` at `64K` and above with confidence cutoff `0.4`, six-row Metal decode kernels):**

| Context | W | Prefill tok/s | TG union (active) tok/s | vs `0.0.20` TG | DSpark acc (tok/step) | Peak GiB | Output SHA-256 vs `0.0.20` |
| --- | --: | --: | --: | --: | --: | --: | --- |
| `8K` (`6.1K`) | 1 | `1,073.1` | `65.1 (65.2)` | `+17.9%` | `79.2%` (`3.38`) | `210.8` | exact (`e637fef2203e...`) |
| `32K` (`33.2K`) | 1 | `1,369.8` | `67.8 (68.1)` | `+34.3%` | `70.3%` (`3.36`) | `211.1` | exact (`652d7a9fa8a6...`) |
| `64K` (`67.9K`) | 1 | `1,414.0` | `41.5 (41.7)` | `+50.5%` | `57.3%` (`2.49`) | `211.4` | exact (`4de00feb17a2...`) |
| `128K` (`132.3K`) | 1 | `1,392.8` | `35.2 (35.3)` | `+32.5%` | `47.4%` (`2.15`) | `212.1` | exact (`81da3044f7a4...`) |
| `200K` (`199.8K`) | 1 | `1,355.7` | `40.5 (40.5)` | `+45.8%` | `57.6%` (`2.46`) | `212.7` | exact (`2ecdee570c80...`) |
| `200K` (`198.8K` to `200.9K`) | 4 | `1,406.7` | `60.4 (60.4)` | `+0.3%` | n/a (`W=4`) | `208.7` (`0.0.22`) | exact (`f4b3e1e6eeb2...`) |

  Operator parity suites check `0 ULP` against stock MLX. Separately, all six measured decode runs produced byte-identical output text to `0.0.20`, as verified by SHA-256.

  On `8K W=1` with DSpark explicitly disabled (`VESPERFORGE_DSV41_DSPARK=0`), the baseline control path measures `55.5 (55.6) tok/s` at `203.3 GiB` (`+0.5%` vs `0.0.20` `55.2 tok/s`), confirming zero regression when drafting is off. On `0.0.21`, four-stream `200K W=4` peaked at `216.2 GiB` with DSpark weights still mapped. In `0.0.22`, `W > 1` disables DSpark by default (`VESPERFORGE_DSV41_DSPARK_BATCH_K=0`), reducing `200K W=4` peak memory by `-7.5 GiB` to `208.7 GiB` (`0.000 s` first-token spread, `0.0 MiB` swap).
- **M5 Ultra foundation and `64`-core `MOSS-Image` guard (`0.0 MiB` swap):**
  - `Qwen4-35B-A3B` `256K W=1` (paginated KV capacity + GDN rollback replay): `8,883.9` PP, `187.2 (191.3)` TG (`86.5%` MTP acceptance), `47.1 GiB` peak.
  - `MOSS-Image` `1024x1024` (50-step Euler, `--precision auto` on `64`-core M5 Ultra): `65.4 s` total (`63.46 s` denoise total, `1.225 s/step` steady p50, `-1.18 s` denoise vs `0.0.20`) at `16.01 GiB` peak (`< 16.02 GiB` `0.0.20`), `0` nonfinite fallbacks, bit-identical PNG `SHA-256` `f1c7ec7fd1d18e10...`.
- **Multi-machine `0.0.21` image pipeline scaling (`64 GiB` Apple M5 Max and M5 Pro, `0.0 MiB` swap across every published cell):**
  - **M5 Max `Anima Turbo` (`10` steps, `CFG=1`):** `1.09 / 2.20 / 4.14 / 11.37 / 26.30 s` (`4.8 / 5.6 / 9.9 / 5.1 / 5.8 GiB`, `-13.1%` to `-20.3%` faster than `0.0.20`, up to `-2.0 GiB` peak RAM).
  - **M5 Max `Anima Base` (`30` steps, `CFG=4`):** `4.99 / 11.33 / 22.09 / 64.88 / 171.80 s` (`4.8 / 5.6 / 9.9 / 5.2 / 5.8 GiB`, `-10.7%` to `-23.3%` faster than `0.0.20`).
  - **M5 Max `MOSS-Image-SFT` (`50` steps, `CFG=3`):** `25.39 / 54.66 / 122.89 / 434.58 / 1102.29 s` (`15.9 / 15.9 / 17.0 / 23.6 / 34.5 GiB`, first completion of `2048^2` under the `1200 s` wall cap at `0.0 MiB` swap, `-2.3%` to `-19.8%` faster across `512^2` to `1024^2`).
  - The M5 Max `Krea 2` reference curve (measured on `0.0.19`) uses the values in the previous section.
  - **M5 Pro `Anima Turbo` (`10` steps, `CFG=1`):** `2.09 / 4.77 / 9.24 / 26.45 / 62.06 s` (`4.7 / 5.5 / 9.9 / 5.0 / 5.7 GiB`, `-12.4%` to `-23.3%` faster than `0.0.20`, beating `mflux 0.24.0` across all five resolutions at `5.0x` to `10.2x` less memory).
  - **M5 Pro `Anima Base` (`30` steps, `CFG=4`):** `10.97 / 26.33 / 51.89 / 149.85 / 359.21 s` (`4.7 / 5.5 / 9.8 / 5.1 / 5.7 GiB`, `-11.5%` to `-21.0%` faster than `0.0.20`, beating `mflux 0.24.0` across all five resolutions by `1.06x` to `1.25x` at `5.0x` to `10.2x` less memory).
  - **M5 Pro `Krea 2` Turbo (`8` steps, `CFG=1`):** `int8_convrot` `7.41 / 15.96 / 33.38 / 101.06 / 219.05 s` (`13.8 / 14.0 / 14.6 / 16.5 / 19.2 GiB`) and `BF16` `12.16 / 26.18 / 46.64 / 117.71 / 240.76 s` (`24.8 / 24.9 / 25.6 / 27.4 / 30.1 GiB`), faster and lower memory than `0.0.20` on all `10/10` cells.
  - **M5 Pro `MOSS-Image-SFT` (`50` steps, `CFG=3`):** `54.54 / 141.13 / 312.80 / 853.84 s` (`15.8 / 15.8 / 15.8 / 29.2 GiB`, `0.0 MiB` swap, `-1.4%` to `-8.6%` faster than `0.0.20` and beating `mflux 0.24.0` at `512^2`, `2048^2` exceeds `1200 s`).
- **Apple M5 Pro (`64 GiB`) `Qwen3.8-27B` `Q4_0` GGUF (measured on 0.0.20) (`unsloth/Qwen3.8-27B-GGUF`, `0.0 MiB` swap, embedded speculative head auto-enabled at `82.6%` to `87.4%` acceptance):**
  - `W=1`: `8K` `452.7/22.1 (20.0 GiB)`, `64K` `342.2/17.9 (23.2 GiB)`, `200K` `205.8/11.5 (32.3 GiB)` (`+38%` to `+44%` faster decode and `+47%` to `+55%` faster prefill than `llama.cpp b13077` `Q4_0`, while completing `200K` where `llama.cpp` timed out past `1200 s`).
  - `W=4`: `8K` `429.7/24.0 (24.3 GiB)`, `64K` `325.0/18.3 (40.1 GiB)` (`3.29x` faster `8K W=4` decode than `llama.cpp` `7.3 tok/s`, completing `64K W=4` where `llama.cpp` returned HTTP 400).
- **Additional `0-ULP` foundations included in `0.0.21`:** Paginated KV capacity allocation (`native/kv_capacity.hpp`) avoiding over-doubling jumps, GDN rollback replay (`native/gdn_multi_step.hpp`) replacing full recurrent-state rollback snapshots (`64x` less rollback write traffic), fail-closed rejection of mixed nonfinite states in `tools/lossy_gate.py`, fused `Anima` rotary/residual/modulate and `Krea 2` `rms_modulate_rotate_quantize_h256` kernels, and staged `image_vae_qwen16` memory bounds.

## `0.0.22` Verification (`Ling-3.2-air`, `Inkling-2-Mini`, and M5 Ultra / M5 Max / M5 Pro 5-stop image scaling)

All rows verified on Apple M5 Ultra (`256 GiB`), Apple M5 Max (`64 GiB`) and Apple M5 Pro (`64 GiB`) with `0.0 MiB` host swap delta across every published Vesperforge cell.

- **`Ling-3.2-air` (`inclusionAI/Ling-3.2-air`, `120.42 GiB` native block-`FP8` SafeTensors, M5 Ultra, `0.0 MiB` swap):**
  - Native `NextN` speculative head active at `W=1` (`7/7` `0-bit-diff` vs `--no-mtp`), `4x` YaRN automatic above `256K`, `0-ULP` self-consistent across `W=1`, `W=4` and `NextN` verify.

| Context | W | Prefill tok/s | TG union (active) tok/s | NextN acc | Peak GiB |
| --- | --: | --: | --: | --: | --: |
| `8K` | 1 | `3,313.9` | `82.3 (82.3)` | `87.0%` | `126.2` |
| `8K` | 4 | `3,406.0` | `137.4 (137.4)` | n/a (`W=4`) | `123.3` |
| `200K` | 1 | `2,011.5` | `54.4 (54.4)` | `77.8%` | `126.7` |
| `200K` | 4 | `1,885.1` | `78.0 (78.0)` | n/a (`W=4`) | `127.3` |
| `1M` (`4x` YaRN) | 1 | `746.8` | `19.0 (19.0)` | `60.0%` | `132.7` |
| `1M` (`4x` YaRN) | 4 | `652.0` | `28.1 (28.1)` | n/a (`W=4`) | `152.2` |

- **`Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`, `18.28 GiB` native `NVFP4`/`MXFP8` SafeTensors + `606 MiB` 3-layer DSpark, M5 Ultra & M5 Pro, `0.0 MiB` swap):**
  - `7/7` `0-bit-diff` (`W=1` DSpark vs `--no-mtp`, `W=4` vs `W=1`), Metal 4 NAX FlashAttention prefill with `step <= 32` `K=32` V-tail NaN guard, 2-pass Split-K decode (`kDecodeSplitBlockK = 256`) and fused projection and DSpark kernels.
  - On `64 GiB` Apple M5 Pro (`0.00 MiB` swap), `18.3K` needle retrieval (`22.99 ms`) completed at `989 tok/s` PP / `33.5 tok/s` TG (`W=1`, `23.5 GiB`) and `1,275 tok/s` PP / `51.7 tok/s` TG (`W=4`, `24.6 GiB`), and `318K W=1` completed at `585 tok/s` PP / `12.7 tok/s` TG in `34.2 GiB`.

| Context | W | Prefill tok/s | TG union (active) tok/s | Peak GiB |
| --- | --: | --: | --: | --: |
| `8K` | 1 | `2,880.6` | `71.1 (71.1)` | `23.9` |
| `8K` | 4 | `4,902.8` | `90.7 (90.8)` | `24.8` |
| `200K` | 1 | `2,548.6` | `54.8 (54.8)` | `30.0` |
| `200K` | 4 | `2,804.1` | `51.0 (51.0)` | `47.5` |
| `1M` | 1 | `980.3` | `6.7 (6.7)` | `58.2` |

- **Apple M5 Ultra (`256 GiB`) 5-stop image scaling (`512^2` to `2048^2`, `0.0 MiB` host swap across every published cell):**
  - **`MOSS-Image-SFT` (`50` steps, `CFG=3`, all `84` layers per step):**
    - Vesperforge (`--precision auto`): `16.3 / 34.7 / 63.9 / 177.8 / 394.8 s` (`16.0 / 16.0 / 16.0 / 31.6 / 43.9 GiB`, saving `21%` to `38%` memory across all five stops while leading `mflux` in speed at `512^2` to `1024^2` and tying at `1536^2`).
    - `mflux 0.24.0` (`BF16`, `--uncond-skip-layers` empty): `19.1 / 36.2 / 64.8 / 177.8 / 385.7 s` (`25.3 / 25.3 / 25.6 / 40.2 / 66.0 GiB`).
  - **`Anima Turbo` (`10` steps, `CFG=1`, Euler):**
    - Vesperforge: `0.8 / 1.7 / 2.7 / 7.1 / 15.6 s` (`5.0 / 5.0 / 5.0 / 5.2 / 6.0 GiB`).
    - `mflux 0.24.0`: `2.8 / 4.3 / 5.6 / 10.7 / 20.9 s` (`24.3 / 31.6 / 50.3 / 80.0 / 142.6 GiB`, up to `23.8x` higher peak memory than Vesperforge).
    - `stable-diffusion.cpp` (`baf0da07`, `--attn-type flash --vae-on-cpu`): `39.3 / 27.2 / 43.8 / 229.8 / 438.8 s` (`4.7 / 5.1 / 8.3 / 5.2 / 5.6 GiB`, first `512^2` stop recorded a cold CPU VAE spike of `36.2 s`).
  - **`Anima Base` (`30` steps, `CFG=4`, Euler):**
    - Vesperforge: `3.2 / 7.4 / 13.5 / 37.3 / 85.0 s` (`5.0 / 5.0 / 5.1 / 5.3 / 5.9 GiB`).
    - `mflux 0.24.0`: `5.5 / 10.1 / 17.0 / 42.0 / 93.8 s` (`24.3 / 31.6 / 50.3 / 80.0 / 142.6 GiB`, up to `24.2x` higher peak memory than Vesperforge).
    - `stable-diffusion.cpp`: `17.0 / 35.1 / 61.7 / 323.8 / 666.3 s` (`4.7 / 5.1 / 8.3 / 5.2 / 5.6 GiB`).
  - **`Krea 2` Turbo (`8` steps, `CFG=1`):**
    - Vesperforge `8-bit` (`int8_convrot`): `2.5 / 4.4 / 9.3 / 22.7 / 48.2 s` (`14.1 / 14.2 / 14.8 / 16.7 / 19.4 GiB`).
    - Vesperforge `BF16`: `3.8 / 7.1 / 12.6 / 31.1 / 62.2 s` (`25.0 / 25.1 / 25.8 / 27.5 / 30.3 GiB`).
    - `mflux 0.24.0` `8-bit`: `6.9 / 12.0 / 20.3 / 48.5 / 101.1 s` (`33.1 / 40.5 / 59.3 / 89.0 / 151.6 GiB`), and `BF16`: `8.1 / 13.1 / 20.7 / 48.8 / 100.0 s` (`44.3 / 51.7 / 70.5 / 100.2 / 162.8 GiB`).
    - `stable-diffusion.cpp` `8-bit`: `39.8 / 48.0 / 77.6 / 336.4 / 664.2 s` (`14.6 / 14.6 / 14.7 / 15.1 / 15.5 GiB`), and `BF16`: `30.8 / 50.4 / 80.4 / 324.6 / 645.0 s` (`28.1 / 28.1 / 28.3 / 28.6 / 29.0 GiB`).
- **Apple M5 Max (`64 GiB`) `mflux 0.24.0` additions & M5 Pro (`64 GiB`) `Anima 1024^2` tiled-VAE memory drop (`0.0 MiB` swap):**
  - M5 Max `MOSS-Image-SFT` (`50` steps) `mflux 0.24.0` (`BF16`): `30.3 / 58.7 / 112.7 / 397.1 s` (`25.2 / 25.2 / 25.5 / 40.2 GiB`, `2048^2` aborted on host swap growth).
  - M5 Max `Krea 2` Turbo (`8` steps) `mflux 0.24.0` (`8-bit`): `13.2 / 19.7 s` at `512^2 / 768^2` (`33.0 / 40.4 GiB`, `1024^2` aborted on host swap growth, while `BF16` ran `23.2 s` at `512^2` in `44.2 GiB` and swapped at `768^2`).
  - M5 Max `Anima` `mflux 0.24.0`: `Turbo` `3.6 / 4.7 s` at `512^2 / 768^2` (`24.2 / 31.5 GiB`, `1024^2` aborted on host swap growth at `49.2 GiB`), and `Base` `8.5 / 15.2 s` at `512^2 / 768^2` (`24.2 / 31.5 GiB`, `1024^2` halted by host memory pressure at `49.2 GiB`).
  - M5 Pro `Anima 1024x1024` tiled VAE: `Turbo` `9.3 s` at `4.8 GiB` (`-51.1%` vs `9.9 GiB`), `Base` `52.3 s` at `4.8 GiB` (`-50.6%` vs `9.8 GiB`).
- **Additional `0-ULP` and correctness improvements in `0.0.22`:** GGUF `MXFP4` (type 39) matrix support and full-shard unsupported type reporting, `flash_decode_moe` arbitrary expert geometry and shared-expert generalization, `DeepSeek-V4.1` `200K W=4` `-7.5 GiB` memory reduction (`208.7 GiB`) and 1-dispatch shared-K NAX indexer, and Apple Metal 4 MPP `matmul2d` `step <= 32` `K=32` V-tail NaN guard across both `bailing_mla_prefill.hpp` and `inkling2_attn_prefill.hpp`.

## `0.0.25` Verification (Multi-Model `vesperforge-serve` Pool, GGUF Streaming Cache Reuse and Full-Strength Competitor Backfill)

- **Multi-model `vesperforge-serve` shared memory pool & cooperative cancellation:** Admits `MOSS-Image` (resident with bounded conditioning reuse) plus `Anima`, `Krea 2` and `MiniMax-H3-Image` (staged streaming residency with `RunHandle`) alongside concurrent text families in one unified wired-memory arbiter (`114/114` `vf-serve` tests), with cooperative cancellation and progress reporting during cold model loads.
- **GGUF streaming cache reuse & `F_NOCACHE` cache writes:** Streaming GGUF loads (`--streams 4` or tight memory) reuse an existing full `--quant-cache` by validating full header metadata and skipping only the large PLE shards (`-94.3%` synthetic streaming cache peak, zero duplicate `.stream.safetensors` files), while cache writes bypass the OS page cache via a `16 KiB`-aligned `4 MiB` `F_NOCACHE` writer.
- **Same-run zero-swap competitor and M5 Pro/Ultra E2E/TTFT backfill (`0.0 MiB` swap delta, validated with `tools/bench_guard.py` including `ZERO_OUTPUT_TOKENS`):**
  - **Apple M5 Ultra (`256 GiB`):** Refreshed `oMLX 0.8.6rc1` (`default` + `Lightning` across `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` `8K` to `1M`, `W=1` and `W=4`, filling every `TTFT min/max` and `Batch E2E` cell), `llama.cpp b13132` (`-kvu` unified KV across `8K/128K/1M W=1` and `8K/128K W=4`), and `inferd 0.7.3` (`MTP=1`, fresh server per cell across `8K/128K/1M W=1` and `8K/128K W=4` with exact `186.7` to `187.2 GiB` / `181.2` to `181.7 GiB` peak memory, replacing earlier cross-width-cached `0.7.0` `W=4` rows).
  - **Apple M5 Pro (`64 GiB`):** Refreshed `Vesperforge 0.0.24` (`Qwen4-35B-A3B` SafeTensors `W=1/W=4` and `Q4_K_M` GGUF `W=1` + `128K W=4`), `oMLX 0.8.6rc1` (`default` + `Lightning` `W=1/W=4`, including zero-swap `Lightning 8K W=4`), and `llama.cpp b13132` (`-kvu`, `Qwen4 Q4_K_M` and `Qwen3.8-27B Q4_0` `W=1/W=4`), filling every remaining M5 Pro `TTFT min/max` and `Batch E2E` cell.

## `0.0.27` Verification (`ERNIE-5.5` Prefill & Decode Kernels, `vesperforge-serve` Batched Sampling, `--draft-model` DFlash2 and M5 Pro Refresh)

- **`ERNIE-5.5-Flash-Preview` (`154.54 GiB` native `FP8` + `MXFP4`, Apple M5 Ultra, `0.0 MiB` swap, `tools/bench_guard.py` verified):** Single-launch `1024`-thread 3-pass Radix Top-2048 indexer, 4-SG Split-D Metal 4 NAX Flash-HCA and absorbed Sparse-MLA prefill (`15.31 KiB` TG-SRAM), multi-stream Split-K `0-ULP` decode, and `mHC`/MoE spine fusion lift `200K W=1` (`DSpark`) from `272.9 PP / 11.1 TG` to `951.0 PP (+248.5%) / 19.8 TG (+78.7%)` at `163.75 GiB` (`TTFT 210.0 s`, `E2E 216.4 s`), and `200K W=4` from `273.0 PP / 12.4 TG` to `953.6 PP (+249.3%) / 46.8 TG (+277.1%)` at `158.52 GiB` (`TTFT 837.8 s`, `E2E 848.7 s`), keeping `7/7` bit-exact parity in `--precision exact`.
- **`vesperforge-serve` batched GPU sampling, quickstart and cooperative upscaling (`0.0 MiB` swap on M5 Ultra `Qwen4-35B-A3B`, 4 requests per `W=4` microbench cell):** Batched `[W, V]` GPU fused sampling and grammar masking across all seven text families reaches `296.43 tok/s` at `W=4 temp=0.7` (`1.96x` vs `151.36 tok/s` `W=1`, `+21.1%` vs `244.74 tok/s` `W=4` greedy) and `180.19 tok/s` under strict `json_schema + temp=0.7` (`4/4` valid JSON) at `35.14 GiB`, alongside single-flag `--model` quickstart, automatic MLX RPATH linking, `GET`/`DELETE /v1/responses/{id}`, CORS, signed asset URLs, per-tile cooperative upscaling, and CLI sampling/thinking/cache GC improvements.
- **Opt-in external DFlash2 speculative drafting (`--draft-model`) and `64 GiB` M5 Pro tuning (pre-release commit `45ada06a` candidate check, `0.0 MiB` swap across `16/19` clean-host cells):** Host-scaled PLE headroom, `0-ULP` Metal tile tuning for `16`-core and `40`-core GPUs, sub-4 cohort batching, and cross-chunk async PLE prefetch lifted M5 Pro `Qwen4-35B-A3B` SafeTensors `8K W=4` prefill by `+20.4%` (`1,970.5 -> 2,372.4 tok/s`, `TTFT 17.0 -> 14.1 s`, `TG 117.6 tok/s`), `32K W=4` prefill by `+6.9%` (`2,013.4 -> 2,152.9 tok/s`), `Q4_K_M` GGUF `128K W=4` union TG by `+32.7%` (`81.4 -> 108.0 tok/s`, `TTFT 261.0 s`), `256K W=1` TG by `+5.7%` (`51.0 -> 53.9 tok/s`), and `Qwen3.8-27B` SafeTensors `200K W=1` E2E from `1,113.1 s` to `1,074.8 s` (`-38.3 s`). Because those `16/19` measurements ran on the pre-release candidate binary rather than the published release tarball, the M5 Pro benchmark tables above and `vesperforge.dev` retain the verified `0.0.24` and `0.0.19` release binaries until a full clean-host release-binary rerun completes.

## Third-party attribution

Vesperforge links unmodified Apple MLX (`0.32.5`, MIT) and adapts select Metal
kernels from oMLX (Apache-2.0) under `native/vendor/`. See
[`THIRD_PARTY.md`](../THIRD_PARTY.md) for exact commit hashes, file lists and
licenses.
