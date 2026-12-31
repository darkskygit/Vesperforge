# Benchmarks and reproduction

This guide explains how the published numbers are measured, refreshed and reproduced. It holds no result tables. Find
the results here:

- [vesperforge.dev](https://vesperforge.dev): every chart, the full table and the notes for each run
- [`benchmarks/catalog.json`](../benchmarks/catalog.json): the Macs, models, series and public checkpoint labels
- [`benchmarks/results/`](../benchmarks/results/): one JSON file per Mac and model, with the evidence for each cell
- [`README.md`](../README.md): a generated summary for one model

## Hardware

| Chip | Mac | Unified memory | Footprint limit |
| --- | --- | --: | --: |
| Apple M5 Ultra (30-core CPU, 64-core GPU) | Mac Studio | 256 GiB | 218 GiB |
| Apple M5 Max (18-core CPU, 40-core GPU) | Mac Studio | 64 GiB | 52 GiB |
| Apple M5 Pro | Mac mini | 64 GiB | 52 GiB |
| Apple M6 | Mac mini | 16 GiB | 13 GiB |

The M5 Ultra sustains `979.5 GB/s` of GPU memory bandwidth, with a peak of `1.2 TB/s`. The catalog holds the current
list of Macs and their limits.

Every published Vesperforge cell shows no growth in host swap (`vm.swapusage` before and after the cell). A run that
grows swap is rejected.

## Precision and fairness rules

1. **Matched inputs and greedy decoding:** For a direct comparison, match weights and prompts where supported, match
   image resolution and step count, and use greedy text decoding (`temperature = 0`, `top_p = 1`). Document any weight
   or KV format difference next to the result. Cells can be refreshed independently, so check the version of each one.
2. **Default flags only:** Published Vesperforge cells run release binaries with the default `--precision auto` and no
   `VESPERFORGE_*` overrides.
3. **Precision:** `auto` runs bit-exact kernels, plus a short list of named exceptions that are checked against a
   reference within a tolerance. The [architecture guide](architecture.md) lists each exception with its models, batch
   widths and GPUs. Use `--precision exact` for identical output at every batch width.
4. **Real text:** Prompts are real multi-turn sessions, cut at natural turn boundaries near the target length. Do not
   repeat or pad text to reach a length. Each stream of a `W=4` run gets a different session, so prefix caching cannot
   merge them. Some older imported cells used fixed-length or joined prompts, and the site notes say so where known.
5. **Public weights:** Record the public repository of the weights after you verify it. A format label alone, such as
   `4-bit MLX SafeTensors`, means that the source is not recorded. Earlier Vesperforge SafeTensors sweeps of
   Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B on the M5 Ultra used modified weights. Treat cells of those
   models without a recorded repository as unconfirmed.
6. **Other runtimes:** Use the latest release with its lossless acceleration where available, and record the version
   and settings. The oMLX series uses the default server with its speculative head off, and the oMLX Lightning series
   turns it on. Both run up to four sequences without the disk cache. llama.cpp runs with `-ngl 99 -fa on -kvu`.
   inferd runs with `MTP=1`, a `BF16` KV cache for `exact` and an 8-bit one for `fast`. mflux runs every MOSS-Image
   layer in `BF16`. stable-diffusion.cpp uses `--attn-type flash`.

## Metric definitions

`W` is the number of concurrent streams. Text results come from the offline command line (`vesperforge --requests`
with `--streams W`), which aligns nearly matched streams before shared decode (see the [runtime guide](runtime.md)).
The server does not wait for that alignment.

- **Prefill (`tok/s`):** Prompt tokens of all streams divided by the time from the first admission to the last first
  token (`tools/bench_guard.py: prefill_tok_s`).
- **Decode (`TG union`, `tok/s`):** Generated tokens after the first of each stream, `sum(output_tokens - 1)`, divided
  by the union of the `[first_token, last_token]` intervals. Idle gaps do not count
  (`tools/bench_guard.py: decode_union_tok_s`). A runtime that starts to decode one stream while others still prefill
  gets a lower `TG union` and an earlier first token.
- **Steady decode (`tg_active`, `tok/s`):** The same tokens divided by the wall time of the native decode steps that
  produced them. Overlapping batch time counts once. Prefill, waits for alignment and warm-up do not count. The value
  is `null` without complete step timing.
- **`E2E` (`s`):** Time from batch admission to the last token.
- **`TTFT` (`s`):** Time to the first token of the earliest stream (`ttft_min`) and of the latest (`ttft_max`). Older
  imported cells can lack `ttft_min` and `E2E`.
- **Warm-up:** A request with `"warmup": true` stays out of the `timed_*` summary fields. A decode call that carries
  at least one other request counts once at its full wall time. `timed_native_tg_active` divides the tokens of those
  other requests by that time. The `decode_seconds_by_width` of a request row is a share of each call and not a rate
  denominator.
- **Peak memory (`GiB`):** The highest process `phys_footprint` over the whole run, in units of `1024^3` bytes.
- **Guard stop:** `tools/bench_guard.py: run_guarded` stops a cell when the footprint passes the limit of the Mac or
  host swap grows. It watches the process group until every member exits. Members that outlive the leader by more than
  `WATCH_ORPHAN_GRACE_S` count as a violation, and so does a live member that cannot be read.

Timing comes from inside the engine or from the client. Client timing uses the first and last events that carry tokens
and includes transport.

## Refresh published benchmarks

The site build reads `benchmarks/catalog.json` and `benchmarks/results/<machine>/<model>.json`. The catalog defines
the hardware, public checkpoint labels, model IDs, series and eligible cells. Ingest updates the result JSON. With
`--sync-docs` it also updates the generated summary in `README.md`. Commit the result JSON, `README.md` if it changed
and any refreshed link preview.

Receipts contain public IDs, metrics and evidence such as release and binary hashes, measurement time and guard
results. Transfer the receipt JSON for ingest. Keep weights, fixtures, raw logs, release and quantization caches, and
generated sample images out of Git. Use public checkpoint labels and keep private paths, hostnames, credentials and
prompts out of receipts and published data.

From the repository root on a supported, idle Mac, set `release` to the official tag to measure. The examples assume
you verified the local weights came from `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` and prepared fixtures alongside the
checkout. Omit `--cells` to run the whole curve. Use `run --dry-run` with the same arguments to list the selected
cells.

After you verify the Hugging Face source of the local weights, pass `--checkpoint` with the exact `owner/repo` entry
approved for the selected panel and series in `publicCheckpoints`. The benchmark site shows the recorded repository
for successful points that have one. Quote combined entries with names separated by ` + `. The runner checks the
catalog and records the declared source in the receipt.

Omit the flag if the source is unconfirmed. Repeat the value when resuming a receipt that records it. When the CLI
writes successful Vesperforge results without a repository label, it reminds you to pass `--checkpoint` to
`tools/bench run` after verifying the source.

```sh
release=vX.Y.Z
tools/bench preflight
tools/bench run --release "$release" --model qwen4 \
  --checkpoint mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --model-path ../weights/qwen4 --fixtures-dir ../fixtures/qwen4 \
  --out ../qwen4-receipt.json --ingest-repo . --sync-docs
```

On a measurement Mac without Xcode Command Line Tools or Node, use `uv` with Python 3.12 or an installed Python 3.11
or newer. The official archive supplies the runtime and Metal library. Run the same command through `--out`.

```sh
release=vX.Y.Z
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

Use `tools/bench fetch-release --release "$release"` to download and verify the archive once. Pass its printed
`cache_dir` as `run --release-cache <dir>`. To run offline, copy that directory to the measurement Mac first. The
runner rechecks the archive and checksum and unpacks into its own working directory. Pass `--expected-tar-sha256` to
pin a known archive digest.

### Fixtures and measurement

- For text, put exactly `W` measured JSONL rows in `<stop>/w<W>.jsonl` inside the fixture directory (for example,
  `8K/w4.jsonl`). If that file is absent, the runner reads the first `W` measured rows from `<stop>.jsonl`. Each row
  supplies one distinct `prompt` or `prompt_ids`. The runner skips rows marked `warmup: true` and adds its own
  warm-ups. For multi-turn inputs, cut prompts at natural turn boundaries near the target. Use actual input token
  counts for throughput.
- Official text runs use `--precision auto`, ignore EOS and require exactly 128 output tokens per measured request.
  Timings exclude warm-up and use the [metric definitions](#metric-definitions) above. For `--series vf_gguf`, pass a
  GGUF file or a directory containing one. The runner warms up conversion before measuring.
- For each successful text cell, the receipt puts `inputTokens` and `outputTokens` beside `metrics`. Each array holds
  one positive integer per stream in submission order, taken from the CLI's actual counts. Use fixture targets to
  prepare requests and CLI counts to record them. Ingest stores the arrays in `measured` provenance, which the site
  projection omits. History marked `legacy_imported` keeps its original evidence. Image and stopped cells omit token
  counts.
- The catalog's top-level `promptTokenRanges` gives an inclusive `[min, max]` per text stop. A panel can set
  `fixedInputTokens` to require an exact count at selected stops for `vf`. GGUF retokenizes the input and uses the
  shared ranges. These rules catch requests in the wrong stop. The checkpoint defines the engine's context limit, and
  distinct prompts can meet the same count rule.
- For images, put the prompt in `prompt.txt`, pass the model ID and weights, and select resolutions with `--cells`
  (for example, `--model moss --cells 1:1024x1024`). The image adapter sets seed 42 and the model's schedule. It
  records seconds per image and peak physical memory, then removes each sample image.
- Use `--cells 4:1024x1024` only for the MOSS-Image four-image queue on M5 Ultra. One process renders images serially
  with seeds 42 through 45 and reuses the loaded weights. Use the same top-level CLI `seconds` field as in the
  single-image run. Divide the queue total, including the first image, by four for seconds per image. Record peak
  physical memory for the whole queue.
- MOSS-Image runs at both widths must report the planned seeds, 50 full steps, Euler, `auto` precision, no cached steps
  and no fallbacks. The 16 GB panel uses 8-bit weights, for which `auto` reports `exact` as the used route.
- Runs use the official release with a clean engine environment. The guard requires zero host swap growth and peak
  physical memory within the catalog limit. Preflight checks host load and competing processes.
- During measurement, the runner pauses and restores an idle oMLX launch agent it can identify. A single standalone
  listener may stay online if it has no active or queued requests, models loaded or loading, or model memory in use.
  The runner checks it before and after each cell using read-only health and status requests. A listener change,
  restart or request activity stops the run before the cell is saved. Use `--omlx-url` with a loopback health URL to
  select the endpoint if needed.

### Resume and publish

The runner saves each successful cell to the receipt. After an interruption or guard failure, pass the same inputs and
`--out` to skip saved cells. Use a fresh output for changed inputs. `--overwrite` reruns the selected cells and
replaces the receipt when the first cell succeeds. Ingest can take a receipt with a subset of cells. For a failed
same-machine run, `--allow-partial-ingest` opts in to importing cells already saved.

To refresh an existing competitor text cell, use `tools/bench ingest <receipt.json> --sync-docs` with an
`externalText` receipt. Record the engine version, the panel and series' approved checkpoint, clock, measurement time,
`wallNs` and `peakBytes` from one run. Include `artifactSha256`, `modelSha256`, `fixtureSha256` and `configSha256`.

For a successful run, set `benchGuardOk` to `true` and `swapDeltaMib` to `0`. Record each lane's admission, first and
last token times in nanoseconds from the earliest admission. Admit every lane before any produces a token. Each lane
must report a prompt count in the catalog range, 128 output tokens and zero cached tokens.

Use `clock: "engine"` for engine-side times. Use `clock: "sse"` for client-side times, marking token arrival when the
client receives a complete event carrying generated tokens. This includes transport time. For SSE, discard a run if
any lane's first token-bearing event contains multiple generated tokens. Ingest derives TTFT, E2E and throughput from
the lane evidence.

Successful engine-clock receipts may include `evidence.activeDecodeNs`. This must be a positive integer no greater
than the union of the lanes' first-to-last token intervals. Ingest computes `tg_active` as `127 * W` divided by active
decode time in seconds. Without native timing evidence, `tg_active` stays `null`.

For a guard stop, keep the same receipt kind, identity and run evidence. Set `benchGuardOk` to `false` and record the
observed `swapDeltaMib`. Peak footprint must exceed the host's memory cap or swap growth must be positive. Omit
`lanes` and `activeDecodeNs`. If both limits are exceeded, ingest records `swap_guard`. Guard stops show peak
footprint and leave timing and throughput blank.

To add or refresh a competitor image cell, use `tools/bench ingest <receipt.json> --sync-docs` with an `externalImage`
receipt. Record the engine version, the panel and series' approved checkpoint, `streams: 1`, the resolution stop,
measurement time, `wallNs`, `peakBytes`, `artifactSha256`, `modelSha256` and `configSha256`. For a successful run, set
`benchGuardOk` to `true`, `swapDeltaMib` to `0` and record `generationNs` no greater than `wallNs`. For a guard stop,
set `benchGuardOk` to `false`, omit `generationNs` and record the peak footprint or positive swap growth.

Ingest skips identical evidence and rejects older releases or conflicting measurements for the same release. Check the
stored cell before replacing it. For an intentional single-cell replacement use `ingest --expected-prev
<cellDigest>`. Use `--force` only for an intentional downgrade or conflict override. An invalid batch fails before any
result is written. If ingest fails after measurement, keep the receipt and retry ingest. If the summary in `README.md`
falls out of sync, run `tools/bench sync-docs`.

After ingest, regenerate the link preview with Chrome available and check the site from the same checkout.

```sh
(cd site && npm ci && npm run og && npm run build && npm test && npm run check)
tools/bench verify --release "$release" --machine m5-ultra --model qwen4 --series vf
tools/bench status --release "$release" --machine m5-ultra --model qwen4 --series vf
```

Use the IDs for the run you are checking. Both commands validate all result files, the `README.md` summary and the OG
PNG stamp before reporting release gaps for the selected scope. `status` exits nonzero if an eligible cell is missing
or uses a different release. `verify` reports gaps and exits nonzero if validation fails.

After the gap count, `status` also lists successful points from the requested release on stderr when their series has
approved public checkpoint candidates and their cells have no recorded repository. Omit the scope flags to report the
whole matrix. Add `--online` to check recorded versions against published tags.

After deployment, verify the refreshed values and version in the matching machine and model panel on
[vesperforge.dev](https://vesperforge.dev/) and check the live link preview if its figures changed.

## Reproduction commands

To ingest and verify an existing receipt directly with Node, use these commands from the repository root.

```sh
node benchmarks/ingest.mjs ../qwen4-receipt.json --sync-docs
node benchmarks/verify.mjs
```

The examples below use the installed command. For a local build, use `target/release/vesperforge`.

### Single-stream (`W=1`) text run

For a quick check, run one prompt. It stops at the end token, so it can produce fewer than 128 tokens:

```sh
vesperforge \
  --model /path/to/Qwen4-35B-A3B \
  --prompt-file session_1m.txt \
  --max-tokens 128 \
  --json
```

Pass `--precision exact` to force pure reference execution with `0 ULP` width invariance:

```sh
vesperforge \
  --model /path/to/GLM-5.3-Flash \
  --prompt-file session_200k.txt \
  --max-tokens 128 \
  --precision exact \
  --json
```

To reproduce a published `W=1` cell, use `--requests` with one session. Set `max_tokens: 128` and `ignore_eos: true`
in its JSONL row:

```sh
vesperforge \
  --model /path/to/Qwen4-35B-A3B \
  --requests batch_1x1m.jsonl \
  --streams 1
```

`tools/bench run` uses this form and adds a short warm-up request.

### Four-stream (`W=4`) concurrent text run

Create a JSONL file with four distinct sessions (`id`, `prompt` or `prompt_ids`, `max_tokens: 128`,
`ignore_eos: true`) and run:

```sh
vesperforge \
  --model /path/to/Qwen4-35B-A3B \
  --requests batch_4x1m.jsonl \
  --streams 4
```

The final JSONL summary object (`crates/vf-cli/src/batch.rs`) reports `completed`, `failed`, `decode_steps`,
`decode_seconds` / `tg_active_seconds`, `native_tg_active`, `timed_decode_steps`, `timed_native_tg_active`,
`wall_seconds`, `physical_peak_bytes`, `mlx_peak_bytes`, `swap_increase_bytes` and sentinel counters, while
per-request JSONL records emit `input_tokens`, `output_tokens`, `first_token_s` and `last_token_s` from which
`tools/bench_guard.py` derives `prefill_tok_s` and `decode_union_tok_s` (`sum(output_tokens - 1)` over the strict
interval union).

### Diffusion image generation (`MOSS-Image`)

Single image (`1024x1024`, 50 steps):

```sh
vesperforge image \
  --model /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 \
  --output image_01.png
```

Four-image hot-weight queue (`--queue jobs.json`):

```sh
vesperforge image \
  --model /path/to/MOSS-Image \
  --prompt "A detailed studio photograph of two ceramic vases on warm oak." \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 \
  --queue jobs.json
```

### Native operator parity and memory-streaming checks

Build and run `tests/native_*.cpp` operator parity suites with `python3 tools/run_native_tests.py` (`--list`,
`--suite NAME`, `--affected PATH`, `--all-synthetic` or `--compile-only`). Fused kernels on the `exact` and
`auto` paths must match the stock MLX graph at `0 ULP`, except for the approved exceptions listed in the
[architecture guide](architecture.md). Those are checked against their reference within a tolerance. Run the full Rust
and Python test suites with:

```sh
DYLD_LIBRARY_PATH="$MLX_ROOT/lib" cargo test --workspace --lib --bins --tests --release --locked
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

### Kernel probe

`vesperforge probe` times the memory system, stock MLX operators and the engine's kernels with synthetic inputs and no
model. Use it to compare a kernel change across releases or one release across Macs. It does not produce the published
model numbers. See [`probe.md`](probe.md).

## Multi-context scaling policy

- Models with fast prefill (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`) are measured at `8K`, `32K`, `64K`, `128K`,
  `256K`, `512K` and `1M`, at both `W=1` and `W=4`.
- Models with slower prefill (`GLM-5.3-Flash`, `DeepSeek-V4.1-Flash` and `Qwen3.8-27B`) are measured at `8K`, `32K`,
  `64K`, `128K` and `200K`, at both widths.
- `Ling-3.2-air` and `Inkling-2-Mini` are measured at `8K`, `200K` and `1M`, where memory and run time allow.
- Macs with less memory stop at the largest context that fits. The catalog lists the stops for each Mac and model.

Labels name the target length. Receipts record the exact input token counts.

## Third-party attribution

Vesperforge links unmodified Apple MLX (MIT) and adapts select Metal kernels from oMLX (Apache-2.0) under
`native/vendor/`. See [`THIRD_PARTY.md`](../THIRD_PARTY.md) for versions, commit hashes, file lists and licenses.
