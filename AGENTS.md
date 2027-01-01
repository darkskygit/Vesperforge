# Working on Vesperforge

These rules apply to the whole repository. [README.md](README.md) is the entry point.
The complete manual lives in `docs/`. Read the relevant section before changing code.

## The parts

- `src/`: the `vesperforge` engine library. It owns admission, tokenization, chat templates and dialects,
  grammar masks, the streaming tool-call parser, the scheduler (`src/scheduler.rs`, `src/text_engine.rs`),
  precision plans (`src/precision.rs`), the sentinel (`src/sentinel.rs`), checkpoint load policy
  (`src/load_policy.rs`), the context store (`src/context_store/`), checkpoint conversion (`src/quantize/`)
  and upscaling (`src/upscale/`). `src/bin/` holds the internal `vesperforge-lossy-gate` probe.
- `crates/vf-cli/`: builds the `vesperforge` binary. It owns the single-prompt and offline batch entry points
  and the `serve`, `image`, `upscale`, `probe` and `quantize` subcommands. The default `serve` feature
  enables the `vf-serve` dependency.
- `crates/vf-serve/`: the daemon library. It exposes server startup and the HTTP/SSE and WebSocket
  Responses API, Chat Completions and image jobs. Its wire contract is `docs/text-api.md`, `docs/runtime.md`
  and `docs/operations.md`.
- `crates/vf-harness-proto/`: zero IO data types shared by the harness and its web client: commands, events,
  JSON-RPC frames, view specs and the bounded expression evaluator. It also provides shared declarative theme
  evaluation and embeds `web/assets/theme-tokens.json` at compile time.
- `crates/vf-harness/`: the `vf-harness` crate. It builds `vesperforge-harness` with the `serve`, `acp`, `run`
  and `js-worker` modes. It never depends on the root `vesperforge` crate. `src/kernel/` and `src/ext/` must not
  reference `src/front/` or an HTTP crate, which `tests/architecture.rs` checks. Its contract is
  `docs/harness/architecture.md`. The MCP client lives in `builtin/mcp.rs`. Only the private
  harness home or an explicit `--mcp-config` can supply stdio servers.
  ACP session attachments accept Streamable HTTP servers.
- `native/`: C++20 model graphs and Metal kernels on Apple MLX, behind a small C ABI (`native/mlx_ffi.cpp`).
  `build.rs` compiles the translation units it lists and links MLX from `MLX_ROOT`.
- `native/vendor/`: adapted third-party Metal kernels. Each file keeps its upstream license.
- `tests/`: `native_*.cpp` operator parity suites, Rust integration tests and Python harness tests.
  `crates/vf-serve/tests/` holds daemon library tests. `crates/vf-cli/tests/` holds CLI integration tests.
- `web/`: the independent Rust workspace (`vf-gpui`, `vf-web`, `vf-desktop`) for the browser Wasm client and native
  macOS desktop shell.
- `plugins/`: bundled harness plugins and their manifests.
- `benchmarks/`: `catalog.json`, `schema.json`, `results/` and the verification and ingestion scripts (`verify.mjs`,
  `ingest.mjs`, `view.mjs`).
- `tools/`: validation, benchmark and lossy-gate harnesses, and `tools/release.sh`. Six manual operator tools also live
  here: `curate_1m_harness_fixtures.py` (builds local 1M `--requests` JSONL from local sessions with `tokenizers` and a
  checkpoint), `session_bench_curate.py` (mines and redacts local transcripts into session-bench manifests),
  `moss_compare.py` (creates matched CPU noise or compares Comfy workflows against MOSS-Image), `validate.py` (runs
  end-to-end text and image checks against a live model), `package-macos-app.sh` (assembles an unsigned
  `Vesperforge.app` bundle or DMG from built binaries) and `wasm_frame_bench.mjs` (times built Wasm frames in headless
  Chromium).
- `site/`: the `vesperforge.dev` page and its Cloudflare Worker. `site/README.md` holds its rules.
- `Formula/vesperforge.rb` and `.github/workflows/release.yml`: the Homebrew formula and the tagged release build.

## Keep these files true

- If a change makes a path, command, flag or invariant in this file, `README.md`, `docs/` or `site/README.md` false,
  update that file in the same commit.
- Put a rule here once, short, with its reason. Do not repeat code or comments. Do not add dates or names.
- Keep code, comments, docs and commits free of internal process words: iteration numbers, review roles,
  agent or tool names, machine names, private paths and private checkpoint names.

## Engine rules

### Full context, no fixed ceilings

- Support the full `max_position_embeddings` from the checkpoint's `config.json` (1M tokens and more). Never hardcode
  a context ceiling such as 200K or 256K in the scheduler, the FFI or a kernel. A limit comes from the checkpoint, the
  request or the memory budget.
- `--prompt` generates until EOS or the end of the context. Do not add a fixed default token cap to it.
- Grow KV and index buffers on demand (`native/kv_capacity.hpp`). Never preallocate the full context.
- A selection mask or index that can exceed one machine word must keep a multi-word path. Keep the single-word fast
  path beside it.

### Exact by default

- `--precision exact` (`Plan::EXACT`) is bit-exact across widths and runs.
  A fused kernel enters the default path only after `tests/native_*.cpp` shows
  `0 ULP` against the stock MLX graph, subject to the named tolerance exceptions below.
- Approved reference-tolerance exceptions: QSA sparse prefill attention, GLM-5.3 sparse MLA prefill attention (`native/glm_mla_prefill.hpp`), MOSS-Image BF16 and NAX online `int8_convrot` W8A8 block projections (`VESPERFORGE_MOSS_W8A8=0` selects native BF16), Ling-3.2 fused Metal kernels (`C_BAILING_PREFILL`), ERNIE-5.5 prefill (`C_ERNIE55_PREFILL`), DeepSeek-V4.1 sparse prefill (`C_DS41_PREFILL`), affine NAX decode projections (`C_VERIFY_NAX_QMV`), NAX BF16 decode SDPA for Qwen3.8-27B and Inkling-2 (`C_VERIFY_NAX_SDPA`), and fused hyperconnection decode projections (`native/flash_hc_v2.hpp`).
- See [precision plans and certification](docs/architecture.md#4-transactional-state-precision-plans-and-memory-residency)
  for the scope of each exception.
- Rust parses the plan in `src/precision.rs` and passes it per FFI call. Never latch it in
  a process-wide static. Only test and probe harnesses use `native/precision_env.hpp`.
- Promote an explicit lossy plan only after `tools/lossy_gate.py` and the paired
  `tools/session_bench_eval.py` pass, or through a named tolerance exception with
  passing rollback and width checks, applicable speculative verification, and a
  paired session benchmark without accuracy loss. Keep the lossy thresholds fixed.
- A lossy lane must roll back to the exact plan through `SessionTransaction`
  without a copy.
- `VESPERFORGE_*` variables select stock controls for A/B runs. Keep the qualified
  route as the default and document each variable where the code reads it.

### Delete what does not pay

- Before a change lands, remove each experimental path, flag or kernel that measured no gain (`<= 0`) or that no
  default reaches. Do not keep dead code for later.
- Fix the structure, not the symptom. Prefer a smaller design over a new layer. Do not stack fallbacks or workarounds.
- Do not add reserved fields, unused interfaces or fallback branches that hide an error.
- Make a clean breaking change when renaming or refactoring a CLI flag, environment variable or internal interface, and
  delete the old name instead of keeping an alias or compatibility shim.

### Concurrency and unified memory

- Serve concurrent streams with ragged cohort prefill and batched decode. Never fall back to serial queues. Never turn
  off MTP to make batching work.
- Batched decode reads each weight once for all ready lanes (`native/row_exact_qmv.hpp`). On exact routes it keeps
  each row's reduction order, so `W > 1` matches `W = 1` at `0 ULP`. Batched MTP verifies `2W` rows in one trunk pass.
- On NAX GPUs, Qwen3.8-27B and Inkling-2 can use BF16 decode attention for one to four greedy lanes at any
  context length within FP32 reference tolerance. Exact, sampled and constrained lanes keep the bit-exact path.
- Build every custom kernel in `native/` with `vf::metal_kernel` (`native/metal_kernel.hpp`), never
  `mx::fast::metal_kernel`. On an older GPU without NAX a pipeline can allow fewer threads than a launch asks for,
  and MLX then refuses the launch.
- Design a kernel from the unified-memory limits: bandwidth, SLC reuse, register pressure and sync fences
  ([M5 roofline](docs/architecture.md#7-apple-m5-roofline-reference)).
- A run must not swap. Do not trade throughput for a fixed memory line without a measured cost per GiB. The wired and
  admission budgets live in `src/load_policy.rs` and `src/governor.rs`.

## Build and test

Harness and Web changes run Linux tests and browser checks in `.github/workflows/harness-ci.yml`. Every run keeps
`crates/vf-harness/tests/architecture.rs`, harness crate changes outside `tests/architecture.rs` run the harness
tests on macOS, and desktop or shared Web crate changes run `vf-desktop` tests on macOS. Changes scoped to
`web/crates/vf-desktop/` skip the Linux browser steps while keeping the architecture and workspace Rust checks.
Run the checks for the paths you changed before you push.

```sh
export MLX_ROOT=/path/to/mlx                     # tools/release.sh mlx <dir> fetches the pinned MLX
RUSTFLAGS="-D warnings" cargo build --workspace --bins --release --locked
DYLD_LIBRARY_PATH="$MLX_ROOT/lib" cargo test --workspace --lib --bins --tests --release --locked
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

- A change in `native/` runs the `tests/native_*.cpp` suites for the operators it touches through
  `tools/run_native_tests.py`, which compiles suites with `-Werror`. Use `--list` to inspect available suites,
  `--suite NAME` to select by name, `--all-synthetic` to run synthetic modes across all suites (compiling suites that
  require external weights), `--affected PATH` (repeatable with existing repository-relative source paths) to select
  suites by dependency, and `--compile-only` to build any selection without running it.
- A new native translation unit goes into the file list in `build.rs`.
- Keep tests deterministic with fixed seeds and synthetic weights. Never add sleeps, retries or longer timeouts to hide
  a flaky result. Find the uncontrolled input and remove it.
- Synchronize tests with events, channels, pipes or paused Tokio clocks.
  `crates/vf-harness/tests/architecture.rs` rejects wall-clock waits in the Rust
  suites and browser scripts under `tools/` and `web/`. Run the discovered
  scripts in `.github/workflows/harness-ci.yml`. Offline fixtures may wait for
  rendering. Browser tests must wait on a settled predicate such as
  `waitIdleFrames`.
- Give each test a name that matches what it asserts. Put similar cases in one table-driven test.

### Tiered verification and benchmark discipline

Run the narrowest check that proves or falsifies a change before escalating to full builds or long-context benchmarks:

1. **Tier 0 (local check, under 90s):** Build only the touched binary (`cargo build --release -p vf-cli --no-default-features --locked`)
   and run filtered unit tests (`cargo test --release <filter>`). For changes to `vf-serve` or the `serve`
   subcommand, run `cargo test --release --locked -p vf-serve` or `cargo test --release --locked -p vf-cli`
   for the affected package. Keep default features enabled so the CLI includes `serve`.
   Run only native suites that include the edited headers. Keep millisecond wall-clock
   assertions out of correctness tests. Measure speed in benchmark probes.
2. **Tier 1 (short-window signal gate, 1 to 3 min):** Never test a decode, MTP, sampling or MoE dispatch change by
   prefilling 200K or 1M tokens first. Measure acceptance rate and decode speed on a 4K to 16K prompt (256 generated
   tokens) or restore a saved `ContextStore` segment snapshot for zero-prefill long-context decode. Measure prefill
   kernel changes on 16K to 32K tokens (four to eight steady-state chunks). Drop any change that regresses or gains
   `<= 0.5%` at Tier 1.
3. **Tier 2 (targeted cell re-run):** When a batch of changes trims a branch or tunes one model's kernel, re-run only
   the benchmark cells whose code path changed. Key benchmark caches by per-model source inputs or explicit cell
   filters rather than whole-binary hashes, so CLI, docs, `site/` or single-model edits never invalidate unrelated
   model baselines. Run a single 200K or 1M cell during development only when the change targets full-window paging, memory
   watermarks or cross-chunk attention.
4. **Tier 3 (release gate, once per batch):** Run the full workspace build and test suite, all `tests/native_*.cpp`
   parity suites and the full 8-cell 200K/1M matrix once, after all positive changes are locked, zero-gain branches are
   deleted and CLI/docs updates are assembled.

## Numbers and the site

- `benchmarks/catalog.json` and `benchmarks/results/` hold the benchmark data. Use `tools/bench` to measure
  release binaries and ingest receipts with `--sync-docs`. Follow the [release benchmark workflow](docs/benchmarks.md#refresh-published-benchmarks).
- Publish absolute values from official release binaries with default precision and no engine environment overrides.
  Keep rows that did not improve. Keep fixtures, weights and logs outside Git.
- After a benchmark data or brand change, regenerate the link preview, build and check the site, and verify
  the benchmark data before deployment. Check the deployed page and preview against the refreshed data.
- For visual changes in `site/`, attach before-and-after screenshots to the pull request, plus a short video for motion
  or timing changes. Never commit pull-request-only assets.

## Licenses and data

- Vesperforge is `AGPL-3.0-only`. Take third-party code only under a license that `THIRD_PARTY.md` shows to be
  compatible (Apache-2.0 or MIT). Put it under `native/vendor/` with its `SPDX-License-Identifier` line, the SHA-256 of
  the upstream source and its license text, and add a row to `THIRD_PARTY.md`.
- A file outside `native/vendor/` that adapts an upstream algorithm says so in a header comment and is listed in
  `THIRD_PARTY.md`.
- Never commit model weights, `.metallib` files, private session corpora, real user prompts, credentials or files from
  private machines. `.gitignore` excludes the usual paths. Tests and docs use synthetic data and fictional values.

## Commits and history

- Write commit messages in English. Use one line: `{type}({scope}): {summary}`. Types: `feat`, `fix`, `perf`,
  `refactor`, `test`, `docs`, `build`, `ci`, `chore`. Use one scope word (for example `engine`, `runtime`, `serve`,
  `cli`, `glm`, `qsa`, `site`, `release`), never a comma-separated list. Cluster multi-area commits under one parent
  scope. Start the summary with a lowercase imperative verb and say what changed.
  Example: `fix(cli): generate --prompt until EOS`.
- Do not name the project in the summary. Do not use marketing words (fast, powerful, seamless) or internal design
  names that the code does not use.
- Write prose in docs, comments, error messages and commit messages in plain active-voice English: one name per thing,
  short common words, no semicolons and no em or en dashes.
- Add no trailers and no body: no `Co-authored-by`, no tool or model attribution.
- Author and committer are `DarkSky <darksky2048@gmail.com>`.
- Never force-push `main` and never rewrite published history. Squash each batch of work into one commit and append it.

## Releases

- The root `[workspace.package]` version covers the engine, CLI, serve and harness crates. Keep it
  in sync with the independent web workspace version in `web/Cargo.toml` and both lockfiles.
  The release tag uses `v<version>`.
- Push the tag `v<version>` to build, test, package and publish the archive. After the release, set the new URL and
  `sha256` in `Formula/vesperforge.rb` in a separate `chore(release)` commit.
- The MLX pin lives in `tools/release.sh` (`MLX_VERSION`, `MLX_WHEEL_SHA256`). Change `THIRD_PARTY.md`
  and the release notes in `.github/workflows/release.yml` with it.
