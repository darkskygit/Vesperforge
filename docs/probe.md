# Kernel probe

`vesperforge probe` measures the memory system, the stock MLX operators and the
engine's own Metal kernels on the Mac it runs on. It needs no model, no network,
no compiler and no source tree. It ships in the release archive and in the
Homebrew package.

```sh
vesperforge probe                       # run every case and write one JSON result
vesperforge probe --list                # case ids with an estimated time
vesperforge probe --only ID [--only ID] # rerun single cases (an id, or a prefix ending in '.')
vesperforge probe compare A.json B.json # Markdown table of changes relative to A.json
```

The run prints a summary and the path of the result,
`vesperforge-probe-<chip>-<UTC time>.json` in the current directory unless
`--out` names another path. It exits with status 1 when a case failed or the
memory guard stopped a group.

## What runs

Each case has a stable id that ends in its method version (`.v1`). A change to
how a case measures gets a new version, so one id always means one method. The
list of cases does not depend on the device. A case that cannot run on this Mac
is reported as `skipped` with a reason, so every result holds every id of the run.

| Prefix | Cases |
| --- | --- |
| `hw.read`, `hw.copy`, `hw.take` | FP32 read, read and write, and random 4 KiB row gathers of 16 MiB to 4 GiB |
| `hw.gemm` | BF16, FP16 and FP32 square GEMM of 2048 and 4096 |
| `hw.qmm` | `quantized_matmul` at two projection shapes, six group and bit pairs, 1 to 4096 rows |
| `hw.gather_qmm` | MoE `gather_qmm` for the Flash-Next and Qwen4-35B expert banks, sorted and unsorted, balanced and skewed routes |
| `hw.sdpa` | MLX attention with 256-wide heads and two K/V heads, decode and causal prefill |
| `hw.sched` | idle synchronize, one tiny kernel with and without a fence, 48-kernel chains, `clear_cache` |
| `gdn.update` | gated delta update: MLX, the engine scan and the TB12 kernel |
| `qsa.attn` | sparse attention over a fixed 512-block selection, SIMD-group (`metal`) and NAX routes, head and length sweeps |
| `qsa.rows` | block scoring, selection and attention together on the `metal`, `nax` and `portable` routes |
| `hc` | fused HC norm and write-norm against the reference graph, and 48-layer prefill pipelines |
| `qmv.row`, `qmv.row_gguf` | row-exact decode projections, MLX and NAX verify projections, with direct and GGUF-repacked weights |
| `moe.decode`, `moe.decode_gguf` | fused decode MoE against the MLX gather path |
| `moe.prefill_gate_up` | NAX prefill gate and up projection against the MLX reference |

These are kernel shapes, not end-to-end model shapes. QSA cases use contiguous K/V
without the paged pool. Decode MoE cases use a slice of 24 experts of the 80B
layer geometry. `moe.prefill_gate_up` times the gate and up projection on routes
already sorted by expert, so the segment routing in front of it in prefill is not
in the time. `qmv.row` cases with four rows take the paired path the engine uses.

`qsa.attn.metal.h24.m2048.kv8192.v1` and its 16-head control
`qsa.attn.metal.h16.m2048.kv8192.v1` are the regression entries for the
non-NAX sparse attention kernel. Compare them across releases with
`vesperforge probe compare`.

The probe calls the kernel entry points the engine uses. It builds no kernels of
its own and changes no process setting other than the MLX memory limit of its
workers. Some entry points build their Metal pipelines directly, as they do in the
engine. The parent starts each worker without `VESPERFORGE_*` and `MLX_*`
variables. Engine helpers in the worker still read the environment and keep their
qualification caches, so with those variables removed every helper takes its
default. The QSA cases name their route explicitly, and the 8, 12, 20 and 32 head
counts are outside the production gate, so a case can take a route the engine's
automatic choice would not. Inputs are synthetic and come from fixed seeds.

## Protocol

Each group of cases that share inputs runs in its own worker process. For each
case the worker makes one first call, checks its output, runs one warmup that it
discards, and then times 7 rounds. Each round runs the group's cases in
alternating order. Every timed call starts after the GPU queue is empty and ends
when its work completes. `hw.sched.submit` and `hw.sched.clear_cache` stop the clock
before that completion fence, and `hw.sched.sync` times its one synchronize.

The check covers every output value for finiteness and compares the part the
reference covers (`check.reference_elements`) within the case's tolerance. A case
that fails it gets `check_failed` and no timing. `first_ns` is published only for
a case that passed. It is the first call of that case in its worker and includes
kernel compilation, but not the kernel qualification probes, which run before
any timed call. A reference that uses another case's kernel may have run that
kernel earlier in the same worker, and `--only` changes which cases share a
worker.

A group counts only when its worker writes its end line and exits cleanly.
Otherwise its cases fail with `worker_exit`. A timing that is not a positive
finite number, or a line that does not parse, makes its case `incomplete`.

The choices come from 4,226 points measured on five Macs, four hosted runners
of two sizes each from two providers and one M4 Mac, each with one first call,
one warmup and 7 timed rounds. The four runners present a virtual GPU.

| Choice | Value | Evidence |
| --- | --- | --- |
| First call | reported as `first_ns`, never in the samples | first call over the median: 1.21 to 1.42 at p50, 5.4 to 57 at p90 |
| Warmup | 1 round, discarded | the second call differs from the median by 3.3% to 4.0% at p50 and 21% to 37% at p90 |
| Timed rounds | 7 | between two runners of the same size, the median of the first 3, 5 and 7 rounds differs by 4.62%, 4.04% and 4.51% at p50, so process to process noise dominates |
| Statistic | median, with MAD, range and every sample | between the same two runners, median 4.51% and minimum 3.53% at p50, 24.80% and 25.38% at p90. The median does not follow a single fast round |
| Order | alternating per round | paired variants see the same clock and thermal state |

Compare one id across processes only when the change is larger than twice the
larger MAD of the two runs. `compare` marks smaller changes with `~`, and every
change of a case whose group the memory guard ended.

## Memory guard

A group runs only when the guard can read the host counters (`guard_unavailable`
otherwise) and when its memory estimate fits the budget, the smaller of 25%
of the host memory and 65% of the Metal working set, and leaves 512 MiB free on
the host. Larger groups are skipped with `memory_budget`, so a Mac with more
memory runs larger shapes without an option. While a worker runs, the parent
process samples swap use, swap-outs and memory pressure every 100 ms. Swap
growth or critical pressure ends the worker and marks its unfinished cases
`swap_growth` or `memory_pressure`. After three stopped groups the run stops and
marks the rest `run_stopped`. Swap that grew between the last sample and the end
of a group also counts as a stopped group. Each worker sets the MLX memory limit
to the budget, which is a soft limit: the parent's guard is the protection. The
parent never opens a Metal device.

## Result schema

Readers ignore fields they do not know. Units are part of field names (`_ns`, `_bytes`,
`_ratio`, `_per_s`), except in `summary`, where `unit` names them. The file
holds no prompt text, paths, user or host names, and no error text: every case
that did not pass has a reason from a fixed list.

| Field | Meaning |
| --- | --- |
| `schema` | `vesperforge.measure/1` |
| `protocol` | `p1`. A new timing method or field meaning takes a new version |
| `scope` | `kernels-only`: synthetic kernels without a model |
| `tool` | `version`, `commit` (release builds) and `mlx_version` |
| `host` | `chip`, `model_id`, `cpu_cores`, `performance_cores`, `efficiency_cores`, `gpu_name`, `gpu_cores`, `gpu_architecture`, `nax`, `virtual_gpu`, `virtual_machine`, `ram_bytes`, `metal_limit_bytes`, `metal_max_buffer_bytes`, `os` |
| `guard` | `sampling_failed`, `swap_start_bytes`, `swap_end_bytes`, `swap_peak_increase_bytes`, `swapout_pages_delta`, `compressed_pages_start`, `compressed_pages_end`, `peak_phys_bytes`, `mlx_peak_bytes` and `aborts` (`kind`, `reason`). Counters that could not be read are left out and `sampling_failed` is true |
| `kernel_run` | `warmup_rounds`, `hot_rounds`, `order`, `selection` (`all` or `only`), `budget_bytes`, `started_unix_s`, `duration_ns`, `planned`, `ok`, `skipped`, `failed`, `roofs` and `cleared_environment_count` (the names print on the terminal only) |
| `kernel_run.roofs` | `read_bytes_per_s` (best read of 256 MiB or more) and `bf16_flops_per_s` (best BF16 GEMM) on this Mac |
| `kernels[]` | one entry per case of the run |
| `summary` | timing of each case that passed, keyed by its id |

Each `kernels[]` entry has `id`, `route`, `shape`, `status` (`ok`, `skipped` or
`failed`), `reason` when the case did not pass and `memory_estimate_bytes` of its
group. A case that ran also has `check` (`finite`, `max_abs`, `max_ref_abs`,
`bit_diff_count`, `elements`, `reference_elements`, `passed`) and
`worker_mlx_peak_bytes`. A case whose group the memory guard stopped, or saw swap
grow in, has `group_aborted`, and its cases that had finished keep their result.
A case that passed has `first_ns`, the main operand `bytes` or
`flops`, its rate `rate_bytes_per_s` or `rate_flops_per_s` at the median, and
`roof_ratio` against the same Mac's ruler. `bytes` counts the main operands once
and is not a hardware counter.

Each `summary` entry has `unit` (`ns`), every timed sample in `samples`, and
`median`, `mad`, `range` (slowest minus fastest) and `unstable`. A set is
unstable when its MAD is above 5% of the median or its slowest sample is more
than 1.5 times its fastest. On the five Macs above, the MAD of 90% of the points
was below 5.9% to 8.8%, and 94 to 144 points of each Mac had a spread above
1.5 times. There is no mean.

| Status | Reasons |
| --- | --- |
| `skipped` | `requires_nax`, `not_qualified` (the kernel failed its own qualification probe on this GPU), `shape_unsupported`, `memory_budget`, `low_free_memory`, `swap_growth`, `memory_pressure`, `run_stopped`, `guard_unavailable` |
| `failed` | `check_failed`, `kernel_error`, `worker_error`, `worker_exit`, `timeout`, `incomplete` |

The terminal summary prints the error text of failed cases. The file does not.

A virtual GPU such as `Apple Paravirtual device` sets `host.virtual_gpu`. The
probe and `compare` print a notice that its numbers show direction only.

## Cases outside the default run

These need a specific Mac, real weights or more memory than the default budget
allows. Ask for them by name when a report needs them.

| Case | Why it is not in the default run |
| --- | --- |
| End-to-end prefill and decode stage timing | needs real checkpoint weights and the full session state (paged QSA pool, `SessionTransaction`, streamed weights and PLE, wired budget) |
| Ultra tile and threadgroup tuning | depends on the two-die layout and SLC of one machine class |
| Shapes above 64 GiB (1M-token K/V, full expert banks) | exceeds the budget of most Macs and must not swap |
| Mixed-precision and shared-expert decode at checkpoint shapes | the layout comes from the checkpoint's quantization config |
| Cross-row QSA block reuse and staging ablations | change kernel sources and produce invalid outputs on purpose |
| Forced non-NAX routes of MLX operators on NAX GPUs | MLX picks NAX internally, and the probe does not change MLX settings |
