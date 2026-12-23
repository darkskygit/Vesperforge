# Runtime

Vesperforge separates checkpoint execution from transport. The root package owns
synchronous MLX and Metal execution. The `vf-serve` package owns HTTP, WebSocket,
metadata and request lifetimes. The root package has no direct dependency on Tokio,
axum or rusqlite.

## Ownership and fences

A single device thread creates, advances and destroys native runs. Host
preparation tokenizes, renders, compiles grammars and probes snapshot metadata
before admission, then reads only the winning snapshot payload on a worker
thread after admission reserves a lease, so the device thread only imports
snapshot bytes and rejected requests read no snapshot data.
A prepared request carries its memory estimate and creates its session only on
the device thread. The backend must return from each step after device
completion. Process-wide MLX memory and math settings belong to the device
owner.

The coordinator chooses one runnable operation at each fence across text
decode, text prefill, image steps and cooperative model load shards
(`WorkClass::ModelLoadShard`). All text lanes share one operation, the text
scheduler (`src/text_engine.rs`), whose step is one tick. It runs as text
decode while some lane can decode and as text prefill otherwise, ahead of image
work. Image work yields after a staged model phase, denoise step, MOSS-Image
DiT block group, upscale tile or global-statistics barrier. Once an operation
exceeds `device_max_wait_ms`, it competes in arrival order ahead of the normal
priorities. A turn can still wait for the current fence and earlier overdue
operations.

## Text scheduler

In `vesperforge serve` (`src/text_engine.rs`), a tick exports due prompt
snapshots and then runs one decode step or one prefill step. A prefill tick
exports every due snapshot first, so lanes that reach a snapshot boundary
together keep prefilling as one cohort. A decode tick exports at most one. Wall-clock
deficit round robin gives decode and prefill equal device time while both have
work and all of it to the side with work when the other has none. A decoding
lane runs again once prefill has taken `100 ms` (`PREFILL_SLICE`) since its last
decode step, after the running layer or step ends. This holds even when a decode
step costs more than the slice and prefill is owed more time. On
DeepSeek-V4.1-Flash, a text prefill step can stop between two layers. Any step
stops at the end of the slice when other lanes decode, and when a request is
cancelled. A step of long prompts also stops when a request arrives, except in
the long turn that follows a burst of short steps. The rest of a stopped step
continues with the same bits. The engine holds at most one stopped step of short
prompts and one of long prompts, and each class finishes its stopped step before
it starts another. A held step keeps the trunk state of its rows in memory. A
step that nothing waits for runs whole. Cancelling one lane of a stopped cohort
finishes the step for the others. In a mixed prefill queue, short prompts
(`<= 2048` remaining tokens, `PREFILL_SHORT_TOKENS`) run ahead of long prompts
for at most `3` consecutive short-priority steps
(`PREFILL_SHORT_BURST_LIMIT`) before a long prompt gets a turn, and ragged
cohorts pack under `CohortOrder::Fair` so short tails finish without waiting on
a long lead while long prompts still advance in fair rotation. On
DeepSeek-V4.1-Flash, short and long prompts of a mixed queue take separate
steps, because a lane that joins or leaves a cohort with deferred decoder-cone
work makes the device replay that work. A long prompt keeps its class while it
holds a cohort, so it finishes in that cohort even after its last `2048` tokens
begin. Both classes keep their turn counts and rotation when the queue changes
between mixed and single class, so the lane at the head of each class advances
even if the other class comes and goes. There is no hold
that keeps ready lanes waiting for a sibling in `vesperforge serve`.

In offline CLI `--streams` batch mode (`crates/vf-cli/src/batch.rs`), prefill keeps
`CohortOrder::LongestRemaining` with a bounded `sibling_converge` window to
align prefill completion of nearly matched lanes so concurrent generation
shares full-width batched decode steps instead of stranding one lane alone:
`8192` remaining tokens for `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` with
batched MTP, `4096` remaining tokens for `GLM-5.3-Flash` with NextN, `4096`
remaining tokens always for `DeepSeek-V4.1-Flash`, `Ling-3.2`, `Inkling-2-Mini`,
`ERNIE-5.5` and `Qwen3.8-27B`, and disabled for other models (such as
Flash-Next and GLM without MTP). Lanes further apart than that window proceed
without unbounded blocking.

Ling-3.2 offline cohorts give each lane segments of up to 4096 tokens in
longest-remaining order. Hosts below 128 GiB keep a 1024-token prefill
schedule, which caps each segment at 1024. Online serving keeps its fair
2048-token rotation.

Each request's `prefill_seconds` sums the duration of the prefill steps that
advance that request.

- Decode takes the ready lanes of one precision plan from a rotating cursor.
  DeepSeek-V4.1-Flash takes up to 32 lanes per tick. Other models take up to four.
  Greedy lanes on their MTP timeline verify `2W` rows in one trunk pass. The
  pass stays row-exact outside the certified routes. In `--precision auto`,
  one to four greedy lanes on Qwen3.8-27B take the certified
  `C_VERIFY_NAX_SDPA` decode attention at every context length on NAX GPUs,
  and two to four greedy lanes on Qwen3.8-27B or Qwen4-35B-A3B take the
  certified `C_VERIFY_NAX_QMV` affine NAX projections (giving Qwen3.8-27B
  `C_VERIFY_NAX_QMV | C_VERIFY_NAX_SDPA` at width two to four) while keeping
  MTP pair verification active. Sampled or constrained lanes, Qwen4-35B-A3B at
  width one, GPUs without NAX and `--precision exact` use the exact plan on
  these models. In `auto`, one to four greedy Qwen3.8-27B lanes with
  `--draft-model` also use `C_VERIFY_NAX_SDPA` on NAX GPUs. A single greedy
  unconstrained lane adds `C_VERIFY_NAX_QMV` for eight-row verification with
  a Q4 draft, a block size of at least eight and supported affine target
  projections. Other draft and target formats keep SDPA if available.
  Margin capture disables the combined plan. At width two or
  more, certified native MTP takes priority when the head is loaded and no
  explicit candidate override is set. The batch CLI loads no native MTP head
  with `--draft-model`, so it keeps the external draft at every width.
  The scheduler requires at least two matching lanes to use a
  scheduler-selected native `C_VERIFY_NAX_QMV` plan on a device call.
  Eligible single-lane external verification keeps its combined plan. When a
  multi-lane Qwen3.8-27B cohort shrinks to one lane, the scheduler strips
  `C_VERIFY_NAX_QMV` and keeps `C_VERIFY_NAX_SDPA` active. An explicit
  candidate override or direct session plan keeps `C_VERIFY_NAX_QMV` at width
  one. Flash-Next uses `C_VERIFY_NAX_QMV` only as an explicit candidate.
  `C_VERIFY_NAX_QMV` projects affine weights with groups of 64 and 128. Weights
  with groups of 32, such as repacked GGUF tensors, take the separate explicit
  candidate `C_VERIFY_NAX_QMV_G32` (`VESPERFORGE_CANDIDATE_PLAN=C_VERIFY_NAX_QMV_G32`,
  or `0x900000` for both bits). No certified plan sets it, so `auto` and `fast`
  keep these weights on the exact path.
  Inkling-2-Mini uses `C_VERIFY_NAX_SDPA` only as an explicit candidate
  (`VESPERFORGE_CANDIDATE_PLAN=C_VERIFY_NAX_SDPA`). On NAX GPUs it moves global
  decode and DSpark verification attention over full remote 256-row splits,
  at least `rel_extent` rows behind every query, to Metal 4 NAX for one to eight
  rows per lane. It binds up to eight pages per launch, and multiplies V by each
  FP32 probability as two BF16 terms (the BF16 value and its BF16 residual) into
  one FP32 accumulator, so its attention stays within about 1e-6 relative L2 of
  the exact kernel. A load-time check refuses the candidate above 5e-5. The page that crosses the
  relative window and every other split keep the exact SIMT kernel. Above
  262,144 tokens the candidate raises the DSpark draft cap to four tokens (three
  at width four). A non-finite verification replays that step on the exact path.
  `VESPERFORGE_INKLING2_NAX_SDPA=0` keeps the SIMT attention under the candidate.
  `auto` and `exact` keep Inkling-2-Mini on the exact plan.
  Remaining greedy, sampled and constrained lanes can share a batched step that reads each
  weight once. The GPU samples each row with its own parameters and mask.
- Prefill runs up to four greedy `auto` lanes of one prefill plan as one ragged
  cohort. `exact` lanes, sampled or constrained lanes and lone lanes run
  individually on every model. Every lane follows the model's chunk grid.
- The model loads for the configured lane count, so batch kernels are chosen
  before the load-time prewarm.

A lane is released, masked or stalled only between ticks, never inside a device
call. Batched plain decode and batched MTP verification isolate non-finite
logits per lane on Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and
GLM-5.3-Flash. MTP rolls the affected lane back to its frontier before
verification and invalidates its draft. Healthy lanes keep their tokens and
state with bit-exact parity to independent verification.

A lane reserves memory for its prompt and up to `lane_reserve_tokens` more.
Its native context starts at that reserve. The coordinator reserves space for
the next step, including a two-row MTP pair, before raising the native limit.
A single Flash-Next, Qwen4 MoE or ERNIE-5.5 lane may commit multiple speculative
tokens in one `copy_step` within the existing lease. `copy_batch` can
advance up to four Inkling-2-Mini or ERNIE-5.5 lanes or 32 DeepSeek-V4.1-Flash lanes
within their existing leases.
The device and process caps use the full projections. The live OS check
counts queued and unspent reservations because OS headroom already reflects
process memory in use. Host available memory sums non-speculative free pages,
file-backed pages (floored at speculative pages) and purgeable internal pages
once. Tables streamed from the start reduce the initial resident baseline. The
coordinator also deducts tables released by forwards at device fences. If a
growth reservation fails, the scheduler evicts streamable tables and retries
with the revised baseline. A lane that has generated tokens keeps its partial
output and ends with `incomplete` and reason `memory_pressure`. A lane with no
output fails with `memory_pressure`. Admission holds the lane slot and memory
until the session is destroyed.

## Prompt snapshots

A snapshot key holds the session identity and a `ragged` mark. NAX hosts with
TF32 enabled (`v3-nax`), NAX hosts with `MLX_ENABLE_TF32=0` (`v3-nax-fp32`),
and non-NAX hosts (`v3-non-nax`) use separate snapshot dialect epochs so their
cache keys stay isolated from each other and from earlier snapshot formats. Canonical state
comes only from chunks that ran alone on the model's grid. A lane that shared a
cohort step writes ragged keys while reusing already-stored canonical prefix
blocks instead of re-exporting them. An `exact` lane reads and writes canonical
keys only. An `auto` lane probes both domains by metadata, loads only the
deeper winner after admission and writes the domain of its own history. Restore
caps the recorded spare KV and index capacity at the current lease while
preserving the logical rows. A lane that writes snapshots keeps cohort
segments from crossing the start of its last canonical chunk, where it
exports the anchor. A full write ring skips the export (`docs/context-store.md`).

## Commit frontier

The backend emits semantic events only after their token state is stable.
Before publishing an observable item, seal the sentinel rollback frontier.
Speculative row acceptance is a separate transaction. When row zero ends a
response, the later rows are dropped and the lane closes. The selected result
must agree with the single-row numerical path under the same precision and
sampling contract.

The transport uses event-count and byte credits and a separate terminal slot.
A slow reader stalls its lane between ticks while other lanes continue, and a
lane whose reader takes no event for `max_stall_seconds` is cancelled. The
backend can stage at most one tick of events beyond the published queue. A
transport disconnect or an interrupt closes the lane at the next tick. Closing
discards the turn, so an interrupted response always reports a rollback to the
turn start.

Cold text loads yield the device thread between weight batches. SafeTensors
and GGUF cache readers keep their parsed tensor tables across batches, and a
CPU worker hashes the pinned source when a served load needs its fingerprint.
Admission tracks materialized weight bytes against the checkpoint budget.
When the last waiter leaves after progress passes 50%, the load can continue
for up to 10 seconds.

## Backend boundary

`TextEngineBackend` prepares a lane: its session parameters, its memory budget
and its protocol state (`TextRun`), which turns committed tokens into events.
`ImageEngineBackend` validates and tokenizes image prompts before work enters
the device queue. Anima, Krea 2 and MiniMax-H3-Image load their weights in
stages and retain zero device bytes while idle. A finished run can pass an
RGB8 frame through the bounded host handoff pool to a configured upscaler.
`ContextStoreBackend` tracks
optional durable or connection-scoped cache tips and hands the checkpoint
adapter the session snapshots of a request's scope. When `context_store_dir` is
configured, the checkpoint adapter runs every lane through the text scheduler
and restores prompt prefixes from snapshots on disk (`docs/context-store.md`).
Without it, the adapter restores them from a bounded memory store that is on by
default on hosts with at least 24 GiB (`context_memory_max_bytes`), so
`usage.cached_tokens` counts the restored prefix of a repeated prompt.

Flash-Next and Qwen4 load only the hot region of paged snapshots at restore.
Three shared reader threads fetch requested 64 KiB cells during inference.
By default, restore stays resident when the cold K/V fits within the tighter of
two budgets. The host budget is reclaimable host memory minus
`max(OS reserve, low-watermark reserve)`. The Metal budget is live Metal wired
headroom minus the low-watermark reserve. Both also subtract resident restores
in flight. Elevated VM pressure leaves no host budget, so restore pages. With no
memory sample, restores in flight share an 8 GiB resident cap. Set
`VESPERFORGE_QSA_PAGED=0` to force resident restore
or `VESPERFORGE_QSA_PAGED=1` to force paging for snapshots with cold cells.
Set `VESPERFORGE_QSA_PAGED_SLOTS` to compare initial page counts per QSA layer.
The initial pools share one sixteenth of reclaimable memory by default,
capped at 8,192 slots per layer and the number of cold pages plus 256 slots.
Without a memory sample, the memory-based limit is 2,048 slots per layer.
A pool grows only when the current selection and appended pages cannot fit.
Two-row speculative verification admits both rows' selections together.
A failed cold read during prefill restarts the prompt. A failed read after
generation starts fails the affected inference step.

Native image and video frame inputs are supported on Qwen multimodal checkpoints
(`Qwen4-35B-A3B`, `Flash-Next-80B`, and `Qwen3.8-27B`) and Ling-3.2 (`Ling-3.2-air`),
and native image inputs are supported on `Inkling-2-Mini` and `DeepSeek-V4.1-Flash`
(static images only, video rejected with HTTP 400),
through inline `data:` URLs (JPEG, PNG, or WebP) in `user` and `tool` messages. Images are bounded to 1,280 visual
tokens per image (512 for `detail: "low"`), videos accept up to 32 ordered frames
(256 tokens per frame pair, 128 for `detail: "low"`, up to 4,096 tokens per video),
and each request is capped at 16,384 visual tokens. Media lanes run on `Plan::EXACT`
without MTP, stay out of shared prefill cohorts, and skip `ContextStore` snapshots
while caching encoded embeddings in a bounded device-thread LRU.
Persistent GPU prefix reuse requires backends that implement those capabilities.
