# Runtime

Vesperforge separates checkpoint execution from transport. The root package owns
synchronous MLX and Metal execution. The `vf-serve` package owns HTTP, WebSocket,
metadata and request lifetimes. The root package has no direct dependency on Tokio,
axum or rusqlite.

## Ownership and fences

A single device thread creates, advances and destroys native runs. Host preparation tokenizes, renders,
compiles grammars and probes snapshot metadata before admission, then reads only the winning snapshot payload
on a worker thread after admission reserves a lease, so the device thread only imports snapshot bytes and
rejected requests read no snapshot data. A prepared request carries its memory estimate and creates its
session only on the device thread. The backend must return from each step after device completion.

Process-wide MLX memory and math settings belong to the device owner.

The coordinator chooses one runnable operation at each fence across text decode, text prefill, image steps and
cooperative model load shards (`WorkClass::ModelLoadShard`). All text lanes share one operation, the text
scheduler (`src/text_engine.rs`), whose step is one tick. It runs as text decode while some lane can decode
and as text prefill otherwise, ahead of image work. Image work yields after a staged model phase, denoise
step, MOSS-Image DiT block group, upscale tile or global-statistics barrier.

Once an operation exceeds `device_max_wait_ms`, it competes in arrival order ahead of the normal priorities. A
turn can still wait for the current fence and earlier overdue operations.

## Text scheduler

In `vesperforge serve` (`src/text_engine.rs`), a tick exports due prompt snapshots and then runs one decode
step or one prefill step. A prefill tick exports every due snapshot first, so lanes that reach a snapshot
boundary together keep prefilling as one cohort. A decode tick exports at most one. Wall-clock deficit round
robin gives decode and prefill equal device time while both have work and all of it to the side with work when
the other has none.

A decoding lane runs again once prefill has taken `100 ms` (`PREFILL_SLICE`) since its last decode step, after
the running layer or step ends. This holds even when a decode step costs more than the slice and prefill is
owed more time. On DeepSeek-V4.1-Flash, a text prefill step can stop between two layers. Any step stops at the
end of the slice when other lanes decode, and when a request is cancelled. A step of long prompts also stops
when a request arrives, except in the long turn that follows a burst of short steps.

The rest of a stopped step continues with the same bits. The engine holds at most one stopped step of short
prompts and one of long prompts, and each class finishes its stopped step before it starts another. A held
step keeps the trunk state of its rows in memory. A step that nothing waits for runs whole. Cancelling one
lane of a stopped cohort finishes the step for the others.

In a mixed prefill queue, short prompts (`<= 2048` remaining tokens, `PREFILL_SHORT_TOKENS`) run ahead of long
prompts for at most `3` consecutive short-priority steps (`PREFILL_SHORT_BURST_LIMIT`) before a long prompt
gets a turn, and ragged cohorts pack under `CohortOrder::Fair` so short tails finish without waiting on a long
lead while long prompts still advance in fair rotation.

On DeepSeek-V4.1-Flash, short and long prompts of a mixed queue take separate steps, because a lane that joins
or leaves a cohort with deferred decoder-cone work makes the device replay that work. A long prompt keeps its
class while it holds a cohort, so it finishes in that cohort even after its last `2048` tokens begin. Both
classes keep their turn counts and rotation when the queue changes between mixed and single class, so the lane
at the head of each class advances even if the other class comes and goes.

There is no hold that keeps ready lanes waiting for a sibling in `vesperforge serve`.

In offline CLI `--streams` batch mode (`crates/vf-cli/src/batch.rs`), prefill keeps
`CohortOrder::LongestRemaining` with a bounded `sibling_converge` window to align prefill completion of nearly
matched lanes so concurrent generation shares full-width batched decode steps.

The window is `8192` remaining tokens for `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` with batched MTP, `4096` remaining
tokens for `GLM-5.3-Flash` with NextN, `4096` remaining tokens always for `DeepSeek-V4.1-Flash`, `Ling-3.2`,
`Inkling-2-Mini`, `ERNIE-5.5` and `Qwen3.8-27B`, and disabled for other models (such as Flash-Next and GLM
without MTP).

Lanes further apart than that window proceed without unbounded blocking.

Ling-3.2 offline cohorts give each lane segments of up to 4096 tokens in
longest-remaining order. Hosts below 128 GiB keep a 1024-token prefill
schedule, which caps each segment at 1024. Online serving keeps its fair
2048-token rotation.

Each request's `prefill_seconds` sums the duration of the prefill steps that
advance that request.

- Decode groups ready lanes by `Plan` and advances from a rotating cursor.
  DeepSeek-V4.1-Flash takes up to 32 lanes per tick and other models up to four.
  Native MTP verifies `2W` rows in one trunk pass.
- When a text model has an external DFlash2 draft attached, a lone greedy lane
  with at least two tokens remaining runs DFlash2 proposal and verification,
  even when sampled lanes run in the same tick. Single-lane sampling, grammar
  masks and final single-token tails keep tap state intact and re-propose
  cleanly when single-lane unconstrained greedy decoding resumes. Multi-lane
  batched decode (`W > 1`) and Inkling-2 multi-lane concurrent prefill switch
  participating sessions one-way back to ordinary batched decode. Under `exact` precision, DFlash2 verification runs
  on `Plan::EXACT` for 0-ULP greedy parity. Media lanes never activate external
  DFlash2 drafting.
- At `W = 1` a scheduler-selected native plan drops `C_VERIFY_NAX_QMV` and
  retains any certified SDPA bit. In `auto`, Qwen3.8-27B and Inkling-2 can use
  NAX BF16 decode attention (`C_VERIFY_NAX_SDPA`) within FP32 reference
  tolerance for one to four greedy lanes at any context length on NAX GPUs.
  The `exact` plan, sampled or constrained lanes and GPUs without NAX keep
  bit-exact decode attention. Inkling-2 lanes with an external draft also keep
  exact verification. An explicit `K_INKLING2_ROT4_KV` (`0x100`) candidate
  seals Inkling-2 global KV pages to rotated 4-bit for decode while keeping
  Turn-1 prefill billed at full BF16 (`VESPERFORGE_INKLING2_ROT4_KV=0`
  disables the rotated 4-bit KV path for A/B comparison). Qualified external verification, explicit overrides
  and direct session plans keep their own eligibility rules.
  See [precision plans](architecture.md#4-transactional-state-precision-plans-and-memory-residency).
  Plain batched decode samples with each row's own parameters and mask.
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

A lane reserves memory for its prompt and up to `lane_reserve_tokens` more. Its native context starts at that
reserve. The coordinator reserves space for the next step, including a two-row MTP pair, before raising the
native limit. A single Flash-Next, Qwen4 MoE or ERNIE-5.5 lane may commit multiple speculative tokens in one
`copy_step` within the existing lease. `copy_batch` can advance up to four Inkling-2-Mini or ERNIE-5.5 lanes
or 32 DeepSeek-V4.1-Flash lanes within their existing leases.

The device and process caps use the full projections. The live OS check counts queued and unspent reservations
because OS headroom already reflects process memory in use. Host available memory sums non-speculative free
pages, file-backed pages (floored at speculative pages) and purgeable internal pages once. Tables streamed
from the start reduce the initial resident baseline. The coordinator also deducts tables released by forwards
at device fences.

If a growth reservation fails, the scheduler evicts streamable tables and retries with the revised baseline. A
lane that has generated tokens keeps its partial output and ends with `incomplete` and reason
`memory_pressure`. A lane with no output fails with `memory_pressure`. Admission holds the lane slot and
memory until the session is destroyed.

## Prompt snapshots

A tick exports due snapshots at the current frontier. Exact lanes use canonical
prefixes and auto lanes may reuse ragged prefixes under separate keys.
Restore keeps spare capacity within the current lease. See [ContextStore](context-store.md)
for key epochs, paging, read workers and memory and disk retention. A cold read
failure restarts prefill or fails the current step once generation has started.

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

`TextEngineBackend` prepares a lane: its session parameters, its memory budget and its protocol state
(`TextRun`), which turns committed tokens into events. `ImageEngineBackend` validates and tokenizes image
prompts before work enters the device queue. Anima, Krea 2 and MiniMax-H3-Image load their weights in stages
and retain zero device bytes while idle. A finished run can pass an RGB8 frame through the bounded host
handoff pool to a configured upscaler.

`ContextStoreBackend` tracks optional durable or connection-scoped cache tips and hands the checkpoint adapter
the session snapshots of a request's scope. The checkpoint adapter runs every lane through the scheduler
and restores prompt prefixes within each lane's lease. Persistent GPU prefix reuse requires backend support. See [ContextStore](context-store.md).

The device thread runs media lanes on `Plan::EXACT` without MTP, shared
prefill or snapshots. It caches encoded media embeddings in a bounded LRU.
See the [text API media limits](text-api.md#multimodal-input).
