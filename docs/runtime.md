# Runtime

Vesperforge separates checkpoint execution from transport. The root package owns
synchronous MLX and Metal execution. The `vf-serve` package owns HTTP, WebSocket,
metadata and request lifetimes. The root dependency graph excludes Tokio, Axum
and SQLite.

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

The coordinator chooses one runnable operation at each fence. All text lanes
share one operation, the text scheduler (`src/text_engine.rs`), whose step is one
tick. It runs as text decode while some lane can decode and as text prefill
otherwise, ahead of image work. Image work yields after a bounded DiT block
group, upscale tile or global-statistics barrier. Once an operation exceeds
`device_max_wait_ms`, it competes in arrival order ahead of the normal
priorities. A turn can still wait for the current fence and earlier overdue
operations.

## Text scheduler

A tick exports at most one due prompt snapshot and then runs one decode step or
one prefill step. Wall-clock deficit round robin gives decode and prefill equal
device time while both have work and all of it to the side with work when the
other has none. A decoding lane waits at most one prefill step between two of
its decode steps, and a pending cohort prompt joins the next prefill step once
earlier solo prompts have drained. There is no fixed aging threshold and no
hold that keeps ready lanes waiting for a sibling.

- Decode takes the ready lanes of one precision plan, at most four per tick from
  a rotating cursor, so every lane advances when more than four are ready.
  Greedy lanes on their MTP timeline verify `2W` rows in one trunk pass. Other
  greedy lanes decode in one batched step that reads each weight once. Sampled
  and constrained lanes read one row each through the sampling readout.
- Prefill runs up to four greedy `auto` lanes of one prefill plan as one ragged
  cohort. An `exact` lane, a sampled or constrained lane and a lone lane run
  their own chunks on the model's grid. The grid depends on the model and the
  host only, never on how many lanes run.
- The model loads for the configured lane count, so batch kernels are chosen
  before the load-time prewarm.

A lane is released, masked or stalled only between ticks, never inside a device
call. Batched plain decode across all models and batched MTP verification on
Flash and Qwen4 isolate non-finite logits per lane so healthy siblings continue.
A batched device call that fails as a whole (including non-finite logits in
Qwen3.8-27B or GLM batched MTP) fails only the lanes it carried. Engram
eviction runs on the device thread between ticks.

A lane reserves memory for its prompt and `lane_reserve_tokens` more and
reserves the next step before it grows past that. When the budget refuses a
step, the scheduler first releases streamable resident tables, deducts the
freed bytes from the resident baseline and retries before failing the lane with
`memory_pressure`. Admission holds a lane slot and the reserved memory until
the session is destroyed.

## Prompt snapshots

A snapshot key holds the session identity and a `ragged` mark. Canonical state
comes only from chunks that ran alone on the model's grid. A lane that shared a
cohort step writes ragged keys while reusing already-stored canonical prefix
blocks instead of re-exporting them. An `exact` lane reads and writes canonical
keys only. An `auto` lane probes both domains by metadata, loads only the
deeper winner after admission and writes the domain of its own history. A lane
that writes snapshots keeps cohort segments from crossing the start of its last
canonical chunk, where the anchor is exported. A full write ring skips the
export (`docs/context-store.md`).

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

## Backend boundary

`TextEngineBackend` prepares a lane: its session parameters, its memory budget
and its protocol state (`TextRun`), which turns committed tokens into events.
`ImageEngineBackend` prepares device-local runs. `ContextStoreBackend` tracks
optional durable or connection-scoped cache tips and hands the checkpoint
adapter the session snapshots of a request's scope. The checkpoint adapter runs
every lane through the text scheduler and restores prompt prefixes from
snapshots on disk (`docs/context-store.md`). Multimodal execution and
persistent GPU prefix reuse require backends that implement those
capabilities.
