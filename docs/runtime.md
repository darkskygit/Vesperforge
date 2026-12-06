# Runtime

Vesperforge separates checkpoint execution from transport. The root package owns
synchronous MLX and Metal execution. The `vf-serve` package owns HTTP, WebSocket,
metadata and request lifetimes. The root dependency graph excludes Tokio, Axum
and SQLite.

## Ownership and fences

A single device thread creates, advances and destroys native runs. Host
preparation can tokenize and construct plans before admission. A prepared
factory carries memory estimates and creates its native run only on the
device thread. The backend must return from each advance after device completion.
Process-wide MLX memory and math settings belong to the device owner.

The coordinator chooses one runnable operation at each fence. The normal order
is text decode, text prefill, then image work. Prefill advances one model slice
and text decode advances one tick. Image work yields after a bounded DiT block
group, upscale tile or global-statistics barrier. Once an operation exceeds
`device_max_wait_ms`, it competes in arrival order ahead of the normal
priorities. A turn can still wait for the current fence and earlier overdue
operations. Admission holds a lane and both memory reservations until the
native run is destroyed.

## Commit frontier

The backend emits semantic events only after their token state is stable.
Before publishing an observable item, seal the sentinel rollback frontier.
Keep a turn-start anchor available until completion or interruption.
Speculative row acceptance is a separate transaction. When row zero ends a
response, restore the native state at row one’s input boundary. The selected
result must agree with the single-row numerical path under the same precision
and sampling contract.

The transport uses event-count and byte credits and a separate terminal slot.
A slow reader suspends the run at a fence while other lanes continue. The
backend can stage at most one bounded event batch beyond the published queue.
A transport disconnect cancels the run at the next fence. The terminal rollback
acknowledgement requires confirmation from the backend.

## Backend boundary

`TextEngineBackend` and `ImageEngineBackend` prepare device-local runs.
`ContextStoreBackend` tracks optional durable or connection-scoped cache tips
and hands the checkpoint adapter the session snapshots of a request's scope.
The standalone checkpoint adapter uses real sliced prefill, greedy decode and
native savepoints, and restores prompt prefixes from snapshots on disk
(`docs/context-store.md`). Tool parsing, constrained sampling, multimodal
execution, persistent GPU prefix reuse and bounded native image processing
require backends that implement those capabilities.
