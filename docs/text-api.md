# Text API

`GET /v1/models` lists the configured model IDs and their
`max_position_embeddings`. The token window comes from the checkpoint
configuration. The backend accounts for the fully rendered input, history and
output reservation within that window.

## Responses

`POST /v1/responses` accepts a string or an array of input items. A backend may
accept message text, image parts, function calls and function outputs.
`previous_response_id` resumes a stored turn on the same model. Keep the
returned response ID to continue a stored turn. Requests with `store: false`
leave no durable response record. Instructions apply to the current request.

Function definitions use `tools`. `parallel_tool_calls` controls whether the
backend may produce more than one call. `text.format` accepts `text`,
`json_object` or `json_schema`. A schema format includes a name and a schema
object. Serialization canonicalizes schema object keys before backend
preparation.

Without streaming, the server returns the terminal response object. With
`stream: true`, it sends SSE events with increasing `sequence_number` values
starting at zero. Creation and in-progress events precede item additions.
Text, reasoning and function argument deltas carry item indexes. Function
argument completion precedes its item completion. The terminal event is
`response.completed`, `response.incomplete` or `response.failed`. Interrupt
terminals discard the partial output. When a memory reservation fails after
generation starts, `response.incomplete` preserves the partial output and
sets `incomplete_details.reason` to `memory_pressure`. The same failure
before any output produces `response.failed` with code `memory_pressure`.
Malformed or unclosed tool calls produce `response.failed` with code
`output_parse_error`. The failed turn discards partial output and cannot be
replayed. The server emits argument completion only for validated calls.

Concurrent requests share batched device steps. Greedy unconstrained requests
prefill in shared cohorts and decode or verify MTP pairs together. Sampled and
constrained requests read one row each. In `exact` mode a request never changes
the tokens of another request. In `auto` mode concurrent lanes share ragged
cohort prefill tails while batched decode stays row-exact.

## WebSocket

Upgrade via `GET /v1/responses` using the same Bearer authentication as HTTP.
A disabled upgrade returns 426. Send `response.create` with the same request
fields at the top level. Frames carry the same event objects as SSE.
Each connection has one executing request and a FIFO of four waiting requests.
An idle connection holds no execution lane.

`generate: false` runs prefix prefill and completes without sampling.
A `store: false` turn can reference the most recent temporary response on its
connection. Temporary history and cache hints are scoped to that connection.
A persisted turn cannot reference a temporary parent. Reconnect with the full
input when a temporary parent is unavailable.

Send `response.interrupt` or `response.cancel` with the active `response_id`.
The optional mode is `discard_partial_items`. The server acknowledges a
confirmed rollback with `response.interrupt.accepted` followed by a terminal
`response.incomplete`. Repeating the latest successful interruption
acknowledges it again without creating another terminal. Unsupported named
streams, steering and realtime requests return structured errors.

## Chat Completions and CLI

`POST /v1/chat/completions` maps messages, tools and response formatting to
the same text request and semantic event source. Streaming chunks include
incremental `tool_calls` and `reasoning_content` and end with `[DONE]`.
A `memory_pressure` stop after partial output maps to `finish_reason: "length"`,
while a failure before any output returns an error.
Chat history is supplied through `messages` on each call. The synchronous
`vesperforge` CLI continues to invoke checkpoint execution directly.

## Dialects and replay

The text dialects interpret control tokens by token ID. The active
template decides whether historical reasoning is kept, dropped or rendered as
an empty pair relative to the last real user query. Content and tool call
segments may replay server-issued token IDs only when the item hash verifies
structural equivalence. Tool schemas are canonicalized before rendering.
DeepSeek-V4.1 uses DSML tool syntax and maps the request's reasoning effort
into the prompt. Tool-result turns preserve relevant assistant reasoning.

The constrained path masks tokens by grammar state and applies
position-keyed sampling. The token selection key includes the seed, absolute
position and vocabulary index. The same key is used when verifying candidate
tokens. A backend may keep greedy unconstrained requests on its native MTP
path. Structured output guarantees require a backend with grammar masking.
