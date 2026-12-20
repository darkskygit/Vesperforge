# Text API

`GET /v1/models` lists the configured model IDs with their
`max_position_embeddings`, `kind`, `family`, `state`, `residency_tier`,
`pinned`, byte counts (`resident_wired_bytes`, `resident_peak_bytes`, `estimated_wired_bytes` for the load-envelope estimate rather than steady-state resident memory, `measurement`), and `load_count`,
alongside the top-level `wired_limit_bytes` matching `vf_arbiter_wired_limit_bytes` on `/metrics`.
The token window comes from the checkpoint configuration. `GET /v1/models/{id}` returns one model object.
`created` records the server start time. Use `capabilities.chat` to select
chat models from a catalog that also contains image and upscale models. The backend accounts for the fully rendered input,
history and output reservation within that window.

## Responses

`POST /v1/responses` accepts a string or an array of input items. A backend may
accept message text, image parts, function calls and function outputs.
`previous_response_id` resumes a stored turn on the same model and verifies the
checkpoint weights digest matches. Keep the returned response ID to continue a
stored turn. Requests default to `store: true`, `parallel_tool_calls: true`, and
`tool_choice: "auto"`, with `max_output_tokens` bounded by
`max_position_embeddings`. When a request omits `temperature` (valid `0..=2`),
`top_p` (valid `[0, 1]`), `top_k` or `presence_penalty` (valid `[-2, 2]`,
subtracted from logits of committed output tokens of the current turn without
penalizing prompt tokens), the server inherits those values from the
checkpoint's `generation_config.json` (falling back to `temperature: 0.0`,
`top_p: 1.0`, no `top_k` and `presence_penalty: 0.0` when absent, or greedy
`0.0 / 1.0 / None / 0.0` when `do_sample` is `false`). Invalid or out-of-range
values in `generation_config.json`, including `top_p: 0`, are ignored. Passing
`temperature: 0` or `top_p: 0` in the request forces greedy decoding
(`temperature: 0.0`, `top_p: 1.0`, `top_k: None`), and passing `top_k: 0`
disables a checkpoint default `top_k`. When the effective
`temperature > 0` and `seed` is omitted, the server chooses a nonzero random
seed up to `2^53 - 1` per request (supplying `seed` keeps sampling
deterministic). HTTP `POST /v1/responses` rejects `generate: false`.
Requests with `store: false` leave no durable response record. Instructions
apply to the current request. When `model` is omitted, the server uses the
configured `default_for = ["text"]` model or returns HTTP 400.

`GET /v1/responses/{id}` returns the terminal object for a stored response.
`DELETE /v1/responses/{id}` deletes its response record. A missing or expired
response returns HTTP 404. A follow-up that requires a deleted or expired
parent returns HTTP 400 with `previous_response_not_found`. Private HTTP and
connection-local WebSocket turns are unavailable through these routes.

Responses and Chat Completions accept one to four nonempty `stop` strings
(up to 4096 UTF-8 bytes each) and a list of `stop_token_ids`. A single stop
string can be sent directly. Matching text is omitted from the output, and
streaming holds a possible stop prefix until the match resolves. Chat
Completions reports `finish_reason: "stop"`. Both endpoints accept `n: 1`
and reject other values or `logprobs: true` with HTTP 400.

Function definitions use `tools`. `parallel_tool_calls` controls whether the
backend may produce more than one call. `text.format` accepts `text`,
`json_object` or `json_schema`. A schema format includes a name and a schema
object. Local references under `#/$defs/` and `#/definitions/` can use
JSON Pointer escapes. Remote, missing and recursive references return
HTTP 400. By default all object properties are required and closed to
additional properties. Set `strict: false` to honor the schema's own
`required` and `additionalProperties` settings. The JSON grammar begins
after the reasoning block on supported thinking templates.

Without streaming, the server returns the terminal response object. With
`stream: true`, it sends SSE events with increasing `sequence_number` values
starting at zero. Creation and in-progress events precede item additions.
Text, reasoning and function argument deltas carry item indexes. Function
argument completion precedes its item completion. The terminal event is
`response.completed`, `response.incomplete` or `response.failed`. Interrupt
terminals discard the partial output. When a memory reservation fails after generation starts, `response.incomplete`
preserves the partial output and sets `incomplete_details.reason` to
`memory_pressure` (other `incomplete_details.reason` values are
`max_output_tokens` and `cancelled`). The same failure before any output
produces `response.failed` with code `memory_pressure`.
Non-truncated malformed tool calls produce `response.failed` with code
`output_parse_error`, discarding partial output so the failed turn cannot be
replayed. If generation hits `max_output_tokens` mid-tool-call, the turn ends
as truncated (`incomplete_details.reason: "max_output_tokens"`, or
`finish_reason: "length"` on Chat Completions) instead of `output_parse_error`.
The server emits argument completion only for validated calls.

### Timings and prefill progress

The usage of a completed or incomplete response carries `usage.vf_timings`
beside the standard fields. Chat Completions passes it through in its usage
object. All spans are wall-clock elapsed time, not exclusive device time:

| Field | Type | Meaning |
|---|---|---|
| `queue_ms` | float | From the request's entry into the admission queue, before its lane memory is granted, to its first prefill tick. |
| `prefill_ms` | float | From the first prefill tick to the first token. |
| `decode_ms` | float | From the first token to the end of the response. |
| `prefill_tokens` | integer | `input_tokens` minus `cached_tokens`, never below zero. |
| `prefill_tok_s` | float | `prefill_tokens` per second of `prefill_ms`. |
| `decode_tok_s` | float | Output tokens after the first, per second of `decode_ms`. |

A rate whose token count or span is zero is `0.0`. A shared cohort tick counts
in full for every lane in it. Failed and cancelled responses carry no
`vf_timings`.

A streaming request with the header `X-Vesperforge-Progress: 1` (or `true`)
also gets an SSE event after each finished prefill chunk:

```text
event: response.vf.progress
data: {"type":"response.vf.progress","stage":"prefilling","completed":4096,"total":10000}
```

`total` is the prompt length and `completed` counts the prompt tokens in the
lane state, cached prefix included. `completed` only grows, never exceeds
`total` and reaches it before the first output. After a snapshot miss restarts
prefill, the next event comes once the lane passes the last reported count.
These events carry no `sequence_number`. Responses and Chat Completions streams
both send them. Without the header the server sends none.

Concurrent requests share batched device steps. Greedy unconstrained requests
prefill in shared cohorts and decode or verify MTP pairs together. Sampled and
constrained requests read one row each. Multimodal image and video requests (inline `data:` URLs for images on Qwen,
`Ling-3.2-air`, `Inkling-2-Mini`, and `DeepSeek-V4.1-Flash` vision checkpoints, plus ordered `frames` sequences with optional `fps` for
`input_video` on Qwen and `Ling-3.2-air`, reported in `/v1/models` `input_modalities` as `["text", "image", "video"]`
or `["text", "image"]`) run on `Plan::EXACT`
without MTP, prefill outside shared cohorts, and skip context snapshots. Images and
videos are accepted only in `user` and `tool` messages (at most 1,280 visual tokens
per image, 512 for `detail: "low"`, up to 32 uniform-size frames and 4,096 tokens per video, and
16,384 visual tokens per request), while remote URLs and media on text-only models
return HTTP 400. Audio inputs (`input_audio`) are not supported by current checkpoints
and return HTTP 400.
In `exact` mode a request never changes
the tokens of another request. In `auto` mode concurrent lanes share ragged
cohort prefill tails while batched decode stays row-exact. The exceptions are
greedy lanes on `Qwen3.8-27B` or `Qwen4-35B-A3B` on a NAX GPU at any context
length: one to four greedy `Qwen3.8-27B` lanes use the certified
`C_VERIFY_NAX_SDPA` decode attention, and two to four greedy lanes on
`Qwen3.8-27B` or `Qwen4-35B-A3B` use the certified `C_VERIFY_NAX_QMV` decode
projections, keeping MTP pair verification active. On these models,
`Qwen4-35B-A3B` at one lane, sampled or constrained requests, GPUs without NAX
and `exact` mode keep bit-exact decode (`docs/runtime.md`). The CLI's
`--draft-model` also uses certified `C_VERIFY_NAX_SDPA` for one to four
greedy Qwen3.8-27B lanes on NAX GPUs in `auto`. An eligible single greedy lane
also uses `C_VERIFY_NAX_QMV` for eight-row external verification with a Q4
draft and supported affine target projections. The server uses native MTP.

## WebSocket

Upgrade via `GET /v1/responses` using the same Bearer authentication as HTTP.
A disabled upgrade returns 426, and exceeding `max_connections` returns 429
with `lane_limit`. Send `response.create` with the same request fields at the
top level. Frames carry the same event objects as SSE. Each connection has one
executing request and a FIFO of four waiting requests (additional queued
requests return 429 `queue_full`). An idle connection holds no execution lane.

`generate: false` runs prefix prefill and completes without sampling.
A `store: false` turn can reference the most recent temporary response on its
connection. Temporary history and cache hints are scoped to that connection.
A persisted turn cannot reference a temporary parent. Reconnect with the full
input when a temporary parent is unavailable.

Send `response.interrupt` or `response.cancel` with the active `response_id`.
The optional mode is `discard_partial_items`. The server acknowledges a
confirmed rollback with `response.interrupt.accepted` followed by a terminal
`response.incomplete`, or returns `response.interrupt.failed` if the rollback
cannot apply. Repeating the latest successful interruption acknowledges it
again without creating another terminal. Unsupported named streams, background
requests (`unsupported_background`), unknown events (`unsupported_event`),
steering and realtime requests (`GET /v1/realtime` returns 501) return
structured errors.

## Chat Completions and CLI

`POST /v1/chat/completions` maps messages, tools and response formatting to
the same text request and semantic event source, forcing `store: false` and
supporting `stream_options.include_usage`. Tool messages accept string
content or an array of text parts, which are joined in order. Streaming chunks include
incremental `tool_calls` and `reasoning_content` and end with `[DONE]`.
A `memory_pressure` stop after partial output maps to `finish_reason: "length"`,
while a failure before any output returns the matching HTTP status on
non-streaming calls (such as `400 context_length_exceeded` for over-context
prompts, `503` for admission memory pressure, or `500` for internal execution
errors) or an `error` chunk followed by `[DONE]` once streaming has started.
HTTP `429` and `503` error objects, plus matching WebSocket error frames, carry
`retryable`, `retry_after_seconds` and `stage` alongside `code`, `message` and
`type`. Valid `stage` values are `admission_preflight`, `l3_exhausted`,
`queue_wait`, `queue_full`, `model_load`, `unload_barrier`, `lane_growth`,
`server_draining`, `device_fault` and `runtime_execution`. Retryable overload
responses include the `Retry-After` HTTP header. Non-retryable `503` responses
set `retryable` to `false`, set `retry_after_seconds` to `null` and omit
`Retry-After`.
Chat history is supplied through `messages` on each call. The synchronous
`vesperforge` CLI continues to invoke checkpoint execution directly.

## Cache probe

`POST /vf/v1/cache/probe` estimates how much of a request's prompt a stored
snapshot would restore if the request ran now. The body is
`{"api": "responses" | "chat_completions", "request": {...}}`, where `request`
is the body that would go to `POST /v1/responses` or
`POST /v1/chat/completions`. The route uses the same authentication and body
limit as those routes. It parses the request, reads the history that
`previous_response_id` makes visible and renders the prompt the same way. It
reads only state the server already holds: the resident model's plan and the
context store index, plus the small record that locates a shared snapshot
prefix. It validates a JSON Schema format but does not compile the output
grammar. It does not load a model, check streamed weight files, read snapshot
payloads, take a lane or memory grant, mark history or snapshots as used, or
write either store. It reads the parent chain in one read transaction on a
separate read-only database connection. Probes take no preparation permit and
run under their own limit of `max_preparations` concurrent probes. A probe
beyond that limit returns 429 `queue_full`. Probes still share CPU and the
blocking thread pool with real requests.

The response is `{"status", "input_tokens", "reusable_tokens"}`:

| `status` | Meaning | `reusable_tokens` |
|---|---|---|
| `estimated` | The model is resident and the index holds the snapshot the request would pick now | Tokens that snapshot covers, `0` without a match |
| `disabled` | No context store is configured or the checkpoint has no snapshot keys | `0` |
| `unknown` | The model is not resident, so its snapshot keys are not known | `null` |

`input_tokens` counts the rendered prompt. `reusable_tokens` comes from the
same snapshot choice a running request makes, so it ends at a 256-token
prefill boundary and includes snapshots that shared cohort prefill wrote in
`auto` mode. The probe sees only durable snapshots, as an HTTP request does,
never temporary snapshots of a WebSocket connection.

The result is a hint and not a promise. A real request can still differ:

- The cache, the resident model and its plan can change before the request
  runs, and the probe reserves nothing.
- An indexed snapshot can fail to restore, for example when an anchor part
  is missing, a payload is damaged or the import fails. The request then
  prefills from zero and reports no cached tokens.
- Checks that need admission or the weights run only for the real request:
  model loading and memory limits, a changed checkpoint or streamed weight
  file, and output grammar compilation. A probe can return `unknown` or an
  estimate for a request that the real route then rejects.

Read the actual reuse from the response usage:
`usage.input_tokens_details.cached_tokens` on Responses and
`usage.prompt_tokens_details.cached_tokens` on Chat Completions.

## Dialects and replay

Thinking is on unless the request turns it off. A request that omits
`reasoning`, or sends an object without `effort`, keeps the model's default
thinking. `reasoning: false` or an `effort` of `none` or `off` turns it off.

The text dialects interpret control tokens by token ID. The active
template decides whether historical reasoning is kept, dropped or rendered as
an empty pair relative to the last real user query. Content and tool call
segments may replay server-issued token IDs only when the item hash verifies
structural equivalence. Tool schemas are canonicalized before rendering.
DeepSeek-V4.1 uses DSML tool syntax and maps the request's reasoning effort
into the prompt. Tool-result turns preserve relevant assistant reasoning, and
with thinking off no earlier reasoning is rendered. Its prompt encodes only
template markers as control IDs. Control spellings in system, user, tool and
schema text encode as ordinary text, and the eight grounding markers such as
`<｜box｜>` keep their IDs only in assistant content, reasoning and tool call
arguments. A message's `content_blocks` stands in for `content` on a `user`
message, and on other roles when `content` is not a string.

The constrained path masks tokens by grammar state and applies
position-keyed sampling. The token selection key includes the seed, absolute
position and vocabulary index. The same key is used when verifying candidate
tokens. A backend may keep greedy unconstrained requests on its native MTP
path. Structured output guarantees require a backend with grammar masking.
