# Operations

Build on Apple silicon with `cargo build --release -p vf-cli --locked`. The build
uses the MLX bundled with an installed oMLX app unless you set `MLX_ROOT`
to another MLX distribution. It adds the MLX library directory to the
daemon's loader search path.

To serve one checkpoint, run:

```sh
vesperforge serve --model /models/checkpoint
```

The daemon listens on `127.0.0.1:8080`, detects the model kind from the
checkpoint, and preloads a text checkpoint at startup when it fits the memory
budget so `/readyz` waits until loading finishes. Pass `--no-preload` to defer
loading until the first request. Use `--kind` to override detection and
`--model-id` to override the name derived from the path. Pass `--draft-model PATH`
(with optional `--draft-quant q4|q8|bf16`) to attach a compatible external
DFlash2 draft checkpoint to a text model.

## Home directory

`VESPERFORGE_HOME` selects the home directory. A leading `~` expands to
`$HOME`, and the default is `~/.vesperforge`:

```text
vesperforge.toml   server configuration
models/            default checkpoint directory for text and image generation
workspace/         harness working directory
cache/             weight digests and other rebuildable data
state/             serve.sqlite, mode 0700
```

`models/`, `cache/` and `state/` carry `.metadata_never_index`. On macOS,
Time Machine skips `models/` and `cache/` because their data can be
downloaded or rebuilt, and it backs up `state/`.

Run `vesperforge serve` without `--config` or `--model` to read
`$VESPERFORGE_HOME/vesperforge.toml`. When that file is missing, the daemon
creates the directories and a configuration that listens on `127.0.0.1:8080`
with no models, then starts. Add a `[models.<id>]` table and restart to serve
a checkpoint. An explicit `--config PATH` that does not exist is an error, and
the daemon creates nothing.

A leading `~` in a configuration path expands to `$HOME`. Other relative paths resolve against the directory
that holds the file, not the working directory. Without `database`, the daemon stores its SQLite database in
`$VESPERFORGE_STATE_DIR/serve.sqlite`, or `$VESPERFORGE_HOME/state/serve.sqlite` when that variable is unset.
A leading `~` in `VESPERFORGE_STATE_DIR` expands to `$HOME` as well. Model mode uses the same default.

`--database PATH` overrides both in either mode, and `--listen` sets the address while `--host` and `--port`
override its individual parts. Use `--help` for all options or `--version` to print the installed version.

Earlier releases kept the database in
`~/Library/Application Support/vesperforge/serve.sqlite`. Move that file to
`~/.vesperforge/state/serve.sqlite` to keep stored responses. The daemon only
prints a hint when it finds the old directory.

With Homebrew, `brew services start vesperforge` starts the daemon without
flags under launchd and logs to `$(brew --prefix)/var/log/vesperforge.log`.
Starting with v0.0.56, the service runs `vesperforge serve`. For v0.0.55,
the command is `vesperforge-serve` with the same flags.

## Configuration

```toml
listen = "127.0.0.1:8080"
database = "state/serve.sqlite"
websocket = true
max_active_lanes = 16
device_max_wait_ms = 1000
max_stall_seconds = 60
response_ttl_seconds = 86400
max_stored_response_bytes = 268435456
image_ttl_seconds = 3600
drain_seconds = 30

[models.qwen4]
kind = "text"
path = "/models/Qwen4-35B-A3B"
lane_base_bytes = 21474836480
lane_bytes_per_token = 139264
```

Set `bearer_token_env` to the name of an environment variable containing the
API token, or pass the variable name with `--bearer-token-env`. Clients
can send the same token as `Authorization: Bearer <token>` or
`x-api-key: <token>`. A listener exposed beyond loopback requires a token.
For remote access, terminate TLS before forwarding to the listener. A deployment shares
one API namespace and should use one database per trust boundary.

Set `public_base_url`, for example `https://api.example.com/inference`, to
publish asset links through a proxy. Use HTTP or HTTPS with a host and an
optional port and path prefix. Without this setting the daemon builds HTTP
links from the validated request authority, falling back to `listen` when
the request omits it. Configure proxies to keep asset query tokens out of
access logs.

`max_stored_response_bytes` limits the combined size of response replay
data and stored wire objects. Storing a response evicts least recently
used records as needed. A newly stored response keeps its ancestors for
its lifetime within this budget. Deleting a response removes its SQLite
record and leaves the content-addressed cache under its own retention policy.

To serve native text, configure a model table such as `[models.qwen4]` with `path` and optional
`lane_base_bytes` and `lane_bytes_per_token`. Requests inherit sampling defaults from the checkpoint's
`generation_config.json` and can pass `temperature: 0` for greedy decoding. Unknown layouts fall back to
`64 MiB` base and `256 KiB` per token. Known families (`Qwen4-35B-A3B`, `Flash-Next`, `GLM-5.3`, dense Qwen,
`DeepSeek-V4.1-Flash`, `Ling-3.2`, `ERNIE-5.5` and `Inkling-2-Mini`) derive their lane memory budgets from
checkpoint geometry.

The server applies geometry-derived lane budgets to Qwen dense, Qwen4 MoE, Flash-Next and GLM-5.3 checkpoints
when the text `dtype` is `bfloat16` or unspecified. Dense Qwen reserves fixed GDN state and uses `2x`
per-token KV budgeting for full attention layers and the optional MTP head. Qwen4 MoE, Flash-Next and
GLM-5.3 reserve fixed recurrent state, budget attention KV and index keys per token (including the optional
MTP head), and add single-layer KV and index replacement overlap to peak admission memory. Explicit
`lane_base_bytes` and `lane_bytes_per_token` settings override these defaults. The adapter loads the
checkpoint on the device thread and reserves checkpoint bytes for the resident weights. See [model
formats](models.md) for supported checkpoint layouts.

`convert_target` selects the converted layout and `quant_cache_dir` stores converted shards and weight
digests. Without a configured cache, weight digests live under `$VESPERFORGE_HOME/cache`. Set
`VESPERFORGE_VERIFY_WEIGHT_DIGEST=1` to rehash weight shards on filesystems with weaker metadata semantics.

Ling-3.2 text checkpoints keep FP8 weights in their native layout. Requests beyond the native context activate
the checkpoint's extended YaRN in single-prompt runs and JSONL request files, up to the declared checkpoint
limit. Set `VESPERFORGE_BAILING_YARN_1M=1` for the server or batch pipes when long requests can arrive after
startup. The loader checks the Metal working set and host staging headroom before loading. BF16 latent KV is
the default. Set `VESPERFORGE_BAILING_KV_Q8=1` to use Q8 latent KV with BF16 rotary keys.

Batch runs and the server load NextN when the checkpoint includes it. Set `VESPERFORGE_MTP=0` to skip NextN
weights, or use `--no-mtp` for the CLI. The CLI uses `--mtp` to enable NextN in a single prompt run.

### Table streaming and memory

GGUF BF16, F16, IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 PLE tables
can stream their original rows. Untied GGUF token embedding tables support
the same encodings plus Q4_K, Q5_K and Q6_K. DeepSeek V4.1 Safetensors support
BF16, F16 and 4/6/8-bit affine token embeddings. Bailing, Inkling 2 and
ERNIE 5.5 Safetensors support streaming untied BF16 token embeddings. `VESPERFORGE_ENGRAM_STREAM=auto` chooses
placement using host memory, Metal limits and lane count. `always` (or `1`)
streams supported tables at load time and `never` (or `0`) keeps them
resident. A GGUF conversion cache built in streaming mode holds the trunk
and still needs the original GGUF files for table reads.

Co-resident models share the process pool within the configured device cap.
Available room in that pool can change table placement when a model loads.

`VESPERFORGE_STREAM_CACHE_MIB` overrides the hot-row cache budget. PLE uses
256 MiB by default and 1024 MiB when the host has at least 96 GiB of RAM
and at least 24 GiB outside both the wired budget and resident trunk.
The loader checks the cache against host memory before stream activation.
Startup checks resident weights plus the new cache. A switch from resident
tables checks the expected headroom after eviction and releases the tables
before allocating the cache. GLM embedding streaming keeps its separate
64 MiB default. Other token embedding caches default to 32 MiB on hosts
with up to 16 GiB of RAM and 64 MiB on larger hosts.

For PLE models, prompt JSON and the batch summary include `ple_stream`.
`mode` names the selected policy and `active` marks streaming in use.
`disk_table_bytes` counts source tables, `streamed_table_bytes` counts
source bytes served by streaming and `resident_table_bytes` counts repacked
Metal tables. `cache_limit_bytes` and `cache_allocated_bytes` report the
hot-row cache budget and allocation. `hits` and `misses` count lookups.

See the [offline batch output](cli.md#batch-output) for the other JSON fields.

Measure lane costs through prefill and decode at the deployment's context sizes.
A lane reserves its prompt and up to `lane_reserve_tokens` (default 4096) more.
The native KV capacity follows that reservation on every growth step. This
applies whether the request supplies `max_output_tokens` or uses the checkpoint
window. Restoring a snapshot also keeps spare capacity within the current lease. `precision` (`auto`, `exact`, `fast` or `veryfast`)
applies to every lane. `max_stall_seconds` cancels a lane whose client stops
reading events.

Transport and queue limits include `max_request_bytes` (`32 MiB`),
`max_history_bytes` (`64 MiB`), `max_asset_bytes` (`32 MiB`),
`max_event_count`, `max_event_bytes`, `max_preparations` (`8`),
`max_connections` (`128`), `max_queued` (`128`), `max_queue_bytes` (`64 MiB`)
and `handoff_max_bytes` (`256 MiB`). `max_queued` also bounds the checkpoint
and memory checks that wait for the device thread before or after preparation.
Further requests wait for a free place.

`context_store_dir` enables disk snapshots and cold spill.
`context_store_max_bytes` sets the disk quota and `context_memory_max_bytes` bounds memory-only snapshots.
`ephemeral_cold_encrypted` defaults to `true`. A disk quota below 512 MiB
fails startup validation. When usage exceeds the quota, collection targets
80 percent and honors active read leases. See [ContextStore](context-store.md)
for snapshot behavior.

The `[defaults]` table sets per-model residency defaults: `preload` (`false`), `pin` (`false`),
`idle_ttl_seconds` (`0`), `switch_aging_ms` (`15000`), `queue_wait_timeout_ms` (`60000`), `load_timeout_ms`
(`180000`) and optional `min_residency_ms`.

Each `[models.<id>]` table accepts `kind`, `path`, `residency_mode`, `default_for`, `precision`,
`convert_target`, `quant_cache_dir`, `draft_model`, `draft_quant`, `lane_base_bytes`,
`lane_bytes_per_token`, `lane_reserve_tokens`, `lane_wired_bytes`, `lane_peak_bytes`, image component
paths (`transformer`, `text_encoder`, `vae`, `tokenizer`, `t5_tokenizer`), `lora_dir`, and per-model
overrides of the `[defaults]` keys. The checkpoint advertises its own token limit.

When `draft_model` is set on a text model, startup validates compatibility with the target checkpoint
and includes the external DFlash2 weights, ring KV cache and tap buffers in the wired and per-lane
memory budgets. Configuring `draft_model` skips native MTP heads on that model. `draft_quant` accepts
`q4` (default), `q8` or `bf16` and requires `draft_model`.

For multimodal text models, the server loads the vision encoder on the first image or video
that needs encoding. The device reserves the encoder once when it opens a request that needs it.
Text requests do not load it. Memory pressure can evict the encoder
while the text model stays resident. Encoded media remains available in the model's media
cache. A reload rejects vision shards that changed after checkpoint inspection. The server evicts
an unused encoder after 60 seconds by default.
Set `VESPERFORGE_VISION_IDLE_SECS` to change this interval. Use `0` to disable idle
eviction and keep pressure eviction.
A multi-model server reserves the cold encoder once per loaded model generation and queues
additional requests when their lanes exceed the remaining budget. A waiting media request can
reclaim its model's streamable tables while keeping that model's encoder resident.

## Admission

The device gate compares projected wired usage with `metal_cap_bytes`. The host gate takes the smaller margin
between `policy_cap_bytes` minus projected peak and OS available memory minus `os_reserve_bytes` and pending
allocations. Configured caps override host-derived defaults. Hosts with 64 GiB or more use `os_reserve =
clamp(total / 16, 8 GiB, 20 GiB)`. Hosts below 64 GiB use `os_reserve = min(total * 3 / 16, 8 GiB)`.

Every host sets `policy_cap = total - os_reserve` and `metal_cap = policy_cap - clamp(total / 16, 1.5 GiB, 4
GiB)`. An explicit Metal cap for the native adapter also sets the MLX wired limit at device startup.
`mlx_cache_limit_bytes` optionally sets the process-wide MLX allocator cache limit. Each MOSS-Image run may
lower this limit and restores the prior limit when it ends. A value of zero disables the allocator cache. Set
any process-wide TF32 environment choice before launch. Saturated lanes return 429.

Memory pressure and other capacity faults return 503. See the [text API error
contract](text-api.md#chat-completions-and-cli). Native execution can still fail after admission.

DeepSeek-V4.1-Flash includes loaded weights, SWA rings and global buffers
in its wired estimate. It skips DSpark when the weights exceed the host or
service budget. Decoder-cone replay reserves midpoint rings for up to four
prefilling lanes. The host peak includes overlapping slabs during KV growth,
forward workspace and cold Engram read buffers. A narrower cohort can need
wider chunks, so admission reserves that extra workspace once. Lanes share
one evictable Engram Clock cache. Server loads stream the scales from disk.

## Image generation

`vesperforge image` and `vesperforge serve` support MOSS-Image, Anima, Krea 2
and MiniMax-H3-Image. Configure the latter three with `kind = "anima"`,
`"krea2"` or `"h3-image"` under `[models.<id>]`. Set `path` to the
checkpoint root or use `transformer`, `text_encoder`, `vae` and `tokenizer`
for separate components. Anima also accepts `t5_tokenizer`. The server
uses staged residency for these three families and for MOSS-Image when memory
is tight, sizing each run from the peak stage under the native layer-streaming
budget instead of the full unstreamed checkpoint. Explicit `lane_wired_bytes`
or `lane_peak_bytes` overrides bypass streaming reduction.

Resident MOSS-Image keeps a bounded conditioning cache and invalidates it
when the encoder or tokenizer changes. Configure `lora_dir` to expose
adapters. See [Images](images.md#capabilities-and-planning) for request
validation and plan estimates.

Official `MiniMax-H3-Image` weights
are governed by the MiniMax Model License (including regional and commercial or
hosted-service restrictions), and Vesperforge does not distribute weights (see
the [official model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)).

## Probes, model controls and shutdown

- `GET /healthz` and its alias `GET /health` report HTTP process liveness (no
  bearer auth required).
- `GET /readyz` checks configured backends, the device worker, metadata,
  shutdown state, and preloaded models (returning `503` until every preloaded
  model finishes loading, no bearer auth required).
- `GET /metrics` reports Prometheus execution-lane, fence, arbiter
  (`vf_arbiter_*`), handoff (`vf_handoff_*`) and model lifecycle (`vf_model_*`)
  counters behind bearer auth when configured. `vf_os_available_bytes` is the
  latest host sample of the admission engine, and
  `vf_admission_shortfall_bytes{gate="wired|peak|os"}` with
  `vf_admission_shortfall_os_available_bytes` describe what memory blocks in
  the latest scheduling round (zero when nothing does). A `queue_timeout` error
  names the shortfall of its own model when memory blocked it in that round.
- `POST /vf/v1/models/{id}/load` and `POST /vf/v1/models/{id}/unload` (with
  optional `?drain=true|false`) load or unload a configured model behind bearer
  auth.
  If a Metal unload fence fails, the model reports `unload_failed` and keeps its
  memory reservation. Load and unload requests for that model return HTTP 503
  while the fence has failed. The coordinator retries the fence on its next tick.

The first `SIGTERM` or `SIGINT` stops admitting new work and allows in-flight
work to drain to completion within `drain_seconds` before the server exits. A
second `SIGTERM` or `SIGINT` exits immediately. Keep the database, WAL and
shared-memory files together and use SQLite's backup API for a live backup.
