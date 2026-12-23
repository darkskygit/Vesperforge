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
`--model-id` to override the name derived from the path.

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

A leading `~` in a configuration path expands to `$HOME`. Other relative
paths resolve against the directory that holds the file, not the working
directory. Without `database`, the daemon
stores its SQLite database in `$VESPERFORGE_STATE_DIR/serve.sqlite`, or
`$VESPERFORGE_HOME/state/serve.sqlite` when that variable is unset. A leading
`~` in `VESPERFORGE_STATE_DIR` expands to `$HOME` as well. Model mode
uses the same default. `--database PATH` overrides both in either mode, and
`--listen` sets the address while `--host` and `--port` override its
individual parts. Use `--help` for all options or `--version` to print the
installed version.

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

To serve native text, configure a model table such as `[models.qwen4]`
with `path` and optional `lane_base_bytes` (default `64 MiB`) and
`lane_bytes_per_token` (default `256 KiB`). Requests inherit sampling defaults
from the checkpoint's `generation_config.json` and can pass `temperature: 0`
for greedy decoding. Size explicit lane estimates for the
selected model and plan, including transient buffers (`DeepSeek-V4.1-Flash`,
`Ling-3.2`, `ERNIE-5.5` and `Inkling-2-Mini` replace these with family-specific
estimates). The server applies the dense Qwen defaults to checkpoints with valid
hybrid layer geometry when the text `dtype` is `bfloat16` or unspecified. It
reserves a fixed amount for GDN state and budgets full attention KV and the
optional MTP head per token.
Explicit lane estimates override these Qwen defaults. The adapter loads the
checkpoint on the device thread and reserves checkpoint bytes for the resident
weights.
Hugging Face FP8, AWQ, GPTQ, packed FP4 and single-file or split-shard `.gguf`
checkpoints (`Q4_0` to `Q5_K` and `Q8_0` repacked to MLX affine before inference,
`Q6_K` re-quantized to `Q8_g64`/`Q6_g32`, plus native `IQ4_NL` embedding/PLE
lookup tables decoded directly into `BF16` without re-quantizing) avoid
per-token runtime conversion overhead (fused MoE decode kernels activate where
checkpoint layer bit-widths match). `convert_target`
(`auto`, `bf16`, `q8` or `oq4`) sets the layout of Hugging Face `FP8` and
activation-order `GPTQ` SafeTensors weights, and `quant_cache_dir` keeps
converted shards for the next start. Full-shard SHA-256 weight digests cache in
`.vf-weight-digests-v1` under `quant_cache_dir`, or `$VESPERFORGE_HOME/cache`
without it, keyed by `(dev, ino, size, start, end, mtime_ns, ctime_ns)`. Set
`VESPERFORGE_VERIFY_WEIGHT_DIGEST=1` to bypass the sidecar and rehash every
shard on filesystems with weaker metadata semantics such as exFAT or network
mounts.
Ling-3.2 text checkpoints keep FP8 weights in their native layout.
Requests beyond the native context activate the checkpoint's extended YaRN
in single-prompt runs and JSONL request files, up to the declared checkpoint
limit. Set
`VESPERFORGE_BAILING_YARN_1M=1` for the server or batch pipes when long
requests can arrive after startup.
The loader checks the Metal working set and host staging headroom before
loading. BF16 latent KV is the default. Set `VESPERFORGE_BAILING_KV_Q8=1`
to use Q8 latent KV with BF16 rotary keys. Batch runs and the server load
NextN when the checkpoint includes it. Set `VESPERFORGE_MTP=0` to skip
NextN weights, or use `--no-mtp` for the CLI. The CLI uses `--mtp` to enable
NextN in a single prompt run.

### Table streaming and memory

GGUF BF16, F16, IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 PLE tables
can stream their original rows. `VESPERFORGE_ENGRAM_STREAM=auto` chooses
placement using host memory, Metal limits and lane count. `always` (or `1`)
streams supported tables at load time and `never` (or `0`) keeps them
resident. A GGUF conversion cache built in streaming mode holds the trunk
and still needs the original GGUF files for table reads.

Use `--wired-gib N` to set a process-local Metal wired budget in GiB for
text models. Automatic sizing accounts
for resident weights after streaming and keeps the family defaults when
they fit. The smaller-host fallback caps the wired pool at 13/16 of
physical RAM and leaves a host reserve based on the Metal working set.
The Qwen4 35B CLI uses that dynamic sizing for its automatic pool.
It reserves space for a requested DFlash2 draft and its per-stream
buffers in both planning and target loading. It skips automatic sizing
when the initial memory sample is unavailable. With a sample, the CLI
can wait for memory to settle, shrink the budget at admission, or reject
the load if the weights do not fit or the admission sample is unavailable.
On the server, co-resident models share the process pool within the
configured device cap. Its size can affect table placement at load time.
When live host memory is available, the CLI requires the automatic pool to
cover the resident weights. For Hugging Face conversions, the CLI uses
`--convert-target` to estimate the converted weight size.
Flash-Next batch prefill defaults to a 4 GiB MLX cache below 192 GiB of RAM
and 8 GiB otherwise. `VESPERFORGE_FLASH_PREFILL_CACHE_GIB` overrides it.
Hosts with at least 192 GiB of RAM use 8192-token Flash-Next prefill chunks
for one lane and 4096-token chunks for multiple lanes.

`VESPERFORGE_STREAM_CACHE_MIB` overrides the hot-row cache budget. PLE uses
256 MiB by default and 1024 MiB when the host has at least 96 GiB of RAM
and at least 24 GiB outside both the wired budget and resident trunk.
The loader checks the cache against host memory before stream activation.
Startup checks resident weights plus the new cache. A switch from resident
tables checks the expected headroom after eviction and releases the tables
before allocating the cache. GLM embedding streaming keeps its separate
64 MiB default.

Prompt `--json` and the final batch summary include `ple_stream` when
the model has PLE tables. `mode` is the selected policy and `active`
reports whether a stream serves rows. `disk_table_bytes` counts all
source table bytes, `streamed_table_bytes` counts source bytes currently
served through the stream and `resident_table_bytes` counts repacked table
bytes retained in Metal. `cache_limit_bytes`, `cache_allocated_bytes`,
`hits` and `misses` describe the hot-row cache.

The `--requests` summary reports Metal's `gpu_cores`, or zero when
unavailable. `ple_evict_stage` records the first switch to PLE streaming
as `load`, `session_open`, `prefill_step_N` (numbered from one across the
batch), or `decode`. It reports `none` if the table never switches.
`reclaim_clear_cache_calls` and `reclaim_clear_cache_ms` count and time the
existing memory-pressure reclaims, resident table evictions and decode
cache limit switches that clear the MLX cache. The `prefill_` and `decode_`
fields report those phases individually. The totals include setup and
session admission.

Each request's `prefill_chunk_seconds` is ordered like `prefill_chunks`.
Chunks issued in one cohort share that dispatch's host wall time. Use
`prefill_seconds` for per-request elapsed time when a dispatch serves
multiple chunks of the same request.

Measure lane costs through prefill and decode at the deployment’s context sizes.
A lane reserves its prompt and up to `lane_reserve_tokens` (default 4096) more.
The native KV capacity follows that reservation on every growth step. This
applies whether the request supplies `max_output_tokens` or uses the checkpoint
window. Restoring a snapshot also keeps spare capacity within the current lease. `precision` (`auto`, `exact` or `fast`)
applies to every lane. `max_stall_seconds` cancels a lane whose client stops
reading events.

Transport and queue limits include `max_request_bytes` (`32 MiB`),
`max_history_bytes` (`64 MiB`), `max_asset_bytes` (`32 MiB`),
`max_event_count`, `max_event_bytes`, `max_preparations` (`8`),
`max_connections` (`128`), `max_queued` (`128`), `max_queue_bytes` (`64 MiB`)
and `handoff_max_bytes` (`256 MiB`). `max_queued` also bounds the checkpoint
and memory checks that wait for the device thread before or after preparation.
Further requests wait for a free place. Disk prompt snapshots and encrypted cold
spill require `context_store_dir` (unset by default, with
`ephemeral_cold_encrypted = true` by default). Set `context_store_max_bytes`
to enable durable cache collection (minimum 512 MiB). Once the cache exceeds
that size, maintenance tries to bring it down to 80 percent, retaining recent
blocks and honoring active read leases. In the CLI, use `--context-cache DIR`
and `--context-cache-max-gib N` to configure the directory and high watermark.
Without `context_store_dir`, `context_memory_max_bytes` limits the in-memory
snapshot store (default one eighth of host memory, at most 16 GiB, and off
below 24 GiB). Use `--context-cache-memory-gib N` in the CLI, and `0` to turn it
off (`docs/context-store.md`).
The `[defaults]` table sets
per-model residency defaults: `preload` (`false`), `pin` (`false`),
`idle_ttl_seconds` (`0`), `switch_aging_ms` (`15000`), `queue_wait_timeout_ms`
(`60000`), `load_timeout_ms` (`180000`) and optional `min_residency_ms`. Each
`[models.<id>]` table accepts `kind`, `path`, `residency_mode`, `default_for`,
`precision`, `convert_target`, `quant_cache_dir`, `lane_base_bytes`,
`lane_bytes_per_token`, `lane_reserve_tokens`, `lane_wired_bytes`,
`lane_peak_bytes`, image component paths (`transformer`, `text_encoder`, `vae`,
`tokenizer`, `t5_tokenizer`), `lora_dir`, and per-model overrides of the
`[defaults]` keys. The checkpoint advertises its own token limit.

## Admission

The device gate compares projected wired usage with `metal_cap_bytes`.
The host gate takes the smaller margin between `policy_cap_bytes` minus
projected peak and OS available memory minus `os_reserve_bytes` and pending
allocations. Configured caps override host-derived defaults. Hosts with 64 GiB or more use
`os_reserve = clamp(total / 16, 8 GiB, 20 GiB)`. Hosts below 64 GiB use
`os_reserve = min(total * 3 / 16, 8 GiB)`. Every host sets
`policy_cap = total - os_reserve` and
`metal_cap = policy_cap - clamp(total / 16, 1.5 GiB, 4 GiB)`. An explicit Metal cap for
the native adapter also sets the MLX wired limit at device startup.
`mlx_cache_limit_bytes` optionally sets the process-wide MLX allocator cache limit.
Each MOSS-Image run may lower this limit and restores the prior limit when it ends.
A value of zero disables the allocator cache. Set any process-wide TF32 environment choice before launch.
Saturated lanes return 429. Memory pressure and other capacity faults return
503. Both carry `retryable`, `retry_after_seconds` and `stage` in the error
object. Retryable responses include `Retry-After`. Non-retryable 503 responses
set `retryable` to `false`, `retry_after_seconds` to `null` and omit
`Retry-After`. A request admitted at one fence can still fail if native
execution returns an allocation or model error.

DeepSeek-V4.1-Flash skips DSpark when its weights would exceed the host or service
memory budgets. The startup estimate counts the weights selected for loading.

The DeepSeek-V4.1-Flash wired estimate covers the adopted checkpoint
tensors, each lane's SWA rings, and about 890 bytes per leased token for
global buffers. Decoder-cone replay reserves rolling midpoint rings for up
to four prefilling lanes, even when more lanes decode. On the production
checkpoint, every ring holds the 4,096-token chunk of a lone lane, so the
estimate reserves 277,161,664 bytes (264.32 MiB) per ring on every stream
count. A 2,048-token override takes 193,242,816 bytes (184.29 MiB) per ring and
a 1,024-token override takes 151,283,392 bytes (144.28 MiB). Set
`VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS=1024|2048|4096` to override the chunk
width.
Set `VESPERFORGE_DSV41_CONE=0` to disable decoder-cone replay.

The host peak includes the old slab that can coexist with its replacement
during lease growth and the cold Engram read and lookahead buffers for each
lane. Each lane reserves the forward workspace and cold read rows of the chunk
for the configured stream count. A step with fewer lanes uses wider chunks, so
the model also reserves the difference once: 3,072 rows (1.73 GiB) for three to
32 streams, 2,048 rows (1.15 GiB) for two streams and none for one stream or
with a chunk override. The reservation is part of the resident peak and never of
the wired estimate. It stays in place when four lanes prefill and do not need it.
The model shares one host Clock cache across lanes. Its budget comes from
`VESPERFORGE_DSV41_ENGRAM_CACHE_MIB` (`1024 MiB` by default, scaling down to
`256 MiB` when less than `16 GiB` of the Metal recommended working set remains
above resident weights), capped at twice the Engram table size on disk.
Evicting the Clock cache releases the host reservation.

Local CLI and batch loads can also keep the two FP8 Engram scale extents
in evictable, non-wired host memory. Automatic admission requires at least
128 GiB of physical memory, normal memory pressure, and headroom within both
the Metal wired cap and reclaimable memory for the checkpoint, execution
buffers, prefill buffer cache, forward workspace, Clock cache, scales, and
host reserve. The production FP8 tables need about 5.72 GiB for scales. Set
`VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES=0` to disable the scale cache or
`VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES=1` to allow smaller hosts and skip
the Metal wired cap under normal memory pressure while checking reclaimable
and physical headroom.
The scale bytes count toward the host cache budget and the engine can release
them under memory pressure. Admitted server loads stream the scales from disk.

## Image generation

`vesperforge image` and `vesperforge serve` support MOSS-Image, Anima, Krea 2
and MiniMax-H3-Image. Configure the latter three with `kind = "anima"`,
`"krea2"` or `"h3-image"` under `[models.<id>]`. Set `path` to the
checkpoint root or use `transformer`, `text_encoder`, `vae` and `tokenizer`
for separate components. Anima also accepts `t5_tokenizer`. The server
uses staged residency for these three families and estimates each run from
the largest checkpoint component plus workspace headroom.

The image API maps `size: "auto"` to `1024x1024`. Anima and Krea 2 accept dimensions from 16 through 4096 in multiples of 16,
`steps` from 1 through 1000, `sampler` set to `"euler"` or `"er_sde"`, and
finite `cfg` (at least 0 for Anima and 1 for Krea 2). For LoRA, configure a
server-side `lora_dir` and submit adapter paths within it. MiniMax-H3-Image
uses six PDD steps and accepts dimensions from 32 through 4096 in multiples
of 32. These families support text-to-image, including generation followed
by a configured upscaler. MiniMax-H3-Image accepts no LoRA or negative
prompt and rejects prompts over 4096 tokens. MOSS-Image uses 50 steps, CFG
3.0 and the `flow_euler` sampler. Requests may supply these fixed values
when replaying an image. MOSS-Image encodes the full prompt.
It reports `max_prompt_tokens: null` in its capabilities and plan.
Resident MOSS-Image keeps a bounded prompt conditioning cache that the server
invalidates when the encoder or tokenizer changes.

See [Images](images.md) for capability discovery and the LoRA catalog.
Use the plan endpoint to validate a request against the configured memory
budget, check handoff limits and read prompt warnings before submitting.
When Anima (512 tokens) or Krea 2 (473 user tokens) truncates a prompt, the
`prompt_truncated` warning includes `kept_byte_len`. This is the UTF-8 byte
offset where omitted text begins in the original field named by the warning's
JSON Pointer. If the offset falls inside a character, it moves back to that
character's start. Anima reports the earlier offset from its two encoders.
The estimate covers the largest stage of a pipeline. The server keeps
progress in memory and writes the completed result and asset together to
SQLite. The image TTL applies to both the result and its idempotency key.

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
