# Operations

Build on Apple silicon with MLX headers and its dynamic library. Use
`cargo build --release -p vf-serve` and run `vesperforge-serve --config
vesperforge.toml`. Set `MLX_ROOT` to the MLX distribution. The build adds its library directory to the daemon’s loader search path.

## Configuration

```toml
listen = "127.0.0.1:8080"
database = "vesperforge.sqlite"
websocket = true
max_active_lanes = 16
device_max_wait_ms = 1000
max_stall_seconds = 60
response_ttl_seconds = 86400
image_ttl_seconds = 3600
drain_seconds = 30
```

Set `bearer_token_env` to the name of an environment variable containing the
API token. A listener exposed beyond loopback requires a token. For remote
access, terminate TLS before forwarding to the listener. A deployment shares
one API namespace and should use one database per trust boundary.

To serve native greedy text, configure `[text_model]` with `id`, `checkpoint`,
`lane_base_bytes` and `lane_bytes_per_token`. Size the lane estimates for the
selected model and plan, including transient buffers. The adapter reserves
checkpoint shard bytes once and loads the checkpoint on the device thread.
Hugging Face FP8, AWQ, GPTQ, packed FP4 and single-file or split-shard `.gguf`
checkpoints (`Q4_0` to `Q5_K` and `Q8_0` repacked to MLX affine before inference,
`Q6_K` re-quantized to `Q8_g64`/`Q6_g32`, plus native `IQ4_NL` embedding/PLE
lookup tables decoded directly into `BF16` without re-quantizing) avoid
per-token runtime conversion overhead (fused MoE decode kernels activate where
checkpoint layer bit-widths match). `convert_target`
(`auto`, `bf16`, `q8` or `oq4`) sets the layout of SafeTensors weights that
decode to floating point, and `quant_cache_dir` keeps converted shards for the
next start. GGUF IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 PLE tables stream
the original blocks under memory pressure or when `VESPERFORGE_ENGRAM_STREAM=1`.
A conversion cache built in streaming mode holds the other weights and still
requires the original GGUF files. Set `VESPERFORGE_ENGRAM_STREAM=0` to keep
the tables resident.
Measure lane costs through prefill and decode at the deployment’s context sizes.
A lane reserves its prompt and `lane_reserve_tokens` (default 4096) more, and
reserves the next step as it grows, so a request without `max_output_tokens`
does not reserve the whole window. `precision` (`auto`, `exact` or `fast`)
applies to every lane. `max_stall_seconds` cancels a lane whose client stops
reading events.

Transport limits include `max_request_bytes`, `max_history_bytes`,
`max_asset_bytes`, `max_event_count`, `max_event_bytes`, `max_preparations`
and `max_connections`. These control bytes, buffered events, host preparation
and WebSocket sockets. The checkpoint advertises its own token limit.

## Admission

The device gate compares projected wired usage with `metal_cap_bytes`.
The host gate takes the smaller margin between `policy_cap_bytes` minus
projected peak and OS available memory minus `os_reserve_bytes` and pending
allocations. Configured caps override host-derived defaults. An explicit Metal cap for
the native adapter also sets the MLX wired limit at device startup.
`mlx_cache_limit_bytes` optionally sets the MLX allocator cache limit on
the same thread. Set any process-wide TF32 environment choice before launch.
Saturated lanes return 429. Memory pressure returns 503. Both carry
`Retry-After`. A request admitted at one fence can still fail if native
execution returns an allocation or model error.

## Probes and shutdown

- `GET /healthz` reports HTTP process liveness.
- `GET /readyz` checks configured backends, the device worker, metadata and
  shutdown state.
- `GET /metrics` reports Prometheus execution-lane and fence counters.

SIGTERM and SIGINT stop admission and close upgraded connections. Active
work receives cancellation and unwinds at a device fence. The process waits
up to `drain_seconds` for the HTTP server and tracked jobs. Keep the database,
WAL and shared-memory files together and use SQLite's backup API for a live
backup.
