# Images

`POST /vf/v1/image-jobs` admits a job and returns 202 with its ID and status
URL in `Location`. Poll `GET /vf/v1/image-jobs/{id}` for `queued`, `running`,
`completed`, `failed` or `cancelled`. A completed job names an asset available
at `GET /vf/v1/assets/{id}`. `DELETE /vf/v1/image-jobs/{id}` cancels queued
and running work. An already terminal row retains its result. A caller can
close its connection after receiving 202 and collect the result later.

`POST /v1/images/generations`, `POST /v1/images/edits` and
`POST /vf/v1/images/upscale` wait for the same job engine. A transport
disconnect cancels the synchronous job. Compatible responses return one
image in `data` as `b64_json` by default. With `response_format: "url"`,
the response contains an absolute asset URL. Its query token authorizes
`GET` and `HEAD` on that asset for up to 15 minutes, bounded by the asset
TTL. A valid server Bearer token can also download the asset throughout
its lifetime. Configure `public_base_url` for a TLS proxy or path prefix. `POST /v1/images/edits` parses JSON or multipart `image` or
`base` and an optional `mask` (normalizing multipart image bytes to data URLs),
but no bundled image backend supports base-image editing, masked inpainting,
references or strength yet: `MOSS-Image` rejects those slots with `501 Not
Implemented` (`base_image = false`), and staged families (`Anima`, `Krea 2`,
`MiniMax-H3-Image`) reject them with `400 Bad Request`. Upscale accepts one
input image and a model-specific scale.

## Capabilities and planning

`GET /v1/models` and `GET /v1/models/{id}` include `image_capabilities` for
image and upscale models. Generation capabilities include the supported
operations, dimension limits, aspect presets, step and CFG limits, samplers,
adapter support, prompt token limits and the checkpoint digest. Upscalers
advertise the `upscale` operation.

`GET /vf/v1/loras` lists all regular `.safetensors` files in each configured
adapter directory, sorted by name. Use `?model=<id>` to filter the list. Each
entry reports the model, relative name, byte size, SHA-256 checksum and any
trigger words from file metadata. `complete` is `false` when the server could
not read part of an adapter directory, such as a directory it cannot open or a
file it cannot read. The list still holds every adapter it could read.

`POST /vf/v1/image-jobs/plan` accepts the same JSON as job submission. It
reports `valid`, the `effective` settings, and `estimated_memory` with
`wired_bytes` and `peak_bytes`. Each item in `issues` has a JSON Pointer,
severity, code and message. For example, an unsupported adapter produces an
error at `/loras`. Prompt truncation and an ineffective negative prompt
produce warnings. A valid JSON request that fails validation returns HTTP
200 with `valid: false` and the first validation error. Planning uses CPU
preparation and creates no job. It never waits for the device thread, so it
answers while an image step runs. It checks the request against the last
published model state. When the checkpoint of a model that can reload changed
on disk, the plan reads the new files but leaves the served model as it is
until a job or a load takes them over. Admission checks the memory budget again.

## Retries and progress

Send an optional `idempotency_key` of 1 to 128 printable ASCII characters
when submitting a job. A retry with the same normalized request returns the
existing job ID and current status until the job expires. The server hashes
the request before assigning a seed. Reusing a live key for a different
request returns HTTP 409 with `idempotency_key_conflict`.

While a job is active, its status response includes `progress` with `stage`,
`step`, `total_steps` and a one-based `queue_position` for queued work.
Completed jobs return `result` with the output dimensions, seed, effective
settings, checkpoint and adapter digests, timings and warnings. The server
measures `elapsed_ms` from submission through execution and `queued_ms` from
submission until the job starts running. Both values use milliseconds.
The result and asset survive restart until expiry. A queued or running job
interrupted by a restart reports `failed` with `server_restarted`.

## Pipeline

A generation job has one synthesis operation and optional conditions.
The normalized slots are `base`, `mask`, `controls`, `references` and
`strength`. The backend validates their combination against the selected
model before admission. A mask is single channel with zero preserving input
and one permitting edits. Size is exactly specified, bounded by area or
selected by an aspect ratio and maximum side. Image references need
validation before decoding. An implementation resolving remote URLs must
apply an explicit fetch policy.

Image stages exchange a full device-resident `ImageFrame`. Upscale stages
write tiles into a preallocated output frame. Real-ESRGAN uses per-model input
halos for the exact tiled path (`349` pixels for `x4plus`, `698` for `x2plus`,
`94` for `anime_6B` and `34` for `realesr-general-x4v3`). Real-CUGAN uses four
nonoverlapping global squeeze-and-excitation statistic passes, with a barrier
between passes. Jobs relinquish the device between bounded groups or tiles.

## Adapters and distribution

A MOSS adapter reads pristine tensors into a charged transient buffer and
fuses each recognized LoRA tensor in FP32. Unknown keys fail planning. A
variant is immutable while its generation has readers. Switching variants
requires the previous readers to reach their completion fences.

The implementation is AGPL-3.0-only. Checkpoint and adapter weights retain
their own distribution terms. The `vesperforge image` subcommand accepts
`-m` / `--model`, `-p` / `--prompt-file` / piped stdin, `-o`,
`--flag=value`, `--seed N|random` (default `42`), `--no-metadata` (disabling the
embedded PNG `iTXt` chunk under keyword `vesperforge`), `-q` / `--quiet`, warns
when Anima (`512` tokens) or Krea 2 (`473` user tokens) truncates a prompt or
when `--negative` is paired with `cfg <= 1.0`, and automatically scans unique
`DiffusionModels/`, `TextEncoders/`, `VAE/` and `tokenizer.json` files under a
MOSS-Image root. The standalone daemon builds its native image
backends directly from `vesperforge.toml`. In `vesperforge serve`, `MOSS-Image`
accepts up to `8` LoRA adapters and dimensions from `256` to `2048` pixels
(multiples of `16`), while staged families follow the per-family limits in
`docs/operations.md`.

Image receipts preserve UTF-8 paths as JSON strings. A path with non-UTF-8
bytes starts with a JSON `\u0000` escape followed by the path bytes as ASCII
escapes such as `\xff`. Omitted optional paths appear as `null`.
