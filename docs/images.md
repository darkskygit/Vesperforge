# Images

`POST /vf/v1/image-jobs` admits a job and returns 202 with its ID and status
URL in `Location`. Poll `GET /vf/v1/image-jobs/{id}` for `queued`, `running`,
`completed`, `failed` or `cancelled`. A completed job names an asset available
at `GET /vf/v1/assets/{id}`. `DELETE /vf/v1/image-jobs/{id}` cancels queued
and running work. An already terminal row retains its result. A caller can
close its connection after receiving 202 and collect the result later.

`POST /v1/images/generations`, `POST /v1/images/edits` and `POST /vf/v1/images/upscale` wait for the same job
engine. A transport disconnect cancels the synchronous job. Compatible responses return one image in `data` as
`b64_json` by default. With `response_format: "url"`, the response contains an absolute asset URL. Its query
token authorizes `GET` and `HEAD` on that asset for up to 15 minutes, bounded by the asset TTL. A valid server
Bearer token can also download the asset throughout its lifetime.

Configure `public_base_url` for a TLS proxy or path prefix. `POST /v1/images/edits` parses JSON or multipart
`image` or `base` and an optional `mask` (normalizing multipart image bytes to data URLs), but no bundled
image backend supports base-image editing, masked inpainting, references or strength yet: `MOSS-Image` rejects
those slots with `501 Not Implemented` (`base_image = false`), and staged families (`Anima`, `Krea 2`,
`MiniMax-H3-Image`) reject them with `400 Bad Request`.

Upscale accepts one input image and a model-specific scale.

## Capabilities and planning

`GET /v1/models` and `GET /v1/models/{id}` include `image_capabilities` for
image and upscale models. Generation capabilities include the supported
operations, dimension limits, aspect presets, step and CFG limits, samplers,
precision modes, adapter support, prompt token limits and the checkpoint digest. Upscalers
advertise the `upscale` operation.

`GET /vf/v1/loras` lists all regular `.safetensors` files in each configured
adapter directory, sorted by name. Use `?model=<id>` to filter the list. Each
entry reports the model, relative name, byte size, SHA-256 checksum and any
trigger words from file metadata. `complete` is `false` when the server could
not read part of an adapter directory, such as a directory it cannot open or a
file it cannot read. The list still holds every adapter it could read.

`POST /vf/v1/image-jobs/plan` accepts the same JSON as job submission. It reports `valid`, the `effective`
settings, and `estimated_memory` with `wired_bytes` and `peak_bytes`. Each item in `issues` has a JSON
Pointer, severity, code and message. For example, an unsupported adapter produces an error at `/loras`. Prompt
truncation and an ineffective negative prompt produce warnings. A valid JSON request that fails validation
returns HTTP 200 with `valid: false` and the first validation error.

Planning uses CPU preparation and creates no job. It never waits for the device thread, so it answers while an
image step runs. It checks the request against the last published model state. When the checkpoint of a model
that can reload changed on disk, the plan reads the new files but leaves the served model as it is until a job
or a load takes them over. The estimate covers the largest stage and checks handoff limits. Admission checks
the memory budget again.

The image API maps `size: "auto"` to `1024x1024`. Generation can feed a
configured upscaler. Discover the loaded model's limits before submitting.

| Model | Dimensions per side | Steps | CFG and sampler |
| --- | --- | --- | --- |
| MOSS-Image | 256 to 2048, multiples of 16 | Set by `precision` | CFG 3.0, sampler set by `precision` |
| Anima | 16 to 4096, multiples of 16 | 1 to 1000 | Finite CFG >= 0, `euler` or `er_sde` |
| Krea 2 | 16 to 4096, multiples of 16 | 1 to 1000 | Finite CFG >= 1, `euler` or `er_sde` |
| MiniMax-H3-Image | 32 to 4096, multiples of 32 | Six PDD steps | Any `cfg` returns HTTP 400. The only accepted sampler is `pdd`. |

MOSS-Image accepts its fixed settings for replay and up to eight LoRA
adapters. It encodes the full prompt and reports `max_prompt_tokens: null`
in capabilities and plans. MiniMax-H3-Image rejects LoRA, negative prompts
and prompts over 4096 tokens. Adapter paths must stay inside the configured
`lora_dir`.

When Anima (512 tokens) or Krea 2 (473 user tokens) truncates a prompt,
`prompt_truncated.kept_byte_len` gives the UTF-8 byte offset where omitted
text begins in the original field named by the warning's JSON Pointer.
If that offset lands inside a character, it moves back to the character's
start. Anima reports the earlier offset from its two encoders.

### Precision

MOSS-Image requests accept an optional `precision` in job submission, planning and `/v1/images/generations`.
It selects the projection route and the schedule for that request only.

| `precision` | Projections | HTTP sampler | Steps | Sigma schedule | Use |
| --- | --- | --- | --- | --- | --- |
| `exact` | TF32/FP32 | `flow_euler` | 50 | Uniform | Reference output |
| `auto` | BF16 activations (online `int8_convrot` W8A8 block weights on NAX GPUs, or BF16 weights elsewhere) | `flow_euler` | 50 | Uniform | Default |
| `fast` | Same as `auto` | `unipc` | 30 | Uniform | Fewer steps with a different trajectory |
| `veryfast` | Same as `auto` | `unipc` | 15 | Beta(0.6, 0.6) | Fewest steps, with a larger difference from `auto` than `fast` |

The uniform schedule spaces its sigmas evenly before the flow shift. The Beta(0.6, 0.6) schedule takes them from the
quantiles of that distribution, which places more steps near both ends. Both apply a flow shift of 5. HTTP requests
cannot change it. The CLI accepts `--shift`. Set `VESPERFORGE_MOSS_W8A8=0` to keep native BF16 block weights on NAX GPUs.

A request without `precision` uses the model's configured `precision`, which defaults to `auto`. That setting
accepts `exact`, `auto` or `fast`. A model configured as `exact` keeps its TF32/FP32 projections for every request,
and `precision` then only selects the schedule. An offline `int8_convrot` checkpoint uses BF16 activations and paired
attention in `auto`, `fast` and `veryfast`, and keeps FP32 activations in `exact`.

Without LoRA adapters, an `exact` request to a model configured as `auto` or `fast` matches a model configured as
`exact` bit for bit. Adapters fuse at the precision the model is configured with. Configure the model as `exact` to
fuse them in FP32, which hosts with 64 GiB or more use.

`image_capabilities.precision` lists the default and the steps, sampler and `preview` flag of each mode. It is `null`
for Anima, Krea 2 and MiniMax-H3-Image, which reject `precision`. An unknown mode returns HTTP 400 at `/precision`. A
`steps` or `sampler` value that differs from the selected mode returns HTTP 400 at that field. The `effective` settings
name the resolved mode.

## Retries and progress

Send an optional `idempotency_key` of 1 to 128 printable ASCII characters
when submitting a job. A retry with the same normalized request returns the
existing job ID and current status until the job expires. The server hashes
the request before assigning a seed. Reusing a live key for a different
request returns HTTP 409 with `idempotency_key_conflict`.

While a job is active, its status response includes `progress` with `stage`, `step`, `total_steps` and a
one-based `queue_position` for queued work. Completed jobs return `result` with the output dimensions, seed,
effective settings, checkpoint and adapter digests, timings and warnings. The server measures `elapsed_ms`
from submission through execution and `queued_ms` from submission until the job starts running. Both values
use milliseconds. SQLite stores each result and its asset together. The job TTL also bounds idempotency.

A queued or running job interrupted by a restart reports `failed` with `server_restarted`.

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

The implementation is AGPL-3.0-only. Checkpoints and adapters retain their
own distribution terms. Vesperforge does not distribute weights.

Image receipts preserve UTF-8 paths as JSON strings. A path with non-UTF-8
bytes starts with a JSON `\u0000` escape followed by the path bytes as ASCII
escapes such as `\xff`. Omitted optional paths appear as `null`.

## Image CLI

```sh
vesperforge image --model /path/to/MOSS-Image --prompt 'A red sphere on gray felt' \
  --width 1024 --height 1024 --steps 50 --cfg 3 --shift 5 --seed 42 --output sphere.png
vesperforge image --model /path/to/Krea-2 --variant turbo --prompt 'A coastal lighthouse' \
  --width 1024 --height 1024 --steps 8 --cfg 1 --output lighthouse.png
```

Use `-m` or `--model` for automatic family detection. See [checkpoint layouts](models.md#image-and-upscaling-checkpoints) for weight directories. Component overrides
include `--transformer`, `--text-encoder`, `--tokenizer`, `--t5-tokenizer`
and `--vae`. Read a prompt from `-p` / `--prompt`, `--prompt-file`, or stdin.
Use `-o` / `--output` for the PNG and `--seed random` to override
the default seed of 42. Options accept `--flag=value`. Results are JSON
on stdout. Use `--no-metadata` to omit the UTF-8 `vesperforge` PNG
`iTXt` record and `-q` / `--quiet` to suppress stderr warnings.

- MOSS-Image discovers components under `DiffusionModels/`, `TextEncoders/`
  and `VAE/`. `--precision exact|auto|fast|veryfast` selects a mode from
  the [precision table](#precision), and the CLI names the samplers `euler`
  and `unipc`. `exact` and `auto` accept explicit `--steps`, `--sampler` and
  `--sigmas`. `fast` and `veryfast` reject values that differ from the mode.
  `fast` with `--fast-cache-delta` runs the experimental step cache instead
  and keeps 50-step Euler unless you set `--steps` or `--sampler`. The receipt
  reports the requested and used precision, sampler, step counts and sigmas.
  The PNG record also stores the sigmas, so `--sigmas` can replay an image.
- MiniMax-H3-Image uses the official Diffusers `text_encoder/`,
  `transformer_diffusers/`, `vae_diffusers/` and `tokenizer/` directories.
- Anima accepts Diffusers directories or single-file SafeTensors and
  supports `--schedule simple|linspace`. Krea 2 accepts Diffusers or
  single-file and split SafeTensors with `--variant raw|turbo`. Krea's
  internal guidance is `cfg - 1`. Both accept `euler` or `er_sde`.
- MOSS-Image, Anima and Krea 2 accept `--lora path[:scale]`. MOSS can
  render `--queue jobs.json` with shared prompt and schedule and per-job
  `output`, `seed` and optional `noise`. Use `--noise` for a reference
  float32 noise tensor or `--dry-run` for token IDs and the sigma schedule.
- Anima and Krea 2 warn on prompt truncation. The CLI warns when a
  negative prompt has no effect at CFG 1. Use `--dump-stages DIR`
  for stage tensors on MiniMax-H3-Image, Anima or Krea 2.

## Upscale CLI

```sh
vesperforge upscale --weights /path/to/RealESRGAN_x4plus.safetensors \
  --input input.png --output output_4x.png --tile 512
vesperforge upscale --self-test
```

Use SafeTensors or PyTorch ZIP weights, or legacy PyTorch weights for
Real-CUGAN. Real-ESRGAN supports `x4plus`, `x2plus`, `anime_6B` and
`realesr-general-x4v3`. Real-CUGAN supports standard 2x, 3x and 4x and
pro 2x and 3x. The CLI uses FP16 unless you pass `--fp32`.

## Offline quality comparison

`tools/image_quality_gate.py` compares two directories of images made from `tools/image_quality_manifest.json`.
Name each image `<case id>.png` and use the case prompt and seed. Save the CLI receipt as `<case id>.json` beside it
to report generation time. The script needs NumPy and Pillow.

```sh
python3 tools/image_quality_gate.py --reference-dir ../exact --candidate-dir ../candidate \
  --candidate-name "candidate" --output-dir ../quality --require-lpips --enable-ocr
```

The output holds `receipt.json`, `summary.md` and `comparison.png`, which lists the worst cases first. Without
`--require-lpips` the LPIPS value is `null`. With it, the run fails if `lpips`, `torch`, `torchvision` or the local
AlexNet weights are missing. `--enable-ocr` needs macOS. The script reports measurements and sets no pass thresholds.
