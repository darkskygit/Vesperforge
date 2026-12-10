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
their own distribution terms. The standalone `vesperforge-image` CLI accepts
`-m` / `--model` / `--model-root`, `-p` / `--prompt-file` / piped stdin, `-o`,
`--flag=value`, `--seed N|random` (default `42`), `--no-metadata` (disabling the
embedded PNG `iTXt` chunk under keyword `vesperforge`), `-q` / `--quiet`, warns
when Anima (`512` tokens) or Krea 2 (`473` user tokens) truncates a prompt or
when `--negative` is paired with `cfg <= 1.0`, and automatically scans unique
`DiffusionModels/`, `TextEncoders/`, `VAE/` and `tokenizer.json` files under a
MOSS-Image root. The standalone daemon builds its native image
backends directly from `vesperforge.toml`. In `vesperforge-serve`, `MOSS-Image`
accepts up to `8` LoRA adapters and dimensions from `256` to `2048` pixels
(multiples of `16`), while staged families follow the per-family limits in
`docs/operations.md`.
