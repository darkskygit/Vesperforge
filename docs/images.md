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
image in `data` as `b64_json` by default or as an authenticated asset URL
when requested. Edits accept JSON or multipart with `image` or `base` and
an optional `mask`. The server normalizes multipart image bytes to data URLs.
Upscale accepts one input image and a model-specific scale.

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
write tiles into a preallocated output frame. Real-ESRGAN uses a 349-pixel
input halo for the exact tiled path. Real-CUGAN uses four nonoverlapping
global squeeze-and-excitation statistic passes, with a barrier between
passes. Jobs relinquish the device between bounded groups or tiles.

## Adapters and distribution

A MOSS adapter reads pristine tensors into a charged transient buffer and
fuses each recognized LoRA tensor in FP32. Unknown keys fail planning. A
variant is immutable while its generation has readers. Switching variants
requires the previous readers to reach their completion fences.

The implementation is AGPL-3.0-only. Checkpoint and adapter weights retain
their own distribution terms. The standalone daemon exposes the image
transport and accepts work when supplied a fence-capable `ImageEngineBackend`.
