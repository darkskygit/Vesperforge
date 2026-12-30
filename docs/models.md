# Models and checkpoints

The [README](../README.md#supported-models) lists the supported models. This page covers the weight formats they load,
the limits of each model and how to convert a checkpoint. Vesperforge loads local files and does not distribute
weights.

## Text checkpoint formats

Pass a checkpoint directory or a `.gguf` file with `--model`.

| Source | Loads | Handling |
| --- | --- | --- |
| MLX SafeTensors | `affine`, `mxfp4`, `nvfp4` and `mxfp8` layers | Runs as stored |
| Unquantized SafeTensors | `BF16`, `FP16` | Runs as stored |
| Hugging Face `FP8` | `F8_E4M3` weights with their scales | Converts while loading |
| Hugging Face `AWQ` | 4-bit `GEMM` and `GEMV` with zero points, groups of 32, 64 or 128 | Converts while loading |
| Hugging Face `GPTQ` | 2, 4 and 8 bits, groups of 32, 64 or 128 | Converts while loading |
| Packed `NVFP4`, `MXFP4` | Hugging Face packed weights | Converts while loading |
| GGUF `v2`, `v3` | One file or split shards, see [GGUF](#gguf) | Converts while loading |

Other `quant_method` values, such as `bitsandbytes`, fail at load. DeepSeek-V4.1-Flash is an exception to the `FP8`
row and needs [one conversion](#convert-a-checkpoint).

In `config.json`, the longest matching module prefix under `"quantization"` sets the layout of a module, and `false`
keeps it unquantized. Faster kernels cover 4, 5, 6 and 8-bit `affine` weights in groups of 32, 64 and
128. Other valid MLX `affine` settings use the stock MLX operators.

`--convert-target` picks the layout for converted `FP8` and activation-order `GPTQ` weights. `--quant-cache DIR`, or
`quant_cache_dir` in `serve.toml`, keeps converted weights for the next run. See the
[command-line guide](cli.md#loading-and-memory).

### Rotated and Trellis experts

Community names such as `oQ4e` and `oQ2.5h` describe the recipe. An `e` checkpoint stores plain `affine` weights. An
`h` checkpoint adds an `"omlx_oqh"` table to `config.json`, and its version decides which models can load it:

- **Version 1** rotates routed expert projections in blocks of 64, 128 or 256 with 2, 3, 4, 5, 6 or 8-bit `affine`
  groups of 32, 64 or 128. It loads on Qwen4-35B-A3B, Qwen3.8-Flash-Next, GLM-5.3-Flash and DeepSeek-V4.1-Flash,
  including the speculative layers of the last two.
- **Version 2** stores Trellis codes from `t2` to `t6`. It loads only on DeepSeek-V4.1-Flash.

Version 1 rejects rotated dense or shared expert projections. Per-row scales (`.rscale`) and rotated GGUF files also
fail at load.

### GGUF

- Files must be little-endian and carry the tokenizer and chat template.
- Matrix weights load from `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and `MXFP4`. `Q6_K` changes
  to an 8-bit or 6-bit MLX layout.
- Embedding tables also load from `IQ4_NL`, `BF16` and `F16` without another quantization step.
- `MXFP4` matrix weights keep their stored codes and use stock MLX operators.
- Matrix types `Q2_K`, `Q3_K`, `Q8_1`, `Q8_K`, `IQ4_XS`, `IQ3`, `IQ2`, `IQ1`, `TQ1_0`, `TQ2_0`, `Q2_0`, `NVFP4`,
  `Q1_0`, `F8_E4M3`, `I8`, `I16`, `I64` and `F64` are not supported. The load error counts each unsupported type.
- GGUF checkpoints accept text only.

For a Qwen3.8-Flash-Next or Qwen4-35B-A3B GGUF without a speculative head, pass a separate single-layer GGUF head with
`--mtp-file PATH`. The tokenizer stays in the main file.

## Text model notes

Speculative decoding defaults are in the [command-line guide](cli.md#speculative-decoding). The server also accepts
pictures for vision checkpoints of Ling-3.2-air, Inkling-2-Mini and DeepSeek-V4.1-Flash. The [text API](text-api.md)
lists the limits.

- **GLM-5.3-Flash:** a SafeTensors checkpoint needs `model.safetensors.index.json`. The canonical and `mlx-vlm` tensor
  layouts both load, and an unknown text tensor stops the load.
- **DeepSeek-V4.1-Flash:** loads `affine` at 2, 3, 4, 5, 6 or 8 bits in groups of 64, `mxfp8`, `mxfp4`, `BF16` and
  both `"omlx_oqh"` versions. Official `FP8` and `FP4` snapshots need [`vesperforge quantize`](#convert-a-checkpoint)
  first.
- **DeepSeek-V4.1-Flash Engram tensors:** each Engram layer needs the packed `engram.wkv.weight` and
  `engram.wkv.scales` in the main shards. Its embedding table sits in the main shards or in a sidecar under `engram/`.
  Main shards name the table scales `engram.embed.scales`, and sidecars name them `engram.embed.scale`. Tables are
  `FP8`, or `affine` at 2, 4 or 8 bits in groups of 32, 64 or 128 in the main shards.
- **Ling-3.2-air:** loads the native `FP8` checkpoint (`120.4 GiB`) without conversion. It switches to 4× YaRN scaling
  above 256K tokens, up to 1M. `VESPERFORGE_BAILING_KV_Q8=1` stores the KV cache in 8 bits to save memory.
- **Inkling-2-Mini:** loads the packed `NVFP4` and `MXFP8` expert weights as stored and checks `hf_quant_config.json`.
  The speculative head is the optional `mtp.safetensors` file.
- **ERNIE-5.5-Flash-Preview:** loads the native `154.5 GiB` SafeTensors checkpoint as stored. It does not support
  `--context-cache`.

## Image and upscaling checkpoints

`vesperforge image` detects the model from `--model` or from component paths. The [image guide](images.md) covers
sizes, steps and server jobs.

| Model | Expected files |
| --- | --- |
| MOSS-Image | One weight file each under `DiffusionModels/`, `TextEncoders/` and `VAE/`, plus `tokenizer.json`. The compact Diffusers VAE also loads |
| MiniMax-H3-Image | Diffusers `text_encoder/`, `transformer_diffusers/`, `vae_diffusers/` and `tokenizer/` |
| Anima | Diffusers directories, including `text_conditioner/` and `t5_tokenizer/`, or one SafeTensors file with `--t5-tokenizer` |
| Krea 2 | Diffusers directories, one SafeTensors file or a `split_files/` layout |
| Real-ESRGAN | `x4plus`, `x2plus`, `anime_6B` and `realesr-general-x4v3` as `.safetensors` or `.pth` |
| Real-CUGAN | Standard `2x`, `3x`, `4x` and pro `2x`, `3x` as `.safetensors` or `.pth` |

- MOSS-Image, Anima and Krea 2 load `W8A8` `int8_convrot` weights. Krea 2 adds scaled `F8_E4M3`, `MXFP4` and `NVFP4`.
  On NAX GPUs, MOSS-Image also quantizes dense BF16 DiT block weights to `int8_convrot` online by default in `auto`,
  `fast` and `veryfast` (`VESPERFORGE_MOSS_W8A8=0` keeps native BF16 weights).
- MOSS-Image, Anima and Krea 2 accept `--lora PATH[:SCALE]`. An Anima adapter can target the denoiser and its text
  conditioner.
- The MiniMax Model License covers the official MiniMax-H3-Image weights, with regional, commercial and hosted-service
  limits. Read the [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) first.

## Convert a checkpoint

`vesperforge quantize` converts the official DeepSeek-V4.1-Flash checkpoint into a layout that loads. It reads a local
directory or downloads a Hugging Face repository, pins one commit and checks each file. `HF_ENDPOINT` and `HF_TOKEN`
apply.

```sh
vesperforge quantize --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --out ~/models/dsv41 --dry-run
vesperforge quantize --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --out ~/models/dsv41
vesperforge quantize --model ~/models/DeepSeek-V4.1-Flash-1214 --in-place
```

| `--recipe` | Result |
| --- | --- |
| `lossless` (default) | The same weights in another layout, about 477 GiB on disk. About 288 GiB stay in memory, so it does not fit a 256 GB Mac |
| `oqe` | Routed experts calibrated to 2 and 3-bit `affine` weights |
| `oqh` | The same calibration on rotated routed experts (`"omlx_oqh"` version 1) |

`oqe` and `oqh` need `--calib PATH`, a plain text file or a `.jsonl` file with a `"text"` field on each line:

```sh
vesperforge quantize --model ~/models/DeepSeek-V4.1-Flash-1214 --out ~/models/dsv41-oqe \
  --recipe oqe --calib corpus.jsonl --verify
```

- `--calib-tokens` sets how much of the corpus to use (default 1048576).
- `--bpw` sets the mean bits per routed expert weight, with scales and biases (default 3.0).
- `--verify` scores the result on held-out text and writes `quantize_report.json`.
- `--reuse-engram DIR` takes the Engram shards from an earlier download or conversion.
- `--dry-run` prints the steps with the disk and memory budget and writes nothing.

`--in-place` deletes each source shard once its output is safe on disk. Peak disk use stays near the checkpoint size,
and the original weights are gone afterwards.

After an interruption, run the same command again to continue. Unfinished work stays in `<target>.vf-quantize.work/`,
and `--fresh` discards it. Keep the same recipe, corpus and settings when you resume.

- **In place:** once an `--in-place` run has moved or deleted a source file, it refuses `--fresh` and can only resume.
- **Cleanup:** near the end, `oqe` and `oqh` delete the lossless layers they started from. From then on a resumed run
  needs the original `--recipe`, `--bpw` and `--calib-tokens`, and no longer reads the corpus. You cannot add
  `--verify` at that point.
