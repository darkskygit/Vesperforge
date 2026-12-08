#!/usr/bin/env python3
"""Export staged MiniMax-H3-Image reference tensors from Diffusers.

Reference contract: huggingface/diffusers@9e047a04 (Apache-2.0) with official
MiniMax-H3-Image BF16 Diffusers weights (transformer_diffusers/ and
vae_diffusers/). Initial noise is injected from an external .npy, .safetensors
or raw float32 binary file so comparisons never depend on PyTorch RNG parity.
"""

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_PROMPT = "A red sphere to the left of a blue cube on a matte gray surface."
DEFAULT_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
LATENT_CHANNELS = 24
LATENT_DOWNSAMPLE = 16
PATCH_SIZE = 2


def resolve_subfolder(model_dir: Path, primary: str, fallback: str) -> str:
    return primary if (model_dir / primary).is_dir() else fallback


def load_noise_array(path: Path, height: int, width: int):
    import numpy as np

    expected = (1, LATENT_CHANNELS, height // LATENT_DOWNSAMPLE, width // LATENT_DOWNSAMPLE)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".safetensors":
        from safetensors.numpy import load_file

        tensors = load_file(str(path))
        if "noise" in tensors:
            arr = tensors["noise"]
        elif len(tensors) == 1:
            arr = next(iter(tensors.values()))
        else:
            raise ValueError(f"Expected a 'noise' tensor in {path}")
    else:
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size != int(np.prod(expected)):
            raise ValueError(
                f"Raw noise file {path} has {raw.size} float32 values, expected {int(np.prod(expected))}"
            )
        arr = raw.reshape(expected)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape != expected:
        raise ValueError(f"Noise shape {arr.shape} does not match expected {expected}")
    return np.ascontiguousarray(arr)


def compute_snr_psnr(ref, cand):
    import numpy as np

    ref_f64 = np.asarray(ref, dtype=np.float64)
    cand_f64 = np.asarray(cand, dtype=np.float64)
    diff = cand_f64 - ref_f64
    mse = float(np.mean(diff * diff))
    sig_power = float(np.mean(ref_f64 * ref_f64))
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    if mse == 0.0:
        snr_db = float("inf")
        psnr_db = float("inf")
    else:
        snr_db = float(10.0 * np.log10(max(sig_power, 1e-30) / mse))
        peak = max(float(np.max(np.abs(ref_f64))), 1.0)
        psnr_db = float(10.0 * np.log10((peak * peak) / mse))
    return {"snr_db": snr_db, "psnr_db": psnr_db, "max_abs_err": max_abs, "mse": mse}


def save_stage_tensor(out_dir: Path, name: str, tensor, safetensors_map: dict):
    import numpy as np

    if hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().float().numpy() if str(tensor.dtype).endswith("bfloat16") else tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    arr = np.ascontiguousarray(arr)
    np.save(out_dir / f"{name}.npy", arr)
    safetensors_map[name] = arr
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }


def build_h3_position_ids(text_len: int, lat_h: int, lat_w: int):
    import numpy as np

    hp = lat_h // PATCH_SIZE
    wp = lat_w // PATCH_SIZE
    area = float(np.sqrt(float(lat_h * lat_w)))
    r_h = float(lat_h) / area
    r_w = float(lat_w) / area
    o_h = (1.0 - r_h) * 0.5
    o_w = (1.0 - r_w) * 0.5
    ys = 32.0 * (o_h + np.linspace(0.0, r_h, hp, endpoint=False, dtype=np.float64))
    xs = 32.0 * (o_w + np.linspace(0.0, r_w, wp, endpoint=False, dtype=np.float64))

    total = text_len + hp * wp
    pos = np.zeros((total, 3), dtype=np.float64)
    for k in range(text_len):
        pos[k, 0] = float(k)
    idx = text_len
    for y in ys:
        for x in xs:
            pos[idx, 0] = float(text_len)
            pos[idx, 1] = y
            pos[idx, 2] = x
            idx += 1
    return pos


def patchify_latents(latents):
    # (1, C, H, W) -> (1, H_p * W_p, C * p * p)
    b, c, h, w = latents.shape
    hp, wp = h // PATCH_SIZE, w // PATCH_SIZE
    x = latents.reshape(b, c, hp, PATCH_SIZE, wp, PATCH_SIZE)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(b, hp * wp, c * PATCH_SIZE * PATCH_SIZE)


def unpatchify_latents(rows, lat_h: int, lat_w: int):
    # (1, H_p * W_p, C * p * p) -> (1, C, lat_h, lat_w)
    b = rows.shape[0]
    hp, wp = lat_h // PATCH_SIZE, lat_w // PATCH_SIZE
    x = rows.reshape(b, hp, wp, LATENT_CHANNELS, PATCH_SIZE, PATCH_SIZE)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(b, LATENT_CHANNELS, lat_h, lat_w)


def run_export(args, dtype_name: str, out_dir: Path):
    import numpy as np
    from PIL import Image
    from safetensors.numpy import save_file
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model_dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16

    noise_np = load_noise_array(args.noise, args.height, args.width)
    lat_h = args.height // LATENT_DOWNSAMPLE
    lat_w = args.width // LATENT_DOWNSAMPLE

    manifest = {
        "model_dir": str(args.model_dir),
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "dtype": dtype_name,
        "sigmas": list(DEFAULT_SIGMAS),
        "tensors": {},
    }
    st_tensors = {}
    manifest["tensors"]["initial_noise"] = save_stage_tensor(out_dir, "initial_noise", noise_np, st_tensors)

    # Stage 1: bare tokenization (no chat template, no BOS/EOS) and 50-layer Qwen3-VL encoding.
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer")
    encoded = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt")
    token_ids = encoded["input_ids"].to(torch.int64)
    text_len = int(token_ids.shape[1])
    text_token_tags = torch.ones((text_len,), dtype=torch.int32)
    manifest["tensors"]["token_ids"] = save_stage_tensor(out_dir, "token_ids", token_ids[0].to(torch.int32), st_tensors)
    manifest["tensors"]["token_tags"] = save_stage_tensor(out_dir, "token_tags", text_token_tags, st_tensors)

    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir / "text_encoder",
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    text_encoder.eval()
    with torch.no_grad():
        outputs = text_encoder(
            input_ids=token_ids.to(device),
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_50 = outputs.hidden_states[50][0].to(torch.float32).cpu()
    manifest["tensors"]["hidden_states_50"] = save_stage_tensor(out_dir, "hidden_states_50", hidden_50, st_tensors)
    del outputs, text_encoder
    if device.type == "mps":
        torch.mps.empty_cache()

    # Stage 2: 50L single-stream DiT, TokenRefiner, AdaLN table, RoPE and 6-step PDD loop.
    tf_sub = resolve_subfolder(args.model_dir, "transformer_diffusers", "transformer")
    transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        args.model_dir,
        subfolder=tf_sub,
        torch_dtype=model_dtype,
    ).to(device)
    transformer.eval()

    n_img = (lat_h // PATCH_SIZE) * (lat_w // PATCH_SIZE)
    seq_len = text_len + n_img
    pos_np = build_h3_position_ids(text_len, lat_h, lat_w)
    position_ids = torch.from_numpy(pos_np).to(device=device, dtype=torch.float32)
    text_indices = torch.arange(0, text_len, device=device, dtype=torch.long)
    image_indices = torch.arange(text_len, seq_len, device=device, dtype=torch.long)
    seq_token_tags = torch.zeros((seq_len,), device=device, dtype=torch.long)
    seq_token_tags[text_indices] = 1
    timestep_indices = torch.zeros((seq_len,), device=device, dtype=torch.long)

    prompt_embeds = hidden_50.unsqueeze(0).to(device=device, dtype=model_dtype)
    latents = torch.from_numpy(noise_np).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        rope_cos, rope_sin = transformer.rope(position_ids)
        manifest["tensors"]["rope_cos"] = save_stage_tensor(out_dir, "rope_cos", rope_cos[:, :48].cpu(), st_tensors)
        manifest["tensors"]["rope_sin"] = save_stage_tensor(out_dir, "rope_sin", rope_sin[:, :48].cpu(), st_tensors)

        refiner_in = transformer.context_embedder(prompt_embeds)
        refiner_out = transformer.token_refiner(refiner_in)
        manifest["tensors"]["token_refiner_out"] = save_stage_tensor(
            out_dir, "token_refiner_out", refiner_out[0].to(torch.float32).cpu(), st_tensors
        )

        sigmas_f32 = [np.float32(s) for s in DEFAULT_SIGMAS]
        t_steps = [np.float32(1.0) - s for s in sigmas_f32]
        sigma_eff = [float(np.float32(1.0) - t) for t in t_steps]

        adaln_rows = []
        for k in range(len(DEFAULT_SIGMAS) - 1):
            t_tensor = torch.tensor([float(t_steps[k])], device=device, dtype=torch.float32)
            temb = transformer.time_embedder(transformer.time_proj(t_tensor).to(torch.float32))
            step_mods = []
            for blk in transformer.transformer_blocks:
                chunks = blk.adaln_proj(temb)
                mod = torch.stack(chunks, dim=1)
                step_mods.append(mod.to(torch.float32).cpu().numpy())
            adaln_rows.append(np.stack(step_mods, axis=0))
        adaln_table = np.stack(adaln_rows, axis=0)
        manifest["tensors"]["adaln_table"] = save_stage_tensor(out_dir, "adaln_table", adaln_table, st_tensors)

        for k in range(len(DEFAULT_SIGMAS) - 1):
            t_tensor = torch.tensor([float(t_steps[k])], device=device, dtype=torch.float32)
            packed = patchify_latents(latents)
            vel_rows = transformer(
                hidden_states=packed,
                encoder_hidden_states=prompt_embeds,
                timestep=t_tensor,
                timestep_indices=timestep_indices,
                token_tags=seq_token_tags,
                position_ids=position_ids,
                image_indices=image_indices,
                text_indices=text_indices,
                pdd_step_index=k,
                return_dict=False,
            )[0]
            vel = unpatchify_latents(vel_rows.to(torch.float32), lat_h, lat_w)
            dt = sigma_eff[k] - sigma_eff[k + 1]
            latents = latents + dt * vel
            manifest["tensors"][f"step_{k}_vel"] = save_stage_tensor(
                out_dir, f"step_{k}_vel", vel.cpu(), st_tensors
            )
            manifest["tensors"][f"step_{k}_latent"] = save_stage_tensor(
                out_dir, f"step_{k}_latent", latents.cpu(), st_tensors
            )

    del transformer
    if device.type == "mps":
        torch.mps.empty_cache()

    # Stage 3: 24L 2D ViT-VAE decoding with 256px tiling, latents_mean/std and ImageNet denorm.
    vae_sub = resolve_subfolder(args.model_dir, "vae_diffusers", "vae")
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        args.model_dir,
        subfolder=vae_sub,
        torch_dtype=torch.float32,
    ).to(device)
    vae.eval()
    vae.enable_tiling()
    with torch.no_grad():
        latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        latents_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        z_denorm = latents.to(device=device, dtype=torch.float32) * latents_std + latents_mean
        decoded = vae.decode(z_denorm, return_dict=False)[0]
        mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        rgb = (decoded.float() * std + mean).clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()

    manifest["tensors"]["vae_rgb"] = save_stage_tensor(out_dir, "vae_rgb", rgb.astype(np.float32), st_tensors)
    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb_u8, mode="RGB").save(out_dir / "vae_rgb.png")
    save_file(st_tensors, str(out_dir / "reference_stages.safetensors"))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return st_tensors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Official Diffusers MiniMax-H3-Image directory")
    parser.add_argument("--noise", type=Path, required=True, help="External initial noise (.npy, .safetensors or raw f32)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported stage tensors and PNG")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument(
        "--calibrate-fp32",
        action="store_true",
        help="Also run an FP32 pass and write BF16-vs-FP32 noise floor SNR/PSNR metrics",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.width % 32 != 0 or args.height % 32 != 0:
        raise ValueError("Width and height must be multiples of 32")
    bf16_dir = args.output_dir / "bf16" if args.calibrate_fp32 else args.output_dir
    bf16_tensors = run_export(args, "bf16", bf16_dir)
    if args.calibrate_fp32:
        fp32_dir = args.output_dir / "fp32"
        fp32_tensors = run_export(args, "fp32", fp32_dir)
        calibration = {}
        for name in sorted(fp32_tensors):
            if name in bf16_tensors and fp32_tensors[name].dtype.kind == "f":
                calibration[name] = compute_snr_psnr(fp32_tensors[name], bf16_tensors[name])
        (args.output_dir / "fp32_vs_bf16_calibration.json").write_text(
            json.dumps(calibration, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
