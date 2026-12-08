#!/usr/bin/env python3
"""Export staged Krea 2 (Raw/Turbo) reference tensors from Diffusers.

Reference contract: huggingface/diffusers@e502c0c5da (Apache-2.0) with
Krea 2 components (text_encoder, tokenizer, transformer, vae, scheduler).
Initial noise can be injected from an external .safetensors, .npy, or raw
float32 binary file, or generated with --seed and saved to
initial_noise.safetensors for exact cross-runtime comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_PROMPT = (
    "Serene sunlit mountain valley at dawn with pine forest, calm alpine lake "
    "reflecting snow-capped peaks, soft morning mist, clear golden sky"
)
DEFAULT_NEGATIVE = ""
LATENT_CHANNELS = 16
LATENT_DOWNSAMPLE = 8
MAX_USER_TOKENS = 473
PADDED_TOTAL_TOKENS = 546
PREFIX_TEXT = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n"
)
SUFFIX_TEXT = "<|im_end|>\n<|im_start|>assistant\n"
KREA2_TAP_INDICES = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)


def compute_krea2_mu(variant: str, height: int, width: int, max_seq_len: int = 6400) -> float:
    if variant == "turbo":
        return 1.15
    image_seq_len = (height // (LATENT_DOWNSAMPLE * 2)) * (width // (LATENT_DOWNSAMPLE * 2))
    base_seq_len = 256
    base_shift = 0.5
    max_shift = 1.15
    m = (max_shift - base_shift) / float(max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return float(max(base_shift, min(max_shift, image_seq_len * m + b)))


def compute_shifted_sigmas(steps: int, mu: float) -> List[float]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    shift = math.exp(mu)
    sigmas: List[float] = []
    for i in range(steps):
        t = 1.0 - (i / float(steps))
        sigmas.append(float((shift * t) / (1.0 + (shift - 1.0) * t)))
    sigmas.append(0.0)
    return sigmas


def load_or_create_noise(
    noise_path: Optional[Path], height: int, width: int, seed: int
):
    import numpy as np

    expected = (1, LATENT_CHANNELS, height // LATENT_DOWNSAMPLE, width // LATENT_DOWNSAMPLE)
    if noise_path is None:
        rng = np.random.default_rng(seed)
        arr = rng.standard_normal(size=expected).astype(np.float32)
        return np.ascontiguousarray(arr)

    suffix = noise_path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(noise_path)
    elif suffix == ".safetensors":
        from safetensors.numpy import load_file

        tensors = load_file(str(noise_path))
        if "noise" in tensors:
            arr = tensors["noise"]
        elif "initial_noise" in tensors:
            arr = tensors["initial_noise"]
        elif len(tensors) == 1:
            arr = next(iter(tensors.values()))
        else:
            raise ValueError(f"Expected a 'noise' tensor in {noise_path}")
    else:
        raw = np.fromfile(noise_path, dtype=np.float32)
        if raw.size != int(np.prod(expected)):
            raise ValueError(
                f"Raw noise file {noise_path} has {raw.size} float32 values, expected {int(np.prod(expected))}"
            )
        arr = raw.reshape(expected)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 5 and arr.shape[2] == 1:
        arr = arr[:, :, 0, :, :]
    if arr.shape != expected:
        raise ValueError(f"Noise shape {arr.shape} does not match expected {expected}")
    return np.ascontiguousarray(arr)


def save_stage_tensor(out_dir: Path, name: str, tensor, st_map: Dict[str, object]) -> dict:
    import numpy as np

    if hasattr(tensor, "detach"):
        arr = (
            tensor.detach().cpu().float().numpy()
            if str(tensor.dtype).endswith("bfloat16")
            else tensor.detach().cpu().numpy()
        )
    else:
        arr = np.asarray(tensor)
    arr = np.ascontiguousarray(arr)
    np.save(out_dir / f"{name}.npy", arr)
    st_map[name] = arr
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }


def build_krea2_tokens(
    tokenizer, prompt: str
) -> Tuple[List[int], List[int], List[int], int]:
    prefix_ids = list(tokenizer(PREFIX_TEXT, add_special_tokens=False)["input_ids"])
    suffix_ids = list(tokenizer(SUFFIX_TEXT, add_special_tokens=False)["input_ids"])
    user_ids = list(
        tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_USER_TOKENS,
        )["input_ids"]
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

    compact_ids = prefix_ids + user_ids + suffix_ids
    prefix_drop = len(prefix_ids)
    body_len = len(prefix_ids) + len(user_ids)
    target_before_suffix = PADDED_TOTAL_TOKENS - len(suffix_ids)
    pad_count = max(0, target_before_suffix - body_len)

    padded_ids = (prefix_ids + user_ids)[:target_before_suffix] + [int(pad_id)] * pad_count + suffix_ids
    padded_mask = ([1] * min(body_len, target_before_suffix)) + ([0] * pad_count) + ([1] * len(suffix_ids))
    return padded_ids, padded_mask, compact_ids, prefix_drop


def run_export(args) -> dict:
    import numpy as np
    from PIL import Image
    from safetensors.numpy import save_file
    import torch
    from diffusers import AutoencoderKLQwenImage, Krea2Transformer2DModel
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dit_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    steps = args.steps if args.steps is not None else (8 if args.variant == "turbo" else 28)
    krea_guidance = (
        args.guidance_scale
        if args.guidance_scale is not None
        else (0.0 if args.variant == "turbo" else 3.5)
    )
    use_cfg = krea_guidance > 0.0
    mu = compute_krea2_mu(args.variant, args.height, args.width, args.max_seq_len)
    sigmas = compute_shifted_sigmas(steps, mu)

    noise_np = load_or_create_noise(args.noise, args.height, args.width, args.seed)
    save_file({"noise": noise_np}, str(out_dir / "initial_noise.safetensors"))

    manifest = {
        "model_dir": str(args.model_dir),
        "variant": args.variant,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "width": args.width,
        "height": args.height,
        "steps": steps,
        "krea_guidance_scale": krea_guidance,
        "mu": mu,
        "dtype": args.dtype,
        "sigmas": sigmas,
        "tensors": {},
    }
    st_tensors: Dict[str, object] = {}
    manifest["tensors"]["initial_noise"] = save_stage_tensor(
        out_dir, "initial_noise", noise_np, st_tensors
    )

    # Stage 1: Qwen3-VL-4B prompt tokenization and 12-tap extraction
    tok_dir = args.tokenizer if args.tokenizer is not None else (args.model_dir / "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    pos_pad_ids, pos_pad_mask, pos_compact_ids, pos_drop = build_krea2_tokens(tokenizer, args.prompt)
    manifest["pos_prefix_drop"] = pos_drop
    manifest["tensors"]["token_ids"] = save_stage_tensor(
        out_dir, "token_ids", np.asarray(pos_compact_ids, dtype=np.int32), st_tensors
    )

    if use_cfg:
        neg_pad_ids, neg_pad_mask, neg_compact_ids, neg_drop = build_krea2_tokens(
            tokenizer, args.negative_prompt
        )
        manifest["neg_prefix_drop"] = neg_drop
        manifest["tensors"]["neg_token_ids"] = save_stage_tensor(
            out_dir, "neg_token_ids", np.asarray(neg_compact_ids, dtype=np.int32), st_tensors
        )
    else:
        neg_pad_ids, neg_pad_mask = [], []

    te_dir = args.text_encoder if args.text_encoder is not None else (args.model_dir / "text_encoder")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        te_dir,
        torch_dtype=dit_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    text_encoder.eval()

    def encode_vlm(pad_ids: List[int], pad_mask: List[int], prefix_drop: int):
        inp = torch.tensor([pad_ids], dtype=torch.long, device=device)
        mask = torch.tensor([pad_mask], dtype=torch.long, device=device)
        pos_1d = (mask.cumsum(dim=-1) - 1).clamp(min=0)
        pos_3d = pos_1d.unsqueeze(0).expand(3, -1, -1)
        with torch.no_grad():
            outputs = text_encoder(
                input_ids=inp,
                attention_mask=mask,
                position_ids=pos_3d,
                output_hidden_states=True,
                use_cache=False,
            )
            taps = torch.stack(
                [outputs.hidden_states[idx][:, prefix_drop:, :] for idx in KREA2_TAP_INDICES],
                dim=2,
            )
        valid_mask = mask[:, prefix_drop:].bool()
        return taps, mask[:, prefix_drop:], valid_mask

    pos_taps, pos_mask_t, pos_valid_bool = encode_vlm(pos_pad_ids, pos_pad_mask, pos_drop)
    pos_taps_compact = pos_taps[0, pos_valid_bool[0]].to(torch.float32).cpu()
    manifest["tensors"]["vlm_taps"] = save_stage_tensor(
        out_dir, "vlm_taps", pos_taps_compact, st_tensors
    )

    if use_cfg:
        neg_taps, neg_mask_t, neg_valid_bool = encode_vlm(neg_pad_ids, neg_pad_mask, neg_drop)
    else:
        neg_taps, neg_mask_t, neg_valid_bool = None, None, None

    del text_encoder
    if device.type == "mps":
        torch.mps.empty_cache()

    # Stage 2: Krea2Transformer2DModel (TextFusion + txt_in + 28L single-stream GQA DiT)
    tf_dir = args.transformer if args.transformer is not None else (args.model_dir / "transformer")
    transformer = Krea2Transformer2DModel.from_pretrained(
        tf_dir,
        torch_dtype=dit_dtype,
    ).to(device)
    transformer.eval()

    def pack_latents(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, (h // 2) * (w // 2), c * 4)

    def unpack_latents(x: torch.Tensor, h_lat: int, w_lat: int) -> torch.Tensor:
        b, _, ch = x.shape
        c = ch // 4
        x = x.view(b, h_lat // 2, w_lat // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(b, c, h_lat, w_lat)

    def prepare_position_ids(text_len: int, grid_h: int, grid_w: int) -> torch.Tensor:
        text_ids = torch.zeros(text_len, 3, device=device)
        img_ids = torch.zeros(grid_h, grid_w, 3, device=device)
        img_ids[..., 1] = torch.arange(grid_h, device=device)[:, None]
        img_ids[..., 2] = torch.arange(grid_w, device=device)[None, :]
        return torch.cat([text_ids, img_ids.reshape(grid_h * grid_w, 3)], dim=0)

    with torch.no_grad():
        fused_pos = transformer.text_fusion(
            pos_taps.to(dtype=dit_dtype),
            attention_mask=pos_mask_t[:, None, None, :].to(dtype=torch.bool),
        )
        txt_pos = transformer.txt_in(fused_pos)
        txt_pos_compact = txt_pos[0, pos_valid_bool[0]].to(torch.float32).cpu()
        manifest["tensors"]["txtfusion_out"] = save_stage_tensor(
            out_dir, "txtfusion_out", txt_pos_compact, st_tensors
        )

        latents = torch.from_numpy(noise_np).to(device=device, dtype=torch.float32)
        h_lat, w_lat = latents.shape[2], latents.shape[3]
        pos_ids_3d = prepare_position_ids(pos_taps.shape[1], h_lat // 2, w_lat // 2)
        neg_ids_3d = (
            prepare_position_ids(neg_taps.shape[1], h_lat // 2, w_lat // 2)
            if use_cfg
            else None
        )
        for k in range(steps):
            sigma = sigmas[k]
            sigma_next = sigmas[k + 1]
            t_tensor = torch.tensor([sigma], device=device, dtype=dit_dtype)
            packed = pack_latents(latents.to(dtype=dit_dtype))
            v_cond_packed = transformer(
                hidden_states=packed,
                encoder_hidden_states=pos_taps.to(dtype=dit_dtype),
                timestep=t_tensor,
                position_ids=pos_ids_3d,
                encoder_attention_mask=pos_mask_t.to(dtype=torch.bool),
                return_dict=False,
            )[0].to(torch.float32)
            v_cond = unpack_latents(v_cond_packed, h_lat, w_lat)

            if use_cfg:
                v_uncond_packed = transformer(
                    hidden_states=packed,
                    encoder_hidden_states=neg_taps.to(dtype=dit_dtype),
                    timestep=t_tensor,
                    position_ids=neg_ids_3d,
                    encoder_attention_mask=neg_mask_t.to(dtype=torch.bool),
                    return_dict=False,
                )[0].to(torch.float32)
                v_uncond = unpack_latents(v_uncond_packed, h_lat, w_lat)
                vel = v_cond + krea_guidance * (v_cond - v_uncond)
            else:
                vel = v_cond

            if k == 0:
                manifest["tensors"]["step_0_velocity"] = save_stage_tensor(
                    out_dir, "step_0_velocity", vel.cpu(), st_tensors
                )
            latents = latents + (sigma_next - sigma) * vel

    manifest["tensors"]["final_latent"] = save_stage_tensor(
        out_dir, "final_latent", latents.cpu(), st_tensors
    )
    del transformer
    if device.type == "mps":
        torch.mps.empty_cache()

    # Stage 3: AutoencoderKLQwenImage decoding
    vae_dir = args.vae if args.vae is not None else (args.model_dir / "vae")
    vae = AutoencoderKLQwenImage.from_pretrained(
        vae_dir,
        torch_dtype=torch.float32,
    ).to(device)
    vae.eval()
    if args.width * args.height > 1024 * 1024:
        vae.enable_tiling()
    with torch.no_grad():
        mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        z = (latents * std + mean).unsqueeze(2)
        decoded = vae.decode(z, return_dict=False)[0][:, :, 0, :, :]
        rgb = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()

    manifest["tensors"]["vae_rgb"] = save_stage_tensor(
        out_dir, "vae_rgb", rgb.astype(np.float32), st_tensors
    )
    rgb_u8 = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb_u8, mode="RGB").save(out_dir / "m0_ref.png")
    save_file(st_tensors, str(out_dir / "reference_stages.safetensors"))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return st_tensors


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Official Diffusers Krea 2 directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported stage tensors and PNG")
    parser.add_argument("--variant", type=str, choices=["turbo", "raw"], default="turbo")
    parser.add_argument("--noise", type=Path, default=None, help="Optional external noise (.safetensors, .npy, raw f32)")
    parser.add_argument("--text-encoder", type=Path, default=None, help="Optional override text_encoder path")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Optional override tokenizer path")
    parser.add_argument("--transformer", type=Path, default=None, help="Optional override transformer path")
    parser.add_argument("--vae", type=Path, default=None, help="Optional override vae path")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--max-seq-len", type=int, default=6400)
    parser.add_argument("--dtype", type=str, choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.width % 16 != 0 or args.height % 16 != 0:
        raise ValueError("Width and height must be multiples of 16")
    run_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
