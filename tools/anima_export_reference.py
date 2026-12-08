#!/usr/bin/env python3
"""Export staged Anima reference tensors from Diffusers.

Reference contract: huggingface/diffusers@e502c0c5da (Apache-2.0) with official
Anima Diffusers components (text_encoder, text_conditioner, transformer, vae,
tokenizer, t5_tokenizer). Initial noise can be injected from an external
.safetensors, .npy, or raw float32 binary file, or generated with --seed and
saved to initial_noise.safetensors for exact cross-runtime comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_PROMPT = (
    "safe, masterpiece, best quality, serene sunlit anime courtyard with cherry blossoms, "
    "stone lantern, koi pond, clear blue sky, soft afternoon light"
)
DEFAULT_NEGATIVE = ""
LATENT_CHANNELS = 16
LATENT_DOWNSAMPLE = 8
MAX_TEXT_TOKENS = 512
CONTEXT_PAD_LEN = 512


def static_shift_sigmas(steps: int, shift: float, schedule: str) -> List[float]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if schedule == "simple":
        grid = []
        for k in range(1000):
            t = (k + 1) / 1000.0
            grid.append((shift * t) / (1.0 + (shift - 1.0) * t))
        sigmas = []
        for i in range(steps):
            idx = 1000 - 1 - int(i * 1000 / steps)
            sigmas.append(float(grid[idx]))
        sigmas.append(0.0)
        return sigmas
    if schedule == "linspace":
        sigmas = []
        for i in range(steps):
            t = 1.0 - (i / float(steps))
            sigmas.append(float((shift * t) / (1.0 + (shift - 1.0) * t)))
        sigmas.append(0.0)
        return sigmas
    raise ValueError(f"Unsupported schedule: {schedule}")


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


def tokenize_pair(qwen_tok, t5_tok, prompt: str) -> Tuple[List[int], List[int], List[int], List[int]]:
    if prompt == "":
        qwen_ids = [0]
        qwen_mask = [0]
    else:
        q_enc = qwen_tok(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_TEXT_TOKENS,
        )
        qwen_ids = list(q_enc["input_ids"])
        if not qwen_ids:
            qwen_ids = [0]
            qwen_mask = [0]
        else:
            qwen_mask = [1] * len(qwen_ids)

    t_enc = t5_tok(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_TEXT_TOKENS,
    )
    t5_ids = list(t_enc["input_ids"])
    t5_mask = [1] * len(t5_ids)
    return qwen_ids, qwen_mask, t5_ids, t5_mask


def run_export(args) -> dict:
    import numpy as np
    from PIL import Image
    from safetensors.numpy import save_file
    import torch
    from diffusers import AutoencoderKLQwenImage, CosmosTransformer3DModel
    from diffusers.models.condition_embedders import AnimaTextConditioner
    from transformers import AutoModel, AutoTokenizer

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dit_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    noise_np = load_or_create_noise(args.noise, args.height, args.width, args.seed)
    save_file({"noise": noise_np}, str(out_dir / "initial_noise.safetensors"))

    sigmas = static_shift_sigmas(args.steps, args.shift, args.schedule)
    use_cfg = abs(args.cfg_scale - 1.0) > 1e-6

    manifest = {
        "model_dir": str(args.model_dir),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "cfg_scale": args.cfg_scale,
        "shift": args.shift,
        "schedule": args.schedule,
        "dtype": args.dtype,
        "sigmas": sigmas,
        "tensors": {},
    }
    st_tensors: Dict[str, object] = {}
    manifest["tensors"]["initial_noise"] = save_stage_tensor(
        out_dir, "initial_noise", noise_np, st_tensors
    )

    # Stage 0: Dual tokenization (Qwen2 bare + T5 with trailing </s>)
    qwen_tok = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer")
    t5_tok = AutoTokenizer.from_pretrained(args.model_dir / "t5_tokenizer")

    pos_q_ids, pos_q_mask, pos_t_ids, pos_t_mask = tokenize_pair(qwen_tok, t5_tok, args.prompt)
    manifest["tensors"]["qwen_ids"] = save_stage_tensor(
        out_dir, "qwen_ids", np.asarray(pos_q_ids, dtype=np.int32), st_tensors
    )
    manifest["tensors"]["qwen_mask"] = save_stage_tensor(
        out_dir, "qwen_mask", np.asarray(pos_q_mask, dtype=np.int32), st_tensors
    )
    manifest["tensors"]["t5_ids"] = save_stage_tensor(
        out_dir, "t5_ids", np.asarray(pos_t_ids, dtype=np.int32), st_tensors
    )
    manifest["tensors"]["t5_mask"] = save_stage_tensor(
        out_dir, "t5_mask", np.asarray(pos_t_mask, dtype=np.int32), st_tensors
    )

    if use_cfg:
        neg_q_ids, neg_q_mask, neg_t_ids, neg_t_mask = tokenize_pair(
            qwen_tok, t5_tok, args.negative_prompt
        )
    else:
        neg_q_ids, neg_q_mask, neg_t_ids, neg_t_mask = [], [], [], []

    # Stage 1: Qwen3-0.6B-Base (matching --dtype) + 6L AnimaTextConditioner in FP32
    text_encoder = AutoModel.from_pretrained(
        args.model_dir / "text_encoder",
        dtype=dit_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    text_encoder.eval()

    def encode_qwen(ids: List[int], mask: List[int]):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        m = torch.tensor([mask], dtype=torch.float32, device=device).unsqueeze(-1)
        with torch.no_grad():
            h = text_encoder(input_ids=inp, use_cache=False).last_hidden_state.float()
            return h * m

    pos_qwen = encode_qwen(pos_q_ids, pos_q_mask)
    neg_qwen = encode_qwen(neg_q_ids, neg_q_mask) if use_cfg else None
    manifest["tensors"]["qwen_hidden"] = save_stage_tensor(
        out_dir, "qwen_hidden", pos_qwen[0].cpu(), st_tensors
    )
    del text_encoder
    if device.type == "mps":
        torch.mps.empty_cache()

    conditioner = AnimaTextConditioner.from_pretrained(
        args.model_dir / "text_conditioner",
        torch_dtype=torch.float32,
    ).to(device)
    conditioner.eval()

    def run_cond(q_hidden, q_mask: List[int], t_ids: List[int], t_mask: List[int]):
        t_inp = torch.tensor([t_ids], dtype=torch.long, device=device)
        tm = torch.tensor([t_mask], dtype=torch.float32, device=device).unsqueeze(-1)
        with torch.no_grad():
            out = conditioner(
                q_hidden,
                t_inp,
                source_attention_mask=torch.tensor([q_mask], dtype=torch.long, device=device),
                target_attention_mask=torch.tensor([t_mask], dtype=torch.long, device=device),
            )
            valid = out[:, : len(t_mask), :].float() * tm
        return valid

    pos_cond_valid = run_cond(pos_qwen, pos_q_mask, pos_t_ids, pos_t_mask)
    neg_cond_valid = (
        run_cond(neg_qwen, neg_q_mask, neg_t_ids, neg_t_mask) if use_cfg else None
    )
    manifest["tensors"]["conditioner_out"] = save_stage_tensor(
        out_dir, "conditioner_out", pos_cond_valid[0].cpu(), st_tensors
    )
    del conditioner
    if device.type == "mps":
        torch.mps.empty_cache()

    def pad_to_512(cond_tensor):
        seq = cond_tensor.shape[1]
        if seq >= CONTEXT_PAD_LEN:
            return cond_tensor
        pad = torch.zeros(
            (cond_tensor.shape[0], CONTEXT_PAD_LEN - seq, cond_tensor.shape[2]),
            dtype=cond_tensor.dtype,
            device=cond_tensor.device,
        )
        return torch.cat([cond_tensor, pad], dim=1)

    pos_cond = pad_to_512(pos_cond_valid).to(dtype=dit_dtype)
    neg_cond = pad_to_512(neg_cond_valid).to(dtype=dit_dtype) if use_cfg else None

    # Stage 2: CosmosTransformer3DModel denoising loop
    transformer = CosmosTransformer3DModel.from_pretrained(
        args.model_dir / "transformer",
        torch_dtype=dit_dtype,
    ).to(device)
    transformer.eval()

    latents = torch.from_numpy(noise_np).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for k in range(args.steps):
            sigma = sigmas[k]
            sigma_next = sigmas[k + 1]
            t_tensor = torch.tensor([sigma], device=device, dtype=dit_dtype)
            lat_5d = latents.unsqueeze(2).to(dtype=dit_dtype)
            padding_mask = torch.zeros(
                (1, 1, args.height // LATENT_DOWNSAMPLE, args.width // LATENT_DOWNSAMPLE),
                device=device,
                dtype=dit_dtype,
            )

            v_cond = transformer(
                hidden_states=lat_5d,
                timestep=t_tensor,
                encoder_hidden_states=pos_cond,
                padding_mask=padding_mask,
                return_dict=False,
            )[0][:, :, 0, :, :].float()

            if use_cfg:
                v_uncond = transformer(
                    hidden_states=lat_5d,
                    timestep=t_tensor,
                    encoder_hidden_states=neg_cond,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0][:, :, 0, :, :].float()
                vel = v_uncond + args.cfg_scale * (v_cond - v_uncond)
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
    vae = AutoencoderKLQwenImage.from_pretrained(
        args.model_dir / "vae",
        torch_dtype=torch.float32,
    ).to(device)
    vae.eval()
    with torch.no_grad():
        mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        z = (latents * std + mean).unsqueeze(2)
        decoded = vae.decode(z, return_dict=False)[0][:, :, 0, :, :]
        rgb = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()

    manifest["tensors"]["vae_rgb"] = save_stage_tensor(
        out_dir, "vae_rgb", rgb.astype(np.float32), st_tensors
    )
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb_u8, mode="RGB").save(out_dir / "m0_ref.png")
    save_file(st_tensors, str(out_dir / "reference_stages.safetensors"))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return st_tensors


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Official Diffusers Anima directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported stage tensors and PNG")
    parser.add_argument("--noise", type=Path, default=None, help="Optional external noise (.safetensors, .npy, raw f32)")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg-scale", type=float, default=4.5)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--schedule", type=str, choices=["simple", "linspace"], default="linspace")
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
