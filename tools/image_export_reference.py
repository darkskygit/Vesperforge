"""Shared fixture IO for staged image reference exports."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

LATENT_CHANNELS = 16
LATENT_DOWNSAMPLE = 8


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
