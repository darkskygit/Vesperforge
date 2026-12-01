#!/usr/bin/env python3
"""Prepare matched CPU noise, run a Comfy workflow, or compare its PNG to native MOSS."""

import argparse
import json
import math
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def shared_noise(args):
    import torch
    from safetensors.torch import save_file

    if args.width < 16 or args.height < 16 or args.width % 16 or args.height % 16:
        raise ValueError("image dimensions must be positive multiples of 16")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn(
        (1, 128, args.height // 16, args.width // 16),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    save_file({"noise": noise}, args.output)
    return {"path": str(args.output), "seed": args.seed, "shape": list(noise.shape)}


def reference(args):
    graph = json.loads(args.workflow.read_text())
    if "prompt" in graph:
        graph = graph["prompt"]
    url = args.url.rstrip("/")
    data = json.dumps({"prompt": graph}).encode()
    post = Request(url + "/prompt", data=data, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urlopen(post, timeout=30) as reply:
        prompt_id = json.load(reply)["prompt_id"]
    while time.monotonic() - started < args.timeout:
        with urlopen(url + "/history/" + prompt_id, timeout=30) as reply:
            history = json.load(reply).get(prompt_id)
        if history:
            status = history["status"]
            if status.get("status_str") != "success":
                raise RuntimeError(f"Comfy workflow {prompt_id} failed: {status}")
            images = [
                image
                for node in history["outputs"].values()
                for image in node.get("images", [])
                if image.get("type") == "output"
            ]
            if len(images) != 1:
                raise RuntimeError(f"Expected one saved output from Comfy, received {len(images)}")
            with urlopen(url + "/view?" + urlencode(images[0]), timeout=30) as reply:
                args.output.write_bytes(reply.read())
            return {"path": str(args.output), "prompt_id": prompt_id, "wall_s": time.monotonic() - started}
        time.sleep(2)
    raise TimeoutError(f"Comfy workflow {prompt_id} exceeded the observation timeout")


def read_rgb(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255


def psnr(mse):
    return -10 * math.log10(mse) if mse else None


def ssim(ref, candidate):
    """Mean RGB SSIM with local 11x11 uniform windows and unit-range constants."""
    import numpy as np

    height, width = (min(n, 11) for n in ref.shape[:2])

    def local_mean(image):
        integral = np.pad(image, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
        return (integral[height:, width:] - integral[height:, :-width]
                - integral[:-height, width:] + integral[:-height, :-width]) / (height * width)

    mu_ref, mu_cand = local_mean(ref), local_mean(candidate)
    var_ref = np.maximum(0, local_mean(ref * ref) - mu_ref ** 2)
    var_cand = np.maximum(0, local_mean(candidate * candidate) - mu_cand ** 2)
    covariance = local_mean(ref * candidate) - mu_ref * mu_cand
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    similarity = ((2 * mu_ref * mu_cand + c1) * (2 * covariance + c2)
                  / ((mu_ref ** 2 + mu_cand ** 2 + c1) * (var_ref + var_cand + c2)))
    return float(np.clip(similarity.mean(), -1, 1))


def edge_maps(image):
    import numpy as np

    luma = image @ np.array([0.2126, 0.7152, 0.0722])
    padded = np.pad(luma, 1, mode="edge")
    tl, top, tr = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    left, right = padded[1:-1, :-2], padded[1:-1, 2:]
    bl, bottom, br = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
    gx = (tr - tl) + 2 * (right - left) + (br - bl)
    gy = (bl - tl) + 2 * (bottom - top) + (br - tr)
    laplacian = (top - luma) + (bottom - luma) + (left - luma) + (right - luma)
    # A centered Sobel derivative cancels on the centerline of a one-pixel
    # stroke. Include one-sided gradients so the ROI can see the stroke itself.
    one_sided = np.maximum.reduce([np.abs(neighbor - luma) for neighbor in (top, bottom, left, right)])
    return np.maximum(np.hypot(gx, gy) / 4, one_sided), laplacian


def edge_roi(gradient):
    import numpy as np

    flat = gradient.ravel()
    if not flat.any():
        # A flat reference has no edge locations. Detect new texture anywhere.
        return np.arange(flat.size)
    count = math.ceil(flat.size / 10)
    cutoff = np.partition(flat, flat.size - count)[flat.size - count]
    stronger = np.flatnonzero(flat > cutoff)
    ties = np.flatnonzero(flat == cutoff)[:count - stronger.size]
    return np.concatenate((stronger, ties))


def block_metrics(squared):
    height, width = squared.shape
    blocks = []
    for y in range(0, height, 64):
        for x in range(0, width, 64):
            mse = float(squared[y:y + 64, x:x + 64].mean())
            blocks.append((mse, x, y))
    blocks.sort(key=lambda row: -row[0])
    worst, x, y = blocks[0]
    p05 = blocks[math.ceil(0.05 * len(blocks)) - 1][0]
    return {
        "block_p05_psnr_db": psnr(p05),
        "worst_block": {"x": x, "y": y, "width": min(64, width - x),
                        "height": min(64, height - y), "psnr_db": psnr(worst)},
    }


def visual_metrics(ref, candidate):
    import numpy as np

    if ref.shape != candidate.shape:
        raise ValueError(f"PNG dimensions differ: {ref.shape} vs {candidate.shape}")
    delta = candidate - ref
    squared = (delta ** 2).mean(axis=2)
    mse = float(squared.mean())
    ref_grad, ref_lap = edge_maps(ref)
    _, cand_lap = edge_maps(candidate)
    roi = edge_roi(ref_grad)

    def rms(values):
        return math.sqrt(float(np.mean(values.ravel()[roi] ** 2)))

    ref_energy, cand_energy = rms(ref_lap), rms(cand_lap)
    ratio = cand_energy / ref_energy if ref_energy else (None if cand_energy else 1.0)
    return {
        "width": ref.shape[1],
        "height": ref.shape[0],
        "mean_absolute_error": float(np.mean(np.abs(delta))),
        "rmse": math.sqrt(mse),
        "psnr_db": psnr(mse),
        "pixel_identical": not mse,
        "ssim": ssim(ref, candidate),
        "edge_roi_pixels": int(roi.size),
        "edge_roi_psnr_db": psnr(float(squared.ravel()[roi].mean())),
        "laplacian_energy_ratio": ratio,
        **block_metrics(squared),
    }


def visual_gate(metrics, baseline=None, noise_multiplier=1.0):
    ratio = metrics["laplacian_energy_ratio"]
    checks = {"laplacian_energy_ratio": ratio is not None and 0.95 <= ratio <= 1.05}
    limits = {"laplacian_energy_ratio": [0.95, 1.05]}
    if baseline is not None:
        for key in ("psnr_db", "edge_roi_psnr_db", "block_p05_psnr_db"):
            floor = baseline[key]
            limits[key] = None if floor is None else floor - 20 * math.log10(noise_multiplier)
            checks[key] = metrics[key] is None or (floor is not None and metrics[key] >= limits[key])
        key = "ssim"
        limits[key] = max(-1.0, 1 - (1 - baseline[key]) * noise_multiplier * noise_multiplier)
        checks[key] = metrics[key] >= limits[key]
        key = "mean_absolute_error"
        limits[key] = min(1.0, baseline[key] * noise_multiplier)
        checks[key] = metrics[key] <= limits[key]
    return {"passes": all(checks.values()), "checks": checks, "limits": limits}


def compare(args):
    import numpy as np

    def colors(image):
        r, g, b = np.moveaxis(image, -1, 0)
        red = (r - np.maximum(g, b)) > 0.23
        blue = (b - np.maximum(r, g)) > 0.23

        def center(mask):
            _, x = np.where(mask)
            return float(x.mean() / mask.shape[1]) if x.size else None

        return {
            "red_fraction": float(red.mean()),
            "blue_fraction": float(blue.mean()),
            "red_center_x": center(red),
            "blue_center_x": center(blue),
        }

    ref = read_rgb(args.reference)
    native = read_rgb(args.native)
    metrics = visual_metrics(ref, native)
    baseline_paths = (getattr(args, "baseline_sequential", None), getattr(args, "baseline_paired", None))
    baseline = None
    noise_multiplier = getattr(args, "noise_multiplier", 1.0)
    if any(baseline_paths):
        if not all(baseline_paths):
            raise ValueError("Supply both sequential and paired baseline PNGs")
        seq, paired = map(read_rgb, baseline_paths)
        if seq.shape != ref.shape:
            raise ValueError("Baseline and candidate comparisons must share image dimensions")
        baseline = visual_metrics(paired, seq)
        metrics["baseline"] = {"sequential": str(baseline_paths[0]), "paired": str(baseline_paths[1]),
                               "noise_multiplier": noise_multiplier, "metrics": baseline}
    return {
        **metrics,
        "reference_layout": colors(ref),
        "native_layout": colors(native),
        "gate": visual_gate(metrics, baseline, noise_multiplier),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    noise = commands.add_parser("noise", help="Generate the CPU noise Comfy prepares for an empty latent")
    noise.add_argument("--width", type=int, required=True)
    noise.add_argument("--height", type=int, required=True)
    noise.add_argument("--seed", type=int, required=True)
    noise.add_argument("--output", type=Path, required=True)
    noise.set_defaults(handler=shared_noise)

    comfy = commands.add_parser("reference", help="Submit an existing Comfy API workflow")
    comfy.add_argument("--workflow", type=Path, required=True)
    comfy.add_argument("--output", type=Path, required=True)
    comfy.add_argument("--url", default="http://127.0.0.1:8188")
    comfy.add_argument("--timeout", type=int, default=1800)
    comfy.set_defaults(handler=reference)

    metrics = commands.add_parser("compare", help="Compare two saved PNGs")
    metrics.add_argument("--reference", type=Path, required=True)
    metrics.add_argument("--native", type=Path, required=True)
    metrics.add_argument("--baseline-sequential", type=Path)
    metrics.add_argument("--baseline-paired", type=Path)
    metrics.add_argument("--noise-multiplier", type=float, default=1.0,
                         help="Scale the calibrated error budget (default: 1)")
    metrics.add_argument("--gate", action="store_true",
                         help="Exit 1 on a visual gate failure and require a matched baseline pair")
    metrics.set_defaults(handler=compare)

    args = parser.parse_args()
    if args.handler is compare:
        if bool(args.baseline_sequential) != bool(args.baseline_paired) or (args.gate and not args.baseline_paired):
            parser.error("Supply both --baseline-sequential and --baseline-paired for calibration")
        if not math.isfinite(args.noise_multiplier) or args.noise_multiplier < 1:
            parser.error("--noise-multiplier must be finite and >= 1")
    result = args.handler(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(getattr(args, "gate", False) and not result["gate"]["passes"])


if __name__ == "__main__":
    raise SystemExit(main())
