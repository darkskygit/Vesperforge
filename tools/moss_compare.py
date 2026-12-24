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


def uniform_mean(image):
    """Mean over local 11x11 uniform windows."""
    import numpy as np

    height, width = (min(n, 11) for n in image.shape[:2])
    integral = np.pad(image, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    return (integral[height:, width:] - integral[height:, :-width]
            - integral[:-height, width:] + integral[:-height, :-width]) / (height * width)


def _ssim_components(ref, candidate, local_mean):
    """Return mean (SSIM, contrast-structure) over local windows."""
    import numpy as np

    mu_ref, mu_cand = local_mean(ref), local_mean(candidate)
    var_ref = np.maximum(0, local_mean(ref * ref) - mu_ref ** 2)
    var_cand = np.maximum(0, local_mean(candidate * candidate) - mu_cand ** 2)
    covariance = local_mean(ref * candidate) - mu_ref * mu_cand
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    lum = (2 * mu_ref * mu_cand + c1) / (mu_ref ** 2 + mu_cand ** 2 + c1)
    cs = (2 * covariance + c2) / (var_ref + var_cand + c2)
    return float(np.clip((lum * cs).mean(), -1, 1)), float(np.clip(cs.mean(), 0, 1))


def ssim(ref, candidate, local_mean=uniform_mean):
    """Mean RGB SSIM with unit-range constants."""
    val, _ = _ssim_components(ref, candidate, local_mean)
    return val


def ms_ssim(ref, candidate, local_mean=uniform_mean):
    """Multi-scale SSIM (up to 5 Wang et al. scales, gracefully adapting to small images)."""
    import numpy as np

    weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    cur_ref = ref
    cur_cand = candidate
    cs_vals = []
    ssim_last = 1.0
    for idx in range(len(weights)):
        ssim_val, cs_val = _ssim_components(cur_ref, cur_cand, local_mean)
        cs_vals.append(cs_val)
        ssim_last = ssim_val
        h, w = cur_ref.shape[:2]
        if idx == len(weights) - 1 or h < 2 or w < 2:
            break
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        cur_ref = cur_ref[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 3).mean(axis=(1, 3))
        cur_cand = cur_cand[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 3).mean(axis=(1, 3))
    used_weights = weights[:len(cs_vals)]
    weight_sum = sum(used_weights)
    acc = 1.0
    for idx, (w_i, cs_i) in enumerate(zip(used_weights, cs_vals, strict=True)):
        term = max(1e-12, ssim_last if idx == len(used_weights) - 1 else cs_i)
        acc *= term ** (w_i / weight_sum)
    return float(np.clip(acc, -1, 1))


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


def gradient_error(ref, candidate):
    """Gradient-aware perceptual error from Sobel luma gradients."""
    import numpy as np

    def sobel(image):
        luma = image @ np.array([0.2126, 0.7152, 0.0722])
        padded = np.pad(luma, 1, mode="edge")
        tl, top, tr = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
        left, right = padded[1:-1, :-2], padded[1:-1, 2:]
        bl, bottom, br = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
        gx = ((tr - tl) + 2 * (right - left) + (br - bl)) / 4.0
        gy = ((bl - tl) + 2 * (bottom - top) + (br - tr)) / 4.0
        return gx, gy

    rx, ry = sobel(ref)
    cx, cy = sobel(candidate)
    diff_mag = np.hypot(cx - rx, cy - ry)
    return float(diff_mag.mean()), float(np.sqrt(np.mean(diff_mag ** 2)))


def compute_lpips(ref, candidate, lpips_fn=None):
    """Compute standard LPIPS if available offline, or return None with status."""
    if lpips_fn is not None:
        return float(lpips_fn(ref, candidate)), "computed_hook"
    try:
        import lpips  # type: ignore
        import torch
    except ImportError as exc:
        return None, f"unavailable_offline: {exc}"
    try:
        cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
        has_alex = cache_dir.is_dir() and any(cache_dir.glob("*alex*.pth"))
        if not has_alex:
            return None, "unavailable_offline: missing local AlexNet LPIPS weights"
        model = lpips.LPIPS(net="alex", verbose=False)
        model.eval()
        with torch.no_grad():
            t_ref = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0).float() * 2.0 - 1.0
            t_cand = torch.from_numpy(candidate).permute(2, 0, 1).unsqueeze(0).float() * 2.0 - 1.0
            score = model(t_ref, t_cand)
        return float(score.item()), "computed"
    except Exception as exc:
        return None, f"unavailable_offline: {exc}"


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


def laplacian_energy_ratio(ref_laplacian, candidate_laplacian, roi):
    """Candidate to reference Laplacian RMS over the edge region. Only a flat reference can return None."""
    import numpy as np

    ref_energy, energy = (
        math.sqrt(float(np.mean(values.ravel()[roi] ** 2))) for values in (ref_laplacian, candidate_laplacian)
    )
    return energy / ref_energy if ref_energy else (None if energy else 1.0)


def block_metrics(squared, abs_delta=None):
    import numpy as np

    height, width = squared.shape
    blocks = []
    for y in range(0, height, 64):
        for x in range(0, width, 64):
            mse = float(squared[y:y + 64, x:x + 64].mean())
            max_abs = float(np.max(abs_delta[y:y + 64, x:x + 64])) if abs_delta is not None else 0.0
            blocks.append((mse, x, y, max_abs))
    blocks.sort(key=lambda row: -row[0])
    worst, x, y, worst_max_abs = blocks[0]
    p05 = blocks[math.ceil(0.05 * len(blocks)) - 1][0]
    return {
        "block_p05_psnr_db": psnr(p05),
        "worst_block": {"x": x, "y": y, "width": min(64, width - x),
                        "height": min(64, height - y), "psnr_db": psnr(worst)},
        "worst_block_max_abs_error": worst_max_abs,
        "worst_block_max_rgb8_error": worst_max_abs * 255.0,
    }


def visual_metrics(ref, candidate, lpips_fn=None):
    import numpy as np

    if ref.shape != candidate.shape:
        raise ValueError(f"PNG dimensions differ: {ref.shape} vs {candidate.shape}")
    ref_nonfinite = int(np.count_nonzero(~np.isfinite(ref)))
    cand_nonfinite = int(np.count_nonzero(~np.isfinite(candidate)))
    nonfinite = ref_nonfinite + cand_nonfinite
    if nonfinite:
        height, width = ref.shape[:2]
        return {
            "width": width,
            "height": height,
            "nonfinite_pixels": nonfinite,
            "ref_nonfinite_pixels": ref_nonfinite,
            "candidate_nonfinite_pixels": cand_nonfinite,
            "mean_absolute_error": None,
            "rmse": None,
            "psnr_db": None,
            "pixel_identical": False,
            "ssim": None,
            "ms_ssim": None,
            "gradient_mae": None,
            "gradient_rmse": None,
            "lpips": None,
            "lpips_status": "skipped_nonfinite",
            "rgb8_abs_error_p95": None,
            "rgb8_abs_error_p99": None,
            "rgb8_abs_error_max": None,
            "edge_roi_pixels": 0,
            "edge_roi_psnr_db": None,
            "edge_roi_mae": None,
            "edge_roi_rmse": None,
            "edge_roi_rgb8_p99": None,
            "laplacian_energy_ratio": None,
            "block_p05_psnr_db": None,
            "worst_block": {"x": 0, "y": 0, "width": min(64, width), "height": min(64, height), "psnr_db": None},
            "worst_block_max_abs_error": None,
            "worst_block_max_rgb8_error": None,
        }

    delta = candidate - ref
    abs_delta = np.abs(delta)
    abs_rgb8 = np.abs(np.rint(candidate * 255.0) - np.rint(ref * 255.0))
    squared = (delta ** 2).mean(axis=2)
    mse = float(squared.mean())
    ref_grad, ref_lap = edge_maps(ref)
    _, cand_lap = edge_maps(candidate)
    roi = edge_roi(ref_grad)
    roi_abs = abs_delta.reshape(-1, 3)[roi]
    roi_rgb8 = abs_rgb8.reshape(-1, 3)[roi]
    roi_mse = float(squared.ravel()[roi].mean())
    grad_mae, grad_rmse = gradient_error(ref, candidate)
    lpips_score, lpips_status = compute_lpips(ref, candidate, lpips_fn=lpips_fn)
    return {
        "width": ref.shape[1],
        "height": ref.shape[0],
        "nonfinite_pixels": 0,
        "ref_nonfinite_pixels": 0,
        "candidate_nonfinite_pixels": 0,
        "mean_absolute_error": float(np.mean(abs_delta)),
        "rmse": math.sqrt(mse),
        "psnr_db": psnr(mse),
        "pixel_identical": not mse,
        "ssim": ssim(ref, candidate),
        "ms_ssim": ms_ssim(ref, candidate),
        "gradient_mae": grad_mae,
        "gradient_rmse": grad_rmse,
        "lpips": lpips_score,
        "lpips_status": lpips_status,
        "rgb8_abs_error_p95": float(np.percentile(abs_rgb8, 95)),
        "rgb8_abs_error_p99": float(np.percentile(abs_rgb8, 99)),
        "rgb8_abs_error_max": float(np.max(abs_rgb8)),
        "edge_roi_pixels": int(roi.size),
        "edge_roi_psnr_db": psnr(roi_mse),
        "edge_roi_mae": float(np.mean(roi_abs)),
        "edge_roi_rmse": math.sqrt(roi_mse),
        "edge_roi_rgb8_p99": float(np.percentile(roi_rgb8, 99)),
        "laplacian_energy_ratio": laplacian_energy_ratio(ref_lap, cand_lap, roi),
        **block_metrics(squared, abs_delta),
    }


def visual_gate(metrics, baseline=None, noise_multiplier=1.0, *,
                quality_gate=False, min_psnr_db=35.0, max_lpips=0.03,
                max_rgb8_p99=8.0, min_ms_ssim=0.98):
    ratio = metrics["laplacian_energy_ratio"]
    nonfinite = metrics.get("nonfinite_pixels", 0)
    checks = {
        "nonfinite_pixels": nonfinite == 0,
        "laplacian_energy_ratio": ratio is not None and 0.95 <= ratio <= 1.05,
    }
    limits = {"nonfinite_pixels": 0, "laplacian_energy_ratio": [0.95, 1.05]}
    if quality_gate:
        limits["psnr_db"] = min_psnr_db
        checks["psnr_db"] = (nonfinite == 0) and (
            metrics["psnr_db"] is None or metrics["psnr_db"] >= min_psnr_db
        )
        limits["rgb8_abs_error_p99"] = max_rgb8_p99
        checks["rgb8_abs_error_p99"] = (
            metrics.get("rgb8_abs_error_p99") is not None
            and metrics["rgb8_abs_error_p99"] <= max_rgb8_p99
        )
        if metrics.get("lpips") is not None:
            limits["lpips"] = max_lpips
            checks["lpips"] = metrics["lpips"] <= max_lpips
        else:
            limits["ms_ssim"] = min_ms_ssim
            checks["ms_ssim"] = (
                metrics.get("ms_ssim") is not None and metrics["ms_ssim"] >= min_ms_ssim
            )
    if baseline is not None:
        # Calibrated floors sit beside the absolute quality floors under their own keys, so a noisy
        # baseline can never loosen an absolute limit. Both sets must pass.
        for key in ("psnr_db", "edge_roi_psnr_db", "block_p05_psnr_db"):
            floor = baseline[key]
            name = key + "_vs_baseline"
            limits[name] = None if floor is None else floor - 20 * math.log10(noise_multiplier)
            checks[name] = (nonfinite == 0) and (
                metrics[key] is None or (floor is not None and metrics[key] >= limits[name])
            )
        key, name = "ssim", "ssim_vs_baseline"
        limits[name] = max(-1.0, 1 - (1 - baseline[key]) * noise_multiplier * noise_multiplier)
        checks[name] = metrics[key] is not None and metrics[key] >= limits[name]
        key, name = "mean_absolute_error", "mean_absolute_error_vs_baseline"
        limits[name] = min(1.0, baseline[key] * noise_multiplier)
        checks[name] = metrics[key] is not None and metrics[key] <= limits[name]
    return {"passes": all(checks.values()), "checks": checks, "limits": limits}


def _resolve_wall_seconds(wall_s, receipt_path):
    if wall_s is not None:
        return float(wall_s)
    if receipt_path is not None:
        data = json.loads(Path(receipt_path).read_text())
        if "seconds" not in data:
            raise ValueError(f"Receipt {receipt_path} lacks a numeric 'seconds' field")
        return float(data["seconds"])
    return None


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

    ref_wall = _resolve_wall_seconds(getattr(args, "reference_wall_s", None),
                                     getattr(args, "reference_receipt", None))
    cand_wall = _resolve_wall_seconds(getattr(args, "native_wall_s", None),
                                      getattr(args, "native_receipt", None))
    timing = None
    if ref_wall is not None or cand_wall is not None:
        timing = {"reference_wall_s": ref_wall, "native_wall_s": cand_wall}
        if ref_wall is not None and cand_wall is not None and ref_wall > 0 and cand_wall > 0:
            delta_s = cand_wall - ref_wall
            timing.update({
                "wall_delta_s": delta_s,
                "wall_delta_pct": 100.0 * delta_s / ref_wall,
                "speedup": ref_wall / cand_wall,
            })

    quality_gate = bool(getattr(args, "quality_gate", False))
    result = {
        **metrics,
        "reference_layout": colors(ref),
        "native_layout": colors(native),
        "gate": visual_gate(
            metrics,
            baseline,
            noise_multiplier,
            quality_gate=quality_gate,
            min_psnr_db=getattr(args, "min_psnr_db", 35.0),
            max_lpips=getattr(args, "max_lpips", 0.03),
            max_rgb8_p99=getattr(args, "max_rgb8_p99", 8.0),
            min_ms_ssim=getattr(args, "min_ms_ssim", 0.98),
        ),
    }
    if timing is not None:
        result["timing"] = timing
    return result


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
    metrics.add_argument("--quality-gate", action="store_true",
                         help="Enforce absolute quality thresholds (PSNR, RGB8 P99, LPIPS/MS-SSIM, edges, finite)")
    metrics.add_argument("--min-psnr-db", type=float, default=35.0)
    metrics.add_argument("--max-lpips", type=float, default=0.03)
    metrics.add_argument("--max-rgb8-p99", type=float, default=8.0)
    metrics.add_argument("--min-ms-ssim", type=float, default=0.98)
    metrics.add_argument("--reference-wall-s", type=float)
    metrics.add_argument("--native-wall-s", type=float)
    metrics.add_argument("--reference-receipt", type=Path)
    metrics.add_argument("--native-receipt", type=Path)
    metrics.set_defaults(handler=compare)

    args = parser.parse_args()
    if args.handler is compare:
        if bool(args.baseline_sequential) != bool(args.baseline_paired) or (
            args.gate and not args.quality_gate and not args.baseline_paired
        ):
            parser.error("Supply both --baseline-sequential and --baseline-paired for calibration")
        if not math.isfinite(args.noise_multiplier) or args.noise_multiplier < 1:
            parser.error("--noise-multiplier must be finite and >= 1")
    result = args.handler(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int((getattr(args, "gate", False) or getattr(args, "quality_gate", False)) and not result["gate"]["passes"])


if __name__ == "__main__":
    raise SystemExit(main())
