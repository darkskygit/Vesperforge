#!/usr/bin/env python3
"""Compare a candidate image set with a reference set, offline.

Each directory holds one `<case id>.png` per manifest case. An optional
`<case id>.json` beside it holds the image CLI receipt, which supplies the
generation time. The output directory receives receipt.json, summary.md and
comparison.png. The tool reports measurements and sets no pass thresholds.

SSIM and MS-SSIM follow Wang et al. (2004, 2003). CIEDE2000 follows Sharma, Wu
and Dalal (2005). These are independent implementations of the published
formulas. LPIPS-Alex (Zhang et al. 2018) runs from the optional lpips package.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import unicodedata

from moss_compare import (
    block_metrics, edge_maps, edge_roi, laplacian_energy_ratio, ms_ssim, psnr, read_rgb, ssim,
)

SCHEMA_VERSION = 1
MANIFEST = Path(__file__).resolve().with_name("image_quality_manifest.json")
CASE_ID = re.compile(r"[a-z0-9][a-z0-9-]*")
CANDIDATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]*")
BOOTSTRAP_DRAWS = 2048
BOOTSTRAP_SEED = 20260101
# Identical images have no finite PSNR. Aggregates cap every PSNR here so that they still count.
PSNR_CAP_DB = 100.0
GRID_PERIOD = 16
# weights/v0.1/alex.pth in the lpips 0.1.4 package.
LPIPS_LINEAR_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"
LUMA = (0.2126, 0.7152, 0.0722)
DIFFERENCE_GAIN = 8

# Metric name, table heading and decimals, in report order.
METRICS = (
    ("psnr_db", "PSNR dB", 2),
    ("ssim", "SSIM", 4),
    ("ms_ssim", "MS-SSIM", 4),
    ("lpips", "LPIPS", 4),
    ("delta_e00", "dE00", 3),
    ("sharpness_ratio", "Sharpness ratio", 3),
    ("grid16_ratio", "Grid16 ratio", 3),
    ("worst_block_psnr_db", "Worst block dB", 2),
    ("speedup", "Speedup", 3),
    ("reference_ocr_accuracy", "Reference OCR", 3),
    ("candidate_ocr_accuracy", "Candidate OCR", 3),
    ("ocr_accuracy_delta", "OCR delta", 3),
)

# JavaScript for Automation reaches Vision on a stock macOS install, without Xcode tools or Python packages.
# Language correction stays off because it can repair a glyph that the model drew wrong.
VISION_SCRIPT = """
ObjC.import("Vision");
function run(argv) {
  return JSON.stringify(JSON.parse(argv[0]).map(({path, languages}) => {
    const request = $.VNRecognizeTextRequest.alloc.init;
    request.recognitionLevel = 0;
    request.usesLanguageCorrection = false;
    request.recognitionLanguages = $(languages);
    const url = $.NSURL.fileURLWithPath(path);
    const handler = $.VNImageRequestHandler.alloc.initWithURLOptions(url, $({}));
    const error = Ref();
    if (!handler.performRequestsError($([request]), error)) {
      throw new Error("Vision failed: " + ObjC.unwrap(error[0].localizedDescription));
    }
    return ObjC.unwrap(request.results)
      .map(row => ObjC.unwrap(ObjC.unwrap(row.topCandidates(1))[0].string)).join("\\n");
  }));
}
"""


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = manifest.get("cases") if isinstance(manifest, dict) else None
    if not isinstance(cases, list) or not cases or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"The manifest needs schema_version {SCHEMA_VERSION} and a nonempty cases array")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"id", "category", "prompt", "expected_text", "seed"}:
            raise ValueError("Each manifest case needs exactly id, category, prompt, expected_text and seed")
        if not isinstance(case["id"], str) or not CASE_ID.fullmatch(case["id"]) or case["id"] in seen:
            raise ValueError(f"Manifest case ID is invalid or repeated: {case['id']!r}")
        seen.add(case["id"])
        texts = [case["category"], case["prompt"]]
        if case["expected_text"] is not None:
            texts.append(case["expected_text"])
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(f"Case {case['id']} has empty text")
        if type(case["seed"]) is not int or case["seed"] < 0:
            raise ValueError(f"Case {case['id']} needs a nonnegative integer seed")
    return cases


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generation_seconds(directory, case):
    path = directory / f"{case['id']}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    seconds = record.get("seconds") if isinstance(record, dict) else None
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{path} needs positive finite seconds")
    if "seed" in record and record["seed"] != case["seed"]:
        raise ValueError(f"{path} used seed {record['seed']}. The manifest needs {case['seed']}")
    return float(seconds)


def gaussian_mean(image):
    """Valid-region 11x11 Gaussian window mean with sigma 1.5, as in Wang et al. 2004."""
    import numpy as np

    for axis in (0, 1):
        size = min(image.shape[axis], 11)
        kernel = np.exp(-((np.arange(size) - (size - 1) / 2) ** 2) / (2 * 1.5 ** 2))
        kernel /= kernel.sum()
        view = np.moveaxis(image, axis, 0)
        span = view.shape[0] - size + 1
        total = kernel[0] * view[:span]
        for offset in range(1, size):
            total += kernel[offset] * view[offset:offset + span]
        image = np.moveaxis(total, 0, axis)
    return image


def srgb_to_lab(image):
    """Convert linear sRGB values to CIE Lab with a D65 white point."""
    import numpy as np

    to_xyz = np.array([
        [0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = image @ to_xyz.T / to_xyz.sum(axis=1)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])), axis=-1)


def ciede2000(lab1, lab2):
    """CIEDE2000 color difference, following Sharma, Wu and Dalal 2005."""
    import numpy as np

    l1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    mean_c7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(mean_c7 / (mean_c7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    gray = c1 * c2 == 0
    dh = np.where(gray, 0, (h2 - h1 + 180) % 360 - 180)
    # A hue pair exactly 180 degrees apart keeps the sign of h2 - h1.
    dh = np.where((dh == -180) & (h2 > h1), 180, dh)
    dl, dc = l2 - l1, c2 - c1
    dhue = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh) / 2)
    mean_l, mean_c = (l1 + l2) / 2, (c1 + c2) / 2
    total_h = h1 + h2
    mean_h = np.where(gray, total_h, np.where(
        np.abs(h1 - h2) <= 180, total_h / 2, np.where(total_h < 360, total_h / 2 + 180, total_h / 2 - 180)))
    t = (1 - 0.17 * np.cos(np.radians(mean_h - 30)) + 0.24 * np.cos(np.radians(2 * mean_h))
         + 0.32 * np.cos(np.radians(3 * mean_h + 6)) - 0.20 * np.cos(np.radians(4 * mean_h - 63)))
    sl = 1 + 0.015 * (mean_l - 50) ** 2 / np.sqrt(20 + (mean_l - 50) ** 2)
    sc, sh = 1 + 0.045 * mean_c, 1 + 0.015 * mean_c * t
    rc = 2 * np.sqrt(mean_c ** 7 / (mean_c ** 7 + 25.0 ** 7))
    rt = -np.sin(np.radians(60 * np.exp(-(((mean_h - 275) / 25) ** 2)))) * rc
    lightness, chroma, hue = dl / sl, dc / sc, dhue / sh
    return np.sqrt(np.maximum(0, lightness ** 2 + chroma ** 2 + hue ** 2 + rt * chroma * hue))


def delta_e00(ref, candidate):
    """Mean CIEDE2000 after an 8x box downsample in linear light."""
    import numpy as np

    def downsample(image):
        height, width = image.shape[:2]
        image = np.pad(image, ((0, -height % 8), (0, -width % 8), (0, 0)), mode="edge")
        linear = np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)
        return linear.reshape(image.shape[0] // 8, 8, image.shape[1] // 8, 8, 3).mean(axis=(1, 3))

    return float(ciede2000(srgb_to_lab(downsample(ref)), srgb_to_lab(downsample(candidate))).mean())


def grid_peak(image):
    """Spectral peak of luma steps at a 16-pixel period, relative to nearby frequencies.

    A patch grid adds steps at every 16th row or column. The mean absolute step per
    position then has peaks at the harmonics of 1/16. Without a grid the value is near 1.
    """
    import numpy as np

    luma = image @ np.array(LUMA)
    peaks = []
    for plane in (luma, luma.T):
        width = plane.shape[1] // GRID_PERIOD * GRID_PERIOD
        spacing = width // GRID_PERIOD
        reach = min(8, (spacing - 1) // 2)
        if reach < 1:
            raise ValueError(f"Grid analysis needs images of at least {3 * GRID_PERIOD} pixels per side")
        steps = np.abs(np.diff(plane[:, :width], axis=1)).mean(axis=0)
        # Position 0 has no left neighbor. The mean adds no step there.
        spectrum = np.abs(np.fft.rfft(np.concatenate(([steps.mean()], steps)))) / width
        for harmonic in range(spacing, width // 2 + 1, spacing):
            nearby = [bin_ for offset in range(1, reach + 1) for bin_ in (harmonic - offset, harmonic + offset)
                      if bin_ < spectrum.size]
            peaks.append((spectrum[harmonic], spectrum[nearby].mean()))
    harmonic, nearby = np.mean(peaks, axis=0)
    # The floor is far below one 8-bit level, so a flat image reads as no grid.
    floor = 1e-5
    return float((harmonic + floor) / (nearby + floor))


def load_lpips():
    """Load LPIPS-Alex from local files. Raise instead of downloading weights."""
    try:
        import lpips
        import torch
        import torchvision
    except ImportError as error:
        raise RuntimeError(f"--require-lpips needs the lpips, torch and torchvision packages: {error}") from error
    # The LPIPS constructor downloads this exact file if it is absent. An older AlexNet file does not count.
    name = torchvision.models.AlexNet_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[-1]
    if not (Path(torch.hub.get_dir()) / "checkpoints" / name).is_file():
        raise RuntimeError(f"--require-lpips needs the AlexNet weights {name} in the local torch hub cache")
    # The package ships its linear weights as a legacy pickle that weights_only refuses, so check the bytes first.
    linear = (Path(lpips.__file__).with_name("weights") / "v0.1/alex.pth").read_bytes()
    if hashlib.sha256(linear).hexdigest() != LPIPS_LINEAR_SHA256:
        raise RuntimeError("The lpips package has unknown AlexNet linear weights")
    model = lpips.LPIPS(net="alex", pretrained=False, verbose=False).eval()
    loaded = model.load_state_dict(torch.load(io.BytesIO(linear), map_location="cpu", weights_only=False), strict=False)
    if loaded.unexpected_keys or any(re.match(r"lin\d", key) for key in loaded.missing_keys):
        raise RuntimeError("The lpips package weights do not match its AlexNet model")

    def score(ref, candidate):
        with torch.no_grad():
            pair = [torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
                    for image in (ref, candidate)]
            value = float(model(*pair).item())
        if not math.isfinite(value):
            raise RuntimeError("LPIPS returned a nonfinite score")
        return value

    return score


def image_metrics(ref, candidate, lpips_score=None):
    if ref.shape != candidate.shape:
        raise ValueError(f"PNG dimensions differ: {ref.shape[:2]} and {candidate.shape[:2]}")
    squared = ((candidate - ref) ** 2).mean(axis=2)
    ref_gradient, ref_laplacian = edge_maps(ref)
    _, candidate_laplacian = edge_maps(candidate)
    ref_grid, candidate_grid = grid_peak(ref), grid_peak(candidate)
    block = block_metrics(squared)["worst_block"]
    return {
        "pixel_identical": not squared.any(),
        "psnr_db": psnr(float(squared.mean())),
        "ssim": ssim(ref, candidate, gaussian_mean),
        "ms_ssim": ms_ssim(ref, candidate, gaussian_mean),
        "lpips": lpips_score(ref, candidate) if lpips_score else None,
        "delta_e00": delta_e00(ref, candidate),
        "sharpness_ratio": laplacian_energy_ratio(ref_laplacian, candidate_laplacian, edge_roi(ref_gradient)),
        "reference_grid16_peak": ref_grid,
        "candidate_grid16_peak": candidate_grid,
        "grid16_ratio": candidate_grid / ref_grid,
        "worst_block": block,
        "worst_block_psnr_db": block["psnr_db"],
    }


def normalize_text(text):
    """Ignore case, width variants and all spacing, including line breaks."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def character_accuracy(expected, actual):
    expected, actual = normalize_text(expected), normalize_text(actual)
    row = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, right in enumerate(actual, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (left != right))
    return 1 - row[-1] / max(len(expected), len(actual))


def recognize_text(jobs):
    """Read text from (path, expected text) pairs with the macOS Vision framework."""
    if sys.platform != "darwin":
        raise RuntimeError("--enable-ocr needs macOS")
    payload = [
        {"path": str(path.resolve()),
         "languages": ["en-US"] if expected.isascii() else ["zh-Hans", "en-US"]}
        for path, expected in jobs
    ]
    result = subprocess.run(
        ["/usr/bin/osascript", "-l", "JavaScript", "-e", VISION_SCRIPT, json.dumps(payload)],
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode:
        raise RuntimeError(f"Vision text recognition failed: {result.stderr.strip()}")
    texts = json.loads(result.stdout)
    if len(texts) != len(jobs):
        raise RuntimeError("Vision returned an unexpected number of results")
    return texts


def add_ocr(rows, reference_dir, candidate_dir, recognize):
    text_rows = [row for row in rows if row["expected_text"] is not None]
    if not text_rows:
        raise ValueError("--enable-ocr needs at least one manifest case with expected_text")
    texts = iter(recognize([
        (directory / f"{row['id']}.png", row["expected_text"])
        for row in text_rows for directory in (reference_dir, candidate_dir)
    ]))
    for row in text_rows:
        ocr = {}
        for side in ("reference", "candidate"):
            text = next(texts)
            accuracy = character_accuracy(row["expected_text"], text)
            ocr[side] = {"text": text, "accuracy": accuracy, "correct": accuracy == 1}
            row["metrics"][f"{side}_ocr_accuracy"] = accuracy
        row["metrics"]["ocr_accuracy_delta"] = ocr["candidate"]["accuracy"] - ocr["reference"]["accuracy"]
        row["ocr"] = ocr
    pairs = [(row["ocr"]["reference"]["correct"], row["ocr"]["candidate"]["correct"]) for row in text_rows]
    return {
        "cases": len(pairs),
        "reference_correct": sum(ref for ref, _ in pairs),
        "candidate_correct": sum(candidate for _, candidate in pairs),
        "correct_to_wrong": pairs.count((True, False)),
        "wrong_to_correct": pairs.count((False, True)),
    }


def percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values):
    """Bootstrap the mean over prompts. Each prompt keeps its reference and candidate together."""
    # A fresh generator gives metrics with the same case count the same prompt draws.
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(math.fsum(rng.choices(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP_DRAWS))
    ordered = sorted(values)
    return {
        "n": len(values), "mean": math.fsum(values) / len(values),
        "lb95": percentile(means, 0.025), "ub95": percentile(means, 0.975),
        "min": ordered[0], "p05": percentile(ordered, 0.05),
        "p95": percentile(ordered, 0.95), "max": ordered[-1],
    }


def aggregate(rows):
    result = {}
    for name, _, _ in METRICS:
        values = []
        for row in rows:
            value = row["metrics"].get(name)
            if name.endswith("psnr_db"):
                value = PSNR_CAP_DB if value is None else min(value, PSNR_CAP_DB)
            if value is not None:
                values.append(value)
        result[name] = summarize(values) if values else None
    return result


def badness(row):
    metrics = row["metrics"]
    primary = metrics["lpips"] if metrics["lpips"] is not None else 1 - metrics["ms_ssim"]
    return -primary, metrics["ssim"], row["id"]


def show(value, digits, missing="n/a"):
    return missing if value is None else f"{value:.{digits}f}"


def metric_text(metrics, name, digits):
    return show(metrics.get(name), digits, "identical" if name.endswith("psnr_db") else "n/a")


def seconds_text(row):
    return tuple(show(row[f"{side}_seconds"], 2) for side in ("reference", "candidate"))


def markdown(receipt):
    used = [column for column in METRICS if receipt["aggregate"][column[0]] is not None]
    lines = [
        f"# Image quality: {receipt['candidate']}", "",
        f"{len(receipt['cases'])} prompts. The 95% interval of the mean uses {BOOTSTRAP_DRAWS} bootstrap draws "
        f"over prompts. PSNR aggregates cap at {PSNR_CAP_DB:g} dB. LPIPS: {receipt['lpips_status']}.", "",
        "| Metric | n | Mean | LB95 | UB95 | Min | P05 | P95 | Max |",
        "| --- " + "| ---: " * 8 + "|",
    ]
    for name, title, digits in used:
        stats = receipt["aggregate"][name]
        cells = " | ".join(show(stats[key], digits)
                           for key in ("mean", "lb95", "ub95", "min", "p05", "p95", "max"))
        lines.append(f"| {title} | {stats['n']} | {cells} |")
    if receipt["ocr"]:
        ocr = receipt["ocr"]
        lines += ["", f"OCR: reference correct {ocr['reference_correct']}/{ocr['cases']}, candidate correct "
                  f"{ocr['candidate_correct']}/{ocr['cases']}, correct to wrong {ocr['correct_to_wrong']}, "
                  f"wrong to correct {ocr['wrong_to_correct']}."]
    lines += ["", f"Cases, worst first by {receipt['sort_key']}:", "",
              "| Case | Category | Reference s | Candidate s | " + " | ".join(title for _, title, _ in used) + " |",
              "| --- | --- | ---: | ---: " + "| ---: " * len(used) + "|"]
    for row in receipt["cases"]:
        cells = [row["id"], row["category"], *seconds_text(row),
                 *(metric_text(row["metrics"], name, digits) for name, _, digits in used)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def comparison_sheet(receipt, reference_dir, candidate_dir, panel_size):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    gap, line = 12, 22
    font = ImageFont.load_default(size=16)
    width = 3 * panel_size + 4 * gap
    strips = []
    for rank, row in enumerate(receipt["cases"], 1):
        metrics = row["metrics"]
        ref, candidate = (read_rgb(directory / f"{row['id']}.png") for directory in (reference_dir, candidate_dir))
        difference = np.clip(np.abs(candidate - ref) * DIFFERENCE_GAIN, 0, 1)
        panels = []
        for image in (ref, candidate, difference):
            panel = Image.fromarray(np.rint(image * 255).astype(np.uint8))
            panel.thumbnail((panel_size, panel_size), Image.Resampling.BOX)
            panels.append(panel)
        text = {name: metric_text(metrics, name, digits) for name, _, digits in METRICS}
        ref_seconds, candidate_seconds = seconds_text(row)
        captions = [
            f"#{rank}  {row['id']}  [{row['category']}]",
            f"PSNR {text['psnr_db']}   SSIM {text['ssim']}   LPIPS {text['lpips']}   dE00 {text['delta_e00']}   "
            f"sharpness {text['sharpness_ratio']}   grid16 {text['grid16_ratio']}",
        ]
        if "ocr" in row:
            captions.append(f"OCR accuracy: reference {text['reference_ocr_accuracy']}   "
                            f"candidate {text['candidate_ocr_accuracy']}")
        titles = (f"Reference  {ref_seconds} s", f"{receipt['candidate']}  {candidate_seconds} s",
                  f"Difference x{DIFFERENCE_GAIN}")
        top = gap + line * (len(captions) + 1)
        strip = Image.new("RGB", (width, top + panels[0].height + gap), "white")
        draw = ImageDraw.Draw(strip)
        for index, caption in enumerate(captions):
            draw.text((gap, gap + index * line), caption, fill="black", font=font)
        for index, (panel, title) in enumerate(zip(panels, titles)):
            x = gap + index * (panel_size + gap)
            while draw.textlength(title, font=font) > panel_size:
                title = title[:-4] + "..."
            draw.text((x, top - line), title, fill="black", font=font)
            strip.paste(panel, (x, top))
        strips.append(strip)
    sheet = Image.new("RGB", (width, sum(strip.height for strip in strips)), "white")
    y = 0
    for strip in strips:
        sheet.paste(strip, (0, y))
        y += strip.height
    return sheet


def evaluate(args, recognize=recognize_text):
    cases = load_manifest(args.manifest)
    directories = {"reference": args.reference_dir, "candidate": args.candidate_dir}
    missing = [str(path) for case in cases for directory in directories.values()
               if not (path := directory / f"{case['id']}.png").is_file()]
    if missing:
        raise ValueError("Missing images: " + ", ".join(missing))
    lpips_score = load_lpips() if args.require_lpips else None
    rows = []
    for case in cases:
        paths = {side: directory / f"{case['id']}.png" for side, directory in directories.items()}
        seconds = {side: generation_seconds(directory, case) for side, directory in directories.items()}
        try:
            metrics = image_metrics(*(read_rgb(path) for path in paths.values()), lpips_score)
        except ValueError as error:
            raise ValueError(f"Case {case['id']}: {error}") from error
        metrics["speedup"] = seconds["reference"] / seconds["candidate"] if all(seconds.values()) else None
        rows.append({
            "id": case["id"], "category": case["category"], "seed": case["seed"],
            "expected_text": case["expected_text"],
            **{f"{side}_sha256": sha256_file(path) for side, path in paths.items()},
            **{f"{side}_seconds": value for side, value in seconds.items()},
            "metrics": metrics,
        })
    ocr = add_ocr(rows, args.reference_dir, args.candidate_dir, recognize) if args.enable_ocr else None
    rows.sort(key=badness)
    return {
        "schema_version": SCHEMA_VERSION, "candidate": args.candidate_name,
        "manifest_sha256": sha256_file(args.manifest),
        "lpips_status": "computed with AlexNet" if lpips_score else "not requested",
        "sort_key": "LPIPS" if lpips_score else "MS-SSIM",
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "prompt",
                      "interval": "two-sided 95% percentile"},
        "psnr_cap_db": PSNR_CAP_DB,
        "aggregate": aggregate(rows), "ocr": ocr, "cases": rows,
    }


def candidate_name(value):
    if not CANDIDATE_NAME.fullmatch(value):
        raise argparse.ArgumentTypeError("Use ASCII letters, digits, spaces and . _ + -")
    return value


def panel_pixels(value):
    size = int(value)
    if not 256 <= size <= 2048:
        raise argparse.ArgumentTypeError("Use 256 to 2048 pixels")
    return size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-name", type=candidate_name, required=True, help="Label for the report")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--require-lpips", action="store_true",
                        help="Compute LPIPS-Alex and fail if its packages or local weights are missing")
    parser.add_argument("--enable-ocr", action="store_true",
                        help="Read cases with expected_text through the macOS Vision framework")
    parser.add_argument("--panel-size", type=panel_pixels, default=512,
                        help="Longest side of each image in comparison.png (default: 512)")
    args = parser.parse_args(argv)
    if args.output_dir.resolve() in (args.reference_dir.resolve(), args.candidate_dir.resolve()):
        parser.error("--output-dir must differ from both image directories")
    receipt = evaluate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sheet = comparison_sheet(receipt, args.reference_dir, args.candidate_dir, args.panel_size)
    sheet.save(args.output_dir / "comparison.png")
    (args.output_dir / "summary.md").write_text(markdown(receipt), encoding="utf-8")
    (args.output_dir / "receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output_dir / "receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
