#!/usr/bin/env python3
"""Submit one public MOSS reference fixture to an idle ComfyUI server."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import time
from urllib.request import Request, urlopen


def api(port, path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    request = Request(f"http://127.0.0.1:{port}{path}", body,
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def image_receipt(path, width, height):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        if image.size != (width, height):
            raise ValueError("Image dimensions differ from the fixture")
    r, g, b = rgb.transpose(2, 0, 1)
    left_red = (r >= 1.35 * np.maximum(g, b)) & (r >= 60)
    right_blue = (b >= 1.35 * np.maximum(r, g)) & (b >= 60)
    report = {"dimensions": [width, height], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "pixel_stddev": float(rgb.std()), "layout_pass": False}
    if left_red.any() and right_blue.any():
        red_fraction = float(left_red.mean())
        blue_fraction = float(right_blue.mean())
        red_center = float(np.nonzero(left_red)[1].mean() / width)
        blue_center = float(np.nonzero(right_blue)[1].mean() / width)
        report.update(red_fraction=red_fraction, blue_fraction=blue_fraction,
                      red_x_fraction=red_center, blue_x_fraction=blue_center,
                      layout_pass=red_fraction > 0.01 and blue_fraction > 0.01
                      and red_center < 0.5 < blue_center)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--resume", action="store_true", help="Wait for the previously submitted prompt")
    parser.add_argument("--comfy-output", type=Path,
                        default=Path.home() / "Source/ComfyUI/output")
    args = parser.parse_args()
    meta = json.loads((args.fixture / "fixture.json").read_text())
    graph = (args.fixture / "comfy-workflow.json").read_bytes()
    if hashlib.sha256(graph).hexdigest() != meta["workflow_sha256"]:
        raise ValueError("Workflow fingerprint differs from the fixture")
    result_path = args.fixture / "reference.json"
    if args.resume:
        prior = json.loads(result_path.read_text())
        if prior["status"] != "running" or prior["workflow_sha256"] != meta["workflow_sha256"]:
            raise ValueError("No matching reference request to resume")
        prompt_id = prior["prompt_id"]
        started = prior["started_monotonic"]
    else:
        if result_path.exists():
            raise ValueError("Reference receipt already exists")
        queue = api(args.port, "/queue")
        if queue["queue_pending"] or queue["queue_running"]:
            raise ValueError("ComfyUI queue is in use")
        prompt_id = api(args.port, "/prompt", {"prompt": json.loads(graph)})["prompt_id"]
        started = time.monotonic()
        result_path.write_text(json.dumps({"status": "running", "prompt_id": prompt_id,
                                          "workflow_sha256": meta["workflow_sha256"],
                                          "started_monotonic": started}) + "\n")
    while True:
        row = api(args.port, f"/history/{prompt_id}").get(prompt_id)
        if row and (row["status"].get("completed") or row["status"].get("status_str") == "error"):
            break
        time.sleep(2)
    report = {"prompt_id": prompt_id, "status": row["status"]["status_str"],
              "wall_seconds": time.monotonic() - started, "workflow_sha256": meta["workflow_sha256"]}
    if report["status"] == "success":
        output = row["outputs"]["18"]["images"][0]
        root = args.comfy_output.resolve()
        source = (root / output["subfolder"] / output["filename"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError("ComfyUI output is outside the configured directory")
        artifact = args.fixture / "comfy-reference.png"
        copyfile(source, artifact)
        report.update(image_receipt(artifact, meta["width"], meta["height"]), output=artifact.name)
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(result_path)
    return 0 if report["status"] == "success" and report["layout_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
