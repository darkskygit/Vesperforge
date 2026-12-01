#!/usr/bin/env python3
"""Compare native and Comfy on a fixed public MOSS illustration fixture."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from moss512_compare import (
    FULL_STEPS, SEEDS, comfy, digest, git_head, image_metrics, launch_state,
    native, native_args, queue_idle, read, weight_paths, write,
)

PROMPT = (
    "One continuous watercolor illustration at a pottery market, waist-up. "
    "On the viewer's left, a woman with short black hair wears a red raincoat. "
    "On the viewer's right, a gray-haired man with glasses wears a navy jacket and a yellow scarf. "
    "They hold opposite sides of one large white ceramic bowl with a cobalt-blue rim over a wooden counter. "
    "Warm daylight, clear front view."
)
SEED = SEEDS[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--scene-fixture", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--comfy", type=Path, default=Path.home()/"Source/ComfyUI")
    parser.add_argument("--port", type=int, default=8188)
    args = parser.parse_args()
    os.umask(0o077)
    fixture = read(args.fixture/"fixture.json")
    template = args.fixture/f"comfy-{SEED}.json"
    assert git_head(args.comfy) == fixture["source_revision"]
    assert digest(args.binary) == args.sha256
    assert digest(template) == fixture["graphs"][str(SEED)]
    assert digest(Path(fixture["noise"][str(SEED)]["path"])) == fixture["noise"][str(SEED)]["sha256"]
    _, weights = weight_paths(read(template), args.comfy)
    assert weights == fixture["weights"]
    graph = read(template)
    graph["4"]["inputs"]["text"] = PROMPT
    graph["18"]["inputs"]["filename_prefix"] = "vesperforge_validation/moss512_pottery"
    fixture["prompt"] = PROMPT
    graph_path = args.scene_fixture/"comfy-workflow.json"
    prior = args.scene_fixture/"preflight.json"
    if args.mode == "prepare":
        args.scene_fixture.mkdir(mode=0o700)
        write(graph_path, graph)
        dry = native_args(args.binary, fixture, SEED, FULL_STEPS, args.scene_fixture/"dry-run.png")
        result = json.loads(subprocess.check_output([*dry, "--dry-run"]))
        assert result["width"] == result["height"] == 512 and result["seed"] == SEED
        # Verify the native input against the installed Comfy template without
        # loading Comfy model tensors or initializing its accelerator.
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(fixture["tokenizer"])
        template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        comfy_source = args.comfy/"comfy/text_encoders/moss_image.py"
        assert template.encode("unicode_escape").decode() in comfy_source.read_text()
        for raw, key in ((PROMPT, "positive_ids"), (fixture["negative"], "negative_ids")):
            expected = tok.encode(template.format(raw.strip()), add_special_tokens=False).ids
            assert result[key] == expected
        write(prior, {"status": "complete", "graph_sha256": digest(graph_path),
                      "noise_sha256": fixture["noise"][str(SEED)]["sha256"], "token_ids_exact": True,
                      "seed": SEED, "width": 512, "height": 512, "steps": FULL_STEPS,
                      "renderer_sha256": args.sha256})
    else:
        assert args.output is not None
        for size in ("two", "four"):
            r = read(args.comparison_root/f"moss512-reuse-{size}/report.json")
            if r["status"] != "complete" or not r["native_queue_admitted"]:
                raise RuntimeError("Complete and admit both warm native queues before this illustration check")
        assert digest(graph_path) == read(prior)["graph_sha256"] and graph == read(graph_path)
        pid = launch_state()
        queue_idle(args.port)
        args.output.mkdir(mode=0o700)
        report_path = args.output/"report.json"
        report = {"status": "running", "mode": "public_scene_quality", "seed": SEED, "steps": FULL_STEPS,
                  "binary_sha256": args.sha256, "noise_sha256": fixture["noise"][str(SEED)]["sha256"],
                  "graph_sha256": digest(graph_path), "rows": {}}
        write(report_path, report)
        try:
            report["rows"]["native"] = native(args.binary, fixture, SEED, FULL_STEPS, args.output/"native",
                                               False, False)
            write(report_path, report)
            report["rows"]["comfy"] = comfy(args.port, pid, graph, args.output/"comfy")
            metric = image_metrics(args.output/"comfy.png", args.output/"native.png")
            keys = ("width", "height", "psnr_db", "mean_absolute_error", "rmse", "pixel_identical")
            report["quality"] = {k: metric[k] for k in keys}
            report["status"] = "complete"
        except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            report.update(status="failed", error_type=type(error).__name__)
            if isinstance(error, RuntimeError):
                report["error"] = str(error)
            raise
        finally:
            write(report_path, report)
        print("MOSS public illustration comparison complete")


if __name__ == "__main__":
    main()
