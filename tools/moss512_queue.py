#!/usr/bin/env python3
"""Qualify the normal native MOSS image queue against warm ComfyUI."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from moss512_compare import (
    FULL_STEPS, Memory, SEEDS, api, digest, git_head, image_metrics,
    launch_state, native_args, queue_idle, read, weight_paths, write,
)

REQUIRED_CACHED = {"1", "2", "3", "4", "5"}
EXECUTED = {"16", "17", "18"}


def queue_command(binary, fixture, seeds, out):
    file = out / "queue.json"
    images = [out / f"native-{i}.png" for i in range(len(seeds))]
    write(file, [{"output": str(path), "seed": seed, "noise": fixture["noise"][str(seed)]["path"]}
                 for path, seed in zip(images, seeds, strict=True)])
    argv = native_args(binary, fixture, seeds[0], FULL_STEPS, images[0])
    for key in ("--output", "--seed", "--noise"):
        at = argv.index(key)
        del argv[at:at+2]
    return [*argv, "--queue", str(file)], images


def native_group(binary, fixture, seeds, out):
    out.mkdir()
    argv, paths = queue_command(binary, fixture, seeds, out)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VESPERFORGE_")}
    env["VESPERFORGE_MOSS_TIMING"] = "1"
    log_path = out / "native.log"
    status_path = out / "native-cli.json"
    with log_path.open("w") as log, status_path.open("w") as status:
        start = time.monotonic()
        child = subprocess.Popen(argv, stdout=status, stderr=log, env=env)
        mem = Memory(child.pid)
        first_output_seen = None
        try:
            while child.poll() is None:
                if first_output_seen is None and paths[0].is_file():
                    first_output_seen = time.monotonic() - mem.started
                mem.sample()
                if time.monotonic() - start > 600:
                    raise TimeoutError("Native MOSS queue exceeded 600 seconds")
                time.sleep(0.1)
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
    if child.returncode:
        raise RuntimeError(f"Native queue exited with status {child.returncode}")
    elapsed = time.monotonic() - start
    rendered = read(status_path)
    assert rendered["mode"] == "serial_model_reuse" and rendered["batch_size"] == 1
    assert len(rendered["images"]) == len(seeds) and rendered["steps"] == FULL_STEPS
    assert [x["seed"] for x in rendered["images"]] == seeds
    assert all(path.is_file() for path in paths)
    log = log_path.read_text()
    assert re.findall(r"^moss_model_load (\w+)$", log, re.M) == ["text_encoder", "dit", "vae"]
    counts = re.findall(r"^moss_situ_counts fp32_inputs=(\d+) bf16_inputs=(\d+) compiled_gpu_outputs=(\d+)$", log, re.M)
    assert counts == [(str(84 * FULL_STEPS), "0", str(84 * FULL_STEPS))] * len(seeds)
    durations = [item["seconds"] for item in rendered["images"]]
    assert all(seconds > 0 for seconds in durations)
    assert first_output_seen is not None
    warm_footprint = [size for offset, size in mem.samples if offset >= first_output_seen]
    assert warm_footprint
    return {
        "mode": rendered["mode"], "tensor_batch_size": 1, "queued_images": len(seeds)-1,
        "warmup_image_seconds": durations[0], "warm_image_seconds": durations[1:],
        "warm_group_wall_seconds": sum(durations[1:]), "whole_cli_wall_seconds": elapsed,
        "load_counts": {"text_encoder": 1, "dit": 1, "vae": 1},
        "warm_footprint_start_seconds": first_output_seen,
        "warm_footprint_initial_bytes": warm_footprint[0],
        "warm_footprint_peak_sampled_bytes": max(warm_footprint),
        "warm_footprint_samples": len(warm_footprint), **mem.report(),
    }, paths


def graph_for(fixture, seed, batch, salt):
    graph = read(fixture / f"comfy-{seed}.json")
    graph["6"]["inputs"]["batch_size"] = batch
    # Multiply an exactly zero latent by a positive value to miss the sample
    # cache. The loaders, text graph, seed, schedule and noise stay identical.
    graph["19"] = {"class_type": "LatentMultiply", "inputs": {"samples": ["6", 0], "multiplier": salt}}
    graph["16"]["inputs"]["latent_image"] = ["19", 0]
    graph["18"]["inputs"]["filename_prefix"] = "vesperforge_validation/moss512_warm"
    return graph


def comfy_group(port, pid, fixture, seeds, batch, out, sequence, require_residency):
    out.mkdir()
    queue_idle(port)
    if launch_state() != pid:
        raise RuntimeError("ComfyUI restarted")
    mem = Memory(pid)
    mem.sample()
    start = time.monotonic()
    requests = {}
    for index, seed in enumerate(seeds):
        salt = next(sequence)
        graph = graph_for(fixture, seed, batch, salt)
        submitted = time.time() * 1000
        prompt_id = api(port, "/prompt", {"prompt": graph})["prompt_id"]
        requests[prompt_id] = (index, submitted)
    completed = {}
    wait_until = 0.0
    while len(completed) < len(requests):
        mem.sample()
        clock = time.monotonic()
        if clock - start >= 600:
            raise TimeoutError("Comfy MOSS queue exceeded 600 seconds. Confirm its queue is idle.")
        if clock >= wait_until:
            for prompt_id in requests.keys() - completed.keys():
                row = api(port, f"/history/{prompt_id}").get(prompt_id)
                if row:
                    if row["status"]["status_str"] != "success":
                        raise RuntimeError("ComfyUI MOSS queue failed")
                    completed[prompt_id] = row
            wait_until = clock + 0.4
        if len(completed) < len(requests):
            time.sleep(0.10)
    wall = time.monotonic() - start
    mem.sample()
    results, pngs = [], []
    for prompt_id, (index, submitted) in requests.items():
        row = completed[prompt_id]
        status = dict(row["status"]["messages"])
        start_ms = status["execution_start"]["timestamp"]
        stop_ms = status["execution_success"]["timestamp"]
        cached = set(status.get("execution_cached", {}).get("nodes", []))
        if cached & EXECUTED or (require_residency and not REQUIRED_CACHED <= cached):
            raise RuntimeError("ComfyUI did not reuse conditioning/model nodes or it cached the render")
        images = row["outputs"]["18"]["images"]
        assert len(images) == batch and stop_ms > start_ms
        results.append({"server_execution_seconds": (stop_ms-start_ms) / 1000,
                        "queue_wait_seconds": max(0, (start_ms-submitted) / 1000),
                        "cached_graph_nodes": sorted(cached)})
        for image_index, image in enumerate(images):
            image_path = out / f"comfy-{index}-{image_index}.png"
            with urlopen(f"http://127.0.0.1:{port}/view?" + urlencode(image), timeout=15) as reply:
                image_path.write_bytes(reply.read())
            pngs.append(image_path)
    queue_idle(port)
    return {"mode": "serial_queue" if batch == 1 else "tensor_batch",
            "tensor_batch_size": batch, "queued_requests": len(seeds), "images": len(pngs),
            "group_wall_seconds": wall, "images_per_minute": len(pngs) * 60 / wall,
            "requests": results, **mem.report()}, pngs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--cold", type=Path, required=True)
    parser.add_argument("--cold-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "two", "four", "tensor"), required=True)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--comfy", type=Path, default=Path.home()/"Source/ComfyUI")
    args = parser.parse_args()
    os.umask(0o077)
    args.fixture = args.fixture.resolve()
    args.output = args.output.resolve()
    fixture = read(args.fixture / "fixture.json")
    assert digest(args.binary) == args.sha256 and git_head(args.comfy) == fixture["source_revision"]
    assert digest(args.cold / "report.json") == args.cold_sha256
    for seed in SEEDS:
        assert digest(args.fixture / f"comfy-{seed}.json") == fixture["graphs"][str(seed)]
        assert digest(Path(fixture["noise"][str(seed)]["path"])) == fixture["noise"][str(seed)]["sha256"]
    _, weights = weight_paths(read(args.fixture / f"comfy-{SEEDS[0]}.json"), args.comfy)
    assert weights == fixture["weights"]
    args.output.mkdir(mode=0o700)
    report_path = args.output / "report.json"
    report = {"status": "running", "mode": args.mode, "binary_sha256": args.sha256,
              "cold_report_sha256": args.cold_sha256, "rows": {}, "quality": {}}
    write(report_path, report)
    try:
        if args.mode == "prepare":
            for size in (3, 5):
                out = args.output / str(size)
                out.mkdir()
                seeds = [SEEDS[i % len(SEEDS)] for i in range(size)]
                argv, _ = queue_command(args.binary, fixture, seeds, out)
                dry = json.loads(subprocess.check_output([*argv, "--dry-run"]))
                assert dry["queue_images"] == size and len(dry["sigmas"]) == FULL_STEPS + 1
                single = native_args(args.binary, fixture, SEEDS[0], FULL_STEPS, out/"single.png")
                single_dry = json.loads(subprocess.check_output([*single, "--dry-run"]))
                assert {k: v for k, v in dry.items() if k != "queue_images"} == single_dry
                duplicate = out/"duplicate.json"
                images = read(out/"queue.json")
                images[1]["output"] = images[0]["output"]
                write(duplicate, images)
                failed = subprocess.run([*argv[:-1], str(duplicate), "--dry-run"], capture_output=True)
                assert failed.returncode != 0 and b"distinct queue output" in failed.stderr
                report["rows"][str(size)] = {"queue_dry_run": True, "single_contract_exact": True,
                                             "duplicate_output_rejected": True}
        else:
            pid = launch_state()
            queue_idle(args.port)
            salt = (time.time_ns() % 900_000) / 100_000 + 0.1
            sequence = (salt + index / 1_000_000 for index in range(20))

            def run_comfy(seeds, batch, label, warm_required=True):
                row, files = comfy_group(args.port, pid, args.fixture, seeds, batch,
                                         args.output/label, sequence, warm_required)
                report["rows"][label] = row
                write(report_path, report)
                return files

            if args.mode == "tensor":
                run_comfy([SEEDS[0]], 1, "comfy_warmup", False)
                for batch in (2, 4):
                    files = run_comfy([SEEDS[0]], batch, f"comfy_tensor_{batch}")
                    report["quality"][f"tensor_{batch}_first_vs_serial"] = image_metrics(
                        args.cold/f"comfy-{SEEDS[0]}.png", files[0])
                report["tensor_noise_note"] = "One Comfy seed initializes the complete tensor. Queue seed parity applies only to the serial path."
            else:
                count = 2 if args.mode == "two" else 4
                seeds = [SEEDS[i % len(SEEDS)] for i in range(count)]

                def do_comfy():
                    run_comfy([SEEDS[0]], 1, "comfy_warmup", False)
                    return run_comfy(seeds, 1, "comfy_queue")

                def do_native():
                    row, files = native_group(args.binary, fixture, [SEEDS[0], *seeds], args.output/"native_queue")
                    report["rows"]["native_queue"] = row
                    write(report_path, report)
                    return files[1:]

                if count == 2:
                    native = do_native()
                    comfy = do_comfy()
                else:
                    comfy = do_comfy()
                    native = do_native()
                for index, (seed, n, c) in enumerate(zip(seeds, native, comfy, strict=True)):
                    same_native = image_metrics(args.cold/f"native-{seed}.png", n)
                    same_comfy = image_metrics(args.cold/f"comfy-{seed}.png", c)
                    report["quality"][str(index)] = {
                        "native_pixels_exact_vs_cold": same_native["pixel_identical"],
                        "native_png_exact_vs_cold": same_native["reference_image"]["sha256"] == same_native["candidate_image"]["sha256"],
                        "comfy_pixels_exact_vs_baseline": same_comfy["pixel_identical"],
                        "warm_native_vs_comfy": image_metrics(c, n),
                    }
                report["native_queue_admitted"] = all(
                    row["native_pixels_exact_vs_cold"] and row["native_png_exact_vs_cold"]
                    for row in report["quality"].values())
                if not report["native_queue_admitted"]:
                    raise RuntimeError("The native queue differs from the installed same-seed single-image control")
                n = report["rows"]["native_queue"]
                c = report["rows"]["comfy_queue"]
                report["summary"] = {
                    "native_median_seconds_per_warm_image": median(n["warm_image_seconds"]),
                    "comfy_median_server_seconds_per_warm_image": median(
                        r["server_execution_seconds"] for r in c["requests"]),
                    "native_warm_images_per_minute": count * 60 / n["warm_group_wall_seconds"],
                    "comfy_warm_images_per_minute": c["images_per_minute"],
                }
            assert launch_state() == pid
            queue_idle(args.port)
        report["status"] = "complete"
    except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        report.update(status="failed", error_type=type(error).__name__)
        if isinstance(error, RuntimeError):
            report["error"] = str(error)
        raise
    finally:
        write(report_path, report)
    print(f"MOSS queue {args.mode} complete")


if __name__ == "__main__":
    main()
