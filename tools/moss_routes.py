#!/usr/bin/env python3
"""MOSS route, operator and queue gates on frozen 512px noise through the normal CLI."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time

import numpy as np
from safetensors import safe_open

from moss512_compare import Memory, SEEDS, digest, image_metrics, native_args, read, write
from moss512_queue import queue_command

FLAGS = {"precast_f32": "VESPERFORGE_MOSS_PRECAST_FP32"}
WEIGHT_COUNTS = re.compile(r"^moss_fp32_weights count=(\d+) source_bytes=(\d+) resident_bytes=(\d+)$", re.M)
ROUTE_COUNTS = re.compile(
    r"^moss_route_counts shared_steps=(\d+) shared_blocks=(\d+) isolated_attentions=(\d+) "
    r"block_syncs=(\d+) async_evals=(\d+) flow_syncs=(\d+)$", re.M)
SITU_COUNTS = re.compile(
    r"^moss_situ_counts fp32_inputs=(\d+) bf16_inputs=(\d+) compiled_gpu_outputs=(\d+)$", re.M)


def environment(arm):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VESPERFORGE_")}
    env["VESPERFORGE_MOSS_TIMING"] = "1"
    env["VESPERFORGE_MOSS_PAIRED_CFG"] = "1"
    env["VESPERFORGE_MOSS_PRECAST_FP32"] = "1" if arm == "precast_f32" else "0"
    if arm in FLAGS:
        env[FLAGS[arm]] = "1"
    return env


def raw_trace(log):
    phases = {}
    for phase, seconds in re.findall(r"^moss_timing (\w+) ([0-9.]+)$", log, re.M):
        phases.setdefault(phase, []).append(float(seconds))
    return {"phases_seconds": phases, "route_counts": ROUTE_COUNTS.findall(log),
            "situ_counts": SITU_COUNTS.findall(log), "fp32_weight_counts": WEIGHT_COUNTS.findall(log)}


def rejection_checks(quality_ok, speedup, peak_bytes):
    reasons = []
    if not quality_ok:
        reasons.append("same-seed output missed the parity or quality gate")
    if speedup < .03:
        reasons.append("warm denoise step gain was below 3 percent")
    if peak_bytes > 30.63*2**30:
        reasons.append("warm or whole-process sampled footprint exceeded the 30.63 GiB Comfy warm reference")
    return reasons


def validate_routes(log, arm, steps, images, skip=False):
    seq = 84 - int(skip)
    expected = (1, 42-int(skip), seq, 42, 0, 0)
    route = [tuple(map(int, x)) for x in ROUTE_COUNTS.findall(log)]
    assert route == [tuple(n*steps for n in expected)] * images, (arm, route)
    expected_situ = (42, 0, 42)
    casts = [tuple(map(int, row)) for row in WEIGHT_COUNTS.findall(log)]
    assert casts == ([(168, 9512681472, 19025362944)] if arm=="precast_f32" else []), (arm, casts)
    situ = [tuple(map(int, x)) for x in SITU_COUNTS.findall(log)]
    assert situ == [tuple(n*steps for n in expected_situ)] * images, (arm, situ)
    return {"counts_per_image": dict(zip(
                ("shared_steps", "shared_blocks", "isolated_attentions", "block_syncs", "async_evals", "flow_syncs"),
                route[0], strict=True)),
            "situ_per_image": dict(zip(("fp32", "bf16", "compiled"), situ[0], strict=True))}


def metrics(a, b):
    delta = a.astype(np.float64)-b
    return {"max_abs": float(np.abs(delta).max()),
            "relative_rms": float(np.linalg.norm(delta) / max(np.linalg.norm(a), 1e-30)),
            "bitwise": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))}


def dump_arrays(path):
    with safe_open(path, framework="pt", device="cpu") as tensors:
        values = {k: tensors.get_tensor(k).float().numpy() for k in ("noise", "flow_cond_0", "flow_uncond_0", "latent")}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("A route produced nonfinite tensors")
    return values


def single(args, fixture, arm, label, negative=None, skip=False):
    out = args.output/label
    out.mkdir()
    argv = native_args(args.binary, fixture, SEEDS[0], 1, out/"image.png")
    argv.extend(("--precision", "exact"))
    if negative is not None:
        argv[argv.index("--negative")+1] = negative
    if skip:
        argv.extend(("--skip-uncond-layer", "22"))
    dump = out/"tensors.safetensors"
    started = time.monotonic()
    status = None
    try:
        with (out/"native.log").open("w") as log:
            status = subprocess.run([*argv, "--dump", str(dump)], stdout=subprocess.DEVNULL,
                                    stderr=log, env=environment(arm), timeout=180).returncode
    finally:
        log = (out/"native.log").read_text()
        write(out/"raw.json", {"arm": arm, "steps": 1, "skip_negative": skip,
                              "returncode": status, "wall_seconds": time.monotonic()-started,
                              **raw_trace(log)})
    if status:
        raise RuntimeError(f"{arm} exited with status {status}")
    validated = validate_routes(log, arm, 1, 1, skip)
    return validated, dump_arrays(dump)


def operator(args, fixture, report):
    cases = {}
    for skip in (False, True):
        suffix = "-skip" if skip else ""
        baseline, original = single(args, fixture, "control", "control"+suffix, skip=skip)
        report["rows"]["control"+suffix] = baseline
        row, output = single(args, fixture, "precast_f32", "precast_f32"+suffix, skip=skip)
        diffs = {key:metrics(original[key], output[key]) for key in original}
        cases["skip22" if skip else "full_cfg"] = diffs
        write(args.output/"raw-tensor-differences.json", cases)
        exact = all(r["bitwise"] for r in diffs.values())
        report["rows"]["precast_f32"+suffix] = {**row, "tensor_comparison": diffs, "qualifies": exact,
                                               "status": "pass" if exact else "gate_failed",
                                               "reasons": [] if exact else ["FP32 snapshot changed paired tensors"]}
    report["rows"]["precast_f32"]["qualifies"] &= report["rows"]["precast_f32-skip"]["qualifies"]


def queue(args, fixture, arm, label, steps):
    out = args.output/label
    out.mkdir()
    seeds = [SEEDS[0], *SEEDS]
    argv, paths = queue_command(args.binary, fixture, seeds, out)
    argv.extend(("--precision", "exact"))
    argv[argv.index("--steps")+1] = str(steps)
    with (out/"native.log").open("w") as log, (out/"cli.json").open("w") as result:
        start = time.monotonic()
        child = subprocess.Popen(argv, stdout=result, stderr=log, env=environment(arm))
        memory = Memory(child.pid)
        warm_at = None
        try:
            while child.poll() is None:
                if warm_at is None and paths[0].is_file():
                    warm_at = time.monotonic() - memory.started
                memory.sample()
                if time.monotonic()-start > 600:
                    raise TimeoutError("MOSS stage exceeded 600 seconds")
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
    log = (out/"native.log").read_text()
    traces = raw_trace(log)
    samples = [{"elapsed_seconds": elapsed, "physical_footprint_bytes": size} for elapsed,size in memory.samples]
    raw_wall = time.monotonic()-start
    warm_sizes = [size for elapsed,size in memory.samples if warm_at is not None and elapsed >= warm_at]
    raw = {"arm": arm, "steps_per_image": steps, "returncode": child.returncode,
           "wall_seconds": raw_wall, "footprint_samples": samples, "warm_footprint_start_seconds": warm_at,
           "physical_peak_bytes": max((size for _,size in memory.samples), default=None),
           "warm_physical_peak_bytes": max(warm_sizes, default=None), **traces}
    write(out/"raw.json", raw)
    if child.returncode:
        raise RuntimeError(f"{arm} exited with status {child.returncode}")
    rendered = read(out/"cli.json")
    write(out/"raw.json", {**raw, "cli_per_image_seconds": [r.get("seconds") for r in rendered.get("images", [])],
                          "cli_wall_seconds": rendered.get("seconds")})
    assert rendered["mode"] == "serial_model_reuse" and rendered["batch_size"] == 1
    assert len(rendered["images"]) == 3 and warm_at is not None
    assert re.findall(r"^moss_model_load (\w+)$", log, re.M) == ["text_encoder", "dit", "vae"]
    route = validate_routes(log, arm, steps, 3)
    stages = traces["phases_seconds"]
    assert len(stages["denoise_step"]) == steps*len(seeds)
    warm_steps = [stages["denoise_step"][steps+1:steps*2], stages["denoise_step"][steps*2+1:]]
    image_seconds = [r["seconds"] for r in rendered["images"]][1:]
    warm_footprint = [size for offset,size in memory.samples if offset >= warm_at]
    assert warm_footprint
    return {**memory.report(), **route, "wall_seconds": raw_wall,
            "warm_footprint_peak_sampled_bytes": max(warm_footprint),
            "warm_image_seconds": image_seconds, "warm_image_median_seconds": median(image_seconds),
            "warm_step_median_seconds": median(v for group in warm_steps for v in group),
            "per_stage_seconds": stages}, paths[1:]


def quality(control, candidate, arm):
    png = image_metrics(control, candidate)
    psnr = png["psnr_db"]
    exact = png["reference_image"]["sha256"] == png["candidate_image"]["sha256"]
    return {"psnr_db": psnr, "mae": png["mean_absolute_error"], "png_exact": exact,
            "pixel_exact": png["pixel_identical"],
            "layout_both": all(png[k]["layout_pass"] for k in ("reference_image", "candidate_image")),
            "qualifies": exact}


def timed(args, fixture, report):
    operator_path = args.root/"operator/report.json"
    prior = read(operator_path)
    assert prior["status"] == "complete" and prior["binary_sha256"] == args.sha256
    available = [arm for arm in FLAGS if prior["rows"][arm]["qualifies"]]
    if args.mode == "screen":
        order = ["control", *available, "control"]
        steps = 8
    else:
        screen = read(args.root/"screen/report.json")
        assert screen["status"] == "complete" and screen["binary_sha256"] == args.sha256
        assert args.arm in available and screen["decision"][args.arm]["qualifies"]
        order = ["control", args.arm, args.arm, "control"]
        steps = 50
    outputs = {}
    for index, arm in enumerate(order):
        label = f"{index}-{arm}"
        row, paths = queue(args, fixture, arm, label, steps)
        report["rows"][label] = row
        outputs[label] = paths
        write(args.output/"report.json", report)
    baseline = {k:v for k,v in report["rows"].items() if k.endswith("control")}
    reference = outputs[next(iter(baseline))]
    assert all(digest(a) == digest(b) for paths in (outputs[k] for k in baseline)
               for a,b in zip(reference, paths, strict=True))
    if steps == 50:
        prior_full = read(args.paired_reference/"report.json")
        assert prior_full["decision"]["paired"]["qualifies"], "The historical paired reference must pass quality"
        for i,path in enumerate(reference,1):
            assert digest(path) == digest(args.paired_reference/f"1-paired/native-{i}.png"), (
                "The fresh paired control differs from the approved paired-only PNG")
        report["quality_vs_sequential_for_paired"] = [
            image_metrics(args.cold/f"native-{seed}.png", path)["psnr_db"]
            for path,seed in zip(reference,SEEDS,strict=True)]
        report["quality_vs_comfy_for_paired"] = [
            image_metrics(args.cold/f"comfy-{seed}.png", path)["psnr_db"]
            for path,seed in zip(reference,SEEDS,strict=True)]
    def measure(rows, field):
        return median(row[field] for row in rows.values())
    report["decision"] = {}
    for arm in dict.fromkeys(order[1:-1]):
        rows = {k:v for k,v in report["rows"].items() if k.endswith(arm)}
        outcomes = [quality(base, tested, arm) for k in rows
                    for base,tested in zip(reference, outputs[k], strict=True)]
        speedup = measure(baseline, "warm_step_median_seconds") / measure(rows, "warm_step_median_seconds") - 1
        wall = measure(rows, "warm_image_median_seconds")
        peak = measure(rows, "warm_footprint_peak_sampled_bytes") / measure(baseline, "warm_footprint_peak_sampled_bytes") - 1
        qualifies = all(row["qualifies"] and (steps != 50 or row["layout_both"]) for row in outcomes)
        physical_peak = max(row["footprint_peak_sampled_bytes"] for row in rows.values())
        reasons = rejection_checks(qualifies, speedup, physical_peak)
        report["decision"][arm] = {"quality": outcomes, "warm_step_gain": speedup, "warm_image_seconds": wall,
                                   "control_warm_image_seconds": measure(baseline, "warm_image_median_seconds"),
                                   "warm_physical_peak_delta": peak, "whole_process_peak_bytes": physical_peak,
                                   "target_below_18_5s": steps==50 and wall<18.5,
                                   "status": "pass" if not reasons else "gate_failed",
                                   "reasons": reasons, "qualifies": not reasons}
    write(args.output/"raw-summary.json", {"mode": args.mode, "rows": report["rows"],
                                         "candidate_measurements": report["decision"]})
    if report["decision"] and not any(r["qualifies"] for r in report["decision"].values()):
        report["status"] = "gate_failed"
        report["reasons"] = sorted({reason for r in report["decision"].values() for reason in r["reasons"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cold", required=True, type=Path)
    parser.add_argument("--paired-reference", required=True, type=Path)
    parser.add_argument("--mode", choices=("prepare", "operator", "screen", "full"), required=True)
    parser.add_argument("--arm", choices=tuple(FLAGS))
    args = parser.parse_args()
    os.umask(0o077)
    assert (args.mode == "full") == (args.arm in FLAGS)
    fixture = read(args.fixture/"fixture.json")
    if args.mode == "prepare":
        assert digest(args.binary) == args.sha256
        prior = read(args.paired_reference/"report.json")
        assert prior["status"] == "complete" and prior["decision"]["paired"]["qualifies"]
        for seed in SEEDS:
            entry = fixture["noise"][str(seed)]
            assert digest(Path(entry["path"])) == entry["sha256"]
    else:
        prepared = read(args.root/"prepare/report.json")
        assert prepared["status"] == "complete" and prepared["binary_sha256"] == args.sha256
    args.output = args.root/(args.mode if args.arm is None else f"{args.mode}-{args.arm}")
    args.output.mkdir(mode=0o700)
    report = {"status": "running", "mode": args.mode, "binary_sha256": args.sha256, "rows": {}}
    try:
        if args.mode == "prepare":
            for steps in (1, 8, 50):
                argv = native_args(args.binary, fixture, SEEDS[0], steps, args.output/"dry.png")
                case = json.loads(subprocess.check_output([*argv, "--dry-run"]))
                assert len(case["sigmas"]) == steps+1 and (case["width"], case["height"]) == (512, 512)
            argv, _ = queue_command(args.binary, fixture, [SEEDS[0], *SEEDS], args.output)
            case = json.loads(subprocess.check_output([*argv, "--dry-run"]))
            assert case["queue_images"] == 3
        elif args.mode == "operator":
            operator(args, fixture, report)
        else:
            timed(args, fixture, report)
        if report["status"] == "running":
            report["status"] = "complete"
    except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        is_gate = isinstance(error, AssertionError)
        report.update(status="gate_failed" if is_gate else "failed", error_type=type(error).__name__,
                      reasons=[str(error) or "A route, output or admission assertion failed"])
        raise
    finally:
        write(args.output/"report.json", report)


if __name__ == "__main__":
    main()
