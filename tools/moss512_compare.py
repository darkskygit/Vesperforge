#!/usr/bin/env python3
"""Run the matched 512px MOSS comparison under the shared GPU lease."""

import argparse
import ctypes
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import urlopen

from moss_compare import compare, shared_noise
from moss_reference import api, image_receipt

SIZE = 512
SEEDS = (42, 314159)
FULL_STEPS = 50
SCREEN_STEPS = 8
COMFY_LABEL = "local.comfyui.studio"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def git_head(root):
    return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()


def weight_paths(graph, comfy):
    import yaml

    model_config = yaml.safe_load((comfy / "extra_model_paths.yaml").read_bytes())["studio"]
    base = Path(model_config["base_path"])
    keys = {
        "transformer": ("1", "unet_name", "diffusion_models"),
        "text-encoder": ("2", "clip_name", "text_encoders"),
        "vae": ("3", "vae_name", "vae"),
    }
    weights = {}
    for option, (node, field, folder) in keys.items():
        path = base / model_config[folder] / graph[node]["inputs"][field]
        relative = comfy / "models" / folder / path.name
        if relative.exists() and not relative.samefile(path):
            raise ValueError(f"Comfy has a competing local file for {option}")
        stat = path.stat()
        weights[option] = {"path": str(path.resolve()), "device": stat.st_dev, "inode": stat.st_ino,
                           "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return base, weights


def native_args(binary, fixture, seed, steps, output):
    argv = [str(binary), "--prompt", fixture["prompt"], "--negative", fixture["negative"],
            "--width", str(SIZE), "--height", str(SIZE), "--steps", str(steps), "--cfg", "3",
            "--shift", "5", "--seed", str(seed), "--output", str(output)]
    for option, weight in fixture["weights"].items():
        argv.extend(("--" + option, weight["path"]))
    argv.extend(("--tokenizer", fixture["tokenizer"], "--noise", fixture["noise"][str(seed)]["path"]))
    return argv


def launch_state():
    target = f"gui/{os.getuid()}/{COMFY_LABEL}"
    state = subprocess.check_output(["launchctl", "print", target], text=True)
    pid = re.search(r"^\s*pid = ([1-9]\d*)\s*$", state, re.M)
    if not pid:
        raise RuntimeError("The ComfyUI service has no running process")
    return int(pid[1])


class RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (key, ctypes.c_uint64) for key in ("user", "system", "package_idle", "interrupt",
                                         "pageins", "wired", "rss", "footprint", "start", "exit")
    ]


def memory_api():
    fn = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Memory:
    def __init__(self, pid):
        self.pid = pid
        self.query = memory_api()
        self.samples = []
        self.started = time.monotonic()

    def sample(self):
        row = RUsage()
        if self.query(self.pid, 0, ctypes.byref(row)) == 0:
            self.samples.append((time.monotonic() - self.started, row.footprint))

    def report(self):
        if len(self.samples) < 2 or not max(x[1] for x in self.samples):
            raise RuntimeError("Process physical-footprint sampling failed")
        return {"footprint_initial_bytes": self.samples[0][1],
                "footprint_peak_sampled_bytes": max(x[1] for x in self.samples),
                "footprint_max_gap_seconds": max(b[0] - a[0] for a, b in zip(self.samples, self.samples[1:])),
                "footprint_elapsed_seconds": self.samples[-1][0],
                "footprint_samples": len(self.samples)}


def checked_graph(graph, seed, steps):
    assert graph["1"]["inputs"]["weight_dtype"] == "default"
    assert graph["2"]["inputs"]["type"] == "moss_image"
    assert graph["6"]["inputs"]["batch_size"] == 1
    sampling = graph["16"]["inputs"]
    assert (sampling["cfg"], sampling["sampler_name"], sampling["scheduler"], sampling["denoise"]) == (
        3, "euler", "sgm_uniform", 1)
    graph["6"]["inputs"].update(width=SIZE, height=SIZE)
    sampling.update(seed=seed, steps=steps)
    graph["18"]["inputs"]["filename_prefix"] = f"vesperforge_validation/moss512_{seed}"
    return graph


def prove_noise(path, seed):
    import torch
    from safetensors.torch import load_file

    generator = torch.Generator(device="cpu").manual_seed(seed)
    expected = torch.randn((1, 128, SIZE // 16, SIZE // 16), generator=generator,
                           device="cpu", dtype=torch.float32)
    actual = load_file(path, device="cpu")["noise"]
    if not torch.equal(actual, expected):
        raise RuntimeError("Exported shared noise differs from the Comfy CPU stream")


def prepare(args):
    import importlib.metadata

    if args.output.exists():
        raise ValueError("Choose a new fixture directory")
    args.output.mkdir(mode=0o700)
    workflow = args.reference / "comfy-workflow.json"
    accepted = read(args.reference / "fixture.json")
    if digest(workflow) != accepted["workflow_sha256"]:
        raise ValueError("The installed reference workflow fingerprint changed")
    graph = checked_graph(read(workflow), SEEDS[0], FULL_STEPS)
    positive = graph["4"]["inputs"]["text"]
    negative = graph["5"]["inputs"]["text"]
    if positive != accepted["prompt"]:
        raise ValueError("Reference graph text differs from the accepted fixture")
    root, weights = weight_paths(graph, args.comfy)
    fixture = {
        "source_revision": git_head(args.comfy), "prompt": positive, "negative": negative,
        "weights": weights, "width": SIZE, "height": SIZE, "seed_order": SEEDS,
        "tokenizer": str(root / "DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json"),
        "noise": {}, "graphs": {},
    }
    for seed in SEEDS:
        target = (args.output / f"noise-{seed}.safetensors").resolve()
        shared_noise(SimpleNamespace(width=SIZE, height=SIZE, seed=seed, output=target))
        prove_noise(target, seed)
        fixture["noise"][str(seed)] = {"path": str(target), "sha256": digest(target)}
        flow = args.output / f"comfy-{seed}.json"
        write(flow, checked_graph(read(workflow), seed, FULL_STEPS))
        fixture["graphs"][str(seed)] = digest(flow)
    cpu = read(args.reference / "cpu-contract.json")
    checks = []
    for binary in args.binary:
        for steps in (SCREEN_STEPS, FULL_STEPS):
            cmd = native_args(binary, fixture, SEEDS[0], steps, args.output / "dry-run.png")
            proc = subprocess.run([*cmd, "--dry-run"], check=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=30)
            dry = json.loads(proc.stdout)
            ids = all(dry[key] == cpu[key] for key in ("positive_ids", "negative_ids"))
            schedule_error = (max(abs(x-y) for x, y in zip(dry["sigmas"], cpu["sigmas"], strict=True))
                              if steps == FULL_STEPS else None)
            if not ids or (schedule_error is not None and schedule_error >= 3e-7):
                raise ValueError("The native CLI differs from the accepted Comfy CPU contract")
            checks.append({"binary_sha256": digest(binary), "steps": steps,
                           "token_ids_exact": ids, "sigma_max_abs_error": schedule_error})
    write(args.output / "fixture.json", fixture)
    write(args.output / "preflight.json", {
        "status": "complete", "comfy_revision": fixture["source_revision"],
        "weights": weights, "native_cpu_contract": checks,
        "comfy_cpu_noise_exact": True, "comfy_package_versions": {
            name: importlib.metadata.version(name) for name in ("torch", "numpy", "Pillow", "safetensors")},
        "width": SIZE, "height": SIZE, "seeds": SEEDS, "workflow_sha256": fixture["graphs"],
    })
    print("MOSS 512 CPU fixture and parity checks passed")


def native(binary, fixture, seed, steps, out, grouped, expect_candidate_binary):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VESPERFORGE_")}
    env.update(VESPERFORGE_MOSS_TIMING="1", VESPERFORGE_MOSS_GROUP_DIT_EVAL=str(int(grouped)))
    argv = native_args(binary, fixture, seed, steps, out.with_suffix(".png"))
    with out.with_suffix(".log").open("w") as log:
        started = time.monotonic()
        # Monitor the CLI directly; shell exec preserves the PID.
        child = subprocess.Popen(argv, env=env, stderr=log, stdout=subprocess.DEVNULL)
        ram = Memory(child.pid)
        try:
            while child.poll() is None:
                ram.sample()
                if time.monotonic() - started > 480:
                    raise TimeoutError("Native MOSS exceeded 480 seconds")
                time.sleep(0.10)
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
    wall = time.monotonic() - started
    if child.returncode:
        raise RuntimeError(f"Native MOSS exited with status {child.returncode}")
    logs = out.with_suffix(".log").read_text()
    phases = {}
    for stage, seconds in re.findall(r"^moss_timing (\w+) ([0-9.]+)$", logs, re.M):
        phases.setdefault(stage, []).append(float(seconds))
    assert len(phases["denoise_step"]) == steps
    counts = re.search(r"moss_situ_counts fp32_inputs=(\d+) bf16_inputs=(\d+) compiled_gpu_outputs=(\d+)", logs)
    assert counts and tuple(map(int, counts.groups())) == (84 * steps, 0, 84 * steps)
    count = re.search(r"moss_dit_evals (\d+)", logs)
    if expect_candidate_binary:
        assert count and int(count[1]) == (22 if grouped else 84) * steps
        assert f"moss_config dit_eval_blocks={4 if grouped else 1}" in logs
    return {"wall_seconds": wall, "denoise_warm_median_seconds": median(phases["denoise_step"][1:]),
            "phases_seconds": phases, "dit_eval_calls": int(count[1]) if count else None, **ram.report()}


def queue_idle(port):
    queue = api(port, "/queue")
    if queue["queue_pending"] or queue["queue_running"]:
        raise RuntimeError("The ComfyUI queue is occupied")


def comfy(port, pid, graph, out):
    queue_idle(port)
    if launch_state() != pid:
        raise RuntimeError("The ComfyUI process changed")
    ram = Memory(pid)
    ram.sample()
    started = time.monotonic()
    prompt_id = api(port, "/prompt", {"prompt": graph})["prompt_id"]
    next_poll = 0.0
    while time.monotonic() - started < 480:
        ram.sample()
        now = time.monotonic()
        if now >= next_poll:
            row = api(port, f"/history/{prompt_id}").get(prompt_id)
            if row:
                break
            next_poll = now + 0.5
        time.sleep(0.10)
    else:
        raise TimeoutError("Comfy exceeded 480 seconds. Confirm its queue is idle before any next GPU job.")
    wall = time.monotonic() - started
    if row["status"]["status_str"] != "success":
        raise RuntimeError("Comfy MOSS execution failed")
    messages = dict(row["status"]["messages"])
    cached = sorted(messages.get("execution_cached", {}).get("nodes", []))
    if set(cached) & {"16", "17", "18"}:
        raise RuntimeError("The sampler, VAE or image output already exists in the Comfy execution cache")
    image = row["outputs"]["18"]["images"]
    assert len(image) == 1
    # Capture Comfy process memory during its execution; keep download out of its server interval.
    ram.sample()
    with urlopen(f"http://127.0.0.1:{port}/view?" + urlencode(image[0]), timeout=15) as response:
        out.with_suffix(".png").write_bytes(response.read())
    queue_idle(port)
    begin = messages["execution_start"]["timestamp"]
    end = messages["execution_success"]["timestamp"]
    assert end > begin
    return {"wall_seconds": wall, "server_execution_seconds": (end-begin) / 1000,
            "cached_graph_nodes": cached, **ram.report()}


def image_metrics(first, other):
    pair = compare(SimpleNamespace(reference=first, native=other))
    pair["reference_image"] = image_receipt(first, SIZE, SIZE)
    pair["candidate_image"] = image_receipt(other, SIZE, SIZE)
    return pair


def run(args):
    fixture = read(args.fixture / "fixture.json")
    if git_head(args.comfy) != fixture["source_revision"]:
        raise RuntimeError("ComfyUI source revision changed since CPU preparation")
    for seed in SEEDS:
        path = args.fixture / f"comfy-{seed}.json"
        if digest(path) != fixture["graphs"][str(seed)]:
            raise RuntimeError("A prepared graph changed")
        if digest(Path(fixture["noise"][str(seed)]["path"])) != fixture["noise"][str(seed)]["sha256"]:
            raise RuntimeError("A prepared noise tensor changed")
    _, current_weights = weight_paths(read(args.fixture / f"comfy-{SEEDS[0]}.json"), args.comfy)
    if current_weights != fixture["weights"] or digest(args.binary) != args.sha256:
        raise RuntimeError("The binary or weights changed since preparation")
    current_pid = launch_state()
    queue_idle(args.port)
    args.output.mkdir(mode=0o700)
    report_path = args.output / "report.json"
    report = {"status": "running", "mode": args.mode, "width": SIZE, "height": SIZE,
              "binary_sha256": args.sha256, "rows": {}, "quality": {}}
    write(report_path, report)
    try:
        if args.mode == "baseline":
            for index, seed in enumerate(SEEDS):
                # Alternate runtime order across the two seeds.
                for label in (("native", "comfy") if index == 0 else ("comfy", "native")):
                    output = args.output / f"{label}-{seed}"
                    if label == "native":
                        row = native(args.binary, fixture, seed, FULL_STEPS, output, False, False)
                    else:
                        graph = read(args.fixture / f"comfy-{seed}.json")
                        row = comfy(args.port, current_pid, graph, output)
                    report["rows"][output.name] = row
                    write(report_path, report)
                ref = args.output / f"comfy-{seed}.png"
                candidate = args.output / f"native-{seed}.png"
                report["quality"][str(seed)] = image_metrics(ref, candidate)
                write(report_path, report)
        else:
            steps = SCREEN_STEPS if args.mode == "screen" else FULL_STEPS
            order = ("control", "group4", "group4", "control") if args.mode == "screen" else ("control", "group4")
            reference = None
            for index, label in enumerate(order):
                output = args.output / f"{index}-{label}"
                row = native(args.binary, fixture, SEEDS[0], steps, output, label == "group4", True)
                report["rows"][output.name] = row
                image = output.with_suffix(".png")
                if reference is None:
                    reference = image
                else:
                    report["quality"][output.name] = image_metrics(reference, image)
                write(report_path, report)
            rows = report["rows"]
            warm = {arm: median(row["denoise_warm_median_seconds"] for name, row in rows.items()
                                if name.endswith(arm)) for arm in ("control", "group4")}
            peak = {arm: max(row["footprint_peak_sampled_bytes"] for name, row in rows.items()
                             if name.endswith(arm)) for arm in ("control", "group4")}
            exact = all(metric["pixel_identical"] and metric["reference_image"]["sha256"]
                        == metric["candidate_image"]["sha256"] for metric in report["quality"].values())
            speedup = warm["control"] / warm["group4"] - 1
            peak_increase = peak["group4"] / peak["control"] - 1
            report["decision"] = {"steps": steps, "exact": exact, "warm_step_speed_gain": speedup,
                                  "physical_footprint_peak_change": peak_increase,
                                  "qualifies": exact and speedup >= 0.03 and peak_increase <= 0.10}
        if launch_state() != current_pid:
            raise RuntimeError("The ComfyUI service PID changed")
        queue_idle(args.port)
        report["status"] = "complete"
    except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        if isinstance(error, RuntimeError):
            report["error"] = str(error)
        raise
    finally:
        write(report_path, report)
    print(f"MOSS 512 {args.mode} complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pre = sub.add_parser("prepare")
    pre.add_argument("--reference", type=Path, required=True)
    pre.add_argument("--binary", type=Path, action="append", required=True)
    job = sub.add_parser("run")
    job.add_argument("--binary", type=Path, required=True)
    job.add_argument("--sha256", required=True)
    job.add_argument("--fixture", type=Path, required=True)
    job.add_argument("--port", type=int, default=8188)
    job.add_argument("--mode", choices=("baseline", "screen", "full"), required=True)
    for command in (pre, job):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--comfy", type=Path, default=Path.home() / "Source/ComfyUI")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
