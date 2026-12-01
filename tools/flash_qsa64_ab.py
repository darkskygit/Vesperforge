#!/usr/bin/env python3
"""Run the private, same-binary Flash-Next QSA parity and phase power checks."""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

from long_quality import Footprint, score, score_native
from quality64_fixture import OUTPUT_BUDGET, build_matrix

SHORT_PROMPT = 2122
SHORT_OUTPUT = 16
GPU_RAIL = ("gpu",)
ROUTES = ("dense_rows", "portable_sparse_rows", "nax_sparse_rows", "metal_sparse_rows")
FLAG = "VESPERFORGE_QSA_NATIVE"


def check_fixture(power):
    path = power.ROOT / "input-65273.private.json"
    manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
    ids = json.loads(path.read_bytes())["prompt_ids"]
    matrix, sources = build_matrix()
    fixture, source = matrix["flash-next"], sources["flash-next"]
    model = Path(manifest["checkpoint"]["resolved_path"]).resolve(strict=True)
    if (len(ids) != power.PROMPT_TOKENS or power.ids_digest(ids) != manifest["prompt_ids_sha256"]
            or source.encode(fixture.prompt).ids != ids
            or manifest["accepted_rendered_prompt_sha256"] != power.ACCEPTED_PROMPT_SHA256
            or fixture.metadata["input_sha256"] != power.ACCEPTED_PROMPT_SHA256):
        raise power.CheckError("Pinned Flash-Next prompt identity changed")
    checkpoint = manifest["checkpoint"]
    if (power.digest(model / "config.json") != checkpoint["config_sha256"]
            or power.digest(model / "model.safetensors.index.json") != checkpoint["weight_index_sha256"]):
        raise power.CheckError("Pinned Flash-Next checkpoint identity changed")
    return ids, fixture, source, model, manifest


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_probe(power, executable, model, ids, count, candidate):
    env = os.environ.copy()
    env[FLAG] = "1" if candidate else "0"
    env.pop("VESPERFORGE_QUALITY_PROGRESS", None)
    command = [executable, "--quality-bench", model, str(count)]
    with tempfile.TemporaryFile() as err, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env) as proc:
        raw = b""
        marker = None
        boundary = None
        deadline = power.now() + 600
        memory = Footprint(proc.pid)
        memory.thread.start()
        try:
            proc.stdin.write(json.dumps(ids).encode("ascii"))
            proc.stdin.close()
            while (remaining := deadline - power.now()) > 0:
                if not select.select([proc.stdout], [], [], remaining)[0]:
                    raise power.CheckError("Native probe deadline exceeded")
                received = power.now()
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                raw += chunk
                if len(raw) > 64 * 1024:
                    raise power.CheckError("Native private response exceeded its size limit")
                if marker is None and b"\n" in raw:
                    first, raw = raw.split(b"\n", 1)
                    marker = json.loads(first)
                    boundary = received
            else:
                raise power.CheckError("Native probe deadline exceeded")
            if proc.wait(timeout=5) != 0:
                raise power.CheckError(f"Native probe exited with status {proc.returncode}")
        finally:
            memory.stop.set()
            memory.thread.join(timeout=3)
            stop(proc)
    result = json.loads(raw)
    if (not marker or marker.get("event") != "prefill_complete" or result.get("event") != "result"
            or result.get("input_tokens") != len(ids) or len(result.get("generated_ids", ())) != count
            or any(type(token) is not int or token < 0 for token in result["generated_ids"])
            or not marker["pp_seconds"] > 0 or not result["tg_seconds"] > 0):
        raise power.CheckError("Native probe counts or phase boundary failed verification")
    pp_route = marker["route"]
    tg_route = {route: result["route"][route] - pp_route[route] for route in ROUTES}
    fast_pp = pp_route["nax_sparse_rows"] + pp_route["metal_sparse_rows"]
    if (candidate != (fast_pp > 0) or tg_route["dense_rows"] != 0
            or tg_route["nax_sparse_rows"] or tg_route["metal_sparse_rows"]
            or not tg_route["portable_sparse_rows"]):
        raise power.CheckError("Unexpected prefill or fixed-token decode dispatch")
    return result, {
        "pp_begin": boundary - marker["pp_seconds"], "first": boundary,
        "tg_end": boundary + result["tg_seconds"], "pp_route": pp_route, "tg_route": tg_route,
        "process_peak_memory": dict(memory.values),
    }


def parity(portable, candidate):
    left, right = portable["generated_ids"], candidate["generated_ids"]
    common = next((i for i, tokens in enumerate(zip(left, right)) if tokens[0] != tokens[1]),
                  min(len(left), len(right)))
    return {"exact": common == len(left) == len(right), "matching_prefix_tokens": common}


def quality(result, fixture, source):
    end = result["first_eos_index"]
    if end is not None and (type(end) is not int or not 0 <= end < len(result["generated_ids"])):
        raise ValueError("Invalid first EOS position")
    end = min(end if end is not None else OUTPUT_BUDGET, OUTPUT_BUDGET)
    row = dict(result, generated_ids=result["generated_ids"][:end])
    return dict(score_native(json.dumps(row), fixture, source),
                eos_within_quality_budget=result["first_eos_index"] is not None
                and result["first_eos_index"] < OUTPUT_BUDGET)


def visible_ids(result):
    end = result["first_eos_index"]
    return {"generated_ids": result["generated_ids"][:min(
        end if end is not None else OUTPUT_BUDGET, OUTPUT_BUDGET)]}


def phase_rows(power, samples, bounds, input_count, output_count):
    return {
        "pp": power.phase_power(samples, bounds["pp_begin"], bounds["first"],
                                input_count, GPU_RAIL),
        "tg": power.phase_power(samples, bounds["first"], bounds["tg_end"],
                                output_count - 1, GPU_RAIL),
    }


def measure(power, args, ids, fixture, source, model):
    output = args.out / "ioreport-gpu.jsonl"
    results, raw = {}, {}
    sampler = [sys.executable, "-B", power.ROOT / "ioreport_gpu.py", "--output", output]
    with (args.out / "ioreport.stderr").open("xb") as err, subprocess.Popen(
            sampler, stdout=subprocess.DEVNULL, stderr=err) as proc:
        try:
            try:
                power.wait_power(output, power.now() - 3, GPU_RAIL, timeout=4)
            except power.CheckError:
                pass
            for arm in ("portable", "candidate"):
                idle_begin = power.now()
                time.sleep(2.5)
                idle_end = power.now()
                print(f"{arm}: 64K prefill and 255 fixed decode steps", flush=True)
                result, bounds = run_probe(power, args.native, model, ids, power.OUTPUT_TOKENS,
                                           arm == "candidate")
                try:
                    samples = power.wait_power(output, bounds["tg_end"], GPU_RAIL, timeout=4)
                except power.CheckError:
                    samples = power.read_power(output)
                phases = phase_rows(power, samples, bounds, len(ids), power.OUTPUT_TOKENS)
                idle = power.phase_power(samples, idle_begin, idle_end, 1, GPU_RAIL)
                eos = result["first_eos_index"]
                final_ids = result["generated_ids"][:eos]
                final_text = source.tokenizer.decode(final_ids, skip_special_tokens=True)
                results[arm] = {
                    **phases, **bounds, "quality": quality(result, fixture, source),
                    "quality_eos_or_final": {
                        "generated_tokens": len(final_ids), "stopped_at_eos": eos is not None,
                        "score": score(final_text, fixture.probes),
                    },
                    "idle_gpu_w": idle["rails"].get("gpu", {}).get("mean_w"),
                }
                raw[arm] = result
                power.private_file(args.out / f"{arm}.json", results[arm])
                print(f"{arm}: complete", flush=True)
        finally:
            stop(proc)
    return {
        "status": "complete",
        "results": results,
        "forced_generation_parity": parity(raw["portable"], raw["candidate"]),
        "visible_generation_parity": parity(visible_ids(raw["portable"]),
                                            visible_ids(raw["candidate"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--power-dir", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--short-receipt", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only and (args.native is None or not args.native.is_absolute()
                                   or args.out is None or not args.out.is_dir()
                                   or args.short_receipt is None):
        parser.error("pass the absolute probe path, private output directory and short receipt")
    sys.path.insert(0, str(args.power_dir.resolve(strict=True)))
    import power64 as power

    try:
        ids, fixture, source, model, manifest = check_fixture(power)
        identity = {
            "prompt_tokens": len(ids), "prompt_ids_sha256": manifest["prompt_ids_sha256"],
            "checkpoint": manifest["checkpoint"], "cache_gib": 4, "draft": "off",
            "output_tokens": power.OUTPUT_TOKENS, "quality_limit": OUTPUT_BUDGET,
        }
        if args.validate_only:
            print(json.dumps(identity))
            return 0
        short = json.loads(args.short_receipt.read_bytes())
        if (short.get("prompt_tokens") != SHORT_PROMPT or short.get("output_tokens") != SHORT_OUTPUT
                or type(short.get("matching_prefix_tokens")) is not int
                or short["portable_route"]["portable_sparse_rows"] <= 0
                or short["candidate_route"]["nax_sparse_rows"]
                   + short["candidate_route"]["metal_sparse_rows"] <= 0):
            raise power.CheckError("Short receipt does not verify both sparse routes")
        power.private_file(args.out / "short.json", short)
        power.private_file(args.out / "config.json", {
            **identity, "native_sha256": power.digest(args.native),
            "power_wrapper_sha256": power.digest(power.ROOT / "power64.py"),
            "io_report_sampler_sha256": power.digest(power.ROOT / "ioreport_gpu.py"),
            "only_arm_difference": FLAG, "arm_flag_values": {"portable": "0", "candidate": "1"},
            "power_source": "ioreport_energy_model",
            "boundary_basis": "prefill_complete receipt anchored to native PP/TG durations",
            "order": ["portable", "candidate"],
            "short_receipt_sha256": power.digest(args.short_receipt),
            "exact_generation_required": False,
            "peak_memory_basis": "Darwin per-process lifetime physical footprint and sampled RSS",
        })
        power.private_file(args.out / "report.json", measure(power, args, ids, fixture, source, model))
        return 0
    except power.CheckError as exc:
        print(str(exc), file=sys.stderr)
    except (OSError, TypeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        # Exceptions from token buffers can include private text.
        print(f"Flash-Next QSA check stopped: {type(exc).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
