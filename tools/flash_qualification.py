#!/usr/bin/env python3
"""Measure a Flash-Next toggle matrix with aggregate-only receipts."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from long_quality import Footprint

QSA = "VESPERFORGE_QSA_NATIVE"
GREEDY = "VESPERFORGE_DECODE_DEVICE_ARGMAX"
KV_REUSE = "VESPERFORGE_FLASH_KV_REUSE"
PREFILL_PAIR = "VESPERFORGE_FLASH_PREFILL_PAIR"
CHUNK = "VESPERFORGE_FLASH_PREFILL_CHUNK"
CHUNK_ARMS = {"chunk-256": 256, "chunk-512": 512, "chunk-1024": 1024}
WIDE_WIDTHS = (256, 1024, 2048, 4096)
WIDE_ARMS = {f"chunk-{width}": width for width in WIDE_WIDTHS} | {
    "repeat-256": 256, "repeat-1024": 1024,
}
EXACT_RELEASE = "e6a0e9b7cae48faaec465ec39a75e07d921d431e"
ARMS = {"base": (), "qsa": (QSA,), "greedy": (GREEDY,),
        "both": (QSA, GREEDY), "reuse": (KV_REUSE,), "qsa-only": (), "default-combo": (),
        "prefill-control": (), "prefill-pair": (PREFILL_PAIR,),
        **dict.fromkeys(CHUNK_ARMS | WIDE_ARMS, ()), "release-256": ()}
ROUTES = ("dense_rows", "portable_sparse_rows", "nax_sparse_rows", "metal_sparse_rows")
DEPTHS = (8, 16, 32, 64)
OUTPUT = 256
SWAP_LIMIT_MIB = 512
OVERLAP_TOLERANCE = 0.05
AB = ("base", "both")
BA = AB[::-1]
SHORT_BLOCKS = (("base", "qsa", "both", "greedy"),
                ("qsa", "greedy", "base", "both"),
                ("both", "base", "greedy", "qsa"),
                ("greedy", "both", "qsa", "base"))


class CheckError(Exception):
    """A diagnostic safe to publish."""


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_module(path):
    spec = importlib.util.spec_from_file_location("qualification_fixture", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def system_memory():
    pressure = subprocess.check_output(
        ["/usr/bin/memory_pressure", "-Q"], stderr=subprocess.DEVNULL, timeout=4
    ).decode("ascii")
    swap = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage"], stderr=subprocess.DEVNULL, timeout=4
    ).decode("ascii")
    free = re.search(r"free percentage: (\d+)%", pressure)
    used = re.search(r"used = ([0-9.]+)([MGT])", swap)
    if free is None or used is None:
        raise CheckError("Could not read system memory safeguards")
    return int(free[1]), float(used[1]) * {"M": 1, "G": 1024, "T": 1024**2}[used[2]]


def check_route(arm, mark, result, automatic=False):
    pp = {key: mark["route"][key] for key in ROUTES}
    tg = {key: result["route"][key] - pp[key] for key in ROUTES}
    flags = ARMS[arm]
    if (any(type(value) is not int or value < 0 for value in (*pp.values(), *tg.values()))
            or (automatic or QSA in flags) != bool(pp["nax_sparse_rows"] + pp["metal_sparse_rows"])
            or tg["nax_sparse_rows"] or tg["metal_sparse_rows"] or not tg["portable_sparse_rows"]):
        raise CheckError("Unexpected attention dispatch")
    steps = result.get("device_argmax_steps")
    if (not automatic or steps is not None) and (
            type(steps) is not int or steps != (OUTPUT - 1 if GREEDY in flags else 0)):
        raise CheckError("Unexpected decode dispatch")
    return pp, tg, steps


def prefill_chunks(tokens, width):
    # The integrated 1024 control uses 256 after its first 8192 prompt tokens.
    if width == 1024 and tokens > 8192:
        return 8 + (tokens - 8192 + 255) // 256
    return (tokens + width - 1) // width


def receive(args, ids, arms):
    """Read only a boundary marker and a private result per fresh child."""
    with ExitStack() as stack:
        selector = stack.enter_context(selectors.DefaultSelector())
        guard_memory = len(arms) == 2 or args.mode in ("prefill-chunk", "prefill-wide")
        if guard_memory:
            free, swap_initial = system_memory()
            if free < 30:
                raise CheckError("Insufficient memory headroom at benchmark admission")
        else:
            free, swap_initial = None, None
        commands, launch_time = {}, time.monotonic()
        for position, arm in enumerate(arms):
            if position:
                time.sleep(args.stagger)
            env = os.environ.copy()
            for key in (QSA, GREEDY, KV_REUSE, PREFILL_PAIR, CHUNK, "VESPERFORGE_QUALITY_PROGRESS",
                        "VESPERFORGE_QUALITY_CACHE_MIB"):
                env.pop(key, None)
            if args.cache_mib is not None:
                env["VESPERFORGE_QUALITY_CACHE_MIB"] = str(args.cache_mib)
            for flag in ARMS[arm]:
                env[flag] = "1"
            if args.mode in ("final-kv", "prefill-schedule", "prefill-chunk", "prefill-wide"):
                env[GREEDY] = "0"
            if args.mode == "prefill-schedule":
                env[CHUNK] = "256"
            if arm == "prefill-control":
                env[PREFILL_PAIR] = "0"
            if args.mode == "prefill-wide":
                for key in ("VESPERFORGE_GDN_DECODE_FUSED", "VESPERFORGE_FLASH_DECODE_EVAL_LAYERS",
                            "VESPERFORGE_FLASH_DECODE_EVAL_VERIFY"):
                    env.pop(key, None)
                if arm in WIDE_ARMS:
                    env[CHUNK] = str(WIDE_ARMS[arm])
            elif arm in CHUNK_ARMS:
                env[PREFILL_PAIR] = "0"
                env[CHUNK] = str(CHUNK_ARMS[arm])
            if arm == "qsa-only":
                env[KV_REUSE] = "0"
            input_file = stack.enter_context(tempfile.TemporaryFile())
            input_file.write(json.dumps(ids, separators=(",", ":")).encode("ascii"))
            input_file.seek(0)
            binary = args.exact_baseline if arm == "release-256" else args.binary
            process = subprocess.Popen(
                [binary, "--quality-bench", args.model, str(OUTPUT)], env=env,
                stdin=input_file, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
            stack.callback(process.stdout.close)
            stack.callback(stop, process)
            memory = Footprint(process.pid)
            memory.sample()
            commands[arm] = {"process": process, "memory": memory, "raw": b"",
                             "launch": time.monotonic()}
            selector.register(process.stdout, selectors.EVENT_READ, arm)
        next_system_sample = launch_time
        minimum_free, peak_swap = free, swap_initial
        while selector.get_map():
            now = time.monotonic()
            if now - launch_time > args.timeout:
                raise CheckError("Benchmark exceeded its deadline")
            if guard_memory and now >= next_system_sample:
                free, swap = system_memory()
                minimum_free, peak_swap = min(minimum_free, free), max(peak_swap, swap)
                if free < 6 or swap - swap_initial > SWAP_LIMIT_MIB:
                    raise CheckError(f"Memory guard stopped the run at {minimum_free}% free "
                                     f"and {peak_swap - swap_initial:.1f} MiB extra swap")
                next_system_sample = now + 1.0
            for key, _ in selector.select(timeout=0.2):
                row = commands[key.data]
                chunk = os.read(key.fd, 65536)
                received = time.monotonic()
                row["memory"].sample()
                if not chunk:
                    row["exit"] = received
                    selector.unregister(key.fileobj)
                    continue
                row["raw"] += chunk
                if len(row["raw"]) > 64 * 1024:
                    raise CheckError("Native result exceeded its private receipt limit")
                if "prefill" not in row and b"\n" in row["raw"]:
                    first, row["raw"] = row["raw"].split(b"\n", 1)
                    row["prefill"] = (json.loads(first), received)
            for command in commands.values():
                command["memory"].sample()

        rows, outputs = {}, {}
        for arm, row in commands.items():
            if row["process"].wait(timeout=5):
                raise CheckError(f"{arm} native probe failed")
            if "prefill" not in row:
                raise CheckError(f"{arm} prefill boundary missing")
            result = json.loads(row["raw"])
            first, stamp = row["prefill"]
            pp_sec, tg_sec = first["pp_seconds"], result["tg_seconds"]
            tokens, eos = result["generated_ids"], result["first_eos_index"]
            if (first["event"] != "prefill_complete" or result["event"] != "result"
                    or result["input_tokens"] != len(ids) or len(tokens) != OUTPUT
                    or any(type(token) is not int or token < 0 for token in tokens)
                    or not (0 < pp_sec <= args.timeout and 0 < tg_sec <= args.timeout)
                    or (eos is not None and (type(eos) is not int or not 0 <= eos < OUTPUT))):
                raise CheckError(f"{arm} token counts or phase timing failed verification")
            if args.cache_mib is not None and first.get("cache_mib") != args.cache_mib:
                raise CheckError(f"{arm} used an unexpected allocator cache budget")
            dispatch = {}
            if args.mode in ("kv", "final-kv", "prefill-schedule", "prefill-chunk", "prefill-wide"):
                if args.mode != "kv" and ("kv_reuse_calls" not in first or "kv_reuse_calls" not in result):
                    raise CheckError("Final build did not report KV dispatch")
                kv_pp = first["kv_reuse_calls"]
                kv_tg = result["kv_reuse_calls"] - kv_pp
                active = (arm in ("reuse", "default-combo", "prefill-control", "prefill-pair", "release-256")
                          or arm in CHUNK_ARMS or arm in WIDE_ARMS)
                if (type(kv_pp) is not int or type(kv_tg) is not int
                        or kv_pp < 0 or kv_tg < 0 or bool(kv_pp) != active or bool(kv_tg) != active):
                    raise CheckError("Unexpected KV reuse route")
                dispatch = {"kv_reuse_prefill_calls": kv_pp, "kv_reuse_decode_calls": kv_tg}
            if args.mode == "prefill-schedule":
                full_chunks, remainder = divmod(len(ids), 256)
                expected = (full_chunks + (remainder > 1)) * (36 if arm == "prefill-pair" else 48)
                layer_evals = first.get("prefill_layer_evals")
                if type(layer_evals) is not int or layer_evals != expected:
                    raise CheckError("Unexpected prefill layer evaluation count")
                dispatch["prefill_layer_evals"] = layer_evals
            chunk_arms = WIDE_ARMS if args.mode == "prefill-wide" else CHUNK_ARMS
            if arm in chunk_arms:
                width = chunk_arms[arm]
                chunks = prefill_chunks(len(ids), width)
                if (first.get("prefill_chunks") != chunks or first.get("max_prefill_chunk") != width
                        or dispatch["kv_reuse_prefill_calls"] != chunks * 12):
                    raise CheckError("Unexpected prefill width or KV update count")
                dispatch.update(prefill_chunks=chunks, max_prefill_chunk=width)
                if args.mode == "prefill-wide":
                    for field in ("prefill_layer_evals", "native_qsa_score_peak_bytes",
                                  "native_qsa_score_flushes", "mlx_peak_bytes"):
                        value = first.get(field)
                        if type(value) is not int or value < 0:
                            raise CheckError(f"Missing or invalid prefill witness {field}")
                        dispatch[field] = value
                    for field in ("gdn_decode_calls", "flash_decode_steps",
                                  "flash_decode_layer_barriers", "flash_decode_readout_barriers"):
                        value = result.get(field)
                        if type(value) is not int or value < 0:
                            raise CheckError(f"Missing or invalid decode witness {field}")
                        dispatch[field] = value
                    if (dispatch["prefill_layer_evals"] != chunks * 36
                            or not 0 < dispatch["native_qsa_score_peak_bytes"] <= 128 * 1024**2
                            or dispatch["gdn_decode_calls"] != (OUTPUT - 1) * 36
                            or dispatch["flash_decode_steps"] != OUTPUT - 1
                            or dispatch["flash_decode_layer_barriers"] != 0
                            or dispatch["flash_decode_readout_barriers"] != OUTPUT - 1):
                        raise CheckError("Integrated route or QSA score bound differs")
            if args.mode != "kv":
                automatic = args.mode in ("final-kv", "prefill-schedule", "prefill-chunk", "prefill-wide")
                pp_route, tg_route, greedy_steps = check_route(arm, first, result, automatic)
                if args.mode == "prefill-wide" and (
                    sum(pp_route.values()) != 12 * len(ids)
                    or sum(tg_route.values()) != 12 * (OUTPUT - 1)
                    or dispatch["kv_reuse_decode_calls"] != 12 * (OUTPUT - 1)
                ):
                    raise CheckError("Prefill or decode cache row count differs")
                dispatch.update(pp_route=pp_route, tg_route=tg_route, device_argmax_steps=greedy_steps)
            memory = row["memory"].values
            if memory.get("lifetime_physical_footprint_peak_bytes", 0) <= 0:
                raise CheckError(f"{arm} process footprint sample missing")
            rows[arm] = {"pp_seconds": pp_sec, "tg_seconds": tg_sec,
                         "pp_tok_s": len(ids) / pp_sec, "tg_tok_s": (OUTPUT - 1) / tg_sec,
                         "windows_seconds": {"pp": [stamp - pp_sec - launch_time, stamp - launch_time],
                                             "tg": [stamp - launch_time, stamp + tg_sec - launch_time]},
                         "launch_seconds": row["launch"] - launch_time,
                         "exit_seconds": row["exit"] - launch_time,
                         "peak_bytes": memory, **dispatch}
            outputs[arm] = (tokens, eos)
        guard = None
        if guard_memory:
            guard = {"min_free_percent": minimum_free, "peak_swap_increase_mib": peak_swap - swap_initial}
        return rows, outputs, guard


def pairwise(outputs, budget):
    comparisons = {}
    for left, right in itertools.combinations(outputs, 2):
        a, a_end = outputs[left]
        b, b_end = outputs[right]
        a_visible = a[:min(a_end if a_end is not None else budget, budget)]
        b_visible = b[:min(b_end if b_end is not None else budget, budget)]
        prefix = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
        comparisons[f"{left}:{right}"] = {
            "forced_exact": a == b, "forced_common_prefix": prefix,
            "visible_exact": a_visible == b_visible,
        }
    return comparisons


def safe_quality(value):
    score = {key: value[key] for key in ("correct", "total", "strict_format")}
    if (type(score["correct"]) is not int or type(score["total"]) is not int
            or type(score["strict_format"]) is not bool
            or not 0 <= score["correct"] <= score["total"] or score["total"] <= 0):
        raise CheckError("Invalid fixture score")
    return score


def run_group(args, fixture, module, arms, simultaneous, on_arms=None):
    rows, outputs, guard = {}, {}, None
    groups = (arms,) if simultaneous else ((arm,) for arm in arms)
    for group in groups:
        time.sleep(args.idle)
        batch, tokens, guard = receive(args, fixture["ids"], group)
        for arm, row in batch.items():
            ids, eos = tokens[arm]
            budget = fixture["budget"]
            visible = ids[:min(eos if eos is not None else budget, budget)]
            row["quality"] = safe_quality(module.score_case(args.model, fixture, visible))
            row["quality_visible_tokens"] = len(visible)
            row["first_eos_index"] = eos
            if args.mode in ("prefill-chunk", "prefill-wide"):
                row["memory_guard"] = guard
            print(f"{'overlap' if simultaneous else 'solo'} {arm}: complete", flush=True)
        rows.update(batch)
        outputs.update(tokens)
        if on_arms is not None:
            on_arms(rows)
    report = {"order": arms, "arms": rows, "parity": pairwise(outputs, fixture["budget"])}
    if simultaneous:
        report["memory_guard"] = guard
        report["phase_overlap_seconds"] = phase_overlap(rows)
    return report


def phase_overlap(rows):
    def intersection(a, b):
        return max(0, min(a[1], b[1]) - max(a[0], b[0]))

    base = rows["base"]["windows_seconds"]
    both = rows["both"]["windows_seconds"]
    return {f"base_{left}_both_{right}": intersection(a, b)
            for left, a in base.items() for right, b in both.items()}


def ratio_summary(values):
    return {"geomean": statistics.geometric_mean(values), "min": min(values),
            "max": max(values), "blocks": len(values)}


def compare_primary(blocks, contender="both", control="base"):
    results = {}
    for phase in ("pp", "tg"):
        ratios = {}
        for block in blocks:
            speed = {name: row[f"{phase}_tok_s"] for name, row in block["arms"].items()}
            effects = {f"{contender}_over_{control}": speed[contender] / speed[control]}
            if len(speed) == 4:
                effects.update(qsa_over_base=speed["qsa"] / speed["base"],
                               greedy_over_base=speed["greedy"] / speed["base"],
                               greedy_with_qsa=speed["both"] / speed["qsa"],
                               qsa_with_greedy=speed["both"] / speed["greedy"],
                               interaction=speed["both"] * speed["base"] /
                               (speed["greedy"] * speed["qsa"]))
            for key, value in effects.items():
                ratios.setdefault(key, []).append(value)
        results[phase] = {key: ratio_summary(values) for key, values in ratios.items()}
    return results


def compare_overlap(blocks):
    results = {}
    for phase in ("pp", "tg"):
        rates = []
        for block in blocks:
            solo, overlap = (block[mode]["arms"] for mode in ("solo", "overlap"))
            metric = f"{phase}_tok_s"
            ratio = lambda arms: arms["both"][metric] / arms["base"][metric]
            rates.append({"solo": ratio(solo), "overlap": ratio(overlap),
                          "base_overlap_over_solo": overlap["base"][metric] / solo["base"][metric],
                          "both_overlap_over_solo": overlap["both"][metric] / solo["both"][metric],
                          "ratio_recovery": ratio(overlap) / ratio(solo)})
        recovery = [row["ratio_recovery"] for row in rates]
        results[phase] = {
            **{key: ratio_summary([row[key] for row in rates]) for key in rates[0]},
            "all_blocks_within_5_pct": all(abs(value - 1) <= OVERLAP_TOLERANCE for value in recovery),
        }
    return results


def run(args):
    if args.out.exists():
        raise CheckError("Choose a new output directory")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise CheckError("Pin a full benchmark source commit")
    binary_hash = digest(args.binary)
    if binary_hash != args.binary_sha:
        raise CheckError("Benchmark binary SHA-256 differs")
    exact = None
    if args.mode == "prefill-wide" and args.exact_baseline:
        exact_sha = digest(args.exact_baseline)
        if exact_sha != args.exact_baseline_sha:
            raise CheckError("Exact release binary SHA-256 differs")
        exact = {"revision": EXACT_RELEASE, "binary_sha256": exact_sha}
    module = load_module(args.adapter)
    depths = [args.depths[0]] if args.mode == "overlap" else args.depths
    if args.mode == "overlap" and (len(args.depths) != 1 or depths[0] > 8):
        raise CheckError("Run overlap only at one depth of at most 8K")
    if args.mode == "prefill-chunk" and depths != [8]:
        raise CheckError("Run the chunk sweep on the 8K fixture")
    cases = {depth: module.load_case(args.fixtures, args.model, depth) for depth in depths}
    for depth, fixture in cases.items():
        tokens, budget = fixture["ids"], fixture["budget"]
        if (not depth * 1024 - 1024 < len(tokens) <= depth * 1024
                or any(type(token) is not int or token < 0 for token in tokens)
                or not 0 < budget <= OUTPUT):
            raise CheckError("Fixture depth, token IDs, or QA budget differs")
    args.out.mkdir(mode=0o700, parents=True)
    report = {"schema": 1, "status": "running", "mode": args.mode, "revision": args.revision,
              "binary_sha256": binary_hash, "adapter_sha256": digest(args.adapter),
              "checkpoint_config_sha256": digest(args.model / "config.json"),
              "checkpoint_weight_index_sha256": digest(args.model / "model.safetensors.index.json"),
              "tokenizer_sha256": digest(args.model / "tokenizer.json"), "output_tokens": OUTPUT,
              "decode_steps": OUTPUT - 1, "cache_mib": args.cache_mib if args.cache_mib is not None else 4096,
              "launch_stagger_s": args.stagger, "context": {}}
    if args.mode == "prefill-wide":
        report.update(widths=args.widths, exact_baseline=exact)
    path = args.out / "report.json"
    try:
        for depth, fixture in cases.items():
            context = {
                "prompt_tokens": len(fixture["ids"]), "qa_budget": fixture["budget"],
                "prompt_ids_sha256": hashlib.sha256(
                    json.dumps(fixture["ids"]).encode("ascii")
                ).hexdigest(),
                "blocks": [],
            }
            report["context"][str(depth)] = context
            write_json(path, report)
            if args.mode == "primary":
                for order in SHORT_BLOCKS if depth <= 16 else (AB, BA):
                    context["blocks"].append(run_group(args, fixture, module, order, False))
                    context["effects"] = compare_primary(context["blocks"])
                    write_json(path, report)
            elif args.mode == "kv":
                order = ("base", "reuse") if depth < 64 else ("reuse", "base")
                context["blocks"].append(run_group(args, fixture, module, order, False))
                context["effects"] = compare_primary(context["blocks"], "reuse")
                write_json(path, report)
            elif args.mode == "final-kv":
                control, contender = "qsa-only", "default-combo"
                order = (control, contender) if depth != 64 else (contender, control)
                block = run_group(args, fixture, module, order, False)
                for phase in ("pp_route", "tg_route"):
                    if block["arms"][control][phase] != block["arms"][contender][phase]:
                        raise CheckError("Final arms used different QSA dispatch")
                context["blocks"].append(block)
                context["effects"] = compare_primary(context["blocks"], contender, control)
                write_json(path, report)
            elif args.mode == "prefill-schedule":
                control, contender = "prefill-control", "prefill-pair"
                for order in ((control, contender), (contender, control)):
                    block = run_group(args, fixture, module, order, False)
                    context["blocks"].append(block)
                    context["effects"] = compare_primary(context["blocks"], contender, control)
                    write_json(path, report)
                    left, right = (block["arms"][arm] for arm in order)
                    for metric in ("pp_route", "tg_route", "kv_reuse_prefill_calls",
                                   "kv_reuse_decode_calls", "first_eos_index", "quality"):
                        if left[metric] != right[metric]:
                            raise CheckError(f"Prefill schedule changed {metric}")
                    if not block["parity"][f"{order[0]}:{order[1]}"]["forced_exact"]:
                        raise CheckError("Prefill schedule changed fixed-work token IDs")
            elif args.mode == "prefill-chunk":
                control = "chunk-256"
                def save_progress(rows):
                    context["partial_arms"] = rows
                    write_json(path, report)

                block = run_group(args, fixture, module, tuple(CHUNK_ARMS), False, save_progress)
                context.pop("partial_arms")
                context["blocks"].append(block)
                write_json(path, report)
                bookend = run_group(args, fixture, module, (control,), False)
                context["blocks"].append(bookend)
                left = block["arms"][control]
                right = bookend["arms"][control]
                context["effects"] = {}
                for arm, row in block["arms"].items():
                    if arm == control:
                        continue
                    parity = block["parity"][f"{control}:{arm}"]
                    context["effects"][arm] = {
                        "pp_ratio": row["pp_tok_s"] / statistics.geometric_mean(
                            [left["pp_tok_s"], right["pp_tok_s"]]),
                        "tg_ratio": row["tg_tok_s"] / statistics.geometric_mean(
                            [left["tg_tok_s"], right["tg_tok_s"]]),
                        "qa_exact": row["quality"] == left["quality"] == right["quality"],
                        "first_eos_exact": row["first_eos_index"] == left["first_eos_index"] == right["first_eos_index"],
                        "fixed_work_exact": parity["forced_exact"],
                        "visible_exact": parity["visible_exact"],
                        "dispatch_exact": all(row[key] == left[key] == right[key]
                                              for key in ("pp_route", "tg_route", "kv_reuse_decode_calls")),
                    }
            elif args.mode == "prefill-wide":
                control = f"chunk-{args.widths[0]}"
                repeat = f"repeat-{args.widths[0]}"
                arms = tuple(f"chunk-{width}" for width in args.widths) + (repeat,)
                if exact is not None:
                    arms += ("release-256",)

                def save_progress(rows):
                    context["partial_arms"] = rows
                    write_json(path, report)

                block = run_group(args, fixture, module, arms, False, save_progress)
                context.pop("partial_arms")
                context["blocks"].append(block)
                left, right = (block["arms"][key] for key in (control, repeat))
                context["control_repeat_parity"] = block["parity"][f"{control}:{repeat}"]
                context["effects"] = {}
                for arm in arms[1:]:
                    if arm == repeat:
                        continue
                    row = block["arms"][arm]
                    parity = block["parity"][f"{control}:{arm}"]
                    peak = "lifetime_physical_footprint_peak_bytes"
                    base_peak = max(side["peak_bytes"][peak] for side in (left, right))
                    context["effects"][arm] = {
                        "pp_ratio": row["pp_tok_s"] / statistics.geometric_mean(
                            [left["pp_tok_s"], right["pp_tok_s"]]),
                        "tg_ratio": row["tg_tok_s"] / statistics.geometric_mean(
                            [left["tg_tok_s"], right["tg_tok_s"]]),
                        "peak_delta_bytes": row["peak_bytes"][peak] - base_peak,
                        "qa_exact": row["quality"] == left["quality"] == right["quality"],
                        "first_eos_exact": (row["first_eos_index"] == left["first_eos_index"]
                                            == right["first_eos_index"]),
                        "fixed_work_exact": parity["forced_exact"],
                        "visible_exact": parity["visible_exact"],
                        "dispatch_exact": all(row[key] == left[key] == right[key]
                                              for key in ("pp_route", "tg_route", "kv_reuse_decode_calls")),
                    }
            else:
                for order, modes in ((AB, ("solo", "overlap")), (BA, ("overlap", "solo")),
                                     (AB, ("overlap", "solo")), (BA, ("solo", "overlap"))):
                    block = {"mode_order": modes}
                    for mode in modes:
                        block[mode] = run_group(args, fixture, module, order, mode == "overlap")
                    context["blocks"].append(block)
                    context["effects"] = compare_overlap(context["blocks"])
                    write_json(path, report)
        report["status"] = "complete"
    except CheckError as error:
        report["error"] = str(error)
        raise
    finally:
        if report["status"] != "complete":
            report["status"] = "incomplete"
        write_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("primary", "overlap", "kv", "final-kv", "prefill-schedule", "prefill-chunk", "prefill-wide"))
    parser.add_argument("--depths", nargs="+", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--binary-sha", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--idle", type=float, default=2)
    parser.add_argument("--stagger", type=float, default=0)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--widths", dest="widths", type=int, nargs="+", choices=WIDE_WIDTHS)
    parser.add_argument("--exact-baseline", type=Path)
    parser.add_argument("--exact-baseline-sha")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not math.isfinite(args.idle) or args.timeout <= 0 or args.idle < 0:
        parser.error("Invalid deadline or idle interval")
    if (not math.isfinite(args.stagger) or args.stagger < 0
            or (args.cache_mib is not None and not 0 <= args.cache_mib <= 4096)):
        parser.error("Invalid launch stagger or cache budget")
    if args.mode == "prefill-wide":
        if (not args.widths or args.widths[0] not in (256, 1024)
                or len(args.widths) < 2 or len(args.widths) != len(set(args.widths))):
            parser.error("Set a 256 or 1024 control followed by distinct candidate widths")
        if bool(args.exact_baseline) != bool(args.exact_baseline_sha):
            parser.error("Provide both the exact release binary and its SHA-256")
    elif args.widths or args.exact_baseline or args.exact_baseline_sha:
        parser.error("Width and exact release controls require prefill-wide mode")
    if len(args.depths) != len(set(args.depths)):
        parser.error("Duplicate depth")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Benchmark interrupted"))
    try:
        run(args)
    except CheckError as error:
        sys.exit(str(error))
    except Exception as error:
        # Third-party parsing errors can include private requests or responses.
        sys.exit(f"Benchmark failed ({type(error).__name__})")


if __name__ == "__main__":
    main()
