#!/usr/bin/env python3
"""Score matched 64K text sessions without storing prompts or replies."""
import argparse
from datetime import datetime, timezone
import fcntl
import http.client
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from long_quality import (
    Footprint, OMLX, ROOT, completion, digest, handle_signal, masked_error, model_alias,
    port_in_use, runtime_info, safe_count, save, score_native, server, terminate,
)
from quality64_fixture import CONTEXT, MODELS, OUTPUT_BUDGET, build_matrix


QUALITY_ROOT = ROOT / "target/validation/acceptance-64k/quality"


def eos_ids(model, source):
    names = ("generation_config.json", "config.json")
    for name in names:
        path = model / name
        if not path.is_file():
            continue
        config = json.loads(path.read_bytes())
        for section in (config, config.get("text_config", {})):
            value = section.get("eos_token_id")
            if safe_count(value) is not None:
                return [value]
            if isinstance(value, list) and value and all(safe_count(x) is not None for x in value):
                return value
    setting = json.loads((model / "tokenizer_config.json").read_bytes()).get("eos_token")
    if isinstance(setting, dict):
        setting = setting.get("content")
    value = source.tokenizer.token_to_id(setting) if isinstance(setting, str) else None
    if value is None:
        raise ValueError("checkpoint has no EOS token ID")
    return [value]


def start_reference(model, port, scratch, output_budget=OUTPUT_BUDGET):
    state = scratch / "omlx"
    registry = state / "models"
    registry.mkdir(parents=True)
    (registry / model.name).symlink_to(model)
    settings = {
        "max_context_window": CONTEXT, "max_tokens": output_budget,
        "force_sampling": False, "mtp_enabled": False, "vlm_mtp_enabled": False,
        "dflash_enabled": False, "a8_prefill_enabled": False,
        "specprefill_enabled": False, "turboquant_kv_enabled": False,
    }
    (state / "model_settings.json").write_text(json.dumps({"version": 1, "models": {model.name: settings}}))
    return [OMLX, "serve", "--headless", "--base-path", state, "--model-dir", registry,
            "--max-concurrent-requests", "1", "--no-cache", "--no-hf-cache",
            "--memory-guard", "safe", "--log-level", "warning",
            "--host", "127.0.0.1", "--port", str(port)]


def run_reference(model, fixture, args):
    row = {"runtime": runtime_info("omlx")}
    categories = set()
    try:
        if port_in_use(args.port):
            return dict(row, status="port_in_use")
        with tempfile.TemporaryDirectory(prefix=".omlx-", dir=QUALITY_ROOT) as work:
            command = start_reference(model, args.port, Path(work))
            with server(command, args.port, "omlx", categories) as (proc, memory):
                name = model_alias(proc, args.port)
                if name is None:
                    row.update(status="startup_error", server_exit=proc.poll())
                else:
                    row.update(completion(args.port, name, fixture, args.timeout))
                memory.sample()
                row["memory"] = dict(memory.values)
    except (OSError, http.client.HTTPException) as error:
        row.update(status="transport_error", error_kind=type(error).__name__)
    if categories:
        row["diagnostic_categories"] = sorted(categories)
    return row


def native_scores(raw, fixture):
    """Keep only the scalar outcome schema from the pipe-only native checker."""
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("status") != "scored" or data.get("case") != "text":
            return {"status": "invalid_response"}
        slots = data["slot_correct"]
        if (not isinstance(slots, list) or len(slots) != len(fixture.probes)
                or any(type(item) is not bool for item in slots)
                or type(data["strict_format"]) is not bool):
            return {"status": "invalid_response"}
    except (ValueError, TypeError, KeyError):
        return {"status": "invalid_response"}
    observed = safe_count(data.get("runtime_prompt_tokens"))
    if observed != fixture.metadata["input_tokens"]:
        return {"status": "token_count_mismatch", "runtime_prompt_tokens": observed}
    return {
        "status": "scored",
        "runtime_prompt_tokens": observed,
        "generated_tokens": safe_count(data.get("generated_tokens")),
        "score": {"strict_format": data["strict_format"], "correct": sum(slots), "total": len(slots),
                  "probes": {probe.label: "correct" if ok else "wrong_value"
                             for probe, ok in zip(fixture.probes, slots)}},
    }


def run_native(model, fixture, source, args):
    row = {"runtime": runtime_info("vesperforge", args.native_exec),
           "native_protocol": args.native_protocol}
    ids = source.encode(fixture.prompt).ids
    if len(ids) != fixture.metadata["input_tokens"]:
        raise ValueError("native input count changed during tokenization")
    if args.native_protocol == "scores":
        command = [args.native_exec, "--model", model]
        payload = {"cases": [{"kind": "text", "input_ids": ids,
                              "expected": [item.current for item in fixture.probes],
                              "image_paths": [], "eos_ids": eos_ids(model, source)}]}
    else:
        command = [args.native_exec, "--quality-probe", model, str(OUTPUT_BUDGET)]
        payload = ids
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    start = time.monotonic()
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            memory = Footprint(proc.pid)
            memory.thread.start()
            try:
                raw, err = proc.communicate(input=data, timeout=args.timeout)
                if proc.returncode:
                    row.update(status="native_error", exit_code=proc.returncode,
                               category=masked_error(err[:4096].decode(errors="replace")))
                elif args.native_protocol == "scores":
                    row.update(native_scores(raw, fixture))
                else:
                    row.update(score_native(raw, fixture, source))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                row.update(status="timeout")
            finally:
                memory.stop.set()
                memory.thread.join(timeout=3)
                terminate(proc)
                row["memory"] = dict(memory.values)
    except OSError as error:
        row.update(status="transport_error", error_kind=type(error).__name__)
    row["wall_seconds"] = round(time.monotonic() - start, 3)
    return row


def imported_reference(row, fixture, memory):
    result = {key: safe_count(row.get(key)) for key in
              ("runtime_prompt_tokens", "generated_tokens", "cached_tokens", "http_status")}
    status = row.get("status")
    known = ("scored", "request_error", "transport_error", "token_count_mismatch",
             "cached_input", "invalid_response", "missing_text", "startup_error")
    if status not in known:
        raise ValueError("reference receipt has an unknown status")
    result["status"] = status
    wall = row.get("wall_seconds")
    if type(wall) in (int, float) and 0 <= wall < 1_000_000:
        result["wall_seconds"] = wall
    result["runtime"] = runtime_info("omlx")
    result["memory"] = {
        key: value for key, value in memory.items()
        if key in ("sampled_resident_peak_bytes", "lifetime_physical_footprint_peak_bytes",
                   "device_memory_peak_bytes", "metal_memory_peak_bytes", "gpu_memory_peak_bytes")
        and safe_count(value) is not None
    }
    if status != "scored":
        return result
    if result["runtime_prompt_tokens"] != fixture.metadata["input_tokens"]:
        raise ValueError("reference receipt token count differs from the fixture")
    score = row["score"]
    labels = {probe.label for probe in fixture.probes}
    outcomes = score["probes"]
    expected_outcomes = {"correct", "retired_decoy", "near_key_decoy", "missed_present_key",
                         "wrong_value", "unscorable_format"}
    if (set(outcomes) != labels or any(item not in expected_outcomes for item in outcomes.values())
            or type(score["strict_format"]) is not bool or score["total"] != len(labels)
            or score["correct"] != sum(item == "correct" for item in outcomes.values())):
        raise ValueError("reference receipt has invalid retrieval metrics")
    result["score"] = {"strict_format": score["strict_format"], "total": score["total"],
                       "correct": score["correct"], "probes": outcomes}
    return result


def ingest_receipt(args, fixture, cells):
    path = args.receipt.resolve()
    contents = path.read_bytes()
    receipt = json.loads(contents)
    if receipt["status"] != "complete" or receipt["fixture"] != fixture.metadata:
        raise ValueError("receipt is incomplete or uses a different fixture or checkpoint")
    binary = args.native_exec or path.parent / "vesperforge-check"
    native_runtime = runtime_info("vesperforge", binary)
    if native_runtime["launcher_sha256"] != receipt["native_binary_sha256"]:
        raise ValueError("receipt uses a different native binary")
    native_data = receipt["native"]["text"]
    native = native_scores(json.dumps(dict(native_data, case="text")), fixture)
    if native["status"] == "invalid_response" and native_data.get("status") == "error":
        native = {"status": "native_error", "exit_code": safe_count(receipt.get("native_exit"))}
    native["runtime"] = native_runtime
    for key in ("pp_seconds", "tg_seconds"):
        value = native_data.get(key)
        if type(value) in (int, float) and 0 <= value < 1_000_000:
            native[key] = value
    baseline = imported_reference(receipt["omlx"]["text"], fixture, receipt.get("omlx_memory", {}))
    source = {"path": str(path), "sha256": digest(contents)}
    for engine, result in (("vesperforge", native), ("omlx", baseline)):
        if engine not in cells:
            cells[engine] = dict(result, receipt=source)


def compare(cells):
    if any(engine not in cells for engine in ("vesperforge", "omlx")):
        return {"status": "pending_pair"}
    native, reference = cells["vesperforge"], cells["omlx"]
    if native["status"] != "scored" or reference["status"] != "scored":
        return {"status": "incomplete_pair",
                "native": native["status"], "reference": reference["status"]}
    results = {}
    for label, native_result in native["score"]["probes"].items():
        reference_result = reference["score"]["probes"][label]
        results[label] = {"vesperforge": native_result == "correct", "omlx": reference_result == "correct"}
    return {
        "status": "scored",
        "vesperforge": native["score"]["correct"],
        "omlx": reference["score"]["correct"],
        "positions": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fixtures", "run", "ingest"))
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--engine", choices=("omlx", "vesperforge", "both"))
    parser.add_argument("--native-exec", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--native-protocol", choices=("scores", "ids"), default="scores")
    parser.add_argument("--port", type=int, default=18567)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.action == "ingest" and (not args.model or not args.receipt):
        parser.error("ingest requires --model and --receipt")
    if args.action == "run":
        if not args.model or not args.engine:
            parser.error("run requires --model and --engine")
        if args.engine in ("vesperforge", "both"):
            if not args.native_exec:
                parser.error("a native run requires --native-exec")
            args.native_exec = args.native_exec.expanduser().resolve()
    fixtures, sources = build_matrix()
    metadata = {name: fixture.metadata for name, fixture in fixtures.items()}
    QUALITY_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = QUALITY_ROOT / "report.json"
    with (QUALITY_ROOT / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another 64K quality command owns the report lock")
        if report_path.exists():
            report = json.loads(report_path.read_bytes())
            changed = {name for name in MODELS if report["fixtures"].get(name) != metadata[name]}
            if changed:
                if args.action != "fixtures" or any(report["results"][name] for name in changed):
                    parser.error("checkpoint or prompt identity differs from the existing 64K acceptance")
                for name in changed:
                    report["fixtures"][name] = metadata[name]
                save(report_path, report)
        else:
            report = {
                "protocol": "original_tool_record_lookup",
                "context": CONTEXT,
                "decode_limit": OUTPUT_BUDGET,
                "temperature": 0,
                "fixtures": metadata,
                "results": {name: {} for name in MODELS},
                "comparisons": {name: {"status": "pending_pair"} for name in MODELS},
            }
            save(report_path, report)
        print(f"Report {report_path}", flush=True)
        if args.action == "fixtures":
            return 0

        cells = report["results"][args.model]
        fixture, source, checkpoint = fixtures[args.model], sources[args.model], MODELS[args.model]
        if args.action == "ingest":
            ingest_receipt(args, fixture, cells)
            report["comparisons"][args.model] = compare(cells)
            report["updated_utc"] = datetime.now(timezone.utc).isoformat()
            save(report_path, report)
            print(f"ingested {args.model} from score-only receipt")
            return 0
        engines = ("vesperforge", "omlx") if args.engine == "both" else (args.engine,)
        for engine in engines:
            if engine in cells:
                print(f"skip recorded {args.model} {engine}", flush=True)
                continue
            print(f"start {args.model} {engine} {fixture.metadata['input_tokens']} tokens", flush=True)
            row = (run_native(checkpoint, fixture, source, args) if engine == "vesperforge"
                   else run_reference(checkpoint, fixture, args))
            cells[engine] = row
            report["comparisons"][args.model] = compare(cells)
            report["updated_utc"] = datetime.now(timezone.utc).isoformat()
            save(report_path, report)
            quality = row.get("score", {})
            print(f"{args.model} {engine} {row['status']} "
                  f"{quality.get('correct', '-')}/{quality.get('total', '-')}", flush=True)
        return 0 if all(cells[engine]["status"] == "scored" for engine in engines) else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGHUP, handle_signal)
    raise SystemExit(main())
