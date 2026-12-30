"""Run release benchmarks and pass receipts to the repository projector."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.vf_bench import host, measure
from tools.vf_bench.receipt import Content, PUBLIC_ID, Receipt, check_public, digest
from tools.vf_bench.release import fetch_release, owned_directory, sha256_model_file, validate_release


MACHINES = ("auto", "m5-ultra", "m5-max", "m5-pro", "m6")
SERIES = ("vf", "vf_gguf", "vf_bf16")
HF_REPO_ID = re.compile(r"\w(?:[\w.-]*\w)?/\w(?:[\w.-]*\w)?", re.ASCII)
RELEASE_SCOPE = ("machine", "model", "series")
LOAD_SETTLE_S = 90
LOCAL_ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError, tarfile.TarError)


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))


def catalog_at(repo):
    return json.loads((repo / "benchmarks" / "catalog.json").read_text(encoding="utf-8"))


def preflight(args):
    machine, hardware = host.detect_machine(catalog_at(args.repo), args.machine)
    endpoint = host.online_omlx(args.omlx_url)
    load, names = host.dev_state(ignored_pid=host.omlx_pid(endpoint))
    if endpoint is not None:
        host.idle_omlx_status(endpoint)
    competing = host.competitors(names)
    busy = load >= args.max_load or bool(competing)
    emit({"status": "YIELD_TO_DEV" if busy else "READY", "machine": machine["id"], **hardware,
          "abortGiB": machine["abortGiB"], "load1": load, "maxLoad": args.max_load,
          "competitors": competing, "omlx": "online" if endpoint else "offline"})
    return 2 if busy else 0


def fetch(args):
    validate_release(args.release, args.expected_tar_sha256)
    destination = args.out_dir.resolve()
    with owned_directory(destination, f"{args.release}-", keep=True) as staging:
        package = fetch_release(args.release, args.expected_tar_sha256, staging)
        emit({"root": str(package.root), "cache_dir": str(staging), "version": package.version,
              "tarball_sha256": package.tarball_sha256, "binary_sha256": package.binary_sha256})
    return 0


def project(repo, script, *options):
    command = ["node", str(repo.resolve() / "benchmarks" / f"{script}.mjs"), *map(str, options)]
    return subprocess.run(command, cwd=repo, timeout=120).returncode


def ingest(repo, receipt, *, sync=False, expected=None, force=False):
    options = [receipt.absolute()]
    if sync:
        options.append("--sync-docs")
    if expected is not None:
        options.extend(("--expected-prev", expected))
    if force:
        options.append("--force")
    return project(repo, "ingest", *options)


def gguf_shard_paths(path):
    numbered, separator, total = path.stem.rpartition("-of-")
    base, dash, number = numbered.rpartition("-")
    if not separator or not dash or any(len(os.fsencode(part)) != 5 for part in (number, total)):
        return (path,)
    if not all(re.fullmatch(r"\+?[0-9]+", part) for part in (number, total)):
        raise ValueError("Invalid GGUF shard filename")
    index, count = int(number), int(total)
    if not 1 <= index <= count <= 65535:
        raise ValueError("Invalid GGUF shard filename")
    if count == 1:
        return (path,)
    return tuple(path.with_name(f"{base}-{i:05}-of-{count:05}{path.suffix}") for i in range(1, count + 1))


def gguf_paths(path):
    if path.is_dir():
        entries = sorted(entry for entry in path.resolve().iterdir() if entry.suffix.lower() == ".gguf")
        if not entries:
            raise ValueError("Pass a GGUF file or a directory with one GGUF checkpoint")
        paths = gguf_shard_paths(entries[0])
        if set(entries).difference(paths):
            raise ValueError("GGUF directory has multiple checkpoints. Pass a file from one checkpoint")
    else:
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ValueError("Pass a GGUF file or a directory with one GGUF checkpoint")
        # Keep the filename used by the engine, including links to a weight cache.
        paths = gguf_shard_paths(path.parent.resolve(strict=True) / path.name)
    for shard in paths:
        if not shard.is_file():
            raise ValueError(f"GGUF checkpoint is missing a regular shard file: {shard.name}")
    return paths


def model_paths(path, series, image):
    if series == "vf_gguf" and not image:
        return gguf_paths(path)
    path = path.resolve(strict=True)
    if not path.is_dir() and not (image and path.is_file()):
        raise ValueError("Pass a checkpoint directory for text models")
    return (path,)


def reject_input_output_overlap(destination, inputs):
    path = destination.resolve()
    if any(path == source or source in path.parents or path in source.parents for source in inputs):
        raise ValueError("Benchmark outputs must be outside the model, fixtures and release cache")


@contextmanager
def interruptible_run():
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def idle_cell(args, watch, *, after_cell=False):
    host.require_idle(
        args.max_load, settle_s=LOAD_SETTLE_S if after_cell else 0,
        ignored_pid=watch.pid if watch is not None else None,
    )
    def check_omlx():
        if watch is not None:
            watch.check()
        elif host.omlx_online(args.omlx_url):
            raise host.HostBusy("oMLX is running while the benchmark needs an idle host")

    check_omlx()
    yield
    check_omlx()


def measure_pending(args, package, receipt, plan, profile, model, fixtures, scratch, lock_fd, component_inputs=None):
    pending = [cell for cell in plan if not receipt.contains(cell)]
    if not pending:
        return
    extra_inputs = tuple((component_inputs or {}).values())

    with ExitStack() as stack:
        quant_cache = args.quant_cache
        if quant_cache is not None:
            quant_cache = quant_cache.resolve()
            quant_cache.mkdir(parents=True, exist_ok=True)
        elif args.series == "vf_gguf":
            quant_cache = stack.enter_context(owned_directory(scratch, "quant-"))

        watch = stack.enter_context(host.OmlxPauseGuard().paused(args.omlx_url))
        binary = package.binary(profile is not None)
        for index, cell in enumerate(pending):
            model.verify()
            for item in extra_inputs:
                item.verify()
            fixtures.verify()
            if not profile:
                requests = measure.request_rows(
                    fixtures.root, cell, args.max_tokens, receipt.input_token_ranges[cell.stop],
                )
            if index == 0 and args.series == "vf_gguf":
                warm = {"id": "conversion", "prompt": "Reply with one word.", "max_tokens": 1, "ignore_eos": True}
                with idle_cell(args, watch):
                    measure.measure_text(
                        binary, model.root, [warm], scratch, lock_fd, receipt.cap, 1, quant_cache, warm_only=True
                    )
                model.verify()
            with idle_cell(args, watch, after_cell=args.series == "vf_gguf" or index > 0):
                if profile:
                    prompt = (fixtures.root / "prompt.txt").read_text(encoding="utf-8")
                    if not prompt.strip():
                        raise ValueError("Image fixture prompt.txt must contain text")
                    metrics, wall = measure.measure_image(
                        binary, model.root, profile, cell, prompt, scratch, lock_fd, receipt.cap,
                        series=args.series, machine=receipt.identity["machine"],
                        transformer=args.transformer, text_encoder=args.text_encoder,
                        vae=args.vae, tokenizer=args.tokenizer,
                    )
                    result = {"metrics": metrics}
                else:
                    result, wall = measure.measure_text(
                        binary, model.root, requests, scratch, lock_fd, receipt.cap, args.max_tokens, quant_cache
                    )
            model.verify()
            for item in extra_inputs:
                item.verify()
            fixtures.verify()
            receipt.append(cell, result, wall)
            emit({"status": "ok", "cell": cell.name})


def run(args):
    if not args.dry_run and args.max_tokens != measure.OFFICIAL_OUTPUT_TOKENS:
        raise ValueError(f"Release benchmarks require {measure.OFFICIAL_OUTPUT_TOKENS} output tokens per request")
    if args.binary is not None and not args.dry_run:
        raise ValueError("--binary is available only with --dry-run")
    if args.release is None and args.binary is None:
        raise ValueError("Set --release to an official release tag")
    if args.binary is not None and args.release is not None:
        raise ValueError("Choose either --binary or --release")
    if args.release is None and args.expected_tar_sha256 is not None:
        raise ValueError("--expected-tar-sha256 requires --release")
    if args.release is None and args.release_cache is not None:
        raise ValueError("--release-cache requires --release")
    if args.release is not None:
        validate_release(args.release, args.expected_tar_sha256)
    if (args.sync_docs or args.allow_partial_ingest) and args.ingest_repo is None:
        raise ValueError("--sync-docs and --allow-partial-ingest require --ingest-repo")

    catalog = catalog_at(args.repo)
    hardware = None
    if args.machine == "auto":
        machine, hardware = host.detect_machine(catalog, args.machine)
    else:
        machine = next((item for item in catalog["machines"] if item["id"] == args.machine), None)
        if machine is None:
            raise ValueError("Machine is absent from the benchmark catalog")
    panel = next((item for item in machine["panels"] if item["id"] == args.model), None)
    if panel is None or not PUBLIC_ID.fullmatch(args.model):
        raise ValueError("Model is absent from the selected machine catalog")
    if args.checkpoint is not None:
        approved = panel.get("publicCheckpoints", {})
        names = approved.get(args.series) if isinstance(approved, dict) else None
        if not isinstance(names, list) or args.checkpoint not in names:
            raise ValueError("--checkpoint is not approved for the selected model and series")
    image = panel["modality"] == "image"
    profile = measure.IMAGES.get(panel["id"]) if image else None
    if image and profile is None:
        raise ValueError("The catalog image model has no release adapter")
    if image and args.quant_cache is not None:
        raise ValueError("--quant-cache applies to text models")
    component_overrides = (args.transformer, args.text_encoder, args.vae, args.tokenizer)
    if not image and any(path is not None for path in component_overrides):
        raise ValueError("--transformer, --text-encoder, --vae and --tokenizer apply to image models")
    plan = measure.cell_plan(panel, args.series)
    selected = measure.select_cells(plan, args.cells)
    moss_queue = (machine["id"] == "m5-ultra" and panel["id"] == "moss" and args.series == "vf"
                  and measure.MOSS_QUEUE_CELL in plan)
    if image and any(cell.streams != 1 and not (moss_queue and cell == measure.MOSS_QUEUE_CELL) for cell in selected):
        raise ValueError("The selected cell has no multi-image adapter")
    if args.dry_run:
        emit({"status": "DRY_RUN", "machine": machine["id"], "model": panel["id"],
              "series": args.series, "releaseTag": args.release,
              "cells": [cell.name for cell in selected], "abortGiB": machine["abortGiB"]})
        return 0

    if hardware is None:
        _, hardware = host.detect_machine(catalog, args.machine)
    input_token_ranges = None if image else measure.text_token_ranges(catalog, panel, args.series, plan)
    work = args.repo.resolve() / "target" / "vf-bench"
    out = args.out or work / f"receipt-{machine['id']}-{args.model}-{args.series}-{args.release}.json"
    models = model_paths(args.model_path, args.series, image)
    resolved_components = {}
    for name in ("transformer", "text_encoder", "vae", "tokenizer"):
        value = getattr(args, name)
        if value is not None:
            # Resolve target for content hashing and overlap checks, but keep
            # the symlink filename passed to the engine (e.g. HF snapshot links).
            resolved = value.resolve(strict=True)
            cli_path = value.parent.resolve(strict=True) / value.name
            setattr(args, name, cli_path)
            resolved_components[name] = resolved
    fixtures = args.fixtures_dir.resolve(strict=True)
    if not fixtures.is_dir():
        raise ValueError("Fixtures must be a directory")
    inputs = (
        *models,
        *(path.resolve(strict=True) for path in models),
        *resolved_components.values(),
        *(getattr(args, name) for name in resolved_components),
        fixtures,
    )
    for destination in (out, work, args.quant_cache):
        if destination is not None:
            reject_input_output_overlap(destination, inputs)

    release_cache = args.release_cache.resolve(strict=True) if args.release_cache is not None else None
    if release_cache is not None:
        if not release_cache.is_dir():
            raise ValueError("--release-cache must be a fetch-release cache directory")
        if release_cache == work or release_cache in work.parents:
            raise ValueError("The working directory must be outside the release cache")
        for destination in (out, args.quant_cache):
            if destination is not None:
                reject_input_output_overlap(destination, (release_cache,))

    with interruptible_run(), host.host_lock() as lock_fd:
        endpoint = host.online_omlx(args.omlx_url)
        host.require_idle(args.max_load, ignored_pid=host.omlx_pid(endpoint))
        model_input = Content(*models, hash_file=sha256_model_file)
        component_inputs = {
            name: Content(getattr(args, name), hash_file=sha256_model_file)
            for name in resolved_components
        }
        fixtures_input = Content(fixtures)
        with owned_directory(work, "release-", keep=not args.cleanup and release_cache is None) as download_dir:
            package = fetch_release(
                args.release, args.expected_tar_sha256, download_dir, image=image, cache=release_cache,
            )
            identity = {
                "machine": machine["id"], "model": panel["id"], "series": args.series,
                "releaseTag": args.release, "tarballSha256": package.tarball_sha256,
                "binarySha256": package.binary_sha256,
            }
            if args.checkpoint is not None:
                identity["checkpoint"] = args.checkpoint
            image_config = None
            if profile:
                image_config = {
                    "profile": asdict(profile), "flags": measure.IMAGE_FLAGS,
                    "scheduleFlags": () if profile.use_cli_schedule else measure.IMAGE_SCHEDULE_FLAGS,
                }
                if profile.model == "moss-image":
                    image_config["admissionVersion"] = measure.MOSS_ADMISSION_VERSION
                if resolved_components:
                    image_config["components"] = {
                        name: {
                            "name": getattr(args, name).name,
                            "fingerprint": component_inputs[name].fingerprint,
                        }
                        for name in resolved_components
                    }
                if moss_queue:
                    image_config["queue"] = {
                        "mode": measure.MOSS_QUEUE_MODE, "seeds": measure.MOSS_QUEUE_SEEDS,
                        "timing": {"source": "seconds", "divisor": len(measure.MOSS_QUEUE_SEEDS)},
                    }
            fingerprint = digest({
                "identity": identity, "osVersion": hardware["osVersion"],
                "weights": model_input.fingerprint, "fixtures": fixtures_input.fingerprint,
                "maxTokens": args.max_tokens, "quantCache": args.quant_cache is not None or args.series == "vf_gguf",
                "cli": image_config if profile else {
                    "flags": measure.TEXT_FLAGS, "ignoreEos": True,
                    "requiredOutputTokens": measure.OFFICIAL_OUTPUT_TOKENS,
                    "promptTokenRanges": input_token_ranges,
                    "warmupPrompt": measure.WARMUP_PROMPT, "warmupTokens": measure.WARMUP_TOKENS,
                    "ggufConversionTokens": 1 if args.series == "vf_gguf" else None,
                },
            })
            receipt = Receipt(out, identity, fingerprint, plan, input_token_ranges=input_token_ranges,
                              cap=machine["abortGiB"], overwrite=args.overwrite)
            try:
                with owned_directory(work, "run-", failure_log="stderr.log") as scratch:
                    measure_pending(
                        args, package, receipt, selected, profile, model_input, fixtures_input,
                        scratch, lock_fd, component_inputs=component_inputs,
                    )
            except LOCAL_ERRORS as error:
                if args.allow_partial_ingest and receipt.cells:
                    code = ingest(args.ingest_repo, out, sync=args.sync_docs)
                    if code:
                        raise RuntimeError(f"{error}. Partial receipt ingest failed with exit code {code}") from error
                raise
            if args.ingest_repo is not None:
                return ingest(args.ingest_repo, out, sync=args.sync_docs)
    emit({"status": "COMPLETE", "cells": len(selected)})
    return 0


def positive_load(value):
    load = float(value)
    if not math.isfinite(load) or load <= 0:
        raise argparse.ArgumentTypeError("Maximum load must be finite and positive")
    return load


def token_limit(value):
    tokens = int(value)
    if tokens < 2:
        raise argparse.ArgumentTypeError("Maximum tokens must be at least two for decode timing")
    return tokens


def checkpoint_name(value):
    if not all(HF_REPO_ID.fullmatch(repo) for repo in value.split(" + ")):
        raise argparse.ArgumentTypeError("Use full owner/repo names joined by ' + '")
    try:
        check_public(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


def arguments(argv):
    parser = argparse.ArgumentParser(prog="tools/bench", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--repo", type=Path, default=ROOT)
        command.add_argument("--machine", choices=MACHINES, default="auto")
        command.add_argument("--max-load", type=positive_load, default=4.0)
        command.add_argument(
            "--omlx-url",
            help="Loopback oMLX health URL. Set VF_BENCH_OMLX_API_KEY if status requires authentication",
        )
    fetch_parser = commands.add_parser("fetch-release", allow_abbrev=False)
    fetch_parser.add_argument("--release", required=True)
    fetch_parser.add_argument("--expected-tar-sha256", type=str.lower)
    fetch_parser.add_argument("--out-dir", type=Path, default=ROOT / "target" / "vf-bench" / "releases")

    run_parser = commands.choices["run"]
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--series", choices=SERIES, default="vf")
    run_parser.add_argument(
        "--checkpoint", type=checkpoint_name, help="Approved public Hugging Face weight source for this run",
    )
    run_parser.add_argument("--release")
    run_parser.add_argument("--expected-tar-sha256", type=str.lower)
    run_parser.add_argument("--release-cache", type=Path, help="Cache directory printed by fetch-release")
    run_parser.add_argument("--binary", type=Path)
    run_parser.add_argument("--model-path", type=Path, required=True)
    run_parser.add_argument("--transformer", type=Path)
    run_parser.add_argument("--text-encoder", type=Path)
    run_parser.add_argument("--vae", type=Path)
    run_parser.add_argument("--tokenizer", type=Path)
    run_parser.add_argument("--fixtures-dir", type=Path, required=True)
    run_parser.add_argument("--cells", help="Comma separated WIDTH:STOP entries, such as 1:8K or 1:512x512")
    run_parser.add_argument("--max-tokens", type=token_limit, default=measure.OFFICIAL_OUTPUT_TOKENS)
    run_parser.add_argument("--out", type=Path)
    run_parser.add_argument("--quant-cache", type=Path)
    run_parser.add_argument("--ingest-repo", type=Path)
    for flag in ("overwrite", "sync-docs", "allow-partial-ingest", "cleanup", "dry-run"):
        run_parser.add_argument("--" + flag, action="store_true")

    for name in ("ingest", "sync-docs", "verify", "status"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--repo", type=Path, default=ROOT)
        if name == "ingest":
            command.add_argument("receipt", type=Path)
            command.add_argument("--expected-prev")
            command.add_argument("--force", action="store_true")
            command.add_argument("--sync-docs", action="store_true")
        elif name == "sync-docs":
            command.add_argument("--check", action="store_true")
        else:
            command.add_argument("--release", required=name == "status")
            command.add_argument("--online", action="store_true")
            for field in RELEASE_SCOPE:
                command.add_argument("--" + field)
    return parser.parse_args(argv)


def main(argv=None):
    try:
        try:
            args = arguments(argv)
        except SystemExit as error:
            return 1 if error.code else 0
        if args.command == "run":
            return run(args)
        if args.command == "preflight":
            return preflight(args)
        if args.command == "fetch-release":
            return fetch(args)
        if args.command == "ingest":
            return ingest(args.repo, args.receipt, sync=args.sync_docs, expected=args.expected_prev, force=args.force)
        if args.command == "sync-docs":
            return project(args.repo, "sync-docs", *(["--check"] if args.check else []))
        options = ["status"] if args.command == "status" else []
        scope = [(field, getattr(args, field)) for field in RELEASE_SCOPE if getattr(args, field) is not None]
        if args.release == "" or args.release is None and scope:
            raise ValueError("Set --release when checking a release scope")
        if args.release is not None:
            options.extend(("--release", args.release))
        for field, value in scope:
            options.extend(("--" + field, value))
        if args.online:
            options.append("--online")
        return project(args.repo, "verify", *options)
    except host.HostBusy as error:
        emit({"status": "YIELD_TO_DEV", "reason": str(error)})
        return 2
    except KeyboardInterrupt:
        print("bench interrupted", file=sys.stderr)
        return 130
    except LOCAL_ERRORS as error:
        if isinstance(error, OSError):
            message = error.strerror or str(error)
            if error.filename is not None:
                message = f"{message}: {error.filename}"
        elif isinstance(error, subprocess.SubprocessError):
            message = "A required system command failed"
        else:
            message = str(error)
        if args.command == "preflight":
            emit({"status": "ERROR", "reason": message})
        else:
            print(f"bench: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
