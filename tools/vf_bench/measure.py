"""Build release commands and read their measured metrics."""

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
import re
import tempfile
import time

from tools import bench_guard
from tools.vf_bench.release import clean_env, owned_directory


@dataclass(frozen=True)
class ImageProfile:
    model: str
    steps: int
    flags: tuple[str, ...] = ()
    use_cli_schedule: bool = False


IMAGES = {
    "moss": ImageProfile("moss-image", 50, ("--cfg", "3.0", "--shift", "5.0", "--precision", "auto")),
    "anima-turbo": ImageProfile("anima", 10, ("--cfg", "1.0", "--shift", "3.0")),
    "anima-base": ImageProfile("anima", 30, ("--cfg", "4.0", "--shift", "3.0")),
    "minimax-h3-image": ImageProfile("minimax-h3-image", 6, use_cli_schedule=True),
    "krea2": ImageProfile("krea2", 8, ("--cfg", "1.0", "--variant", "turbo")),
}
TEXT_FLAGS = ("--precision", "auto")
IMAGE_SEED = 42
IMAGE_SAMPLER = "euler"
IMAGE_FLAGS = ("--seed", str(IMAGE_SEED))
IMAGE_SCHEDULE_FLAGS = ("--sampler", IMAGE_SAMPLER)
OFFICIAL_OUTPUT_TOKENS = 128
WARMUP_TOKENS = {1: 16, 4: 4}
WARMUP_PROMPT = (
    "Reply with a short greeting. "
    + "Warm up the prefill and decode kernels with a steady block of plain English words. " * 12
).strip()
TEXT_TIMEOUT = 7200
IMAGE_TIMEOUT = 1200


@dataclass(frozen=True)
class Cell:
    streams: int
    stop: str

    @property
    def name(self):
        return f"{self.streams}:{self.stop}"


MOSS_QUEUE_CELL = Cell(4, "1024×1024")
MOSS_QUEUE_MODE = "serial_model_reuse"
MOSS_QUEUE_SEEDS = (42, 43, 44, 45)
# Starting in v0.0.81, rotated 8-bit MOSS checkpoints also take the BF16 paired-attention route, so `auto`
# reports `auto` across all panels.
MOSS_USED_PRECISION = {}
MOSS_APPROXIMATION_COUNTERS = (
    "cached_steps", "probe_fallbacks", "nonfinite_fallbacks",
)
# Raise this when check_moss_run changes, so a resumed receipt never keeps cells that passed other rules.
MOSS_ADMISSION_VERSION = 3


def cell_plan(panel, series):
    stops = panel["stops"]
    targets = panel["streamTargets"] if series == "vf" else (panel.get("seriesTargets") or {}).get(series)
    explicit = ((panel.get("seriesStops") or {}).get(series) or {})
    cells = []
    # Match benchmarks/view.mjs seriesStops, including empty overrides and missing targets.
    for width in (1, 4):
        key = str(width)
        selected = explicit.get(key)
        if selected is None:
            upper = targets.get(key) if targets is not None else None
            selected = stops[:stops.index(upper) + 1] if upper in stops else []
        cells.extend(Cell(width, stop) for stop in selected)
    return cells


def select_cells(plan, selection):
    if selection is not None:
        names = [item.strip().replace("x", "×") for item in selection.split(",")]
        by_name = {cell.name: cell for cell in plan}
        if len(set(names)) != len(names) or any(name not in by_name for name in names):
            raise ValueError("Choose unique catalog cells in WIDTH:STOP format, separated by commas")
        plan = [by_name[name] for name in names]
    if not plan:
        raise ValueError("The benchmark plan is empty for this model and series")
    return plan


def text_token_ranges(catalog, panel, series, plan):
    ranges = catalog.get("promptTokenRanges")
    fixed = panel.get("fixedInputTokens", {}) if series == "vf" else {}
    if not isinstance(ranges, dict) or not isinstance(fixed, dict):
        raise ValueError("Catalog text benchmarks need valid prompt token ranges")
    effective = {}
    for stop in dict.fromkeys(cell.stop for cell in plan):
        bounds = ranges.get(stop)
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(count) is not int or count < 1 for count in bounds)
                or bounds[0] > bounds[1]):
            raise ValueError(f"Catalog needs a valid prompt token range for {stop}")
        if stop in fixed:
            count = fixed[stop]
            if type(count) is not int or count < 1:
                raise ValueError(f"Catalog has an invalid fixed input token count for {stop}")
            bounds = [count, count]
        effective[stop] = tuple(bounds)
    return effective


def check_input_tokens(count, bounds, request):
    lower, upper = bounds
    if type(count) is not int or not lower <= count <= upper:
        actual = count if type(count) is int else "invalid"
        expected = str(lower) if lower == upper else f"{lower} to {upper}"
        raise ValueError(f"Request {request} has {actual} input tokens. Expected {expected}")


def request_rows(fixtures, cell, max_tokens, input_range):
    path = fixtures / cell.stop / f"w{cell.streams}.jsonl"
    try:
        source = path.open(encoding="utf-8")
        exact = True
    except FileNotFoundError:
        path = fixtures / f"{cell.stop}.jsonl"
        source = path.open(encoding="utf-8")
        exact = False
    with source:
        rows = []
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get("warmup") is True:
                continue
            rows.append(row)
    if len(rows) < cell.streams or exact and len(rows) != cell.streams:
        raise ValueError(f"Cell {cell.name} needs {cell.streams} measured fixture rows in {path}")
    rows = rows[:cell.streams]
    # Matching greedy lanes finish the warm-up batch together before measured admission.
    warmups = [
        {"id": f"warmup-{index}", "warmup": True, "max_tokens": WARMUP_TOKENS[cell.streams],
         "prompt": WARMUP_PROMPT, "ignore_eos": True}
        for index in range(cell.streams)
    ]
    requests = []
    prompts = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or ("prompt" in row) == ("prompt_ids" in row):
            raise ValueError("Each fixture row must provide one prompt or prompt_ids")
        if "prompt" in row:
            prompt = row["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Fixture prompt must contain text")
            identity = prompt.strip()
            field = "prompt"
        else:
            prompt = row["prompt_ids"]
            if not isinstance(prompt, list) or not prompt or not all(
                type(token) is int and 0 <= token < 2**32 for token in prompt
            ):
                raise ValueError("Fixture prompt_ids must contain unsigned token IDs")
            check_input_tokens(len(prompt), input_range, f"{cell.name} measured-{index}")
            identity = tuple(prompt)
            field = "prompt_ids"
        if identity in prompts:
            raise ValueError("Measured prompts must be distinct")
        prompts.add(identity)
        requests.append({
            "id": f"measured-{index}", field: prompt,
            "max_tokens": max_tokens, "ignore_eos": True,
        })
    return warmups + requests


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def text_output(output, requests):
    expected = {row["id"]: row.get("warmup", False) for row in requests}
    rows = {}
    summary = None
    for line in output:
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or summary is not None:
            raise ValueError("Text CLI returned malformed JSONL or data after its summary")
        if record.get("type") == "summary":
            summary = record
        elif record.get("type") == "request":
            identifier = record.get("id")
            if (not isinstance(identifier, str) or identifier not in expected or identifier in rows
                    or record.get("warmup", False) is not expected[identifier]
                    or record.get("status") != "completed"):
                raise ValueError("Text CLI returned a failed or unexpected request")
            rows[identifier] = record
        else:
            raise ValueError("Text CLI returned an unexpected JSONL record")
    if (summary is None or type(summary.get("failed")) is not int or summary["failed"] != 0
            or type(summary.get("completed")) is not int or summary["completed"] != len(expected)
            or set(rows) != set(expected)):
        raise ValueError("Text CLI did not report a complete successful batch")
    return summary, [rows[identifier] for identifier, warmup in expected.items() if not warmup]


def text_result(summary, rows, memory, max_tokens):
    admission, first, last, inputs, outputs = [], [], [], [], []
    for row in rows:
        times = [row.get(name) for name in ("admitted_s", "first_token_s", "last_token_s")]
        n_in, n_out = row.get("input_tokens"), row.get("output_tokens")
        if (not all(map(nonnegative, times)) or not times[0] <= times[1] < times[2]
                or type(n_in) is not int or n_in < 1):
            raise ValueError("Text CLI returned invalid timed request metrics")
        if type(n_out) is not int or n_out != max_tokens:
            actual = n_out if type(n_out) is int else "invalid"
            raise ValueError(f"Timed request {row['id']} generated {actual} of {max_tokens} required tokens")
        entered, started, ended = times
        admission.append(entered)
        first.append(started)
        last.append(ended)
        inputs.append(n_in)
        outputs.append(n_out)
    t0 = min(admission)
    return {
        "metrics": {
            "prefill": bench_guard.prefill_tok_s(sum(inputs), t0, max(first)),
            "decode": bench_guard.decode_union_tok_s(sum(count - 1 for count in outputs), zip(first, last)),
            "memory": memory,
            "tg_active": summary.get("timed_native_tg_active"),
            "e2e": max(last) - t0,
            "ttft_min": min(first) - t0,
            "ttft_max": max(first) - t0,
        },
        "inputTokens": inputs,
        "outputTokens": outputs,
    }


def moss_queue_rows(record, outputs):
    images = record.get("images")
    batch_size = record.get("batch_size")
    if (record.get("mode") != MOSS_QUEUE_MODE or type(batch_size) is not int or batch_size != 1
            or not isinstance(images, list) or len(images) != len(outputs)):
        raise ValueError("Image CLI did not report the planned serial queue")
    for index, (image, output) in enumerate(zip(images, outputs), 1):
        if (not isinstance(image, dict) or image.get("output") != str(output)
                or not positive(image.get("seconds"))):
            raise ValueError(f"Image CLI did not report the planned queue image {index}")
    return images


def check_moss_run(record, rows, seeds, profile, used_precision):
    """Reject a single image or a queue that left the official schedule or precision."""
    flags = dict(zip(profile.flags[::2], profile.flags[1::2]))
    for name in ("cfg", "shift"):
        if record.get(name) != float(flags[f"--{name}"]):
            raise ValueError(f"MOSS run did not use the planned {name}")
    if (record.get("fast_cache_delta", False) is not None
            or type(record.get("d1c_fp32_edge_steps")) is not int or record["d1c_fp32_edge_steps"] != 0
            or record.get("loras")):
        raise ValueError("MOSS run enabled an approximation or adapter")
    precision = {"requested": flags["--precision"], "used": used_precision}
    if record.get("precision") != precision:
        raise ValueError(f"MOSS run did not report the planned precision {precision}")
    for index, (row, seed) in enumerate(zip(rows, seeds, strict=True), 1):
        if type(row.get("seed")) is not int or row["seed"] != seed:
            raise ValueError(f"MOSS image {index} did not use seed {seed}")
        if row.get("precision") != precision:
            raise ValueError(f"MOSS image {index} did not report the planned precision {precision}")
        if type(row.get("full_steps")) is not int or row["full_steps"] != profile.steps:
            raise ValueError(f"MOSS image {index} did not run all {profile.steps} denoising steps")
        for name in MOSS_APPROXIMATION_COUNTERS:
            if type(row.get(name)) is not int or row[name] != 0:
                raise ValueError(f"MOSS image {index} did not report zero {name}")


def image_metrics(record, cell, profile, outputs, memory, *, series, machine):
    width, height = map(int, cell.stop.split("×"))
    if (not isinstance(record, dict)
            or (record.get("model"), record.get("width"), record.get("height"), record.get("steps"))
            != (profile.model, width, height, profile.steps)):
        raise ValueError("Image CLI receipt does not match the planned model, size and steps")
    if not profile.use_cli_schedule and record.get("sampler") != IMAGE_SAMPLER:
        raise ValueError(f"Image CLI did not use the planned {IMAGE_SAMPLER} sampler")
    if profile.model == "moss-image":
        single = cell.streams == 1
        rows = (record,) if single else moss_queue_rows(record, outputs)
        seeds = (IMAGE_SEED,) if single else MOSS_QUEUE_SEEDS
        check_moss_run(record, rows, seeds, profile, MOSS_USED_PRECISION.get(machine, "auto"))
    if profile.model == "krea2":
        quantized = record.get("quantized_dit_layers")
        if (type(quantized) is not int or quantized < 0
                or (quantized > 0) != (series == "vf")):
            raise ValueError("Krea 2 weights do not match the planned benchmark series")
    seconds = record.get("seconds")
    if not positive(seconds):
        raise ValueError("Image CLI returned an invalid duration")
    for output in outputs:
        with output.open("rb") as png:
            if png.read(8) != b"\x89PNG\r\n\x1a\n" or not png.read(1):
                raise ValueError("Image CLI did not produce a nonempty PNG")
    return {"seconds": seconds / cell.streams, "memory": memory}


def guard_measurement(report, internal, cap, *, require_swap=False):
    default_swap = None if require_swap else 0
    internal_swap = internal.get("swap_increase_bytes", default_swap)
    internal_peak = internal.get("physical_peak_bytes", 0)
    if (type(internal_swap) is not int or internal_swap < 0 or
            type(internal_peak) is not int or internal_peak < 0):
        raise ValueError("CLI returned invalid internal memory counters")
    if not nonnegative(report.peak_phys_footprint_gib) or not math.isfinite(report.swap_delta_mib):
        raise ValueError("Host returned invalid memory counters")
    memory = max(report.peak_phys_footprint_gib, internal_peak / 2**30)
    swap = max(report.swap_delta_mib, internal_swap / 2**20)
    if not bench_guard.check_memory_guard(memory, swap, max_phys_footprint_gib=cap)[0]:
        raise RuntimeError("Cell violated its memory or swap guard")
    if memory <= 0:
        raise RuntimeError("Cell has no recorded physical footprint")
    return memory


TEXT_ERROR_REASONS = frozenset({
    "context_limit", "decode", "detokenize", "grammar", "invalid_or_duplicate_request",
    "invalid_request", "mtp", "non_finite", "output_grammar", "output_schema", "precision_plan",
    "prefill", "prompt_render", "prompt_tokens", "request_json", "rewind", "sampling", "tools",
})
CONTEXT_LIMIT = re.compile(r"(?:exceeds --context-length \(|context length must be within 1\.\.=)([0-9]{1,12})(?![0-9])")


def text_failure_details(stdout, requests):
    known = {request["id"] for request in requests}
    details = []
    for line in stdout:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("type") != "request" or row.get("status") != "error":
            continue
        identifier = row.get("id")
        if not isinstance(identifier, str) or identifier not in known:
            identifier = "unknown"
        reason = row.get("stop_reason")
        if not isinstance(reason, str) or reason not in TEXT_ERROR_REASONS:
            reason = "unknown"
        diagnostic = f"Request {identifier} failed with {reason}"
        detail = row.get("error_detail")
        if reason == "context_limit" and isinstance(detail, str):
            limit = CONTEXT_LIMIT.search(detail)
            if limit:
                diagnostic += f". Context limit {limit[1]} tokens"
        details.append(diagnostic)
    return details


def run_guarded_output(command, scratch, lock_fd, cap, timeout, parse, *, diagnose=None):
    log = scratch / "stderr.log"
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace", dir=scratch) as stdout,
        log.open("w+b") as stderr,
    ):
        try:
            started = time.monotonic()
            report = bench_guard.run_guarded(
                command, max_phys_footprint_gib=cap, timeout_s=timeout, stdout=stdout,
                stderr=stderr, env=clean_env(), pass_fds=(lock_fd,),
            )
            wall = time.monotonic() - started
            if report.violations:
                raise RuntimeError("Benchmark guard stopped the cell. " + ". ".join(report.violations))
            if report.returncode:
                raise RuntimeError(f"Benchmark CLI exited with code {report.returncode}")
            stdout.seek(0)
            return wall, parse(stdout, report)
        except (OSError, RuntimeError, ValueError) as error:
            offset = max(0, stderr.seek(0, os.SEEK_END) - 4096)
            stderr.seek(offset)
            lines = [line for line in stderr.read().decode("utf-8", errors="replace").splitlines() if line.strip()]
            tail = lines[-5:]
            if diagnose is not None:
                stdout.seek(0)
                details = diagnose(stdout)
                if details:
                    stderr.seek(0, os.SEEK_END)
                    stderr.write(("\n" + "\n".join(details) + "\n").encode("utf-8"))
                    tail += details
            message = "\n".join([str(error), f"Benchmark stderr is in {log}", *tail])
            raise RuntimeError(message) from error


def measure_text(binary, model, requests, scratch, lock_fd, cap, max_tokens, quant_cache, *, warm_only=False):
    request_file = scratch / "requests.jsonl"
    request_file.write_text("".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8")
    width = 1 if warm_only else len(requests) // 2
    command = [
        str(binary), "--model", str(model), "--requests", str(request_file),
        "--streams", str(width), *TEXT_FLAGS,
    ]
    if quant_cache is not None:
        command.extend(("--quant-cache", str(quant_cache)))

    def parse(output, report):
        summary, rows = text_output(output, requests)
        memory = guard_measurement(report, summary, cap, require_swap=True)
        if warm_only:
            if type(rows[0].get("output_tokens")) is not int or rows[0]["output_tokens"] != 1:
                raise ValueError("GGUF warm-up did not generate one token")
            return None
        return text_result(summary, rows, memory, max_tokens)

    try:
        wall, result = run_guarded_output(
            command, scratch, lock_fd, cap, TEXT_TIMEOUT, parse,
            diagnose=lambda stdout: text_failure_details(stdout, requests),
        )
        return result, wall
    finally:
        request_file.unlink(missing_ok=True)


def measure_image(
    binary, model, profile, cell, prompt, scratch, lock_fd, cap, *, series, machine,
    transformer=None, text_encoder=None, vae=None, tokenizer=None,
):
    with ExitStack() as cleanup:
        if cell.streams == 1:
            image_path = scratch / "image.png"
            prompt_file = scratch / "prompt.txt"
            outputs = (image_path,)
            output_flags = ("--output", str(image_path))
            seed_flags = IMAGE_FLAGS
            for path in (image_path, prompt_file):
                cleanup.callback(path.unlink, missing_ok=True)
        else:
            staging = cleanup.enter_context(owned_directory(scratch, "queue-"))
            prompt_file = staging / "prompt.txt"
            queue_file = staging / "queue.json"
            outputs = tuple(staging / f"image-{index}.png" for index in range(1, cell.streams + 1))
            queue_file.write_text(json.dumps([
                {"output": str(output), "seed": seed} for output, seed in zip(outputs, MOSS_QUEUE_SEEDS)
            ]), encoding="utf-8")
            output_flags = ("--queue", str(queue_file))
            seed_flags = ()
        prompt_file.write_text(prompt, encoding="utf-8")
        width, height = cell.stop.split("×")
        component_flags = []
        for flag, value in (
            ("--transformer", transformer),
            ("--text-encoder", text_encoder),
            ("--vae", vae),
            ("--tokenizer", tokenizer),
        ):
            if value is not None:
                component_flags.extend((flag, str(value)))
        command = [
            str(binary), "--model", str(model), *component_flags, "--prompt-file", str(prompt_file),
            *output_flags, "--width", width, "--height", height, *profile.flags, *seed_flags,
        ]
        if binary.name == "vesperforge":
            command.insert(1, "image")
        if not profile.use_cli_schedule:
            command.extend(("--steps", str(profile.steps), *IMAGE_SCHEDULE_FLAGS))

        def parse(output, report):
            record = json.load(output)
            if not isinstance(record, dict):
                raise ValueError("Image CLI returned an invalid receipt")
            memory = guard_measurement(report, record, cap)
            return image_metrics(record, cell, profile, outputs, memory, series=series, machine=machine)

        wall, metrics = run_guarded_output(command, scratch, lock_fd, cap, IMAGE_TIMEOUT, parse)
        return metrics, wall
