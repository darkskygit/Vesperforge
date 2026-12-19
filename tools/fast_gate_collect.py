#!/usr/bin/env python3
"""Collect one width of paired evidence for fast_gate.py evaluate.

Use the same scope arguments as fast_gate.py plan-matrix. Keep workloads,
reference answers, grading rules and sampling settings in the frozen suite.
The collector sends a versioned request to vesperforge-lossy-gate. See
--help for the probe contract and --dry-run for the four batch commands.
"""

import argparse
from contextlib import redirect_stdout
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

if __package__:
    from . import fast_gate as gate
else:
    import fast_gate as gate

PROBE_FLAG = "--fast-gate-v1"
CANDIDATE_ENV = "VESPERFORGE_CANDIDATE_PLAN"
KINDS = ("comparison", "replay")
MAX_BATCH_WIDTH = 32

PROBE_HELP = """
The probe command receives one JSON object on stdin with suite_json (the
original manifest text, including fixtures) and matrix (scope, cells and arm
commands). It runs the paired cases and returns one schema v1 record per
case on stdout as JSONL. The collector supplies the scope header. Each arm
command is an argv array for the offline batch CLI. Apply its environment
changes to a copy of the probe environment, removing keys with null values.
The collector clears VESPERFORGE_, MLX_, METAL_ and MTL_ overrides before
starting the probe. DYLD_ settings are available for pinned runtime libraries.
Use the same frozen workloads across arms, including the victim schedule,
neighbor lanes, target tokens, rubric and sampling seeds. Measure route and
coverage from the engine. The probe must implement the 1-ULP logit control,
full-prefix cross-checkpoint scoring and the closed-loop tool replay. The
collector reports a missing probe when the binary lacks this command.

Run fast_gate.py evaluate --suite MANIFEST --records RECEIPT on the output.
See that command's help for the schema and certification requirements.
"""


def same_path(left, right):
    return left.resolve() == right.resolve() or (
        left.exists() and right.exists() and left.samefile(right)
    )


def validate_output(args):
    if args.out is None or args.out == "-":
        return
    if args.out == "":
        raise ValueError("--out must not be empty")
    out = Path(args.out)
    sources = (
        ("--suite", args.suite),
        ("--model", args.model),
        ("--lower-model", args.lower_model),
        ("--draft-model", args.draft_model),
        ("--vf-bin", shutil.which(args.vf_bin) or args.vf_bin),
        ("--gate-bin", shutil.which(args.gate_bin) or args.gate_bin),
    )
    for flag, source in sources:
        if source is not None and same_path(out, Path(source)):
            raise ValueError(f"--out must differ from {flag}")
    if out.is_dir():
        raise ValueError("--out must point to a file")
    if not out.parent.is_dir():
        raise ValueError("--out parent directory must exist")


def command_matrix(args, suite_data):
    for field in ("model", "lower_model", "draft_model", "vf_bin", "gate_bin"):
        if getattr(args, field) == "":
            raise ValueError(f"--{field.replace('_', '-')} must not be empty")
    if args.draft_quant is not None and args.draft_model is None:
        raise ValueError("--draft-quant requires --draft-model")
    if (args.model is not None and args.lower_model is not None
            and same_path(Path(args.model), Path(args.lower_model))):
        raise ValueError("--lower-model must point to a different checkpoint from --model")
    ladder, cells = gate.parse_suite(suite_data)
    lower = ladder[ladder.index(args.quant) + 1] if args.quant in ladder[:-1] else None
    scope = gate.validate_scope({
        "schema_version": gate.SCHEMA_VERSION,
        "model_id": args.model_id,
        "quant": args.quant,
        "quant_ladder": ladder,
        "lower_quant": lower,
        "candidate_plan": args.candidate_plan,
        "exact_W": args.width,
        "context_bucket": args.context_bucket,
        "external_draft": args.draft_model is not None,
        "commit": args.commit,
        "suite_sha256": hashlib.sha256(suite_data).hexdigest(),
        "sampling_seeds": args.seed if args.seed is not None else list(range(8)),
    }, ladder)
    if scope["exact_W"] > MAX_BATCH_WIDTH:
        raise ValueError(f"--width must be at most {MAX_BATCH_WIDTH}")
    matrix = gate.plan_matrix(scope, cells)
    if not matrix["eligible"]:
        raise ValueError(matrix.get("ineligible_reason", "W = 1 uses exact precision and has no paired receipt"))
    for name, arm in matrix["arms"].items():
        if name == "lower_quant":
            model = args.lower_model if args.lower_model is not None else "<lower-model>"
        else:
            model = args.model if args.model is not None else "<model>"
        arm["argv"] = [args.vf_bin, "--model", model, "--precision", arm["precision"],
                       "--requests", "-", "--streams", str(scope["exact_W"])]
        if args.draft_model is not None:
            draft_quant = args.draft_quant if args.draft_quant is not None else "q4"
            arm["argv"].extend(["--draft-model", args.draft_model, "--draft-quant", draft_quant])
        arm.setdefault("environment", {CANDIDATE_ENV: None})
    return matrix


def ordered_cases(matrix):
    return [
        (cell["neighbor"], kind, case)
        for cell in matrix["cells"] for kind in KINDS for case in cell[f"{kind}_case_ids"]
    ]


def planned_cases(matrix):
    return set(ordered_cases(matrix))


def run_probe(command, matrix, suite_data, case_filter=None):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("VESPERFORGE_", "MLX_", "METAL_", "MTL_"))}
    payload = {"matrix": matrix, "suite_json": suite_data.decode("utf-8")}
    if case_filter is not None:
        payload["case_filter"] = case_filter
    request = json.dumps(payload, allow_nan=False)
    request_bytes = (request + "\n").encode("utf-8")
    stderr_chunks = []
    thread_errors = []
    errors_lock = threading.Lock()

    def record_error(exc):
        with errors_lock:
            thread_errors.append(exc)

    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    ) as proc:
        def write_stdin():
            try:
                proc.stdin.write(request_bytes)
            except BrokenPipeError:
                pass
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    record_error(exc)
            except BaseException as exc:
                record_error(exc)
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                except OSError as exc:
                    if exc.errno != errno.EINVAL:
                        record_error(exc)
                except BaseException as exc:
                    record_error(exc)

        def drain_stderr():
            forward = True
            try:
                for line_bytes in iter(proc.stderr.readline, b""):
                    text = line_bytes.decode("utf-8", errors="replace")
                    stderr_chunks.append(text)
                    if forward:
                        try:
                            sys.stderr.write(text)
                            sys.stderr.flush()
                        except (BrokenPipeError, OSError, UnicodeEncodeError):
                            forward = False
            except BaseException as exc:
                record_error(exc)
            finally:
                try:
                    proc.stderr.close()
                except BaseException as exc:
                    record_error(exc)

        stdin_thread = threading.Thread(target=write_stdin, daemon=True)
        stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        stdin_thread.start()
        stderr_thread.start()
        try:
            stdout_bytes = proc.stdout.read()
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdout.close()
            stdin_thread.join()
            stderr_thread.join()
        returncode = proc.wait()
    if returncode:
        detail = "".join(stderr_chunks).strip()
        if f"unknown option {PROBE_FLAG}" in detail:
            raise ValueError(f"{command[0]} lacks {PROBE_FLAG}: the 1-ULP, cross-quantization, "
                             "route telemetry and tool replay probes are required")
        raise ValueError(f"{command[0]} exited {returncode}: {detail}")
    if thread_errors:
        raise thread_errors[0]
    stdout_text = stdout_bytes.decode("utf-8")
    for line in stdout_text.split("\n"):
        if line.strip():
            yield gate.decode_json(line)


def validate_record_row(row, scope, label):
    """Validate one paired record object and return its key and canonical JSON line."""
    row = gate.object_value(row, label)
    if "error" in row:
        raise ValueError(f"probe failed: {row['error']}")
    key, _ = gate.parse_record(row, scope)
    if "applied_plan" not in row["arms"]["candidate"]:
        raise ValueError("candidate.applied_plan must be reported, using null for an unused plan")
    return key, json.dumps(row, allow_nan=False)


def collect_row_map(matrix, rows, expected_cases=None):
    """Validate probe evidence for a full run or chunk and return a key-to-JSONL map."""
    scope = matrix["scope"]
    remaining = set(planned_cases(matrix) if expected_cases is None else expected_cases)
    collected = {}
    for index, row in enumerate(rows, 1):
        try:
            key, line = validate_record_row(row, scope, "probe row")
            if key not in remaining:
                raise ValueError(f"unexpected or duplicate case {key!r}")
            collected[key] = line
        except (OverflowError, ValueError) as error:
            raise ValueError(f"probe row {index}: {error}") from error
        remaining.remove(key)
    if remaining:
        raise ValueError(f"probe omitted {len(remaining)} cases, first {min(remaining)!r}")
    return collected


def collect_rows(matrix, rows, expected_cases=None):
    """Validate probe evidence for a full run or chunk and return JSONL record lines."""
    order = ordered_cases(matrix) if expected_cases is None else list(expected_cases)
    collected = collect_row_map(matrix, rows, expected_cases)
    return [collected[key] for key in order]


def collect(matrix, rows):
    """Validate probe evidence and retain observations for the evaluator."""
    scope = matrix["scope"]
    header = json.dumps({"scope": scope}, allow_nan=False)
    lines = [header, *collect_rows(matrix, rows)]
    return "\n".join(lines) + "\n"


def read_completed_cases(path, matrix):
    """Validate an existing partial JSONL receipt and return its completed case map."""
    raw = Path(path).read_text(encoding="utf-8")
    nonempty = [line for line in raw.split("\n") if line.strip()]
    if not nonempty:
        return {}
    header = gate.decode_json(nonempty[0])
    if not isinstance(header, dict) or set(header) != {"scope"}:
        raise ValueError("existing receipt must start with an object containing only scope")
    scope = matrix["scope"]
    if header["scope"] != scope:
        raise ValueError("existing receipt scope differs from requested matrix scope")
    planned = planned_cases(matrix)
    completed = {}
    for index, line in enumerate(nonempty[1:], 1):
        try:
            key, canonical = validate_record_row(gate.decode_json(line), scope, f"existing receipt row {index}")
            if key not in planned:
                raise ValueError(f"unexpected case {key!r}")
            if key in completed:
                raise ValueError(f"duplicate case {key!r}")
            completed[key] = canonical
        except (OverflowError, ValueError) as error:
            raise ValueError(f"existing receipt row {index}: {error}") from error
    return completed


def collect_chunked(command, matrix, suite_data, out_path, chunk_cases=None, resume=False):
    """Collect paired evidence in crash-atomic chunks with optional resume."""
    scope = matrix["scope"]
    all_cases = ordered_cases(matrix)
    completed = {}
    dest = None if out_path is None or out_path == "-" else Path(out_path)
    if resume:
        if dest is None:
            raise ValueError("--resume requires --out to name a file")
        if dest.exists():
            completed = read_completed_cases(dest, matrix)
    remaining = [case for case in all_cases if case not in completed]
    if not remaining:
        return
    step = len(remaining) if chunk_cases is None else chunk_cases
    header_line = json.dumps({"scope": scope}, allow_nan=False)
    wrote_stdout_header = False
    for start in range(0, len(remaining), step):
        chunk = remaining[start:start + step]
        case_filter = [{"neighbor": n, "kind": k, "case_id": c} for n, k, c in chunk]
        chunk_map = collect_row_map(
            matrix,
            run_probe(command, matrix, suite_data, case_filter=case_filter),
            chunk,
        )
        completed.update(chunk_map)
        if dest is None:
            if not wrote_stdout_header:
                sys.stdout.write(header_line + "\n")
                wrote_stdout_header = True
            sys.stdout.write("\n".join(chunk_map[key] for key in chunk) + "\n")
            sys.stdout.flush()
        else:
            ordered_lines = [header_line, *(completed[key] for key in all_cases if key in completed)]
            write_receipt(dest, "\n".join(ordered_lines) + "\n")


def write_receipt(path, receipt):
    if path is None or path == "-":
        sys.stdout.write(receipt)
        return
    dest = Path(path)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False)
    try:
        with tmp:
            tmp.write(receipt)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def mock_rows(matrix, reject=False):
    """Produce synthetic probe observations for the collector self-test."""
    scope = matrix["scope"]
    for neighbor, kind, case in sorted(planned_cases(matrix)):
        row = {"neighbor": neighbor, "kind": kind, "case_id": case, "arms": {}}
        if kind == "comparison":
            row["reference_tokens"] = 64
        for name, (kl, nll, speed) in zip(gate.ARMS, (
            (0, 1.0, 100), (0.125, 1.25, 110), (0.00001, 1.00002, 100), (0.025, 1.05, 120),
        )):
            arm = {
                "observed_W": scope["exact_W"],
                "observed_quant": matrix["arms"][name]["quant"],
                "observed_context_bucket": scope["context_bucket"],
                "observed_external_draft": scope["external_draft"],
                "applied_plan": "EXACT",
            }
            if name == "one_ulp":
                arm.update(ulp_perturbations=1, max_perturbation_ulp=1)
            if name == "candidate":
                arm.update(applied_plan=scope["candidate_plan"], coverage_hits=1, stock_fallback=False)
                if reject and kind == "comparison" and neighbor == "code":
                    speed = 90
            if kind == "comparison":
                arm.update(kl=kl, nll=nll, speed=speed, task_correct=True, format_ok=True,
                           sampled=["correct"] * len(scope["sampling_seeds"]))
            else:
                arm.update(tokens=100, terminated=True, turns=[
                    {"parsed": True, "args_match": True} for _ in range(gate.REPLAY_ROUNDS)
                ])
            row["arms"][name] = arm
        yield row


def self_test():
    suite_data = json.dumps({
        "quant_ladder": ["q6", "q4"],
        "cells": {neighbor: {
            "comparison_case_ids": [f"answer-{n}" for n in range(gate.MIN_P99_N)],
            "replay_case_ids": ["tools"],
        } for neighbor in gate.NEIGHBORS},
    }).encode("utf-8")
    args = argparse.Namespace(model_id="test-model", quant="q6", candidate_plan="C_TEST", width=16,
                              context_bucket=0, draft_model=None, commit="1" * 40, seed=[1, 2],
                              draft_quant=None, model="test-q6", lower_model="test-q4",
                              vf_bin="vesperforge", gate_bin="vesperforge-lossy-gate")
    matrix = command_matrix(args, suite_data)
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "suite.json"
        receipt = Path(tmp) / "receipt.jsonl"
        suite.write_bytes(suite_data)
        for expected in (True, False):
            write_receipt(receipt, collect(matrix, mock_rows(matrix, reject=not expected)))
            with redirect_stdout(io.StringIO()) as stdout:
                status = gate.main(["evaluate", "--suite", str(suite), "--records", str(receipt)])
            result = json.loads(stdout.getvalue())
            passed = result["verdict"] == "CERTIFIED"
            if passed != expected or status != int(not expected):
                raise ValueError(f"expected gate_pass={expected}, got {result['verdict']}: {result['issues']}")
            if not expected and not any("speed gain" in issue for issue in result["issues"]):
                raise ValueError(f"expected speed refusal, got {result['issues']}")
            print(f"gate_pass={passed} ({result['verdict']})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=PROBE_HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the matrix without running either binary")
    mode.add_argument("--self-test", action="store_true", help="collect and evaluate synthetic pass and fail receipts")
    parser.add_argument("--suite", help="frozen suite manifest")
    parser.add_argument("--model-id")
    parser.add_argument("--quant")
    parser.add_argument("--candidate-plan")
    parser.add_argument("--width", type=int, help=f"paired batch width (1 to {MAX_BATCH_WIDTH})")
    parser.add_argument("--context-bucket", type=int)
    parser.add_argument("--commit", help="full Git object ID of the measured engine")
    parser.add_argument("--seed", action="append", type=int, help="repeat for each sampling seed (default: 0 to 7)")
    parser.add_argument("--model")
    parser.add_argument("--lower-model", help="checkpoint at the next lower level in the suite quant_ladder")
    parser.add_argument("--draft-model", help="use this external draft in every arm")
    parser.add_argument("--draft-quant", choices=("q4", "q8", "bf16"), help="draft weight format (default: q4)")
    parser.add_argument("--vf-bin", default="vesperforge")
    parser.add_argument("--gate-bin", default="vesperforge-lossy-gate")
    parser.add_argument("--out", help="write the paired JSONL receipt to this path (default: stdout)")
    parser.add_argument("--chunk-cases", type=int, help="collect at most N cases per probe invocation and fsync each chunk")
    parser.add_argument("--resume", action="store_true", help="skip cases already recorded in --out when scope matches")
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            return self_test()
        if args.chunk_cases is not None and args.chunk_cases < 1:
            raise ValueError("--chunk-cases must be an integer >= 1")
        if args.resume and (args.out is None or args.out == "-"):
            raise ValueError("--resume requires --out to name a file")
        required = ["suite", "model_id", "quant", "candidate_plan", "width", "context_bucket", "commit"]
        if not args.dry_run:
            required.extend(["model", "lower_model"])
        missing = ["--" + field.replace("_", "-") for field in required if getattr(args, field) is None]
        if missing:
            parser.error("required arguments: " + ", ".join(missing))
        if args.suite == "":
            raise ValueError("--suite must not be empty")
        suite_data = Path(args.suite).read_bytes()
        matrix = command_matrix(args, suite_data)
        validate_output(args)
        command = [args.gate_bin, PROBE_FLAG]
        if args.dry_run:
            cases = planned_cases(matrix)
            counts = {kind: sum(case[1] == kind for case in cases) for kind in KINDS}
            print(json.dumps({"gate_command": command, "matrix": matrix, "case_counts": counts,
                              "arm_runs": len(gate.ARMS) * len(cases)}, indent=2, allow_nan=False))
            return 0
        if args.chunk_cases is not None or args.resume:
            collect_chunked(command, matrix, suite_data, args.out,
                            chunk_cases=args.chunk_cases, resume=args.resume)
        else:
            receipt = collect(matrix, run_probe(command, matrix, suite_data))
            write_receipt(args.out, receipt)
    except (ArithmeticError, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
