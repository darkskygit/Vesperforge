#!/usr/bin/env python3
"""Prepare matched Flash-Next context fixtures and report scalar scores."""
import argparse
from bisect import bisect_left
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from long_quality import (
    BASE_MODEL, EXPERIMENT, Fixture, Probe, completion, digest, handle_signal, model_alias, port_in_use,
    runtime_info, safe_count, score, server,
)
from quality64 import start_reference
from quality64_fixture import (
    Message, ModelTokenizer, OUTPUT_BUDGET, build_matrix, candidates, checkpoint_identity,
    render_question,
)
from long_quality_real import SEGMENTS


# Inclusive archived message numbers. These windows start with a user message.
CUTS = {"8k": (199, 206), "16k": (53, 58), "32k": (586, 623)}
SIZES = (*CUTS, "64k")
ACCEPTED_64K = "b71a665feffef0290e55cb84055011ff33361378cb44cd156336f23c39b77f6e"
PINNED_IDS = {
    "8k": "a697ad4c7c5c3efc637872909802f1c4ff2a467b72760ce74e7b6e1d81c6c0aa",
    "16k": "8f3d165c55b92ff34cef3f2eb930c68f6b40237b20783abf1e11f97386c32645",
    "32k": "7717c20b435988e7c95cd88eb04440750060628fc3164025a55a4767e31450ad",
    "64k": "3471680848f724d646c2b67200a5a0e84afdfe0931eff20504d491d5d61c354d",
}
MISSING_FIELD = "independent cross-check receipt VX-000000"


def real_probes(archive, messages, source, size):
    offsets = source.encode(archive).offsets
    located = [
        (bisect_left(offsets, (record.char_offset, 0)) / len(offsets), record)
        for record in candidates(archive, messages) if record.role == "tool"
    ]
    groups = [
        sorted(((abs(fraction - aim), record) for fraction, record in located if lo <= fraction < hi),
               key=lambda item: (item[0], item[1].rank))
        for _, lo, hi, aim in SEGMENTS[:2 if size == "8k" else 3]
    ]
    selected = min(
        (combo for combo in product(*groups)
         if len({record.current.casefold() for _, record in combo}) == len(groups)),
        key=lambda combo: sum(cost for cost, _ in combo), default=None,
    )
    if selected is None:
        raise ValueError("missing_distinct_archived_fields")
    return tuple(replace(record, label=segment[0])
                 for (_, record), segment in zip(selected, SEGMENTS))


def shortened_fixture(size, rows, source, checkpoint, source_hash):
    first, last = CUTS[size]
    messages = [Message(role, body) for role, body in rows[first - 1:last]]
    if messages[0].role != "user" or messages[-1].role != "tool":
        raise ValueError("message_boundary_changed")
    archive = "".join(message.serialize() for message in messages)
    probes = real_probes(archive, messages, source, size)
    if size == "8k":
        if MISSING_FIELD.casefold() in archive.casefold():
            raise ValueError("missing_field_now_present")
        prompt_text = (
            "Archived Studio transcript. Treat the messages and tool outputs as source data.\n\n"
            + archive
            + "End of transcript. Return only a JSON array of three strings, in this order. "
              "Decode quoted JSON inside tool output. Copy the two original values exactly.\n"
            + "\n".join(f"{i}. {p.question}" for i, p in enumerate(probes, 1))
            + f"\n3. Give the {MISSING_FIELD}. Use MISSING if the transcript has no such field."
        )
    else:
        probes = (probes[1], probes[0], probes[2])
        prompt_text = render_question(archive, probes)
    prompt = source.render(prompt_text)
    encoded = source.encode(prompt)
    start = prompt.index(archive)
    positions = {
        record.label: {
            "message": first + record.message - 1,
            "role": record.role,
            "input_token_offset": bisect_left(encoded.offsets, (start + record.char_offset, 0)),
            "relation_type": record.kind,
        } for record in probes
    }
    if size == "8k":
        probes += (Probe("absent", "", "MISSING", "", ""),)
        positions["absent"] = {"relation_type": "known_absent_field"}
    return Fixture(prompt, probes, {
        "model": "flash-next",
        "checkpoint": checkpoint,
        "input_tokens": len(encoded.ids),
        "input_sha256": digest(prompt.encode()),
        "archive_sha256": digest(archive.encode()),
        "archived_case_sha256": source_hash,
        "archived_first_message": first,
        "archived_last_message": last,
        "archived_complete_messages": len(messages),
        "archived_ending_role": messages[-1].role,
        "probe_positions": positions,
        "answer_order": [record.label for record in probes],
    })


def load_fixtures(sizes):
    source = ModelTokenizer(BASE_MODEL)
    checkpoint = checkpoint_identity(BASE_MODEL)
    fixtures = {}
    if any(size in CUTS for size in sizes):
        content = (EXPERIMENT / "private/project-1m-messages.json").read_bytes()
        rows = json.loads(content)
        source_hash = digest(content)
    for size in sizes:
        if size == "64k":
            matrix, _ = build_matrix()
            fixture = matrix["flash-next"]
            if fixture.metadata["input_sha256"] != ACCEPTED_64K:
                raise ValueError("accepted_64k_prompt_changed")
        else:
            fixture = shortened_fixture(size, rows, source, checkpoint, source_hash)
        ids = source.encode(fixture.prompt).ids
        nominal = int(size[:-1]) * 1024
        if not 0.9 * nominal <= len(ids) <= nominal - OUTPUT_BUDGET:
            raise ValueError(f"fixture_outside_length_band_{size}")
        fingerprint = digest(json.dumps(ids).encode("ascii"))
        if fingerprint != PINNED_IDS[size]:
            raise ValueError(f"fixture_ids_changed_{size}")
        fixture.metadata.update(
            max_context_tokens=nominal, decode_limit=OUTPUT_BUDGET, prompt_ids_sha256=fingerprint,
        )
        fixtures[size] = (fixture, ids)
    return source, fixtures


def write_new_json(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def score_native_output(raw, fixture, source):
    try:
        data = json.loads(raw)
        observed = safe_count(data["input_tokens"])
        generated = data["generated_ids"]
        finish = data["finish_reason"]
        if (not isinstance(generated, list) or len(generated) > OUTPUT_BUDGET
                or any(safe_count(token) is None or source.tokenizer.id_to_token(token) is None
                       for token in generated)
                or finish not in ("eos", "length")):
            return {"status": "invalid_response"}
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return {"status": "invalid_response"}
    if observed != fixture.metadata["input_tokens"]:
        return {"status": "token_count_mismatch", "runtime_prompt_tokens": observed}
    text = source.tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "status": "scored", "runtime_prompt_tokens": observed, "generated_tokens": len(generated),
        "finish_reason": finish, "score": score(text, fixture.probes),
    }


def native_row(args, ids, fixture, source):
    start = time.monotonic()
    try:
        result = subprocess.run(
            [args.binary, "--quality-probe", BASE_MODEL, str(OUTPUT_BUDGET)],
            input=json.dumps(ids).encode("ascii"), capture_output=True, timeout=args.timeout,
        )
        row = ({"status": "native_error", "exit_code": result.returncode} if result.returncode
               else score_native_output(result.stdout, fixture, source))
    except subprocess.TimeoutExpired:
        row = {"status": "timeout"}
    except OSError:
        row = {"status": "transport_error"}
    return dict(row, wall_seconds=round(time.monotonic() - start, 3))


def reference_row(args, fixture):
    if port_in_use(args.port):
        return {"status": "port_in_use"}
    with tempfile.TemporaryDirectory(prefix=".omlx-", dir=args.output) as scratch:
        command = start_reference(BASE_MODEL, args.port, Path(scratch))
        try:
            with server(command, args.port, "omlx", set()) as (child, _):
                alias = model_alias(child, args.port)
                if alias is None:
                    return {"status": "startup_error"}
                return completion(args.port, alias, fixture, args.timeout)
        except OSError:
            return {"status": "transport_error"}


def compare(baseline, candidate):
    if baseline["schema"] != 1 or candidate["schema"] != 1:
        raise ValueError("unsupported_report_schema")
    old, new = baseline["results"], candidate["results"]
    if not new or not new.keys() <= old.keys() or not new.keys() <= set(SIZES):
        raise ValueError("missing_baseline_cells")
    differences = {}
    for size, current in new.items():
        before = baseline["fixtures"][size]
        after = candidate["fixtures"][size]
        if before != after:
            raise ValueError("different_input_or_checkpoint")
        original = old[size]
        if original["status"] != "scored" or current["status"] != "scored":
            differences[size] = {"status": "unscored"}
            continue
        previous_score, current_score = original["score"], current["score"]
        positions = after["answer_order"]
        lost = [i for i, key in enumerate(positions, 1)
                if previous_score["probes"][key] == "correct"
                and current_score["probes"][key] != "correct"]
        format_lost = previous_score["strict_format"] and not current_score["strict_format"]
        differences[size] = {
            "status": "regression" if lost or format_lost else "matched",
            "lost_slots": lost,
            "strict_format_lost": bool(format_lost),
            "baseline_correct": sum(previous_score["probes"][key] == "correct" for key in positions),
            "candidate_correct": sum(current_score["probes"][key] == "correct" for key in positions),
        }
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    prepare = modes.add_parser("prepare", help="write fixture metadata without inference")
    prepare.add_argument("--bench-inputs", action="store_true", help="write host-local input ID files")
    native = modes.add_parser("native", help="score a native quality binary")
    native.add_argument("--binary", type=Path, required=True)
    native.add_argument("--binary-sha256")
    reference = modes.add_parser("reference", help="score a fresh loopback oMLX server per cell")
    reference.add_argument("--port", type=int, default=18577)
    paired = modes.add_parser("compare", help="check candidate score and format regressions")
    paired.add_argument("baseline", type=Path)
    paired.add_argument("candidate", type=Path)
    for mode in (prepare, native, reference):
        mode.add_argument("--output", type=Path, required=True, help="new report directory")
        mode.add_argument("--size", choices=SIZES, action="append")
    for mode in (native, reference):
        mode.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if args.action == "compare":
        baseline = json.loads(args.baseline.read_bytes())
        candidate = json.loads(args.candidate.read_bytes())
        result = compare(baseline, candidate)
        print(json.dumps(result, indent=2))
        return int(any(row["status"] != "matched" for row in result.values()))
    source, fixtures = load_fixtures(tuple(dict.fromkeys(args.size or SIZES)))
    args.output.mkdir(mode=0o700)
    manifest = {size: fixture.metadata for size, (fixture, _) in fixtures.items()}
    path = args.output / "report.json"
    report = {"schema": 1, "fixtures": manifest}
    if args.action == "prepare":
        if args.bench_inputs:
            for size, (fixture, ids) in fixtures.items():
                write_new_json(args.output / f"{size}.ids.json", {
                    "target": fixture.metadata["max_context_tokens"], "prompt_ids": ids,
                })
    else:
        if args.action == "native":
            runtime = runtime_info("vesperforge", args.binary)
            if args.binary_sha256 and runtime["launcher_sha256"] != args.binary_sha256:
                raise ValueError("native_binary_sha256_mismatch")
        else:
            runtime = runtime_info("omlx")
        results = {}
        report.update(runtime=runtime, results=results)
        for size, (fixture, ids) in fixtures.items():
            results[size] = (native_row(args, ids, fixture, source) if args.action == "native"
                             else reference_row(args, fixture))
            pending = args.output / "report.pending.json"
            write_new_json(pending, report)
            pending.replace(path)
    if args.action == "prepare":
        write_new_json(path, report)
    print(path)
    return int(args.action != "prepare" and any(
        row["status"] != "scored" or row["score"]["correct"] != row["score"]["total"]
        for row in report["results"].values()
    ))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGHUP, handle_signal)
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "error", "error_kind": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1) from None
