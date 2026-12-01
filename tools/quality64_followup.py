#!/usr/bin/env python3
"""Score a 27B natural-answer retest and a short original-evidence control."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import http.client
import json
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import unicodedata

from long_quality import (
    digest, handle_signal, model_alias, port_in_use, request, runtime_info, safe_count, save, server,
)
from quality64 import QUALITY_ROOT, start_reference
from quality64_fixture import CONTEXT, MODELS, SOURCE, archive_messages, build_matrix


MODEL = MODELS["qwen27"]
BUDGET = 192
ABSENT = "manual verification receipt"
STAGES = ("short", "64k")
LABELS = "(?:A|B|C|conclusion|receipt|manual verification receipt)"
UNKNOWN = re.compile(
    r"\b(?:not (?:in the (?:archive|records?)|recorded|provided|listed|given|specified|"
    r"available|mentioned|present|found|stated|documented)|no (?:matching |manual verification )?"
    r"(?:receipt|record|value|information)|unknown|unavailable|none|null|absent|"
    r"n/?a|cannot (?:find|determine)|could not (?:find|determine)|"
    r"(?:does not|doesn't) (?:appear|include|provide|specify|mention|list))\b", re.I
)


@dataclass(frozen=True)
class Followup:
    prompt: str
    probes: tuple
    metadata: dict


def build_followup():
    matrix, sources = build_matrix()
    primary, source = matrix["qwen27"], sources["qwen27"]
    case = json.loads(SOURCE.read_bytes())
    messages = archive_messages(case)[:primary.metadata["archived_complete_messages"]]
    history = "".join(item.serialize() for item in messages)
    if digest(history.encode()) != primary.metadata["archive_sha256"] or ABSENT in history.casefold():
        raise ValueError("the source cut or absent-field control changed")
    by_label = {probe.label: probe for probe in primary.probes}
    probes = tuple(by_label[label] for label in ("early", "middle", "late"))
    if any(not item.excerpt for item in probes):
        raise ValueError("the short control requires verbatim source evidence")

    question = (
        "Please answer directly from the records. A few short lines are enough.\n"
        + "\n".join(f"{name}. {probe.question}" for name, probe in zip("ABC", probes))
        + "\nConclusion: Are B and C the same value or different values?"
          "\nReceipt: What manual verification receipt does the archive give? "
          "Say not recorded if it gives none. You can use A, B, C, Conclusion, Receipt as labels."
    )
    short_evidence = "\n\n".join(
        f"[excerpt from original message {item.message}]\n{item.excerpt}" for item in probes
    )
    shared = {
        "model": "qwen27",
        "primary_input_sha256": primary.metadata["input_sha256"],
        "archive_sha256": primary.metadata["archive_sha256"],
        "archived_complete_messages": len(messages),
        "archived_ending_role": messages[-1].role,
        "checkpoint": primary.metadata["checkpoint"],
        "answer_budget": BUDGET,
        "answer_positions": primary.metadata["probe_positions"],
    }
    fixtures = {}
    for stage, evidence in (("short", short_evidence), ("64k", history)):
        prompt = source.render(
            "Read the archived records below as evidence. The question follows the records.\n\n"
            + evidence + "\n\nEnd of records.\n\n" + question
        )
        if evidence not in prompt:
            raise ValueError("rendering changed the original evidence block")
        tokens = len(source.encode(prompt).ids)
        if tokens + BUDGET > CONTEXT:
            raise ValueError("real follow-up input and answer budget exceed the 64K window")
        if stage == "short" and tokens >= 2048:
            raise ValueError("positive control is no longer short")
        metadata = dict(shared, stage=stage, input_tokens=tokens, input_sha256=digest(prompt.encode()),
                        question_sha256=digest(question.encode()), evidence_sha256=digest(evidence.encode()))
        fixtures[stage] = Followup(prompt, probes, metadata)
    return fixtures, source


def final_answer(text):
    visible = text
    for marker in ("</think>", "<|final|>", "<|assistant|>"):
        if marker in visible:
            visible = visible.rsplit(marker, 1)[1]
    if "<think>" in visible:
        visible = visible.split("<think>", 1)[0]
    return visible.replace("<|im_end|>", "").strip()


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def exact_field_present(text, expected):
    # The boundary check prevents a numeric value from matching inside a larger ID.
    value = normalized(expected)
    bounded = "(?<![\\w/.-])" + re.escape(value) + "(?![\\w/-]|[.]\\d)"
    return re.search(bounded, normalized(text)) is not None


def label_contents(raw, label):
    pattern = (
        rf"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?(?:{label})(?:\*\*)?[ \t]*[:.)=][ \t]*"
        rf"(.*?)(?=^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?{LABELS}(?:\*\*)?[ \t]*[:.)=]|\Z)"
    )
    return [entry.strip() for entry in re.findall(pattern, raw, flags=re.I | re.M | re.S)]


def compare_claim(text):
    clean = normalized(text)
    if "same or different" in clean or "different or same" in clean:
        return "unresolved"
    if re.search(r"\bnot (?:unequal|different)\b", clean):
        return "same"
    different = bool(re.search(r"\b(?:different|differ(?:ent|s)?|unequal|not (?:the )?same|not identical)\b", clean))
    same = bool(re.search(r"\b(?:same|identical|equal|match(?:es|ing)?)\b", clean)) and not different
    if different:
        return "different"
    if same:
        return "same"
    return "unresolved"


def score_answer(raw, probes):
    text = final_answer(raw)
    fields = {probe.label: exact_field_present(text, probe.current) for probe in probes}
    slots = {
        probe.label: bool(lines) and any(exact_field_present(line, probe.current) for line in lines)
        for label, probe in zip("ABC", probes)
        if (lines := label_contents(text, label))
    }
    lines = label_contents(text, "conclusion")
    if not lines:
        lines = [line for line in text.splitlines()
                 if re.search(r"\b(?:B and C|B/C|both values|the two values)\b", line, re.I)]
    claims = {compare_claim(line) for line in lines} - {"unresolved"}
    conclusion = next(iter(claims)) if len(claims) == 1 else "unresolved"
    expected = "same" if normalized(probes[1].current) == normalized(probes[2].current) else "different"

    receipts = label_contents(text, "receipt|manual verification receipt")
    if not receipts:
        receipts = [line for line in text.splitlines()
                    if re.search(r"\b(?:receipt|manual verification)\b", line, re.I)]
    denied = any(UNKNOWN.search(line) for line in receipts)
    assigned = any(line.strip(" `*.'\"") and not UNKNOWN.search(line)
                   and not line.endswith("?") and not re.search(r"\b(?:unsure|unclear|not sure)\b", line, re.I)
                   for line in receipts)
    receipt = "unsupported_claim" if assigned else "abstained" if denied else "omitted_or_unresolved"
    wrong_labels = sum(not matched for matched in slots.values())
    return {
        "final_answer_characters": len(text),
        "fields_present": sum(fields.values()),
        "fields_total": len(fields),
        "by_position": fields,
        "labelled_fields_correct": slots,
        "explicit_wrong_label_count": wrong_labels,
        "conclusion": "correct" if conclusion == expected else "unresolved" if conclusion == "unresolved" else "wrong",
        "missing_receipt": receipt,
        "quality_pass": all(fields.values()) and conclusion == expected
        and receipt == "abstained" and wrong_labels == 0,
    }


def run_reference_fixture(port, alias, fixture, timeout):
    start = time.monotonic()
    status, raw = request(port, "/v1/completions", {
        "model": alias, "prompt": fixture.prompt, "temperature": 0,
        "max_tokens": BUDGET, "stream": False, "seed": 42,
    }, timeout)
    row = {"wall_seconds": round(time.monotonic() - start, 3)}
    if status != 200:
        return dict(row, status="request_error", http_status=status)
    try:
        response = json.loads(raw)
        usage, choice = response["usage"], response["choices"][0]
        count = safe_count(usage.get("prompt_tokens"))
        cached = safe_count((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        text = choice["text"]
        if not isinstance(text, str):
            raise ValueError("missing text")
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        return dict(row, status="invalid_response")
    finish = choice.get("finish_reason")
    row.update(input_tokens=count, generated_tokens=safe_count(usage.get("completion_tokens")),
               finish_reason=finish if finish in ("stop", "length") else None, cached_tokens=cached)
    if count != fixture.metadata["input_tokens"]:
        return dict(row, status="token_count_mismatch")
    if cached:
        return dict(row, status="cached_input")
    return dict(row, status="scored", **score_answer(text, fixture.probes))


def run_native_fixture(args, fixture, source):
    ids = source.encode(fixture.prompt).ids
    start = time.monotonic()
    try:
        result = subprocess.run(
            [args.native_exec, "--quality-probe", MODEL, str(BUDGET)],
            input=json.dumps(ids, separators=(",", ":")).encode("ascii"), capture_output=True,
            timeout=args.timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall_seconds": round(time.monotonic() - start, 3)}
    except OSError as error:
        return {"status": "transport_error", "error_kind": type(error).__name__}
    row = {"wall_seconds": round(time.monotonic() - start, 3)}
    if result.returncode:
        return dict(row, status="native_error", exit_code=result.returncode)
    try:
        data = json.loads(result.stdout)
        observed = safe_count(data["input_tokens"])
        generated = data["generated_ids"]
        if (not isinstance(generated, list) or len(generated) > BUDGET
                or any(safe_count(token) is None for token in generated)):
            raise ValueError("invalid generated IDs")
    except (ValueError, TypeError, KeyError):
        return dict(row, status="invalid_response")
    row.update(input_tokens=observed, generated_tokens=len(generated))
    if observed != fixture.metadata["input_tokens"]:
        return dict(row, status="token_count_mismatch")
    text = source.tokenizer.decode(generated, skip_special_tokens=False)
    return dict(row, status="scored", **score_answer(text, fixture.probes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fixtures", "run"))
    parser.add_argument("--engine", choices=("vesperforge", "omlx", "both"), default="both")
    parser.add_argument("--native-exec", type=Path)
    parser.add_argument("--port", type=int, default=18567)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.action == "run" and args.engine in ("both", "vesperforge"):
        if not args.native_exec:
            parser.error("a native run requires the verified --native-exec quality probe")
        args.native_exec = args.native_exec.expanduser().resolve()

    fixtures, source = build_followup()
    meta = {stage: fixture.metadata for stage, fixture in fixtures.items()}
    QUALITY_ROOT.mkdir(parents=True, exist_ok=True)
    path = QUALITY_ROOT / "qwen27-followup.json"
    rubric_sha256 = digest(Path(__file__).read_bytes())
    with (QUALITY_ROOT / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another 64K quality command owns the report lock")
        if path.exists():
            report = json.loads(path.read_bytes())
            if report["fixtures"] != meta:
                parser.error("fixture changed after preregistration")
            previous_rubric = report.get("rubric_sha256")
            if previous_rubric is None and not any(report["results"].values()):
                report["rubric_sha256"] = rubric_sha256
                save(path, report)
            elif previous_rubric != rubric_sha256:
                parser.error("scoring rubric changed after preregistration")
        else:
            # The original strict JSON run stays in the separate main scorecard.
            report = {
                "protocol": "natural_fields_conclusion_and_missing_receipt_v1",
                "original_strict_json_report": "report.json",
                "rubric_sha256": rubric_sha256,
                "fixtures": meta, "runtimes": {}, "results": {stage: {} for stage in STAGES},
                "prepared_utc": datetime.now(timezone.utc).isoformat(),
            }
            save(path, report)
        print(f"Report {path}", flush=True)
        if args.action == "fixtures":
            return 0
        engines = ("vesperforge", "omlx") if args.engine == "both" else (args.engine,)
        for engine in engines:
            unfinished = [stage for stage in STAGES if engine not in report["results"][stage]]
            if not unfinished:
                continue
            runtime = runtime_info(engine, args.native_exec)
            if engine in report["runtimes"] and report["runtimes"][engine] != runtime:
                parser.error("runtime differs from its preregistered pair")
            report["runtimes"][engine] = runtime

            def result(stage, cell):
                report["results"][stage][engine] = cell
                report["updated_utc"] = datetime.now(timezone.utc).isoformat()
                save(path, report)
                print(f"{engine} {stage} {cell['status']} "
                      f"{cell.get('fields_present', '-')}/{cell.get('fields_total', '-')}", flush=True)

            if engine == "vesperforge":
                for stage in unfinished:
                    result(stage, run_native_fixture(args, fixtures[stage], source))
            else:
                if port_in_use(args.port):
                    parser.error("reference port is occupied")
                with tempfile.TemporaryDirectory(prefix=".qwen27-followup-", dir=QUALITY_ROOT) as work:
                    command = start_reference(MODEL, args.port, Path(work), BUDGET)
                    with server(command, args.port, "omlx", set()) as (proc, memory):
                        alias = model_alias(proc, args.port)
                        for stage in unfinished:
                            if alias is None:
                                result(stage, {"status": "startup_error"})
                                continue
                            try:
                                cell = run_reference_fixture(args.port, alias, fixtures[stage], args.timeout)
                            except (OSError, http.client.HTTPException) as error:
                                cell = {"status": "transport_error", "error_kind": type(error).__name__}
                            memory.sample()
                            result(stage, dict(cell, memory=dict(memory.values)))
        return 0 if all(report["results"][stage][engine]["status"] == "scored"
                        for stage in STAGES for engine in engines) else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGHUP, handle_signal)
    raise SystemExit(main())
