#!/usr/bin/env python3
"""Validate Vesperforge on generated text and images."""
import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from typing import Union
from urllib.parse import urlsplit
import zlib


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "target" / "validation"
IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PROMPT = "What color is the circle in the image? Reply with one English color word."
TEXT_PROMPT = (
    "North gate code: {north}\n"
    "South gate code: {south}\n"
    "What is the North gate code? Copy only the code."
)


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    answer: Union[str, tuple[str, ...]]
    image: str = ""
    min_tokens: int = 0


CASES = (
    Case("text-a", TEXT_PROMPT.format(north="MINT", south="PLUM"), "mint"),
    Case("text-b", TEXT_PROMPT.format(north="PLUM", south="MINT"), "plum"),
    Case("image-a", IMAGE_PROMPT, "red", "01.png"),
    Case("image-b", IMAGE_PROMPT, "blue", "02.png"),
    Case("image-distractor", "A stale note says the circle is green. "
         "Use the image as the source. " + IMAGE_PROMPT, "red", "01.png"),
    Case(
        "text-sequence",
        "Copy the codes in this table from top to bottom. "
        "Return only a JSON array of strings. Keep each code exactly as written.\n"
        "Row 1: MINT-17\nRow 2: ORBIT-42\nRow 3: PLUM-08\nRow 4: CEDAR-63",
        ("MINT-17", "ORBIT-42", "PLUM-08", "CEDAR-63"),
        min_tokens=12,
    ),
    Case(
        "image-shape-order",
        "Identify the three solid shapes from left to right. "
        "Return only a JSON array of three lowercase English shape names.",
        ("triangle", "circle", "square"),
        "03.png",
        min_tokens=5,
    ),
)


def sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_png(path, pixel):
    width, height = 224, 160
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend(pixel(x, y))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def color_pair(circle, square):
    def pixel(x, y):
        if (x - 60) ** 2 + (y - 80) ** 2 <= 36 ** 2:
            return circle
        if 132 <= x < 196 and 48 <= y < 112:
            return square
        return (248, 248, 248)

    return pixel


def shape_row(x, y):
    triangle = 49 <= y <= 109 and abs(x - 45) * 2 <= y - 49
    circle = (x - 112) ** 2 + (y - 80) ** 2 <= 29 ** 2
    square = 150 <= x <= 208 and 51 <= y <= 109
    return (20, 20, 20) if triangle or circle or square else (248, 248, 248)


def fixtures(directory):
    images = directory / "fixtures"
    images.mkdir()
    red, blue = (220, 28, 35), (21, 75, 219)
    write_png(images / "01.png", color_pair(red, blue))
    write_png(images / "02.png", color_pair(blue, red))
    write_png(images / "03.png", shape_row)

    inputs = []
    for case in CASES:
        expected = list(case.answer) if isinstance(case.answer, tuple) else case.answer
        entry = {"case": case.name, "prompt": case.prompt, "expected": expected}
        if case.min_tokens:
            entry["min_generated_tokens"] = case.min_tokens
        if case.image:
            path = images / case.image
            entry.update(image=str(path.relative_to(directory)), image_sha256=sha256(path))
        inputs.append(entry)
    return inputs


def normalized_answer(text, expected):
    if not isinstance(text, str):
        return None
    if isinstance(expected, list):
        try:
            sequence = json.loads(text)
        except ValueError:
            return None
        if isinstance(sequence, list) and all(isinstance(item, str) for item in sequence):
            return sequence
        return None
    match = re.fullmatch(r"([a-zA-Z]+)\.?", text.strip())
    return match[1].lower() if match else None


def validate_dry_run(response, case):
    prompt, tokens = response["prompt"], response["token_ids"]
    eos = response["eos_token_ids"]
    if case["prompt"] not in prompt or prompt.count(IMAGE_MARKER) != int("image" in case):
        raise ValueError("rendered prompt has unexpected text or image placeholders")
    if not tokens or len(tokens) != response["prompt_tokens"] or not eos:
        raise ValueError("token list, prompt token count or EOS IDs are invalid")
    if any(type(token) is not int or token < 0 for token in [*tokens, *eos]):
        raise ValueError("token IDs must be nonnegative integers")
    return {"prompt_tokens": len(tokens)}


def run_binary(args, case, directory, artifacts):
    command = [str(args.binary), "--prompt", case["prompt"], "--json"]
    if args.model:
        command += ["--model", str(args.model)]
    if "image" in case:
        command += ["--image", str(directory / case["image"])]
    if args.mode == "dry-run":
        command += ["--dry-run"]
    else:
        command += ["--max-tokens", str(args.max_tokens)]

    if getattr(args, "scores_only", False):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=args.timeout)
        raw = result.stdout
    else:
        with (artifacts / "stdout.txt").open("wb") as out, (artifacts / "stderr.txt").open("wb") as err:
            result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err,
                                    timeout=args.timeout, check=False)
        raw = (artifacts / "stdout.txt").read_bytes()
    if result.returncode:
        raise ValueError(f"CLI exited with status {result.returncode}")
    response = json.loads(raw)
    if args.mode == "dry-run":
        return validate_dry_run(response, case)
    if not isinstance(response["text"], str):
        raise ValueError("CLI generation text must be a string")
    prompt_tokens = response["prompt_tokens"]
    generated_tokens = response["generated_tokens"]
    if type(prompt_tokens) is not int or prompt_tokens < 1:
        raise ValueError("CLI returned an invalid prompt token count")
    if type(generated_tokens) is not int or not 0 <= generated_tokens <= args.max_tokens:
        raise ValueError("CLI returned an invalid generation token count")
    if response["stop_reason"] not in ("eos", "length"):
        raise ValueError("CLI returned an invalid stop reason")
    return {
        key: response[key] for key in
        ("text", "prompt_tokens", "generated_tokens", "stop_reason",
         "prefill_seconds", "generation_seconds") if key in response
    }


def run_reference(args, case, directory, _artifacts):
    content = case["prompt"]
    if "image" in case:
        encoded = base64.b64encode((directory / case["image"]).read_bytes()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
            {"type": "text", "text": content},
        ]
    payload = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    })
    url = urlsplit(args.url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=args.timeout)
    try:
        connection.request("POST", url.path, payload, {"Content-Type": "application/json"})
        reply = connection.getresponse()
        if reply.status != 200:
            if args.scores_only:
                raise ValueError(f"reference returned HTTP {reply.status}")
            detail = reply.read(400).decode("utf-8", errors="replace")
            raise ValueError(f"reference returned HTTP {reply.status}: {detail}")
        raw = reply.read()
    finally:
        connection.close()
    response = json.loads(raw)
    choice = response["choices"][0]
    usage = response.get("usage") or {}
    return {
        "text": choice["message"]["content"],
        "prompt_tokens": usage.get("prompt_tokens"),
        "generated_tokens": usage.get("completion_tokens"),
        "stop_reason": choice.get("finish_reason"),
        "reported_model": response.get("model"),
    }


def run_cases(args, report, directory):
    runner = run_reference if args.mode == "reference" else run_binary
    scores_only = getattr(args, "scores_only", False)
    for case in report["inputs"]:
        artifacts = directory / case["case"]
        if args.mode != "reference" and not scores_only:
            artifacts.mkdir()
        start = time.monotonic()
        entry = {"case": case["case"]}
        try:
            entry.update(runner(args, case, directory, artifacts))
            if args.mode == "dry-run":
                entry["status"] = "pass"
            else:
                answer = normalized_answer(entry["text"], case["expected"])
                entry["answer"] = answer
                expected = case["expected"]
                minimum = case.get("min_generated_tokens", 0)
                generated = entry.get("generated_tokens")
                if minimum and type(generated) is not int:
                    raise ValueError("missing generation token count for a sequence case")
                if minimum and generated < minimum:
                    entry.update(status="wrong", detail=f"expected at least {minimum} generated tokens")
                else:
                    entry["status"] = "pass" if answer == expected else "wrong"
        except (OSError, ValueError, TypeError, KeyError, IndexError,
                AttributeError, http.client.HTTPException, subprocess.TimeoutExpired) as error:
            entry.update(status="error", error=type(error).__name__ if scores_only else str(error))
        if scores_only:
            for key in ("text", "answer", "reported_model"):
                entry.pop(key, None)
            for key in ("prompt_tokens", "generated_tokens", "prefill_seconds", "generation_seconds"):
                if key in entry and type(entry[key]) not in (int, float):
                    entry.pop(key)
            if entry.get("stop_reason") not in ("stop", "eos", "length"):
                entry.pop("stop_reason", None)
        entry["wall_seconds"] = round(time.monotonic() - start, 3)
        report["results"].append(entry)
        if scores_only:
            print(f"{entry['status']:>5}  {case['case']}", flush=True)
        else:
            detail = entry.get("error") or entry.get("detail") or repr(entry.get("text", ""))[:100]
            print(f"{entry['status']:>5}  {case['case']}  {detail}", flush=True)
        write_report(directory, report)
    return all(entry["status"] == "pass" for entry in report["results"])


def compare(args, report):
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if (candidate["mode"], reference["mode"]) != ("candidate", "reference"):
        raise ValueError("comparison requires a candidate report followed by a reference report")
    if candidate["inputs"] != reference["inputs"] or candidate["max_tokens"] != reference["max_tokens"]:
        raise ValueError("reports use different fixtures or token budgets")

    expected_ids = [case["case"] for case in candidate["inputs"]]
    for side in (candidate, reference):
        if [entry["case"] for entry in side["results"]] != expected_ids:
            raise ValueError(f"{side['mode']} report has missing or unexpected cases")

    report.update(candidate=str(args.candidate.resolve()), reference=str(args.reference.resolve()),
                  inputs=candidate["inputs"], max_tokens=candidate["max_tokens"])
    for case, actual, baseline in zip(report["inputs"], candidate["results"], reference["results"]):
        if "error" in (actual["status"], baseline["status"]):
            outcome = "incomplete"
        elif actual["status"] == baseline["status"] == "pass":
            outcome = "both_pass"
        elif actual["status"] == "pass":
            outcome = "candidate_only"
        elif baseline["status"] == "pass":
            outcome = "reference_only"
        else:
            outcome = "both_wrong"
        report["results"].append({
            "case": case["case"],
            "expected": case["expected"],
            "candidate_status": actual["status"],
            "reference_status": baseline["status"],
            "outcome": outcome,
        })
        if not args.scores_only:
            report["results"][-1].update(candidate=actual.get("text"), reference=baseline.get("text"))
        print(f"{outcome:>14}  {case['case']}")
    return all(entry["outcome"] in ("both_pass", "candidate_only") for entry in report["results"])


def write_report(directory, report):
    temp = directory / "report.json.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(directory / "report.json")


def update_current(directory, report):
    pointer = {
        "report": str((directory / "report.json").relative_to(VALIDATION)),
        "mode": report["mode"],
        "status": report["status"],
    }
    temp = directory / "current.json.tmp"
    temp.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
    temp.replace(VALIDATION / "current.json")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return number


def loopback_url(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost")
            or url.port is None or url.username or url.password or url.query or url.fragment
            or url.path != "/v1/chat/completions"):
        raise argparse.ArgumentTypeError("use a loopback HTTP /v1/chat/completions URL with a port")
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("fixtures", help="generate fixtures without running a model")
    dry_run = modes.add_parser("dry-run", help="check the release binary without loading weights")
    candidate = modes.add_parser("candidate", help="run the release binary on the fixtures")
    reference = modes.add_parser("reference", help="run the fixtures against a local reference server")
    comparison = modes.add_parser("compare", help="compare two existing reports offline")
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("reference", type=Path)
    for mode in (dry_run, candidate):
        mode.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "vesperforge")
        mode.add_argument("--model", type=Path, help="checkpoint directory (defaults to the CLI default)")
    for mode in (dry_run, candidate, reference):
        mode.add_argument("--timeout", type=positive, default=180, help="seconds per case (default 180)")
    for mode in (candidate, reference):
        mode.add_argument("--max-tokens", type=positive, default=48)
    for mode in (candidate, reference, comparison):
        mode.add_argument("--scores-only", action="store_true",
                          help="record scores without generated text or raw logs")
    reference.add_argument("--url", required=True, type=loopback_url)
    reference.add_argument("--model", required=True, help="reference server model alias")
    reference.add_argument("--runtime", help="reference runtime name and version for the report")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    VALIDATION.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    directory = Path(tempfile.mkdtemp(prefix=now.strftime("%Y%m%dT%H%M%SZ-") + args.mode + "-",
                                     dir=VALIDATION))
    report = {"mode": args.mode, "started_at_utc": now.isoformat(), "results": []}
    print(f"Report {directory / 'report.json'}", flush=True)
    try:
        if args.mode == "compare":
            passed = compare(args, report)
        else:
            report["inputs"] = fixtures(directory)
            if args.mode in ("dry-run", "candidate"):
                args.binary = args.binary.expanduser().resolve()
                if args.model:
                    args.model = args.model.expanduser().resolve()
                report.update(binary=str(args.binary), binary_sha256=sha256(args.binary),
                              model=str(args.model) if args.model else "CLI default")
            if args.mode == "reference":
                report.update(url=args.url, model=args.model, runtime=args.runtime)
            if args.mode in ("candidate", "reference"):
                report.update(max_tokens=args.max_tokens, temperature=0, thinking=False)
            if args.mode == "fixtures":
                passed = True
            else:
                report["timeout_seconds"] = args.timeout
                write_report(directory, report)
                passed = run_cases(args, report, directory)
    except (OSError, ValueError, TypeError, KeyError) as error:
        detail = type(error).__name__ if getattr(args, "scores_only", False) else str(error)
        report["error"] = detail
        print(detail)
        passed = False
    report["status"] = "pass" if passed else "fail"
    write_report(directory, report)
    if args.mode != "fixtures":
        update_current(directory, report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
