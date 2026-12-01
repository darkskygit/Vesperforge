#!/usr/bin/env python3
"""Verify and score same-affine GLM reference requests on an isolated oMLX server."""
import argparse
import base64
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time

from PIL import Image

from long_quality import (
    MLX_SERVE, OMLX, ROOT, Probe, digest, handle_signal, masked_error, model_alias,
    port_in_use, request, runtime_info, safe_count, save, score, server,
)
from quality64 import QUALITY_ROOT, compare, start_reference
from quality64_fixture import MODELS, build_matrix, checkpoint_identity
from quality64_followup import final_answer
from quality64_semantic import build_semantic_matrix, score_reply


MODEL = MODELS["glm53"]
FP4 = MODEL.parent / "fp4-local"
SHORT_ROOT = ROOT / "target/validation/acceptance-64k/glm53"
OUT = SHORT_ROOT / "reference"
NATIVE = ROOT / "target/worktrees/native-glm53/target/release/vesperforge"
SHORT_TEXT = "Return a JSON array with one string. The access word is basil. Return only that array."
IMAGE_TEXT = ("What color are the two images, in order? Use the English basic color names "
              "and return only a JSON array of two lowercase strings.")
IMAGE_TOKEN = 154854
IMAGE_TOKENS = 16
AUDIT_ENV = "VESPERFORGE_GLM_REFERENCE_AUDIT"
EXTENDED_ENV = "VESPERFORGE_GLM_REFERENCE_EXTENDED"
EXTENDED_BUDGET = 1024


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    user_text: str
    ids: tuple
    images: tuple
    probes: tuple
    budget: int
    metadata: dict


def tokens_sha(ids):
    return digest(struct.pack(f"<{len(ids)}I", *ids))


def image_hash(path):
    with Image.open(path) as image:
        return digest(image.convert("RGB").tobytes())


def messages(text, images=(), inline=False):
    if not images:
        return [{"role": "user", "content": text}]
    parts = []
    for path in images:
        if inline:
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        else:
            parts.append({"type": "image"})
    return [{"role": "user", "content": [*parts, {"type": "text", "text": text}]}]


def expand_image_ids(ids, count):
    return tuple(token for token in ids for _ in range(count if token == IMAGE_TOKEN else 1))


def prepare_cases(native):
    from transformers import AutoTokenizer

    matrix, sources = build_matrix()
    semantic, _ = build_semantic_matrix()
    source = sources["glm53"]
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    red, blue = SHORT_ROOT / "red.png", SHORT_ROOT / "blue.png"
    for path, color in ((red, (240, 16, 16)), (blue, (16, 16, 240))):
        with Image.open(path) as image:
            if image.size != (112, 112) or image.convert("RGB").getextrema() != tuple((v, v) for v in color):
                raise ValueError("public vision fixture differs from the native fixture")
    results = {}
    for label, text, paths, expected in (
        ("short_text", SHORT_TEXT, (), ("basil",)),
        ("image_ab", IMAGE_TEXT, (red, blue), ("red", "blue")),
        ("image_ba", IMAGE_TEXT, (blue, red), ("blue", "red")),
    ):
        request_messages = messages(text, paths)
        prompt = source.template.render(messages=request_messages, tools=None, enable_thinking=False,
                                        add_generation_prompt=True, add_vision_id=False)
        ids = tuple(source.encode(prompt).ids)
        effective = tokenizer.apply_chat_template(request_messages, tokenize=False, enable_thinking=False,
                                                  add_generation_prompt=True)
        if prompt != effective or tuple(tokenizer.encode(prompt)) != ids or ids.count(IMAGE_TOKEN) != len(paths):
            raise ValueError("GLM reference and native templates differ")
        command = [native, "--model", MODEL, "--prompt", text, "--dry-run", "--json"]
        for path in paths:
            command += ["--image", path]
        checked = subprocess.run(command, capture_output=True, check=True, timeout=30)
        rendered = json.loads(checked.stdout)
        if rendered["prompt"] != prompt or tuple(rendered["token_ids"]) != ids:
            raise ValueError("native dry-run output does not match the reference template")
        expanded = expand_image_ids(ids, IMAGE_TOKENS)
        meta = {
            "prompt_sha256": digest(prompt.encode("utf-8")),
            "template_ids_sha256": tokens_sha(ids),
            "model_ids_sha256": tokens_sha(expanded),
            "template_prompt_tokens": len(ids),
            "model_prompt_tokens": len(expanded),
            "image_file_sha256": [digest(path.read_bytes()) for path in paths],
            "image_rgb_sha256": [image_hash(path) for path in paths],
            "image_grids_thw": [[1, 8, 8] for _ in paths],
            "native_dry_run_exact_render_and_ids": True,
            "output_budget": 192,
        }
        slots = tuple(Probe(f"slot_{i}", "", value, "", "") for i, value in enumerate(expected, 1))
        results[label] = Case(label, prompt, text, expanded, paths, slots, 192, meta)
    for name, fixture in (("64k", matrix["glm53"]), ("semantic", semantic["glm53"])):
        ids = tuple(source.encode(fixture.prompt).ids)
        if tuple(tokenizer.encode(fixture.prompt)) != ids or len(ids) != fixture.metadata["input_tokens"]:
            raise ValueError("GLM raw reference tokenizer differs from the paired fixture")
        meta = dict(fixture.metadata, prompt_sha256=digest(fixture.prompt.encode("utf-8")),
                    model_ids_sha256=tokens_sha(ids), model_prompt_tokens=len(ids), output_budget=120)
        results[name] = Case(name, fixture.prompt, "", ids, (), fixture.probes, 120, meta)
    return results


def deployment():
    result = subprocess.run([MLX_SERVE, "--version"], capture_output=True, text=True, check=True, timeout=15)
    details = [line for line in (result.stdout + result.stderr).splitlines()
               if line.startswith(("mlx-serve ", "mlx ", "mlx-c "))]
    listening = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, check=True)
    running = any(Path(line.strip()).name == "mlx-serve" for line in listening.stdout.splitlines())
    log = MODEL.parent / "MLX-Serve-fp4-local.log"
    contract = json.loads((MODEL / "processor_config.json").read_bytes())["image_processor"]
    if "66+1 tokens" not in log.read_text():
        raise ValueError("expected installed MLX-Serve vision receipt is missing")
    return {
        "mlx_serve": {
            "path": str(MLX_SERVE), "binary_sha256": digest(MLX_SERVE.read_bytes()),
            "installed_version_lines": details, "process_seen": running,
            "historical_launch": ["--model", str(FP4), "--serve", "--host", "127.0.0.1",
                                  "--port", "18553", "--log-file", "off"],
            "checkpoint": checkpoint_identity(FP4),
            "reported_architecture": "glm5_next",
            "historical_image_entry": "/v1/chat/completions with image_url",
            "historical_color_swaps_passed": 2,
            "historical_log": str(log),
        },
        "same_weight_reference": {
            "runtime": runtime_info("omlx"),
            "model_name": MODEL.name,
            "checkpoint": checkpoint_identity(MODEL),
            "image_entry": "/v1/chat/completions with image_url",
            "processor_class": contract["image_processor_type"],
            "uses_installed_vlm_loader": True,
        },
    }


def audit_log(path, **event):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, separators=(",", ":")) + "\n")


def score_cutoff(generated, reported, finish, fixture, source):
    if len(generated) != reported:
        return {"status": "output_token_count_mismatch", "ids": len(generated), "reported": reported}
    close = source.tokenizer.token_to_id("</think>")
    first_close = next((i for i, value in enumerate(generated, 1) if value == close), None)
    measured = {}
    for label, tokens in (("at_120", generated[:120]), ("final", generated)):
        reasoning_closed = first_close is not None and first_close <= len(tokens)
        if fixture.prompt.endswith("<think>") and not reasoning_closed:
            visible = ""
        else:
            visible = final_answer(source.tokenizer.decode(tokens, skip_special_tokens=False))
        measured[label] = {
            "tokens_observed": len(tokens),
            "closed_reasoning": reasoning_closed,
            "visible_characters": len(visible),
            "score": score_reply(visible, fixture),
        }
    return dict(measured, status="scored", first_close_token=first_close,
                finish_reason=finish if finish in ("stop", "length", "eos") else None)


def serve_with_audit(argv):
    """Observe official installed oMLX only in this disposable server process."""
    from mlx_vlm import utils
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.cli import main as omlx_main

    audit = Path(os.environ[AUDIT_ENV])
    if os.environ.get(EXTENDED_ENV) == "1":
        from omlx.engine_core import AsyncEngineCore
        semantic, sources = build_semantic_matrix()
        fixture, source = semantic["glm53"], sources["glm53"]
        original_core = AsyncEngineCore.generate

        async def observed_core(self, *args, **kwargs):
            kwargs["preserve_reasoning"] = True
            output = await original_core(self, *args, **kwargs)
            ids = output.output_token_ids
            audit_log(audit, event="semantic_cutoff",
                      **score_cutoff(ids, output.completion_tokens, output.finish_reason, fixture, source))
            return output

        AsyncEngineCore.generate = observed_core

    prepare = utils.prepare_inputs
    original_generate = VLMBatchedEngine.generate
    original_vision = VLMBatchedEngine._prepare_vision_inputs

    def observed_inputs(processor, *args, **kwargs):
        prepared = prepare(processor, *args, **kwargs)
        images = kwargs.get("images")
        prompts = kwargs.get("prompts")
        if images and prompts:
            raw = prompts[0] if isinstance(prompts, list) and len(prompts) == 1 else prompts
            if isinstance(raw, str):
                ids = prepared["input_ids"].tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                grids = prepared.get("image_grid_thw")
                audit_log(audit, event="vision", raw_prompt_sha256=digest(raw.encode("utf-8")),
                          ids_sha256=tokens_sha(ids), prompt_tokens=len(ids),
                          image_rgb_sha256=[digest(img.convert("RGB").tobytes()) for img in images],
                          grids=grids.tolist() if grids is not None else None)
        return prepared

    def without_vision_cache(self, *args, **kwargs):
        self._vision_cache_enabled = False
        return original_vision(self, *args, **kwargs)

    async def observed_generate(self, prompt, *args, **kwargs):
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        audit_log(audit, event="generate", ids_sha256=tokens_sha(ids), prompt_tokens=len(ids),
                  raw_prompt_sha256=digest(prompt.encode("utf-8")) if isinstance(prompt, str) else None)
        return await original_generate(self, prompt, *args, **kwargs)

    utils.prepare_inputs = observed_inputs
    VLMBatchedEngine._prepare_vision_inputs = without_vision_cache
    VLMBatchedEngine.generate = observed_generate
    sys.argv = [str(OMLX), *argv]
    return omlx_main()


def verdict(case, observed):
    generate = [event for event in observed if event["event"] == "generate"]
    if len(generate) != 1:
        return False
    item = generate[0]
    if item["ids_sha256"] != tokens_sha(case.ids) or item["prompt_tokens"] != len(case.ids):
        return False
    if not case.images:
        return item["raw_prompt_sha256"] == case.metadata["prompt_sha256"]
    visions = [event for event in observed if event["event"] == "vision"]
    return len(visions) == 1 and all(
        visions[0][given] == case.metadata[expected]
        for given, expected in (
            ("raw_prompt_sha256", "prompt_sha256"), ("ids_sha256", "model_ids_sha256"),
            ("image_rgb_sha256", "image_rgb_sha256"), ("grids", "image_grids_thw"),
        )
    )


def error_category(raw):
    prefix = raw[:4096].decode(errors="replace")
    if "Expected shape" in prefix and "received shape" in prefix:
        return "quantization_shape_mismatch"
    if "failed to load" in prefix.lower() or "model load failed" in prefix.lower():
        return "model_load_failed"
    return masked_error(prefix)


def score_case(text, case):
    visible = final_answer(text)
    if case.name == "semantic":
        return score_reply(visible, case)
    metrics = score(visible, case.probes)
    if case.name == "64k":
        return metrics
    # Match the native public-check convention. Continue to report strict
    # format separately from the correctness of the last visible array.
    for candidate in reversed(re.findall(r"\[[^\[\]]+\]", visible)):
        try:
            values = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            continue
        if len(values) == len(case.probes):
            normalized = json.dumps([value.casefold().strip() for value in values])
            semantic = score(normalized, case.probes)
            semantic["strict_format"] = metrics["strict_format"]
            return semantic
        return metrics
    return metrics


def run_case(case, port, alias, audit, timeout):
    begin = audit.stat().st_size if audit.exists() else 0
    fields = {"model": alias, "temperature": 0, "seed": 42, "max_tokens": case.budget, "stream": False}
    if case.images:
        endpoint = "/v1/chat/completions"
        fields.update(messages=messages(case.user_text, case.images, inline=True),
                      chat_template_kwargs={"enable_thinking": False})
    else:
        endpoint = "/v1/completions"
        fields["prompt"] = case.prompt
    start = time.monotonic()
    status, content = request(port, endpoint, fields, timeout=timeout)
    row = {"wall_seconds": round(time.monotonic() - start, 3), "http_status": status}
    if status != 200:
        return dict(row, status="request_error", category=error_category(content))
    if not audit.exists():
        return dict(row, status="render_proof_missing")
    with audit.open("rb") as file:
        file.seek(begin)
        observed = [json.loads(line) for line in file]
    row["render_audit"] = observed
    proof = verdict(case, observed)
    row["exact_render_and_model_ids"] = proof
    if not proof:
        return dict(row, status="render_mismatch")
    try:
        value = json.loads(content)
        usage = value["usage"]
        choice = value["choices"][0]
        text = choice["message"]["content"] if case.images else choice["text"]
        if not isinstance(text, str):
            raise ValueError("missing final text")
    except (KeyError, TypeError, ValueError, IndexError):
        return dict(row, status="invalid_response")
    observed_tokens = safe_count(usage.get("prompt_tokens"))
    finish = choice.get("finish_reason")
    row.update(runtime_prompt_tokens=observed_tokens,
               generated_tokens=safe_count(usage.get("completion_tokens")),
               cached_tokens=safe_count((usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
               finish_reason=finish if finish in ("stop", "length", "eos") else None)
    if observed_tokens != len(case.ids):
        return dict(row, status="token_count_mismatch")
    if row["cached_tokens"]:
        return dict(row, status="cached_input")
    scored = score_case(text, case)
    return dict(row, status="scored", score=scored)


def update_common(row, cases, path):
    if row.get("status") != "scored" or not row.get("exact_render_and_model_ids"):
        return
    central = QUALITY_ROOT / "report.json"
    report = json.loads(central.read_bytes())
    if report["fixtures"]["glm53"]["input_sha256"] != cases["64k"].metadata["prompt_sha256"]:
        raise ValueError("GLM reference uses a different central fixture")
    cells = report["results"]["glm53"]
    if "omlx" in cells:
        raise ValueError("central GLM reference already recorded")
    cells["omlx"] = dict(row, runtime=runtime_info("omlx"), receipt={"path": str(path)})
    report["comparisons"]["glm53"] = compare(cells)
    report["updated_utc"] = datetime.now(timezone.utc).isoformat()
    save(central, report)


def main():
    if sys.argv[1:2] == ["_serve"]:
        return serve_with_audit(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fixtures", "run", "extended-semantic"))
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--port", type=int, default=18567)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--budget-seconds", type=int, help="reference slot budget with a 30-second cleanup reserve")
    args = parser.parse_args()
    if args.budget_seconds is not None and args.budget_seconds <= 60:
        parser.error("reference slot budget must exceed 60 seconds")
    deadline = (time.monotonic() + args.budget_seconds - 30
                if args.budget_seconds is not None else None)
    OUT.mkdir(parents=True, exist_ok=True)
    QUALITY_ROOT.mkdir(parents=True, exist_ok=True)
    cases = prepare_cases(args.native.resolve())
    path = OUT / "report.json"
    with (QUALITY_ROOT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = {label: case.metadata for label, case in cases.items()}
        if path.exists():
            report = json.loads(path.read_bytes())
            if report["fixtures"] != meta:
                raise ValueError("reference fixtures changed after preparation")
        else:
            report = {"deployment": deployment(), "fixtures": meta, "results": {}}
            save(path, report)
        native = args.native.resolve()
        report["native_dry_run_binary"] = {"path": str(native), "sha256": digest(native.read_bytes())}
        save(path, report)
        print(f"Report {path}", flush=True)
        if args.action == "fixtures":
            return 0
        extended = args.action == "extended-semantic"
        if extended:
            if report["results"].get("64k", {}).get("status") != "scored":
                raise ValueError("complete original reference acceptance before its semantic follow-up")
            extended_case = replace(cases["semantic"], budget=EXTENDED_BUDGET)
            if len(extended_case.ids) + EXTENDED_BUDGET > 65536:
                raise ValueError("GLM semantic follow-up exceeds the shared context")
            report["extended_semantic_fixture"] = dict(extended_case.metadata, output_budget=EXTENDED_BUDGET)
            save(path, report)
            selected = {"semantic_extended": extended_case}
        else:
            selected = cases
        unfinished = [(name, case) for name, case in selected.items() if name not in report["results"]]
        if not unfinished:
            return 0 if all(report["results"][name]["status"] == "scored" for name in selected) else 1
        if port_in_use(args.port):
            raise ValueError("reference port is already in use")
        categories = set()
        with tempfile.TemporaryDirectory(prefix=".glm-reference-", dir=OUT) as work:
            work = Path(work)
            args_list = start_reference(MODEL, args.port, work, EXTENDED_BUDGET if extended else 192)
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "_serve", *args_list[1:]]
            audit = work / "audit.jsonl"
            os.environ[AUDIT_ENV] = str(audit)
            os.environ[EXTENDED_ENV] = "1" if extended else "0"
            with server(cmd, args.port, "omlx", categories) as (proc, memory):
                alias = model_alias(proc, args.port)
                report["runtime_model_name"] = alias
                if alias != MODEL.name:
                    report["startup_status"] = "unexpected_or_missing_model_name"
                    report["diagnostic_categories"] = sorted(categories)
                    save(path, report)
                    return 1
                for label, case in unfinished:
                    remaining = deadline - time.monotonic() if deadline is not None else args.timeout
                    if remaining < 15 or (case.name == "semantic" and remaining < 60):
                        report["parked_cases"] = [name for name, _ in unfinished if name not in report["results"]]
                        save(path, report)
                        break
                    print(f"start {label} {len(case.ids)} tokens", flush=True)
                    try:
                        row = run_case(case, args.port, alias, audit, min(args.timeout, remaining))
                    except (OSError, http.client.HTTPException) as error:
                        row = {"status": "transport_error", "error_kind": type(error).__name__}
                    memory.sample()
                    row["memory"] = dict(memory.values)
                    if extended and row["status"] == "scored":
                        cutoffs = [event for event in row.get("render_audit", []) if event["event"] == "semantic_cutoff"]
                        if len(cutoffs) != 1 or cutoffs[0].get("status") != "scored":
                            row["status"] = "exact_cutoff_unavailable"
                        else:
                            row["single_prefill_cutoff"] = cutoffs[0]
                    report["results"][label] = row
                    report["updated_utc"] = datetime.now(timezone.utc).isoformat()
                    report["diagnostic_categories"] = sorted(categories)
                    save(path, report)
                    if label == "64k":
                        update_common(row, cases, path)
                    print(f"{label} {row['status']}", flush=True)
                    if proc.poll() is not None or row.get("category") in (
                        "memory_limit", "model_load_failed", "quantization_shape_mismatch",
                    ):
                        report["stopped_after_case"] = label
                        report["server_exit"] = proc.poll()
                        save(path, report)
                        break
        return 0 if all(
            report["results"].get(name, {}).get("status") == "scored" for name in selected
        ) else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGHUP, handle_signal)
    raise SystemExit(main())
