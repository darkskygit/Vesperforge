#!/usr/bin/env python3
"""Build local --requests JSONL for W=1 and W=4 (requires tokenizers).

Use --model-dir with the exact serving checkpoint. Run --scan-only first for
aggregate coverage statistics. Exported prompt IDs are private session data.
Each transcript record is encoded once with its role label, then the prompt is
assembled in token space and cut to fit. Serving consumes those IDs directly.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from tokenizers import Tokenizer


DEFAULT_ROOTS = (
    Path.home() / ".local/share/sessions",
)
WINDOWS = {
    "qwen4_moe": (1_000_000, 1_040_000),
    "qwen4_exp": (985_000, 998_000),
}
TOOL_CALLS = {"tool_use", "function_call", "custom_tool_call"}
TOOL_RESULTS = {"tool_result", "function_call_output", "custom_tool_call_output"}
GENERATION = 128


@dataclass
class Session:
    path: Path
    project: str
    started: str
    identity: str
    digest: str
    tokens: int
    turns: int
    tools: int


def session_files(roots):
    paths = set()
    for root in roots:
        if root.is_file():
            paths.add(root.resolve())
            continue
        for dirname, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name not in {
                ".git", "node_modules", "workspace", "uploads", "subagents"
            }]
            for name in names:
                path = Path(dirname) / name
                if name.endswith(".jsonl") and not path.is_symlink():
                    paths.add(path.resolve())
    return sorted(paths)


def json_object(value):
    return value if isinstance(value, dict) else {}


def selected_fields(record, names):
    return json.dumps({key: record[key] for key in names if key in record},
                      ensure_ascii=False, separators=(",", ":"))


def content_parts(role, content):
    if isinstance(content, str):
        if content.strip():
            yield role, content
    elif isinstance(content, list):
        for part in content:
            part = json_object(part)
            kind = part.get("type")
            if kind in TOOL_CALLS or "functionCall" in part:
                yield "tool call", selected_fields(part, ("name", "input", "functionCall"))
            elif kind in TOOL_RESULTS:
                yield from content_parts("tool result", part.get("content"))
            elif "functionResponse" in part:
                yield "tool result", selected_fields(part, ("functionResponse",))
            elif kind in {None, "text", "input_text", "output_text"}:
                yield from content_parts(role, part.get("text"))


def records(path, metadata):
    # Older event-stream rollouts expose messages only through event_msg. Keep those
    # separately so modern rollouts never count the response_item mirror twice.
    legacy = []
    has_messages = False
    patched_tool_ids = set()
    patched_results = set()
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            try:
                obj = json_object(json.loads(line))
            except ValueError:
                continue
            if obj.get("isSidechain"):
                continue
            kind = obj.get("type")
            payload = json_object(obj.get("payload"))
            header = payload if kind == "session_meta" else obj
            if not metadata.get("started"):
                metadata["started"] = header.get("timestamp") or header.get("startTime")
            if not metadata.get("project"):
                metadata["project"] = header.get("cwd") or header.get("projectHash")
            if not metadata.get("identity"):
                metadata["identity"] = header.get("sessionId") or (
                    header.get("id") if kind == "session_meta" else None
                )
            if kind == "event_msg" and payload.get("type") in {"user_message", "agent_message"}:
                if not has_messages:
                    role = "user" if payload["type"] == "user_message" else "assistant"
                    legacy.extend(content_parts(role, payload.get("message")))
            elif kind == "response_item":
                role = payload.get("role")
                if payload.get("type") == "message" and role in {"user", "assistant", "tool"}:
                    has_messages = True
                    legacy.clear()
                    yield from content_parts(role, payload.get("content"))
                elif payload.get("type") in TOOL_CALLS:
                    yield "tool call", selected_fields(payload, ("name", "arguments", "input"))
                elif payload.get("type") in TOOL_RESULTS:
                    yield "tool result", selected_fields(payload, ("output",))
            elif kind in {"user", "assistant", "model", "message"}:
                msg = json_object(obj.get("message")) or obj
                role = "assistant" if kind == "model" else msg.get("role", kind)
                if role in {"user", "assistant", "tool"}:
                    yield from content_parts(role, msg.get("content"))
                for call in obj.get("toolCalls") or []:
                    call_id = call.get("id")
                    if call_id:
                        patched_tool_ids.add(call_id)
                    yield "tool call", selected_fields(call, ("name", "args"))
                    if call.get("result"):
                        yield from content_parts("tool result", call["result"])
                        if call_id:
                            patched_results.add(call_id)
            elif "$patch" in obj:
                patch = json_object(obj["$patch"])
                for update in patch.get("updates", [patch]):
                    for call in update.get("toolCalls", []):
                        call_id = call.get("id")
                        if call_id not in patched_tool_ids or call_id in patched_results:
                            continue
                        if call.get("result"):
                            yield from content_parts("tool result", call["result"])
                            patched_results.add(call_id)
            elif kind == "USER_INPUT":
                if not metadata.get("started"):
                    metadata["started"] = obj.get("created_at")
                yield from content_parts("user", obj.get("content"))
            elif kind == "PLANNER_RESPONSE":
                if not metadata.get("started"):
                    metadata["started"] = obj.get("created_at")
                yield from content_parts("assistant", obj.get("response") or obj.get("content") or obj.get("thinking"))
                for call in obj.get("tool_calls") or []:
                    call = json_object(call)
                    yield "tool call", selected_fields(call, ("name", "args", "input"))
            elif kind == "GENERIC":
                yield from content_parts("tool result", obj.get("content"))
            elif kind in TOOL_CALLS:
                yield "tool call", selected_fields(obj, ("tool_name", "name", "parameters", "args"))
            elif kind in TOOL_RESULTS:
                yield "tool result", selected_fields(obj, ("output", "content"))
    if not has_messages:
        yield from legacy


def encode_record(role, body):
    return f"\n\n[{role}]\n{body}".encode("utf-8", errors="replace")


def token_ids(tokenizer, record):
    return tokenizer.encode(record.decode("utf-8"), add_special_tokens=False).ids


def scan(path, tokenizer):
    metadata = {}
    digest = hashlib.sha256()
    total = turns = tools = 0
    prev_role = ""
    for role, body in records(path, metadata):
        record = encode_record(role, body)
        digest.update(len(record).to_bytes(8, "little"))
        digest.update(record)
        total += len(token_ids(tokenizer, record))
        turns += role == "user" and prev_role != "user"
        tools += role.startswith("tool")
        prev_role = role
    project = metadata.get("project") or ""
    # A shared home or temp directory does not establish project continuity.
    if project.rstrip("/") in {str(Path.home()), "/tmp", "/private/tmp", "/"}:
        project = ""
    return Session(path, project, metadata.get("started") or "",
                   metadata.get("identity") or "", digest.hexdigest(), total, turns, tools)


def choose_sessions(sessions, minimum, count, separator_tokens):
    chosen = [[session] for session in sessions if session.tokens >= minimum][:count]
    if len(chosen) == count:
        return chosen
    groups = defaultdict(list)
    for session in sessions:
        if session.tokens < minimum and session.project and session.started:
            groups[session.project].append(session)
    for group in sorted(groups.values(), key=lambda rows: -sum(s.tokens for s in rows)):
        bundle = []
        length = 0
        for session in sorted(group, key=lambda s: (s.started, s.path)):
            length += session.tokens + (separator_tokens if bundle else 0)
            bundle.append(session)
            if length >= minimum:
                chosen.append(bundle)
                bundle, length = [], 0
                if len(chosen) == count:
                    return chosen
    return chosen


def build_prompt(sessions, tokenizer, separator, maximum):
    ids = []
    for i, session in enumerate(sessions):
        if i:
            ids.extend(separator[:maximum - len(ids)])
            if len(ids) == maximum:
                return ids
        for role, body in records(session.path, {}):
            ids.extend(token_ids(tokenizer, encode_record(role, body))[:maximum - len(ids)])
            if len(ids) == maximum:
                return ids
    return ids


def export_requests(path, requests):
    # A private, atomic output even when a prior fixture already exists.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        tmp = Path(output.name)
        try:
            for request in requests:
                json.dump(request, output, separators=(",", ":"))
                output.write("\n")
            output.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="explicit tokenizer.json from the serving checkpoint")
    parser.add_argument("--root", action="append", type=Path, help="override default harness roots")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--min-tokens", type=int)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    if not args.scan_only and args.output_dir is None:
        parser.error("--output-dir is required when exporting")

    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    maximum_context = text_config["max_position_embeddings"]
    family = config.get("model_type")
    if family not in WINDOWS:
        parser.error("expected a Qwen4-35B-A3B or Flash-Next checkpoint")
    default_min, default_max = WINDOWS[family]
    minimum = default_min if args.min_tokens is None else args.min_tokens
    requested_max = default_max if args.max_tokens is None else args.max_tokens
    maximum = min(requested_max, maximum_context - GENERATION)
    if not 0 < minimum <= maximum and not args.scan_only:
        parser.error(f"checkpoint context {maximum_context} cannot fit the requested range plus {GENERATION}")

    tokenizer_path = args.tokenizer or args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    separator = tokenizer.encode("\n\n[Next session in the same project]\n",
                                 add_special_tokens=False).ids

    paths = session_files(args.root or DEFAULT_ROOTS)
    scanned = sorted((scan(path, tokenizer) for path in paths), key=lambda s: -s.tokens)
    digests, identities = set(), set()
    eligible = []
    for session in scanned:
        if session.turns < 2 or not session.tools or session.digest in digests or (
            session.identity and session.identity in identities
        ):
            continue
        eligible.append(session)
        digests.add(session.digest)
        identities.add(session.identity)
    chosen = choose_sessions(eligible, minimum, 4, len(separator))
    print(json.dumps({
        "model_type": family, "checkpoint_context": maximum_context,
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "scanned_files": len(paths), "nonempty_transcripts": sum(s.tokens > 0 for s in scanned),
        "longest_transcript_tokens": scanned[0].tokens if scanned else 0,
        "eligible_sessions": len(eligible),
        "longest_eligible_tokens": eligible[0].tokens if eligible else 0,
        "qualifying_requests": len(chosen) if maximum >= minimum else 0,
        "requested_min_tokens": minimum, "effective_max_tokens": maximum,
    }), flush=True)
    if args.scan_only:
        return
    if len(chosen) < 4:
        parser.exit(2, "Fewer than four independent prompts meet the selected length range.\n")
    requests = []
    for i, group in enumerate(chosen, 1):
        ids = build_prompt(group, tokenizer, separator, maximum)
        if not minimum <= len(ids) <= maximum:
            parser.exit(2, "A selected transcript changed during curation. Run again.\n")
        requests.append({"id": f"harness-{i}", "prompt_ids": ids,
                         "max_tokens": GENERATION, "ignore_eos": True})
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    export_requests(args.output_dir / "w1.jsonl", requests[:1])
    export_requests(args.output_dir / "w4.jsonl", requests)
    print(json.dumps({"prompt_tokens": [len(row["prompt_ids"]) for row in requests],
                      "source_sessions": [len(group) for group in chosen],
                      "max_tokens": GENERATION}))


if __name__ == "__main__":
    main()
