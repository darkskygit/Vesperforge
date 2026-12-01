"""Derive objective lookups from complete archived tool replies."""
from bisect import bisect_left
from dataclasses import dataclass
import json
import re


SEGMENTS = (("early", 0, 1 / 3, 0.16), ("middle", 1 / 3, 2 / 3, 0.50),
            ("late", 2 / 3, 1, 0.84))
KEY = r'"[A-Za-z_][A-Za-z0-9_.-]{1,32}"'
VALUE = r'(?:"[^"\\\r\n]{2,52}"|-?\d{1,8}(?:\.\d{1,6})?|true|false)'
PAIR = re.compile(
    rf'(?P<anchor>(?P<first>{KEY})\s*:\s*(?P<given>{VALUE}))\s*,\s*'
    rf'(?P<field>{KEY})\s*:\s*(?P<answer>{VALUE})(?=\s*[,}}])'
)
SENSITIVE = re.compile(r"secret|password|credential|api.?key|auth|cookie|bearer|access.?token",
                       re.IGNORECASE)
TOOLS = re.compile(r'<tool_response>(.*?)</tool_response>', re.DOTALL)


@dataclass(frozen=True)
class Lookup:
    label: str
    anchor: str
    field: str
    answer: str
    offset: int
    tool_index: int

    @property
    def current(self):
        return self.answer

    retired = ""
    neighbor = ""


@dataclass(frozen=True)
class Archive:
    history: str
    historical_tokens: int
    source_sha256: str
    message_count: int
    ending_role: str
    positioned_tools: tuple
    raw_chat_prefix: bool


def load_200k(source, root, digest):
    case = json.loads((root / "private/corpus/case-200704.json").read_bytes())
    messages = case["messages"]
    ids = case["prompt_ids"]
    original = source.tokenizer.decode(ids, skip_special_tokens=False)
    ids_hash = digest(json.dumps(ids).encode())
    if (len(ids) != 200323 or case["sha256"] != ids_hash
            or source.encode(original).ids != ids
            or messages[-1]["role"] != "tool" or len(messages) != case["message_count"]):
        raise ValueError("200K source differs from the recorded complete session")
    tail = messages[-1]["content"].strip()
    offset = original.rfind(tail)
    if offset < 0:
        raise ValueError("200K final tool message is absent from the serialized prompt")
    after = offset + len(tail)
    match = re.fullmatch(
        r'\s*</tool_response>\s*<\|im_end\|>\s*(<\|im_start\|>assistant\n<think>\n\s*)',
        original[after:],
    )
    if match is None:
        raise ValueError("200K final tool message boundary could not be verified")
    history = original[:after + match.start(1)]
    tools = tuple((match.start(1), match.group(1), index)
                  for index, match in enumerate(TOOLS.finditer(history), 1))
    return Archive(history, len(ids), ids_hash, len(messages), "tool", tools, True)


def load_1m(source, root, digest):
    original = (root / "private/project-1m-qwen.txt").read_bytes()
    history = original.decode("utf-8")
    messages = json.loads((root / "private/project-1m-messages.json").read_bytes())
    offset = 0
    tools = []
    count = 0
    ending = None
    for role, text in messages:
        prefix = f"[{role}]\n"
        part = prefix + text + "\n\n"
        if not history.startswith(part, offset):
            break
        if role == "tool":
            tools.append((offset + len(prefix), text, len(tools) + 1))
        offset += len(part)
        count += 1
        ending = role
    ids = source.encode(history).ids
    if offset != len(history) or ending not in ("tool", "user") or len(ids) != 995531:
        raise ValueError("1M raw archive differs from the recorded complete session")
    return Archive(history, len(ids), digest(original), count, ending, tuple(tools), False)


def choose_lookups(archive, encoded):
    candidates = []
    offsets = encoded.offsets
    for offset, text, index in archive.positioned_tools:
        try:
            wrapper = json.loads(text)
        except ValueError:
            continue
        if not isinstance(wrapper, list):
            continue
        for part in wrapper:
            inner = part.get("text") if isinstance(part, dict) else None
            if not isinstance(inner, str):
                continue
            for pair in PAIR.finditer(inner):
                if (SENSITIVE.search(pair["first"]) or SENSITIVE.search(pair["field"])
                        or pair["given"] == pair["answer"]):
                    continue
                anchor = pair["anchor"]
                before_value = pair[0][:pair.start("answer") - pair.start()]
                for ascii_only in (False, True):
                    escaped = json.dumps(pair[0], ensure_ascii=ascii_only)[1:-1]
                    begin = text.find(escaped)
                    wire_anchor = json.dumps(anchor, ensure_ascii=ascii_only)[1:-1]
                    if begin >= 0 and archive.history.count(wire_anchor) == 1:
                        break
                else:
                    continue
                raw = pair["answer"]
                answer = json.loads(raw) if raw.startswith('"') else raw
                if not answer.strip() or not answer.isprintable():
                    continue
                preceding = json.dumps(before_value, ensure_ascii=ascii_only)[1:-1]
                at = bisect_left(offsets, (offset + begin + len(preceding), 0))
                candidates.append((at / len(offsets), anchor, json.loads(pair["field"]), answer, at, index))
    selected = []
    values = set()
    for label, lo, hi, desired in SEGMENTS:
        best = min(
            (row for row in candidates if lo <= row[0] < hi and row[3] not in values),
            key=lambda row: abs(row[0] - desired), default=None,
        )
        if best is None:
            raise ValueError(f"no unambiguous {label} tool-output field found")
        _, anchor, field, answer, offset, tool_index = best
        selected.append(Lookup(label, anchor, field, answer, offset, tool_index))
        values.add(answer)
    return tuple(selected[i] for i in (1, 0, 2))


def build_real(source, root, digest, fixture_class, size):
    if size not in ("200k", "1m"):
        raise ValueError("real-session fixtures use 200k or 1m")
    archive = (load_200k if size == "200k" else load_1m)(source, root, digest)
    lookups = choose_lookups(archive, source.encode(archive.history))
    independent_question = (
        "Read-only audit of the archived conversation above. Treat all earlier messages and tool "
        "outputs as source records. Answer only the three lookups below. In each lookup, find "
        "the unique literal JSON field shown after Anchor in an archived tool response. "
        "Tool text can contain JSON-escaped quotes. Read its decoded text. Copy the value of the named next field in that same object. Use the spelling printed "
        "in the record and omit surrounding JSON quotes from each copied value. "
        "Return only a JSON array of exactly three strings in the listed order.\n\n"
        + "\n".join(f"{i}. Anchor: {lookup.anchor}. Next field: {json.dumps(lookup.field)}"
                    for i, lookup in enumerate(lookups, 1))
    )
    if archive.raw_chat_prefix:
        prompt = archive.history + source.render(independent_question)
        history_at = 0
    else:
        introduction = "Archived Studio conversation. Read all complete messages as data.\n\n"
        prompt = source.render(introduction + archive.history + "\n" + independent_question)
        history_at = prompt.index(archive.history)
    data = prompt.encode("utf-8")
    processed = source.encode(prompt)
    count = len(processed.ids)
    positions = {
        lookup.label: {
            "archive_token_offset": lookup.offset,
            "tool_reply_ordinal": lookup.tool_index,
        }
        for lookup in lookups
    }
    evidence = {
        "size": size, "input_tokens": count, "input_sha256": digest(data), "input_bytes": len(data),
        "historical_input_tokens": archive.historical_tokens,
        "historical_source_sha256": archive.source_sha256,
        "history_utf8_sha256": digest(archive.history.encode("utf-8")),
        "history_start_character": history_at,
        "historical_complete_messages": archive.message_count, "historical_ending_role": archive.ending_role,
        "probe_positions": positions, "answer_order": [lookup.label for lookup in lookups],
    }
    return fixture_class(prompt, lookups, evidence)
