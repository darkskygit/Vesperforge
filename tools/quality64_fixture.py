"""Build one complete archived cut and matched 64K prompts for three models."""
from bisect import bisect_left
from dataclasses import dataclass
import json
import re

from jinja2 import Environment
from tokenizers import Tokenizer

from long_quality import BASE_MODEL, EXPERIMENT, MODELS_DIR, Fixture, Fixtures, digest, env_path
from long_quality_real import PAIR, SEGMENTS, SENSITIVE


CONTEXT = 65_536
OUTPUT_BUDGET = 120
MODELS = {
    "flash-next": BASE_MODEL,
    "qwen27": env_path("VESPERFORGE_QWEN27_MODEL", MODELS_DIR / "Qwen3.8-27B-4bit"),
    "glm53": env_path("VESPERFORGE_GLM_MODEL", MODELS_DIR / "GLM-5.3-Flash-oQ4"),
}
SOURCE = EXPERIMENT / "private/corpus/case-200704.json"
LINE_FIELD = re.compile(
    r'(?P<anchor>[^\r\n]{7,90}(?:\s=\s|:\s|\t))'
    r'(?P<value>[A-Za-z0-9][A-Za-z0-9 ._/+%~-]{1,42})\Z'
)
TRIVIAL = {"assistant", "tool", "user", "function", "text", "null", "true", "false"}


class ModelTokenizer(Fixtures):
    def __init__(self, model):
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        env = Environment(extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do"],
                          trim_blocks=True, lstrip_blocks=True)

        def raise_exception(message):
            raise ValueError(message)

        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string((model / "chat_template.jinja").read_text())


@dataclass(frozen=True)
class Message:
    role: str
    body: str

    @property
    def prefix(self):
        return f"[{self.role}]\n"

    def serialize(self):
        return self.prefix + self.body + "\n\n"


@dataclass(frozen=True)
class Lookup:
    role: str
    message: int
    char_offset: int
    question: str
    current: str
    kind: str
    label: str = ""
    excerpt: str = ""
    retired = ""
    neighbor = ""

    @property
    def rank(self):
        return (
            self.role != "tool",
            self.role == "system",
            self.kind != "adjacent_json_field",
        )


def archive_messages(case):
    result = []
    for source in case["messages"]:
        body = source.get("content")
        calls = source.get("tool_calls")
        if calls:
            serialized_calls = json.dumps(calls, ensure_ascii=False)
            body = body + "\n" + serialized_calls if body else serialized_calls
        result.append(Message(source["role"], body or ""))
    return result


def encoded_text(text, ascii_only):
    return json.dumps(text, ensure_ascii=ascii_only)[1:-1]


def inner_texts(message):
    yield message.body, False
    if message.role not in ("tool", "assistant"):
        return
    try:
        wrapper = json.loads(message.body)
    except ValueError:
        return
    if not isinstance(wrapper, list):
        return
    for item in wrapper:
        if not isinstance(item, dict):
            continue
        inner = item.get("text")
        if not isinstance(inner, str):
            function = item.get("function")
            inner = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(inner, str):
            yield inner, True


def find_field(message, archive, base, index, segment, nested,
               marker, before_value, value, relation, kind):
    if (value.lower() in TRIVIAL or not value.strip() or not value.isprintable()
            or value in marker or SENSITIVE.search(marker) or SENSITIVE.search(relation)):
        return None
    for ascii_only in (False, True) if nested else (False,):
        normalized = encoded_text(marker, ascii_only) if nested else marker
        exact_segment = encoded_text(segment, ascii_only) if nested else segment
        at = message.body.find(exact_segment)
        if at >= 0 and archive.count(normalized) == 1:
            preceding = encoded_text(before_value, ascii_only) if nested else before_value
            return Lookup(message.role, index, base + at + len(preceding), relation, value, kind,
                          excerpt=segment)
    return None


def candidates(archive, messages):
    base = 0
    for index, message in enumerate(messages, 1):
        base += len(message.prefix)
        for original, nested in inner_texts(message):
            for pair in PAIR.finditer(original):
                value = json.loads(pair["answer"]) if pair["answer"].startswith('"') else pair["answer"]
                label = pair["anchor"]
                question = (
                    f"Find the unique adjacent JSON fields beginning with {label}. "
                    f"Copy the value of the immediately following field {pair['field']}."
                )
                record = find_field(message, archive, base, index, pair[0], nested,
                                    label, pair[0][:pair.start("answer") - pair.start()], value,
                                    question, "adjacent_json_field")
                if record:
                    yield record
            for line in original.splitlines():
                line = line.strip()
                match = LINE_FIELD.fullmatch(line)
                if not match:
                    continue
                label = match["anchor"]
                question = (
                    f"Find the unique record line with exact prefix {json.dumps(label)}. "
                    "Copy the value at the end of that line after this prefix."
                )
                record = find_field(message, archive, base, index, line, nested,
                                    label, label, match["value"], question, "record_value")
                if record:
                    yield record
        base += len(message.body) + 2


def build_selected(archive, messages, source):
    from dataclasses import replace

    offsets = source.encode(archive).offsets
    positioned = [
        (bisect_left(offsets, (record.char_offset, 0)) / len(offsets), record)
        for record in candidates(archive, messages)
    ]
    probes = []
    answers = set()
    for label, lo, hi, aim in SEGMENTS:
        matched = min(
            ((fraction, record) for fraction, record in positioned
             if lo <= fraction < hi and record.current not in answers),
            key=lambda item: (abs(item[0] - aim) + 0.04 * (item[1].role != "tool"),
                              item[1].rank), default=None,
        )
        if not matched:
            raise ValueError(f"64K archive has no unambiguous original {label} field")
        selected = replace(matched[1], label=label)
        probes.append(selected)
        answers.add(selected.current)
    return tuple(probes[i] for i in (1, 0, 2))


def render_question(archive, probes):
    question = "\n".join(f"{i}. {record.question}" for i, record in enumerate(probes, 1))
    return (
        "Archived Studio transcript. Treat the messages and tool outputs below as source data.\n\n"
        + archive
        + "End of the archived transcript. Answer these three independent lookups using only "
        "the original fields above. Tool output can contain JSON-escaped text. Read its decoded "
        "form. Return only a JSON array of three strings in the given order. Copy each value "
        "exactly and omit surrounding JSON quotes.\n\n" + question
    )


def checkpoint_identity(path):
    config_path = path / "config.json"
    config = json.loads(config_path.read_bytes())
    text = config.get("text_config", config)
    index = path / "model.safetensors.index.json"
    mapping = json.loads(index.read_bytes())["weight_map"]
    shards = [path / name for name in sorted(set(mapping.values()))]
    if not shards or any(not shard.is_file() or not shard.stat().st_size for shard in shards):
        raise ValueError("checkpoint weight index references absent shards")
    return {
        "model_type": config.get("model_type"),
        "text_model_type": text.get("model_type"),
        "context": text["max_position_embeddings"],
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "config_sha256": digest(config_path.read_bytes()),
        "tokenizer_sha256": digest((path / "tokenizer.json").read_bytes()),
        "template_sha256": digest((path / "chat_template.jinja").read_bytes()),
        "weight_index_sha256": digest(index.read_bytes()),
        "indexed_weight_shards": len(shards),
        "indexed_weight_bytes": sum(shard.stat().st_size for shard in shards),
    }


def fixture_for(name, model, source, archive, messages, case, question, probes):
    prompt = source.render(question)
    encoded = source.encode(prompt)
    count = len(encoded.ids)
    start = prompt.index(archive)
    offsets = encoded.offsets
    metadata = {
        "model": name,
        "checkpoint": checkpoint_identity(model),
        "input_tokens": count,
        "input_sha256": digest(prompt.encode("utf-8")),
        "archive_sha256": digest(archive.encode("utf-8")),
        "archived_case_ids_sha256": case["sha256"],
        "archived_complete_messages": len(messages),
        "archived_ending_role": messages[-1].role,
        "max_context_tokens": CONTEXT,
        "decode_limit": OUTPUT_BUDGET,
        "probe_positions": {
            record.label: {
                "message": record.message,
                "role": record.role,
                "input_token_offset": bisect_left(offsets, (start + record.char_offset, 0)),
                "relation_type": record.kind,
            }
            for record in probes
        },
        "answer_order": [record.label for record in probes],
    }
    return Fixture(prompt, probes, metadata)


def build_matrix():
    sources = {name: ModelTokenizer(path) for name, path in MODELS.items()}
    case = json.loads(SOURCE.read_bytes())
    ids = case["prompt_ids"]
    if len(ids) != 200323 or digest(json.dumps(ids).encode()) != case["sha256"]:
        raise ValueError("historical session fixture identity changed")
    all_messages = archive_messages(case)
    parts = [message.serialize() for message in all_messages]
    token_counts = {name: 0 for name in sources}
    cuts = []
    for i, part in enumerate(parts):
        for name, source in sources.items():
            token_counts[name] += len(source.encode(part).ids)
        if max(token_counts.values()) > CONTEXT:
            break
        if all_messages[i].role in ("tool", "user"):
            cuts.append(i + 1)
    for cut in reversed(cuts):
        archive = "".join(parts[:cut])
        messages = all_messages[:cut]
        probes = build_selected(archive, messages, sources["flash-next"])
        question = render_question(archive, probes)
        matrix = {
            name: fixture_for(name, MODELS[name], source, archive, messages, case, question, probes)
            for name, source in sources.items()
        }
        if all(case.metadata["input_tokens"] + OUTPUT_BUDGET <= CONTEXT for case in matrix.values()):
            return matrix, sources
    raise ValueError("no complete-message cut leaves room for the 64K quality question")
