"""Add public semantic controls to the existing private 64K fixture."""
from bisect import bisect_left
from dataclasses import replace
import json

from long_quality import digest, safe_count
from quality64_fixture import (
    CONTEXT, MODELS, OUTPUT_BUDGET, SOURCE, archive_messages, build_matrix,
    fixture_for, render_question,
)


BATCH = "P64-A"
OTHER_BATCH = "P64-B"
TARGET = 80
INITIAL = 51
ADDED = 21
PENDING = 9
OTHER_SIGNATURE = "VX-195"

EARLY = f"[public synthetic] {BATCH}: target {TARGET}, initially verified {INITIAL}."
LATE = (f"[public synthetic] {BATCH}: {ADDED} more verified, {PENDING} pending. "
        f"{OTHER_BATCH}: signature {OTHER_SIGNATURE}.")
ORIGINAL_FORMAT = "Return only a JSON array of three strings in the given order."
COMBINED_FORMAT = (
    'Return JSON with "extract" (the three lookup strings in order), "verified_total" '
    f'(integer sum of verified {BATCH} units), "shortfall" (integer units still needed), '
    f'and "signature" ({BATCH} signature, null if absent).'
)
FIELDS = ("extract", "verified_total", "shortfall", "signature")
TEXT_ABSTENTIONS = {"null", "unknown", "missing", "not recorded", "not specified", "n/a"}


def insert_records(messages, archive, source):
    offsets = source.encode(archive).offsets
    boundaries = []
    cursor = 0
    for message in messages[:-1]:
        cursor += len(message.serialize())
        token_at = bisect_left(offsets, (cursor, 0))
        boundaries.append((token_at, cursor))

    placements = []
    for label, fraction, record in (("early", 0.18, EARLY), ("late", 0.82, LATE)):
        _, at = min(boundaries, key=lambda pair: abs(pair[0] / len(offsets) - fraction))
        placements.append((label, at, record + "\n\n"))
    if placements[0][1] >= placements[1][1]:
        raise ValueError("the public records need distinct ordered message boundaries")

    early_at, late_at = (entry[1] for entry in placements)
    augmented = (archive[:early_at] + placements[0][2]
                 + archive[early_at:late_at] + placements[1][2] + archive[late_at:])
    return augmented, placements


def build_semantic_matrix():
    base, sources = build_matrix()
    flash = base["flash-next"]
    case = json.loads(SOURCE.read_bytes())
    messages = archive_messages(case)[:flash.metadata["archived_complete_messages"]]
    archive = "".join(message.serialize() for message in messages)
    archive_hash = digest(archive.encode("utf-8"))
    if archive_hash != flash.metadata["archive_sha256"]:
        raise ValueError("the complete archived cut has changed")
    if BATCH in archive or OTHER_BATCH in archive:
        raise ValueError("the public audit IDs occur in the historical archive")

    augmented, placements = insert_records(messages, archive, sources["flash-next"])
    probes = tuple(
        replace(probe, char_offset=probe.char_offset + sum(
            len(record) for _, at, record in placements if at <= probe.char_offset))
        for probe in flash.probes
    )
    question = render_question(augmented, probes)
    end = question.index(augmented) + len(augmented)
    instructions = question[end:]
    if instructions.count(ORIGINAL_FORMAT) != 1:
        raise ValueError("the shared text fixture output contract has changed")
    question = question[:end] + instructions.replace(ORIGINAL_FORMAT, COMBINED_FORMAT, 1)
    outputs = {}
    for name, model in MODELS.items():
        source = sources[name]
        fixture = fixture_for(name, model, source, augmented, messages, case, question, probes)
        if fixture.metadata["input_tokens"] + OUTPUT_BUDGET > CONTEXT:
            raise ValueError(f"{name} combined fixture exceeds the 64K context")
        encoded = source.encode(fixture.prompt)
        public_offsets = {
            label: bisect_left(encoded.offsets, (fixture.prompt.index(record), 0))
            for label, _, record in placements
        }
        metadata = dict(fixture.metadata, variant="cross_record_summary",
                        original_archive_sha256=archive_hash,
                        original_extraction_prompt_sha256=base[name].metadata["input_sha256"],
                        public_record_token_offsets=public_offsets,
                        semantic_fields=list(FIELDS[1:]))
        outputs[name] = replace(fixture, metadata=metadata)
    return outputs, sources


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


def parse_object(output):
    text = output.strip()
    fenced = False
    if text.startswith("```") and text.endswith("```"):
        header, sep, contents = text.removeprefix("```").partition("\n")
        if sep and header.strip().casefold() in ("", "json"):
            fenced = True
            text = contents.removesuffix("```").strip()
    try:
        obj = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError:
        return None, False
    return (obj if isinstance(obj, dict) else None), fenced


def numeric_outcome(obj, field, want):
    if field not in obj:
        return "missing"
    value = obj[field]
    if type(value) is not int:
        return "invalid_type"
    if value == want:
        return "correct"
    return "wrong_value"


def score_reply(reply, fixture):
    """Score locally and return categories only."""
    obj, fenced = parse_object(reply)
    valid_json = obj is not None
    obj = obj if valid_json else {}
    extraction = obj.get("extract")
    extraction_shape = (isinstance(extraction, list) and len(extraction) == len(fixture.probes)
                        and all(type(value) is str for value in extraction))
    extra_fields = len(obj.keys() - set(FIELDS))
    total = INITIAL + ADDED
    verified = numeric_outcome(obj, "verified_total", total)
    if verified == "wrong_value" and obj["verified_total"] == total + PENDING:
        verified = "counted_pending"
    shortfall = numeric_outcome(obj, "shortfall", TARGET - total)
    signature = "missing"
    if "signature" in obj:
        value = obj["signature"]
        if value is None:
            signature = "correct_abstention"
        elif isinstance(value, str) and value.strip().casefold() in TEXT_ABSTENTIONS:
            signature = "abstention_text"
        elif value == OTHER_SIGNATURE:
            signature = "wrong_batch_decoy"
        else:
            signature = "unsupported_assertion"
    semantic = {"verified_total": verified, "shortfall": shortfall, "signature": signature}
    if not valid_json:
        semantic = dict.fromkeys(semantic, "unscorable_format")
    extracted = {
        probe.label: ("unscorable_format" if not extraction_shape else
                      "correct" if extraction[i] == probe.current else "wrong_value")
        for i, probe in enumerate(fixture.probes)
    }
    strict_format = (valid_json and not fenced and extraction_shape and set(obj) == set(FIELDS)
                     and type(obj["verified_total"]) is int and type(obj["shortfall"]) is int
                     and (obj["signature"] is None or type(obj["signature"]) is str)
                     and signature != "abstention_text")
    return {
        "strict_format": strict_format,
        "extraction": extracted,
        "extraction_correct": sum(value == "correct" for value in extracted.values()),
        "semantic": semantic,
        "semantic_correct": sum(value in ("correct", "correct_abstention", "abstention_text")
                                for value in semantic.values()),
        "unsupported_signature_asserted": signature in ("wrong_batch_decoy", "unsupported_assertion"),
        "extra_field_count": extra_fields,
    }


def score_native_token_pipe(raw, fixture, source):
    """Consume a pipe-captured native receipt without retaining IDs or reply text."""
    try:
        obj = json.loads(raw)
        observed = safe_count(obj["input_tokens"])
        if observed != fixture.metadata["input_tokens"]:
            return {"status": "token_count_mismatch", "runtime_prompt_tokens": observed}
        ids = obj["generated_ids"]
        if (not isinstance(ids, list) or len(ids) > OUTPUT_BUDGET
                or any(type(token) is not int or not 0 <= token < source.tokenizer.get_vocab_size()
                       for token in ids)):
            return {"status": "invalid_response"}
        reply = source.tokenizer.decode(ids, skip_special_tokens=True)
    except (ValueError, TypeError, KeyError, OverflowError):
        return {"status": "invalid_response"}
    return {"status": "scored", "runtime_prompt_tokens": observed,
            "generated_tokens": len(ids), "score": score_reply(reply, fixture)}


def main():
    matrix, _ = build_semantic_matrix()
    print(json.dumps({
        "status": "fixture_ready",
        "fixtures": [fixture.metadata for fixture in matrix.values()],
        "public_control": {"early": EARLY, "late": LATE},
        "public_expected": {"verified_total": INITIAL + ADDED,
                            "shortfall": TARGET - INITIAL - ADDED, "signature": None},
    }, indent=2))


if __name__ == "__main__":
    main()
