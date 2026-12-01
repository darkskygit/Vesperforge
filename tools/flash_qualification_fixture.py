"""Adapt the checked context fixtures to the fixed-work timing runner."""

import hashlib
import json

from quality_context import BASE_MODEL, OUTPUT_BUDGET, load_fixtures, score_native_output


def load_case(directory, model, depth):
    if model.resolve(strict=True) != BASE_MODEL.resolve(strict=True):
        raise ValueError("fixture_model_mismatch")
    key = f"{depth}k"
    source, fixtures = load_fixtures((key,))
    fixture, ids = fixtures[key]
    metadata = json.loads((directory / "report.json").read_text())["fixtures"][key]
    frozen = json.loads((directory / f"{key}.ids.json").read_text())
    digest = hashlib.sha256(json.dumps(ids).encode("ascii")).hexdigest()
    if (ids != frozen["prompt_ids"] or metadata["prompt_ids_sha256"] != digest
            or metadata["input_sha256"] != fixture.metadata["input_sha256"]
            or metadata["input_tokens"] != len(ids)):
        raise ValueError("fixture_identity_mismatch")
    return {"ids": ids, "budget": OUTPUT_BUDGET, "fixture": fixture, "source": source}


def score_case(_model, case, tokens):
    result = score_native_output(json.dumps({
        "input_tokens": len(case["ids"]),
        "generated_ids": tokens,
        "finish_reason": "length",
    }), case["fixture"], case["source"])
    if result["status"] != "scored":
        raise ValueError("fixture_score_error")
    return result["score"]
