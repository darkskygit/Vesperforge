#!/usr/bin/env python3
"""Verify historical speed comparators without exposing session content."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

from long_quality import BASE_MODEL, EXPERIMENT, LONG_MODEL, MODEL_NAME, RESULTS, digest, identity, save
from tokenizers import Tokenizer


def row(file, line):
    return json.loads((EXPERIMENT / file).read_text().splitlines()[line - 1])


def speed_row(engine, size, mode, file, line):
    data = row(file, line)
    common = {"engine": engine, "size": size, "mode": mode, "source": f"{file}:{line}"}
    if "error" in data:
        assert engine == "tensorfold" and "UnsupportedFlashRope" in str(data["startup_detail"])
        return dict(common, status="unsupported", error_category="UnsupportedFlashRope")

    usage = data.get("usage", {})
    metrics = {
        "input_tokens": data.get("input", usage.get("prompt_tokens")),
        "output_tokens": data.get("output", usage.get("completion_tokens")),
        "ttft_seconds": data.get("ttft", data.get("ttft_s")),
        "wall_seconds": data.get("wall", data.get("total", data.get("elapsed_s"))),
        "effective_prefill_tok_s": data.get("pp", data.get("effective_prefill_tps")),
        "decode_tok_s": data.get("tg", data.get("decode", data.get("decode_tps_estimate"))),
        "cached_tokens": data.get("cache", data.get("cached",
                                  (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))),
    }
    if data.get("model") and engine != "tensorfold":
        assert data["model"] == MODEL_NAME
    assert metrics["input_tokens"] == (200323 if size == "200k" else 995531)
    assert metrics["output_tokens"] == (512 if size == "200k" else 128)
    assert not metrics["cached_tokens"]
    assert abs(metrics["effective_prefill_tok_s"] -
               metrics["input_tokens"] / metrics["ttft_seconds"]) < 0.01
    return dict(common, status="measured", **metrics)


def verify():
    tokenizer = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    historical_case = EXPERIMENT / "private/corpus/case-200704.json"
    case = json.loads(historical_case.read_bytes())
    ids = case["prompt_ids"]
    ids_hash = digest(json.dumps(ids).encode())
    assert len(ids) == 200323 and case["sha256"] == ids_hash
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert tokenizer.encode(decoded, add_special_tokens=False).ids == ids

    project_path = EXPERIMENT / "private/project-1m-qwen.txt"
    project = project_path.read_bytes()
    assert len(tokenizer.encode(project.decode("utf-8"), add_special_tokens=False).ids) == 995531

    base, long = identity(BASE_MODEL), identity(LONG_MODEL)
    assert all(base[key] == long[key] for key in (
        "tokenizer_sha256", "template_sha256", "weight_index_sha256", "tensor_bytes", "shards"
    ))
    for shard in BASE_MODEL.glob("*.safetensors"):
        assert shard.samefile(LONG_MODEL / shard.name)
    original_tf_model = EXPERIMENT / "models" / MODEL_NAME
    assert BASE_MODEL.samefile(original_tf_model)
    revision = json.loads((EXPERIMENT / "flash-next-verified.json").read_bytes())
    assert revision["repo"].split("/")[1] == MODEL_NAME

    for file, line, field in (
        ("omlx-fixed-results.jsonl", 4, "source_sha256"),
        ("omlx-fixed-results.jsonl", 8, "source_sha256"),
        ("private/results/studio-oq4e-flash-next-auto.jsonl", 2, "prompt_sha256"),
        ("private/results/studio-oq4e-flash-next-no-drafts.jsonl", 2, "prompt_sha256"),
    ):
        assert row(file, line)[field] == ids_hash
    assert row("qwen-verified-awake.jsonl", 5)["roundtrip"]
    assert row("qwen-verified-mtp.jsonl", 2)["roundtrip"]

    speed = [
        ("omlx", "200k", "mtp_off", "omlx-fixed-results.jsonl", 8),
        ("omlx", "200k", "mtp_on", "omlx-fixed-results.jsonl", 4),
        ("tensorfold", "200k", "drafts_off", "private/results/studio-oq4e-flash-next-no-drafts.jsonl", 2),
        ("tensorfold", "200k", "mtp_copies", "private/results/studio-oq4e-flash-next-auto.jsonl", 2),
        ("mlx-serve", "200k", "mtp_off", "qwen-verified-awake.jsonl", 5),
        ("mlx-serve", "200k", "mtp_on", "qwen-verified-mtp.jsonl", 2),
        ("omlx", "1m", "mtp_off_yarn4", "studio-million.jsonl", 1),
        ("mlx-serve", "1m", "mtp_off_yarn4", "studio-million.jsonl", 7),
        ("tensorfold", "1m", "yarn4", "studio-million.jsonl", 13),
    ]
    report = {
        "action": "historical_speed_audit",
        "experiment_root": str(EXPERIMENT),
        "method": "Read-only verification of saved session speed metrics; no historical answer available",
        "local_revision_receipt": revision,
        "base_checkpoint": base,
        "long_checkpoint": long,
        "shard_identity": "all 21 views resolve to the same local files",
        "prompts": [
            {
                "file": str(historical_case.relative_to(EXPERIMENT)),
                "input_tokens": len(ids),
                "prompt_ids_sha256": ids_hash,
                "wire": {
                    "TensorFold": "raw completions with original token IDs; recorded hash matched",
                    "oMLX": "raw completions with round-tripped text; recorded source ID hash matched",
                    "MLX-Serve": "recorded round-trip true and matched count; row did not store source hash",
                },
            },
            {
                "file": str(project_path.relative_to(EXPERIMENT)),
                "input_tokens": 995531,
                "utf8_sha256": digest(project),
                "wire": "shared raw-completion text file; historical rows report matched input count",
            },
        ],
        "rows": [speed_row(*entry) for entry in speed],
        "notes": [
            "TensorFold's historical --drafter none result used MTP copies; "
            "the drafts-off comparator comes from the separate --no-drafts receipt.",
            "The single-stream speed receipts did not capture comparable process-memory peaks.",
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(tempfile.mkdtemp(prefix=f"{now}-audit-", dir=RESULTS))
    save(folder / "report.json", report)
    print(f"Report {folder / 'report.json'}")
    for metrics in report["rows"]:
        print(metrics["engine"], metrics["size"], metrics["mode"],
              metrics.get("effective_prefill_tok_s", metrics.get("error_category")),
              metrics.get("decode_tok_s", ""))


if __name__ == "__main__":
    verify()
