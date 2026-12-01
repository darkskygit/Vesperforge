#!/usr/bin/env python3
"""Gate one-model Flash-Next 2/4-lane decoding with the frozen 8K case."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    assert digest(args.batch_binary) == args.batch_sha256
    assert digest(args.render_binary) == args.render_sha256
    sys.path[:0] = [str(args.fixture_tools), str(args.private_quality_tools)]
    from batch_lane_qa import CARDS, PEER, answer_score, load_private, render_card
    from quality_context import BASE_MODEL
    from tokenizers import Tokenizer

    spec = SimpleNamespace(binary=args.render_binary, model=BASE_MODEL,
                           private_quality_tools=args.private_quality_tools)
    private_lane, private_score = load_private(spec)
    cards = tuple(CARDS[:3]) + (PEER,)
    public = [render_card(spec, card, length) for card, length in
              zip(cards, (7461, 7506, 7579, 7579))]
    lanes = [private_lane, *public]
    # The current CLI renders on CPU before model load. Its stop list matches
    # the native checkpoint tokenizer wrapper used in solo serving.
    prompt = subprocess.run(
        [str(args.render_binary), "--model", str(BASE_MODEL), "--dry-run", "--json",
         "--prompt-file", "-"],
        input=b"Reply in one word.", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, timeout=30,
    )
    eos = json.loads(prompt.stdout)["eos_token_ids"]
    payload = {"prompts":[lane.ids for lane in lanes], "eos":eos, "steps":args.steps}
    env = {key:value for key,value in os.environ.items() if not key.startswith("VESPERFORGE_")}
    env.update({
        "VESPERFORGE_FLASH_PREFILL_CHUNK":"1024-full", "VESPERFORGE_FLASH_PREFILL_PAIR":"1",
        "VESPERFORGE_FLASH_KV_REUSE":"1", "VESPERFORGE_GDN_DECODE_FUSED":"1",
        "VESPERFORGE_FLASH_DECODE_EVAL_LAYERS":"48", "VESPERFORGE_FLASH_DECODE_ASYNC":"1",
        "VESPERFORGE_FLASH_DECODE_MOE":"1", "VESPERFORGE_DECODE_DEVICE_ARGMAX":"1",
    })
    if args.prepare_only:
        assert len(lanes) == 5 and len({tuple(lane.ids) for lane in lanes}) == 5
        assert len(lanes[0].ids) == 7544 and len(lanes[3].ids) == len(lanes[4].ids)
        assert all(7168 <= len(lane.ids) <= 8192 for lane in lanes) and eos
        return {"status":"pass","scope":"CPU fixture preparation",
                "distinct_prompts":5,"input_lengths":[len(lane.ids) for lane in lanes],
                "meaningful_eos_ids":len(eos)}
    child = subprocess.run([str(args.batch_binary), str(BASE_MODEL)],
                           input=json.dumps(payload).encode("ascii"), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, env=env, timeout=args.timeout)
    receipt = json.loads(child.stdout)
    if child.returncode or receipt.get("status") != "complete":
        return {"status":"error","stage":receipt.get("stage","native")}
    tokenizer = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))

    def score(lane, sequence):
        fixture = lanes[lane]
        ids = sequence["ids"]
        why = "eos" if sequence["eos_index"] is not None else "length"
        text = tokenizer.decode(ids, skip_special_tokens=True)
        if lane == 0:
            scored = private_score[0](ids, why, len(fixture.ids))
        else:
            scored = answer_score(text, fixture.card, why)
        foreign = (canary for card in cards if card != fixture.card for canary in card.canaries)
        hits = sum(canary.casefold() in text.casefold() for canary in foreign)
        if lane:
            hits += sum(needle.casefold() in text.casefold() for needle in private_score[1])
        return dict(scored, foreign_canary_hits=hits, generated_tokens=len(ids),
                    first_eos_index=sequence["eos_index"])

    single = {}
    regular = None
    passed = receipt["one_model_process"]
    for arm in receipt["single"] + receipt["batch"]:
        visible = arm.pop("visible")
        arm["quality"] = [score(lane, seq) for lane, seq in zip(arm["order"], visible)]
        passed &= arm["exact_context_boundary"]
        passed &= all(row["answer"] and row["complete"] and row["foreign_canary_hits"] == 0
                      for row in arm["quality"])
        if arm["width"] == 1:
            single[arm["order"][0]] = visible[0]
            continue
        width = arm["width"]
        arm["visible_exact_vs_solo"] = all(seq == single[lane]
                                         for lane, seq in zip(arm["order"], visible))
        arm["fixed_exact_vs_solo"] = all(row["same"] for row in arm["comparisons"])
        passed &= arm["visible_exact_vs_solo"] and arm["fixed_exact_vs_solo"]
        passed &= (arm["native_ticks"] == args.steps and
                   arm["shared_layer_groups"] == args.steps * 48 and
                   arm["fused_expert_layer_groups"] == args.steps * 48)
        if arm["arm"] == "four":
            regular = dict(zip(arm["order"], visible))
        elif arm["arm"] in ("four_permuted", "four_peer_replaced"):
            arm["retained_peers_visible_exact"] = all(seq == regular[lane]
                for lane, seq in zip(arm["order"], visible) if lane in regular)
            passed &= arm["retained_peers_visible_exact"]

    receipt["status"] = "pass" if passed else "quality_or_route_failed"
    receipt["source_revision"] = args.revision
    receipt["binary_sha256"] = args.batch_sha256
    receipt["old_fixture_revisions"] = {"lane":"2f9683f","private":"b51c8ee"}
    receipt["swap_increase_bytes"] = max(0, receipt["swap_used_after_bytes"] -
                                         receipt["swap_used_before_bytes"])
    solo_seconds = sum(arm["decode_seconds"] for arm in receipt["single"][:4])
    receipt["serial_four_decode_seconds"] = solo_seconds
    receipt["serial_four_aggregate_tok_s"] = args.steps * 4 / solo_seconds
    for arm in receipt["batch"]:
        controls = [receipt["single"][lane] for lane in arm["order"]]
        serial_seconds = sum(control["decode_seconds"] for control in controls)
        arm["matched_serial_tok_s"] = args.steps * arm["width"] / serial_seconds
        arm["speedup_vs_serial"] = serial_seconds / arm["decode_seconds"]
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-binary", type=Path, required=True)
    parser.add_argument("--batch-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--render-binary", type=Path, required=True)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--fixture-tools", type=Path, required=True)
    parser.add_argument("--private-quality-tools", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if not 32 <= args.steps <= 64:
        parser.error("use 32 to 64 decode steps")
    try:
        report = run(args)
    except Exception as error:
        report = {"status":"error","error_class":type(error).__name__}
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
