#!/usr/bin/env python3
"""Exercise the normal Flash-Next JSONL CLI with exclusive GPU access."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from queue import Queue
from threading import Thread
from types import SimpleNamespace

from flash_bench_lease import measurement_lease


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode("ascii")).hexdigest()


def fixture_set(depth, renderer, fixture_tools, quality_tools, frozen_root):
    """Return the four matched prompts, a peer replacement, and a scorer."""
    sys.path[:0] = [str(fixture_tools), str(quality_tools)]
    from batch_lane_qa import CARDS, PEER, answer_score, render_card
    from quality_context import BASE_MODEL, load_fixtures, score_native_output
    from tokenizers import Tokenizer

    name = f"{depth}k"
    source, fixtures = load_fixtures((name,))
    fixture, real = fixtures[name]
    real = list(real)
    frozen = json.loads((frozen_root / f"{name}.ids.json").read_text())
    metadata = json.loads((frozen_root / "report.json").read_text())["fixtures"][name]
    assert real == frozen["prompt_ids"] and ids_hash(real) == metadata["prompt_ids_sha256"]
    spec = SimpleNamespace(binary=renderer, model=BASE_MODEL)
    lengths = tuple(len(real) + offset for offset in (-83, -38, 35))
    public = [render_card(spec, card, length) for card, length in zip(CARDS[:3], lengths)]
    peer = render_card(spec, PEER, lengths[-1])
    prompts = {"real": real, **{lane.label: lane.ids for lane in [*public, peer]}}
    cards = {lane.label:lane.card for lane in [*public, peer]}
    assert len({ids_hash(ids) for ids in prompts.values()}) == 5
    tokenizer = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))

    def score(label, ids, finish):
        visible = tokenizer.decode(ids, skip_special_tokens=True)
        if label == "real":
            raw = json.dumps({"generated_ids":ids,"input_tokens":len(real),"finish_reason":finish})
            result = score_native_output(raw, fixture, source)
            assert result["status"] == "scored"
            q = result["score"]
            own = {"answer":q["correct"]==q["total"],"correct":q["correct"],"total":q["total"],
                   "strict_format":q["strict_format"]}
        else:
            own = answer_score(visible, cards[label], finish)
        foreign = (value for card in cards.values() if card != cards.get(label)
                   for value in card.canaries)
        hits = sum(value.casefold() in visible.casefold() for value in foreign)
        if label != "real":
            hits += sum(pr.current.casefold() in visible.casefold() for pr in fixture.probes
                        if len(pr.current) >= 12)
        return dict(own, foreign_canary_hits=hits)

    return BASE_MODEL, prompts, score


def save_receipt(path, report):
    if path is None:
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


FEATURE_FLAGS = {
    "prep":"VESPERFORGE_FLASH_PREP_QK",
    "ple":"VESPERFORGE_PLE_PACKED_ROW",
    "bank":"VESPERFORGE_FLASH_QSA_INDEX_BANK",
    "hc":"VESPERFORGE_FLASH_HC_CROSS_WRITE",
    "selector":"VESPERFORGE_FLASH_QSA_SINGLETON",
}
FEATURE_WITNESSES = {
    "prep":"prep_qk_calls", "ple":"ple_packed_decode_calls", "bank":"qsa_bank_updates",
    "hc":"hc_cross_writes", "selector":"qsa_selector_calls",
}


def stage1_options(parser):
    parser.add_argument("--m1",action="store_true")
    parser.add_argument("--flash-feature",action="append",choices=tuple(FEATURE_FLAGS),default=[])


def validate_stage1(args):
    if "selector" in args.flash_feature and (args.depth != 16 or args.widths != [1]):
        raise ValueError("selector comparison requires 16K singleton")


def stage1_routes(args, summary):
    if not args.m1 and not args.flash_feature:
        return True
    return (summary.get("m1_cache_enabled") == args.m1 and
            (not args.m1 or summary.get("m1_decode_transitions",0)>0) and
            all((summary.get(field,0)>0) == (feature in args.flash_feature)
                for feature,field in FEATURE_WITNESSES.items()))


def candidate_env(args):
    env = {k:v for k,v in os.environ.items() if not k.startswith("VESPERFORGE_")}
    # Keep the baseline batch control explicit when running against a newer binary.
    env.update(VESPERFORGE_FLASH_PREFILL_GROUP8_LONG="0",
               VESPERFORGE_FLASH_BATCH_INDEXED_QSA="0",
               VESPERFORGE_FLASH_BATCH_QK_PREP="0",
               VESPERFORGE_FLASH_QSA_INDEXED_DECODE="0",
               VESPERFORGE_FLASH_GDN_TB12="0",
               VESPERFORGE_FLASH_GDN_PREFILL_PREWORK="0")
    for feature in ("prep", "ple", "bank"):
        env[FEATURE_FLAGS[feature]] = "0"
    if args.hoist:
        env["VESPERFORGE_FLASH_BATCH_HOIST"] = "1"
    if args.projection == "wide":
        env["VESPERFORGE_BATCH_EXACT_LANES"] = "0"
    elif args.projection == "attention-wide":
        assert args.hoist
        env["VESPERFORGE_FLASH_BATCH_ATTENTION_WIDE_QMV"] = "1"
    elif args.hoist:
        env["VESPERFORGE_BATCH_EXACT_LANES"] = "1"
    if args.projection == "row-exact":
        assert args.hoist
        env["VESPERFORGE_BATCH_ROW_EXACT_QMV"] = "1"
    if args.hc_v2:
        env["VESPERFORGE_FLASH_HC_V2"] = "1"
    if args.m1:
        env["VESPERFORGE_FLASH_BATCH_M1_CACHE"] = "1"
        env["VESPERFORGE_OWN_PREFILL_TAIL"] = "1"
    for feature in args.flash_feature:
        env[FEATURE_FLAGS[feature]] = "1"
    return env


PROJECTION_COUNTS = ("shared_gdn_projection_layers_by_width", "shared_full_projection_layers_by_width",
                     "shared_ple_projection_layers_by_width", "wide_attention_projection_layers_by_width")


def hoist_routes(args, summary, width):
    actual = [summary[key][width] for key in PROJECTION_COUNTS]
    n = summary["native_batch_ticks_by_width"][width] if args.hoist else 0
    expected = [36*n, 12*n, n, 48*n*(args.projection in ("wide","attention-wide"))]
    shared = summary.get("row_exact_qmv_groups_by_width", [0]*5)[width]
    return actual == expected and (shared > 0) == bool(n and args.projection == "row-exact")


def cli_call(args, model, width, payload, margins=False):
    read_fd, write_fd = os.pipe()
    captured = bytearray()

    def read_frames():
        with os.fdopen(read_fd, "rb") as stream:
            captured.extend(stream.read())

    reader = Thread(target=read_frames)
    reader.start()
    try:
        env = candidate_env(args)
        env["VESPERFORGE_BATCH_COMPARE_FD"] = str(write_fd)
        if margins:
            env["VESPERFORGE_BATCH_COMPARE_MARGINS"] = "1"
        # The anonymous regular file gives fixed workloads deterministic cohort
        # admission and keeps private prompts and predictions off durable paths.
        with tempfile.TemporaryFile() as request_file:
            request_file.write(payload)
            request_file.seek(0)
            source = request_file.fileno()
            child = subprocess.run([str(args.binary), "--model", str(model), "--requests",
                                    f"/dev/fd/{source}", "--streams", str(width)], env=env,
                                   pass_fds=(write_fd,source), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, timeout=args.timeout)
    finally:
        os.close(write_fd)
        reader.join()
    rows = [json.loads(line) for line in child.stdout.splitlines()]
    frames = {row["id"]: row for row in map(json.loads, captured.splitlines())}
    summary = next(row for row in rows if row["type"] == "summary")
    return child.returncode, {row["id"]:row for row in rows if row["type"] == "request"}, frames, summary


def pipe_check(args, model):
    env = candidate_env(args)
    command = [str(args.binary),"--model",str(model),"--requests","-","--streams","4"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env) as child:
        out = Queue()
        def read_stdout():
            for line in child.stdout:
                out.put(json.loads(line))
        reader = Thread(target=read_stdout, daemon=True)
        reader.start()
        try:
            first = {"id":"warm", "prompt_ids":[42]*1025, "max_tokens":2, "ignore_eos":True}
            second = {"id":"second", "prompt":"Say hello in one sentence.", "max_tokens":6,
                      "ignore_eos":True}
            next_bytes = json.dumps(second).encode("ascii")
            child.stdin.write((json.dumps(first)+"\n").encode("ascii") + next_bytes[:9])
            child.stdin.flush()
            warm = out.get(timeout=args.timeout)
            assert warm["id"]=="warm" and warm["status"]=="completed" and warm["output_tokens"]==2
            assert not child.stdin.closed and child.poll() is None
            child.stdin.write(next_bytes[9:] + b"\n")
            child.stdin.flush()
            later = out.get(timeout=args.timeout)
            assert later["id"]=="second" and later["status"]=="completed" and later["output_tokens"]==6
            assert not child.stdin.closed and child.poll() is None
            child.stdin.close()
            summary = out.get(timeout=30)
            assert summary["type"]=="summary" and summary["completed"]==2
            assert later["slot"]==warm["slot"] and max(summary["slot_admissions"])==2
            assert child.wait(timeout=30)==0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    return {"status":"pass","first_reply_before_eof":True,"partial_line_did_not_block":True,
            "second_reply_before_eof":True,"slot_reused":True,"warmup_input_tokens":1025,
            "warmup_output_tokens":2}


def difference(reference, candidate, ref_eos, got_eos):
    a,b=reference["ids"],candidate["ids"]
    mismatch=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), None)
    if mismatch is None and len(a)!=len(b):
        mismatch=min(len(a),len(b))
    margins=None
    if mismatch is not None and "margins" in reference and "margins" in candidate:
        margins = {"reference":reference["margins"][mismatch] if mismatch<len(a) else None,
                   "candidate":candidate["margins"][mismatch] if mismatch<len(b) else None}
    return {"first_mismatch_index":mismatch,"eos_prefix_exact":a[:ref_eos]==b[:got_eos],
            "fixed_exact":mismatch is None,"first_mismatch_top2_margin":margins}


def diagnose(args, model, prompts):
    regular=requests_for(prompts,"fixed")
    def measure(width, requests):
        data=("\n".join(json.dumps(req,separators=(",",":")) for req in requests)+"\n").encode("ascii")
        code,rows,frames,summary=cli_call(args,model,width,data,margins=True)
        assert not code and summary["completed"]==4
        assert all(len(v["ids"])==len(v["margins"])==256 for v in frames.values())
        return rows,frames

    def comparisons(base, test):
        a,ra=base
        b,rb=test
        return {key:difference(ra[key],rb[key],a[key]["first_eos_index"],b[key]["first_eos_index"])
                for key in ra if key in rb}

    solo=measure(1,regular)
    two=measure(2,regular)
    four=measure(4,regular)
    permuted=measure(4,[regular[i] for i in (3,0,2,1)])
    replaced=measure(4,[*regular[:3],
        {"id":"lane-d","prompt_ids":prompts["lane-d"],"max_tokens":256,"ignore_eos":True}])
    results={"two_vs_serial":comparisons(solo,two),"four_vs_serial":comparisons(solo,four),
             "permuted_vs_regular":comparisons(four,permuted),
             "replacement_retained_peers":comparisons(four,replaced)}
    exact=all(v["fixed_exact"] for section in results.values() for v in section.values())
    return {"status":"pass" if exact else "fail","projection":args.projection,"comparisons":results}


def requests_for(prompts, scenario):
    order = ("real","lane-a","lane-b","lane-c")
    if scenario == "fixed":
        return [{"id":key,"prompt_ids":prompts[key],"max_tokens":256,"ignore_eos":True}
                for key in order]
    params = [("real",48,False), ("lane-a",7,True), ("lane-b",256,True), ("lane-c",48,False),
              ("lane-d",56,True)]
    requests = [{"id":key,"prompt_ids":prompts[key],"max_tokens":cap,"ignore_eos":force}
                for key,cap,force in params]
    requests.insert(4, {"id":"over-context","prompt_ids":[42],"max_tokens":2**63})
    requests.append({"id":"one-token","prompt_ids":prompts["lane-a"],"max_tokens":1,"ignore_eos":True})
    return requests


def run(args):
    validate_stage1(args)
    assert sha(args.binary) == args.binary_sha256 and sha(args.renderer) == args.renderer_sha256
    assert set(args.widths) <= {1,2,4} and len(set(args.widths)) == len(args.widths)
    if not args.prepare_only:
        assert args.widths[0] == 1
    model,prompts,score = fixture_set(args.depth,args.renderer,args.fixture_tools,args.quality_tools,
                                     args.frozen_root)
    requests = requests_for(prompts,args.scenario)
    keys = [request["id"] for request in requests if request["id"] != "over-context"]
    workload = {
        "depth":args.depth, "scenario":args.scenario, "widths":args.widths,
        "m1":args.m1,"flash_features":args.flash_feature,"compare_m1":args.compare_m1,
        "prompts":{label:{"tokens":len(ids),"sha256":ids_hash(ids)}
                   for label,ids in prompts.items()},
    }
    if args.prepare_only:
        return {"status":"pass","workload":workload}
    if args.reference_hc:
        assert args.hc_v2 and args.scenario=="fixed"
        assert sha(args.reference_hc)==args.reference_sha256
    with measurement_lease(args.lease_state):
        if args.scenario == "pipe":
            return pipe_check(args,model)
        if args.scenario == "diagnose":
            return diagnose(args,model,prompts)
        return measured_run(args,model,prompts,score,requests,keys,workload)


def measured_run(args,model,prompts,score,requests,keys,workload):
    payload = ("\n".join(json.dumps(request,separators=(",",":")) for request in requests)+"\n").encode("ascii")
    baseline = None
    checked_reference = None
    if args.reference_hc:
        ref_env = {k:v for k,v in os.environ.items() if not k.startswith("VESPERFORGE_")}
        ref_env["VESPERFORGE_FLASH_HC_V2"] = "1"
        ref = subprocess.run([str(args.reference_hc), "--quality-bench", str(model), "256"],
             input=json.dumps(prompts["real"]).encode("ascii"), env=ref_env, stdout=subprocess.PIPE,
             stderr=subprocess.PIPE, timeout=args.timeout, check=True)
        checked_reference = json.loads(ref.stdout.splitlines()[-1])
        assert len(checked_reference["generated_ids"]) == 256
    checks, raw_arms = [], []
    if args.compare_m1:
        assert args.m1 and args.scenario=="fixed"
        control=copy.copy(args)
        control.flash_feature=[]
        control.projection="exact"
        code,rows,frames,summary=cli_call(control,model,1,payload)
        timings=("prefill_seconds","decode_seconds","input_tokens","output_tokens","first_eos_index",
                 "prefill_chunks","first_token_s","last_token_s")
        raw_arms.append({"arm":"m1-control","width":1,"exit":code,"summary":summary,
                         "requests":[{k:row[k] for k in timings if k in row} for row in rows.values()]})
        save_receipt(args.out,{"status":"measured","revision":args.revision,"workload":workload,
                               "raw_arms":raw_arms})
        assert not code and set(frames)==set(keys) and stage1_routes(control,summary)
        baseline={key:(frame,rows[key]["first_eos_index"],rows[key]["stop_reason"])
                  for key,frame in frames.items()}
    for width in args.widths:
        code, rows, generated, summary = cli_call(args,model,width,payload,
                                                  margins=args.projection in ("wide","attention-wide"))
        timings = ("prefill_seconds","decode_seconds","input_tokens","output_tokens","first_eos_index",
                   "prefill_chunks","first_token_s","last_token_s")
        raw_arms.append({"arm":"candidate","width":width,"exit":code,"summary":summary,"requests":[
            {k:row[k] for k in timings if k in row} for row in rows.values()]})
        save_receipt(args.out,{"status":"measured","revision":args.revision,"workload":workload,
                               "projection":args.projection,"raw_arms":raw_arms})
        assert set(generated) <= set(rows)
        assert all("text" not in row for row in rows.values())
        arm = {"width":width,"exit":code,"summary":summary,"lanes":{}}
        fixed = args.scenario == "fixed"
        expected_fail = 0 if fixed else 1
        ok = (code == int(not fixed) and summary["completed"] == len(keys)
              and summary["failed"] == expected_fail and set(generated) == set(keys)
              and len(rows) == len(requests) and summary["max_active_sessions"] == width
              and summary["swap_increase_bytes"] == 0)
        if width > 1:
            groups = summary["native_batch_ticks_by_width"][width]
            ok &= (groups > 0 and groups == summary["decode_ticks_by_width"][width]
                   and summary["shared_layers_by_width"][width] == 48*groups
                   and summary["fused_moe_layers_by_width"][width] == 48*groups)
        arm["projection_route_exact"] = hoist_routes(args,summary,width)
        arm["stage1_route_exact"] = stage1_routes(args,summary)
        ok &= arm["projection_route_exact"] and arm["stage1_route_exact"]
        if args.hc_v2:
            ticks = summary["decode_ticks_by_width"][width]
            ok &= (summary["hc_v2_groups_by_width"][width] == 97*ticks and
                   summary["hc_v2_write_groups_by_width"][width] ==
                   (95 if "hc" in args.flash_feature else 48)*ticks)
        if checked_reference is not None:
            match = (generated["real"]["ids"] == checked_reference["generated_ids"] and
                     rows["real"]["first_eos_index"] == checked_reference["first_eos_index"])
            arm["gibbs_singleton_fixed_exact"] = match
            ok &= match
        if fixed:
            ok &= sum(summary["slot_admissions"]) == 4
            ok &= summary["decode_ticks_by_width"][width] == 255 * (4 // width)
        else:
            ok &= max(summary["slot_admissions"]) > 1
            ok &= rows.get("over-context",{}).get("stop_reason") == "context_limit"
        reference = {}
        for request in requests:
            label = request["id"]
            if label not in generated:
                continue
            row = rows[label]
            frame = generated[label]
            ids = frame["ids"]
            eos = row["first_eos_index"]
            forced = request["ignore_eos"]
            visible = ids[:eos]
            reason = row["stop_reason"]
            expected = "length" if forced else "eos"
            valid = (row["status"] == "completed" and row["input_tokens"] == len(request["prompt_ids"])
                     and reason == expected and row["output_tokens"] == len(ids)
                     and (len(ids) == request["max_tokens"] if forced else len(ids) == eos))
            if label == "one-token":
                q = {}
            elif not fixed and label == "lane-a":
                q = {}
            else:
                q = score(label, visible, "eos" if eos is not None else reason)
                valid &= q["answer"] and not q["foreign_canary_hits"]
            reference[label] = (frame, eos, reason)
            serial, ref_eos, ref_reason = (baseline or reference)[label]
            delta = difference(serial,frame,ref_eos,eos)
            equal = delta["fixed_exact"] and eos == ref_eos and reason == ref_reason
            ok &= valid and equal
            arm["lanes"][label] = dict(q, output_tokens=len(ids), first_eos_index=eos,
                                       stop_reason=reason, matches_serial=equal, slot=row["slot"],
                                       **delta)
        if baseline is None:
            baseline = reference
        arm["pass"] = bool(ok)
        arm["aggregate_decode_tok_s"] = summary["decode_steps"] / summary["decode_seconds"]
        checks.append(arm)
    reasons = [f'width {arm["width"]} failed fixed, route, scoring, or resource checks'
               for arm in checks if not arm["pass"]]
    return {"status":"gate_failed" if reasons else "pass","reasons":reasons,
            "binary_sha256":args.binary_sha256,"revision":args.revision,
            "workload":workload,"arms":checks,"raw_arms":raw_arms,
            "hoist":args.hoist,"projection":args.projection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("binary","renderer","fixture-tools","quality-tools","frozen-root"):
        parser.add_argument("--"+label,type=Path,required=True)
    for label in ("binary-sha256","renderer-sha256","revision"):
        parser.add_argument("--"+label,required=True)
    parser.add_argument("--depth",type=int,choices=(8,16,32),default=8)
    parser.add_argument("--scenario",choices=("fixed","lifecycle","diagnose","pipe"),default="fixed")
    parser.add_argument("--hc-v2",action="store_true")
    parser.add_argument("--reference-hc",type=Path)
    parser.add_argument("--reference-sha256")
    parser.add_argument("--hoist",action="store_true")
    parser.add_argument("--projection",choices=("exact","wide","attention-wide","row-exact"),default="exact")
    parser.add_argument("--widths",nargs="+",type=int,default=[1,2,4])
    parser.add_argument("--timeout",type=int,default=900)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lease-state", type=Path)
    parser.add_argument("--compare-m1",action="store_true")
    stage1_options(parser)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as error:
        report = json.loads(args.out.read_text()) if args.out and args.out.exists() else {}
        report.update(status="gate_failed" if report.get("raw_arms") else "error",
                      reasons=[type(error).__name__])
    save_receipt(args.out,report)
    print(json.dumps(report,indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
