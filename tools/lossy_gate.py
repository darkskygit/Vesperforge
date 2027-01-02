#!/usr/bin/env python3
"""Stage-0 / Stage-1 / Stage-1.5 quality gate for one candidate precision plan.

The gate drives `vesperforge-lossy-gate`, which runs `Plan::EXACT` and the candidate plan in
one process on the same prefixes, and turns its records into a pass/fail receipt:

- Stage-0: savepoint rollback replays are bit-identical (`rollback`).
- Stage-1: full-vocabulary mean KL, depth-bucket p99 KL, high-margin (>= 2.0) argmax flips
  and relative delta NLL under teacher forcing (`teacher`); FR-256 same-policy KL ratio of the
  last to the first 64 steps and the recurrent-state error slope (`fr256`); singleton vs batch
  width invariance while rotating slots (`width`).
- Stage-1.5: 64 needle questions answered from one prefill through transaction rollback
  (`needles`).
- Optional: native MTP keeps the candidate greedy trajectory at each requested width (`mtp`).

Thresholds follow the unified precision certification plan, per lossy class:
C (compute), K (cache shadow), W (hot weights).

usage:
  lossy_gate.py run --binary PATH --model PATH --plan PLAN --suite SUITE.json [--class C|K|W]
                    [--out RECEIPT.json] [--records RECORDS.jsonl]
  lossy_gate.py evaluate [--binary PATH] --plan PLAN --records RECORDS.jsonl [--class C|K|W] [--out RECEIPT.json]
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading

OFFLINE_CATALOG = Path(__file__).with_name("lossy_gate_plans.json")

THRESHOLDS = {
    "C": {"mean_kl": 1e-4, "p99_kl": 2e-3, "flip_rate": 0.0, "delta_nll": 0.001},
    "K": {"mean_kl": 1e-3, "p99_kl": 1e-2, "flip_rate": 0.0, "delta_nll": 0.003},
    "W": {"mean_kl": 1e-2, "p99_kl": 0.10, "flip_rate": 0.0005, "delta_nll": 0.01},
}
TIER_THRESHOLDS = {
    "auto": {
        "mean_kl": 1e-4,
        "p99_kl": 2e-3,
        "flip_rate": 0.0,
        "delta_nll": 0.001,
        "min_high_margin_steps": 0,
        "needles_exact_match": True,
    },
    "fast": {
        "mean_kl": 5e-3,
        "mean_kl_relaxed": 1e-2,
        "relaxed_delta_nll": 0.001,
        "p99_kl": 0.10,
        "flip_rate": 0.01,
        "delta_nll": 0.005,
        "min_high_margin_steps": 100,
        "needles_exact_match": False,
    },
    "veryfast": {
        "delta_ppl": 0.05,
        "speed_gain_pct_min": 20.0,
        "suite_recovery_min": 0.95,
        "composite_recovery_min": 0.97,
        "lift_kl_veto": True,
    },
}
VERYFAST_SUITE_COUNTS = {
    "ruler": 64,
    "math500": 100,
    "humaneval_plus": 100,
    "session_bench": 64,
}
HIGH_MARGIN = 2.0
FR_RATIO_MAX = 2.0
FR_KL_NOISE_FLOOR = 1e-4
FR_WINDOW = 64
FR_STEPS = 256
FR_PROBE_EVERY = 16
SLOPE_T_SIGNIFICANT = 2.0
DEPTH_BUCKETS = (4096, 16384, 65536)
NEEDLES_REQUIRED = 64
STAGES = ("rollback", "teacher", "fr256", "width", "needles")
GATE_STAGES = STAGES + ("mtp",)
PROBES = GATE_STAGES + ("session_prefix", "session_batch", "session_prefix_batch")
DFLASH_QMV_FORBIDDEN_PROBES = frozenset({"mtp"})
DFLASH_QMV_STACKED_FORBIDDEN_PROBES = frozenset({"width", "mtp", "session_batch", "session_prefix_batch"})

RECEIPT_REQUIRED_FIELDS = frozenset({
    "schema_version",
    "tier",
    "model",
    "checkpoint",
    "quant",
    "external_draft",
    "draft_model",
    "plan_hex",
    "plan_names",
    "widths",
    "context_buckets",
    "git_sha",
    "host_chip",
    "swapouts_delta",
    "speed_gain_pct",
    "other_phase_delta_pct",
    "rollback_mismatches",
    "nonfinite_steps",
    "mean_kl",
    "max_p99_kl",
    "delta_nll",
    "high_margin_flip_rate",
    "needles_hits",
    "needles_total",
    "sbench_profile",
    "sbench_delta_acc",
    "sbench_mcnemar_p",
    "pass",
    "recorded_utc",
})
RECEIPT_V2_REQUIRED_FIELDS = RECEIPT_REQUIRED_FIELDS | frozenset({
    "delta_ppl",
    "objective_suites",
    "composite_recovery",
    "raw_composite_recovery",
    "new_8gram_loops",
    "new_structured_errors",
    "new_tool_call_errors",
})
_PRIVATE_PATH_RE = re.compile(
    r"(?:/(?:Users|home|Volumes|private/var|var/folders)/|(?:^|[\"/\\])\.[A-Za-z0-9_-]+(?:[/\\]|\\\\)|[A-Za-z]:\\\\+Users\\\\+)"
)


def load_plans(binary):
    if binary is None:
        source = str(OFFLINE_CATALOG)
        catalog = json.loads(OFFLINE_CATALOG.read_text(encoding="utf-8"))
    else:
        source = f"{binary} --list-plans"
        catalog = json.loads(subprocess.check_output([str(binary), "--list-plans"], text=True))
    for field, required in (
        ("plans", ("C_QWEN_DFLASH_QMM", "C_VERIFY_NAX_QMV", "C_VERIFY_NAX_SDPA")),
        ("masks", ("C", "K", "W")),
    ):
        entries = catalog.get(field) if isinstance(catalog, dict) else None
        if (not isinstance(entries, dict) or set(required) - entries.keys()
                or any(type(bits) is not int or not 0 <= bits < 2**32 for bits in entries.values())):
            raise ValueError(f"invalid {field} in {source}")
    return catalog


def known_plan_mask(catalog):
    if "KNOWN" in catalog["masks"]:
        return catalog["masks"]["KNOWN"]
    mask = 0
    for bits in catalog["plans"].values():
        mask |= bits
    return mask


def check_known_plan(plan, *, catalog):
    unknown = plan & ~known_plan_mask(catalog)
    if unknown:
        raise ValueError(f"plan {plan:#x} has unknown bits {unknown:#x}")


def parse_plan(value, *, catalog):
    if value in catalog["plans"]:
        return catalog["plans"][value]
    plan = int(value, 16) if str(value).lower().startswith("0x") else int(value)
    if not 0 <= plan < 2**32:
        raise ValueError(f"plan {value} is not a u32")
    check_known_plan(plan, catalog=catalog)
    return plan


def plan_class(plan, *, catalog):
    """The loosest class present decides the thresholds: W, then K, then C."""
    for lossy_class in ("W", "K", "C"):
        if plan & catalog["masks"][lossy_class]:
            return lossy_class
    raise ValueError("the exact plan or a fast-only plan has no lossy class to gate")


def percentile(values, q):
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def depth_bucket(depth):
    for limit in DEPTH_BUCKETS:
        if depth < limit:
            return f"<{limit}"
    return f">={DEPTH_BUCKETS[-1]}"


KL_NEG_TOL = -1e-6


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def finite_flag(value):
    return value is True or (type(value) is int and value == 1)


def valid_kl(value):
    return finite(value) and float(value) >= KL_NEG_TOL


def nonneg_finite(value):
    return finite(value) and float(value) >= 0.0


def valid_margin(value):
    return nonneg_finite(value)


def _valid_dflash_teacher_record(record, rows, verify_steps):
    steps = record.get("steps")
    if not isinstance(steps, list) or len(steps) != verify_steps * rows:
        return False
    expected = list(range(rows))
    for start in range(0, len(steps), rows):
        block = steps[start:start + rows]
        row_idxs = [s.get("row_idx") if isinstance(s, dict) else None for s in block]
        if not all(type(idx) is int for idx in row_idxs) or row_idxs != expected:
            return False
    return True


def _valid_dflash_fr256_record(record, rows, verify_steps):
    steps = record.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    committed = record.get("committed")
    if committed is not None:
        if not isinstance(committed, list) or len(committed) != verify_steps:
            return False
        if not all(type(count) is int and 1 <= count <= rows for count in committed):
            return False
        if sum(committed) != len(steps):
            return False
        offset = 0
        for count in committed:
            block = steps[offset:offset + count]
            row_idxs = [s.get("row_idx") if isinstance(s, dict) else None for s in block]
            if not all(type(idx) is int for idx in row_idxs) or row_idxs != list(range(count)):
                return False
            offset += count
        return True
    row_idxs = [s.get("row_idx") if isinstance(s, dict) else None for s in steps]
    if not all(type(idx) is int for idx in row_idxs) or row_idxs[0] != 0:
        return False
    blocks = []
    for idx in row_idxs:
        if idx == 0:
            blocks.append([0])
        else:
            blocks[-1].append(idx)
    if len(blocks) != verify_steps:
        return False
    return all(1 <= len(block) <= rows and block == list(range(len(block))) for block in blocks)


def _dflash_probe_exercised(record, *, qmv=False, stacked=False):
    rows = record.get("dflash_verify_rows")
    steps = record.get("dflash_verify_steps")
    if not (type(rows) is int and 2 <= rows <= 8 and type(steps) is int and steps > 0):
        return False
    op = record.get("op")
    if qmv:
        forbidden = DFLASH_QMV_STACKED_FORBIDDEN_PROBES if stacked else DFLASH_QMV_FORBIDDEN_PROBES
        if op in forbidden:
            return False
        calls = record.get("dflash_nax_verify_calls")
        min_calls = max(1, (steps + 3) // 4) if op in ("width", "session_batch", "session_prefix_batch") else (
            steps * (2 if op == "fr256" else 1)
        )
        if rows != 8 or type(calls) is not int or calls < min_calls:
            return False
    if op == "rollback" and record.get("bit_mismatches") == 0:
        tokens = record.get("steps")
        if type(tokens) is not int or tokens <= 0:
            return False
        if steps % 2 or not 2 * ((tokens + rows - 1) // rows) <= steps <= 2 * tokens:
            return False
    if op == "teacher":
        return _valid_dflash_teacher_record(record, rows, steps)
    if op == "fr256":
        return _valid_dflash_fr256_record(record, rows, steps)
    return True


def _dflash_sdpa_exercised(record, *, stacked=False):
    if not _dflash_probe_exercised(record):
        return False
    rows = record["dflash_verify_rows"]
    calls = record.get("dflash_nax_sdpa_calls_by_rows")
    if not (isinstance(calls, list) and len(calls) == 33
            and all(type(n) is int and n >= 0 for n in calls)):
        return False
    if stacked:
        return rows == 8 and calls[8] >= record["dflash_verify_steps"] * (2 if record.get("op") == "fr256" else 1)
    if record.get("op") == "width":
        widths = record.get("widths")
        measured = record.get("nax_verify_sdpa_calls_by_width")
        return (isinstance(widths, list) and bool(widths) and isinstance(measured, dict)
                and all(type(w) is int and 1 <= w <= 4
                        and type(measured.get(str(w))) is int and 0 < measured[str(w)] <= calls[rows * w]
                        for w in widths))
    if record.get("op") in ("rollback", "teacher", "fr256", "needles", "session_prefix"):
        return calls[rows] > 0
    return any(calls[rows * w] > 0 for w in range(1, 5))


def summarize_teacher(records):
    kls, buckets, rows = [], {}, {}
    high, flips, nonfinite = 0, 0, 0
    nll_exact = nll_cand = 0.0
    steps = agreements = nll_targets = 0
    dflash_complete = True
    transitions_complete = True
    for record in records:
        rows_val = record.get("dflash_verify_rows")
        steps_val = record.get("dflash_verify_steps")
        is_dflash = "dflash_verify_rows" in record or "dflash_verify_steps" in record
        valid_dflash = (
            type(rows_val) is int and 2 <= rows_val <= 8
            and type(steps_val) is int and steps_val > 0
            and _valid_dflash_teacher_record(record, rows_val, steps_val)
        )
        if is_dflash and not valid_dflash:
            dflash_complete = False
        if "requested_transitions" in record or "evaluated_transitions" in record:
            requested = record.get("requested_transitions")
            evaluated = record.get("evaluated_transitions")
            step_count = len(record["steps"])
            expected = (step_count,) if is_dflash else (step_count, step_count - 1)
            if not (
                type(requested) is int and type(evaluated) is int and requested == evaluated > 0
                and evaluated in expected and (not is_dflash or valid_dflash)
            ):
                transitions_complete = False
        for step in record["steps"]:
            stats = step["stats"]
            steps += 1
            exact, candidate = stats.get("nll_exact"), stats.get("nll_cand")
            if finite(exact) and finite(candidate) and exact >= 0 and candidate >= 0:
                nll_targets += 1
                nll_exact += exact
                nll_cand += candidate
            if not (
                finite_flag(stats.get("finite"))
                and valid_kl(stats.get("kl_full"))
                and valid_margin(stats.get("exact_margin"))
            ):
                nonfinite += 1
                continue
            kl = max(0.0, float(stats["kl_full"]))
            kls.append(kl)
            agree = stats["exact_top1"] == stats["cand_top1"]
            agreements += agree
            if "row_idx" in step:
                rows.setdefault(step["row_idx"], []).append((kl, agree))
            buckets.setdefault(depth_bucket(step["depth"]), []).append(kl)
            if stats["exact_margin"] >= HIGH_MARGIN:
                high += 1
                flips += stats["exact_top1"] != stats["cand_top1"]
    delta_nll = None
    if nll_targets == steps and finite(nll_exact) and finite(nll_cand) and nll_exact > 0:
        delta_nll = (nll_cand - nll_exact) / nll_exact
    delta_ppl = None
    if steps > 0 and nll_targets == steps and finite(nll_exact) and finite(nll_cand):
        diff = (nll_cand - nll_exact) / steps
        if finite(diff):
            try:
                delta_ppl = math.exp(diff) - 1.0
            except OverflowError:
                delta_ppl = math.inf
    p99 = {bucket: percentile(values, 99) for bucket, values in sorted(buckets.items())}
    summary = {
        "steps": steps,
        "top1_agree": agreements / steps if steps else 0.0,
        "nonfinite": nonfinite,
        "mean_kl": sum(kls) / len(kls) if kls else math.nan,
        "p99_kl_by_depth": p99,
        "max_p99_kl": max(p99.values()) if p99 else math.nan,
        "high_margin_steps": high,
        "high_margin_flips": flips,
        "flip_rate": flips / high if high else 0.0,
        "nll_targets": nll_targets,
        "delta_nll": delta_nll,
        "delta_ppl": delta_ppl,
        "dflash_complete": dflash_complete,
        "transitions_complete": transitions_complete,
    }

    if rows:
        by_row = {
            f"r{idx}": {"steps": len(samples), "mean_kl": sum(k for k, _ in samples) / len(samples),
                       "p99_kl": percentile([k for k, _ in samples], 99),
                       "top1_agree": sum(a for _, a in samples) / len(samples)}
            for idx, samples in sorted(rows.items())
        }
        summary["by_block_row"] = by_row
        if "r1" in by_row:
            r0 = by_row.get("r0", {}).get("mean_kl", 0)
            r1 = by_row["r1"]["mean_kl"]
            summary.update(r1_mean_kl=r1, r1_to_r0_kl_ratio=r1 / r0 if r0 else (math.inf if r1 else 1.0),
                           r1_top1_agree=by_row["r1"]["top1_agree"])
    return summary


def linear_slope(xs, ys):
    """Least-squares slope, its standard error and t statistic."""
    n = len(xs)
    if n < 3:
        return 0.0, math.inf, 0.0
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, math.inf, 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    intercept = mean_y - slope * mean_x
    residual = sum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys))
    stderr = math.sqrt(residual / (n - 2) / sxx)
    if stderr == 0:
        return slope, 0.0, math.inf if slope > 0 else (-math.inf if slope < 0 else 0.0)
    return slope, stderr, slope / stderr


def _fr256_state_positions(steps, requested, every, dflash):
    if not dflash:
        return list(range(every, requested + 1, every))
    # Draft verification samples at the first block boundary that reaches each interval.
    positions = []
    next_probe = every
    for total in range(1, len(steps) + 1):
        if total < len(steps) and steps[total]["row_idx"] != 0:
            continue
        if next_probe <= min(requested, total):
            positions.append(total)
            next_probe = (total // every + 1) * every
    return positions


def summarize_fr256(record):
    kls = []
    for step in record["steps"]:
        flag = step.get("finite")
        kl = step.get("kl_full")
        if finite_flag(flag) and valid_kl(kl):
            kls.append(max(0.0, float(kl)))
    steps = len(record["steps"])
    kl_nonfinite = steps - len(kls)
    window = min(FR_WINDOW, steps // 2) if kl_nonfinite == 0 else 0
    head = sum(kls[:window]) / window if window else math.nan
    tail = sum(kls[-window:]) / window if window else math.nan
    if window and head > 0:
        ratio = tail / head
    elif window and tail == 0:
        ratio = 1.0  # identical readouts on both ends
    else:
        ratio = math.inf
    has_recurrent_state = record.get("has_recurrent_state", True)
    states = record.get("states", [])
    positions = [s.get("step") for s in states]
    valid_states = [s for s in states if nonneg_finite(s.get("relative_frobenius"))]
    final_error = valid_states[-1]["relative_frobenius"] if valid_states else math.nan
    missing_state = bool(has_recurrent_state) and (
        len(valid_states) < 3 or len(valid_states) != len(states) or not finite(final_error)
    )
    rows_val = record.get("dflash_verify_rows")
    steps_val = record.get("dflash_verify_steps")
    dflash_complete = True
    final_block = 1
    dflash = "dflash_verify_rows" in record or "dflash_verify_steps" in record
    if dflash:
        dflash_complete = (
            type(rows_val) is int and 2 <= rows_val <= 8
            and type(steps_val) is int and steps_val > 0
            and _valid_dflash_fr256_record(record, rows_val, steps_val)
        )
        if dflash_complete:
            final_block = record["steps"][-1]["row_idx"] + 1
    requested = record.get("requested_steps", FR_STEPS)
    trajectory = record.get("trajectory")
    trajectory_complete = (
        type(requested) is int and 0 < requested <= steps
        and steps - requested < final_block
        and ("trajectory" not in record or isinstance(trajectory, list) and len(trajectory) == steps + 1)
    )
    every = record.get("probe_every", FR_PROBE_EVERY)
    positions_valid = has_recurrent_state is False and not positions
    if (has_recurrent_state is True and dflash_complete and type(every) is int and every > 0
            and type(requested) is int and 0 < requested <= steps):
        expected = _fr256_state_positions(record["steps"], requested, every, dflash)
        positions_valid = all(type(step) is int for step in positions) and positions == expected
    slope = t = 0.0
    if positions_valid:
        slope, _, t = linear_slope(
            [s["step"] for s in valid_states],
            [s["relative_frobenius"] for s in valid_states],
        )
    return {
        "id": record.get("id"),
        "has_recurrent_state": bool(has_recurrent_state),
        "state_samples": len(valid_states),
        "state_positions_valid": positions_valid,
        "state_missing": missing_state,
        "steps": steps,
        "requested_steps": requested,
        "trajectory_complete": trajectory_complete,
        "kl_nonfinite": kl_nonfinite,
        "kl_head": head,
        "kl_tail": tail,
        "kl_ratio": ratio,
        "state_slope": slope,
        "state_slope_t": t,
        "state_growth_significant": slope > 0 and t > SLOPE_T_SIGNIFICANT,
        "final_state_error": final_error,
        "dflash_complete": dflash_complete,
    }


def summarize_width(records, mtp=False, require_nax=False, require_nax_sdpa=False,
                    dflash_sdpa=False, dflash_qmv=False):
    require_observed = require_nax or require_nax_sdpa
    dflash_width = dflash_sdpa or dflash_qmv
    divergent, invalid, unexercised = [], [], []
    distinct_divergent, nax_unexercised, nax_sdpa_unexercised, bit_inconsistent = [], [], [], []
    seen_widths = set()
    for record in records:
        rid = record.get("id")
        seeds, steps = record.get("seeds_equal"), record.get("steps")
        if not (type(steps) is int and steps >= (2 if mtp else 1) and type(seeds) is bool):
            invalid.append(rid)
            continue
        widths = record.get("widths")
        divergence = record.get("first_divergence_by_width")
        if not (isinstance(widths, list) and widths
                and all(type(w) is int and 1 <= w <= 4 for w in widths)
                and (mtp or any(w >= 2 for w in widths))
                and len(set(widths)) == len(widths) and isinstance(divergence, dict)
                and set(divergence) == {str(w) for w in widths}
                and all(isinstance(divergence[str(w)], list) and len(divergence[str(w)]) == w
                        and all(step is None or (type(step) is int and 0 <= step < steps)
                                for step in divergence[str(w)])
                        for w in widths)):
            invalid.append(rid)
            continue
        seen_widths.update(widths)
        if not seeds or any(step is not None for lane in divergence.values() for step in lane):
            divergent.append(rid)
        if require_observed:
            if not dflash_width and record.get("bit_exact_self_consistent") is not True:
                bit_inconsistent.append(rid)
            distinct = record.get("distinct_divergence_by_width")
            if not (isinstance(distinct, dict) and set(distinct) == set(divergence)
                    and all(distinct[str(w)] == [None] * w for w in widths)):
                distinct_divergent.append(rid)
        if require_nax:
            counts = record.get("nax_verify_calls_by_width")
            if not isinstance(counts, dict) or set(counts) != set(divergence):
                nax_unexercised.append(rid)
            else:
                rows = record.get("dflash_verify_rows") if dflash_qmv else (2 if mtp else 1)
                if type(rows) is not int:
                    rows = 0
                nax_unexercised.extend(
                    f"{rid}(M={w * rows})"
                    for w in widths if type(counts[str(w)]) is not int or counts[str(w)] <= 0
                )
        if require_nax_sdpa:
            counts = record.get("nax_verify_sdpa_calls_by_width")
            if not isinstance(counts, dict) or set(counts) != set(divergence):
                nax_sdpa_unexercised.append(rid)
            else:
                rows = record.get("dflash_verify_rows") if dflash_sdpa else (2 if mtp else 1)
                if type(rows) is not int:
                    rows = 0
                nax_sdpa_unexercised.extend(
                    f"{rid}(M={w * rows})"
                    for w in widths if type(counts[str(w)]) is not int or counts[str(w)] <= 0
                )
        if mtp:
            verifies = record.get("mtp_verify_steps_by_width")
            if not (isinstance(verifies, dict) and set(verifies) == set(divergence)
                    and all(type(count) is int and 0 <= count < steps for count in verifies.values())):
                invalid.append(rid)
            else:
                unexercised.extend(f"{rid}(W={w})" for w in widths if verifies[str(w)] == 0)
    result = {"probes": len(records), "widths": sorted(seen_widths), "divergent": divergent, "invalid": invalid}
    if mtp:
        result["unexercised"] = unexercised
    if require_observed:
        result.update(distinct_divergent=distinct_divergent, bit_inconsistent=bit_inconsistent)
    if require_nax:
        result["nax_unexercised"] = nax_unexercised
    if require_nax_sdpa:
        result["nax_sdpa_unexercised"] = nax_sdpa_unexercised
    return result


def summarize_needles(records):
    questions = hits = 0
    exact_hits_total = 0
    saw_exact = False
    missing_exact = False
    invalid = []
    for record in records:
        answers = record.get("hits")
        if not isinstance(answers, list) or not all(isinstance(hit, bool) for hit in answers):
            invalid.append(record.get("id"))
            continue
        if "exact_hits" in record:
            exact_answers = record.get("exact_hits")
            if (not isinstance(exact_answers, list) or len(exact_answers) != len(answers)
                    or not all(isinstance(hit, bool) for hit in exact_answers)):
                invalid.append(record.get("id"))
                continue
            saw_exact = True
            exact_hits_total += sum(exact_answers)
        else:
            missing_exact = True
        questions += len(answers)
        hits += sum(answers)
    return {
        "questions": questions,
        "hits": hits,
        "exact_hits": exact_hits_total if saw_exact and not missing_exact else None,
        "invalid": invalid,
    }


def summarize_rollback(records):
    mismatches = 0
    invalid = []
    for record in records:
        steps = record.get("steps")
        bits = record.get("bit_mismatches")
        if not (type(steps) is int and steps > 0 and type(bits) is int and bits >= 0):
            invalid.append(record.get("id"))
        else:
            mismatches += bits
    return {"probes": len(records), "bit_mismatches": mismatches, "invalid": invalid}


def summarize(records, plan=0, external_draft=False, *, catalog):
    errors = []
    by_op = {stage: [] for stage in GATE_STAGES}
    seen_keys = set()
    for record in records:
        op, rid = record.get("op"), record.get("id")
        if "error" in record:
            errors.append(rid or record["error"])
        elif op in by_op:
            key = (op, rid)
            if key in seen_keys:
                errors.append(f"duplicate {op} response: {rid}")
                continue
            seen_keys.add(key)
            by_op[op].append(record)
    summary = {"errors": errors}
    has_dflash = external_draft or any("dflash_verify_rows" in r for r in records)
    rot4_kv = bool(plan & catalog["plans"].get("K_INKLING2_ROT4_KV", 0))
    nax_sdpa = bool(plan & catalog["plans"]["C_VERIFY_NAX_SDPA"]) and not rot4_kv
    nax_projections = bool(plan & catalog["plans"]["C_VERIFY_NAX_QMV"])
    dflash_sdpa = nax_sdpa and has_dflash
    dflash_qmv = bool(plan & catalog["plans"]["C_VERIFY_NAX_QMV"]) and has_dflash
    if plan & catalog["plans"]["C_QWEN_DFLASH_QMM"] or dflash_sdpa or dflash_qmv:
        probes = [r for r in records if r.get("op") != "encode"]
        summary["dflash_verify_exercised"] = {
            "probes": len(probes),
            "missing": [r.get("id") for r in probes
                        if not _dflash_probe_exercised(r, qmv=dflash_qmv, stacked=dflash_sdpa)
                        or (dflash_sdpa and not _dflash_sdpa_exercised(r, stacked=dflash_qmv))],
        }
    if by_op["rollback"]:
        summary["rollback"] = summarize_rollback(by_op["rollback"])
    if by_op["teacher"]:
        summary["teacher"] = summarize_teacher(by_op["teacher"])
    if by_op["fr256"]:
        summary["fr256"] = [summarize_fr256(r) for r in by_op["fr256"]]
    if by_op["width"]:
        summary["width"] = summarize_width(
            by_op["width"],
            require_nax=nax_projections,
            require_nax_sdpa=nax_sdpa,
            dflash_sdpa=dflash_sdpa,
            dflash_qmv=dflash_qmv,
        )
    if by_op["mtp"]:
        summary["mtp"] = summarize_width(
            by_op["mtp"],
            mtp=True,
            require_nax=nax_projections,
            require_nax_sdpa=nax_sdpa,
        )
    if by_op["needles"]:
        summary["needles"] = summarize_needles(by_op["needles"])
    return summary


def check(name, value, limit, passed):
    return {"name": name, "value": value, "limit": limit, "pass": bool(passed)}


def _evaluate_veryfast_objective(objective_report, limits, swapouts_delta):
    checks = []
    report_swap = objective_report.get("swapouts_delta", 0) if isinstance(objective_report, dict) else None
    swap_ok = (
        type(swapouts_delta) is int
        and swapouts_delta == 0
        and type(report_swap) is int
        and report_swap == 0
    )
    reported_swap = swapouts_delta if swapouts_delta != 0 else report_swap
    checks.append(check("swapouts_delta", reported_swap, 0, swap_ok))

    present = isinstance(objective_report, dict)
    checks.append(check("objective_report_present", present, True, present))
    if not present:
        return checks

    speed_gain = objective_report.get("speed_gain_pct")
    speed_min = limits["speed_gain_pct_min"]
    checks.append(check("speed_gain_pct", speed_gain, speed_min, finite(speed_gain) and float(speed_gain) >= speed_min))

    suites = objective_report.get("suites")
    suites_dict = suites if isinstance(suites, dict) else {}
    counts_ok = True
    baselines_ok = True
    floor_ok = True
    recoveries = {}
    suite_min = limits["suite_recovery_min"]
    for name, expected_n in VERYFAST_SUITE_COUNTS.items():
        row = suites_dict.get(name)
        if not isinstance(row, dict):
            counts_ok = False
            baselines_ok = False
            floor_ok = False
            recoveries[name] = None
            continue
        cnt = row.get("count")
        score_exact = row.get("score_exact")
        score_cand = row.get("score_cand")
        if type(cnt) is not int or cnt != expected_n:
            counts_ok = False
        if not (finite(score_exact) and float(score_exact) > 0.0):
            baselines_ok = False
            floor_ok = False
            recoveries[name] = None
            continue
        if not (finite(score_cand) and float(score_cand) >= 0.0):
            floor_ok = False
            recoveries[name] = None
            continue
        rec = float(score_cand) / float(score_exact)
        recoveries[name] = rec
        if rec < suite_min:
            floor_ok = False

    checks.append(check(
        "objective_suite_counts",
        {name: (suites_dict.get(name) or {}).get("count") for name in VERYFAST_SUITE_COUNTS},
        dict(VERYFAST_SUITE_COUNTS),
        counts_ok,
    ))
    checks.append(check("objective_exact_baselines", baselines_ok, True, baselines_ok))
    checks.append(check(
        "objective_suite_recovery_floor",
        {name: (round(val, 6) if val is not None else None) for name, val in recoveries.items()},
        suite_min,
        floor_ok,
    ))

    comp_min = limits["composite_recovery_min"]
    if all(recoveries[name] is not None for name in VERYFAST_SUITE_COUNTS):
        clipped = sum(min(recoveries[name], 1.0) for name in VERYFAST_SUITE_COUNTS) / len(VERYFAST_SUITE_COUNTS)
        comp_ok = clipped >= comp_min
        comp_val = round(clipped, 6)
    else:
        comp_ok = False
        comp_val = None
    checks.append(check("objective_composite_recovery", comp_val, comp_min, comp_ok))

    for field in ("new_8gram_loops", "new_structured_errors", "new_tool_call_errors"):
        val = objective_report.get(field)
        checks.append(check(field, val, 0, type(val) is int and val == 0))
    return checks


def verdict(lossy_class, summary, required=STAGES, plan=0, *, catalog, objective_report=None, swapouts_delta=0):
    """Every required stage must be present and pass. Missing stages fail."""
    required = tuple(required)
    if not required or set(required) - set(GATE_STAGES):
        return [check("required_stages", list(required), list(GATE_STAGES), False)], False
    is_fast = lossy_class == "fast"
    is_veryfast = lossy_class == "veryfast"
    limits = TIER_THRESHOLDS[lossy_class] if lossy_class in TIER_THRESHOLDS else THRESHOLDS[lossy_class]
    checks = [check("probe_errors", len(summary["errors"]), 0, not summary["errors"])]
    if is_veryfast and not {"rollback", "teacher", "fr256", "width"}.issubset(required):
        checks.append(check("veryfast_required_stages", list(required), ["rollback", "teacher", "fr256", "width"], False))
    if plan & catalog["plans"]["C_QWEN_DFLASH_QMM"] or "dflash_verify_exercised" in summary:
        exercise = summary.get("dflash_verify_exercised", {"probes": 0, "missing": []})
        checks.append(check("dflash_verify_exercised", exercise, {"min_rows": 2, "min_steps": 1},
                            exercise["probes"] > 0 and not exercise["missing"]))
    if "rollback" in required:
        rollback = summary.get("rollback")
        checks.append(check("stage0_rollback_evidence", rollback and rollback["invalid"], [],
                            rollback is not None and rollback["probes"] > 0 and not rollback["invalid"]))
        checks.append(check("stage0_rollback_bit_mismatches",
                            rollback and rollback["bit_mismatches"], 0,
                            rollback is not None and rollback["bit_mismatches"] == 0))
    if "teacher" in required:
        teacher = summary.get("teacher")
        present = teacher is not None and teacher["steps"] > 0 and teacher.get("dflash_complete", True)
        get = (lambda key: teacher[key]) if present else (lambda key: None)
        complete = teacher and teacher.get("transitions_complete", True)
        if is_veryfast:
            checks += [
                check("teacher_transitions_complete", complete, True, present and complete),
                check("nonfinite_steps", get("nonfinite"), 0, present and teacher["nonfinite"] == 0),
                check("teacher_nll_targets", get("nll_targets"), get("steps"),
                      present and teacher["nll_targets"] == teacher["steps"]),
                check("delta_ppl", get("delta_ppl"), limits["delta_ppl"],
                      present and finite(teacher["delta_ppl"]) and teacher["delta_ppl"] <= limits["delta_ppl"]),
            ]
        else:
            min_hm = limits.get("min_high_margin_steps", 0)
            relaxed_ok = (
                present
                and "mean_kl_relaxed" in limits
                and finite(teacher["delta_nll"])
                and teacher["delta_nll"] <= limits["relaxed_delta_nll"]
                and teacher["high_margin_flips"] == 0
                and teacher["high_margin_steps"] >= min_hm
                and teacher["nll_targets"] == teacher["steps"]
            )
            mean_kl_limit = limits["mean_kl_relaxed"] if relaxed_ok else limits["mean_kl"]
            checks += [
                check("teacher_transitions_complete", complete, True, present and complete),
                check("nonfinite_steps", get("nonfinite"), 0, present and teacher["nonfinite"] == 0),
                check("mean_kl", get("mean_kl"), mean_kl_limit,
                      present and teacher["mean_kl"] <= mean_kl_limit),
                check("depth_p99_kl", get("max_p99_kl"), limits["p99_kl"],
                      present and teacher["max_p99_kl"] <= limits["p99_kl"]),
            ]
            if min_hm > 0:
                checks.append(check("high_margin_steps", get("high_margin_steps"), min_hm,
                                    present and teacher["high_margin_steps"] >= min_hm))
            checks += [
                check("high_margin_flip_rate", get("flip_rate"), limits["flip_rate"],
                      present and teacher["high_margin_steps"] >= min_hm
                      and teacher["flip_rate"] <= limits["flip_rate"]),
                check("teacher_nll_targets", get("nll_targets"), get("steps"),
                      present and teacher["nll_targets"] == teacher["steps"]),
                check("delta_nll", get("delta_nll"), limits["delta_nll"],
                      present and finite(teacher["delta_nll"]) and teacher["delta_nll"] <= limits["delta_nll"]),
            ]
    if "fr256" in required:
        runs = summary.get("fr256") or []
        incomplete_dflash = [r.get("id") for r in runs if not r.get("dflash_complete", True)]
        incomplete = [{"id": r["id"], "requested": r["requested_steps"], "actual": r["steps"]}
                      for r in runs if not r["trajectory_complete"]]
        invalid_positions = [r["id"] for r in runs if not r["state_positions_valid"]]
        checks.append(check("fr256_trajectory_length", incomplete, [], bool(runs) and not incomplete))
        checks.append(check("fr256_state_positions", invalid_positions, [], bool(runs) and not invalid_positions))
        nonfinite = sum(r["kl_nonfinite"] for r in runs)
        checks.append(check("fr256_nonfinite_steps", nonfinite, 0,
                            bool(runs) and nonfinite == 0 and not incomplete_dflash))
        if not is_veryfast:
            worst = max((r["kl_ratio"] for r in runs), default=None)
            ratio_ok = (
                bool(runs)
                and not incomplete_dflash
                and all(
                    r["kl_nonfinite"] == 0
                    and finite(r["kl_tail"])
                    and (r["kl_ratio"] <= FR_RATIO_MAX or r["kl_tail"] <= FR_KL_NOISE_FLOOR)
                    for r in runs
                )
            )
            checks.append(check("fr256_kl_ratio", worst, FR_RATIO_MAX, ratio_ok))
            growing = [
                r["id"] for r in runs
                if r["state_growth_significant"] and not (
                    is_fast
                    and not r.get("state_missing")
                    and r["kl_nonfinite"] == 0
                    and finite(r["kl_tail"])
                    and r["kl_tail"] <= limits["mean_kl"]
                )
            ]
            missing = [r["id"] for r in runs if r.get("state_missing")]
            if runs and all(not r.get("has_recurrent_state", True) for r in runs):
                checks.append(check("fr256_state_growth", "N/A", "N/A", not incomplete_dflash))
            else:
                bad = growing + [f"{rid}(missing_state)" for rid in missing]
                if incomplete_dflash:
                    bad = bad + [f"{rid}(incomplete_dflash)" for rid in incomplete_dflash]
                checks.append(check("fr256_state_growth", bad, [], bool(runs) and not bad))
    if "width" in required:
        width = summary.get("width")
        checks.append(check("width_evidence", width and width["invalid"], [],
                            width is not None and width["probes"] > 0 and not width["invalid"]))
        checks.append(check("width_invariance_divergent", width and width["divergent"], [],
                            width is not None and width["probes"] > 0 and not width["divergent"]))
    if "mtp" in required:
        mtp = summary.get("mtp")
        present = mtp is not None and mtp["probes"] > 0
        checks.append(check("mtp_evidence", mtp and mtp["invalid"], [],
                            present and not mtp["invalid"]))
        checks.append(check("mtp_invariance_divergent", mtp and mtp["divergent"], [],
                            present and not mtp["divergent"]))
        checks.append(check("mtp_verify_exercised", mtp and mtp["unexercised"], [],
                            present and not mtp["invalid"] and not mtp["unexercised"]))
    rot4_kv = bool(plan & catalog["plans"].get("K_INKLING2_ROT4_KV", 0))
    nax_sdpa = bool(plan & catalog["plans"]["C_VERIFY_NAX_SDPA"]) and not rot4_kv
    nax_projections = bool(plan & catalog["plans"]["C_VERIFY_NAX_QMV"])
    if nax_projections or nax_sdpa:
        for stage in ("width", "mtp"):
            if stage in required or stage in summary:
                evidence = summary.get(stage)
                present = evidence is not None and evidence["probes"] > 0 and not evidence["invalid"]
                if nax_projections:
                    checks.append(check(f"{stage}_nax_verify_exercised", evidence and evidence["nax_unexercised"], [],
                                        present and not evidence["nax_unexercised"]))
                if nax_sdpa:
                    checks.append(check(f"{stage}_nax_sdpa_exercised",
                                        evidence and evidence["nax_sdpa_unexercised"], [],
                                        present and not evidence["nax_sdpa_unexercised"]))
                checks.append(check(f"{stage}_distinct_invariance_divergent",
                                    evidence and evidence["distinct_divergent"], [],
                                    present and not evidence["distinct_divergent"]))
                skip_bit_exact = (
                    stage == "width"
                    and "dflash_verify_exercised" in summary
                    and (nax_sdpa or nax_projections)
                )
                if not skip_bit_exact:
                    checks.append(check(f"{stage}_bit_exact_inconsistent",
                                        evidence and evidence["bit_inconsistent"], [],
                                        present and not evidence["bit_inconsistent"]))
    if "needles" in required and not is_veryfast:
        needles = summary.get("needles")
        if limits.get("needles_exact_match", True):
            checks.append(check("needle_hits", needles and f'{needles["hits"]}/{needles["questions"]}',
                                f"{NEEDLES_REQUIRED}/{NEEDLES_REQUIRED}",
                                needles is not None and not needles["invalid"]
                                and needles["questions"] >= NEEDLES_REQUIRED
                                and needles["hits"] == needles["questions"]))
        else:
            questions = needles["questions"] if needles is not None else 0
            min_by_ratio = math.ceil(questions * 63 / 64) if questions > 0 else 63
            exact_hits = needles.get("exact_hits") if needles is not None else None
            min_hits = max(min_by_ratio, exact_hits - 1) if exact_hits is not None else max(min_by_ratio, questions - 1)
            checks.append(check("needle_hits", needles and f'{needles["hits"]}/{questions}',
                                f">={min_hits}/{max(questions, NEEDLES_REQUIRED)}",
                                needles is not None and not needles["invalid"]
                                and questions >= NEEDLES_REQUIRED
                                and needles["hits"] >= min_hits))
    if is_veryfast:
        checks.extend(_evaluate_veryfast_objective(objective_report, limits, swapouts_delta))
    return checks, all(c["pass"] for c in checks)


def probes_from_suite(suite):
    """Turn a suite {stage: [probe, ...]} into probe lines with stable ids."""
    unknown = set(suite) - set(PROBES)
    if unknown:
        raise ValueError(f"unknown suite stages {sorted(unknown)}")
    lines = []
    seen = set()
    for stage in PROBES:
        for index, probe in enumerate(suite.get(stage, [])):
            rid = probe.get("id", f"{stage}-{index}")
            if not isinstance(rid, str):
                raise ValueError(f"{stage} probe id must be a string")
            key = (stage, rid)
            if key in seen:
                raise ValueError(f"duplicate probe {key}")
            seen.add(key)
            lines.append({**probe, "op": stage, "id": rid})
    return lines


def configure_width_probes(probes, widths):
    for probe in probes:
        if probe["op"] == "width":
            probe["widths"] = widths


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def receipt(plan, lossy_class, records, suite_bytes=None, required=STAGES, external_draft=False, *,
            catalog, objective_report=None, swapouts_delta=0):
    check_known_plan(plan, catalog=catalog)
    required = tuple(required)
    summary = summarize(records, plan, external_draft, catalog=catalog)
    checks, passed = verdict(
        lossy_class,
        summary,
        required,
        plan,
        catalog=catalog,
        objective_report=objective_report,
        swapouts_delta=swapouts_delta,
    )
    records_bytes = "\n".join(json.dumps(r, sort_keys=True) for r in records).encode()
    out = {
        "plan": plan,
        "class": lossy_class,
        "stages": list(required),
        "suite_sha256": suite_bytes and sha256(suite_bytes),
        "records_sha256": sha256(records_bytes),
        "summary": summary,
        "checks": checks,
        "pass": passed,
    }
    if objective_report is not None:
        out["objective"] = objective_report
    return out


def run_probes(binary, model, plan, probes, extra=()):
    command = [str(binary), "--model", str(model), "--plan", str(plan), *extra]
    payload = "".join(json.dumps(p) + "\n" for p in probes)
    stderr_lines = []
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        def _drain_stderr():
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                sys.stderr.write(line)
                sys.stderr.flush()

        def _feed_stdin():
            assert proc.stdin is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        in_thread = threading.Thread(target=_feed_stdin, daemon=True)
        err_thread.start()
        in_thread.start()
        assert proc.stdout is not None
        stdout = proc.stdout.read()
        proc.wait()
        in_thread.join()
        err_thread.join()
        returncode = proc.returncode
    if returncode != 0:
        raise RuntimeError(f"{binary} failed with {returncode}: {''.join(stderr_lines).strip()[-2000:]}")
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def canonical_receipt_line(entry):
    if not isinstance(entry, dict):
        raise ValueError("receipt entry must be a JSON object")
    schema_version = entry.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise ValueError("receipt schema_version must be 1 or 2")
    required_fields = RECEIPT_REQUIRED_FIELDS if schema_version == 1 else RECEIPT_V2_REQUIRED_FIELDS
    missing = required_fields - entry.keys()
    if missing:
        raise ValueError(f"receipt entry missing required fields: {sorted(missing)}")
    tier = entry.get("tier")
    if tier not in TIER_THRESHOLDS:
        raise ValueError(f"receipt tier must be one of {sorted(TIER_THRESHOLDS)}")
    if schema_version == 1 and tier == "veryfast":
        raise ValueError("veryfast receipts require schema_version 2")
    if schema_version == 2 and tier != "veryfast":
        raise ValueError("schema_version 2 is reserved for veryfast receipts")
    if type(entry.get("swapouts_delta")) is not int or entry["swapouts_delta"] != 0:
        raise ValueError("receipt requires swapouts_delta == 0")
    if type(entry.get("pass")) is not bool:
        raise ValueError("receipt pass must be a boolean")
    if schema_version == 2 and tier == "veryfast":
        limits = TIER_THRESHOLDS["veryfast"]
        if not (finite(entry.get("speed_gain_pct")) and float(entry["speed_gain_pct"]) >= limits["speed_gain_pct_min"]):
            raise ValueError("veryfast receipt requires finite speed_gain_pct >= 20.0")
        if not (finite(entry.get("delta_ppl")) and float(entry["delta_ppl"]) <= limits["delta_ppl"]):
            raise ValueError("veryfast receipt requires finite delta_ppl <= 0.05")
        if not (finite(entry.get("composite_recovery")) and float(entry["composite_recovery"]) >= limits["composite_recovery_min"]):
            raise ValueError("veryfast receipt requires composite_recovery >= 0.97")
        if not finite(entry.get("raw_composite_recovery")):
            raise ValueError("veryfast receipt requires finite raw_composite_recovery")
        for field in ("new_8gram_loops", "new_structured_errors", "new_tool_call_errors"):
            if type(entry.get(field)) is not int or entry[field] != 0:
                raise ValueError(f"veryfast receipt requires {field} == 0")
        suites = entry.get("objective_suites")
        if not isinstance(suites, dict) or set(suites.keys()) != set(VERYFAST_SUITE_COUNTS.keys()):
            raise ValueError("veryfast receipt requires all four objective_suites entries")
        recs = []
        for name, expected_n in VERYFAST_SUITE_COUNTS.items():
            row = suites[name]
            if not isinstance(row, dict) or type(row.get("count")) is not int or row["count"] != expected_n:
                raise ValueError(f"veryfast receipt suite {name} requires count == {expected_n}")
            if not (finite(row.get("score_exact")) and float(row["score_exact"]) > 0.0):
                raise ValueError(f"veryfast receipt suite {name} requires score_exact > 0")
            if not (finite(row.get("score_cand")) and float(row["score_cand"]) >= 0.0):
                raise ValueError(f"veryfast receipt suite {name} requires finite score_cand >= 0")
            rec = float(row["score_cand"]) / float(row["score_exact"])
            if rec < limits["suite_recovery_min"]:
                raise ValueError(f"veryfast receipt suite {name} recovery below floor")
            recs.append(rec)
        expected_clipped = sum(min(r, 1.0) for r in recs) / len(recs)
        if abs(float(entry["composite_recovery"]) - expected_clipped) > 1e-5:
            raise ValueError("veryfast receipt composite_recovery does not match objective_suites")
    text = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if _PRIVATE_PATH_RE.search(text):
        raise ValueError("receipt entry must not contain local private paths")
    return text.encode("utf-8")


def receipt_line_sha256(line):
    if isinstance(line, str):
        line = line.encode("utf-8")
    return hashlib.sha256(line.rstrip(b"\n")).hexdigest()


def verify_receipts_ledger(path):
    ledger_path = Path(path)
    if not ledger_path.exists():
        return []
    digests = []
    seen = set()
    for lineno, raw in enumerate(ledger_path.read_bytes().splitlines(), 1):
        if not raw.strip():
            continue
        try:
            entry = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid JSON in {ledger_path}:{lineno}: {exc}") from exc
        if entry.get("pass") is not True:
            raise ValueError(f"failing receipt in {ledger_path}:{lineno}")
        canonical = canonical_receipt_line(entry)
        if raw != canonical:
            raise ValueError(f"non-canonical receipt line in {ledger_path}:{lineno}")
        digest = receipt_line_sha256(canonical)
        if digest in seen:
            raise ValueError(f"duplicate receipt_sha256 in {ledger_path}:{lineno}: {digest}")
        seen.add(digest)
        digests.append(digest)
    return digests


def append_receipt(path, entry):
    if entry.get("pass") is not True:
        raise ValueError("refusing to append failing receipt to ledger")
    canonical = canonical_receipt_line(entry)
    digest = receipt_line_sha256(canonical)
    ledger_path = Path(path)
    existing = set(verify_receipts_ledger(ledger_path))
    if digest in existing:
        raise ValueError(f"duplicate receipt_sha256 already present in {ledger_path}: {digest}")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("ab") as handle:
        handle.write(canonical + b"\n")
    return digest


def _plan_names_for_bits(plan, catalog):
    if plan == 0:
        return ["EXACT"]
    return sorted(name for name, bits in catalog["plans"].items() if bits and (plan & bits) == bits)


def _ledger_entry_from_receipt(result, *, tier, model_name, external_draft, draft_model, catalog):
    if tier not in TIER_THRESHOLDS:
        raise ValueError(f"receipt tier must be one of {sorted(TIER_THRESHOLDS)}")
    summary = result["summary"]
    teacher = summary.get("teacher") or {}
    rollback = summary.get("rollback") or {}
    needles = summary.get("needles") or {}
    width = summary.get("width") or {}
    entry = {
        "schema_version": 2 if tier == "veryfast" else 1,
        "tier": tier,
        "model": Path(model_name).name if model_name else "unknown",
        "checkpoint": Path(model_name).name if model_name else "unknown",
        "quant": "unknown",
        "external_draft": bool(external_draft),
        "draft_model": Path(draft_model).name if draft_model else None,
        "plan_hex": f"{result['plan']:#x}",
        "plan_names": _plan_names_for_bits(result["plan"], catalog),
        "widths": width.get("widths", []),
        "context_buckets": sorted((teacher.get("p99_kl_by_depth") or {}).keys()),
        "git_sha": "unknown",
        "host_chip": platform.machine() or "unknown",
        "swapouts_delta": 0,
        "speed_gain_pct": None,
        "other_phase_delta_pct": None,
        "rollback_mismatches": rollback.get("bit_mismatches", 0),
        "nonfinite_steps": teacher.get("nonfinite", 0),
        "mean_kl": teacher.get("mean_kl") if finite(teacher.get("mean_kl")) else None,
        "max_p99_kl": teacher.get("max_p99_kl") if finite(teacher.get("max_p99_kl")) else None,
        "delta_nll": teacher.get("delta_nll") if finite(teacher.get("delta_nll")) else None,
        "high_margin_flip_rate": teacher.get("flip_rate") if finite(teacher.get("flip_rate")) else None,
        "needles_hits": needles.get("hits", 0),
        "needles_total": needles.get("questions", 0),
        "sbench_profile": "fast64" if tier == "veryfast" else "none",
        "sbench_delta_acc": None,
        "sbench_mcnemar_p": None,
        "pass": bool(result["pass"]),
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if tier == "veryfast":
        objective = result.get("objective") or {}
        raw_suites = objective.get("suites") or {}
        suites_clean = {}
        recoveries = []
        for name in VERYFAST_SUITE_COUNTS:
            row = raw_suites.get(name) or {}
            sc_ex = float(row["score_exact"])
            sc_ca = float(row["score_cand"])
            rec = sc_ca / sc_ex
            recoveries.append(rec)
            suites_clean[name] = {
                "count": int(row["count"]),
                "score_exact": round(sc_ex, 6),
                "score_cand": round(sc_ca, 6),
                "recovery_rate": round(rec, 6),
            }
        entry.update({
            "speed_gain_pct": float(objective["speed_gain_pct"]),
            "delta_ppl": teacher.get("delta_ppl") if finite(teacher.get("delta_ppl")) else None,
            "objective_suites": suites_clean,
            "composite_recovery": round(sum(min(r, 1.0) for r in recoveries) / len(recoveries), 6),
            "raw_composite_recovery": round(sum(recoveries) / len(recoveries), 6),
            "new_8gram_loops": int(objective["new_8gram_loops"]),
            "new_structured_errors": int(objective["new_structured_errors"]),
            "new_tool_call_errors": int(objective["new_tool_call_errors"]),
        })
    return entry


def write_json(path, value):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=True)
    if path:
        Path(path).write_text(text + "\n")
    else:
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--binary", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--suite", required=True)
    run.add_argument("--records")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--binary",
                          help="read plan definitions from this probe binary (default: bundled catalog)")
    evaluate.add_argument("--records", required=True)
    evaluate.add_argument("--external-draft", action="store_true")
    for command in (run, evaluate):
        command.add_argument("--plan", required=True)
        command.add_argument("--tier", choices=sorted(TIER_THRESHOLDS), default="auto",
                             help="certification threshold tier (default: auto)")
        command.add_argument("--class", dest="lossy_class", choices=sorted(THRESHOLDS))
        command.add_argument("--stages", default=",".join(STAGES),
                             help="comma-separated required stages (mtp is opt-in)")
        command.add_argument("--objective-report", type=Path,
                             help="path to veryfast_eval.py JSON report (required for --tier veryfast)")
        command.add_argument("--swapouts-delta", type=int, default=0,
                             help="measured swapouts delta against baseline (must be 0)")
        command.add_argument("--append-receipt", type=Path,
                             help="append a canonical ledger line to this JSONL file when passing")
        command.add_argument("--out")
    run.add_argument("--draft-model")
    run.add_argument("--draft-quant", choices=("q4", "q8", "bf16"), default="q4")
    run.add_argument("--dflash-block-rows", type=int, choices=range(2, 9))
    run.add_argument("--wired-gib", type=int)
    run.add_argument("--mlx-cache-gib", type=int)
    run.add_argument("--widths", help="override width probe widths with a comma-separated list")
    args = parser.parse_args(argv)

    if args.lossy_class and args.tier != "auto":
        parser.error(f"--class cannot be combined with --tier {args.tier}")
    if args.lossy_class and args.append_receipt is not None:
        parser.error("--class cannot be combined with --append-receipt")
    required = tuple(s for s in args.stages.split(",") if s)
    if not required:
        parser.error("--stages requires at least one stage")
    if set(required) - set(GATE_STAGES):
        parser.error(f"--stages accepts {','.join(GATE_STAGES)}")
    try:
        catalog = load_plans(args.binary)
        plan = parse_plan(args.plan, catalog=catalog)
        lossy_class = args.lossy_class or args.tier
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    suite_bytes = None
    if args.command == "run":
        suite_bytes = Path(args.suite).read_bytes()
        try:
            probes = probes_from_suite(json.loads(suite_bytes))
        except ValueError as error:
            parser.error(str(error))
        probes = [probe for probe in probes if probe["op"] not in GATE_STAGES or probe["op"] in required]
        if args.widths is not None:
            try:
                widths = [int(width) for width in args.widths.split(",")]
            except ValueError:
                parser.error("--widths requires a comma-separated list of integers")
            configure_width_probes(probes, widths)
        if args.draft_model is not None and plan & catalog["plans"]["C_VERIFY_NAX_QMV"]:
            if args.dflash_block_rows not in (None, 8) or args.draft_quant != "q4":
                parser.error("DFlash2 NAX projection requires eight verify rows and --draft-quant q4")
            stacked_sdpa = bool(plan & catalog["plans"]["C_VERIFY_NAX_SDPA"])
            forbidden = DFLASH_QMV_STACKED_FORBIDDEN_PROBES if stacked_sdpa else DFLASH_QMV_FORBIDDEN_PROBES
            if forbidden.intersection(required):
                parser.error(
                    "stacked DFlash2 NAX projection and SDPA requires single-session probes"
                    if stacked_sdpa
                    else "DFlash2 NAX projection cannot run with native MTP probes"
                )
            probes = [probe for probe in probes if probe["op"] not in forbidden]
        extra = []
        if args.wired_gib is not None:
            extra.extend(["--wired-gib", str(args.wired_gib)])
        if args.mlx_cache_gib is not None:
            extra.extend(["--mlx-cache-gib", str(args.mlx_cache_gib)])
        if args.draft_model is not None:
            extra.extend(["--draft-model", args.draft_model, "--draft-quant", args.draft_quant])
        if args.dflash_block_rows is not None:
            extra.extend(["--dflash-block-rows", str(args.dflash_block_rows)])
        records = run_probes(args.binary, args.model, plan, probes, extra)
        requests = {(p["op"], p["id"]): p for p in probes}
        seen = set()
        for row in records:
            op, rid = row.get("op"), row.get("id")
            key = (op, rid)
            if "error" in row:
                if key in requests:
                    seen.add(key)
                continue
            probe = requests.get(key)
            if probe is None:
                row["error"] = f"unexpected {op} response"
                continue
            if key in seen:
                row["error"] = f"duplicate {op} response"
                continue
            seen.add(key)
            if op == "fr256":
                if row.get("requested_steps", FR_STEPS) != probe.get("steps", FR_STEPS):
                    row["error"] = "fr256 response does not match the requested length"
                else:
                    row["probe_every"] = probe.get("probe_every", FR_PROBE_EVERY)
            elif op in ("width", "mtp"):
                default_widths, default_steps = ([1, 2, 4], 64) if op == "mtp" else ([1, 2], 256)
                if (row.get("widths") != probe.get("widths", default_widths)
                        or row.get("steps") != probe.get("steps", default_steps)):
                    row["error"] = f"{op} response does not match the requested widths or length"
        for op, rid in requests:
            if (op, rid) not in seen:
                records.append({"id": rid, "error": f"missing {op} response"})
        if args.records:
            Path(args.records).write_text("".join(json.dumps(r) + "\n" for r in records))
    else:
        records = [json.loads(line) for line in Path(args.records).read_text().splitlines() if line.strip()]
    objective_report = None
    if args.objective_report is not None:
        try:
            objective_report = json.loads(args.objective_report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"invalid --objective-report: {error}")
    external_draft = args.draft_model is not None if args.command == "run" else args.external_draft
    result = receipt(
        plan,
        lossy_class,
        records,
        suite_bytes,
        required,
        external_draft,
        catalog=catalog,
        objective_report=objective_report,
        swapouts_delta=args.swapouts_delta,
    )
    if args.command == "run" and args.draft_model is not None:
        result.update(draft_model=args.draft_model, draft_quant=args.draft_quant,
                      dflash_block_rows=args.dflash_block_rows or next(
                          (r["dflash_verify_rows"] for r in records if "dflash_verify_rows" in r), None))
    if args.append_receipt is not None and result["pass"]:
        entry = _ledger_entry_from_receipt(
            result,
            tier=lossy_class,
            model_name=args.model if args.command == "run" else None,
            external_draft=external_draft,
            draft_model=args.draft_model if args.command == "run" else None,
            catalog=catalog,
        )
        result["receipt_sha256"] = append_receipt(args.append_receipt, entry)
    write_json(args.out, result)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
