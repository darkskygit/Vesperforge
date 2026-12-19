#!/usr/bin/env python3
"""Evaluate blinded fast-precision receipts against the next lower quantization.

Run plan-matrix to see the four arms and required cells for each width.
Evaluate accepts {"scope": {...}, "records": [...]} JSON, or JSONL starting
with {"scope": {...}} followed by one record per line. Use one width per
receipt. See --help for the record layout and statistical contract.
"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import sys

ARMS = ("exact", "lower_quant", "one_ulp", "candidate")
NEIGHBORS = ("short_answer", "long_reasoning", "code", "multilingual", "tool_call")
CONFIDENCE = Fraction(95, 100)
ALPHA = 1 - CONFIDENCE
TAIL_QUANTILE = 0.99
MIN_P99_N = math.ceil(math.log1p(-CONFIDENCE) / math.log(TAIL_QUANTILE))
BOOTSTRAP_DRAWS = 2048
REPLAY_ROUNDS = 20
REPLAY_TOKEN_BUDGET = 4096
SCHEMA_VERSION = 1
KL_NEG_TOL = -1e-6
# Upper limits by zero-based context bucket index in src/precision.rs.
CONTEXT_BUCKETS = (8192, 16384, 32768, 65536, 262144, None)
DEEPSEEK_WIDE_ROWS = 16
DEEPSEEK_MAX_WIDE_ROWS = 32
DS41_PLAN_NAMES = (
    "C_DS41_PREFILL",
    "C_DS41_VERIFY_NAX",
    "C_DS41_TRELLIS_PREFILL",
    "C_DS41_TRELLIS_NAX",
)


def _load_plan_catalog():
    catalog_path = Path(__file__).resolve().with_name("lossy_gate_plans.json")
    plans = json.loads(catalog_path.read_text(encoding="utf-8"))["plans"]
    return {name: int(value) for name, value in plans.items()}


PLAN_CATALOG = _load_plan_catalog()
DS41_PLAN_BITS = {name: PLAN_CATALOG[name] for name in DS41_PLAN_NAMES}
DS41_ALL_MASK = sum(DS41_PLAN_BITS.values())
DS41_DECODE_MASK = DS41_PLAN_BITS["C_DS41_VERIFY_NAX"] | DS41_PLAN_BITS["C_DS41_TRELLIS_NAX"]

RECEIPT_HELP = """
Use the scope from plan-matrix. Pass the frozen JSON manifest to both
plan-matrix and evaluate with --suite. It contains quant_ladder (levels from
best to worst) and cells (an object keyed by neighbor class). Each cell lists
comparison_case_ids and replay_case_ids. Every ID in the manifest must have
exactly one paired record in its cell. Freeze the grading rules, seeds, speed
metric and workload before collecting measurements. Keep inputs, target answers,
hardware, decode settings and neighbor schedules paired across arms.

Every record has kind ("comparison" or "replay"), neighbor (one of the required
classes), case_id and arms (an object with the four arm names). Each arm
reports observed_W, observed_quant, observed_context_bucket and
observed_external_draft. Context buckets use zero-based engine indices.
The controls report applied_plan "EXACT". The candidate reports applied_plan,
coverage_hits for that plan and stock_fallback. Use null for applied_plan if the
candidate never ran. The 1-ULP arm reports ulp_perturbations (positive count)
and max_perturbation_ulp (exactly one). Freeze the logit perturbation rule with
the suite. Comparison records also carry reference_tokens (positive count).
Each comparison arm additionally has:

  kl: Mean full-vocabulary KL(exact || arm) over identical answer prefixes.
      The exact arm reports zero. Other arms clamp FP32 rounding error in
      [-1e-6, 0) to zero. Use nats.
  nll: Mean teacher-forced negative log likelihood of the same reference answer
       in nats per token, using every target token.
  speed: A positive rate measured using the same work and units in all arms.
  task_correct, format_ok: Boolean grades against the frozen rubric.
  sampled: Categorical grades in sampling_seeds order, one grade per seed.
           Use the same outcome categories in all arms.

A replay arm additionally has tokens (total generated tokens), terminated
(boolean) and turns (array of objects with parsed and args_match booleans).
Run the 20-turn fixture in closed loop and compare each call and its arguments
to the expected call. Report truncated and failed runs with their actual turns.
An absent expected turn counts as a failure. The token budget is 4096.

Each cell estimates kappa_q and s_q as the lower arm's mean KL and mean paired
delta NLL relative to exact. EQL is max(mean KL / kappa_q, mean delta NLL / s_q).
Paired resampling of independent cases propagates calibration uncertainty
into both ratios. The 95% bound uses the bootstrap percentile. A nonpositive
anchor cannot establish that the loss is below one quantization step. The P99
check uses a distribution-free 95% upper order statistic of per-case KL gaps
to lower_quant. The minimum applies separately to each neighbor class. Paired
McNemar tests check candidate task accuracy against exact and lower_quant.
Candidate and 1-ULP must preserve formats that exact got right. Exact, 1-ULP
and candidate must complete every planned replay within budget.
Speed uses paired log-rate differences with 95% lower bounds. The candidate
must improve on exact and be at least as fast as lower_quant in every cell.
D_seed is a sampling diagnostic from disjoint exact seed groups. The 1-ULP
control checks numerical loss on the same fixed prefixes, while sampled outcome
distances are reported separately. Free-running token equality is unnecessary.
"""


def object_value(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def string_value(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a nonempty, trimmed string")
    return value


def array_value(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def number(value, field, minimum=0.0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{field} must be finite and >= {minimum}")
    return float(value)


def boolean(value, field):
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def candidate_plan(value):
    if isinstance(value, str) and re.fullmatch(r"(?:[0-9]+|0[xX][0-9a-fA-F]+)", value):
        value = int(value, 16 if value.lower().startswith("0x") else 10)
    if type(value) is int and 0 < value < 2**32:
        return f"0x{value:x}"
    if isinstance(value, str) and value != "EXACT" and re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
        return value
    raise ValueError("candidate_plan must name a candidate or give a nonzero u32 mask")


def plan_width_ineligible_reason(plan, width):
    bits = None
    if plan in PLAN_CATALOG:
        bits = PLAN_CATALOG[plan]
    elif isinstance(plan, str) and re.fullmatch(r"0[xX][0-9a-fA-F]+", plan):
        bits = int(plan, 16)
    if bits is not None and (bits & DS41_ALL_MASK) != 0:
        if (bits & ~DS41_ALL_MASK) != 0:
            return "DeepSeek candidate plan must not include non-DeepSeek bits"
        if (bits & DS41_DECODE_MASK) == 0:
            return "prefill-only DeepSeek plan requires a decode acceleration bit"
        if width > DEEPSEEK_MAX_WIDE_ROWS:
            return f"DeepSeek batch width must be at most {DEEPSEEK_MAX_WIDE_ROWS}"
        if (bits & DS41_PLAN_BITS["C_DS41_VERIFY_NAX"]) != 0:
            if width == 1:
                return "W = 1 uses exact precision"
            if width < DEEPSEEK_WIDE_ROWS:
                return f"C_DS41_VERIFY_NAX requires exact_W >= {DEEPSEEK_WIDE_ROWS}"
        return None
    if width == 1:
        return "W = 1 uses exact precision"
    return None


def validate_scope(scope, ladder):
    scope = object_value(scope, "scope")
    version = integer(scope.get("schema_version"), "schema_version", 1)
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version}")
    model_id = string_value(scope.get("model_id"), "model_id")
    quant = string_value(scope.get("quant"), "quant")
    if scope.get("quant_ladder") != ladder:
        raise ValueError("scope quant_ladder differs from suite manifest")
    if quant not in ladder[:-1]:
        raise ValueError("quant_ladder must contain a level below quant")
    lower_quant = ladder[ladder.index(quant) + 1]
    if scope.get("lower_quant") != lower_quant:
        raise ValueError(f"lower_quant must be the next level in quant_ladder ({lower_quant})")
    commit = string_value(scope.get("commit"), "commit")
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("commit must be a full lowercase Git object ID")
    suite = string_value(scope.get("suite_sha256"), "suite_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", suite):
        raise ValueError("suite_sha256 must be a lowercase SHA-256")
    seeds = [integer(seed, "sampling_seeds entry") for seed in
             array_value(scope.get("sampling_seeds"), "sampling_seeds")]
    # Equal disjoint seed groups give the A/A and cross-arm TV the same sample sizes.
    if len(seeds) < 2 or len(seeds) % 2 or len(set(seeds)) != len(seeds):
        raise ValueError("sampling_seeds must have an even count of distinct seeds, at least two")
    bucket = integer(scope.get("context_bucket"), "context_bucket")
    if bucket >= len(CONTEXT_BUCKETS):
        raise ValueError(f"context_bucket must be less than {len(CONTEXT_BUCKETS)}")
    return {
        "schema_version": version, "model_id": model_id, "quant": quant,
        "quant_ladder": ladder, "lower_quant": lower_quant,
        "candidate_plan": candidate_plan(scope.get("candidate_plan")),
        "exact_W": integer(scope.get("exact_W"), "exact_W", 1),
        "context_bucket": bucket,
        "external_draft": boolean(scope.get("external_draft"), "external_draft"),
        "commit": commit, "suite_sha256": suite, "sampling_seeds": seeds,
    }


def parse_record(record, scope):
    record = object_value(record, "record")
    case = string_value(record.get("case_id"), "case_id")
    kind = record.get("kind")
    if kind not in ("comparison", "replay"):
        raise ValueError("record kind must be comparison or replay")
    neighbor = record.get("neighbor")
    if neighbor not in NEIGHBORS:
        raise ValueError("unknown neighbor class")
    raw_arms = object_value(record.get("arms"), "arms")
    if set(raw_arms) != set(ARMS):
        raise ValueError("arms must contain exact, lower_quant, one_ulp and candidate")
    if kind == "comparison":
        integer(record.get("reference_tokens"), "reference_tokens", 1)
    arms = {}
    for name in ARMS:
        raw = object_value(raw_arms[name], name)
        arm = {
            "observed_W": integer(raw.get("observed_W"), f"{name}.observed_W", 1),
            "observed_quant": string_value(raw.get("observed_quant"), f"{name}.observed_quant"),
            "observed_context_bucket": integer(raw.get("observed_context_bucket"), f"{name}.observed_context_bucket"),
            "observed_external_draft": boolean(raw.get("observed_external_draft"), f"{name}.observed_external_draft"),
        }
        if name == "candidate":
            plan = raw.get("applied_plan")
            arm.update(
                applied_plan=candidate_plan(plan) if plan is not None else None,
                coverage_hits=integer(raw.get("coverage_hits"), "candidate.coverage_hits"),
                stock_fallback=boolean(raw.get("stock_fallback"), "candidate.stock_fallback"),
            )
        else:
            arm["applied_plan"] = string_value(raw.get("applied_plan"), f"{name}.applied_plan")
        if name == "one_ulp":
            integer(raw.get("ulp_perturbations"), "one_ulp.ulp_perturbations", 1)
            if integer(raw.get("max_perturbation_ulp"), "one_ulp.max_perturbation_ulp") != 1:
                raise ValueError("one_ulp must measure perturbations of at most one ULP")
        if kind == "comparison":
            kl = number(raw.get("kl"), f"{name}.kl", 0 if name == "exact" else KL_NEG_TOL)
            arm["kl"] = max(0.0, kl)
            for field in ("nll", "speed"):
                arm[field] = number(raw.get(field), f"{name}.{field}")
            if arm["speed"] == 0 or (name == "exact" and arm["kl"] != 0):
                raise ValueError("speed must be positive and exact KL must be zero")
            for field in ("task_correct", "format_ok"):
                arm[field] = boolean(raw.get(field), f"{name}.{field}")
            arm["sampled"] = [string_value(grade, "sampled grade") for grade in
                              array_value(raw.get("sampled"), f"{name}.sampled")]
            if len(arm["sampled"]) != len(scope["sampling_seeds"]):
                raise ValueError(f"{name}.sampled must match sampling_seeds")
        else:
            arm["tokens"] = integer(raw.get("tokens"), f"{name}.tokens")
            arm["terminated"] = boolean(raw.get("terminated"), f"{name}.terminated")
            arm["turns"] = []
            for raw_turn in array_value(raw.get("turns"), f"{name}.turns"):
                turn = object_value(raw_turn, "turn")
                parsed = boolean(turn.get("parsed"), "turn.parsed")
                args_match = boolean(turn.get("args_match"), "turn.args_match")
                if args_match and not parsed:
                    raise ValueError("an argument match requires a parsed tool call")
                arm["turns"].append((parsed, args_match))
            if (arm["turns"] or arm["terminated"]) and arm["tokens"] == 0:
                raise ValueError(f"{name}.tokens must be positive for a started or terminated replay")
        arms[name] = arm
    return (neighbor, kind, case), arms


def percentile(ordered, probability):
    """Nearest rank for sorted values."""
    return ordered[max(0, math.ceil(len(ordered) * probability) - 1)]


def p99_upper_rank(n):
    """Return the one-based rank whose order statistic covers P99 at 95%."""
    if n < MIN_P99_N:
        return None
    # If Y counts observations above the true P99, P(Y <= n - rank) must
    # be <= alpha. Walk the binomial lower tail in log space.
    log_mass = n * math.log(TAIL_QUANTILE)
    odds = (1 - TAIL_QUANTILE) / TAIL_QUANTILE
    cumulative = 0.0
    for exceedances in range(n):
        cumulative += math.exp(log_mass)
        if cumulative > ALPHA:
            return n - exceedances + 1
        log_mass += math.log((n - exceedances) * odds / (exceedances + 1))
    raise ArithmeticError("binomial tail did not reach the confidence cutoff")


def eql_ratio(kl, delta_nll, kappa_q, s_q):
    if kappa_q <= 0 or s_q <= 0:
        return math.inf
    return max(kl / kappa_q, delta_nll / s_q)


def comparison_bounds(rows):
    deltas = []
    for row in rows:
        exact, lower, ulp, candidate = (row[name] for name in ARMS)
        exact_nll = exact["nll"]
        candidate_log_speed = math.log(candidate["speed"])
        deltas.append((
            lower["kl"], lower["nll"] - exact_nll,
            candidate["kl"], candidate["nll"] - exact_nll,
            ulp["kl"], ulp["nll"] - exact_nll,
            candidate_log_speed - math.log(exact["speed"]),
            candidate_log_speed - math.log(lower["speed"]),
        ))

    kappa_q, s_q, kl, delta_nll, ulp_kl, ulp_nll, _, _ = map(mean, zip(*deltas))
    anchor_ok = kappa_q > 0 and s_q > 0
    candidate_eql = eql_ratio(kl, delta_nll, kappa_q, s_q)
    ulp_eql = eql_ratio(ulp_kl, ulp_nll, kappa_q, s_q)
    candidate_draws, ulp_draws, speed_exact_draws, speed_lower_draws = [], [], [], []
    # Scale before adding to keep finite input means finite.
    scaled = [tuple(value / len(rows) for value in row) for row in deltas]
    rng = random.Random(0)
    for _ in range(BOOTSTRAP_DRAWS):
        sample = rng.choices(scaled, k=len(scaled))
        means = list(map(math.fsum, zip(*sample)))
        q_kl, q_nll, c_kl, c_nll, u_kl, u_nll, c_speed_exact, c_speed_lower = means
        candidate_draws.append(eql_ratio(c_kl, c_nll, q_kl, q_nll))
        ulp_draws.append(eql_ratio(u_kl, u_nll, q_kl, q_nll))
        speed_exact_draws.append(c_speed_exact)
        speed_lower_draws.append(c_speed_lower)

    rank = p99_upper_rank(len(rows))

    def quality(eql, draws, kl_index, arm_kl, arm_delta_nll):
        upper = percentile(sorted(draws), CONFIDENCE)
        return {
            "mean_kl": arm_kl, "mean_delta_nll": arm_delta_nll,
            "eql": eql if math.isfinite(eql) else None,
            "eql_ub95": upper if math.isfinite(upper) else None,
            "p99_kl_gap_ub95": rank and sorted(row[kl_index] - row[0] for row in deltas)[rank - 1],
        }

    return {
        "kappa_q": kappa_q, "s_q": s_q, "anchor_ok": anchor_ok,
        "candidate": quality(candidate_eql, candidate_draws, 2, kl, delta_nll),
        "one_ulp": quality(ulp_eql, ulp_draws, 4, ulp_kl, ulp_nll),
        "p99_rank": rank,
        "speed_vs_exact_log_ratio_lb95": percentile(sorted(speed_exact_draws), ALPHA),
        "speed_vs_lower_log_ratio_lb95": percentile(sorted(speed_lower_draws), ALPHA),
    }


def total_variation(left, right):
    left_counts, right_counts = Counter(left), Counter(right)
    return sum(abs(left_counts[key] - right_counts[key])
               for key in left_counts.keys() | right_counts.keys()) / (2 * len(left))


def sampling_distances(rows):
    def splits(arm):
        grades = arm["sampled"]
        middle = len(grades) // 2
        return grades[:middle], grades[middle:]

    diagnostics = {name: [] for name in ARMS}
    for row in rows:
        exact_a, exact_b = splits(row["exact"])
        for name in ARMS:
            arm_a, arm_b = splits(row[name])
            diagnostics[name].append(
                (total_variation(exact_a, arm_b) + total_variation(exact_b, arm_a)) / 2
            )
    d_seed = mean(diagnostics.pop("exact"))
    return {"D_seed": d_seed, "cross_seed_tv_to_exact": {
        name: mean(distances) for name, distances in diagnostics.items()
    }}


def replay_metrics(rows):
    if not rows:
        return {}
    rates = {}
    for name in ARMS:
        arms = [row[name] for row in rows]
        expected_turns = len(rows) * REPLAY_ROUNDS
        parsed = sum(parsed for arm in arms for parsed, _ in arm["turns"][:REPLAY_ROUNDS])
        matched = sum(match for arm in arms for _, match in arm["turns"][:REPLAY_ROUNDS])
        terminated = sum(arm["terminated"] for arm in arms)
        completed = sum(
            arm["terminated"] and len(arm["turns"]) == REPLAY_ROUNDS
            and 0 < arm["tokens"] <= REPLAY_TOKEN_BUDGET
            and all(parsed and match for parsed, match in arm["turns"])
            for arm in arms
        )
        rates[name] = {
            "runs": len(rows), "parse_rate": parsed / expected_turns,
            "args_match_rate": matched / expected_turns, "termination_rate": terminated / len(rows),
            "complete_runs": completed, "max_tokens": max(arm["tokens"] for arm in arms),
        }
    return rates


def task_accuracy(rows, reference, contender):
    """One-sided exact McNemar test on discordant paired outcomes."""
    losses = gains = 0
    for row in rows:
        base = row[reference]["task_correct"]
        trial = row[contender]["task_correct"]
        losses += base and not trial
        gains += trial and not base
    n = losses + gains
    # Sum binomial coefficients from the upper end using integer arithmetic.
    tail = term = 1
    for k in range(n, losses, -1):
        term = term * k // (n - k + 1)
        tail += term
    p_value = Fraction(tail, 1 << n)
    return {
        "losses": losses, "gains": gains, "p_value": float(p_value),
        "significant_degradation": losses > gains and p_value <= ALPHA,
    }


def evaluate_cell(comparisons, replays, scope, expected):
    issues = []
    hits = 0
    failures = Counter()
    examples = {}
    evidence_ok = bool(comparisons and replays)
    for kind, cases in (("comparison", comparisons), ("replay", replays)):
        planned = set(expected[f"{kind}_case_ids"])
        missing, extra = planned - cases.keys(), cases.keys() - planned
        if missing or extra:
            evidence_ok = False
            issues.append(
                f"{kind} IDs differ from suite manifest "
                f"(missing {len(missing)}, first {min(missing, default=None)!r}, "
                f"unexpected {len(extra)}, first {min(extra, default=None)!r})"
            )
        for case, arms in cases.items():
            candidate = arms["candidate"]
            hits += candidate["coverage_hits"]
            problems = []
            if not candidate["coverage_hits"] or candidate["stock_fallback"]:
                problems.append("candidate coverage missing or stock fallback observed")
            if candidate["applied_plan"] != scope["candidate_plan"]:
                problems.append("applied_plan differs from candidate_plan")
            for name, arm in arms.items():
                expected_quant = scope["lower_quant"] if name == "lower_quant" else scope["quant"]
                if arm["observed_quant"] != expected_quant:
                    problems.append(f"{name} observed_quant differs from expected quantization")
                if arm["observed_W"] != scope["exact_W"]:
                    problems.append(f"{name} observed width differs from exact_W")
                if arm["observed_context_bucket"] != scope["context_bucket"]:
                    problems.append(f"{name} observed_context_bucket differs from context_bucket")
                if arm["observed_external_draft"] != scope["external_draft"]:
                    problems.append(f"{name} observed_external_draft differs from external_draft")
                if name != "candidate" and arm["applied_plan"] != "EXACT":
                    problems.append(f"{name} applied_plan must be EXACT")
            if problems:
                evidence_ok = False
            if kind == "comparison":
                for name in ("candidate", "one_ulp"):
                    if arms["exact"]["format_ok"] and not arms[name]["format_ok"]:
                        problems.append(f"{name} failed to preserve exact format")
            for problem in problems:
                failures[problem] += 1
                examples.setdefault(problem, f"{kind} {case}")
    issues.extend(f"{problem} in {count} cases (first: {examples[problem]})"
                  for problem, count in failures.items())
    p99_n = len(comparisons)
    if p99_n < MIN_P99_N:
        issues.append(f"P99 needs {MIN_P99_N} independent cases, got {p99_n} "
                      f"(shortfall {MIN_P99_N - p99_n})")
    comparison_rows = list(comparisons.values())
    bounds = comparison_bounds(comparison_rows) if comparisons else None
    sampling = sampling_distances(comparison_rows) if comparisons else None
    accuracy = {}
    pareto_ok = False
    if bounds:
        candidate = bounds["candidate"]
        ulp = bounds["one_ulp"]
        if not bounds["anchor_ok"]:
            issues.append("lower quantization must have positive mean KL and paired delta NLL")
        else:
            for name, quality in (("candidate", candidate), ("one_ulp", ulp)):
                if quality["eql_ub95"] is None or quality["eql_ub95"] >= 1:
                    issues.append(f"{name} EQL UB95 must be below 1")
        if bounds["p99_rank"] is not None:
            for name, quality in (("candidate", candidate), ("one_ulp", ulp)):
                if quality["p99_kl_gap_ub95"] > 0:
                    issues.append(f"{name} P99 KL gap to lower quantization exceeds zero")
        pareto_ok = (
            evidence_ok and bounds["anchor_ok"]
            and candidate["eql_ub95"] is not None and candidate["eql_ub95"] < 1
            and bounds["speed_vs_lower_log_ratio_lb95"] >= 0
        )
        if evidence_ok and not pareto_ok:
            issues.append("candidate did not establish Pareto dominance over lower quantization")
        if bounds["speed_vs_exact_log_ratio_lb95"] <= 0:
            issues.append("candidate did not establish a speed gain over exact")
        for reference in ("exact", "lower_quant"):
            test = task_accuracy(comparison_rows, reference, "candidate")
            accuracy[f"candidate_vs_{reference}"] = test
            if test["significant_degradation"]:
                issues.append(f"candidate task accuracy regressed against {reference} (McNemar)")
        accuracy["one_ulp_vs_exact"] = task_accuracy(comparison_rows, "exact", "one_ulp")
    replay = replay_metrics(list(replays.values()))
    for name in ("exact", "one_ulp", "candidate"):
        if not replay or replay[name]["complete_runs"] != len(replays):
            issues.append(f"{name} needs a complete, correctly terminated tool replay within budget")
    return {
        "coverage_hits": hits, "p99_n": p99_n, "pareto_ok": pareto_ok,
        "comparison": bounds, "sampling": sampling, "task_accuracy": accuracy,
        "replay": replay, "issues": issues,
    }


def refusal(scope, reason):
    return {
        **{key: scope.get(key) for key in (
            "model_id", "quant", "candidate_plan", "exact_W", "context_bucket", "external_draft", "commit",
        )},
        "schema_version": SCHEMA_VERSION, "coverage_hits": 0, "eql_ub95": None,
        "p99_n": 0, "pareto_ok": False, "verdict": "NOT_CERTIFIED", "issues": [reason],
    }


def evaluate(scope, records, suite_data):
    if scope.get("suite_sha256") != hashlib.sha256(suite_data).hexdigest():
        raise ValueError("suite_sha256 differs from suite manifest file")
    ladder, expected = parse_suite(suite_data)
    scope = validate_scope(scope, ladder)
    ineligible = plan_width_ineligible_reason(scope["candidate_plan"], scope["exact_W"])
    if ineligible is not None:
        return refusal(scope, ineligible)
    cases = {neighbor: {"comparison": {}, "replay": {}} for neighbor in NEIGHBORS}
    for index, record in enumerate(records, start=1):
        try:
            (neighbor, kind, case), arms = parse_record(record, scope)
            cell = cases[neighbor][kind]
            if case in cell:
                raise ValueError(f"duplicate {neighbor} {kind} case {case!r}")
            cell[case] = arms
        except (OverflowError, ValueError) as error:
            return refusal(scope, f"record {index}: {error}")

    cells = {}
    # Sort IDs to make paired resampling independent of receipt order.
    for neighbor, groups in cases.items():
        comparison, replay = (
            {case: group[case] for case in sorted(group)}
            for group in (groups["comparison"], groups["replay"])
        )
        cells[neighbor] = evaluate_cell(comparison, replay, scope, expected[neighbor])

    issues = [f"{neighbor}: {issue}" for neighbor, cell in cells.items() for issue in cell["issues"]]
    bounds = [
        cell["comparison"]["candidate"]["eql_ub95"] if cell["comparison"] else None
        for cell in cells.values()
    ]
    return {
        **scope, "min_p99_n": MIN_P99_N, "cells": cells,
        "coverage_hits": sum(cell["coverage_hits"] for cell in cells.values()),
        "p99_n": min(cell["p99_n"] for cell in cells.values()),
        "eql_ub95": max(bounds) if all(bound is not None for bound in bounds) else None,
        "pareto_ok": all(cell["pareto_ok"] for cell in cells.values()),
        "issues": issues, "verdict": "NOT_CERTIFIED" if issues else "CERTIFIED",
    }


def plan_matrix(scope, suite_cells):
    width = scope["exact_W"]
    ineligible = plan_width_ineligible_reason(scope["candidate_plan"], width)
    if ineligible is not None:
        return {
            "scope": scope, "eligible": False, "ineligible_reason": ineligible,
            "arms": {"exact": {"precision": "exact", "quant": scope["quant"]}},
        }
    return {
        "scope": scope, "eligible": True, "context_upper_tokens": CONTEXT_BUCKETS[scope["context_bucket"]],
        "arms": {
            "exact": {"precision": "exact", "quant": scope["quant"]},
            "lower_quant": {"precision": "exact", "quant": scope["lower_quant"]},
            "one_ulp": {"precision": "exact", "quant": scope["quant"], "logit_perturbation_ulp": 1},
            "candidate": {
                "precision": "fast", "quant": scope["quant"], "candidate_plan": scope["candidate_plan"],
                "environment": {"VESPERFORGE_CANDIDATE_PLAN": scope["candidate_plan"]},
            },
        },
        "cells": [
            {
                "neighbor": neighbor, "neighbor_lanes": width - 1,
                **suite_cells[neighbor],
                "victim_lanes": 1, "comparison_cases_min": MIN_P99_N,
                "sampling_seeds": scope["sampling_seeds"], "replays_min": 1,
                "replay_rounds": REPLAY_ROUNDS, "replay_token_budget": REPLAY_TOKEN_BUDGET,
            }
            for neighbor in NEIGHBORS
        ],
    }


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode_json(text):
    return json.loads(text, object_pairs_hook=unique_json_object)


def parse_suite(data):
    suite = object_value(decode_json(data.decode("utf-8")), "suite manifest")
    ladder = [string_value(q, "manifest quant_ladder entry") for q in
              array_value(suite.get("quant_ladder"), "manifest quant_ladder")]
    if len(ladder) < 2 or len(set(ladder)) != len(ladder):
        raise ValueError("manifest quant_ladder must contain at least two unique levels")
    cells = object_value(suite.get("cells"), "manifest cells")
    if set(cells) != set(NEIGHBORS):
        raise ValueError("suite manifest must cover all five neighbor classes")
    expected = {}
    for neighbor, cell in cells.items():
        cell = object_value(cell, f"manifest cell {neighbor}")
        expected[neighbor] = {}
        for field in ("comparison_case_ids", "replay_case_ids"):
            ids = [string_value(case, field) for case in array_value(cell.get(field), field)]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {field} in manifest cell {neighbor}")
            expected[neighbor][field] = ids
    return ladder, expected


def read_receipt(data):
    raw = data.decode("utf-8")
    try:
        document = decode_json(raw)
    except json.JSONDecodeError:
        entries = [decode_json(line) for line in raw.split("\n") if line.strip()]
        if not entries or not isinstance(entries[0], dict) or set(entries[0]) != {"scope"}:
            raise ValueError("JSONL must start with an object containing only scope") from None
        document = {"scope": entries[0]["scope"], "records": entries[1:]}
    document = object_value(document, "receipt")
    if set(document) not in ({"scope"}, {"scope", "records"}):
        raise ValueError("receipt must contain only scope and optional records")
    return object_value(document["scope"], "scope"), array_value(document.get("records", []), "records")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=RECEIPT_HELP, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true", help="run the deterministic synthetic suite")
    subcommands = parser.add_subparsers(dest="command")
    receipt = subcommands.add_parser("evaluate", help="evaluate a JSON or JSONL receipt")
    receipt.add_argument("--records", required=True, help="path to the paired receipt")
    receipt.add_argument("--suite", required=True, type=Path, help="path to the frozen JSON suite manifest")
    receipt.add_argument("--out", help="write the certificate or refusal to this path")
    matrix = subcommands.add_parser("plan-matrix", help="show the required measurements for one width")
    matrix.add_argument("--model-id", required=True)
    matrix.add_argument("--quant", required=True)
    matrix.add_argument("--suite", required=True, type=Path, help="path to the frozen JSON suite manifest")
    matrix.add_argument("--candidate-plan", required=True)
    matrix.add_argument("--width", required=True, type=int)
    matrix.add_argument("--context-bucket", required=True, type=int, choices=range(len(CONTEXT_BUCKETS)))
    matrix.add_argument("--external-draft", action="store_true", help="scope the plan to an external draft")
    matrix.add_argument("--commit", required=True)
    matrix.add_argument("--seed", action="append", type=int, help="repeat for each sampling seed")
    args = parser.parse_args(argv)
    if args.self_test:
        if args.command:
            parser.error("--self-test takes no subcommand")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tests.test_fast_gate import self_test

        return self_test()
    if args.command == "plan-matrix":
        try:
            data = args.suite.read_bytes()
            ladder, cells = parse_suite(data)
            lower = ladder[ladder.index(args.quant) + 1] if args.quant in ladder[:-1] else None
            scope = validate_scope({
                "schema_version": SCHEMA_VERSION, "model_id": args.model_id, "quant": args.quant,
                "lower_quant": lower, "quant_ladder": ladder, "candidate_plan": args.candidate_plan,
                "exact_W": args.width, "commit": args.commit, "suite_sha256": hashlib.sha256(data).hexdigest(),
                "context_bucket": args.context_bucket, "external_draft": args.external_draft,
                "sampling_seeds": args.seed if args.seed is not None else list(range(8)),
            }, ladder)
            result = plan_matrix(scope, cells)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.command != "evaluate":
        parser.error("choose evaluate, plan-matrix or --self-test")

    if args.out:
        output_path = Path(args.out)
        for name, source in (("--records", Path(args.records)), ("--suite", args.suite)):
            if output_path.resolve() == source.resolve() or (
                output_path.exists() and source.exists() and output_path.samefile(source)
            ):
                parser.error(f"--out must differ from {name}")
    digest = None
    try:
        data = Path(args.records).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        scope, records = read_receipt(data)
        result = evaluate(scope, records, args.suite.read_bytes())
    except (ArithmeticError, OSError, ValueError) as error:
        # Invalid input gets a refusal even if the scope cannot be trusted.
        result = refusal({}, str(error))
    if digest is not None:
        result["records_sha256"] = digest
    output = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0 if result["verdict"] == "CERTIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
