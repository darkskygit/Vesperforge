"""Shared benchmark guardrails and throughput formulas.

Single source of truth for the memory caps, zero-swap rule and interval-union
timing definitions documented in docs/benchmarks.md.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

# Peak physical footprint cap on 256 GiB hosts before a cell must abort.
M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB: float = 218.0

# Published cells must not increase host swap usage.
MAX_SWAP_DELTA_MIB: float = 0.0


def _require_finite(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def merge_intervals(intervals: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
    """Return sorted, disjoint merged [start, end] intervals.

    Zero-length intervals are ignored. Inverted intervals (end < start) raise ValueError.
    """
    normalized: list[tuple[float, float]] = []
    for item in intervals:
        if len(item) != 2:
            raise ValueError(f"interval must have exactly 2 elements, got {item!r}")
        start = _require_finite("interval start", item[0])
        end = _require_finite("interval end", item[1])
        if end < start:
            raise ValueError(f"interval end {end} precedes start {start}")
        if end > start:
            normalized.append((start, end))
    if not normalized:
        return []
    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [normalized[0]]
    for start, end in normalized[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def decode_union_seconds(intervals: Iterable[Sequence[float]]) -> float:
    """Compute the strict union duration of per-stream decode intervals.

    Idle gaps between disjoint decode windows are excluded from the denominator.
    """
    return sum(end - start for start, end in merge_intervals(intervals))


def decode_union_tok_s(
    total_generated_tokens: int | float,
    intervals: Iterable[Sequence[float]],
) -> float:
    """Compute aggregate decode throughput over the strict union of decode windows."""
    tokens = _require_finite("total_generated_tokens", total_generated_tokens)
    if tokens < 0.0:
        raise ValueError(f"total_generated_tokens must be non-negative, got {tokens}")
    elapsed = decode_union_seconds(intervals)
    if elapsed <= 0.0:
        raise ValueError("decode_union_seconds must be positive")
    return tokens / elapsed


def prefill_tok_s(
    total_prompt_tokens: int | float,
    first_admission_s: float,
    last_first_token_s: float,
) -> float:
    """Compute prefill throughput after subtracting the first stream admission time."""
    tokens = _require_finite("total_prompt_tokens", total_prompt_tokens)
    if tokens < 0.0:
        raise ValueError(f"total_prompt_tokens must be non-negative, got {tokens}")
    start = _require_finite("first_admission_s", first_admission_s)
    end = _require_finite("last_first_token_s", last_first_token_s)
    elapsed = end - start
    if elapsed <= 0.0:
        raise ValueError(
            f"prefill duration must be positive (first_admission_s={start}, last_first_token_s={end})"
        )
    return tokens / elapsed


def check_memory_guard(
    peak_phys_footprint_gib: float,
    swap_delta_mib: float,
    *,
    max_phys_footprint_gib: float = M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
    max_swap_delta_mib: float = MAX_SWAP_DELTA_MIB,
) -> tuple[bool, list[str]]:
    """Validate peak footprint and swap delta against the benchmark guardrails."""
    peak = _require_finite("peak_phys_footprint_gib", peak_phys_footprint_gib)
    swap = _require_finite("swap_delta_mib", swap_delta_mib)
    cap = _require_finite("max_phys_footprint_gib", max_phys_footprint_gib)
    swap_cap = _require_finite("max_swap_delta_mib", max_swap_delta_mib)
    violations: list[str] = []
    if peak > cap:
        violations.append(f"peak phys_footprint {peak:.2f} GiB exceeds cap {cap:.2f} GiB")
    if swap > swap_cap:
        violations.append(f"swap delta {swap:.2f} MiB exceeds cap {swap_cap:.2f} MiB")
    return (not violations, violations)


def assert_memory_guard(
    peak_phys_footprint_gib: float,
    swap_delta_mib: float,
    *,
    max_phys_footprint_gib: float = M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
    max_swap_delta_mib: float = MAX_SWAP_DELTA_MIB,
) -> None:
    """Raise ValueError when peak footprint or swap delta violates the guardrails."""
    ok, violations = check_memory_guard(
        peak_phys_footprint_gib,
        swap_delta_mib,
        max_phys_footprint_gib=max_phys_footprint_gib,
        max_swap_delta_mib=max_swap_delta_mib,
    )
    if not ok:
        raise ValueError(", ".join(violations))
