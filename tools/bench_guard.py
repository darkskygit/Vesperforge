"""Shared benchmark guardrails and throughput formulas.

Single source of truth for the memory caps, zero-swap rule and interval-union
timing definitions documented in docs/benchmarks.md.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

# Peak physical footprint cap on 256 GiB hosts before a cell must abort.
M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB: float = 218.0

# Published cells must not increase host swap usage.
MAX_SWAP_DELTA_MIB: float = 0.0

# How often a running cell is sampled, how long it may take to exit after SIGTERM, and how
# long its other members may outlive the process group leader.
WATCH_INTERVAL_S: float = 0.25
WATCH_TERM_GRACE_S: float = 10.0
WATCH_ORPHAN_GRACE_S: float = 10.0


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


@dataclass
class GuardReport:
    """What the watchdog saw over one benchmark process."""

    returncode: int
    peak_phys_footprint_gib: float
    swap_delta_mib: float
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.violations


def parse_swap_used_mib(text: str) -> float:
    """Convert the used field of macOS vm.swapusage to MiB."""
    match = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT])(?=\s|$)", text)
    if match is None:
        raise ValueError("Invalid vm.swapusage used field")
    value, unit = match.groups()
    return _require_finite("swap usage in MiB", float(value) * 1024 ** ("KMGT".index(unit) - 1))


def swap_used_mib() -> float:
    """Return the host swap in use from `vm.swapusage`."""
    text = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage"], check=True, capture_output=True, text=True, timeout=5
    ).stdout
    return parse_swap_used_mib(text)


def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def group_pids(pgid: int) -> list[int]:
    """Return the processes in a process group."""
    proc_pgrp_only = 2
    pids = (ctypes.c_int32 * 4096)()
    size = _libproc().proc_listpids(
        proc_pgrp_only, ctypes.c_uint32(pgid), pids, ctypes.sizeof(pids)
    )
    return [pid for pid in pids[: max(size, 0) // ctypes.sizeof(ctypes.c_int32)] if pid > 0]


def group_alive(pgid: int) -> bool:
    """Return whether any process is still a member of the process group."""
    return bool(group_pids(pgid))


def pid_rusage(pid: int) -> tuple[int, int] | None:
    """Return the physical footprint and its lifetime peak of one process, or None when unreadable."""
    rusage_info_v4 = 4
    # struct rusage_info_v4 is a 16-byte uuid and 35 uint64 fields.
    usage = (ctypes.c_uint64 * 37)()
    if _libproc().proc_pid_rusage(pid, rusage_info_v4, usage) != 0:
        return None
    return usage[2 + 7], usage[2 + 28]


def pid_alive(pid: int) -> bool:
    """Return whether a process with this pid still exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def group_phys_footprint_gib(pgid: int) -> float | None:
    """Return the physical footprint of a process group, or None when the sample is incomplete.

    The result is at least the lifetime peak of the largest member, so a spike between two
    samples still counts. A member that exited before its read is skipped. A live member that
    cannot be read makes the whole sample None, because a partial sum would understate the peak.
    """
    total = 0
    largest_peak = 0
    read = False
    for pid in group_pids(pgid):
        usage = pid_rusage(pid)
        if usage is None:
            if pid_alive(pid):
                return None
            continue
        read = True
        total += usage[0]
        largest_peak = max(largest_peak, usage[1])
    return max(total, largest_peak) / 2**30 if read else None


def _stop_group(process: subprocess.Popen[Any], grace_s: float) -> None:
    if process.pid <= 0:
        raise ValueError("Invalid benchmark process group")
    for stop in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, stop)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            process.poll()
            if not group_alive(process.pid):
                break
            time.sleep(0.01)
    process.wait()


def run_guarded(
    command: Sequence[str],
    *,
    max_phys_footprint_gib: float = M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
    max_swap_delta_mib: float = MAX_SWAP_DELTA_MIB,
    timeout_s: float | None = None,
    interval_s: float = WATCH_INTERVAL_S,
    term_grace_s: float = WATCH_TERM_GRACE_S,
    orphan_grace_s: float = WATCH_ORPHAN_GRACE_S,
    sample_footprint: Callable[[int], float | None] = group_phys_footprint_gib,
    sample_swap: Callable[[], float] = swap_used_mib,
    **popen_kwargs: Any,
) -> GuardReport:
    """Run one benchmark cell and stop its process group at the first guardrail violation.

    The watch lasts until every member of the process group has exited, so children that
    outlive the leader stay under both limits. Members still alive `orphan_grace_s` after
    the leader exits count as a violation and are stopped.
    Pass files for `stdout` and `stderr`, because nothing drains a pipe while the cell runs.
    A live process whose footprint cannot be read also counts as a violation.
    """
    if timeout_s is not None and _require_finite("timeout_s", timeout_s) <= 0:
        raise ValueError("timeout_s must be positive")
    deadline = time.monotonic() + timeout_s if timeout_s is not None else math.inf
    swap_before = sample_swap()
    process = subprocess.Popen(list(command), start_new_session=True, **popen_kwargs)
    peak = 0.0
    swap_delta = 0.0
    violations: list[str] = []
    leader_exit: float | None = None
    try:
        while True:
            footprint = sample_footprint(process.pid)
            if leader_exit is None and process.poll() is not None:
                leader_exit = time.monotonic()
            live = leader_exit is None or group_alive(process.pid)
            if footprint is not None:
                peak = max(peak, footprint)
            elif live:
                violations = ["phys_footprint of the running cell is unavailable"]
            swap_delta = max(swap_delta, sample_swap() - swap_before)
            violations += check_memory_guard(
                peak,
                swap_delta,
                max_phys_footprint_gib=max_phys_footprint_gib,
                max_swap_delta_mib=max_swap_delta_mib,
            )[1]
            if live and leader_exit is not None and time.monotonic() - leader_exit > orphan_grace_s:
                violations.append(
                    f"process group members outlived the leader by more than {orphan_grace_s:.2f} s"
                )
            if live and time.monotonic() >= deadline:
                violations.append(f"Cell exceeded its {timeout_s} s timeout")
            if violations or not live:
                break
            time.sleep(min(interval_s, max(0.0, deadline - time.monotonic())))
    finally:
        if process.poll() is None or group_alive(process.pid):
            _stop_group(process, term_grace_s)
    return GuardReport(process.returncode, peak, swap_delta, violations)


VALID_TRACKS: frozenset[str] = frozenset({"offline_microbench", "online_serving"})
VALID_SCHEDULER_MODES: frozenset[str] = frozenset(
    {"lockstep", "interleaved_chunked", "unified_mixed"}
)
VALID_PREFIX_CACHE_MODES: frozenset[str] = frozenset({"uncached", "cached"})
DISALLOWED_TOKEN_COUNT_SOURCES: frozenset[str] = frozenset(
    {"sse_chunks", "chunks", "chunk_count"}
)
CHERRY_PICK_AGGREGATIONS: frozenset[str] = frozenset(
    {"best_of_n", "min_only", "max_only", "fastest_only", "best_only", "cherry_pick"}
)
ALLOWED_EXTERNAL_DRAFT_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT"})
ALLOWED_EXTERNAL_DRAFT_KINDS: frozenset[str] = frozenset({"dflash2"})
ALLOWED_EXTERNAL_DRAFT_LOSSLESS_MODES: frozenset[str] = frozenset(
    {"greedy_0ulp_certified", "stochastic_unbiased_certified", "lossy_plan_verify"}
)
_SUCCESS_REQUEST_STATUSES: frozenset[str] = frozenset({"completed", "ok", "succeeded"})
KNOWN_PLAN_BITS: dict[str, int] = {
    "C_TF32_PREFILL": 1 << 0,
    "C_QWEN_WIDE_M4": 1 << 1,
    "C_FLASH_WIDE_QMV": 1 << 2,
    "C_GLM_INDEXED_NAX_LONG": 1 << 3,
    "C_MOSS_D1C": 1 << 4,
    "C_BAILING_PREFILL": 1 << 5,
    "C_ERNIE55_PREFILL": 1 << 6,
    "C_QWEN_DFLASH_QMM": 1 << 7,
    "K_QWEN_KV_Q8": 1 << 8,
    "W_HOT_HI6": 1 << 12,
    "W_HOT_HI4": 1 << 13,
    "W_HOT_HI5": 1 << 14,
    "C_VERIFY_NAX_QMV": 1 << 20,
    "C_VERIFY_NAX_SDPA": 1 << 21,
    "C_VERIFY_NAX_QMV_G32": 1 << 23,
    "FAST_MOSS_NEWTON_SKIP": 1 << 24,
}
KNOWN_PLAN_MASK: int = sum(KNOWN_PLAN_BITS.values())
W_HOT_PLAN_MASK: int = (
    KNOWN_PLAN_BITS["W_HOT_HI6"] | KNOWN_PLAN_BITS["W_HOT_HI4"] | KNOWN_PLAN_BITS["W_HOT_HI5"]
)
DFLASH2_LOSSY_VERIFY_PLANS: frozenset[int] = frozenset({
    KNOWN_PLAN_BITS["C_QWEN_DFLASH_QMM"],
    KNOWN_PLAN_BITS["C_VERIFY_NAX_SDPA"],
    KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"],
    KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"] | KNOWN_PLAN_BITS["C_VERIFY_NAX_SDPA"],
})
_HEX_LITERAL_PAT: str = r"0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*"
_QWEN27_MODEL_RE = re.compile(r"(?<![a-z0-9])qwen(?:27b?|3(?:[._-]\d+)?[ ._-]+27b)(?![a-z0-9])")
_SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")

CONSERVATION_REL_TOL: float = 0.001
ITL_STARVATION_PREFILL_RATIO: float = 0.8
NATURAL_OUTPUT_MIN_RATIO: float = 0.90
NATURAL_OUTPUT_MAX_RATIO: float = 1.10
MIN_ONLINE_WAVE_MULTIPLIER: int = 4
MIN_ONLINE_WAVE_PROMPTS: int = 16
MIN_AB_ROUNDS: int = 3
DEFAULT_RETOKENIZE_REL_TOL: float = 0.05


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _pick_first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _pick_seconds(mapping: Mapping[str, Any], s_keys: Sequence[str], ms_keys: Sequence[str]) -> float | None:
    sec_val = _pick_first(mapping, *s_keys)
    if sec_val is not None:
        if not _is_finite_number(sec_val):
            raise ValueError(f"non-finite seconds value {sec_val!r}")
        return float(sec_val)
    ms_val = _pick_first(mapping, *ms_keys)
    if ms_val is not None:
        if not _is_finite_number(ms_val):
            raise ValueError(f"non-finite millisecond value {ms_val!r}")
        return float(ms_val) / 1000.0
    return None


def _is_failed_request(req: Mapping[str, Any]) -> bool:
    if req.get("failed") is True or req.get("ok") is False or req.get("success") is False:
        return True
    status = req.get("status")
    if isinstance(status, str):
        norm_status = status.strip().lower()
        if norm_status == "incomplete":
            details = req.get("incomplete_details")
            if details is not None and not isinstance(details, Mapping):
                return True
            nested_reason = details.get("reason") if isinstance(details, Mapping) else None
            token_limits = {"max_output_tokens", "max_tokens", "length"}
            reasons = [r for r in (req.get("reason"), nested_reason) if r is not None]
            if not reasons:
                return True
            normalized: list[str] = []
            for reason in reasons:
                if not isinstance(reason, str):
                    return True
                norm = reason.strip().lower()
                if norm not in token_limits:
                    return True
                normalized.append(norm)
            if len(normalized) == 2 and normalized[0] != normalized[1]:
                return True
        elif norm_status not in _SUCCESS_REQUEST_STATUSES:
            return True
    elif status is not None:
        return True
    return req.get("error") is not None


def _resolve_output_tokens_pair(
    first_key: str,
    first_val: Any,
    second_key: str,
    second_val: Any,
    retok_val: Any,
    *,
    label: str,
    invalid_code: str,
    allow_missing: bool,
    check_retokenized_zero: bool,
) -> tuple[int | None, str | None]:
    present = [(k, v) for k, v in ((first_key, first_val), (second_key, second_val)) if v is not None]
    if not present:
        if check_retokenized_zero and retok_val is not None:
            if not _is_non_negative_int(retok_val):
                return (None, f"INVALID_RETOKENIZED_TOKENS: {label} retokenized_tokens={retok_val!r}")
            if int(retok_val) == 0:
                return (None, f"ZERO_OUTPUT_TOKENS: {label} completed with retokenized_tokens=0")
        if allow_missing:
            return (None, None)
        return (None, f"MISSING_OUTPUT_TOKENS: {label} missing integer {first_key}")
    for key, val in present:
        if not _is_non_negative_int(val):
            return (None, f"{invalid_code}: {label} {key}={val!r}")
    if len(present) == 2 and int(present[0][1]) != int(present[1][1]):
        return (
            None,
            f"CONFLICTING_OUTPUT_TOKENS: {label} has {present[0][0]}={int(present[0][1])} != "
            f"{present[1][0]}={int(present[1][1])}",
        )
    tok = int(present[0][1])
    if check_retokenized_zero and retok_val is not None:
        if not _is_non_negative_int(retok_val):
            return (None, f"INVALID_RETOKENIZED_TOKENS: {label} retokenized_tokens={retok_val!r}")
        if (tok == 0) != (int(retok_val) == 0):
            return (
                None,
                f"CONFLICTING_OUTPUT_TOKENS: {label} has {present[0][0]}={tok} vs "
                f"retokenized_tokens={int(retok_val)}",
            )
    return (tok, None)


def _resolve_request_output_tokens(
    req: Mapping[str, Any],
    idx: int,
    *,
    invalid_code: str = "INVALID_REQUEST_OUTPUT_TOKENS",
    allow_missing: bool = False,
    check_retokenized_zero: bool = True,
) -> tuple[int | None, str | None]:
    return _resolve_output_tokens_pair(
        "output_tokens",
        req.get("output_tokens"),
        "completion_tokens",
        req.get("completion_tokens"),
        req.get("retokenized_tokens"),
        label=f"request {idx}",
        invalid_code=invalid_code,
        allow_missing=allow_missing,
        check_retokenized_zero=check_retokenized_zero,
    )


def _validated_requests(receipt: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
    raw = receipt.get("requests")
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("requests must be a sequence of mappings")
    out: list[Mapping[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"requests[{idx}] must be a mapping")
        out.append(item)
    return out


def _successful_requests(receipt: Mapping[str, Any], *, include_warmup: bool = False) -> list[Mapping[str, Any]] | None:
    validated = _validated_requests(receipt)
    if validated is None:
        return None
    out: list[Mapping[str, Any]] = []
    for item in validated:
        if _is_failed_request(item):
            continue
        if not include_warmup and item.get("warmup") is True:
            continue
        out.append(item)
    return out


def check_track_isolation(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify explicit benchmark track and scheduler_mode tags."""
    violations: list[str] = []
    track = receipt.get("track")
    if not isinstance(track, str) or track not in VALID_TRACKS:
        violations.append(
            f"INVALID_TRACK: track {track!r} must be one of {sorted(VALID_TRACKS)}"
        )
    scheduler_mode = receipt.get("scheduler_mode")
    if not isinstance(scheduler_mode, str) or scheduler_mode not in VALID_SCHEDULER_MODES:
        violations.append(
            f"INVALID_SCHEDULER_MODE: scheduler_mode {scheduler_mode!r} "
            f"must be one of {sorted(VALID_SCHEDULER_MODES)}"
        )
    return (not violations, violations)


def assert_comparable_series(series: Sequence[Mapping[str, Any]]) -> None:
    """Reject missing track tags or mixed-track series in comparative plots."""
    if isinstance(series, (str, bytes)) or not isinstance(series, Sequence):
        raise ValueError("series must be a sequence of mappings")
    tracks: set[str] = set()
    for idx, item in enumerate(series):
        if not isinstance(item, Mapping):
            raise ValueError(f"series[{idx}] must be a mapping")
        track = item.get("track")
        if not isinstance(track, str) or track not in VALID_TRACKS:
            raise ValueError(
                f"series[{idx}] has missing or invalid track {track!r}, "
                f"expected one of {sorted(VALID_TRACKS)}"
            )
        tracks.add(track)
    if len(tracks) > 1:
        raise ValueError(
            f"CROSS_TRACK_COMPARISON_FORBIDDEN: cannot mix tracks {sorted(tracks)} in one series"
        )


def _check_tg_and_ttft_bounds(receipt: Mapping[str, Any], eps: float) -> list[str]:
    violations: list[str] = []
    tg_union = _pick_first(
        receipt, "tg_union_tok_s", "tg_lockstep_tok_s", "tg_union", "decode_union_tok_s"
    )
    tg_active = _pick_first(
        receipt, "tg_active_tok_s", "timed_native_tg_active", "native_tg_active", "tg_active"
    )
    if tg_union is not None:
        if not _is_finite_number(tg_union) or float(tg_union) < 0.0:
            violations.append(f"INVALID_TG_UNION: tg_union={tg_union!r} must be finite and non-negative")
    if tg_active is not None:
        if not _is_finite_number(tg_active) or float(tg_active) < 0.0:
            violations.append(f"INVALID_TG_ACTIVE: tg_active={tg_active!r} must be finite and non-negative")
    if (
        _is_finite_number(tg_union)
        and _is_finite_number(tg_active)
        and float(tg_union) > float(tg_active) + eps
    ):
        violations.append(
            f"TG_UNION_EXCEEDS_ACTIVE: tg_union ({float(tg_union):.6f}) > "
            f"tg_active ({float(tg_active):.6f}) + {eps}"
        )

    try:
        ttft_min = _pick_seconds(receipt, ("ttft_min_s", "ttft_min"), ("ttft_min_ms",))
        ttft_max = _pick_seconds(receipt, ("ttft_max_s", "ttft_max"), ("ttft_max_ms",))
        e2e_s = _pick_seconds(
            receipt, ("e2e_seconds", "e2e_s", "wall_seconds", "bench_wall_seconds"), ("e2e_ms",)
        )
    except ValueError as exc:
        violations.append(f"INVALID_TIMING_FIELD: {exc}")
        return violations

    if ttft_min is not None and ttft_min < 0.0:
        violations.append(f"INVALID_TTFT_MIN: ttft_min={ttft_min} must be non-negative")
    if ttft_max is not None and ttft_max < 0.0:
        violations.append(f"INVALID_TTFT_MAX: ttft_max={ttft_max} must be non-negative")
    if e2e_s is not None and e2e_s <= 0.0:
        violations.append(f"INVALID_E2E_SECONDS: e2e_seconds={e2e_s} must be positive")
    if ttft_min is not None and ttft_max is not None and ttft_min > ttft_max + eps:
        violations.append(
            f"TTFT_ORDER_VIOLATION: ttft_min ({ttft_min:.6f}) > ttft_max ({ttft_max:.6f}) + {eps}"
        )
    if ttft_max is not None and e2e_s is not None and ttft_max > e2e_s + eps:
        violations.append(
            f"TTFT_EXCEEDS_E2E: ttft_max ({ttft_max:.6f}) > e2e_seconds ({e2e_s:.6f}) + {eps}"
        )
    if ttft_min is not None and e2e_s is not None and ttft_min > e2e_s + eps:
        violations.append(
            f"TTFT_EXCEEDS_E2E: ttft_min ({ttft_min:.6f}) > e2e_seconds ({e2e_s:.6f}) + {eps}"
        )
    return violations


def check_conservation(
    receipt: Mapping[str, Any],
    *,
    rel_tol: float = CONSERVATION_REL_TOL,
    eps: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Verify throughput token conservation and N-1 decode-union / timing consistency."""
    violations: list[str] = []
    track = receipt.get("track")

    if track == "online_serving":
        throughput = receipt.get("output_throughput_tok_s")
        wall_s = _pick_first(receipt, "bench_wall_seconds", "wall_seconds")
        total_out = receipt.get("total_output_tokens")
        if throughput is None or wall_s is None or total_out is None:
            missing = [
                name
                for name, val in (
                    ("output_throughput_tok_s", throughput),
                    ("bench_wall_seconds", wall_s),
                    ("total_output_tokens", total_out),
                )
                if val is None
            ]
            violations.append(f"MISSING_CONSERVATION_FIELDS: {', '.join(missing)}")
        elif not (_is_finite_number(throughput) and _is_finite_number(wall_s) and _is_finite_number(total_out)):
            violations.append("INVALID_CONSERVATION_FIELDS: conservation inputs must be finite numbers")
        else:
            tp = float(throughput)
            wall = float(wall_s)
            toks = float(total_out)
            if tp < 0.0 or wall <= 0.0 or toks <= 0.0:
                violations.append(
                    f"INVALID_CONSERVATION_RANGE: output_throughput_tok_s={tp}, "
                    f"bench_wall_seconds={wall}, total_output_tokens={toks}"
                )
            else:
                rel_err = abs(tp * wall - toks) / toks
                if not (rel_err < rel_tol):
                    violations.append(
                        f"CONSERVATION_MISMATCH: |{tp} * {wall} - {toks}| / {toks} = "
                        f"{rel_err:.6f} >= {rel_tol}"
                    )

        try:
            online_reqs = _successful_requests(receipt)
        except ValueError as exc:
            violations.append(f"INVALID_REQUESTS: {exc}")
            online_reqs = None

        if online_reqs:
            req_sum = 0
            reqs_valid = True
            for idx, r in enumerate(online_reqs):
                out_tok, err = _resolve_request_output_tokens(r, idx)
                if err is not None:
                    violations.append(err)
                    reqs_valid = False
                    break
                assert out_tok is not None
                req_sum += out_tok
            if reqs_valid and total_out is not None and _is_finite_number(total_out):
                if float(req_sum) != float(total_out):
                    violations.append(
                        f"TOTAL_OUTPUT_TOKENS_MISMATCH: sum(requests.output_tokens)={req_sum} != "
                        f"total_output_tokens={total_out}"
                    )

    if track == "offline_microbench":
        try:
            reqs = _successful_requests(receipt)
        except ValueError as exc:
            violations.append(f"INVALID_REQUESTS: {exc}")
            reqs = None

        if reqs:
            has_timing = any(
                "first_token_s" in r or "last_token_s" in r for r in reqs
            )
            if has_timing:
                intervals: list[tuple[float, float]] = []
                gen_n_minus_1 = 0
                gen_n = 0
                timing_valid = True
                for idx, r in enumerate(reqs):
                    ft = r.get("first_token_s")
                    lt = r.get("last_token_s")
                    out_tok, err = _resolve_request_output_tokens(r, idx)
                    if err is not None:
                        violations.append(err)
                        timing_valid = False
                        break
                    if not (_is_finite_number(ft) and _is_finite_number(lt) and out_tok is not None):
                        violations.append(
                            f"INCOMPLETE_REQUEST_TIMINGS: request {idx} missing valid "
                            "first_token_s, last_token_s or output_tokens"
                        )
                        timing_valid = False
                        break
                    ft_f, lt_f = float(ft), float(lt)
                    if lt_f < ft_f:
                        violations.append(
                            f"INVERTED_REQUEST_INTERVAL: request {idx} last_token_s ({lt_f}) < first_token_s ({ft_f})"
                        )
                        timing_valid = False
                        break
                    intervals.append((ft_f, lt_f))
                    gen_n_minus_1 += max(0, int(out_tok) - 1)
                    gen_n += int(out_tok)

                if timing_valid:
                    union_s = decode_union_seconds(intervals)
                    reported_tg = _pick_first(
                        receipt,
                        "tg_union_tok_s",
                        "tg_lockstep_tok_s",
                        "tg_union",
                        "decode_union_tok_s",
                    )
                    if reported_tg is None:
                        violations.append(
                            "MISSING_TG_UNION: per-request decode timestamps require tg_union_tok_s"
                        )
                    elif not _is_finite_number(reported_tg) or float(reported_tg) < 0.0:
                        violations.append(f"INVALID_TG_UNION: tg_union={reported_tg!r}")
                    elif union_s <= 0.0:
                        if float(reported_tg) > eps:
                            violations.append(
                                f"INVALID_TG_UNION: positive tg_union={float(reported_tg)} with zero decode union duration"
                            )
                    else:
                        rep = float(reported_tg)
                        expected = decode_union_tok_s(gen_n_minus_1, intervals)
                        n_only = gen_n / union_s
                        rel_err = (
                            abs(rep - expected) / expected
                            if expected > 0.0
                            else abs(rep - expected)
                        )
                        if not (rel_err < rel_tol):
                            violations.append(
                                f"DECODE_UNION_N_MINUS_1_MISMATCH: reported tg_union={rep:.6f} "
                                f"diverges from N-1 expected={expected:.6f} (rel_err={rel_err:.6f} >= {rel_tol})"
                            )
                        elif (
                            gen_n > gen_n_minus_1
                            and abs(rep - expected) > 1e-4
                            and abs(rep - n_only) < abs(rep - expected)
                        ):
                            violations.append(
                                f"DECODE_UNION_USES_N_INSTEAD_OF_N_MINUS_1: reported tg_union={rep:.6f} "
                                f"matches N formula ({n_only:.6f}) instead of N-1 ({expected:.6f})"
                            )

    violations.extend(_check_tg_and_ttft_bounds(receipt, eps))
    return (not violations, violations)


def check_wave_depth(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Enforce multi-wave depth for concurrent online serving runs."""
    violations: list[str] = []
    if receipt.get("track") != "online_serving":
        return (True, violations)
    concurrency = _pick_first(receipt, "concurrency", "max_concurrency")
    if concurrency is None:
        violations.append(
            "MISSING_CONCURRENCY: online_serving receipt requires concurrency >= 1"
        )
        return (False, violations)
    if not (_is_non_negative_int(concurrency) and int(concurrency) >= 1):
        violations.append(f"INVALID_CONCURRENCY: concurrency={concurrency!r} must be an integer >= 1")
        return (False, violations)
    conc = int(concurrency)
    num_prompts = receipt.get("num_prompts")
    required = max(MIN_ONLINE_WAVE_MULTIPLIER * conc, MIN_ONLINE_WAVE_PROMPTS) if conc > 1 else 1
    if conc > 1:
        if not _is_non_negative_int(num_prompts):
            violations.append(
                f"SHALLOW_WAVE_DEPTH: concurrency={conc} requires integer num_prompts >= {required}, "
                f"got {num_prompts!r}"
            )
        elif int(num_prompts) < required:
            violations.append(
                f"SHALLOW_WAVE_DEPTH: concurrency={conc} requires num_prompts >= {required}, "
                f"got {num_prompts}"
            )
    elif num_prompts is not None and not _is_non_negative_int(num_prompts):
        violations.append(
            f"INVALID_NUM_PROMPTS: num_prompts={num_prompts!r} must be a non-negative integer"
        )

    try:
        raw_reqs = _validated_requests(receipt)
    except ValueError as exc:
        violations.append(f"INVALID_REQUESTS: {exc}")
        return (False, violations)

    if raw_reqs is not None:
        non_warmup = [req for req in raw_reqs if req.get("warmup") is not True]
        successful = [req for req in non_warmup if not _is_failed_request(req)]
        if _is_non_negative_int(num_prompts) and len(non_warmup) != int(num_prompts):
            violations.append(
                f"NUM_PROMPTS_MISMATCH: declared num_prompts={num_prompts} != "
                f"recorded non-warmup requests={len(non_warmup)}"
            )
        if len(successful) < required:
            violations.append(
                f"SHALLOW_WAVE_DEPTH: concurrency={conc} requires >= {required} successful "
                f"non-warmup requests, got {len(successful)}"
            )
    return (not violations, violations)


def itl_p99_tpot_p50_ratio(receipt: Mapping[str, Any]) -> float | None:
    """Return itl_p99 / tpot_p50 when both metrics are provided, else None."""
    itl_p99 = _pick_seconds(receipt, ("itl_p99_s",), ("itl_p99_ms",))
    tpot_p50 = _pick_seconds(receipt, ("tpot_p50_s",), ("tpot_p50_ms",))
    if itl_p99 is None or tpot_p50 is None:
        return None
    if itl_p99 < 0.0 or tpot_p50 <= 0.0:
        raise ValueError(
            f"itl_p99_s ({itl_p99}) must be non-negative and tpot_p50_s ({tpot_p50}) must be positive"
        )
    return itl_p99 / tpot_p50


def check_chunked_prefill_health(
    receipt: Mapping[str, Any],
    *,
    max_itl_prefill_ratio: float = ITL_STARVATION_PREFILL_RATIO,
    max_itl_p99_tpot_ratio: float | None = None,
) -> tuple[bool, list[str]]:
    """Detect decode starvation or prefill barriers via ITL spike thresholds."""
    violations: list[str] = []
    try:
        itl_max = _pick_seconds(receipt, ("itl_max_s",), ("itl_max_ms",))
        single_long_prefill = _pick_seconds(
            receipt, ("single_long_prefill_s",), ("single_long_prefill_ms",)
        )
    except ValueError as exc:
        return (False, [f"INVALID_ITL_METRIC: {exc}"])

    if itl_max is not None and itl_max < 0.0:
        violations.append(f"INVALID_ITL_MAX: itl_max_s={itl_max} must be non-negative")
    if single_long_prefill is not None and single_long_prefill <= 0.0:
        violations.append(
            f"INVALID_SINGLE_LONG_PREFILL: single_long_prefill_s={single_long_prefill} must be positive"
        )
    if (
        itl_max is not None
        and single_long_prefill is not None
        and itl_max >= 0.0
        and single_long_prefill > 0.0
        and itl_max > max_itl_prefill_ratio * single_long_prefill
    ):
        violations.append(
            f"PREFILL_STARVES_DECODE / BARRIER_DETECTED: itl_max_s={itl_max:.6f} > "
            f"{max_itl_prefill_ratio:.2f} * single_long_prefill_s={single_long_prefill:.6f}"
        )

    try:
        ratio = itl_p99_tpot_p50_ratio(receipt)
    except ValueError as exc:
        violations.append(f"INVALID_ITL_TPOT_RATIO: {exc}")
        return (not violations, violations)

    if ratio is not None and max_itl_p99_tpot_ratio is not None and ratio > max_itl_p99_tpot_ratio:
        violations.append(
            f"ITL_TPOT_SPIKE_RATIO: itl_p99/tpot_p50={ratio:.3f} > {max_itl_p99_tpot_ratio:.3f}"
        )
    return (not violations, violations)


def check_token_counting(
    receipt: Mapping[str, Any],
    *,
    retokenize_rel_tol: float = DEFAULT_RETOKENIZE_REL_TOL,
) -> tuple[bool, list[str]]:
    """Reject SSE chunk token estimates and check retokenized completion token drift."""
    violations: list[str] = []
    top_source = receipt.get("token_count_source")
    if isinstance(top_source, str) and top_source.lower() in DISALLOWED_TOKEN_COUNT_SOURCES:
        violations.append(
            f"SSE_CHUNK_TOKEN_ESTIMATE: token_count_source={top_source!r} is disallowed"
        )

    top_comp, top_err = _resolve_output_tokens_pair(
        "completion_tokens",
        receipt.get("completion_tokens"),
        "total_output_tokens",
        receipt.get("total_output_tokens"),
        receipt.get("retokenized_tokens"),
        label="receipt",
        invalid_code="INVALID_COMPLETION_TOKENS",
        allow_missing=True,
        check_retokenized_zero=True,
    )
    top_retok = receipt.get("retokenized_tokens")
    if top_err is not None:
        violations.append(top_err)
    elif top_retok is not None:
        if not _is_non_negative_int(top_retok):
            violations.append(f"INVALID_RETOKENIZED_TOKENS: retokenized_tokens={top_retok!r}")
        elif top_comp is None:
            violations.append(
                "MISSING_COMPLETION_TOKENS: retokenized_tokens requires completion_tokens or total_output_tokens"
            )
        else:
            comp_i, retok_i = int(top_comp), int(top_retok)
            if comp_i != retok_i:
                rel_diff = abs(comp_i - retok_i) / max(retok_i, 1)
                if retok_i == 0 or rel_diff > retokenize_rel_tol:
                    violations.append(
                        f"TOKEN_COUNT_DRIFT: completion_tokens={comp_i} vs "
                        f"retokenized_tokens={retok_i} (rel_diff={rel_diff:.4f} > {retokenize_rel_tol:.4f})"
                    )

    try:
        reqs = _successful_requests(receipt)
    except ValueError as exc:
        violations.append(f"INVALID_REQUESTS: {exc}")
        return (not violations, violations)

    if reqs is None:
        return (not violations, violations)

    for idx, req in enumerate(reqs):
        src = req.get("token_count_source")
        if isinstance(src, str) and src.lower() in DISALLOWED_TOKEN_COUNT_SOURCES:
            violations.append(
                f"SSE_CHUNK_TOKEN_ESTIMATE: request {idx} uses token_count_source={src!r}"
            )
        comp, comp_err = _resolve_request_output_tokens(
            req,
            idx,
            invalid_code="INVALID_COMPLETION_TOKENS",
            allow_missing=True,
            check_retokenized_zero=True,
        )
        if comp_err is not None:
            violations.append(comp_err)
            continue
        if comp is not None and "sse_chunks" in req and req["sse_chunks"] is not None:
            if not _is_non_negative_int(req["sse_chunks"]):
                violations.append(
                    f"INVALID_SSE_CHUNKS: request {idx} sse_chunks={req['sse_chunks']!r}"
                )
        retok = req.get("retokenized_tokens")
        if retok is not None:
            if not _is_non_negative_int(retok):
                violations.append(
                    f"INVALID_RETOKENIZED_TOKENS: request {idx} retokenized_tokens={retok!r}"
                )
            elif comp is None:
                violations.append(
                    f"MISSING_COMPLETION_TOKENS: request {idx} has retokenized_tokens without completion_tokens"
                )
            else:
                comp_i, retok_i = int(comp), int(retok)
                if comp_i != retok_i:
                    rel_diff = abs(comp_i - retok_i) / max(retok_i, 1)
                    if retok_i == 0 or rel_diff > retokenize_rel_tol:
                        violations.append(
                            f"TOKEN_COUNT_DRIFT: request {idx} completion_tokens={comp_i} vs "
                            f"retokenized_tokens={retok_i} (rel_diff={rel_diff:.4f} > {retokenize_rel_tol:.4f})"
                        )
    return (not violations, violations)


def check_output_lengths(
    receipt: Mapping[str, Any],
    *,
    min_ratio: float = NATURAL_OUTPUT_MIN_RATIO,
    max_ratio: float = NATURAL_OUTPUT_MAX_RATIO,
) -> tuple[bool, list[str]]:
    """Check output length completeness for ignore_eos=True and natural-generation runs."""
    violations: list[str] = []
    try:
        reqs = _successful_requests(receipt)
    except ValueError as exc:
        return (False, [f"INVALID_REQUESTS: {exc}"])

    top_ignore_eos = receipt.get("ignore_eos")
    top_target = _pick_first(receipt, "target_max_tokens", "max_tokens")
    top_ref = receipt.get("reference_output_tokens")

    if reqs is not None:
        if not reqs:
            violations.append("NO_SUCCESSFUL_REQUESTS: requests has zero non-failed entries")
            return (False, violations)
        for idx, req in enumerate(reqs):
            out_tok, tok_err = _resolve_request_output_tokens(
                req,
                idx,
                allow_missing=True,
                check_retokenized_zero=True,
            )
            req_ignore_eos = (
                req["ignore_eos"] if req.get("ignore_eos") is not None else top_ignore_eos
            ) is True
            req_target = _pick_first(req, "target_max_tokens", "max_tokens")
            if req_target is None:
                req_target = top_target

            if tok_err is not None:
                violations.append(tok_err)
                continue
            if out_tok is None:
                if req_ignore_eos and (not _is_non_negative_int(req_target) or int(req_target) <= 0):
                    violations.append(
                        f"MISSING_TARGET_MAX_TOKENS: request {idx} ignore_eos=True requires positive target_max_tokens"
                    )
                else:
                    violations.append(
                        f"MISSING_OUTPUT_TOKENS: request {idx} missing integer output_tokens"
                    )
                continue
            if int(out_tok) == 0:
                violations.append(
                    f"ZERO_OUTPUT_TOKENS: request {idx} completed with output_tokens=0"
                )
                continue

            if req_ignore_eos:
                if not _is_non_negative_int(req_target) or int(req_target) <= 0:
                    violations.append(
                        f"MISSING_TARGET_MAX_TOKENS: request {idx} ignore_eos=True requires positive target_max_tokens"
                    )
                elif int(out_tok) != int(req_target):
                    violations.append(
                        f"OUTPUT_LENGTH_MISMATCH: request {idx} output_tokens={out_tok} != "
                        f"target_max_tokens={req_target} under ignore_eos=True"
                    )
            else:
                req_ref = req.get("reference_output_tokens")
                if req_ref is not None:
                    if not _is_finite_number(req_ref) or float(req_ref) <= 0.0:
                        violations.append(
                            f"INVALID_REFERENCE_OUTPUT_TOKENS: request {idx} reference_output_tokens={req_ref!r}"
                        )
                    else:
                        ratio = float(out_tok) / float(req_ref)
                        if ratio < min_ratio - 1e-9 or ratio > max_ratio + 1e-9:
                            violations.append(
                                f"NATURAL_OUTPUT_LENGTH_OUT_OF_RANGE: request {idx} ratio={ratio:.4f} "
                                f"outside [{min_ratio:.2f}, {max_ratio:.2f}]"
                            )
    else:
        total_out, top_err = _resolve_output_tokens_pair(
            "total_output_tokens",
            receipt.get("total_output_tokens"),
            "completion_tokens",
            receipt.get("completion_tokens"),
            receipt.get("retokenized_tokens"),
            label="receipt",
            invalid_code="INVALID_COMPLETION_TOKENS",
            allow_missing=True,
            check_retokenized_zero=True,
        )
        if top_err is not None:
            violations.append(top_err)
        zero_total = total_out is not None and total_out == 0
        if zero_total:
            violations.append("ZERO_OUTPUT_TOKENS: total_output_tokens=0")
        if top_ignore_eos is True and top_err is None:
            if not _is_non_negative_int(top_target) or int(top_target) <= 0:
                violations.append(
                    f"MISSING_TARGET_MAX_TOKENS: ignore_eos=True requires positive target_max_tokens, got {top_target!r}"
                )
            elif not zero_total:
                completed = _pick_first(receipt, "completed", "num_prompts")
                if _is_non_negative_int(completed) and int(completed) > 0 and total_out is not None:
                    expected_total = int(completed) * int(top_target)
                    if total_out != expected_total:
                        violations.append(
                            f"OUTPUT_LENGTH_MISMATCH: total_output_tokens={total_out} != "
                            f"{completed} * {top_target} ({expected_total}) under ignore_eos=True"
                        )

    if top_ignore_eos is not True and top_ref is not None:
        total_out = receipt.get("total_output_tokens")
        if total_out is None and reqs:
            resolved = [
                _resolve_request_output_tokens(r, i, allow_missing=False)[0]
                for i, r in enumerate(reqs)
            ]
            if all(v is not None for v in resolved):
                total_out = sum(v for v in resolved if v is not None)
        if not _is_finite_number(top_ref) or float(top_ref) <= 0.0:
            violations.append(
                f"INVALID_REFERENCE_OUTPUT_TOKENS: reference_output_tokens={top_ref!r}"
            )
        elif not _is_non_negative_int(total_out):
            violations.append(
                "MISSING_TOTAL_OUTPUT_TOKENS: reference_output_tokens requires total_output_tokens"
            )
        elif int(total_out) > 0:
            ratio = float(total_out) / float(top_ref)
            if ratio < min_ratio - 1e-9 or ratio > max_ratio + 1e-9:
                violations.append(
                    f"NATURAL_OUTPUT_LENGTH_OUT_OF_RANGE: total ratio={ratio:.4f} "
                    f"outside [{min_ratio:.2f}, {max_ratio:.2f}]"
                )

    return (not violations, violations)


def check_prefix_cache(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Enforce prefix-cache transparency for uncached and cached tracks."""
    violations: list[str] = []
    mode = receipt.get("prefix_cache_mode")
    if mode is None:
        return (True, violations)
    if not isinstance(mode, str) or mode not in VALID_PREFIX_CACHE_MODES:
        violations.append(
            f"INVALID_PREFIX_CACHE_MODE: prefix_cache_mode {mode!r} "
            f"must be one of {sorted(VALID_PREFIX_CACHE_MODES)}"
        )
        return (False, violations)

    cached_tokens = receipt.get("cached_tokens")
    if mode == "uncached":
        if not _is_non_negative_int(cached_tokens) or int(cached_tokens) != 0:
            violations.append(
                f"UNCACHED_PREFIX_CACHE_HIT: prefix_cache_mode='uncached' requires cached_tokens == 0, "
                f"got {cached_tokens!r}"
            )
        try:
            reqs = _successful_requests(receipt, include_warmup=True)
        except ValueError as exc:
            violations.append(f"INVALID_REQUESTS: {exc}")
            reqs = None
        if reqs:
            for idx, req in enumerate(reqs):
                req_cached = req.get("cached_tokens")
                if req_cached is not None and (
                    not _is_non_negative_int(req_cached) or int(req_cached) != 0
                ):
                    violations.append(
                        f"UNCACHED_PREFIX_CACHE_HIT: request {idx} has cached_tokens={req_cached!r}"
                    )
    elif mode == "cached":
        if not _is_non_negative_int(cached_tokens):
            violations.append(
                f"MISSING_CACHED_TOKENS: prefix_cache_mode='cached' requires integer cached_tokens >= 0, "
                f"got {cached_tokens!r}"
            )
        hit_rate = receipt.get("cache_hit_rate")
        if not _is_finite_number(hit_rate):
            violations.append(
                f"MISSING_CACHE_HIT_RATE: prefix_cache_mode='cached' requires finite cache_hit_rate, "
                f"got {hit_rate!r}"
            )
        else:
            rate = float(hit_rate)
            if rate < 0.0 or rate > 1.0:
                violations.append(
                    f"INVALID_CACHE_HIT_RATE: cache_hit_rate={rate} must be within [0.0, 1.0]"
                )
    return (not violations, violations)


def check_environment_guard(
    receipt: Mapping[str, Any],
    *,
    max_phys_footprint_gib: float = M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
    max_swap_delta_mib: float = MAX_SWAP_DELTA_MIB,
    min_rounds: int = MIN_AB_ROUNDS,
) -> tuple[bool, list[str]]:
    """Verify Apple Silicon clean environment, zero-swap memory limits and A/B round hygiene."""
    violations: list[str] = []
    peak = receipt.get("peak_phys_footprint_gib")
    if peak is None and receipt.get("physical_peak_bytes") is not None:
        raw_bytes = receipt["physical_peak_bytes"]
        if _is_finite_number(raw_bytes):
            peak = float(raw_bytes) / float(1 << 30)
        else:
            peak = raw_bytes

    swap = receipt.get("swap_delta_mib")
    if swap is None and receipt.get("swap_increase_bytes") is not None:
        raw_swap = receipt["swap_increase_bytes"]
        if _is_finite_number(raw_swap):
            swap = float(raw_swap) / float(1 << 20)
        else:
            swap = raw_swap

    if peak is None or swap is None:
        missing = [
            name
            for name, val in (
                ("peak_phys_footprint_gib", peak),
                ("swap_delta_mib", swap),
            )
            if val is None
        ]
        violations.append(f"MISSING_MEMORY_GUARD_FIELDS: {', '.join(missing)}")
    elif not (_is_finite_number(peak) and _is_finite_number(swap)):
        violations.append(
            f"INVALID_MEMORY_GUARD_FIELDS: peak={peak!r}, swap_delta_mib={swap!r} must be finite"
        )
    else:
        _, mem_violations = check_memory_guard(
            float(peak),
            float(swap),
            max_phys_footprint_gib=max_phys_footprint_gib,
            max_swap_delta_mib=max_swap_delta_mib,
        )
        violations.extend(mem_violations)

    other_metal = receipt.get("other_metal_processes")
    if other_metal is not None:
        is_clean_seq = (
            isinstance(other_metal, Sequence)
            and not isinstance(other_metal, (str, bytes, bytearray))
        )
        if other_metal is False or (_is_non_negative_int(other_metal) and int(other_metal) == 0):
            pass
        elif is_clean_seq and len(other_metal) == 0:
            pass
        elif other_metal is True or (_is_non_negative_int(other_metal) and int(other_metal) > 0):
            violations.append(
                f"DIRTY_METAL_ENVIRONMENT: other_metal_processes={other_metal!r} must be empty/zero"
            )
        elif is_clean_seq and len(other_metal) > 0:
            violations.append(
                f"DIRTY_METAL_ENVIRONMENT: other_metal_processes={list(other_metal)!r} must be empty"
            )
        else:
            violations.append(
                f"INVALID_OTHER_METAL_PROCESSES: other_metal_processes={other_metal!r} must be False, 0 or []"
            )

    aggregation = receipt.get("aggregation")
    if aggregation is not None:
        if not isinstance(aggregation, str) or aggregation.lower() in CHERRY_PICK_AGGREGATIONS:
            violations.append(
                f"CHERRY_PICK_AGGREGATION: aggregation={aggregation!r} is disallowed"
            )

    if "rounds" in receipt and receipt["rounds"] is not None:
        rounds_val = receipt["rounds"]
        if isinstance(rounds_val, Sequence) and not isinstance(rounds_val, (str, bytes)):
            num_rounds = len(rounds_val)
        elif _is_non_negative_int(rounds_val):
            num_rounds = int(rounds_val)
        else:
            violations.append(f"INVALID_ROUNDS: rounds={rounds_val!r} must be an integer or list")
            num_rounds = None
        if num_rounds is not None and num_rounds < min_rounds:
            violations.append(
                f"CHERRY_PICK_SINGLE_RUN: rounds={num_rounds} < minimum {min_rounds} alternating A/B rounds"
            )

    return (not violations, violations)


def _declares_exact_precision(value: Any) -> bool:
    modes = (value.get("default"), value.get("mode")) if isinstance(value, Mapping) else (value,)
    return any(isinstance(mode, str) and mode.strip().casefold() == "exact" for mode in modes)


def _parse_plan_names(names_str: str) -> int | None:
    stripped = names_str.strip()
    if not stripped:
        return None
    if stripped.upper() == "EXACT":
        return 0
    bits = 0
    for part in stripped.split("|"):
        name = part.strip().upper()
        if not name or name == "EXACT" or name not in KNOWN_PLAN_BITS:
            return None
        bit = KNOWN_PLAN_BITS[name]
        if bits & bit:
            return None
        bits |= bit
    return bits


def _parse_verify_plan(value: Any) -> tuple[bool, int | None, str | None]:
    if value is None:
        return (True, None, None)
    if not isinstance(value, str):
        return (False, None, f"verify_plan={value!r} must be a string")
    text = value.strip()
    if not text:
        return (True, None, None)

    bits: int | None = None
    lowered = text.lower()
    if lowered in {"exact", "plan::exact"}:
        bits = 0
    elif m := re.fullmatch(rf"Plan\(\s*({_HEX_LITERAL_PAT})\s*(?::\s*([^)]+))?\s*\)", text, re.IGNORECASE):
        hex_bits = int(m.group(1).replace("_", ""), 16)
        if m.group(2) is not None:
            name_bits = _parse_plan_names(m.group(2))
            if name_bits is None or name_bits != hex_bits:
                return (False, None, f"mismatched verify_plan {value!r}")
        bits = hex_bits
    elif m := re.fullmatch(rf"({_HEX_LITERAL_PAT})\s*\(\s*([^)]+)\s*\)", text):
        hex_bits = int(m.group(1).replace("_", ""), 16)
        name_bits = _parse_plan_names(m.group(2))
        if name_bits is None or name_bits != hex_bits:
            return (False, None, f"mismatched verify_plan {value!r}")
        bits = hex_bits
    elif re.fullmatch(rf"(?:{_HEX_LITERAL_PAT}|0(?:_?0)*)", text):
        bits = int(text.replace("_", ""), 16) if lowered.startswith("0x") else 0
    else:
        bits = _parse_plan_names(text)

    if bits is None:
        return (False, None, f"unknown verify_plan {value!r}")
    unknown = bits & ~KNOWN_PLAN_MASK
    if unknown != 0:
        return (False, None, f"verify_plan {value!r} has unknown bits {unknown:#x}")
    if bin(bits & W_HOT_PLAN_MASK).count("1") > 1:
        return (False, None, f"verify_plan {value!r} selects multiple W_HOT_HI* overlays")
    nax_qmv = KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"] | KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV_G32"]
    incompatible = KNOWN_PLAN_BITS["C_QWEN_WIDE_M4"] | KNOWN_PLAN_BITS["C_FLASH_WIDE_QMV"] | W_HOT_PLAN_MASK
    if bits & nax_qmv and bits & incompatible:
        return (False, None, f"verify_plan {value!r} combines NAX QMV with wide QMV or hot weight overlays")
    return (True, bits, None)


def _dflash_qmv_evidence(receipt: Mapping[str, Any], ext: Mapping[str, Any], plan: int) -> list[str]:
    violations: list[str] = []
    if (type(receipt.get("max_active_sessions")) is not int or receipt["max_active_sessions"] != 1
            or any(type(receipt[k]) is not int or receipt[k] != 1 for k in ("streams", "width") if k in receipt)):
        violations.append("INVALID_EXTERNAL_DRAFT_NAX_WIDTH: QMV evidence requires one active session")
    if (ext.get("resident_quant") != "oq4_g64_bf16_codebooks"
            or type(ext.get("block_size")) is not int or ext["block_size"] < 8):
        violations.append("INVALID_EXTERNAL_DRAFT_NAX_QUANT: QMV requires an eight-row Q4 draft")

    def hits(key: str, size: int) -> int:
        counts = receipt.get(key)
        if isinstance(counts, list) and len(counts) == size and all(type(n) is int and n >= 0 for n in counts):
            return counts[8]
        return 0

    qmv = hits("nax_verify_qmv_calls_by_width", 9)
    scalar = receipt.get("nax_verify_qmv_calls_8", qmv)
    if qmv == 0 or type(scalar) is not int or scalar != qmv:
        violations.append("MISSING_EXTERNAL_DRAFT_NAX_QMV: expected matching positive eight-row QMV counts")
    if plan & KNOWN_PLAN_BITS["C_VERIFY_NAX_SDPA"] and not hits("nax_verify_sdpa_calls_by_width", 33):
        violations.append("MISSING_EXTERNAL_DRAFT_NAX_SDPA: expected a positive eight-row SDPA count")
    return violations


def _dflash_request_plan_violations(reqs: list[Mapping[str, Any]], plan: int) -> list[str]:
    violations: list[str] = []
    prefix = "EXTERNAL_DRAFT_REQUEST_PLAN_MISMATCH:"
    if any("verify_plan_bits" in req for req in reqs):
        union = 0
        submitted_full_plan = False
        for idx, req in enumerate(reqs):
            if "verify_plan_bits" not in req:
                if any(key in req for key in ("plan", "plan_bits", "final_plan_bits", "external_draft")):
                    violations.append(f"{prefix} request {idx} has plan evidence without committed verify_plan_bits")
                continue
            bits = req["verify_plan_bits"]
            if type(bits) is not int or (bits != 0 and bits not in DFLASH2_LOSSY_VERIFY_PLANS):
                violations.append(f"{prefix} request {idx} has invalid verify_plan_bits={bits!r}")
                continue
            union |= bits
            submitted_full_plan |= bits == plan
            for key in ("plan", "plan_bits"):
                if key in req and (type(req[key]) is not int or req[key] != bits):
                    violations.append(f"{prefix} request {idx} {key}={req[key]!r} must match its committed bits {bits:#x}")
        if union != plan:
            violations.append(f"{prefix} committed request union {union:#x} must match verify_plan {plan:#x}")
        stacked = KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"] | KNOWN_PLAN_BITS["C_VERIFY_NAX_SDPA"]
        if plan == stacked and not submitted_full_plan:
            violations.append(f"{prefix} at least one request must commit the full stacked plan {stacked:#x}")
    elif plan & KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"]:
        violations.append(f"{prefix} QMV request rows must supply actual verify_plan_bits")
    elif plan:
        for idx, req in enumerate(reqs):
            for key in ("plan", "plan_bits"):
                if key in req and (type(req[key]) is not int or req[key] != plan):
                    violations.append(f"{prefix} request {idx} {key}={req[key]!r} must match verify_plan {plan:#x}")
    return violations


def check_external_draft(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Enforce license, provenance, and lossless hash parity for optional external drafts."""
    violations: list[str] = []
    ext = receipt.get("external_draft")
    if ext is None:
        return (True, violations)
    if not isinstance(ext, Mapping):
        return (False, ["INVALID_EXTERNAL_DRAFT: external_draft must be a JSON object"])

    enabled = ext.get("enabled")
    if not isinstance(enabled, bool):
        return (False, [f"INVALID_EXTERNAL_DRAFT_ENABLED: enabled={enabled!r} must be boolean"])
    if enabled is False:
        return (True, violations)

    license_spdx = ext.get("license_spdx")
    if not isinstance(license_spdx, str) or license_spdx not in ALLOWED_EXTERNAL_DRAFT_LICENSES:
        violations.append(
            f"DISALLOWED_EXTERNAL_DRAFT_LICENSE: license_spdx={license_spdx!r} "
            f"must be one of {sorted(ALLOWED_EXTERNAL_DRAFT_LICENSES)}"
        )

    for key, code in (
        ("architecture", "INVALID_EXTERNAL_DRAFT_ARCHITECTURE"),
        ("repo_or_path", "INVALID_EXTERNAL_DRAFT_REPO_OR_PATH"),
        ("resident_quant", "INVALID_EXTERNAL_DRAFT_RESIDENT_QUANT"),
    ):
        val = ext.get(key)
        if not isinstance(val, str) or not val.strip():
            violations.append(f"{code}: {key}={val!r} must be a non-empty string")

    sha = ext.get("safetensors_sha256")
    if not isinstance(sha, str) or not _SHA256_HEX_RE.fullmatch(sha):
        violations.append(
            f"INVALID_EXTERNAL_DRAFT_SHA256: safetensors_sha256={sha!r} must be 64 hex chars"
        )

    parsed_nums: dict[str, int] = {}
    for key, min_val, code in (
        ("disk_bytes", 1, "INVALID_EXTERNAL_DRAFT_DISK_BYTES"),
        ("resident_bytes", 1, "INVALID_EXTERNAL_DRAFT_RESIDENT_BYTES"),
        ("block_size", 2, "INVALID_EXTERNAL_DRAFT_BLOCK_SIZE"),
        ("verify_steps", 1, "INVALID_EXTERNAL_DRAFT_VERIFY_STEPS"),
        ("committed_tokens", 1, "INVALID_EXTERNAL_DRAFT_COMMITTED_TOKENS"),
    ):
        val = ext.get(key)
        if not _is_non_negative_int(val) or int(val) < min_val:
            violations.append(f"{code}: {key}={val!r} must be an integer >= {min_val}")
        else:
            parsed_nums[key] = int(val)

    if {"block_size", "verify_steps", "committed_tokens"} <= parsed_nums.keys():
        blk = min(parsed_nums["block_size"], 8)
        steps = parsed_nums["verify_steps"]
        committed = parsed_nums["committed_tokens"]
        if committed < steps or committed > steps * blk:
            violations.append(
                f"INVALID_EXTERNAL_DRAFT_CONSERVATION: committed_tokens={committed} must satisfy "
                f"verify_steps ({steps}) <= committed_tokens <= verify_steps * min(block_size, 8) ({steps * blk})"
            )
        if "mean_acceptance_length" in ext and ext.get("mean_acceptance_length") is not None:
            mal = ext.get("mean_acceptance_length")
            if isinstance(mal, bool) or not isinstance(mal, (int, float)) or not math.isfinite(float(mal)):
                violations.append(
                    f"INVALID_EXTERNAL_DRAFT_MEAN_ACCEPTANCE: mean_acceptance_length={mal!r} must be finite numeric"
                )
            else:
                mal_f = float(mal)
                expected_mal = committed / steps
                if mal_f < 1.0 or mal_f > float(blk) or abs(mal_f - expected_mal) > 1e-2:
                    violations.append(
                        f"INVALID_EXTERNAL_DRAFT_MEAN_ACCEPTANCE: mean_acceptance_length={mal_f:.6f} "
                        f"must lie in [1.0, {blk}] and match committed_tokens/verify_steps ({expected_mal:.6f})"
                    )

    lossless_mode = ext.get("lossless_mode")
    if not isinstance(lossless_mode, str) or lossless_mode not in ALLOWED_EXTERNAL_DRAFT_LOSSLESS_MODES:
        violations.append(
            f"INVALID_EXTERNAL_DRAFT_LOSSLESS_MODE: lossless_mode={lossless_mode!r} "
            f"must be one of {sorted(ALLOWED_EXTERNAL_DRAFT_LOSSLESS_MODES)}"
        )

    hash_version = ext.get("output_hash_version")
    if hash_version is not None and (type(hash_version) is not int or hash_version != 2):
        violations.append(
            f"INVALID_EXTERNAL_DRAFT_OUTPUT_HASH_VERSION: output_hash_version={hash_version!r} must be integer 2"
        )

    verify_plan = ext.get("verify_plan")
    plan_ok, plan_bits, plan_err = _parse_verify_plan(verify_plan)
    kind_val = ext.get("kind")
    arch_str = ext.get("architecture")
    if kind_val is not None:
        if not isinstance(kind_val, str) or kind_val.strip().lower() not in ALLOWED_EXTERNAL_DRAFT_KINDS:
            violations.append(
                f"INVALID_EXTERNAL_DRAFT_KIND: kind={kind_val!r} "
                f"must be one of {sorted(ALLOWED_EXTERNAL_DRAFT_KINDS)}"
            )
    elif not isinstance(arch_str, str) or "dflash" not in arch_str.lower():
        violations.append(
            f"INVALID_EXTERNAL_DRAFT_KIND: missing kind requires a DFlash architecture, got {arch_str!r}"
        )

    verify_plan_bits = ext.get("verify_plan_bits")
    if verify_plan_bits is not None:
        if type(verify_plan_bits) is not int or verify_plan_bits < 0:
            violations.append(
                f"INVALID_EXTERNAL_DRAFT_VERIFY_PLAN_BITS: verify_plan_bits={verify_plan_bits!r} "
                "must be a non-negative integer"
            )
        elif lossless_mode == "lossy_plan_verify":
            if verify_plan_bits not in DFLASH2_LOSSY_VERIFY_PLANS or verify_plan_bits != plan_bits:
                violations.append(
                    f"EXTERNAL_DRAFT_VERIFY_PLAN_MISMATCH: verify_plan_bits={verify_plan_bits:#x} "
                    f"must match the isolated verify_plan {verify_plan!r}"
                )
        elif lossless_mode in ("greedy_0ulp_certified", "stochastic_unbiased_certified"):
            if verify_plan_bits != 0:
                violations.append(
                    "LOSSY_EXTERNAL_DRAFT_VERIFY_PLAN_ON_CERTIFIED_MODE: "
                    f"verify_plan_bits={verify_plan_bits:#x} must be 0"
                )

    if lossless_mode == "lossy_plan_verify":
        if not plan_ok or plan_bits is None or plan_bits == 0:
            detail = plan_err or "lossy_plan_verify requires a non-exact verify_plan"
            violations.append(f"MISSING_EXTERNAL_DRAFT_VERIFY_PLAN: {detail}")
        elif plan_bits not in DFLASH2_LOSSY_VERIFY_PLANS:
            violations.append(
                "MISSING_EXTERNAL_DRAFT_VERIFY_PLAN: DFlash2 lossy_plan_verify requires an isolated "
                f"plan from 0x80, 0x100000, 0x200000, or 0x300000, got {verify_plan!r}"
            )
        elif plan_bits & KNOWN_PLAN_BITS["C_VERIFY_NAX_QMV"]:
            if verify_plan_bits is None:
                violations.append("EXTERNAL_DRAFT_VERIFY_PLAN_MISMATCH: QMV requires verify_plan_bits")
            violations.extend(_dflash_qmv_evidence(receipt, ext, plan_bits))
        if any(_declares_exact_precision(receipt.get(field)) for field in ("precision", "precision_mode")):
            violations.append(
                "LOSSY_EXTERNAL_DRAFT_ON_EXACT_TRACK: exact precision requires lossless verification"
            )
        for field in ("model", "target_repo", "model_id"):
            model_val = receipt.get(field)
            if model_val is not None and (
                not isinstance(model_val, str) or not _QWEN27_MODEL_RE.search(model_val.lower())
            ):
                violations.append(
                    f"INCOMPATIBLE_EXTERNAL_DRAFT_MODEL: {field}={model_val!r} must identify Qwen27"
                )
        try:
            reqs = _successful_requests(receipt)
        except ValueError:
            reqs = None
        if reqs is not None and plan_ok and plan_bits in DFLASH2_LOSSY_VERIFY_PLANS:
            violations.extend(_dflash_request_plan_violations(reqs, plan_bits))
    elif lossless_mode in ("greedy_0ulp_certified", "stochastic_unbiased_certified"):
        try:
            reqs = _successful_requests(receipt)
        except ValueError:
            reqs = None
        if reqs is not None:
            violations.extend(_dflash_request_plan_violations(reqs, 0))
        if verify_plan is not None and (not plan_ok or (plan_bits is not None and plan_bits != 0)):
            violations.append(
                "LOSSY_EXTERNAL_DRAFT_VERIFY_PLAN_ON_CERTIFIED_MODE: certified verification requires an exact plan"
            )

    if lossless_mode == "greedy_0ulp_certified":
        if hash_version is None:
            try:
                reqs = _successful_requests(receipt)
            except ValueError:
                reqs = None
            if reqs is not None and len(reqs) > 1:
                violations.append(
                    "INVALID_EXTERNAL_DRAFT_OUTPUT_HASH_VERSION: multiple successful requests require output_hash_version 2"
                )
        out_hash = ext.get("output_tokens_sha256")
        base_hash = ext.get("baseline_output_tokens_sha256")
        if base_hash is None:
            base_hash = receipt.get("baseline_output_tokens_sha256")
        out_ok = isinstance(out_hash, str) and bool(_SHA256_HEX_RE.fullmatch(out_hash))
        base_ok = isinstance(base_hash, str) and bool(_SHA256_HEX_RE.fullmatch(base_hash))
        if not isinstance(out_hash, str) or not out_hash.strip():
            violations.append(
                "MISSING_EXTERNAL_DRAFT_OUTPUT_HASH: greedy_0ulp_certified requires 64-hex output_tokens_sha256"
            )
        elif not out_ok:
            violations.append(
                f"INVALID_EXTERNAL_DRAFT_OUTPUT_HASH: output_tokens_sha256={out_hash!r} must be 64 hex chars"
            )
        if not isinstance(base_hash, str) or not base_hash.strip():
            violations.append(
                "MISSING_EXTERNAL_DRAFT_BASELINE_HASH: greedy_0ulp_certified requires 64-hex baseline_output_tokens_sha256"
            )
        elif not base_ok:
            violations.append(
                f"INVALID_EXTERNAL_DRAFT_BASELINE_HASH: baseline_output_tokens_sha256={base_hash!r} must be 64 hex chars"
            )
        if out_ok and base_ok and out_hash.lower() != base_hash.lower():
            violations.append(
                f"EXTERNAL_DRAFT_HASH_MISMATCH: output_tokens_sha256 ({out_hash!r}) != "
                f"baseline_output_tokens_sha256 ({base_hash!r})"
            )

    return (not violations, violations)


def validate_benchmark_receipt(
    receipt: Mapping[str, Any],
    *,
    max_phys_footprint_gib: float = M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
    max_swap_delta_mib: float = MAX_SWAP_DELTA_MIB,
    retokenize_rel_tol: float = DEFAULT_RETOKENIZE_REL_TOL,
    max_itl_p99_tpot_ratio: float | None = None,
    min_rounds: int = MIN_AB_ROUNDS,
) -> tuple[bool, list[str]]:
    """Run all nine benchmark receipt integrity and track-isolation guardrails."""
    if not isinstance(receipt, Mapping):
        return (False, ["INVALID_RECEIPT: receipt must be a JSON object"])

    violations: list[str] = []
    for _, check_violations in (
        check_track_isolation(receipt),
        check_conservation(receipt),
        check_wave_depth(receipt),
        check_chunked_prefill_health(
            receipt, max_itl_p99_tpot_ratio=max_itl_p99_tpot_ratio
        ),
        check_token_counting(receipt, retokenize_rel_tol=retokenize_rel_tol),
        check_output_lengths(receipt),
        check_prefix_cache(receipt),
        check_environment_guard(
            receipt,
            max_phys_footprint_gib=max_phys_footprint_gib,
            max_swap_delta_mib=max_swap_delta_mib,
            min_rounds=min_rounds,
        ),
        check_external_draft(receipt),
    ):
        violations.extend(check_violations)
    return (not violations, violations)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for benchmark receipt validation."""
    parser = argparse.ArgumentParser(description="Validate benchmark receipts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    val_parser = subparsers.add_parser("validate", help="Validate a benchmark receipt JSON file.")
    val_parser.add_argument("receipt", help="Path to receipt JSON file (or '-' for stdin)")
    val_parser.add_argument("--json", action="store_true", help="Emit validation result as JSON")
    val_parser.add_argument(
        "--max-phys-footprint-gib",
        type=float,
        default=M5_ULTRA_MAX_PHYS_FOOTPRINT_GIB,
        help="Peak physical footprint limit in GiB",
    )
    val_parser.add_argument(
        "--max-swap-delta-mib",
        type=float,
        default=MAX_SWAP_DELTA_MIB,
        help="Maximum allowed host swap delta in MiB",
    )
    val_parser.add_argument(
        "--retokenize-rel-tol",
        type=float,
        default=DEFAULT_RETOKENIZE_REL_TOL,
        help="Allowed relative drift between completion_tokens and retokenized_tokens",
    )
    val_parser.add_argument(
        "--max-itl-p99-tpot-ratio",
        type=float,
        default=None,
        help="Optional upper bound for itl_p99 / tpot_p50 ratio",
    )
    val_parser.add_argument(
        "--min-rounds",
        type=int,
        default=MIN_AB_ROUNDS,
        help="Minimum alternating A/B rounds when rounds is present",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "validate":
        try:
            if args.receipt == "-":
                raw = json.load(sys.stdin)
            else:
                with open(args.receipt, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: failed to load receipt {args.receipt!r}: {exc}", file=sys.stderr)
            return 2

        ok, violations = validate_benchmark_receipt(
            raw,
            max_phys_footprint_gib=args.max_phys_footprint_gib,
            max_swap_delta_mib=args.max_swap_delta_mib,
            retokenize_rel_tol=args.retokenize_rel_tol,
            max_itl_p99_tpot_ratio=args.max_itl_p99_tpot_ratio,
            min_rounds=args.min_rounds,
        )
        ratio: float | None = None
        if isinstance(raw, Mapping):
            try:
                ratio = itl_p99_tpot_p50_ratio(raw)
            except ValueError:
                ratio = None

        if args.json:
            payload: dict[str, Any] = {"ok": ok, "violations": violations}
            if ratio is not None:
                payload["itl_p99_tpot_p50_ratio"] = ratio
            print(json.dumps(payload, indent=2))
        else:
            if ok:
                msg = f"OK: {args.receipt}"
                if ratio is not None:
                    msg += f" (itl_p99/tpot_p50={ratio:.3f})"
                print(msg)
            else:
                print(f"INVALID: {args.receipt} ({len(violations)} violation(s))")
                for item in violations:
                    print(f"  - {item}")
                if ratio is not None:
                    print(f"  note: itl_p99/tpot_p50={ratio:.3f}")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
