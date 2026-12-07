"""Shared benchmark guardrails and throughput formulas.

Single source of truth for the memory caps, zero-swap rule and interval-union
timing definitions documented in docs/benchmarks.md.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import signal
import subprocess
import time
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


def swap_used_mib() -> float:
    """Return the host swap in use from `vm.swapusage`."""
    text = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage"], check=True, capture_output=True, text=True
    ).stdout
    match = re.search(r"used = ([0-9.]+)M", text)
    if match is None:
        raise ValueError(f"unexpected vm.swapusage output {text!r}")
    return float(match.group(1))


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
            if violations or not live:
                break
            time.sleep(interval_s)
    finally:
        if process.poll() is None or group_alive(process.pid):
            _stop_group(process, term_grace_s)
    return GuardReport(process.returncode, peak, swap_delta, violations)
