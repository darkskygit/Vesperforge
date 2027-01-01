#!/usr/bin/env python3
"""Build and run the tests/native_*.cpp suites.

Every suite builds with `-std=c++20 -O2 -Wall -Wextra -Werror` against MLX from MLX_ROOT.
The script finds the native translation units a suite links from the build command in its
header comment and from the test files it includes. Link sources build once per run.

  python3 tools/run_native_tests.py --list
  python3 tools/run_native_tests.py --compile-only
  python3 tools/run_native_tests.py --all-synthetic
  python3 tools/run_native_tests.py --suite native_glm_kda --suite native_metal_kernel
  python3 tools/run_native_tests.py --affected native/text_weights.hpp --list

A suite marked needs_weights reads an external checkpoint or fixture in its default mode.
`--all-synthetic` builds every suite, runs synthetic modes where present, and reports
suites without synthetic modes as COMPILE_ONLY. Explicit `--suite NAME` without
`--compile-only` fails when the selected suite has no synthetic modes.

Pass existing tracked source files relative to the repository root with `--affected PATH`.
It selects suites that use any of those paths and applies the same synthetic run
policy as `--all-synthetic`. Add `--compile-only` to build them without running.
Discovery follows literal includes in all branches of the test and its link sources.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from bench_guard import pid_rusage
except (ImportError, OSError):
    pid_rusage = None

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
NATIVE = ROOT / "native"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
FRAMEWORKS = [f for name in ("Foundation", "Metal", "Accelerate", "CoreFoundation", "CoreGraphics", "ImageIO")
              for f in ("-framework", name)]

# Synthetic runs of a suite whose default run does not cover it. Each entry is a list of
# (argv, extra environment). A suite not listed runs once with no arguments.
# "{work}" in an argument becomes a fresh temporary directory.
RUNS: dict[str, list[tuple[list[str], dict[str, str]]]] = {
    "native_attention": [(["--cache-cpu"], {}), (["--qsa-simdgroup"], {})],
    "native_flash_batch_mtp": [
        ([], {}),
        (["narrow-tail"], {}),
        (["narrow-tail"], {"VESPERFORGE_COPY_DRAFT": "0"}),
        (["inflight-draft"], {}),
        (["inflight-draft", "--geometry", "80b"], {}),
    ],
    "native_flash_prefill_moe": [
        (["--check-headers"], {}),
        (["--reuse-only"], {}),
        (["--verify"], {}),
        (["--verify-rows"], {}),
    ],
    "native_qsa_indexed_decode": [(["--cpu"], {}), (["--gpu"], {})],
    "native_flash_decode_moe": [([], {}), (["--gpu"], {})],
    "native_qsa_paged": [(["--cpu"], {}), ([], {})],
    "native_qsa_policy": [([], {}), (["--builtin-metal"], {})],
    "native_qwen27_dflash2": [([], {})],
    "native_nax_verify_qmv": [([], {})],
    "native_qwen27_batch_mtp": [
        ([], {}),
        ([], {"VESPERFORGE_HOST_VERIFY_READOUT": "1"}),
        (["mtp-nonfinite"], {}),
        (["mtp-nax"], {}),
        (["narrow-tail"], {}),
        (["narrow-decode"], {}),
        (["inflight-draft"], {}),
        (["shortlist-prewarm"], {}),
        (["context-growth"], {}),
    ],
    "native_qwen27_mtp_parity": [
        (["{work}"], {"VESPERFORGE_BATCH_ROW_EXACT_QMV": "0"}),
        (["{work}"], {"VESPERFORGE_BATCH_ROW_EXACT_QMV": "1"}),
    ],
    "native_glm_batch_mtp": [([], {}), (["narrow-tail"], {})],
    "native_glm_mtp_pair": [(["--synthetic"], {})],
    "native_session_transaction": [
        (["--structural", "--qwen-synthetic", "--flash-synthetic", "--glm"], {}),
    ],
    "native_sampling_readout": [(["readout"], {}), (["s1"], {})],
    "native_glm_prefill_moe": [([], {}), (["--check-headers"], {})],
    "native_bailing": [([], {}), (["narrow-decode"], {}), (["narrow-draft"], {})],
    "native_bailing_kda": [([], {})],
    "native_bailing_mla_decode": [([], {})],
    "native_bailing_mla_prefill": [([], {})],
    "native_bailing_quant": [([], {})],
    "native_inkling2": [([], {}), (["narrow-decode"], {}), (["narrow-draft"], {})],
    "native_inkling2_attn": [([], {})],
    "native_inkling2_fused": [([], {})],
    "native_ernie55": [([], {})],
    "native_ernie55_dspark": [([], {})],
    "native_ernie55_prefill_attn": [([], {})],
    "native_nemochonk_e2e": [([], {})],
    "native_dflash2": [([], {})],
    "native_dflash2_fast": [([], {})],
    "native_flash_dflash2": [([], {})],
    "native_vision": [(["{work}"], {})],
}

# Suites whose default mode reads an external checkpoint or fixture, with what it needs.
NEEDS_WEIGHTS: dict[str, str] = {
    "native_1m_context_parity": "oMLX 0.8.4 metallibs in an omlx/custom_kernels directory above libmlx",
    "native_attention": "FIXTURE.safetensors from tools/attention_reference.py (default and --cpu, --gdn-ab)",
    "native_glm_mtp_pair": "CHECKPOINT_MANIFEST of a GLM checkpoint (synthetic mode runs)",
    "native_qwen35": "FIXTURE.safetensors from tools/qwen35_reference.py",
    "native_qwen35_checkpoint_qmv": "manifest of a Qwen3.5 checkpoint",
    "native_session_transaction": "--qwen and --flash fixtures (synthetic modes run)",
}

NATIVE_SOURCE = re.compile(r"\bnative/([A-Za-z0-9_]+\.cpp)\b")
LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+\.cpp)"', re.M)
INCLUDE_DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>)', re.M)


@dataclass
class Suite:
    name: str
    path: Path
    sources: list[str] = field(default_factory=list)
    header_werror: bool = False
    runs: list[tuple[list[str], dict[str, str]]] = field(default_factory=list)
    needs_weights: str = ""

    @property
    def synthetic_runs(self):
        return self.runs if self.name not in NEEDS_WEIGHTS or self.name in RUNS else []


def header(path: Path) -> str:
    lines = []
    for line in path.read_text().splitlines():
        if not line.startswith("//"):
            break
        lines.append(line)
    return "\n".join(lines)


def included_tests(path: Path, seen: set[Path]) -> list[Path]:
    """Test and native .cpp files that `path` pulls in through #include, in include order."""
    found = []
    for name in LOCAL_INCLUDE.findall(path.read_text()):
        for base in (path.parent, NATIVE, TESTS):
            target = (base / name).resolve()
            if target.exists() and target not in seen:
                seen.add(target)
                found.append(target)
                found.extend(included_tests(target, seen))
                break
    return found


def discover() -> list[Suite]:
    suites = []
    paths = sorted({*TESTS.glob("native_*.cpp"), *TESTS.glob("moss_*.cpp")})
    for path in paths:
        name = path.stem
        text = header(path)
        included = included_tests(path, {path.resolve()})
        sources = [s for s in dict.fromkeys(NATIVE_SOURCE.findall(text))]
        for other in included:
            if other.parent == TESTS.resolve():
                sources += [s for s in NATIVE_SOURCE.findall(header(other))]
        # A translation unit compiled into the test through #include must not link again.
        inlined = {p.name for p in included if p.parent == NATIVE.resolve()}
        sources = [s for s in dict.fromkeys(sources) if s not in inlined]
        if "text.cpp" in inlined or "text.cpp" in sources:
            for dependency in ("deepseek41.cpp", "deepseek41_calib.cpp", "deepseek41_gptq.cpp", "bailing.cpp",
                               "inkling2.cpp", "ernie55.cpp", "nemochonk.cpp"):
                if dependency not in sources and dependency not in inlined:
                    sources.append(dependency)
        suites.append(Suite(
            name=name,
            path=path,
            sources=sources,
            header_werror="-Werror" in text,
            runs=RUNS.get(name, [([], {})]),
            needs_weights=NEEDS_WEIGHTS.get(name, ""),
        ))
    return suites


def affected_suites(suites: list[Suite], changed: set[Path]) -> list[Suite]:
    @cache
    def local_includes(path: Path) -> list[Path]:
        includes = []
        text = path.read_text().replace("\\\n", "")
        for quoted, angled in INCLUDE_DIRECTIVE.findall(text):
            search = (path.parent, NATIVE, TESTS) if quoted else (NATIVE, TESTS)
            for directory in search:
                candidate = directory / (quoted or angled)
                if candidate.is_file():
                    target = candidate.resolve()
                    if target.is_relative_to(ROOT):
                        includes.append(target)
                    break
        return includes

    selected = []
    for suite in suites:
        pending = [suite.path.resolve(), *((NATIVE / name).resolve() for name in suite.sources)]
        seen = set()
        while pending:
            path = pending.pop()
            if path in changed:
                selected.append(suite)
                break
            if path not in seen:
                seen.add(path)
                pending.extend(local_includes(path))
    return selected


def mlx_flags(mlx_root: Path) -> tuple[list[str], list[str]]:
    include = ["-Inative", "-Itests", "-isystem", str(mlx_root / "include"),
               "-isystem", str(mlx_root / "include" / "metal_cpp")]
    link = [f"-L{mlx_root / 'lib'}", f"-Wl,-rpath,{mlx_root / 'lib'}", "-lmlx", "-lobjc", *FRAMEWORKS]
    return include, link


def footprint(pid: int) -> tuple[int, int] | None:
    """Current and lifetime peak physical footprint of a live or unreaped process in bytes (macOS only)."""
    return pid_rusage(pid) if pid_rusage is not None else None


def run_command(argv: list[str], env: dict[str, str] | None = None, timeout: float | None = None,
                limit_mib: float | None = None):
    """Run argv from the repository root.

    Returns (code, seconds, peak MiB, output). The peak is the lifetime peak physical footprint
    on macOS, which counts Metal buffers, and the maximum resident set elsewhere. A process whose
    footprint passes limit_mib is killed and returns code -9.
    """
    start = time.monotonic()
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, **(env or {})})
        deadline = None if timeout is None else start + timeout
        peak, killed = None, False

        def sample(pid, peak):
            nonlocal killed
            usage = footprint(pid)
            if usage is None:
                return peak
            if limit_mib and usage[0] > limit_mib * (1 << 20) and not killed:
                proc.kill()
                killed = True
            return max(usage[1], peak or 0)

        while True:
            # The lifetime peak stays readable until the child is reaped. waitid with WNOWAIT
            # keeps it unreaped where Python has it. Elsewhere the last sample stands.
            if hasattr(os, "waitid"):
                exited = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                peak = sample(proc.pid, peak)
                if exited:
                    _, status, usage = os.wait4(proc.pid, 0)
                    break
            else:
                peak = sample(proc.pid, peak)
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    break
            if deadline and time.monotonic() > deadline and not killed:
                proc.kill()
                killed = True
            time.sleep(0.05)
        seconds = time.monotonic() - start
        code = -9 if killed else os.waitstatus_to_exitcode(status)
        if peak is None:
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        out.seek(0)
        return code, seconds, peak / (1 << 20), out.read().decode(errors="replace")


def swap_used_mib() -> float | None:
    if sys.platform != "darwin":
        return None
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    match = re.search(r"used = ([0-9.]+)M", text)
    return float(match.group(1)) if match else None


def build_objects(sources: set[str], out: Path, include: list[str], jobs: int) -> dict[str, dict]:
    def build(source):
        obj = out / "obj" / (Path(source).stem + ".o")
        code, seconds, _, log = run_command(
            ["clang++", *FLAGS, *include, "-c", str(NATIVE / source), "-o", str(obj)])
        return source, {"object": obj, "ok": code == 0, "seconds": seconds, "log": log}

    (out / "obj").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return dict(pool.map(build, sorted(sources)))


def build_suite(suite: Suite, out: Path, include: list[str], link: list[str], objects: dict) -> dict:
    missing = [s for s in suite.sources if not objects[s]["ok"]]
    if missing:
        return {"ok": False, "seconds": 0.0, "log": f"link source failed: {', '.join(missing)}"}
    binary = out / "bin" / suite.name
    code, seconds, _, log = run_command(
        ["clang++", *FLAGS, *include, str(suite.path),
         *[str(objects[s]["object"]) for s in suite.sources], *link, "-o", str(binary)])
    return {"ok": code == 0, "seconds": seconds, "log": log, "binary": binary}


def run_suite(suite: Suite, binary: Path, timeout: float, limit_mib: float | None) -> list[dict]:
    results = []
    for argv, env in suite.synthetic_runs:
        with tempfile.TemporaryDirectory(prefix=suite.name + ".") as work:
            args = [a.replace("{work}", work) for a in argv]
            swap = swap_used_mib()
            code, seconds, peak, log = run_command([str(binary), *args], env, timeout, limit_mib)
            after = swap_used_mib()
        results.append({"argv": argv, "env": env, "code": code, "seconds": round(seconds, 2),
                        "peak_mib": round(peak, 1),
                        "swap_delta_mib": None if swap is None or after is None else round(after - swap, 2),
                        "log_tail": log[-4000:]})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print the suites and how each builds and runs")
    parser.add_argument("--compile-only", action="store_true", help="build the selected suites without running")
    parser.add_argument("--suite", action="append", default=[], help="select one suite (repeatable)")
    parser.add_argument("--affected", action="append", default=[], metavar="PATH",
                        help="select suites that use a tracked repository-relative source path (repeatable)")
    parser.add_argument("--all-synthetic", action="store_true",
                        help="build every suite and run each synthetic mode")
    parser.add_argument("--mlx-root", type=Path, default=os.environ.get("MLX_ROOT"))
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "native-tests")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="parallel compiles (runs are always serial)")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds per run")
    parser.add_argument("--max-footprint-mib", type=float,
                        help="kill a run whose physical footprint passes this many MiB (macOS)")
    args = parser.parse_args(argv)

    suites = discover()
    if args.affected:
        if args.suite or args.all_synthetic:
            parser.error("--affected cannot be combined with --suite or --all-synthetic")
        changed = set()
        for value in args.affected:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                parser.error(f"--affected requires a repository-relative path: {value}")
            target = (ROOT / path).resolve()
            if not target.is_relative_to(ROOT) or not target.is_file():
                parser.error(f"--affected requires an existing source file in the repository: {value}")
            changed.add(target)
        suites = affected_suites(suites, changed)
        if not suites:
            parser.error(f"no native suites depend on the given paths: {', '.join(args.affected)}")
    elif args.suite:
        known = {s.name: s for s in suites}
        names = [n if n in known or n.startswith("native_") else "native_" + n for n in args.suite]
        unknown = [n for n in names if n not in known]
        if unknown:
            parser.error(f"unknown suite: {', '.join(unknown)}")
        suites = [known[n] for n in names]
    elif not (args.all_synthetic or args.compile_only or args.list):
        parser.error("select --list, --compile-only, --all-synthetic, --suite or --affected")

    if args.list:
        for s in suites:
            runs = "; ".join(" ".join([*(f"{k}={v}" for k, v in e.items()), *a]) or "(no args)"
                             for a, e in s.synthetic_runs) or "(compile only)"
            print(f"{s.name}\n  link: {' '.join(s.sources) or '-'}\n  header -Werror: {s.header_werror}"
                  f"\n  synthetic runs: {runs}" + (f"\n  needs_weights: {s.needs_weights}" if s.needs_weights else ""))
        return 0

    if not args.mlx_root or not (Path(args.mlx_root) / "lib").is_dir():
        parser.error("set MLX_ROOT or --mlx-root (tools/release.sh mlx <dir> fetches it)")
    if not shutil.which("clang++"):
        parser.error("clang++ not found")
    include, link = mlx_flags(Path(args.mlx_root).resolve())
    out = args.out.resolve()
    (out / "bin").mkdir(parents=True, exist_ok=True)

    report = {"swap_before_mib": swap_used_mib(), "suites": {}}
    objects = build_objects({src for s in suites for src in s.sources}, out, include, args.jobs)
    report["objects"] = {k: {"ok": v["ok"], "seconds": round(v["seconds"], 2),
                             "log": v["log"][-4000:]} for k, v in objects.items()}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        builds = dict(zip([s.name for s in suites],
                          pool.map(lambda s: build_suite(s, out, include, link, objects), suites)))

    failed = 0
    executed = 0
    compile_only = 0
    for s in suites:
        built = builds[s.name]
        entry = {"compile_ok": built["ok"], "compile_seconds": round(built["seconds"], 2),
                 "needs_weights": s.needs_weights, "runs": []}
        if not built["ok"]:
            entry["compile_log"] = built["log"][-6000:]
            ok = False
            status = "FAIL"
        elif args.compile_only:
            ok = True
            status = "COMPILE_ONLY"
            compile_only += 1
        else:
            entry["runs"] = run_suite(s, built["binary"], args.timeout, args.max_footprint_mib)
            if not entry["runs"]:
                if args.suite:
                    ok = False
                    status = "FAIL"
                    entry["error"] = (
                        f"{s.name} requires external weights ({s.needs_weights}), "
                        "pass --compile-only to build without running"
                    )
                else:
                    ok = True
                    status = "COMPILE_ONLY"
                    compile_only += 1
            else:
                ok = all(r["code"] == 0 for r in entry["runs"])
                status = "PASS" if ok else "FAIL"
                executed += 1
        entry["status"] = status
        failed += not ok
        report["suites"][s.name] = entry
        timing = " ".join(f"{r['seconds']}s/{r['peak_mib']}MiB" for r in entry["runs"])
        print(f"{status} {s.name} compile {entry['compile_seconds']}s {timing}".rstrip(), flush=True)
        if not ok:
            if not built["ok"]:
                print(built["log"][-2000:], flush=True)
            elif "error" in entry:
                print(entry["error"], flush=True)
            else:
                print(next(r["log_tail"][-2000:] for r in entry["runs"] if r["code"] != 0), flush=True)

    report["swap_after_mib"] = swap_used_mib()
    if report["swap_before_mib"] is not None and report["swap_after_mib"] is not None:
        report["swap_delta_mib"] = round(report["swap_after_mib"] - report["swap_before_mib"], 2)
    report["summary"] = {
        "total": len(suites),
        "passed": len(suites) - failed,
        "failed": failed,
        "executed": executed,
        "compile_only": compile_only,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{len(suites) - failed}/{len(suites)} passed "
          f"({executed} executed, {compile_only} compile_only), swap delta "
          f"{report.get('swap_delta_mib', 'n/a')} MiB, report {out / 'report.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
