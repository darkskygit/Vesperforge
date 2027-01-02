#!/usr/bin/env python3
"""Offline objective benchmark evaluator for the veryfast precision tier.

Evaluates paired greedy (temperature=0) outputs across four fixed suites:
RULER(64), MATH-500(100), HumanEval+(100), and session_bench(64).
All grading is deterministic, offline, and free of network access or eval().
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from tools import session_bench_eval
except ImportError:
    import session_bench_eval


DEFAULT_MANIFEST = Path(__file__).with_name("veryfast_bench_manifest.json")
DATA_DIR_ENV = "VESPERFORGE_VERYFAST_DATA_DIR"

SUITE_ORDER = ("ruler", "math500", "humaneval_plus", "session_bench")
SUITE_REQUIRED_COUNTS = {
    "ruler": 64,
    "math500": 100,
    "humaneval_plus": 100,
    "session_bench": 64,
}
TOTAL_REQUIRED_QUESTIONS = sum(SUITE_REQUIRED_COUNTS.values())

SUITE_RECOVERY_MIN = 0.95
COMPOSITE_RECOVERY_MIN = 0.97
SPEED_GAIN_PCT_MIN = 20.0

HUMANEVAL_CPU_LIMIT_S = 5
HUMANEVAL_FSIZE_LIMIT_BYTES = 16 * 1024 * 1024
HUMANEVAL_MEM_LIMIT_BYTES = 1024 * 1024 * 1024
HUMANEVAL_WALL_TIMEOUT_S = 10.0

_FENCE_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"(?i)(?:final\s+answer|answer)\s*[:=]\s*(.+)$")
_LATEX_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname|mbox)\s*\{([^{}]*)\}")
_PUNCT_SPACE_RE = re.compile(r"[^a-z0-9]+")
_WS_RE = re.compile(r"\s+")

_SAFE_MATH_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
}
_SAFE_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}
_EVAL_TEST_BASES = (1.37, 2.71, 4.19)

_SANDBOX_RUNNER = r'''
import json
import os
import resource
import sys

def _apply_limit(kind, soft_target, hard_target):
    try:
        cur_soft, cur_hard = resource.getrlimit(kind)
    except (OSError, ValueError):
        return
    if cur_hard != resource.RLIM_INFINITY:
        soft_val = min(soft_target, cur_hard)
        hard_val = min(hard_target, cur_hard)
    else:
        soft_val = soft_target
        hard_val = hard_target
    if cur_soft != resource.RLIM_INFINITY:
        soft_val = min(soft_val, cur_soft)
    try:
        resource.setrlimit(kind, (soft_val, hard_val))
    except (OSError, ValueError):
        pass

def _install_audit_hook():
    blocked_exact = frozenset({
        "os.system",
        "os.popen",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.exec",
        "os.kill",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.rename",
        "os.chmod",
        "os.chown",
        "os.truncate",
        "os.ftruncate",
        "os.mkdir",
        "os.symlink",
        "os.link",
        "os.utime",
        "os.chflags",
        "os.lchmod",
        "os.lchown",
        "os.fchmod",
        "os.fchown",
        "subprocess.Popen",
        "shutil.rmtree",
        "shutil.copyfile",
        "shutil.move",
        "sys._getframe",
        "gc.get_objects",
        "gc.get_referrers",
    })
    blocked_prefixes = (
        "socket.",
        "ctypes.",
        "os.spawn",
        "os.exec",
        "os.posix_spawn",
        "_posixsubprocess.",
        "fcntl.",
    )
    write_flag_mask = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )

    def _hook(event, args):
        if event in blocked_exact or event.startswith(blocked_prefixes):
            raise PermissionError(f"blocked by sandbox: {event}")
        if event == "open":
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0
            if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
                raise PermissionError("file write blocked by sandbox")
            if isinstance(flags, int) and (flags & write_flag_mask):
                raise PermissionError("file write flags blocked by sandbox")

    sys.addaudithook(_hook)

def main():
    result_fd = int(sys.argv[1])
    raw_payload = sys.stdin.read()
    sys.stdin.close()
    sys.argv[:] = [""]
    payload = json.loads(raw_payload)
    nonce = str(payload["nonce"])
    result_stream = os.fdopen(result_fd, "w", encoding="utf-8")

    cpu_limit = int(payload["cpu_limit_s"])
    fsize_limit = int(payload["fsize_limit_bytes"])
    mem_limit = int(payload["mem_limit_bytes"])
    _apply_limit(resource.RLIMIT_CPU, cpu_limit, cpu_limit)
    _apply_limit(resource.RLIMIT_FSIZE, fsize_limit, fsize_limit)
    _apply_limit(resource.RLIMIT_CORE, 0, 0)
    if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
        _apply_limit(resource.RLIMIT_AS, mem_limit, mem_limit)
    elif sys.platform == "darwin" and hasattr(resource, "RLIMIT_DATA"):
        _apply_limit(resource.RLIMIT_DATA, mem_limit, mem_limit)

    import typing  # noqa: F401
    _install_audit_hook()

    outcome = {"passed": False, "error_kind": "unknown", "nonce": nonce}
    ns = {"__name__": "__sandbox__"}
    try:
        preamble = payload.get("preamble_code") or ""
        if preamble.strip():
            exec(compile(preamble, "<preamble>", "exec"), ns, ns)
        exec(compile(payload["code"], "<candidate>", "exec"), ns, ns)
        entry_point = payload["entry_point"]
        if entry_point not in ns or not callable(ns[entry_point]):
            outcome = {"passed": False, "error_kind": "missing_entry_point", "nonce": nonce}
        else:
            candidate = ns[entry_point]
            for test_key in ("test", "plus_test"):
                src = payload.get(test_key) or ""
                if not src.strip():
                    continue
                test_ns = dict(ns)
                exec(compile(src, f"<{test_key}>", "exec"), test_ns, test_ns)
                if "check" in test_ns and callable(test_ns["check"]):
                    test_ns["check"](candidate)
            outcome = {"passed": True, "error_kind": None, "nonce": nonce}
    except PermissionError:
        outcome = {"passed": False, "error_kind": "sandbox_blocked", "nonce": nonce}
    except AssertionError:
        outcome = {"passed": False, "error_kind": "assertion_failed", "nonce": nonce}
    except SyntaxError:
        outcome = {"passed": False, "error_kind": "syntax_error", "nonce": nonce}
    except BaseException as exc:
        outcome = {"passed": False, "error_kind": type(exc).__name__, "nonce": nonce}

    result_stream.write(json.dumps(outcome, sort_keys=True) + "\n")
    result_stream.flush()
    result_stream.close()

if __name__ == "__main__":
    main()
'''


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path.name}:{lineno}")
        rows.append(row)
    return rows


def _extract_response_text(row: Dict[str, Any]) -> str:
    for key in ("response", "text", "output", "completion"):
        if key in row and row[key] is not None:
            return str(row[key])
    return ""


def _item_prompt_payload(item: Dict[str, Any]) -> Any:
    if "prompt" in item:
        return item["prompt"]
    return {"prefix": item.get("prefix", ""), "question": item.get("question", "")}


def _item_target_payload(suite: str, item: Dict[str, Any]) -> Any:
    if suite == "ruler":
        if "targets" in item:
            return item["targets"]
        return item.get("ground_truth")
    if suite == "math500":
        if "answer" in item:
            return item["answer"]
        return item.get("ground_truth")
    if suite == "humaneval_plus":
        return {
            "entry_point": item.get("entry_point"),
            "test": item.get("test", ""),
            "plus_test": item.get("plus_test", ""),
        }
    if suite == "session_bench":
        return item.get("ground_truth")
    raise ValueError(f"Unknown suite: {suite}")


def item_prompt_sha256(item: Dict[str, Any]) -> str:
    return _canonical_sha256(_item_prompt_payload(item))


def item_target_sha256(suite: str, item: Dict[str, Any]) -> str:
    return _canonical_sha256(_item_target_payload(suite, item))


def resolve_data_dir(data_dir: Optional[Path]) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_val = os.environ.get(DATA_DIR_ENV)
    if env_val:
        return Path(env_val)
    raise ValueError(f"Offline data directory is required via --data-dir or {DATA_DIR_ENV}")


def lock_manifest(
    data_dir: Path,
    base_manifest_path: Path = DEFAULT_MANIFEST,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a locked manifest with exact per-suite and per-item SHA-256 digests."""
    base = json.loads(Path(base_manifest_path).read_text(encoding="utf-8"))
    locked = json.loads(json.dumps(base))
    suites = locked.get("suites")
    if not isinstance(suites, dict) or set(suites.keys()) != set(SUITE_ORDER):
        raise ValueError("Manifest must declare all four required suites")

    data_root = resolve_data_dir(data_dir)
    for suite_name in SUITE_ORDER:
        spec = suites[suite_name]
        expected_count = SUITE_REQUIRED_COUNTS[suite_name]
        if spec.get("expected_count") != expected_count:
            raise ValueError(f"Suite {suite_name} expected_count must be {expected_count}")
        suite_path = data_root / spec["filename"]
        if not suite_path.is_file():
            raise ValueError(f"Missing offline dataset file: {spec['filename']}")
        raw_bytes = suite_path.read_bytes()
        rows = _load_jsonl(suite_path)
        if len(rows) != expected_count:
            raise ValueError(f"Suite {suite_name} requires {expected_count} items, got {len(rows)}")
        seen_ids = set()
        entries = []
        for row in rows:
            qid = row.get("question_id")
            if not isinstance(qid, str) or not qid.strip():
                raise ValueError(f"Suite {suite_name} contains item without valid question_id")
            if qid in seen_ids:
                raise ValueError(f"Suite {suite_name} contains duplicate question_id: {qid}")
            seen_ids.add(qid)
            entries.append({
                "question_id": qid,
                "prompt_sha256": item_prompt_sha256(row),
                "target_sha256": item_target_sha256(suite_name, row),
            })
        spec["dataset_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        spec["items"] = entries

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(locked, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return locked


def load_and_verify_datasets(
    data_dir: Optional[Path],
    manifest_path: Path = DEFAULT_MANIFEST,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load all four offline datasets and fail closed on any SHA-256 or ID mismatch."""
    data_root = resolve_data_dir(data_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema_version")
    suites = manifest.get("suites")
    if not isinstance(suites, dict) or set(suites.keys()) != set(SUITE_ORDER):
        raise ValueError("Manifest must declare all four required suites")

    datasets: Dict[str, List[Dict[str, Any]]] = {}
    for suite_name in SUITE_ORDER:
        spec = suites[suite_name]
        expected_count = SUITE_REQUIRED_COUNTS[suite_name]
        if spec.get("expected_count") != expected_count:
            raise ValueError(f"Manifest suite {suite_name} expected_count must be {expected_count}")
        expected_dataset_sha = spec.get("dataset_sha256")
        manifest_items = spec.get("items")
        if (
            not isinstance(expected_dataset_sha, str)
            or len(expected_dataset_sha) != 64
            or not isinstance(manifest_items, list)
            or len(manifest_items) != expected_count
        ):
            raise ValueError(f"Manifest suite {suite_name} is not locked with {expected_count} item hashes")

        suite_path = data_root / spec["filename"]
        if not suite_path.is_file():
            raise ValueError(f"Missing offline dataset file for {suite_name}: {spec['filename']}")
        actual_dataset_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        if actual_dataset_sha != expected_dataset_sha:
            raise ValueError(f"Dataset SHA-256 mismatch for {suite_name}")

        rows = _load_jsonl(suite_path)
        if len(rows) != expected_count:
            raise ValueError(f"Suite {suite_name} expected {expected_count} rows, got {len(rows)}")

        expected_by_id: Dict[str, Dict[str, str]] = {}
        for entry in manifest_items:
            qid = entry.get("question_id")
            if not isinstance(qid, str) or qid in expected_by_id:
                raise ValueError(f"Invalid or duplicate question_id in manifest for {suite_name}")
            expected_by_id[qid] = entry

        seen_ids = set()
        for row in rows:
            qid = row.get("question_id")
            if not isinstance(qid, str) or qid in seen_ids:
                raise ValueError(f"Missing or duplicate question_id in {suite_name} dataset: {qid}")
            seen_ids.add(qid)
            if qid not in expected_by_id:
                raise ValueError(f"Unexpected question_id in {suite_name} dataset: {qid}")
            expected_entry = expected_by_id[qid]
            if item_prompt_sha256(row) != expected_entry.get("prompt_sha256"):
                raise ValueError(f"Prompt SHA-256 mismatch for {suite_name}:{qid}")
            if item_target_sha256(suite_name, row) != expected_entry.get("target_sha256"):
                raise ValueError(f"Target SHA-256 mismatch for {suite_name}:{qid}")

        if seen_ids != set(expected_by_id.keys()):
            raise ValueError(f"Question ID set mismatch in {suite_name}")
        datasets[suite_name] = rows

    return datasets, manifest


def _norm_ws_lower(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _norm_alnum_space(text: str) -> str:
    return _WS_RE.sub(" ", _PUNCT_SPACE_RE.sub(" ", text.lower())).strip()


def _ruler_single_match(pred_ws: str, pred_alnum: str, target: Any) -> bool:
    if isinstance(target, list):
        return any(_ruler_single_match(pred_ws, pred_alnum, alias) for alias in target)
    target_str = str(target)
    t_ws = _norm_ws_lower(target_str)
    if not t_ws:
        return False
    if t_ws in pred_ws:
        return True
    t_alnum = _norm_alnum_space(target_str)
    return bool(t_alnum) and t_alnum in pred_alnum


def grade_ruler_item(item: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Grade one RULER item with closed-think enforcement and string_match_all."""
    info = session_bench_eval.inspect_thinking_and_loops(response)
    targets = item.get("targets")
    if targets is None:
        gt = item.get("ground_truth", {})
        targets = gt.get("targets") if isinstance(gt, dict) else gt
    if isinstance(targets, str):
        targets = [targets]
    if not isinstance(targets, list) or not targets:
        raise ValueError(f"RULER item {item.get('question_id')} requires non-empty targets")

    if not info["think_closed"]:
        return {
            "correct": False,
            "format_valid": False,
            "think_present": info["think_present"],
            "think_closed": False,
            "has_8gram_loop": info["has_8gram_loop"],
            "matched": 0,
            "total": len(targets),
        }

    final_text = info["final_text"]
    pred_ws = _norm_ws_lower(final_text)
    pred_alnum = _norm_alnum_space(final_text)
    matched = sum(1 for target in targets if _ruler_single_match(pred_ws, pred_alnum, target))
    return {
        "correct": matched == len(targets),
        "format_valid": bool(final_text),
        "think_present": info["think_present"],
        "think_closed": True,
        "has_8gram_loop": info["has_8gram_loop"],
        "matched": matched,
        "total": len(targets),
    }


def _extract_balanced_braces(text: str, open_idx: int) -> Tuple[Optional[str], int]:
    if open_idx >= len(text) or text[open_idx] != "{":
        return None, open_idx
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:idx], idx + 1
    return None, open_idx


def extract_math_answer(text: str) -> Tuple[Optional[str], bool]:
    """Extract the last balanced \\boxed{...} answer, falling back to Final Answer."""
    matches: List[str] = []
    pos = 0
    while pos < len(text):
        idx_boxed = text.find("\\boxed", pos)
        idx_fbox = text.find("\\fbox", pos)
        candidates = [i for i in (idx_boxed, idx_fbox) if i != -1]
        if not candidates:
            break
        start = min(candidates)
        cmd_len = 6 if start == idx_boxed else 5
        cursor = start + cmd_len
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor < len(text) and text[cursor] == "{":
            inner, end_pos = _extract_balanced_braces(text, cursor)
            if inner is not None:
                matches.append(inner.strip())
                pos = end_pos
                continue
        pos = start + cmd_len

    if matches:
        return matches[-1], True

    for line in reversed(text.splitlines()):
        m = _FINAL_ANSWER_RE.search(line.strip())
        if m:
            ans = m.group(1).strip().rstrip(".")
            if ans:
                return ans, False
    return None, False


def _replace_latex_frac(expr: str) -> str:
    out = expr
    while True:
        idx = out.find("\\frac")
        if idx == -1:
            break
        cursor = idx + 5
        while cursor < len(out) and out[cursor].isspace():
            cursor += 1
        if cursor < len(out) and out[cursor] == "{":
            num, next_pos = _extract_balanced_braces(out, cursor)
        elif cursor < len(out):
            num, next_pos = out[cursor], cursor + 1
        else:
            break
        if num is None:
            break
        while next_pos < len(out) and out[next_pos].isspace():
            next_pos += 1
        if next_pos < len(out) and out[next_pos] == "{":
            den, end_pos = _extract_balanced_braces(out, next_pos)
        elif next_pos < len(out):
            den, end_pos = out[next_pos], next_pos + 1
        else:
            break
        if den is None:
            break
        out = f"{out[:idx]}(({num})/({den})){out[end_pos:]}"
    return out


def _replace_latex_sqrt(expr: str) -> str:
    out = expr
    while True:
        idx = out.find("\\sqrt")
        if idx == -1:
            break
        cursor = idx + 5
        while cursor < len(out) and out[cursor].isspace():
            cursor += 1
        root_order = None
        if cursor < len(out) and out[cursor] == "[":
            close_b = out.find("]", cursor + 1)
            if close_b == -1:
                break
            root_order = out[cursor + 1:close_b].strip()
            cursor = close_b + 1
            while cursor < len(out) and out[cursor].isspace():
                cursor += 1
        if cursor < len(out) and out[cursor] == "{":
            inner, end_pos = _extract_balanced_braces(out, cursor)
        elif cursor < len(out):
            inner, end_pos = out[cursor], cursor + 1
        else:
            break
        if inner is None:
            break
        if root_order is not None:
            replacement = f"(({inner})**(1/({root_order})))"
        else:
            replacement = f"sqrt({inner})"
        out = f"{out[:idx]}{replacement}{out[end_pos:]}"
    return out


def _replace_latex_exponents(expr: str) -> str:
    out = expr
    while True:
        idx = out.find("^{")
        if idx == -1:
            break
        inner, end_pos = _extract_balanced_braces(out, idx + 1)
        if inner is None:
            break
        out = f"{out[:idx]}**({inner}){out[end_pos:]}"
    out = re.sub(r"\^([A-Za-z0-9])", r"**\1", out)
    return out


def normalize_latex_math(raw: str) -> str:
    text = raw.strip()
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    text = text.replace("\\quad", " ").replace("\\qquad", " ")
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    text = text.replace("\\pi", "pi").replace("\\infty", "inf")
    text = text.replace("\\%", "%").replace("\\$", "").replace("$", "")
    text = text.replace("\\ ", " ")
    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)
    text = re.sub(r"\^\s*\\circ\b", "", text)
    text = text.replace("\\circ", "")
    for _ in range(4):
        updated = _LATEX_WRAPPER_RE.sub(r"\1", text)
        if updated == text:
            break
        text = updated
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = _replace_latex_frac(text)
    text = _replace_latex_sqrt(text)
    text = _replace_latex_exponents(text)
    text = text.replace("{", "(").replace("}", ")")
    return _WS_RE.sub("", text)


def _insert_implicit_mul(expr: str) -> str:
    # Keep known function and constant names intact while inserting * in 2x, 2(x), (a)(b), 3pi.
    token_re = re.compile(r"(?:sqrt|abs|sin|cos|tan|log|exp|pi|inf|\d+(?:\.\d+)?|[A-Za-z]|\*\*|[()+\-*/,])")
    tokens = token_re.findall(expr)
    if "".join(tokens) != expr:
        return expr
    out: List[str] = []
    for tok in tokens:
        if out:
            prev = out[-1]
            prev_is_val = (
                prev == ")"
                or prev == "pi"
                or prev[0].isdigit()
                or (len(prev) == 1 and prev.isalpha())
            )
            curr_starts_val = (
                tok == "("
                or tok in _SAFE_MATH_FUNCS
                or tok == "pi"
                or (len(tok) == 1 and tok.isalpha())
            )
            if prev_is_val and curr_starts_val:
                out.append("*")
        out.append(tok)
    return "".join(out)


def _parse_exact_fraction(norm: str) -> Optional[Fraction]:
    text = norm.strip()
    if not text:
        return None
    is_pct = False
    if text.endswith("%"):
        is_pct = True
        text = text[:-1]
    if not text:
        return None
    try:
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text):
            val = Fraction(text)
            return val / 100 if is_pct else val
        if re.fullmatch(r"[+-]?\d+/[+-]?\d+", text):
            val = Fraction(text)
            return val / 100 if is_pct else val
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _parse_safe_math_ast(expr: str) -> Tuple[Optional[ast.AST], set]:
    if not expr or "__" in expr or len(expr) > 256:
        return None, set()
    prepared = _insert_implicit_mul(expr)
    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError:
        return None, set()

    free_vars = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                return None, set()
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return None, set()
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return None, set()
        elif isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_FUNCS or node.id in _SAFE_MATH_CONSTS:
                continue
            if len(node.id) == 1 and node.id.isalpha():
                free_vars.add(node.id)
                continue
            return None, set()
        elif isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _SAFE_MATH_FUNCS
                or len(node.args) != 1
                or node.keywords
            ):
                return None, set()
        elif isinstance(node, (ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        else:
            return None, set()
    return tree, free_vars


def _eval_safe_ast_node(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_safe_ast_node(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[node.id]
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_safe_ast_node(node.operand, env)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_safe_ast_node(node.left, env)
        right = _eval_safe_ast_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100.0:
                raise ValueError("exponent out of bounds")
            return left ** right
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        arg = _eval_safe_ast_node(node.args[0], env)
        return float(_SAFE_MATH_FUNCS[node.func.id](arg))
    raise ValueError("unsupported AST node")


def _split_top_level_commas(inner: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(inner):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(inner[start:idx].strip())
            start = idx + 1
    parts.append(inner[start:].strip())
    return parts


def _is_set_literal(raw: str) -> Optional[List[str]]:
    s = raw.strip()
    if s.startswith("\\{") and s.endswith("\\}"):
        return _split_top_level_commas(s[2:-2])
    return None


def _is_bracketed_sequence(raw: str) -> Optional[Tuple[str, str, List[str]]]:
    s = raw.strip()
    if len(s) >= 3 and s[0] in "([" and s[-1] in ")]":
        depth = 0
        for idx, ch in enumerate(s):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    return None
        if depth == 0:
            parts = _split_top_level_commas(s[1:-1])
            if len(parts) >= 2:
                return s[0], s[-1], parts
    return None


def math_answers_equivalent(pred_raw: str, gold_raw: str, *, _allow_eq_rhs: bool = True) -> bool:
    """Compare two mathematical answers using pure stdlib normalization and safe AST evaluation."""
    if not pred_raw or not gold_raw:
        return False

    pred_set = _is_set_literal(pred_raw)
    gold_set = _is_set_literal(gold_raw)
    if pred_set is not None and gold_set is not None:
        if len(pred_set) != len(gold_set):
            return False
        used = [False] * len(gold_set)
        for p_el in pred_set:
            matched = False
            for idx, g_el in enumerate(gold_set):
                if not used[idx] and math_answers_equivalent(p_el, g_el):
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                return False
        return True

    pred_seq = _is_bracketed_sequence(pred_raw)
    gold_seq = _is_bracketed_sequence(gold_raw)
    if pred_seq is not None and gold_seq is not None:
        p_open, p_close, p_parts = pred_seq
        g_open, g_close, g_parts = gold_seq
        if p_open != g_open or p_close != g_close or len(p_parts) != len(g_parts):
            return False
        return all(math_answers_equivalent(a, b) for a, b in zip(p_parts, g_parts))

    p_norm = normalize_latex_math(pred_raw)
    g_norm = normalize_latex_math(gold_raw)
    if p_norm == g_norm:
        return True

    p_frac = _parse_exact_fraction(p_norm)
    g_frac = _parse_exact_fraction(g_norm)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac

    p_ast, p_vars = _parse_safe_math_ast(p_norm)
    g_ast, g_vars = _parse_safe_math_ast(g_norm)
    if p_ast is not None and g_ast is not None and p_vars == g_vars:
        sorted_vars = sorted(p_vars)
        try:
            for pt_idx, base in enumerate(_EVAL_TEST_BASES):
                env = {var: base + 0.19 * v_idx + 0.07 * pt_idx for v_idx, var in enumerate(sorted_vars)}
                p_val = _eval_safe_ast_node(p_ast, env)
                g_val = _eval_safe_ast_node(g_ast, env)
                if not (math.isfinite(p_val) and math.isfinite(g_val)):
                    return False
                if not math.isclose(p_val, g_val, rel_tol=1e-6, abs_tol=1e-9):
                    return False
            return True
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return False

    if p_norm.lower() == g_norm.lower():
        return True

    if _allow_eq_rhs:
        if pred_raw.count("=") == 1 and "=" not in gold_raw:
            rhs = pred_raw.split("=", 1)[1].strip()
            if rhs and math_answers_equivalent(rhs, gold_raw, _allow_eq_rhs=False):
                return True
        if gold_raw.count("=") == 1 and "=" not in pred_raw:
            rhs = gold_raw.split("=", 1)[1].strip()
            if rhs and math_answers_equivalent(pred_raw, rhs, _allow_eq_rhs=False):
                return True
    return False


def grade_math500_item(item: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Grade one MATH-500 item with balanced \\boxed extraction and safe equivalence."""
    info = session_bench_eval.inspect_thinking_and_loops(response)
    gold = item.get("answer")
    if gold is None:
        gt = item.get("ground_truth", {})
        gold = gt.get("answer") if isinstance(gt, dict) else gt
    if gold is None:
        raise ValueError(f"MATH-500 item {item.get('question_id')} requires answer")

    if not info["think_closed"]:
        return {
            "correct": False,
            "format_valid": False,
            "strict_format": False,
            "extracted": None,
            "think_present": info["think_present"],
            "think_closed": False,
            "has_8gram_loop": info["has_8gram_loop"],
        }

    extracted, strict_format = extract_math_answer(info["final_text"])
    if extracted is None:
        return {
            "correct": False,
            "format_valid": False,
            "strict_format": False,
            "extracted": None,
            "think_present": info["think_present"],
            "think_closed": True,
            "has_8gram_loop": info["has_8gram_loop"],
        }

    correct = math_answers_equivalent(extracted, str(gold))
    return {
        "correct": correct,
        "format_valid": True,
        "strict_format": strict_format,
        "extracted": extracted,
        "think_present": info["think_present"],
        "think_closed": True,
        "has_8gram_loop": info["has_8gram_loop"],
    }


def extract_python_code(text: str) -> str:
    matches = _FENCE_PY_RE.findall(text)
    if matches:
        return matches[-1]
    return text


def run_humaneval_sandbox(
    code: str,
    entry_point: str,
    test: str,
    plus_test: str = "",
    *,
    preamble_code: str = "",
    cpu_limit_s: int = HUMANEVAL_CPU_LIMIT_S,
    wall_timeout_s: float = HUMANEVAL_WALL_TIMEOUT_S,
    fsize_limit_bytes: int = HUMANEVAL_FSIZE_LIMIT_BYTES,
    mem_limit_bytes: int = HUMANEVAL_MEM_LIMIT_BYTES,
) -> Dict[str, Any]:
    """Execute untrusted candidate Python code in an isolated child process group."""
    expected_nonce = secrets.token_hex(16)
    payload_bytes = json.dumps({
        "nonce": expected_nonce,
        "preamble_code": preamble_code,
        "code": code,
        "entry_point": entry_point,
        "test": test,
        "plus_test": plus_test,
        "cpu_limit_s": cpu_limit_s,
        "fsize_limit_bytes": fsize_limit_bytes,
        "mem_limit_bytes": mem_limit_bytes,
    }).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="vf_he_") as tmpdir:
        tmp_path = Path(tmpdir)
        runner_path = tmp_path / "runner.py"
        runner_path.write_text(_SANDBOX_RUNNER, encoding="utf-8")

        read_fd, write_fd = os.pipe()
        proc: Optional[subprocess.Popen] = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", str(runner_path), str(write_fd)],
                cwd=str(tmp_path),
                env={"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(write_fd,),
                start_new_session=True,
            )
            os.close(write_fd)
            write_fd = -1

            try:
                proc.communicate(input=payload_bytes, timeout=wall_timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return {"passed": False, "error_kind": "timeout"}

            chunks: List[bytes] = []
            while True:
                data = os.read(read_fd, 4096)
                if not data:
                    break
                chunks.append(data)
            raw = b"".join(chunks).decode("utf-8", errors="replace")
            lines = [line for line in raw.splitlines() if line.strip()]
            if len(lines) != 1:
                return {"passed": False, "error_kind": "runtime_terminated"}
            parsed = json.loads(lines[0])
            if not isinstance(parsed, dict) or parsed.get("nonce") != expected_nonce:
                return {"passed": False, "error_kind": "invalid_sandbox_result"}
            return {
                "passed": bool(parsed.get("passed")),
                "error_kind": parsed.get("error_kind"),
            }
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            return {"passed": False, "error_kind": type(exc).__name__}
        finally:
            if write_fd >= 0:
                os.close(write_fd)
            os.close(read_fd)


def _prepare_prompt_preamble(prompt: str) -> str:
    stripped = prompt.strip()
    if not stripped:
        return ""
    candidate_with_pass = f"{prompt.rstrip()}\n    pass\n"
    try:
        ast.parse(candidate_with_pass)
        return candidate_with_pass
    except SyntaxError:
        pass
    try:
        ast.parse(prompt)
        return prompt
    except SyntaxError:
        return ""


def grade_humaneval_plus_item(
    item: Dict[str, Any],
    response: str,
    *,
    cpu_limit_s: int = HUMANEVAL_CPU_LIMIT_S,
    wall_timeout_s: float = HUMANEVAL_WALL_TIMEOUT_S,
) -> Dict[str, Any]:
    """Grade one HumanEval+ item using AST validation and the isolated child sandbox."""
    info = session_bench_eval.inspect_thinking_and_loops(response)
    entry_point = item.get("entry_point")
    if not isinstance(entry_point, str) or not entry_point:
        raise ValueError(f"HumanEval+ item {item.get('question_id')} requires entry_point")

    if not info["think_closed"]:
        return {
            "correct": False,
            "format_valid": False,
            "syntax_valid": False,
            "error_kind": "unclosed_think",
            "think_present": info["think_present"],
            "think_closed": False,
            "has_8gram_loop": info["has_8gram_loop"],
        }

    extracted = extract_python_code(info["final_text"])
    prompt = str(item.get("prompt") or "")
    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", extracted, re.MULTILINE))
    if has_def:
        preamble_code = _prepare_prompt_preamble(prompt)
        full_code = extracted
    else:
        preamble_code = ""
        full_code = f"{prompt}\n{extracted}"

    try:
        ast.parse(full_code)
    except SyntaxError:
        return {
            "correct": False,
            "format_valid": False,
            "syntax_valid": False,
            "error_kind": "syntax_error",
            "think_present": info["think_present"],
            "think_closed": True,
            "has_8gram_loop": info["has_8gram_loop"],
        }

    sandbox_res = run_humaneval_sandbox(
        full_code,
        entry_point,
        str(item.get("test") or ""),
        str(item.get("plus_test") or ""),
        preamble_code=preamble_code,
        cpu_limit_s=cpu_limit_s,
        wall_timeout_s=wall_timeout_s,
    )
    return {
        "correct": bool(sandbox_res["passed"]),
        "format_valid": True,
        "syntax_valid": True,
        "error_kind": sandbox_res["error_kind"],
        "think_present": info["think_present"],
        "think_closed": True,
        "has_8gram_loop": info["has_8gram_loop"],
    }


def compute_objective_verdict(
    suite_scores: Dict[str, Dict[str, Any]],
    *,
    speed_gain_pct: Any,
    new_8gram_loops: Any,
    new_structured_errors: Any,
    new_tool_call_errors: Any,
    swapouts_delta: Any = 0,
) -> Dict[str, Any]:
    """Compute objective recovery rates, composite score, and pass/fail checks."""
    counts_ok = True
    baselines_ok = True
    floor_ok = True
    recoveries: Dict[str, Optional[float]] = {}
    suite_summary: Dict[str, Dict[str, Any]] = {}

    for suite_name in SUITE_ORDER:
        required_n = SUITE_REQUIRED_COUNTS[suite_name]
        row = suite_scores.get(suite_name)
        if not isinstance(row, dict):
            counts_ok = False
            baselines_ok = False
            floor_ok = False
            recoveries[suite_name] = None
            continue
        count = row.get("count")
        score_exact = row.get("score_exact")
        score_cand = row.get("score_cand")
        if type(count) is not int or count != required_n:
            counts_ok = False
        exact_valid = _finite_number(score_exact) and float(score_exact) > 0.0
        cand_valid = _finite_number(score_cand) and float(score_cand) >= 0.0
        if not exact_valid:
            baselines_ok = False
            floor_ok = False
            rec = None
        elif not cand_valid:
            floor_ok = False
            rec = None
        else:
            rec = float(score_cand) / float(score_exact)
            if rec < SUITE_RECOVERY_MIN:
                floor_ok = False
        recoveries[suite_name] = rec
        suite_summary[suite_name] = {
            "count": count,
            "score_exact": float(score_exact) if _finite_number(score_exact) else None,
            "score_cand": float(score_cand) if _finite_number(score_cand) else None,
            "exact_baseline_valid": exact_valid,
            "recovery_rate": round(rec, 6) if rec is not None else None,
        }

    if all(recoveries[name] is not None for name in SUITE_ORDER):
        raw_vals = [float(recoveries[name]) for name in SUITE_ORDER]
        raw_composite = sum(raw_vals) / len(SUITE_ORDER)
        clipped_composite = sum(min(v, 1.0) for v in raw_vals) / len(SUITE_ORDER)
        composite_ok = clipped_composite >= COMPOSITE_RECOVERY_MIN
    else:
        raw_composite = None
        clipped_composite = None
        composite_ok = False

    speed_ok = _finite_number(speed_gain_pct) and float(speed_gain_pct) >= SPEED_GAIN_PCT_MIN
    swap_ok = type(swapouts_delta) is int and swapouts_delta == 0
    loops_ok = type(new_8gram_loops) is int and new_8gram_loops == 0
    struct_ok = type(new_structured_errors) is int and new_structured_errors == 0
    tool_ok = type(new_tool_call_errors) is int and new_tool_call_errors == 0

    checks = {
        "counts_valid": counts_ok,
        "exact_baselines_valid": baselines_ok,
        "suite_recovery_floor": floor_ok,
        "composite_recovery_pass": composite_ok,
        "speed_gain_pass": speed_ok,
        "swapouts_delta_zero": swap_ok,
        "zero_new_8gram_loops": loops_ok,
        "zero_new_structured_errors": struct_ok,
        "zero_new_tool_call_errors": tool_ok,
    }
    return {
        "suites": suite_summary,
        "composite_recovery": round(clipped_composite, 6) if clipped_composite is not None else None,
        "raw_composite_recovery": round(raw_composite, 6) if raw_composite is not None else None,
        "speed_gain_pct": float(speed_gain_pct) if _finite_number(speed_gain_pct) else None,
        "swapouts_delta": swapouts_delta,
        "new_8gram_loops": new_8gram_loops,
        "new_structured_errors": new_structured_errors,
        "new_tool_call_errors": new_tool_call_errors,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _pair_rows_by_id(
    suite_name: str,
    dataset: List[Dict[str, Any]],
    exact_rows: List[Dict[str, Any]],
    cand_rows: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    exact_map = {row["question_id"]: row for row in exact_rows if "question_id" in row}
    cand_map = {row["question_id"]: row for row in cand_rows if "question_id" in row}
    paired = []
    for item in dataset:
        qid = item["question_id"]
        if qid not in exact_map:
            raise ValueError(f"Missing exact output for {suite_name}:{qid}")
        if qid not in cand_map:
            raise ValueError(f"Missing candidate output for {suite_name}:{qid}")
        paired.append((item, exact_map[qid], cand_map[qid]))
    return paired


def evaluate_veryfast_pair(
    datasets: Dict[str, List[Dict[str, Any]]],
    exact_by_suite: Dict[str, List[Dict[str, Any]]],
    cand_by_suite: Dict[str, List[Dict[str, Any]]],
    *,
    speed_gain_pct: Any,
    swapouts_delta: int = 0,
    bootstrap_n: int = 500,
    seed: int = 42,
    cpu_limit_s: int = HUMANEVAL_CPU_LIMIT_S,
    wall_timeout_s: float = HUMANEVAL_WALL_TIMEOUT_S,
) -> Dict[str, Any]:
    """Grade all four suites and aggregate cross-suite zero-new-regression breakers."""
    suite_scores: Dict[str, Dict[str, Any]] = {}
    total_new_8gram_loops = 0
    total_new_structured_errors = 0
    total_new_tool_call_errors = 0
    telemetry_by_suite: Dict[str, Dict[str, Any]] = {}

    for suite_name in ("ruler", "math500", "humaneval_plus"):
        ds = datasets.get(suite_name) or []
        paired = _pair_rows_by_id(
            suite_name,
            ds,
            exact_by_suite.get(suite_name) or [],
            cand_by_suite.get(suite_name) or [],
        )
        exact_hits = 0
        cand_hits = 0
        new_loops = 0
        new_struct = 0
        for item, ex_row, ca_row in paired:
            ex_txt = _extract_response_text(ex_row)
            ca_txt = _extract_response_text(ca_row)
            ca_truncated = session_bench_eval.is_budget_truncated(ca_txt, ca_row)
            if suite_name == "ruler":
                ex_res = grade_ruler_item(item, ex_txt)
                ca_res = grade_ruler_item(item, ca_txt)
                struct_reg = ex_res["think_closed"] and not ca_res["think_closed"]
            elif suite_name == "math500":
                ex_res = grade_math500_item(item, ex_txt)
                ca_res = grade_math500_item(item, ca_txt)
                struct_reg = (
                    (ex_res["think_closed"] and not ca_res["think_closed"])
                    or (ex_res["format_valid"] and not ca_res["format_valid"])
                )
            else:
                ex_res = grade_humaneval_plus_item(
                    item, ex_txt, cpu_limit_s=cpu_limit_s, wall_timeout_s=wall_timeout_s
                )
                ca_res = grade_humaneval_plus_item(
                    item, ca_txt, cpu_limit_s=cpu_limit_s, wall_timeout_s=wall_timeout_s
                )
                struct_reg = (
                    (ex_res["think_closed"] and not ca_res["think_closed"])
                    or (ex_res["syntax_valid"] and not ca_res["syntax_valid"])
                )
            exact_hits += int(ex_res["correct"])
            cand_hits += int(ca_res["correct"])
            if not ex_res["has_8gram_loop"] and ca_res["has_8gram_loop"]:
                new_loops += 1
            if struct_reg and not ca_truncated:
                new_struct += 1

        n = len(paired)
        suite_scores[suite_name] = {
            "count": n,
            "score_exact": exact_hits / n if n else 0.0,
            "score_cand": cand_hits / n if n else 0.0,
        }
        telemetry_by_suite[suite_name] = {
            "new_8gram_loops": new_loops,
            "new_structured_errors": new_struct,
        }
        total_new_8gram_loops += new_loops
        total_new_structured_errors += new_struct

    sb_ds = datasets.get("session_bench") or []
    sb_ex = exact_by_suite.get("session_bench") or []
    sb_ca = cand_by_suite.get("session_bench") or []
    sb_report = session_bench_eval.evaluate_pair(
        sb_ds,
        sb_ex,
        sb_ca,
        bootstrap_n=bootstrap_n,
        seed=seed,
        profile="fast64",
        stage="confirm",
    )
    sb_overall = sb_report["overall"]
    sb_tel = sb_report["telemetry"]
    suite_scores["session_bench"] = {
        "count": sb_overall["n"],
        "score_exact": sb_overall["acc_exact"],
        "score_cand": sb_overall["acc_lossy"],
    }
    sb_loops = int(sb_tel["new_8gram_loops"])
    sb_struct = int(sb_tel["new_format_errors"])
    sb_tool = int(sb_tel["new_tool_call_errors"])
    telemetry_by_suite["session_bench"] = {
        "new_8gram_loops": sb_loops,
        "new_structured_errors": sb_struct,
        "new_tool_call_errors": sb_tool,
    }
    total_new_8gram_loops += sb_loops
    total_new_structured_errors += sb_struct
    total_new_tool_call_errors += sb_tool

    report = compute_objective_verdict(
        suite_scores,
        speed_gain_pct=speed_gain_pct,
        new_8gram_loops=total_new_8gram_loops,
        new_structured_errors=total_new_structured_errors,
        new_tool_call_errors=total_new_tool_call_errors,
        swapouts_delta=swapouts_delta,
    )
    report["schema_version"] = 1
    report["total_questions"] = sum(len(datasets.get(name) or []) for name in SUITE_ORDER)
    report["telemetry_by_suite"] = telemetry_by_suite
    return report


def build_probe_requests(
    datasets: Dict[str, List[Dict[str, Any]]],
    *,
    max_tokens: int = 1024,
    thinking: bool = False,
    batch_size: int = 4,
) -> List[Dict[str, Any]]:
    """Compile offline datasets into vesperforge-lossy-gate paired greedy probe lines."""
    probes: List[Dict[str, Any]] = []
    for suite_name in SUITE_ORDER:
        rows = datasets[suite_name]
        if suite_name == "session_bench":
            by_prefix: Dict[str, List[Dict[str, Any]]] = {}
            for row in rows:
                by_prefix.setdefault(str(row["prefix_id"]), []).append(row)
            for prefix_id, group in by_prefix.items():
                probes.append({
                    "op": "session_prefix",
                    "id": f"{suite_name}:{prefix_id}",
                    "prefix": str(group[0].get("prefix", "")),
                    "questions": [
                        {
                            "question_id": str(item["question_id"]),
                            "question": str(item.get("question") or item.get("prompt", "")),
                        }
                        for item in group
                    ],
                    "thinking": bool(thinking),
                    "max_tokens": int(max_tokens),
                })
        else:
            step = max(1, min(4, batch_size))
            for idx in range(0, len(rows), step):
                chunk = rows[idx:idx + step]
                probes.append({
                    "op": "session_batch",
                    "id": f"{suite_name}:batch-{idx // step}",
                    "items": [
                        {
                            "question_id": str(item["question_id"]),
                            "prompt": str(item.get("prompt", "")),
                        }
                        for item in chunk
                    ],
                    "thinking": bool(thinking),
                    "max_tokens": int(max_tokens),
                })
    return probes


def collect_paired_outputs(
    binary: Path,
    model: Path,
    plan: str,
    datasets: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    *,
    max_tokens: int = 1024,
    thinking: bool = False,
    extra_args: Sequence[str] = (),
) -> Dict[str, Tuple[Path, Path]]:
    """Run vesperforge-lossy-gate in one process (temperature=0) and write paired JSONL files."""
    probes = build_probe_requests(datasets, max_tokens=max_tokens, thinking=thinking)
    payload = "".join(json.dumps(probe) + "\n" for probe in probes)
    cmd = [str(binary), "--model", str(model), "--plan", str(plan), *extra_args]
    proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed with {proc.returncode}: {proc.stderr.strip()[-1000:]}")

    exact_by_suite: Dict[str, Dict[str, str]] = {name: {} for name in SUITE_ORDER}
    cand_by_suite: Dict[str, Dict[str, str]] = {name: {} for name in SUITE_ORDER}
    exact_trunc_by_suite: Dict[str, Dict[str, bool]] = {name: {} for name in SUITE_ORDER}
    cand_trunc_by_suite: Dict[str, Dict[str, bool]] = {name: {} for name in SUITE_ORDER}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "error" in rec:
            raise RuntimeError(f"probe error in {rec.get('id')}: {rec['error']}")
        rid = str(rec.get("id", ""))
        suite_name = rid.split(":", 1)[0]
        if suite_name not in exact_by_suite:
            raise RuntimeError(f"unexpected probe response id: {rid}")
        results = rec.get("results")
        if not isinstance(results, list):
            raise RuntimeError(f"probe response {rid} missing results list")
        for item in results:
            qid = item.get("question_id")
            if not isinstance(qid, str) or not qid:
                raise RuntimeError(f"probe response {rid} missing question_id")
            if qid in exact_by_suite[suite_name]:
                raise RuntimeError(f"duplicate probe response for {suite_name}:{qid}")
            if "exact_response" not in item or "candidate_response" not in item:
                raise RuntimeError(f"probe response {suite_name}:{qid} missing paired responses")
            exact_by_suite[suite_name][qid] = str(item["exact_response"])
            cand_by_suite[suite_name][qid] = str(item["candidate_response"])
            exact_trunc_by_suite[suite_name][qid] = bool(item.get("exact_truncated", False))
            cand_trunc_by_suite[suite_name][qid] = bool(item.get("candidate_truncated", False))

    for suite_name in SUITE_ORDER:
        expected_ids = [str(row["question_id"]) for row in datasets[suite_name]]
        expected_set = set(expected_ids)
        actual_set = set(exact_by_suite[suite_name].keys())
        if len(actual_set) != SUITE_REQUIRED_COUNTS[suite_name] or actual_set != expected_set:
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            raise RuntimeError(
                f"incomplete probe outputs for {suite_name}: got={len(actual_set)} "
                f"missing={len(missing)} extra={len(extra)}"
            )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Tuple[Path, Path]] = {}
    for suite_name in SUITE_ORDER:
        ex_path = out_root / f"{suite_name}_exact.jsonl"
        ca_path = out_root / f"{suite_name}_candidate.jsonl"
        ex_rows = [
            {
                "question_id": str(row["question_id"]),
                "response": exact_by_suite[suite_name][str(row["question_id"])],
                "truncated": exact_trunc_by_suite[suite_name][str(row["question_id"])],
            }
            for row in datasets[suite_name]
        ]
        ca_rows = [
            {
                "question_id": str(row["question_id"]),
                "response": cand_by_suite[suite_name][str(row["question_id"])],
                "truncated": cand_trunc_by_suite[suite_name][str(row["question_id"])],
            }
            for row in datasets[suite_name]
        ]
        ex_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ex_rows), encoding="utf-8")
        ca_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ca_rows), encoding="utf-8")
        written[suite_name] = (ex_path, ca_path)
    return written


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline objective evaluator for the veryfast precision tier.")
    sub = parser.add_subparsers(dest="command", required=True)

    lock_cmd = sub.add_parser("lock-manifest", help="Lock SHA-256 digests from an offline dataset directory.")
    lock_cmd.add_argument("--data-dir", type=Path)
    lock_cmd.add_argument("--base-manifest", type=Path, default=DEFAULT_MANIFEST)
    lock_cmd.add_argument("--out", type=Path, required=True)

    verify_cmd = sub.add_parser("verify-manifest", help="Verify offline datasets against a locked manifest.")
    verify_cmd.add_argument("--data-dir", type=Path)
    verify_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    collect_cmd = sub.add_parser("collect", help="Collect paired greedy outputs via vesperforge-lossy-gate.")
    collect_cmd.add_argument("--binary", type=Path, required=True)
    collect_cmd.add_argument("--model", type=Path, required=True)
    collect_cmd.add_argument("--plan", required=True)
    collect_cmd.add_argument("--data-dir", type=Path)
    collect_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    collect_cmd.add_argument("--out-dir", type=Path, required=True)
    collect_cmd.add_argument("--max-tokens", type=int, default=1024)
    collect_cmd.add_argument("--thinking", action="store_true")

    eval_cmd = sub.add_parser("evaluate", help="Grade paired offline outputs and emit an objective report.")
    eval_cmd.add_argument("--data-dir", type=Path)
    eval_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    eval_cmd.add_argument("--exact-dir", type=Path, required=True)
    eval_cmd.add_argument("--candidate-dir", type=Path, required=True)
    eval_cmd.add_argument("--speed-gain-pct", type=float, required=True)
    eval_cmd.add_argument("--swapouts-delta", type=int, default=0)
    eval_cmd.add_argument("--bootstrap", type=int, default=500)
    eval_cmd.add_argument("--seed", type=int, default=42)
    eval_cmd.add_argument("--out", type=Path)
    eval_cmd.add_argument("--fail-on-gate", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "lock-manifest":
            lock_manifest(args.data_dir, args.base_manifest, args.out)
            return 0
        if args.command == "verify-manifest":
            load_and_verify_datasets(args.data_dir, args.manifest)
            return 0
        if args.command == "collect":
            datasets, _ = load_and_verify_datasets(args.data_dir, args.manifest)
            collect_paired_outputs(
                args.binary,
                args.model,
                args.plan,
                datasets,
                args.out_dir,
                max_tokens=args.max_tokens,
                thinking=args.thinking,
            )
            return 0
        if args.command == "evaluate":
            datasets, _ = load_and_verify_datasets(args.data_dir, args.manifest)
            exact_by_suite = {
                name: _load_jsonl(args.exact_dir / f"{name}_exact.jsonl")
                for name in SUITE_ORDER
            }
            cand_by_suite = {
                name: _load_jsonl(args.candidate_dir / f"{name}_candidate.jsonl")
                for name in SUITE_ORDER
            }
            report = evaluate_veryfast_pair(
                datasets,
                exact_by_suite,
                cand_by_suite,
                speed_gain_pct=args.speed_gain_pct,
                swapouts_delta=args.swapouts_delta,
                bootstrap_n=args.bootstrap,
                seed=args.seed,
            )
            text = json.dumps(report, indent=2, sort_keys=True) + "\n"
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            if args.fail_on_gate and not report["pass"]:
                return 1
            return 0
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
