#!/usr/bin/env python3
"""Real-session paired benchmark deterministic grader & paired non-inferiority evaluator."""
import argparse
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


CATEGORIES = (
    "causal_turn",
    "bug_loc",
    "constraint_keep",
    "numeric_audit",
    "structured_synth",
)
FAST64_CATEGORY_PRIORITY = (
    "structured_synth",
    "causal_turn",
    "bug_loc",
    "numeric_audit",
    "constraint_keep",
)
DEPTH_BUCKETS = ("8K", "16K", "64K", "200K")
EVIDENCE_POSITIONS = ("early", "middle", "late")

DEFAULT_OVERALL_CI95_MIN = -0.015
DEFAULT_STRATUM_CI95_MIN = -0.030
DEFAULT_MCNEMAR_P_MIN = 0.05
DEFAULT_FORMAT_PRESERVATION_MIN = 1.0
FAST64_DELTA_ACC_MIN = -0.02
FAST20_STOP_NET_LOSS = 3

_THINK_TAG_RE = re.compile(r"<(/?)think>", re.IGNORECASE)
_LOOP_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\sA-Za-z0-9_]")
_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DSML_CALLS_OPEN_RE = re.compile(r"<[｜|]DSML[｜|]\s*calls\s*>")
_DSML_CALLS_CLOSE_RE = re.compile(r"</[｜|]DSML[｜|]\s*calls\s*>")
_DSML_INVOKE_OPEN_RE = re.compile(r"<[｜|]DSML[｜|]\s*invoke\b")
_DSML_INVOKE_RE = re.compile(
    r"<[｜|]DSML[｜|]\s*invoke\s+name=\"([^\"]+)\"\s*>(.*?)</[｜|]DSML[｜|]\s*invoke\s*>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r"<[｜|]DSML[｜|]\s*parameter\s+([^>]*)>(.*?)</[｜|]DSML[｜|]\s*parameter\s*>",
    re.DOTALL,
)
_DSML_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_LATEX_MATH_CMDS = frozenset({
    "frac", "dfrac", "tfrac", "sqrt", "cdot", "times", "left", "right",
    "text", "mathrm", "mathbf", "mathit", "mathbb", "mathcal", "operatorname", "mbox",
    "begin", "end", "aligned", "align", "cases", "pmatrix", "bmatrix", "vmatrix", "matrix",
    "quad", "qquad", "le", "ge", "leq", "geq", "neq", "approx", "equiv", "implies", "iff",
    "sum", "prod", "int", "lim", "log", "ln", "sin", "cos", "tan", "cot", "sec", "csc",
    "pi", "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "mu", "sigma", "phi", "omega",
    "infty", "pm", "mp", "div", "bmod", "pmod", "mod", "over", "binom", "choose", "boxed", "fbox",
    "displaystyle", "ldots", "cdots", "dots", "rightarrow", "leftarrow", "to", "mapsto",
    "in", "notin", "subset", "subseteq", "cup", "cap", "forall", "exists",
    "vec", "hat", "bar", "tilde", "overline", "underline", "circ", "deg",
})
_LATEX_MATH_INDICATORS = frozenset({"\\", "$", "^"})
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_UNIT_ALIASES = {
    "b": "bytes",
    "byte": "bytes",
    "bytes": "bytes",
    "kb": "kb",
    "kib": "kib",
    "mb": "mb",
    "mib": "mib",
    "gb": "gb",
    "gib": "gib",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "tok/s": "tok/s",
    "token/s": "tok/s",
    "tokens/s": "tok/s",
    "tok/sec": "tok/s",
    "line": "lines",
    "lines": "lines",
    "test": "tests",
    "tests": "tests",
    "token": "tokens",
    "tokens": "tokens",
    "%": "%",
    "pct": "%",
    "percent": "%",
    "ratio": "ratio",
    "x": "ratio",
    "count": "count",
    "counts": "count",
}


def inspect_thinking_and_loops(text: str) -> Dict[str, Any]:
    """Parse `<think>...</think>` blocks and detect 8-gram / periodic dead loops."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    tokens = _LOOP_TOKEN_RE.findall(text)
    has_loop = _detect_8gram_loop(tokens)

    tags = list(_THINK_TAG_RE.finditer(text))
    if not tags:
        return {
            "think_present": False,
            "think_closed": True,
            "final_text": text.strip(),
            "has_8gram_loop": has_loop,
        }

    open_depth = 0
    malformed = False
    outside_parts: List[str] = []
    last_pos = 0
    last_close_end = 0

    for m in tags:
        is_close = m.group(1) == "/"
        if not is_close:
            if open_depth == 0:
                outside_parts.append(text[last_pos:m.start()])
            open_depth += 1
        else:
            if open_depth == 0:
                malformed = True
                break
            open_depth -= 1
            if open_depth == 0:
                last_pos = m.end()
                last_close_end = m.end()

    if malformed or open_depth != 0:
        return {
            "think_present": True,
            "think_closed": False,
            "final_text": "",
            "has_8gram_loop": has_loop,
        }

    outside_parts.append(text[last_pos:])
    trailing = text[last_close_end:].strip()
    final_text = trailing if trailing else "".join(outside_parts).strip()
    return {
        "think_present": True,
        "think_closed": True,
        "final_text": final_text,
        "has_8gram_loop": has_loop,
    }


def _is_latex_math_gram(gram: Tuple[str, ...]) -> bool:
    """Return True when an 8-gram is dominated by LaTeX/math notation rather than prose."""
    if '"' in gram:
        return False
    has_indicator = any(tok in _LATEX_MATH_INDICATORS or tok in _LATEX_MATH_CMDS for tok in gram)
    if not has_indicator:
        return False
    prose_words = 0
    for idx, tok in enumerate(gram):
        if idx > 0 and gram[idx - 1] == "\\":
            continue
        if tok in _LATEX_MATH_CMDS:
            continue
        if _CJK_CHAR_RE.match(tok):
            prose_words += 1
        elif len(tok) >= 2 and tok.isalpha():
            prose_words += 1
    return prose_words < 3


def _detect_8gram_loop(tokens: List[str]) -> bool:
    """Detect consecutive periodic repeats (>=4x) or repeated 8-grams (>=6x in 256 tokens)."""
    n = len(tokens)
    if n < 24:
        return False

    # 1. Consecutive periodic repeats of length >= 8 tokens (or period 2..64 repeated >= 4x with total >= 24)
    for period in range(2, 65):
        if period * 4 > n:
            break
        run = 0
        for i in range(n - period):
            if tokens[i] == tokens[i + period]:
                run += 1
                if run >= period * 3 and (run + period) >= 32:
                    return True
            else:
                run = 0

    # 2. Sliding 256-token window: any prose 8-gram occurring >= 6 times (or LaTeX math 8-gram >= 12 times)
    if n >= 8:
        counts: Counter = Counter()
        window_grams: List[Tuple[str, ...]] = []
        for i in range(n - 7):
            gram = tuple(tokens[i:i + 8])
            window_grams.append(gram)
            counts[gram] += 1
            if len(window_grams) > 256:
                old = window_grams.pop(0)
                counts[old] -= 1
                if counts[old] == 0:
                    del counts[old]
            limit = 12 if _is_latex_math_gram(gram) else 6
            if counts[gram] >= limit:
                return True
    return False


def _has_unclosed_boxed(text: str) -> bool:
    pos = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if pos == -1:
        return False
    cursor = pos + (6 if text.startswith("\\boxed", pos) else 5)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != "{":
        return False
    depth = 0
    for idx in range(cursor, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return False
    return depth > 0


def is_budget_truncated(text: str, row: Optional[Dict[str, Any]] = None) -> bool:
    """Return True when an output was cut off by a max_tokens budget."""
    if isinstance(row, dict):
        finish_reason = row.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason.strip():
            return finish_reason.strip().lower() == "length"
        if isinstance(row.get("truncated"), bool):
            return row["truncated"]
        comp_toks = row.get("completion_tokens")
        max_toks = row.get("max_tokens")
        if (
            isinstance(comp_toks, int)
            and not isinstance(comp_toks, bool)
            and isinstance(max_toks, int)
            and not isinstance(max_toks, bool)
            and max_toks > 0
        ):
            return comp_toks >= max_toks
    if not isinstance(text, str) or not text:
        return False
    fence_count = text.count("```")
    if fence_count % 2 == 1:
        return True
    check_text = text[text.rfind("```") + 3:] if fence_count >= 2 else text
    if check_text.count("$$") % 2 == 1:
        return True
    if check_text.rfind("\\[") > check_text.rfind("\\]"):
        return True
    if check_text.rfind("\\(") > check_text.rfind("\\)"):
        return True
    if _has_unclosed_boxed(check_text):
        return True
    outside_fences = _FENCE_RE.sub("", text) if fence_count >= 2 else text
    open_depth = 0
    for m in _THINK_TAG_RE.finditer(outside_fences):
        if m.group(1) == "/":
            if open_depth > 0:
                open_depth -= 1
        else:
            open_depth += 1
    if open_depth > 0 and len(text) >= 1024:
        return True
    return False


def extract_dsml_tool_call(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Extract a DeepSeek native DSML tool call into {'tool': name, 'args': {...}}."""
    stripped = text.strip()
    if not stripped or "DSML" not in stripped:
        return None, False
    calls_open = _DSML_CALLS_OPEN_RE.search(stripped)
    if calls_open is not None:
        calls_close = _DSML_CALLS_CLOSE_RE.search(stripped, calls_open.end())
        if calls_close is None:
            return None, False
    if len(_DSML_INVOKE_OPEN_RE.findall(stripped)) != 1:
        return None, False
    invokes = list(_DSML_INVOKE_RE.finditer(stripped))
    if len(invokes) != 1:
        return None, False
    match = invokes[0]
    tool_name = match.group(1).strip()
    if not tool_name:
        return None, False
    body = match.group(2)
    if _DSML_PARAM_RE.sub("", body).strip() != "":
        return None, False
    args: Dict[str, Any] = {}
    for pm in _DSML_PARAM_RE.finditer(body):
        attrs = dict(_DSML_ATTR_RE.findall(pm.group(1)))
        param_name = attrs.get("name", "").strip()
        if not param_name:
            return None, False
        raw_val = pm.group(2)
        str_flag = attrs.get("string")
        if str_flag is not None:
            flag_norm = str_flag.strip().lower()
            if flag_norm == "false":
                try:
                    args[param_name] = json.loads(raw_val.strip())
                except ValueError:
                    return None, False
            elif flag_norm == "true":
                args[param_name] = raw_val
            else:
                return None, False
        else:
            val_s = raw_val.strip()
            if val_s and (val_s[0] in "{[\"-0123456789" or val_s in ("true", "false", "null")):
                try:
                    args[param_name] = json.loads(val_s)
                except ValueError:
                    args[param_name] = raw_val
            else:
                args[param_name] = raw_val
    strict = stripped.startswith("<") and stripped.endswith(">")
    return {"tool": tool_name, "args": args}, strict


def extract_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Extract a JSON object; returns (parsed_dict_or_None, strict_format)."""
    stripped = text.strip()
    if not stripped:
        return None, False
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, True
    except ValueError:
        pass

    for match in _FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, False
        except ValueError:
            continue

    # Balanced brace scan fallback (preferring last valid JSON dict in case prose precedes JSON)
    starts = [i for i, ch in enumerate(stripped) if ch == "{"]
    for start in reversed(starts):
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = stripped[start:idx + 1]
                    try:
                        obj = json.loads(snippet)
                        if isinstance(obj, dict):
                            return obj, False
                    except ValueError:
                        break
    return None, False


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _norm_component(value: str) -> str:
    cleaned = value.strip().replace("\\", "/")
    if "/" in cleaned:
        cleaned = Path(cleaned).name
    return cleaned.lower()


def _norm_unit(value: str) -> str:
    key = value.strip().lower()
    return _UNIT_ALIASES.get(key, key)


def _extract_python_code(text: str) -> str:
    for match in _FENCE_RE.finditer(text):
        snippet = match.group(1).strip()
        if snippet:
            return snippet
    return text.strip()


def _check_rule(rule: Dict[str, Any], final_text: str) -> bool:
    kind = rule["kind"]
    flags = 0
    for f in rule.get("flags", ""):
        if f == "i":
            flags |= re.IGNORECASE
        elif f == "m":
            flags |= re.MULTILINE
        elif f == "s":
            flags |= re.DOTALL

    if kind == "regex_present":
        return re.search(rule["pattern"], final_text, flags) is not None
    if kind == "regex_absent":
        return re.search(rule["pattern"], final_text, flags) is None
    if kind == "substr_present":
        target = final_text.lower() if rule.get("ignore_case") else final_text
        needle = rule["pattern"].lower() if rule.get("ignore_case") else rule["pattern"]
        return needle in target
    if kind == "substr_absent":
        target = final_text.lower() if rule.get("ignore_case") else final_text
        needle = rule["pattern"].lower() if rule.get("ignore_case") else rule["pattern"]
        return needle not in target
    if kind == "ast_valid_python":
        code = _extract_python_code(final_text)
        if not code:
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
    if kind == "ast_has_functions":
        code = _extract_python_code(final_text)
        if not code:
            return False
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        defs = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        return all(name in defs for name in rule.get("names", []))
    if kind == "json_valid":
        obj, _ = extract_json_object(final_text)
        return obj is not None
    if kind == "json_has_keys":
        obj, _ = extract_json_object(final_text)
        return obj is not None and all(k in obj for k in rule.get("keys", []))
    if kind == "line_count_range":
        lines = [ln for ln in final_text.splitlines() if ln.strip()]
        lo = rule.get("min_lines", 0)
        hi = rule.get("max_lines", 10**9)
        return lo <= len(lines) <= hi
    raise ValueError(f"Unsupported constraint_keep rule kind: {kind}")


def parse_and_validate_unified_diff(text: str) -> Optional[Dict[str, Any]]:
    """Parse and strictly validate unified diff hunk syntax and line counts."""
    candidate = text.strip()
    fenced = list(_FENCE_RE.finditer(candidate))
    if fenced:
        candidate = "\n".join(m.group(1).strip("\n") for m in fenced)

    lines = candidate.splitlines()
    old_file: Optional[str] = None
    new_file: Optional[str] = None
    hunks: List[Dict[str, Any]] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("--- "):
            old_file = line[4:].split("\t", 1)[0].strip()
            if old_file.startswith("a/"):
                old_file = old_file[2:]
            idx += 1
            continue
        if line.startswith("+++ "):
            new_file = line[4:].split("\t", 1)[0].strip()
            if new_file.startswith("b/"):
                new_file = new_file[2:]
            idx += 1
            continue
        m = _HUNK_RE.match(line)
        if m:
            old_len = int(m.group(2)) if m.group(2) is not None else 1
            new_len = int(m.group(4)) if m.group(4) is not None else 1
            idx += 1
            obs_old = 0
            obs_new = 0
            removed: List[str] = []
            added: List[str] = []
            while idx < len(lines):
                hl = lines[idx]
                if hl.startswith("@@ ") or hl.startswith("--- ") or hl.startswith("+++ ") or hl.startswith("diff --git "):
                    break
                if hl.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                if hl.startswith("-"):
                    obs_old += 1
                    removed.append(hl[1:])
                elif hl.startswith("+"):
                    obs_new += 1
                    added.append(hl[1:])
                elif hl.startswith(" ") or hl == "":
                    # Tolerate empty line only if still counting toward hunk length
                    if obs_old < old_len or obs_new < new_len:
                        obs_old += 1
                        obs_new += 1
                    else:
                        break
                else:
                    return None
                idx += 1
                if obs_old == old_len and obs_new == new_len:
                    break
            if obs_old != old_len or obs_new != new_len or (not removed and not added):
                return None
            hunks.append({"removed": removed, "added": added})
            continue
        idx += 1

    if not hunks:
        return None
    target_file = new_file or old_file
    if not target_file:
        return None
    return {
        "file": Path(target_file).name,
        "hunks": hunks,
        "removed": [ln for h in hunks for ln in h["removed"]],
        "added": [ln for h in hunks for ln in h["added"]],
    }


def grade_item(item: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    """Deterministically grade one session-bench prediction against its item specification."""
    category = item["category"]
    gt = item["ground_truth"]
    meta = inspect_thinking_and_loops(response_text)
    final_text = meta["final_text"]

    result: Dict[str, Any] = {
        "question_id": item["question_id"],
        "prefix_id": item["prefix_id"],
        "category": category,
        "depth_bucket": item["depth_bucket"],
        "evidence_pos": item["evidence_pos"],
        "think_present": meta["think_present"],
        "think_closed": meta["think_closed"],
        "has_8gram_loop": meta["has_8gram_loop"],
        "format_valid": False,
        "strict_format": False,
        "correct": False,
    }

    if not meta["think_closed"] or not final_text:
        return result

    if category == "causal_turn":
        obj, strict = extract_json_object(final_text)
        if obj is None or not _is_int(obj.get("culprit_step")) or not isinstance(obj.get("component"), str) or not obj["component"].strip():
            return result
        result["format_valid"] = True
        result["strict_format"] = strict
        valid_steps = gt.get("accepted_steps", [gt["culprit_step"]])
        valid_comps = {_norm_component(gt["component"])} | {
            _norm_component(alias) for alias in gt.get("component_aliases", [])
        }
        result["correct"] = (
            obj["culprit_step"] in valid_steps
            and _norm_component(obj["component"]) in valid_comps
        )
        return result

    if category == "bug_loc":
        obj, strict = extract_json_object(final_text)
        if (
            obj is None
            or not isinstance(obj.get("file"), str)
            or not obj["file"].strip()
            or not _is_int(obj.get("start_line"))
            or not _is_int(obj.get("end_line"))
        ):
            return result
        p_start = obj["start_line"]
        p_end = obj["end_line"]
        if p_start < 1 or p_end < p_start:
            return result
        result["format_valid"] = True
        result["strict_format"] = strict
        file_ok = Path(obj["file"].strip()).name.lower() == Path(gt["file"]).name.lower()
        g_start = int(gt["start_line"])
        g_end = int(gt["end_line"])
        inter = max(0, min(p_end, g_end) - max(p_start, g_start) + 1)
        union = (p_end - p_start + 1) + (g_end - g_start + 1) - inter
        iou = (inter / union) if union > 0 else 0.0
        center_dist = abs(0.5 * (p_start + p_end) - 0.5 * (g_start + g_end))
        result["iou"] = round(iou, 4)
        result["center_dist"] = round(center_dist, 2)
        result["correct"] = file_ok and (iou >= 0.5 or center_dist <= 8.0)
        return result

    if category == "constraint_keep":
        rules = gt.get("rules", [])
        if not rules:
            raise ValueError(f"Item {item['question_id']} has empty constraint_keep rules")
        rule_outcomes = [_check_rule(rule, final_text) for rule in rules]
        structural_indices = [
            i for i, r in enumerate(rules) if r["kind"] in ("ast_valid_python", "json_valid")
        ]
        format_ok = bool(final_text.strip()) and all(rule_outcomes[i] for i in structural_indices)
        met_count = sum(1 for ok in rule_outcomes if ok)
        result["format_valid"] = format_ok
        result["strict_format"] = format_ok
        result["rules_met"] = met_count
        result["rules_total"] = len(rules)
        result["met_ratio"] = met_count / len(rules)
        result["correct"] = met_count == len(rules)
        return result

    if category == "numeric_audit":
        obj, strict = extract_json_object(final_text)
        if obj is None or not _is_number(obj.get("value")) or not isinstance(obj.get("unit"), str) or not obj["unit"].strip():
            return result
        result["format_valid"] = True
        result["strict_format"] = strict
        pred_val = float(obj["value"])
        gt_val = float(gt["value"])
        unit_ok = _norm_unit(obj["unit"]) == _norm_unit(gt["unit"])
        rel_tol = float(gt.get("rel_tol", 0.005))
        abs_tol = float(gt.get("abs_tol", 1e-9))
        if abs(gt_val) <= 1e-12:
            val_ok = abs(pred_val - gt_val) <= abs_tol
        else:
            val_ok = (abs(pred_val - gt_val) / abs(gt_val)) <= rel_tol
        result["correct"] = unit_ok and val_ok
        return result

    if category == "structured_synth":
        synth_kind = gt["synth_kind"]
        if synth_kind == "tool_call":
            obj, strict = extract_json_object(final_text)
            if obj is None:
                obj, strict = extract_dsml_tool_call(final_text)
            if obj is None or not isinstance(obj.get("tool"), str) or not obj["tool"].strip() or not isinstance(obj.get("args"), dict):
                return result
            result["format_valid"] = True
            result["strict_format"] = strict
            if obj["tool"].strip() != gt["tool"]:
                return result
            path_keys = set(gt.get("path_keys", []))
            cmd_keys = set(gt.get("cmd_keys", []))
            pred_args = obj["args"]
            for k, exp_v in gt.get("required_args", {}).items():
                if k not in pred_args:
                    return result
                got_v = pred_args[k]
                if k in path_keys:
                    if not isinstance(got_v, str) or Path(got_v.strip()).name != Path(str(exp_v)).name:
                        return result
                elif k in cmd_keys:
                    if not isinstance(got_v, str):
                        return result
                    got_norm = " ".join(got_v.split())
                    exp_norm = " ".join(str(exp_v).split())
                    if got_norm != exp_norm and exp_norm not in got_norm:
                        return result
                else:
                    if got_v != exp_v:
                        return result
            result["correct"] = True
            return result

        if synth_kind == "unified_diff":
            parsed = parse_and_validate_unified_diff(final_text)
            if parsed is None:
                return result
            result["format_valid"] = True
            result["strict_format"] = not final_text.strip().startswith("```")
            file_ok = parsed["file"].lower() == Path(gt["file"]).name.lower()
            exp_rem = [ln.strip() for ln in gt.get("expected_removed", []) if ln.strip()]
            exp_add = [ln.strip() for ln in gt.get("expected_added", []) if ln.strip()]
            got_rem = [ln.strip() for ln in parsed["removed"] if ln.strip()]
            got_add = [ln.strip() for ln in parsed["added"] if ln.strip()]
            result["correct"] = file_ok and (got_rem == exp_rem) and (got_add == exp_add)
            return result

        raise ValueError(f"Unsupported structured_synth kind: {synth_kind}")

    raise ValueError(f"Unsupported session-bench category: {category}")


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_cluster_bootstrap(
    records: List[Dict[str, Any]],
    bootstrap_n: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact/lossy accuracy, delta, and prefix-clustered one-sided 95% CI lower bound."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "clusters": 0,
            "acc_exact": 0.0,
            "acc_lossy": 0.0,
            "delta_acc": 0.0,
            "ci95_lower": 0.0,
        }

    acc_exact = sum(1 for r in records if r["exact_correct"]) / n
    acc_lossy = sum(1 for r in records if r["lossy_correct"]) / n
    delta_acc = acc_lossy - acc_exact

    clusters_map: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    for r in records:
        st = clusters_map[r["prefix_id"]]
        st[0] += 1
        st[1] += 1 if r["exact_correct"] else 0
        st[2] += 1 if r["lossy_correct"] else 0
    clusters = list(clusters_map.values())
    m = len(clusters)

    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(bootstrap_n):
        tot_n = 0
        tot_ex = 0
        tot_lo = 0
        for c_n, c_ex, c_lo in rng.choices(clusters, k=m):
            tot_n += c_n
            tot_ex += c_ex
            tot_lo += c_lo
        deltas.append((tot_lo - tot_ex) / tot_n)
    deltas.sort()
    ci95_lower = _quantile(deltas, 0.05)

    return {
        "n": n,
        "clusters": m,
        "acc_exact": round(acc_exact, 6),
        "acc_lossy": round(acc_lossy, 6),
        "delta_acc": round(delta_acc, 6),
        "ci95_lower": round(ci95_lower, 6),
    }


def mcnemar_one_sided_exact(b: int, c: int) -> Dict[str, Any]:
    """One-sided exact binomial test of H0: b <= c (no lossy degradation) vs H1: b > c."""
    n = b + c
    if n == 0:
        return {"b_exact_only": 0, "c_lossy_only": 0, "discordant_n": 0, "p_value": 1.0, "chi2_cc": 0.0}

    chi2_cc = (max(0, abs(b - c) - 1) ** 2) / n
    if n <= 1000:
        total = sum(math.comb(n, k) for k in range(b, n + 1))
        p_val = math.ldexp(total, -n)
    else:
        # Log-sum-exp exact binomial tail for large n
        log_2_n = n * math.log(2.0)
        log_terms = [
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log_2_n
            for k in range(b, n + 1)
        ]
        m_log = max(log_terms)
        p_val = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)

    p_val = min(1.0, max(0.0, p_val))
    return {
        "b_exact_only": b,
        "c_lossy_only": c,
        "discordant_n": n,
        "p_value": round(p_val, 8),
        "chi2_cc": round(chi2_cc, 6),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def load_dataset_or_manifest(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                return list(obj["items"])
        except ValueError:
            pass
    return load_jsonl(path)


def select_fast64_subset(
    items: Sequence[Dict[str, Any]],
    *,
    stage: str = "confirm",
) -> List[Dict[str, Any]]:
    """Deterministically select the 64-item (or 20-item fast-stop) blind_holdout subset."""
    if stage not in ("confirm", "fast20"):
        raise ValueError(f"Unsupported fast64 stage: {stage}")

    holdout = [it for it in items if it.get("split") == "blind_holdout"]
    by_depth: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        depth: defaultdict(list) for depth in DEPTH_BUCKETS
    }
    for it in holdout:
        depth = it.get("depth_bucket")
        prefix_id = it.get("prefix_id")
        if depth in by_depth and isinstance(prefix_id, str) and prefix_id:
            by_depth[depth][prefix_id].append(it)

    selected_prefixes_by_depth: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {}
    for depth in DEPTH_BUCKETS:
        prefix_map = by_depth[depth]
        prefix_ids = sorted(prefix_map.keys())
        if len(prefix_ids) < 4:
            raise ValueError(
                f"fast64 subset requires at least 4 blind_holdout prefixes in depth {depth}, got {len(prefix_ids)}"
            )
        chosen_for_depth: List[Tuple[str, List[Dict[str, Any]]]] = []
        for pid in prefix_ids[:4]:
            pool = sorted(prefix_map[pid], key=lambda row: str(row.get("question_id", "")))
            if len(pool) < 4:
                raise ValueError(
                    f"fast64 subset requires at least 4 questions in prefix {pid}, got {len(pool)}"
                )
            by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for row in pool:
                by_cat[str(row.get("category", ""))].append(row)
            picked: List[Dict[str, Any]] = []
            picked_ids = set()
            while len(picked) < 4:
                progressed = False
                for cat in FAST64_CATEGORY_PRIORITY:
                    bucket = by_cat.get(cat)
                    while bucket and bucket[0].get("question_id") in picked_ids:
                        bucket.pop(0)
                    if bucket:
                        row = bucket.pop(0)
                        picked.append(row)
                        picked_ids.add(row.get("question_id"))
                        progressed = True
                        if len(picked) == 4:
                            break
                if not progressed:
                    for row in pool:
                        if row.get("question_id") not in picked_ids:
                            picked.append(row)
                            picked_ids.add(row.get("question_id"))
                            if len(picked) == 4:
                                break
                    break
            if len(picked) != 4:
                raise ValueError(f"failed to select 4 items for prefix {pid}")
            chosen_for_depth.append((pid, picked))
        selected_prefixes_by_depth[depth] = chosen_for_depth

    selected: List[Dict[str, Any]] = []
    if stage == "confirm":
        for depth in DEPTH_BUCKETS:
            for _, rows in selected_prefixes_by_depth[depth]:
                selected.extend(rows)
        if len(selected) != 64:
            raise ValueError(f"fast64 confirm subset expected 64 items, got {len(selected)}")
    else:
        for depth in DEPTH_BUCKETS:
            selected.extend(selected_prefixes_by_depth[depth][0][1])
        selected.extend(selected_prefixes_by_depth["200K"][1][1])
        if len(selected) != 20:
            raise ValueError(f"fast64 fast20 subset expected 20 items, got {len(selected)}")
    return selected


def _extract_response_text(row: Dict[str, Any]) -> str:
    for key in ("response", "text", "output", "completion"):
        if key in row and row[key] is not None:
            return str(row[key])
    return ""


def evaluate_pair(
    dataset: List[Dict[str, Any]],
    exact_rows: List[Dict[str, Any]],
    candidate_rows: List[Dict[str, Any]],
    bootstrap_n: int = 5000,
    seed: int = 42,
    profile: str = "full",
    stage: str = "confirm",
) -> Dict[str, Any]:
    """Run full paired session-bench evaluation across overall, stratified slices, and gates."""
    if profile not in ("full", "fast64"):
        raise ValueError(f"Unsupported session-bench profile: {profile}")
    if stage not in ("confirm", "fast20"):
        raise ValueError(f"Unsupported session-bench stage: {stage}")
    exact_map = {r["question_id"]: r for r in exact_rows}
    cand_map = {r["question_id"]: r for r in candidate_rows}

    paired_records: List[Dict[str, Any]] = []
    missing_exact: List[str] = []
    missing_cand: List[str] = []

    for item in dataset:
        qid = item["question_id"]
        if qid not in exact_map:
            missing_exact.append(qid)
            continue
        if qid not in cand_map:
            missing_cand.append(qid)
            continue

        ex_text = _extract_response_text(exact_map[qid])
        lo_text = _extract_response_text(cand_map[qid])
        ex_grade = grade_item(item, ex_text)
        lo_grade = grade_item(item, lo_text)
        lo_truncated = is_budget_truncated(lo_text, cand_map[qid])
        is_tool_call = (
            item["category"] == "structured_synth"
            and item.get("ground_truth", {}).get("synth_kind") == "tool_call"
        )
        paired_records.append({
            "question_id": qid,
            "prefix_id": item["prefix_id"],
            "category": item["category"],
            "is_tool_call": is_tool_call,
            "depth_bucket": item["depth_bucket"],
            "evidence_pos": item["evidence_pos"],
            "exact_correct": ex_grade["correct"],
            "lossy_correct": lo_grade["correct"],
            "exact_format_valid": ex_grade["format_valid"],
            "lossy_format_valid": lo_grade["format_valid"],
            "lossy_budget_truncated": lo_truncated,
            "exact_think_present": ex_grade["think_present"],
            "exact_think_closed": ex_grade["think_closed"],
            "lossy_think_present": lo_grade["think_present"],
            "lossy_think_closed": lo_grade["think_closed"],
            "exact_loop": ex_grade["has_8gram_loop"],
            "lossy_loop": lo_grade["has_8gram_loop"],
            "exact_met_ratio": ex_grade.get("met_ratio"),
            "lossy_met_ratio": lo_grade.get("met_ratio"),
        })

    if missing_exact or missing_cand:
        raise ValueError(
            f"Incomplete paired results: missing_exact={len(missing_exact)}, missing_candidate={len(missing_cand)}"
        )

    overall = paired_cluster_bootstrap(paired_records, bootstrap_n=bootstrap_n, seed=seed)
    exact_baseline_valid = bool(overall["acc_exact"] > 0.0)
    overall["exact_baseline_valid"] = exact_baseline_valid
    overall["recovery_rate"] = (
        round(overall["acc_lossy"] / overall["acc_exact"], 6) if exact_baseline_valid else None
    )

    by_category: Dict[str, Any] = {}
    for cat in CATEGORIES:
        sub = [r for r in paired_records if r["category"] == cat]
        if sub:
            by_category[cat] = paired_cluster_bootstrap(sub, bootstrap_n=bootstrap_n, seed=seed + 11)

    by_depth: Dict[str, Any] = {}
    for depth in DEPTH_BUCKETS:
        sub = [r for r in paired_records if r["depth_bucket"] == depth]
        if sub:
            by_depth[depth] = paired_cluster_bootstrap(sub, bootstrap_n=bootstrap_n, seed=seed + 23)

    by_evidence_pos: Dict[str, Any] = {}
    for pos in EVIDENCE_POSITIONS:
        sub = [r for r in paired_records if r["evidence_pos"] == pos]
        if sub:
            by_evidence_pos[pos] = paired_cluster_bootstrap(sub, bootstrap_n=bootstrap_n, seed=seed + 37)

    by_cell: Dict[str, Any] = {}
    for depth in DEPTH_BUCKETS:
        for cat in CATEGORIES:
            sub = [r for r in paired_records if r["depth_bucket"] == depth and r["category"] == cat]
            if sub:
                by_cell[f"{depth}:{cat}"] = paired_cluster_bootstrap(sub, bootstrap_n=bootstrap_n, seed=seed + 53)

    b_count = sum(1 for r in paired_records if r["exact_correct"] and not r["lossy_correct"])
    c_count = sum(1 for r in paired_records if not r["exact_correct"] and r["lossy_correct"])
    mcnemar = mcnemar_one_sided_exact(b_count, c_count)

    ex_fmt_ok = [r for r in paired_records if r["exact_format_valid"]]
    fmt_pres = (
        sum(1 for r in ex_fmt_ok if r["lossy_format_valid"]) / len(ex_fmt_ok)
        if ex_fmt_ok
        else 1.0
    )

    n_total = len(paired_records)
    ex_think_n = sum(1 for r in paired_records if r["exact_think_present"])
    lo_think_n = sum(1 for r in paired_records if r["lossy_think_present"])
    new_format_errors = sum(
        1 for r in paired_records
        if r["exact_format_valid"] and not r["lossy_format_valid"] and not r["lossy_budget_truncated"]
    )
    new_tool_call_errors = sum(
        1 for r in paired_records if r["is_tool_call"] and r["exact_correct"] and not r["lossy_correct"]
    )
    new_8gram_loops = sum(
        1 for r in paired_records if not r["exact_loop"] and r["lossy_loop"]
    )
    telemetry = {
        "format_preservation_rate": round(fmt_pres, 6),
        "exact_format_valid_count": len(ex_fmt_ok),
        "new_format_errors": new_format_errors,
        "new_tool_call_errors": new_tool_call_errors,
        "new_8gram_loops": new_8gram_loops,
        "exact_think_closed_rate": round(
            (sum(1 for r in paired_records if r["exact_think_present"] and r["exact_think_closed"]) / ex_think_n)
            if ex_think_n else 1.0,
            6,
        ),
        "lossy_think_closed_rate": round(
            (sum(1 for r in paired_records if r["lossy_think_present"] and r["lossy_think_closed"]) / lo_think_n)
            if lo_think_n else 1.0,
            6,
        ),
        "exact_8gram_loop_rate": round(sum(1 for r in paired_records if r["exact_loop"]) / n_total, 6) if n_total else 0.0,
        "lossy_8gram_loop_rate": round(sum(1 for r in paired_records if r["lossy_loop"]) / n_total, 6) if n_total else 0.0,
    }

    ck_records = [r for r in paired_records if r["category"] == "constraint_keep"]
    if ck_records:
        telemetry["constraint_keep_mean_met_ratio_exact"] = round(
            sum(r["exact_met_ratio"] or 0.0 for r in ck_records) / len(ck_records), 6
        )
        telemetry["constraint_keep_mean_met_ratio_lossy"] = round(
            sum(r["lossy_met_ratio"] or 0.0 for r in ck_records) / len(ck_records), 6
        )

    fast_stop = False
    if profile == "fast64":
        if stage == "fast20":
            fast_stop = (
                new_format_errors > 0
                or new_tool_call_errors > 0
                or new_8gram_loops > 0
                or (b_count - c_count) >= FAST20_STOP_NET_LOSS
            )
            gate_checks = {
                "zero_new_format_errors": new_format_errors == 0,
                "zero_new_tool_call_errors": new_tool_call_errors == 0,
                "zero_new_8gram_loops": new_8gram_loops == 0,
                "net_loss_within_stop_limit": (b_count - c_count) < FAST20_STOP_NET_LOSS,
            }
            gate_pass = not fast_stop
        else:
            gate_checks = {
                "delta_acc_pass": overall["delta_acc"] >= FAST64_DELTA_ACC_MIN,
                "mcnemar_pass": mcnemar["p_value"] > DEFAULT_MCNEMAR_P_MIN,
                "zero_new_format_errors": new_format_errors == 0,
                "zero_new_tool_call_errors": new_tool_call_errors == 0,
                "zero_new_8gram_loops": new_8gram_loops == 0,
            }
            gate_pass = all(gate_checks.values())
    else:
        gate_checks = {
            "overall_ci95_pass": overall["ci95_lower"] >= DEFAULT_OVERALL_CI95_MIN,
            "category_ci95_pass": all(v["ci95_lower"] >= DEFAULT_STRATUM_CI95_MIN for v in by_category.values()),
            "depth_ci95_pass": all(v["ci95_lower"] >= DEFAULT_STRATUM_CI95_MIN for v in by_depth.values()),
            "mcnemar_pass": mcnemar["p_value"] > DEFAULT_MCNEMAR_P_MIN,
            "format_preservation_pass": telemetry["format_preservation_rate"] >= DEFAULT_FORMAT_PRESERVATION_MIN,
        }
        gate_pass = all(gate_checks.values())

    report = {
        "profile": profile,
        "stage": stage,
        "overall": overall,
        "by_category": by_category,
        "by_depth": by_depth,
        "by_evidence_pos": by_evidence_pos,
        "by_cell": by_cell,
        "mcnemar": mcnemar,
        "telemetry": telemetry,
        "gates": gate_checks,
        "gate_pass": gate_pass,
    }
    if profile == "fast64" and stage == "fast20":
        report["fast_stop"] = fast_stop
    return report


def _format_summary(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    mc = report["mcnemar"]
    tel = report["telemetry"]
    lines = [
        f"session-bench Paired Eval: N={ov['n']} (prefixes={ov['clusters']}) | "
        f"Acc_exact={ov['acc_exact']:.4f} Acc_lossy={ov['acc_lossy']:.4f} "
        f"Delta={ov['delta_acc']:+.4f} CI95_lower={ov['ci95_lower']:+.4f}",
        f"McNemar: b(exact_only)={mc['b_exact_only']} c(lossy_only)={mc['c_lossy_only']} "
        f"p={mc['p_value']:.6f} | Format_pres={tel['format_preservation_rate']:.4f} | "
        f"Loop_rate(ex/lo)={tel['exact_8gram_loop_rate']:.4f}/{tel['lossy_8gram_loop_rate']:.4f}",
        f"Gate: {'PASS' if report['gate_pass'] else 'FAIL'} {report['gates']}",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate session-bench exact vs candidate paired results.")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to session-bench dataset JSONL or manifest JSON.")
    parser.add_argument("--exact", type=Path, help="Path to exact_results.jsonl.")
    parser.add_argument("--candidate", type=Path, help="Path to candidate_results.jsonl.")
    parser.add_argument("--output", type=Path, help="Optional output JSON report path.")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap replicates (default: 5000).")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    parser.add_argument("--profile", choices=("full", "fast64"), default="full", help="Evaluation gate profile.")
    parser.add_argument("--stage", choices=("fast20", "confirm"), default="confirm", help="Subset stage for fast64.")
    parser.add_argument("--emit-subset", type=Path, help="Write the deterministic fast64/fast20 subset JSONL and exit.")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with code 1 if non-inferiority gate fails.")
    args = parser.parse_args(argv)

    dataset = load_dataset_or_manifest(args.dataset)
    if args.emit_subset is not None:
        subset = select_fast64_subset(dataset, stage=args.stage)
        args.emit_subset.parent.mkdir(parents=True, exist_ok=True)
        args.emit_subset.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset),
            encoding="utf-8",
        )
        return 0

    if args.exact is None or args.candidate is None:
        parser.error("--exact and --candidate are required unless --emit-subset is set")

    if args.profile == "fast64" and any("split" in row for row in dataset):
        expected_len = 20 if args.stage == "fast20" else 64
        has_non_holdout = any(row.get("split") != "blind_holdout" for row in dataset)
        if len(dataset) != expected_len or has_non_holdout:
            dataset = select_fast64_subset(dataset, stage=args.stage)

    exact_rows = load_jsonl(args.exact)
    cand_rows = load_jsonl(args.candidate)

    report = evaluate_pair(
        dataset,
        exact_rows,
        cand_rows,
        bootstrap_n=args.bootstrap,
        seed=args.seed,
        profile=args.profile,
        stage=args.stage,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(_format_summary(report))
    if report.get("fast_stop"):
        return 1
    if args.fail_on_gate and not report["gate_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
