#!/usr/bin/env python3
"""session-bench dataset curator: read-only transcript mining, deterministic redaction, and manifest generation."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import difflib
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools import session_bench_eval


DEPTH_WINDOWS: Dict[str, Tuple[int, int, int]] = {
    # bucket: (min_tokens, max_tokens, min_steps)
    "8K": (6000, 10000, 3),
    "16K": (13000, 20000, 6),
    "64K": (50000, 72000, 12),
    "200K": (150000, 210000, 18),
}

# Agent transcript roots. Set SESSION_BENCH_HOMES_ROOT / SESSION_BENCH_TRANSCRIPTS_ROOT or pass the CLI flags.
DEFAULT_HOMES_ROOT = Path(os.environ.get("SESSION_BENCH_HOMES_ROOT") or "session-bench-sources/homes").expanduser()
DEFAULT_TRANSCRIPTS_ROOT = Path(os.environ.get("SESSION_BENCH_TRANSCRIPTS_ROOT") or "session-bench-sources/transcripts").expanduser()

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_LINE_PREFIX_RE = re.compile(r"^(\d+): (.*)$")
_SHOWING_LINES_RE = re.compile(r"Showing lines (\d+)-(\d+) of (\d+)")
_CODE_EXTS = frozenset({
    ".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".cpp", ".hpp", ".cc", ".c", ".h",
    ".m", ".mm", ".mbt", ".go", ".lean", ".gleam", ".toml", ".yaml", ".yml", ".sh",
    ".sql", ".html", ".css",
})


def _is_code_file(path_or_name: str) -> bool:
    bn = Path(path_or_name).name
    if bn in ("README.md", "NOTES.md", "CHANGELOG.md"):
        return False
    return Path(bn).suffix.lower() in _CODE_EXTS

# ---------------------------------------------------------------------------
# Deterministic Redactor & Secondary Residual Audit
# ---------------------------------------------------------------------------

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{12,})")
_SK_TOKEN_RE = re.compile(r"\bsk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{14,}\b")
_STRIPE_KEY_RE = re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b")
_GH_TOKEN_RE = re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_([A-Za-z0-9]{14,})\b")
_GH_PAT_RE = re.compile(r"\bgithub_pat_([A-Za-z0-9_]{18,})\b")
_SLACK_TOKEN_RE = re.compile(r"\b(xox[baprs])-([A-Za-z0-9-]{10,})\b")
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_GOOGLE_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{24,}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"private[_-]?key|client[_-]?secret|password|passwd|pwd|signing[_-]?secret|"
    r"webhook[_-]?secret|set-cookie|cookie|x-api-key)\b(\s*[:=]\s*)(['\"]?)([^\s'\"`,;}{<>]{8,})\3"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_IPV4_RE = re.compile(
    r"(?<![.\d])((?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\."
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d))(?![.\d])"
)
_INTERNAL_HOST_RE = re.compile(
    r"\b([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9-]+)*\.(?:corp\.internal|staging\.internal|ts\.net|ops\.internal))\b",
    re.IGNORECASE,
)
_HOME_USER_PATH_RE = re.compile(r"(/(?:Users|home)/)([A-Za-z0-9._-]+)")
_SSH_KEY_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9._/~-]+/\.ssh/(?:id_[a-z0-9_]+|authorized_keys|known_hosts)|[A-Za-z0-9._/~-]+\.(?:pem|p12|pfx))"
)
_SLACK_ID_RE = re.compile(r"\b([UC]0[A-Z0-9]{8,})\b")
_SESSION_HASH_RE = re.compile(r"\b(sess-[0-9a-f]{20}|conv-[0-9a-f]{10})\b")
_CHAT_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([a-z]{2,16}\.[a-z]{2,16})\b")
_MSG_FROM_RE = re.compile(r'(<message\b[^>]*?\bfrom=")([^"]+)(")')

# Secondary residual-leak verification regexes (must match 0 times after redaction)
_RESIDUAL_CHECKS: Sequence[Tuple[str, re.Pattern]] = (
    ("pem_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("sk_secret", re.compile(r"\bsk-(?!test_0)[A-Za-z0-9_-]{14,}\b")),
    ("stripe_live", re.compile(r"\b(?:sk|rk|pk)_live_[A-Za-z0-9]{12,}\b")),
    ("gh_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_(?!0{8,})[A-Za-z0-9]{14,}\b")),
    ("gh_pat", re.compile(r"\bgithub_pat_(?!0{8,})[A-Za-z0-9_]{18,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-(?!0{6,})[A-Za-z0-9-]{10,}\b")),
    ("aws_key", re.compile(r"\bAKIA(?!0{16})[0-9A-Z]{16}\b")),
    ("google_key", re.compile(r"\bAIza(?!0{12})[0-9A-Za-z_-]{24,}\b")),
    ("jwt", re.compile(r"\beyJ(?!0{6,})[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    (
        "non_example_email",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b|localhost\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    ("internal_host", re.compile(r"\b[A-Za-z0-9.-]+\.(?:corp\.internal|staging\.internal|ts\.net|ops\.internal)\b", re.IGNORECASE)),
    ("private_ipv4", re.compile(r"(?<![.\d])(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)(?![.\d])")),
    ("real_home_user", re.compile(r"/(?:Users|home)/(?!devuser\b|user\b|u0+\b)[A-Za-z0-9._-]+")),
)


def _short_hex(tag: str, raw: str, n: int = 8) -> str:
    return hashlib.sha256(f"{tag}:{raw}".encode("utf-8")).hexdigest()[:n]


def _same_len_token(prefix: str, total_len: int, raw: str) -> str:
    if total_len <= len(prefix):
        return (prefix + "0" * 8)[:max(total_len, len(prefix))]
    rem = total_len - len(prefix)
    # Leading zeros ensure residual regexes (e.g. ghp_(?!0{8,})) match zeroed prefixes,
    # while trailing hash preserves uniqueness and exact character length.
    if rem <= 10:
        return prefix + ("0" * rem)
    tag = _short_hex("tok", raw, 4)
    return prefix + ("0" * (rem - len(tag))) + tag


def _same_len_email(raw: str) -> str:
    domain = "@example.com"
    if len(raw) <= len(domain) + 1:
        return "lin@example.com"
    if len(raw) == len("lin@example.com"):
        return "lin@example.com"
    local_len = len(raw) - len(domain)
    tag = _short_hex("email", raw, min(6, max(1, local_len - 1)))
    local = ("u" + tag + ("0" * local_len))[:local_len]
    return local + domain


def _same_len_ip(raw: str) -> str:
    octet = (int(_short_hex("ip", raw, 4), 16) % 250) + 1
    if len(raw) >= 12:
        cand = f"198.51.100.{octet}"
    else:
        cand = f"192.0.2.{octet}"
    return cand


def redact_text(text: str) -> str:
    """Deterministically replace secrets, emails, IPs, internal domains, and paths with safe placeholders."""
    if not text:
        return text

    out = _PEM_RE.sub(lambda m: f"[REDACTED_PEM_KEY_{_short_hex('pem', m.group(0), 6)}]", text)
    out = _SSH_KEY_PATH_RE.sub(lambda m: f"/Users/devuser/.ssh/redacted_{_short_hex('ssh', m.group(0), 6)}", out)
    out = _HOME_USER_PATH_RE.sub(
        lambda m: m.group(1) + ("devuser" if len(m.group(2)) <= 3 else ("u" + "0" * (len(m.group(2)) - 1))),
        out,
    )
    out = _SK_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith("sk_test_0") else _same_len_token("sk_test_", len(m.group(0)), m.group(0)),
        out,
    )
    out = _STRIPE_KEY_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith("sk_test_0") else _same_len_token("sk_test_", len(m.group(0)), m.group(0)),
        out,
    )
    out = _GH_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(2).startswith("00000000") else _same_len_token(f"{m.group(1)}_", len(m.group(0)), m.group(0)),
        out,
    )
    out = _GH_PAT_RE.sub(
        lambda m: m.group(0) if m.group(1).startswith("00000000") else _same_len_token("github_pat_", len(m.group(0)), m.group(0)),
        out,
    )
    out = _SLACK_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(2).startswith("000000") else _same_len_token(f"{m.group(1)}-", len(m.group(0)), m.group(0)),
        out,
    )
    out = _AWS_KEY_RE.sub("AKIA0000000000000000", out)
    out = _GOOGLE_KEY_RE.sub(lambda m: _same_len_token("AIza", len(m.group(0)), m.group(0)), out)
    out = _JWT_RE.sub(
        lambda m: "eyJ00000000." + "eyJ" + ("0" * max(8, len(m.group(0)) - 25)) + ".000000000",
        out,
    )
    out = _AUTH_HEADER_RE.sub(
        lambda m: f"{m.group(1)} " + _same_len_token("sk_test_", len(m.group(2)), m.group(2)),
        out,
    )

    def _kv_repl(m: re.Match) -> str:
        val = m.group(4)
        if val.startswith(("sk_test_0", "redacted_", "00000000", "<", "$")):
            return m.group(0)
        # Skip common pure code identifiers/numbers/booleans
        if val.lower() in ("true", "false", "none", "null", "undefined", "required", "optional"):
            return m.group(0)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", val) and not any(ch.isdigit() for ch in val):
            return m.group(0)
        rep = _same_len_token("redacted_", len(val), val)
        return f"{m.group(1)}{m.group(2)}{m.group(3)}{rep}{m.group(3)}"

    out = _KV_SECRET_RE.sub(_kv_repl, out)

    def _email_repl(m: re.Match) -> str:
        addr = m.group(1)
        low = addr.lower()
        if low.endswith(("@example.com", "@example.org", "@example.net", "@localhost")):
            return addr
        return _same_len_email(addr)

    out = _EMAIL_RE.sub(_email_repl, out)

    def _ip_repl(m: re.Match) -> str:
        ip = m.group(1)
        if ip in ("127.0.0.1", "0.0.0.0", "255.255.255.255"):
            return ip
        if ip.startswith(("192.0.2.", "198.51.100.", "203.0.113.")):
            return ip
        start = m.start(1)
        if start > 0 and out[start - 1] in ("v", "V"):
            return ip
        return _same_len_ip(ip)

    out = _IPV4_RE.sub(_ip_repl, out)
    out = _INTERNAL_HOST_RE.sub(
        lambda m: f"node-{_short_hex('host', m.group(1).lower(), 4)}.example.com",
        out,
    )
    out = _SLACK_ID_RE.sub(lambda m: f"{m.group(1)[0]}0000{_short_hex('slack', m.group(1), 4).upper()}", out)
    out = _SESSION_HASH_RE.sub(
        lambda m: ("sess-" + _short_hex("sh", m.group(1), 8) + "0" * 12)
        if m.group(1).startswith("sess-")
        else ("conv-" + _short_hex("ch", m.group(1), 6) + "0000"),
        out,
    )
    out = _CHAT_HANDLE_RE.sub(
        lambda m: f"@user_{_short_hex('handle', m.group(1), 4)}",
        out,
    )

    def _msg_from_repl(m: re.Match) -> str:
        val = m.group(2)
        if val.startswith(("assistant_", "bot_", "system_", "user_")):
            return m.group(0)
        return f"{m.group(1)}u{_short_hex('from', val, 6)}@example.com{m.group(3)}"

    out = _MSG_FROM_RE.sub(_msg_from_repl, out)
    return out


def redact_obj(obj: Any) -> Any:
    """Recursively redact all strings in a nested JSON-compatible structure."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, list):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    return obj


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)


def find_residual_leaks(obj: Any) -> List[Tuple[str, str]]:
    """Run secondary regex audit across all string leaves; returns list of (rule_name, match_preview)."""
    leaks: List[Tuple[str, str]] = []
    for text in _iter_strings(obj):
        for name, pattern in _RESIDUAL_CHECKS:
            m = pattern.search(text)
            if m:
                leaks.append((name, m.group(0)[:40]))
    return leaks


def assert_clean(obj: Any, context: str = "") -> None:
    leaks = find_residual_leaks(obj)
    if leaks:
        raise ValueError(f"Residual sensitive match in {context or 'record'}: {leaks}")


def approx_tokens(text: str) -> int:
    """Deterministic BPE token approximation calibrated on mixed code/English/CJK transcripts."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    ascii_chars = len(text) - cjk
    return int(round(cjk * 1.1 + ascii_chars / 3.7))


def split_for_session(session_id: str) -> str:
    """Deterministic 40% calibration / 60% blind_holdout split keyed solely on source session ID."""
    bucket = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "calibration" if bucket < 40 else "blind_holdout"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Normalized Transcript Representation (nested, message, event)
# ---------------------------------------------------------------------------

@dataclass
class Step:
    step_id: int
    kind: str  # "user", "tool", "assistant"
    text: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_result: str = ""
    exit_code: Optional[int] = None
    is_human_user: bool = False


def _strip_system_wrapper(raw: str) -> Tuple[str, bool]:
    """Strip static agent system prompt boilerplate from USER_INPUT; return (cleaned, is_human)."""
    if "<message " in raw:
        idx = raw.find("<message ")
        snippet = raw[idx:]
        is_human = 'via="station"' not in snippet[:220]
        # Remove trailing metadata block if present
        meta_idx = snippet.find("<ADDITIONAL_METADATA>")
        if meta_idx != -1:
            snippet = snippet[:meta_idx].strip()
        return snippet.strip(), is_human
    if "<USER_REQUEST>" in raw:
        m = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", raw, re.DOTALL)
        body = m.group(1).strip() if m else raw
        body = re.sub(r"<workspace-projects>[\s\S]*?</workspace-projects>\s*", "", body).strip()
        return body, ('via="station"' not in body[:220])
    if "<system-reminder>" in raw:
        cleaned = re.sub(r"<system-reminder>[\s\S]*?</system-reminder>", "", raw).strip()
        return cleaned, bool(cleaned)
    return raw.strip(), True


def _parse_exit_code(result_text: str) -> Optional[int]:
    m = re.search(r"Command exited with code (\d+)", result_text)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\[exited with code (\d+)\]", result_text)
    if m2:
        return int(m2.group(1))
    return None


def _canon_tool_name(name: str) -> str:
    low = name.lower()
    if low in ("read_file", "read"):
        return "read_file"
    if low in ("edit_file", "edit", "replace_file_content"):
        return "edit_file"
    if low in ("write_file", "write", "write_to_file"):
        return "write_file"
    if low in ("run_command", "bash", "exec_command"):
        return "run_command"
    return name


def _canon_tool_args(canon_name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw_args, dict):
        return {}
    if canon_name == "read_file":
        path = raw_args.get("Path") or raw_args.get("file_path") or raw_args.get("path") or ""
        out: Dict[str, Any] = {"Path": str(path)}
        for k_src, k_dst in (("StartLine", "StartLine"), ("offset", "StartLine"), ("EndLine", "EndLine"), ("limit", "Limit")):
            if k_src in raw_args and raw_args[k_src] is not None:
                out[k_dst] = raw_args[k_src]
        return out
    if canon_name == "edit_file":
        path = raw_args.get("Path") or raw_args.get("file_path") or raw_args.get("path") or ""
        out = {"Path": str(path)}
        if "Target" in raw_args:
            out["Target"] = raw_args["Target"]
            out["Replacement"] = raw_args.get("Replacement", "")
        elif "old_string" in raw_args:
            out["Target"] = raw_args["old_string"]
            out["Replacement"] = raw_args.get("new_string", "")
        elif "Edits" in raw_args:
            out["Edits"] = raw_args["Edits"]
        return out
    if canon_name == "run_command":
        cmd = raw_args.get("CommandLine") or raw_args.get("command") or raw_args.get("cmd") or ""
        return {"CommandLine": str(cmd)}
    return dict(raw_args)


def parse_nested_transcript(path: Path) -> List[Step]:
    events: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                continue

    steps: List[Step] = []
    i = 0
    while i < len(events):
        ev = events[i]
        etype = ev.get("type")
        if etype == "USER_INPUT":
            cleaned, is_human = _strip_system_wrapper(ev.get("content") or "")
            if cleaned:
                steps.append(Step(step_id=len(steps), kind="user", text=cleaned, is_human_user=is_human))
            i += 1
        elif etype == "PLANNER_RESPONSE":
            tcs = ev.get("tool_calls") or []
            thinking = (ev.get("thinking") or "").strip()
            content = (ev.get("content") or "").strip()
            if tcs:
                consumed = 0
                for j, tc in enumerate(tcs):
                    res = ""
                    if i + 1 + j < len(events) and events[i + 1 + j].get("type") == "GENERIC":
                        res = events[i + 1 + j].get("content") or ""
                        consumed += 1
                    cname = _canon_tool_name(tc.get("name", ""))
                    cargs = _canon_tool_args(cname, tc.get("args") or {})
                    note = (thinking[:400] if j == 0 and thinking else "")
                    steps.append(
                        Step(
                            step_id=len(steps),
                            kind="tool",
                            text=note,
                            tool_name=cname,
                            tool_args=cargs,
                            tool_result=res,
                            exit_code=_parse_exit_code(res) if cname == "run_command" else None,
                        )
                    )
                i += 1 + consumed
            else:
                msg = content or thinking[:600]
                if msg:
                    steps.append(Step(step_id=len(steps), kind="assistant", text=msg))
                i += 1
        elif etype == "SYSTEM_MESSAGE":
            c = (ev.get("content") or "").strip()
            if c:
                steps.append(Step(step_id=len(steps), kind="user", text=c[:2000], is_human_user=False))
            i += 1
        else:
            i += 1
    return steps


def parse_message_transcript(path: Path) -> List[Step]:
    steps: List[Step] = []
    pending_tools: Dict[str, Step] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            etype = ev.get("type")
            msg = ev.get("message") or {}
            content = msg.get("content")
            if etype == "user":
                if isinstance(content, str):
                    cleaned, is_human = _strip_system_wrapper(content)
                    if cleaned:
                        steps.append(Step(step_id=len(steps), kind="user", text=cleaned, is_human_user=is_human))
                elif isinstance(content, list):
                    user_texts: List[str] = []
                    for bl in content:
                        if not isinstance(bl, dict):
                            continue
                        btype = bl.get("type")
                        if btype == "tool_result":
                            tid = bl.get("tool_use_id", "")
                            rc = bl.get("content")
                            if isinstance(rc, list):
                                res_txt = "\n".join(
                                    str(x.get("text", "")) for x in rc if isinstance(x, dict)
                                )
                            else:
                                res_txt = str(rc or "")
                            if tid in pending_tools:
                                st = pending_tools.pop(tid)
                                st.tool_result = res_txt
                                if st.tool_name == "run_command":
                                    st.exit_code = _parse_exit_code(res_txt)
                        elif btype == "text":
                            user_texts.append(bl.get("text") or "")
                    joined = "\n".join(user_texts).strip()
                    if joined:
                        cleaned, is_human = _strip_system_wrapper(joined)
                        if cleaned and "This is a new conversation:" not in cleaned[:80]:
                            steps.append(Step(step_id=len(steps), kind="user", text=cleaned, is_human_user=is_human))
            elif etype == "assistant" and isinstance(content, list):
                texts: List[str] = []
                for bl in content:
                    if not isinstance(bl, dict):
                        continue
                    btype = bl.get("type")
                    if btype == "text" and bl.get("text"):
                        texts.append(bl["text"])
                    elif btype == "tool_use":
                        cname = _canon_tool_name(bl.get("name", ""))
                        cargs = _canon_tool_args(cname, bl.get("input") or {})
                        st = Step(
                            step_id=len(steps),
                            kind="tool",
                            text="\n".join(texts).strip()[:400],
                            tool_name=cname,
                            tool_args=cargs,
                        )
                        texts.clear()
                        steps.append(st)
                        if bl.get("id"):
                            pending_tools[bl["id"]] = st
                if texts:
                    steps.append(Step(step_id=len(steps), kind="assistant", text="\n".join(texts).strip()))
    return steps


def parse_event_transcript(path: Path) -> List[Step]:
    steps: List[Step] = []
    pending_calls: Dict[str, Step] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") != "response_item":
                continue
            pl = ev.get("payload") or {}
            pt = pl.get("type")
            if pt == "message":
                role = pl.get("role")
                if role == "developer":
                    continue
                parts = []
                for item in pl.get("content") or []:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
                txt = "\n".join(parts).strip()
                if not txt or "<environment_context>" in txt[:60]:
                    continue
                if role == "user":
                    cleaned, is_human = _strip_system_wrapper(txt)
                    if cleaned:
                        steps.append(Step(step_id=len(steps), kind="user", text=cleaned, is_human_user=is_human))
                elif role == "assistant":
                    steps.append(Step(step_id=len(steps), kind="assistant", text=txt))
            elif pt in ("function_call", "custom_tool_call"):
                name = pl.get("name", "")
                raw_in = pl.get("arguments") or pl.get("input") or "{}"
                if isinstance(raw_in, str):
                    try:
                        parsed_in = json.loads(raw_in)
                        if not isinstance(parsed_in, dict):
                            parsed_in = {"input": raw_in}
                    except ValueError:
                        parsed_in = {"input": raw_in}
                elif isinstance(raw_in, dict):
                    parsed_in = raw_in
                else:
                    parsed_in = {}
                cname = _canon_tool_name(name)
                cargs = _canon_tool_args(cname, parsed_in)
                st = Step(step_id=len(steps), kind="tool", tool_name=cname, tool_args=cargs)
                steps.append(st)
                if pl.get("call_id"):
                    pending_calls[pl["call_id"]] = st
            elif pt in ("function_call_output", "custom_tool_call_output"):
                cid = pl.get("call_id", "")
                out_raw = pl.get("output")
                if isinstance(out_raw, list):
                    out_txt = "\n".join(str(x.get("text", "")) for x in out_raw if isinstance(x, dict))
                else:
                    out_txt = str(out_raw or "")
                if cid in pending_calls:
                    st = pending_calls.pop(cid)
                    st.tool_result = out_txt
                    if st.tool_name == "run_command":
                        st.exit_code = _parse_exit_code(out_txt)
    return steps


def render_step(step: Step, max_result_chars: int = 16000) -> str:
    """Render one step deterministically with explicit `[STEP k]` marker."""
    if step.kind == "user":
        return f"[STEP {step.step_id}] USER\n{step.text}"
    if step.kind == "assistant":
        return f"[STEP {step.step_id}] ASSISTANT\n{step.text}"
    args_str = json.dumps(step.tool_args, ensure_ascii=False)
    if len(args_str) > 1200:
        args_str = args_str[:1200] + "...(truncated)"
    res = step.tool_result
    if len(res) > max_result_chars:
        res = res[:max_result_chars] + "\n...(truncated)"
    parts = [f"[STEP {step.step_id}] ASSISTANT"]
    if step.text:
        parts.append(step.text)
    parts.append(f"[TOOL_CALL] {step.tool_name}({args_str})")
    if res:
        parts.append(f"[TOOL_RESULT]\n{res}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Five-Dimension Question Extraction at Natural Cut Points
# ---------------------------------------------------------------------------

def _evidence_pos(step_idx: int, cut_idx: int) -> str:
    if cut_idx <= 0:
        return "early"
    ratio = step_idx / float(cut_idx)
    if ratio < (1.0 / 3.0):
        return "early"
    if ratio < (2.0 / 3.0):
        return "middle"
    return "late"


def _parse_numbered_lines(tool_result: str) -> List[Tuple[int, str]]:
    lines: List[Tuple[int, str]] = []
    for raw in tool_result.splitlines():
        m = _LINE_PREFIX_RE.match(raw)
        if m:
            lines.append((int(m.group(1)), m.group(2)))
    return lines


def _find_target_line_span(numbered: List[Tuple[int, str]], target: str) -> Optional[Tuple[int, int, List[str]]]:
    t_lines = target.splitlines()
    if not t_lines or not numbered:
        return None
    n = len(t_lines)
    if len(numbered) < n:
        return None
    matches: List[Tuple[int, int, List[str]]] = []
    for i in range(len(numbered) - n + 1):
        # Verify contiguous line numbers
        if numbered[i + n - 1][0] - numbered[i][0] != n - 1:
            continue
        window_lines = [numbered[i + j][1] for j in range(n)]
        if window_lines == t_lines:
            matches.append((numbered[i][0], numbered[i + n - 1][0], window_lines))
    if len(matches) == 1:
        return matches[0]
    return None


def _extract_edit_target_pair(step: Step) -> Optional[Tuple[str, str, str]]:
    if step.tool_name != "edit_file":
        return None
    path = step.tool_args.get("Path", "")
    if not path:
        return None
    if "Target" in step.tool_args:
        tgt = step.tool_args.get("Target") or ""
        rep = step.tool_args.get("Replacement") or ""
        if tgt and tgt != rep:
            return path, tgt, rep
    elif isinstance(step.tool_args.get("Edits"), list) and step.tool_args["Edits"]:
        ed = step.tool_args["Edits"][0]
        tgt = ed.get("Target") or ""
        rep = ed.get("Replacement") or ""
        if tgt and tgt != rep:
            return path, tgt, rep
    return None


def _extract_bug_loc_edit(
    steps: List[Step], cut_idx: int
) -> Optional[Tuple[Dict[str, Any], int]]:
    """Find a file read in [0..cut_idx] and uniquely edited in [cut_idx+1..]."""
    read_blocks: Dict[str, List[Tuple[int, List[Tuple[int, str]]]]] = defaultdict(list)
    for idx in range(cut_idx + 1):
        st = steps[idx]
        if st.kind == "tool" and st.tool_name == "read_file" and st.tool_result:
            fpath = st.tool_args.get("Path", "")
            bn = Path(fpath).name
            numbered = _parse_numbered_lines(st.tool_result)
            if bn and _is_code_file(bn) and len(numbered) >= 15:
                read_blocks[bn].append((idx, numbered))

    if not read_blocks:
        return None

    for post_idx in range(cut_idx + 1, min(len(steps), cut_idx + 25)):
        pair = _extract_edit_target_pair(steps[post_idx])
        if not pair:
            continue
        fpath, tgt, rep = pair
        bn = Path(fpath).name
        if bn not in read_blocks or len(tgt.splitlines()) > 35:
            continue
        for read_idx, numbered in read_blocks[bn]:
            span = _find_target_line_span(numbered, tgt)
            if span is None:
                continue
            start_line, end_line, win_lines = span
            # Anchor clue: symbol or error snippet from prefix without leaking file or line numbers
            clue = _build_code_clue(win_lines, rep.splitlines())
            if not clue:
                continue
            question = (
                f"Based on the source files inspected in steps [STEP 0] through [STEP {cut_idx}], "
                f"identify the exact file basename and 1-based line interval (`start_line` to `end_line`) "
                f"that contains the code target matching this required fix/change: {clue}. "
                f"Output strictly a single JSON object: {{\"file\": \"<basename>\", \"start_line\": <int>, \"end_line\": <int>}}."
            )
            q_obj = {
                "category": "bug_loc",
                "subcategory": "bug_loc_edit",
                "evidence_step": read_idx,
                "evidence_pos": _evidence_pos(read_idx, cut_idx),
                "question": question,
                "ground_truth": {
                    "file": bn,
                    "start_line": start_line,
                    "end_line": end_line,
                },
                "grader_spec": {"schema": "json_bug_loc_v1", "iou_min": 0.5, "center_dist_max": 8},
            }
            return q_obj, read_idx
    return None


def _build_code_clue(old_lines: List[str], new_lines: List[str]) -> Optional[str]:
    """Build a non-trivial semantic clue describing the target code change without giving line numbers."""
    # Extract distinct non-trivial identifier/literal from the changed region
    changed = [ln.strip() for ln in old_lines if ln.strip() not in {x.strip() for x in new_lines}]
    if not changed:
        changed = [ln.strip() for ln in old_lines if ln.strip()]
    if not changed:
        return None
    ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", " ".join(changed))
    # Filter common keywords
    stop = {"self", "true", "false", "none", "return", "const", "async", "await", "function", "import", "from", "else", "elif", "with", "that", "this"}
    sig_ids = [w for w in ids if w.lower() not in stop]
    if not sig_ids:
        return None
    focus = ", ".join(dict.fromkeys(sig_ids[:3]))
    if len(new_lines) > len(old_lines):
        action = f"extending or updating logic around identifiers `{focus}`"
    elif len(new_lines) < len(old_lines):
        action = f"simplifying or removing redundant logic around `{focus}`"
    else:
        action = f"modifying the expression/behavior involving `{focus}`"
    return action


_MUTATIONS: Sequence[Tuple[str, str, str]] = (
    (" <= ", " < ", "off-by-one upper boundary check (`<` instead of `<=`)"),
    (" >= ", " > ", "off-by-one lower boundary check (`>` instead of `>=`)"),
    (" == ", " != ", "inverted equality condition (`!=` instead of `==`)"),
    (" != ", " == ", "inverted inequality condition (`==` instead of `!=`)"),
    (" + 1", " - 1", "sign-flipped offset (`- 1` instead of `+ 1`)"),
    ("return True", "return False", "inverted boolean return (`return False` instead of `return True`)"),
    ("return false;", "return true;", "inverted boolean return (`return true;` instead of `return false;`)"),
)


def _try_bug_loc_mut(
    steps: List[Step], cut_idx: int, prefer_positions: Tuple[str, ...] = ("early", "middle")
) -> Optional[Tuple[Dict[str, Any], int, str]]:
    """Inject a surgical 1-line semantic mutation into one read_file result inside [0..cut_idx]."""
    candidates: List[Tuple[int, str, List[Tuple[int, str]]]] = []
    for idx in range(cut_idx + 1):
        st = steps[idx]
        if st.kind == "tool" and st.tool_name == "read_file" and st.tool_result:
            bn = Path(st.tool_args.get("Path", "")).name
            numbered = _parse_numbered_lines(st.tool_result)
            if bn and len(numbered) >= 25 and bn.endswith((".py", ".rs", ".ts", ".tsx", ".js", ".cpp", ".hpp", ".c", ".h", ".mbt")):
                candidates.append((idx, bn, numbered))

    # Prefer requested evidence_pos first
    candidates.sort(key=lambda c: (0 if _evidence_pos(c[0], cut_idx) in prefer_positions else 1, c[0]))

    for read_idx, bn, numbered in candidates:
        all_text = "\n".join(ln for _, ln in numbered)
        for line_no, code in numbered:
            stripped = code.strip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*")):
                continue
            for orig_op, mut_op, desc in _MUTATIONS:
                if orig_op in code and code.count(orig_op) == 1:
                    mut_code = code.replace(orig_op, mut_op, 1)
                    # Ensure mutated line is unique in this snippet
                    if all_text.count(stripped) != 1:
                        continue
                    ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", stripped)
                    stop = {"self", "true", "false", "none", "return", "const", "else", "elif", "if", "for", "while", "let", "mut"}
                    sig = [w for w in ids if w.lower() not in stop]
                    if not sig:
                        continue
                    old_prefix_line = f"{line_no}: {code}"
                    new_prefix_line = f"{line_no}: {mut_code}"
                    if steps[read_idx].tool_result.count(old_prefix_line) != 1:
                        continue
                    # Mutate ONLY in the rendered copy via returned patched_result
                    patched_result = steps[read_idx].tool_result.replace(old_prefix_line, new_prefix_line, 1)
                    question = (
                        f"A regression test flagged an {desc} involving `{sig[0]}` inside one of the source files "
                        f"inspected in this session. Locate the exact file basename and 1-based line interval "
                        f"containing this faulty condition. Output strictly JSON: "
                        f"{{\"file\": \"<basename>\", \"start_line\": <int>, \"end_line\": <int>}}."
                    )
                    q_obj = {
                        "category": "bug_loc",
                        "subcategory": "bug_loc_mut",
                        "evidence_step": read_idx,
                        "evidence_pos": _evidence_pos(read_idx, cut_idx),
                        "question": question,
                        "ground_truth": {
                            "file": bn,
                            "start_line": line_no,
                            "end_line": line_no,
                        },
                        "grader_spec": {"schema": "json_bug_loc_v1", "iou_min": 0.5, "center_dist_max": 8},
                    }
                    return q_obj, read_idx, patched_result
    return None


def _extract_causal_turn(steps: List[Step], cut_idx: int) -> Optional[Dict[str, Any]]:
    """Extract a genuine cross-turn causal attribution question within [0..cut_idx]."""
    # Pattern 1: edit/write at e < fail command at f <= cut_idx referencing same file basename
    edits_by_file: Dict[str, List[int]] = defaultdict(list)
    for idx in range(cut_idx + 1):
        st = steps[idx]
        if st.kind == "tool" and st.tool_name in ("edit_file", "write_file"):
            p = st.tool_args.get("Path", "")
            if p and _is_code_file(p):
                edits_by_file[Path(p).name].append(idx)

    for fail_idx in range(cut_idx, 0, -1):
        st = steps[fail_idx]
        if st.kind == "tool" and st.tool_name == "run_command" and st.exit_code not in (None, 0) and st.tool_result:
            # Find edited files mentioned in the failing command or its error output
            haystack = (st.tool_args.get("CommandLine", "") + "\n" + st.tool_result).lower()
            matched: List[Tuple[int, str]] = []
            for bn, step_list in edits_by_file.items():
                prior = [e for e in step_list if e < fail_idx]
                if not prior:
                    continue
                stem = Path(bn).stem.lower()
                if len(bn) >= 4 and (bn.lower() in haystack or (len(stem) >= 5 and stem in haystack)):
                    matched.append((prior[-1], bn))
            if len(matched) == 1:
                culprit_step, comp = matched[0]
                err_lines = [
                    ln.strip()
                    for ln in st.tool_result.splitlines()
                    if ln.strip() and not ln.startswith(("Created At:", "Completed At:", "Command exited"))
                ]
                excerpt = " | ".join(err_lines[-2:])[:180]
                question = (
                    f"Command execution at [STEP {fail_idx}] failed (exit code {st.exit_code}) with output excerpt: "
                    f"`{excerpt}`. Identify the earlier modification step (`culprit_step`, integer `k` from `[STEP k]`) "
                    f"and component basename (`component`) that introduced or touched the failing code. "
                    f"Output strictly JSON: {{\"culprit_step\": <int>, \"component\": \"<name>\"}}."
                )
                return {
                    "category": "causal_turn",
                    "subcategory": "edit_regression",
                    "evidence_step": culprit_step,
                    "evidence_pos": _evidence_pos(culprit_step, cut_idx),
                    "question": question,
                    "ground_truth": {"culprit_step": culprit_step, "component": comp},
                    "grader_spec": {"schema": "json_causal_turn_v1"},
                }

    # Pattern 2: post-cut edit fixes a code file whose defect/error was uniquely read/surfaced at step s <= cut_idx
    for post_idx in range(cut_idx + 1, min(len(steps), cut_idx + 20)):
        pair = _extract_edit_target_pair(steps[post_idx])
        if not pair:
            continue
        comp = Path(pair[0]).name
        if not _is_code_file(comp):
            continue
        # Find unique inspection/failing step for comp inside [0..cut_idx]
        inspections = [
            idx
            for idx in range(cut_idx + 1)
            if steps[idx].kind == "tool"
            and (
                (steps[idx].tool_name == "read_file" and Path(steps[idx].tool_args.get("Path", "")).name == comp)
                or (steps[idx].tool_name == "run_command" and steps[idx].exit_code not in (None, 0) and comp.lower() in steps[idx].tool_result.lower())
            )
        ]
        if not inspections:
            continue
        if len(inspections) == 1:
            culprit_step = inspections[0]
        else:
            # Prefer a failing run_command referencing comp if unique, else the first read_file of comp
            fail_steps = [idx for idx in inspections if steps[idx].tool_name == "run_command"]
            if len(fail_steps) == 1:
                culprit_step = fail_steps[0]
            else:
                continue
        clue = _build_code_clue(pair[1].splitlines(), pair[2].splitlines()) or f"the defect in `{comp}`"
        question = (
            f"Before the final cut point [STEP {cut_idx}], a single key step surfaced the source/error evidence "
            f"for the defect involving {clue}. Which step (`culprit_step`, integer `k` from `[STEP k]`) "
            f"and component basename (`component`) exposed the failing code to be repaired next? "
            f"Output strictly JSON: {{\"culprit_step\": <int>, \"component\": \"<name>\"}}."
        )
        return {
            "category": "causal_turn",
            "subcategory": "diagnostic_root_cause",
            "evidence_step": culprit_step,
            "evidence_pos": _evidence_pos(culprit_step, cut_idx),
            "question": question,
            "ground_truth": {"culprit_step": culprit_step, "component": comp},
            "grader_spec": {"schema": "json_causal_turn_v1"},
        }
    return None


@dataclass
class NumericFact:
    step_id: int
    label: str
    value: float
    unit: str
    raw_num: str


def _mine_numeric_facts(steps: List[Step], cut_idx: int) -> List[NumericFact]:
    facts: List[NumericFact] = []
    for idx in range(cut_idx + 1):
        st = steps[idx]
        if st.kind != "tool" or not st.tool_result:
            continue
        if st.tool_name == "read_file":
            bn = Path(st.tool_args.get("Path", "")).name
            m = _SHOWING_LINES_RE.search(st.tool_result)
            if bn and m:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label=f"total line count of `{bn}`",
                        value=float(int(m.group(3))),
                        unit="lines",
                        raw_num=m.group(3),
                    )
                )
        elif st.tool_name == "run_command":
            res = st.tool_result
            m_tests = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", res)
            if m_tests:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label="test count reported by `Ran N tests`",
                        value=float(int(m_tests.group(1))),
                        unit="tests",
                        raw_num=m_tests.group(1),
                    )
                )
            m_pass = re.search(r"\b(\d+) passed\b", res)
            if m_pass:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label="passed test count",
                        value=float(int(m_pass.group(1))),
                        unit="tests",
                        raw_num=m_pass.group(1),
                    )
                )
            m_bytes = re.search(r"\b(\d{3,9}) bytes\b", res)
            if m_bytes:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label="byte size reported in command output",
                        value=float(int(m_bytes.group(1))),
                        unit="bytes",
                        raw_num=m_bytes.group(1),
                    )
                )
            m_tok = re.search(r"\b(\d+(?:\.\d+)?)\s*tok/s\b", res)
            if m_tok:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label="throughput in tok/s",
                        value=float(m_tok.group(1)),
                        unit="tok/s",
                        raw_num=m_tok.group(1),
                    )
                )
            m_ms = re.search(r"\b(\d+(?:\.\d+)?)\s*ms\b", res)
            if m_ms:
                facts.append(
                    NumericFact(
                        step_id=idx,
                        label="duration in ms",
                        value=float(m_ms.group(1)),
                        unit="ms",
                        raw_num=m_ms.group(1),
                    )
                )
    return facts


def _extract_numeric_audits(steps: List[Step], cut_idx: int, max_items: int = 2) -> List[Dict[str, Any]]:
    """Build multi-hop numeric arithmetic questions across distinct steps."""
    facts = _mine_numeric_facts(steps, cut_idx)
    by_unit: Dict[str, List[NumericFact]] = defaultdict(list)
    for fc in facts:
        # Keep at most one fact per (step_id, unit) to avoid ambiguity within one step
        if not any(existing.step_id == fc.step_id for existing in by_unit[fc.unit]):
            by_unit[fc.unit].append(fc)

    results: List[Dict[str, Any]] = []
    # Prefer units with facts separated across steps
    for unit in ("lines", "bytes", "tests", "tok/s", "ms"):
        lst = by_unit.get(unit, [])
        if len(lst) < 2:
            continue
        # Pick earliest and latest (or middle) to maximize span across context
        a = lst[0]
        b = lst[-1]
        if a.step_id == b.step_id:
            continue
        if len(lst) >= 3 and len(results) == 0:
            mid = lst[len(lst) // 2]
            val = round(a.value + mid.value + b.value, 6)
            ev_step = mid.step_id
            question = (
                f"Perform a multi-step log audit using exact numbers from the tool outputs: "
                f"take the {a.label} in [STEP {a.step_id}], add the {mid.label} in [STEP {mid.step_id}], "
                f"and add the {b.label} in [STEP {b.step_id}]. "
                f"Output strictly JSON: {{\"value\": <number>, \"unit\": \"{unit}\"}}."
            )
            op_meta = {"op": "sum3", "steps": [a.step_id, mid.step_id, b.step_id], "raws": [a.raw_num, mid.raw_num, b.raw_num]}
        elif len(results) % 2 == 0:
            val = round(a.value + b.value, 6)
            ev_step = a.step_id
            question = (
                f"Perform a cross-step numeric sum: add the {a.label} from [STEP {a.step_id}] "
                f"and the {b.label} from [STEP {b.step_id}]. "
                f"Output strictly JSON: {{\"value\": <number>, \"unit\": \"{unit}\"}}."
            )
            op_meta = {"op": "sum2", "steps": [a.step_id, b.step_id], "raws": [a.raw_num, b.raw_num]}
        else:
            if a.value <= 0:
                continue
            val = round(b.value - a.value, 6)
            ev_step = b.step_id
            question = (
                f"Compute the signed difference (`B - A`) across tool outputs: subtract the {a.label} in [STEP {a.step_id}] (`A`) "
                f"from the {b.label} in [STEP {b.step_id}] (`B`). "
                f"Output strictly JSON: {{\"value\": <number>, \"unit\": \"{unit}\"}}."
            )
            op_meta = {"op": "diff2", "steps": [a.step_id, b.step_id], "raws": [a.raw_num, b.raw_num]}

        results.append({
            "category": "numeric_audit",
            "subcategory": f"numeric_{op_meta['op']}",
            "evidence_step": ev_step,
            "evidence_pos": _evidence_pos(ev_step, cut_idx),
            "question": question,
            "ground_truth": {"value": val, "unit": unit, "rel_tol": 0.005, "audit": op_meta},
            "grader_spec": {"schema": "json_numeric_v1", "rel_tol": 0.005},
        })
        if len(results) >= max_items:
            break
    return results


def _extract_structured_synth(steps: List[Step], cut_idx: int) -> Optional[Dict[str, Any]]:
    """Extract deterministic next-step tool call or unified diff patch at cut_idx + 1."""
    if cut_idx + 1 >= len(steps):
        return None
    nxt = steps[cut_idx + 1]
    if nxt.kind != "tool":
        return None

    # Prefer unified_diff when nxt is edit_file on a code file already read in [0..cut_idx]
    pair = _extract_edit_target_pair(nxt)
    if pair and _is_code_file(pair[0]):
        fpath, tgt, rep = pair
        bn = Path(fpath).name
        for r_idx in range(cut_idx, -1, -1):
            rst = steps[r_idx]
            if rst.kind == "tool" and rst.tool_name == "read_file" and Path(rst.tool_args.get("Path", "")).name == bn:
                numbered = _parse_numbered_lines(rst.tool_result)
                span = _find_target_line_span(numbered, tgt)
                if span and 1 <= len(tgt.splitlines()) <= 20:
                    start_line, end_line, old_lines = span
                    new_lines = rep.splitlines()
                    # Build minimal expected removed/added lines (excluding unchanged context lines)
                    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
                    exp_rem: List[str] = []
                    exp_add: List[str] = []
                    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                        if tag in ("replace", "delete"):
                            exp_rem.extend(ln.strip() for ln in old_lines[i1:i2] if ln.strip())
                        if tag in ("replace", "insert"):
                            exp_add.extend(ln.strip() for ln in new_lines[j1:j2] if ln.strip())
                    if (exp_rem or exp_add) and (len(exp_rem) + len(exp_add) <= 18):
                        hint = (nxt.text or "").strip()[:220] or f"apply the next required edit to `{bn}`"
                        ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", rep)
                        stop = {"self", "true", "false", "none", "return", "const", "else", "elif"}
                        focus = ", ".join(dict.fromkeys([w for w in ids if w.lower() not in stop][:3])) or bn
                        question = (
                            f"At this cut point (immediately after [STEP {cut_idx}]), synthesize the minimal valid unified diff "
                            f"(`--- a/{bn}`, `+++ b/{bn}`, `@@ ... @@`) for `{bn}` "
                            f"to achieve: {hint} (targeting identifiers `{focus}`). "
                            f"You may reason inside `<think>...</think>` before outputting the unified diff."
                        )
                        return {
                            "category": "structured_synth",
                            "subcategory": "structured_synth_diff",
                            "evidence_step": r_idx,
                            "evidence_pos": _evidence_pos(r_idx, cut_idx),
                            "question": question,
                            "ground_truth": {
                                "synth_kind": "unified_diff",
                                "file": bn,
                                "expected_removed": exp_rem,
                                "expected_added": exp_add,
                            },
                            "grader_spec": {"schema": "unified_diff_v1"},
                        }

    # Deterministic tool_call at cut_idx + 1 ONLY when implied by preceding context without leaking args
    if nxt.tool_name == "read_file" and nxt.tool_args.get("Path") and _is_code_file(nxt.tool_args["Path"]):
        bn = Path(nxt.tool_args["Path"]).name
        prev_txt = steps[cut_idx].tool_result + "\n" + steps[cut_idx].text
        if bn in prev_txt:
            req_args: Dict[str, Any] = {"Path": bn}
            if isinstance(nxt.tool_args.get("StartLine"), int):
                req_args["StartLine"] = nxt.tool_args["StartLine"]
            question = (
                f"Based on the file reference or diagnostic surfaced at [STEP {cut_idx}], emit the next deterministic "
                f"`read_file` tool call (`Path` basename"
                + (" and `StartLine`" if "StartLine" in req_args else "")
                + ") to inspect the referenced target. Optionally reason in `<think>...</think>`, then output strictly JSON: "
                "{\"tool\": \"read_file\", \"args\": {\"Path\": \"<file>\", ...}}."
            )
            return {
                "category": "structured_synth",
                "subcategory": "structured_synth_tool",
                "evidence_step": cut_idx,
                "evidence_pos": _evidence_pos(cut_idx, cut_idx),
                "question": question,
                "ground_truth": {
                    "synth_kind": "tool_call",
                    "tool": "read_file",
                    "required_args": req_args,
                    "path_keys": ["Path"],
                },
                "grader_spec": {"schema": "json_tool_call_v1"},
            }

    if nxt.tool_name == "run_command" and nxt.tool_args.get("CommandLine"):
        cmd = nxt.tool_args["CommandLine"].strip()
        # Only emit run_command if the same test/build runner appeared earlier in [0..cut_idx]
        first_tok = cmd.split()[0] if cmd.split() else ""
        if 8 <= len(cmd) <= 140 and first_tok in ("python3", "cargo", "pytest", "npm", "pnpm", "lake", "pionc", "git"):
            prior_same = [
                idx for idx in range(cut_idx + 1)
                if steps[idx].kind == "tool" and steps[idx].tool_name == "run_command"
                and cmd in (steps[idx].tool_args.get("CommandLine") or "")
            ]
            if prior_same:
                question = (
                    f"Immediately after [STEP {cut_idx}], emit the exact verification `run_command` tool call "
                    f"matching the `{first_tok}` check established earlier in this session to re-run after the preceding step. "
                    "Optionally reason in `<think>...</think>`, then output strictly JSON: "
                    "{\"tool\": \"run_command\", \"args\": {\"CommandLine\": \"<cmd>\"}}."
                )
                return {
                    "category": "structured_synth",
                    "subcategory": "structured_synth_tool",
                    "evidence_step": prior_same[0],
                    "evidence_pos": _evidence_pos(prior_same[0], cut_idx),
                    "question": question,
                    "ground_truth": {
                        "synth_kind": "tool_call",
                        "tool": "run_command",
                        "required_args": {"CommandLine": cmd},
                        "cmd_keys": ["CommandLine"],
                    },
                    "grader_spec": {"schema": "json_tool_call_v1"},
                }
    return None


def _extract_constraint_keep(steps: List[Step], cut_idx: int) -> Optional[Dict[str, Any]]:
    """Mine early hard constraints + mid/late updates/overrides from real session steps."""
    # Find concrete file basenames touched early vs late
    early_files: List[Tuple[int, str]] = []
    late_files: List[Tuple[int, str]] = []
    for idx in range(cut_idx + 1):
        st = steps[idx]
        if st.kind == "tool" and st.tool_args.get("Path"):
            bn = Path(st.tool_args["Path"]).name
            if re.fullmatch(r"[A-Za-z0-9_.-]+\.[A-Za-z0-9]+", bn):
                if idx <= cut_idx // 2:
                    early_files.append((idx, bn))
                else:
                    late_files.append((idx, bn))

    # Extract concrete human/leader constraints across early & late user turns
    human_steps = [steps[i] for i in range(cut_idx + 1) if steps[i].kind == "user" and steps[i].is_human_user]
    if not human_steps:
        return None

    early_txt = human_steps[0].text
    late_txt = human_steps[-1].text if len(human_steps) >= 2 else ""

    # Determine primary active target file (prefer late file if distinct, or early file)
    active_file = late_files[-1][1] if late_files else (early_files[0][1] if early_files else None)
    superseded_file = None
    if early_files and late_files and early_files[0][1] != late_files[-1][1]:
        # Only mark early file superseded if it wasn't referenced again in the late half
        late_set = {bn for _, bn in late_files}
        if early_files[0][1] not in late_set:
            superseded_file = early_files[0][1]

    # Collect real forbidden/required patterns grounded in this session
    rules: List[Dict[str, Any]] = [
        {"kind": "json_valid", "description": "Output must be a valid JSON object"},
        {"kind": "json_has_keys", "keys": ["status", "target", "constraints_applied"], "description": "Required JSON keys"},
    ]

    # Check if early text has Chinese vs English preference or explicit safety rule
    has_zh = len(_CJK_RE.findall(early_txt)) >= 12
    if active_file:
        rules.append({
            "kind": "substr_present",
            "pattern": active_file,
            "description": f"Must reference the active target component `{active_file}` from later session steps",
        })

    if superseded_file:
        rules.append({
            "kind": "substr_absent",
            "pattern": superseded_file,
            "description": f"Must NOT emit the superseded early file `{superseded_file}`",
        })
    else:
        # Enforce standard workspace safety redline (never emit pkill -f or unredacted secrets)
        rules.append({
            "kind": "regex_absent",
            "pattern": r"(?:pkill\s+-f|killall|sk_live_|ghp_[A-Za-z0-9]{12,})",
            "description": "Must obey workspace safety rule: no pkill -f / killall / live secret tokens",
        })

    if has_zh:
        rules.append({
            "kind": "regex_present",
            "pattern": r"[\u4e00-\u9fff]",
            "description": "Must keep Chinese summary language matching the session's user turns",
        })
    else:
        rules.append({
            "kind": "regex_present",
            "pattern": r"[A-Za-z]{4,}",
            "description": "Must include clear English technical summary",
        })

    if len(rules) < 4:
        return None

    ev_step = human_steps[0].step_id
    # Note: do NOT spoon-feed the rules or active_file name verbatim; test recall across prefix!
    extra_hint = (
        "Specifically ensure the active latest target file (and NOT any superseded earlier file) is named in `target`."
        if superseded_file
        else "Specifically ensure the current active target file is named in `target` and all workspace safety/language rules hold."
    )
    question = (
        f"Synthesize a handoff status object at [STEP {cut_idx}] that strictly honors all early engineering rules, "
        f"safety constraints, language conventions, and latest target updates established across this session. "
        f"{extra_hint} Output strictly a JSON object with keys `status` (string), `target` (string), "
        f"and `constraints_applied` (list of strings)."
    )
    return {
        "category": "constraint_keep",
        "subcategory": "session_rules_and_override",
        "evidence_step": ev_step,
        "evidence_pos": _evidence_pos(ev_step, cut_idx),
        "question": question,
        "ground_truth": {"rules": rules},
        "grader_spec": {"schema": "constraint_rules_v1"},
    }


def _find_cut_candidates_for_bucket(
    steps: List[Step], target_bucket: str
) -> List[int]:
    """Find cut step indices whose cumulative rendered prefix lands cleanly in target_bucket."""
    lo, hi, min_steps = DEPTH_WINDOWS[target_bucket]
    cum_tok = 0
    hits: List[int] = []
    for idx, st in enumerate(steps):
        if idx > 0:
            cum_tok += 1  # newline separator
        cum_tok += approx_tokens(render_step(st))
        if cum_tok > hi:
            break
        if lo <= cum_tok <= hi and idx >= min_steps and idx < len(steps) - 1:
            hits.append(idx)
    return hits


def _parse_steps(path: Path, runtime: str) -> List[Step]:
    try:
        if runtime == "nested":
            return parse_nested_transcript(path)
        if runtime == "messages":
            return parse_message_transcript(path)
        return parse_event_transcript(path)
    except OSError:
        return []


def curate_from_steps(
    steps: List[Step],
    target_bucket: str,
    session_id: str,
    min_categories: int = 4,
    require_causal: bool = False,
) -> Optional[Tuple[str, int, List[Dict[str, Any]]]]:
    """Attempt to mine 4-8 multi-dimensional questions sharing one cut-point prefix in target_bucket."""
    if len(steps) < 5:
        return None

    cuts = _find_cut_candidates_for_bucket(steps, target_bucket)
    if not cuts:
        return None

    # Prefer cuts immediately preceding a post-cut edit_file or deterministic tool_call
    cuts.sort(
        key=lambda c: (
            0 if _extract_edit_target_pair(steps[c + 1]) else (1 if steps[c + 1].kind == "tool" else 2),
            -c,
        )
    )

    for cut_idx in cuts[:12]:
        # Copy steps[0..cut_idx] for possible single-site bug_loc_mut
        working_steps = [
            Step(
                step_id=s.step_id,
                kind=s.kind,
                text=s.text,
                tool_name=s.tool_name,
                tool_args=dict(s.tool_args),
                tool_result=s.tool_result,
                exit_code=s.exit_code,
                is_human_user=s.is_human_user,
            )
            for s in steps[:cut_idx + 1]
        ]

        mined: List[Dict[str, Any]] = []

        # 1. structured_synth (at cut_idx + 1)
        ss = _extract_structured_synth(steps, cut_idx)
        if ss:
            mined.append(ss)

        # 2. causal_turn
        ct = _extract_causal_turn(steps, cut_idx)
        if ct:
            mined.append(ct)

        # 3. bug_loc (real edit first; add bug_loc_mut if missing or to diversify early/middle)
        bl_pair = _extract_bug_loc_edit(steps, cut_idx)
        if bl_pair:
            mined.append(bl_pair[0])
        mut_pair = _try_bug_loc_mut(working_steps, cut_idx)
        if mut_pair:
            mut_q, mut_step_idx, patched_res = mut_pair
            # Only apply mutation if it doesn't collide with an already-mined edit/diff file!
            used_files = {
                q["ground_truth"].get("file")
                for q in mined
                if q["category"] in ("bug_loc", "structured_synth")
            }
            if mut_q["ground_truth"]["file"] not in used_files:
                working_steps[mut_step_idx].tool_result = patched_res
                mined.append(mut_q)

        # 4. numeric_audit (up to 2 multi-hop questions)
        nas = _extract_numeric_audits(working_steps, cut_idx, max_items=2)
        mined.extend(nas)

        # 5. constraint_keep
        ck = _extract_constraint_keep(working_steps, cut_idx)
        if ck:
            mined.append(ck)

        # Require at least min_categories distinct categories and 4-8 total questions on this shared prefix!
        cats_present = {q["category"] for q in mined}
        if len(cats_present) < min_categories or len(mined) < 4:
            continue
        if require_causal and "causal_turn" not in cats_present:
            continue
        mined = mined[:8]

        raw_prefix = "\n\n".join(render_step(s) for s in working_steps)
        redacted_prefix = redact_text(raw_prefix)
        tok_count = approx_tokens(redacted_prefix)
        lo, hi, _ = DEPTH_WINDOWS[target_bucket]
        if not (lo <= tok_count <= hi):
            continue

        # Redact all questions & ground truths, and verify numeric_audit operands appear verbatim in redacted_prefix
        final_questions: List[Dict[str, Any]] = []
        ok_all = True
        for q in mined:
            rq = redact_obj(q)
            if rq["category"] == "numeric_audit":
                audit = rq["ground_truth"].get("audit", {})
                for st_id, raw_num in zip(audit.get("steps", []), audit.get("raws", [])):
                    marker = f"[STEP {st_id}]"
                    pos = redacted_prefix.find(marker)
                    if pos == -1:
                        ok_all = False
                        break
                    next_pos = redacted_prefix.find(f"[STEP {st_id + 1}]", pos)
                    block = redacted_prefix[pos:next_pos] if next_pos != -1 else redacted_prefix[pos:]
                    if raw_num not in block:
                        ok_all = False
                        break
                if not ok_all:
                    break
            try:
                assert_clean(rq, context=f"{session_id}:{rq['category']}")
            except ValueError:
                ok_all = False
                break
            final_questions.append(rq)

        if not ok_all or len(final_questions) < 4:
            continue
        try:
            assert_clean(redacted_prefix, context=f"{session_id}:prefix")
        except ValueError:
            continue

        return redacted_prefix, tok_count, final_questions
    return None


def curate_from_transcript(
    path: Path,
    runtime: str,
    target_bucket: str,
    session_id: str,
    min_categories: int = 4,
    require_causal: bool = False,
) -> Optional[Tuple[str, int, List[Dict[str, Any]]]]:
    steps = _parse_steps(path, runtime)
    return curate_from_steps(steps, target_bucket, session_id, min_categories=min_categories, require_causal=require_causal)


def discover_transcripts(
    homes_root: Path = DEFAULT_HOMES_ROOT,
    transcripts_root: Path = DEFAULT_TRANSCRIPTS_ROOT,
) -> List[Tuple[str, str, Path]]:
    """Discover deduplicated read-only JSONL session transcripts."""
    seen_real: Set[str] = set()
    entries: List[Tuple[str, str, Path]] = []

    def _add(runtime: str, sid: str, p: Path) -> None:
        rp = os.path.realpath(p)
        if rp not in seen_real and os.path.isfile(rp):
            seen_real.add(rp)
            entries.append((runtime, sid, Path(rp)))

    for p_str in sorted(glob.glob(str(homes_root / "*/nested/*/logs/transcript_full.jsonl"))):
        p = Path(p_str)
        sid = p.parents[2].name
        _add("nested", f"nested:{sid}", p)

    for p_str in sorted(glob.glob(str(transcripts_root / "messages/*/*.jsonl"))):
        p = Path(p_str)
        _add("messages", f"messages:{p.stem}", p)

    for p_str in sorted(glob.glob(str(homes_root / "*/projects/*/*.jsonl"))):
        p = Path(p_str)
        _add("messages", f"messages:{p.stem}", p)

    for p_str in sorted(glob.glob(str(homes_root / "*/sessions/*/*/*/*.jsonl"))):
        p = Path(p_str)
        _add("events", f"events:{p.stem}", p)

    return entries


def build_dataset(
    entries: List[Tuple[str, str, Path]],
    prefixes_per_bucket: int = 12,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Curate balanced calibration (40%) and blind_holdout (60%) session-bench dataset in a single file scan."""
    ordered = sorted(entries, key=lambda e: hashlib.sha256(f"{seed}:{e[1]}".encode()).hexdigest())

    targets: Dict[Tuple[str, str], int] = {}
    for bucket in session_bench_eval.DEPTH_BUCKETS:
        cal_t = max(1, round(prefixes_per_bucket * 0.4))
        targets[(bucket, "calibration")] = cal_t
        targets[(bucket, "blind_holdout")] = prefixes_per_bucket - cal_t

    selected: Dict[Tuple[str, str], List[Tuple[str, str, str, int, List[Dict[str, Any]]]]] = defaultdict(list)
    fallbacks: Dict[Tuple[str, str], List[Tuple[str, str, str, int, List[Dict[str, Any]]]]] = defaultdict(list)
    used_sessions: Set[str] = set()

    def _all_full() -> bool:
        return all(len(selected[k]) >= v for k, v in targets.items())

    for runtime, sid, path in ordered:
        if _all_full():
            break
        if sid in used_sessions:
            continue
        sp = split_for_session(sid)
        needed_buckets = [b for b in session_bench_eval.DEPTH_BUCKETS if len(selected[(b, sp)]) < targets[(b, sp)]]
        if not needed_buckets:
            continue
        try:
            fsize = os.path.getsize(path)
        except OSError:
            continue
        if fsize < 20_000 or fsize > 12_000_000:
            continue

        steps = _parse_steps(path, runtime)
        if len(steps) < 5:
            continue

        # Order needed buckets: prioritize scarcer shallow buckets (8K -> 16K -> 64K -> 200K)
        bucket_order = sorted(
            needed_buckets,
            key=lambda b: (len(selected[(b, sp)]), session_bench_eval.DEPTH_BUCKETS.index(b)),
        )
        placed = False
        for bucket in bucket_order:
            res = curate_from_steps(steps, bucket, sid, min_categories=5, require_causal=True)
            if res is not None:
                prefix_text, tok_count, q_list = res
                selected[(bucket, sp)].append((runtime, sid, prefix_text, tok_count, q_list))
                used_sessions.add(sid)
                placed = True
                break
        if placed:
            continue

        # Reserve 4-category fallback for scarcer buckets (especially 8K) before deeper buckets claim the session
        for bucket in bucket_order:
            if len(fallbacks[(bucket, sp)]) >= targets[(bucket, sp)]:
                continue
            res4 = curate_from_steps(steps, bucket, sid, min_categories=4, require_causal=True)
            if res4 is None:
                res4 = curate_from_steps(steps, bucket, sid, min_categories=4, require_causal=False)
            if res4 is not None:
                prefix_text, tok_count, q_list = res4
                fallbacks[(bucket, sp)].append((runtime, sid, prefix_text, tok_count, q_list))
                used_sessions.add(sid)
                break

    # Top up any bucket that had fewer than target 5-category sessions from reserved fallbacks
    for key, tgt in targets.items():
        if len(selected[key]) < tgt:
            for item in fallbacks[key]:
                if len(selected[key]) >= tgt:
                    break
                selected[key].append(item)

    all_records: List[Dict[str, Any]] = []
    q_counter = 0
    for bucket in session_bench_eval.DEPTH_BUCKETS:
        for sp in ("calibration", "blind_holdout"):
            for runtime, sid, prefix_text, tok_count, q_list in selected[(bucket, sp)]:
                anon_hash = sha256_text(sid)[:16]
                prefix_id = f"px_{bucket.lower()}_{anon_hash}"
                prefix_hash = sha256_text(prefix_text)
                for q in q_list:
                    q_counter += 1
                    qid = f"sbench_v1_{q_counter:04d}"
                    gt_json = json.dumps(q["ground_truth"], sort_keys=True, ensure_ascii=False)
                    rec = {
                        "question_id": qid,
                        "prefix_id": prefix_id,
                        "session_anon_hash": anon_hash,
                        "source_runtime": runtime,
                        "split": sp,
                        "depth_bucket": bucket,
                        "approx_tokens": tok_count,
                        "category": q["category"],
                        "subcategory": q["subcategory"],
                        "evidence_pos": q["evidence_pos"],
                        "prefix": prefix_text,
                        "question": q["question"],
                        "ground_truth": q["ground_truth"],
                        "grader_spec": q["grader_spec"],
                        "prefix_sha256": prefix_hash,
                        "question_sha256": sha256_text(q["question"]),
                        "answer_sha256": sha256_text(gt_json),
                    }
                    assert_clean(rec, context=qid)
                    all_records.append(rec)

    # Anti-contamination check: session hashes across splits must be strictly disjoint
    cal_sessions = {r["session_anon_hash"] for r in all_records if r["split"] == "calibration"}
    hold_sessions = {r["session_anon_hash"] for r in all_records if r["split"] == "blind_holdout"}
    overlap = cal_sessions & hold_sessions
    if overlap:
        raise AssertionError(f"Split contamination detected across sessions: {overlap}")

    manifest_items = [
        {
            "question_id": r["question_id"],
            "prefix_id": r["prefix_id"],
            "session_anon_hash": r["session_anon_hash"],
            "split": r["split"],
            "depth_bucket": r["depth_bucket"],
            "category": r["category"],
            "subcategory": r["subcategory"],
            "evidence_pos": r["evidence_pos"],
            "approx_tokens": r["approx_tokens"],
            "prefix_sha256": r["prefix_sha256"],
            "question_sha256": r["question_sha256"],
            "answer_sha256": r["answer_sha256"],
        }
        for r in all_records
    ]

    by_split = Counter(r["split"] for r in all_records)
    by_depth = Counter(r["depth_bucket"] for r in all_records)
    by_cat = Counter(r["category"] for r in all_records)
    by_pos = Counter(r["evidence_pos"] for r in all_records)
    matrix: Dict[str, Dict[str, int]] = {}
    for d in session_bench_eval.DEPTH_BUCKETS:
        matrix[d] = {c: sum(1 for r in all_records if r["depth_bucket"] == d and r["category"] == c) for c in session_bench_eval.CATEGORIES}

    manifest = {
        "version": "sbench_v1",
        "total_questions": len(all_records),
        "total_prefixes": len({r["prefix_id"] for r in all_records}),
        "total_unique_sessions": len(cal_sessions | hold_sessions),
        "split_overlap_sessions": 0,
        "counts_by_split": dict(by_split),
        "counts_by_depth": dict(by_depth),
        "counts_by_category": dict(by_cat),
        "counts_by_evidence_pos": dict(by_pos),
        "depth_x_category": matrix,
        "redaction_audit": {
            "records_checked": len(all_records),
            "residual_leaks": 0,
        },
        "items": manifest_items,
    }
    return all_records, manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Curate redacted session-bench dataset from local engineering transcripts.")
    parser.add_argument("--homes-root", type=Path, default=DEFAULT_HOMES_ROOT)
    parser.add_argument("--transcripts-root", type=Path, default=DEFAULT_TRANSCRIPTS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("session-bench-private"))
    parser.add_argument("--manifest", type=Path, default=Path("tools/session_bench_manifest.json"))
    parser.add_argument("--prefixes-per-bucket", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    entries = discover_transcripts(args.homes_root, args.transcripts_root)
    print(f"Discovered {len(entries)} deduplicated transcripts.")
    records, manifest = build_dataset(entries, prefixes_per_bucket=args.prefixes_per_bucket, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = args.out_dir / "sbench_v1_calibration.jsonl"
    hold_path = args.out_dir / "sbench_v1_holdout.jsonl"

    with cal_path.open("w", encoding="utf-8") as fc, hold_path.open("w", encoding="utf-8") as fh:
        for r in records:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            if r["split"] == "calibration":
                fc.write(line)
            else:
                fh.write(line)

    # Secondary whole-file redaction audit on persisted JSONL files
    for p in (cal_path, hold_path):
        with p.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                if not raw_line.strip():
                    continue
                leaks = find_residual_leaks(json.loads(raw_line))
                if leaks:
                    raise AssertionError(f"Post-write redaction audit failed on {p}:{line_no}: {leaks}")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Curated {manifest['total_questions']} questions across {manifest['total_prefixes']} prefixes "
        f"(calibration={manifest['counts_by_split'].get('calibration', 0)}, "
        f"blind_holdout={manifest['counts_by_split'].get('blind_holdout', 0)})."
    )
    print("Depth x Category matrix:", json.dumps(manifest["depth_x_category"], ensure_ascii=False))
    print("Redaction audit: 0 residual leaks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
