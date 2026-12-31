"""Verify content identity and publish only schema fields."""

from datetime import datetime, timezone
import hashlib
from ipaddress import IPv4Address, IPv6Address
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from tools.vf_bench.measure import OFFICIAL_OUTPUT_TOKENS, check_input_tokens, nonnegative, positive
from tools.vf_bench.release import sha256_file


PUBLIC_ID = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*")
UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z")
# Generic leak checks for public receipts. Maintainers can add private
# regex patterns without committing them via newline-separated VF_BENCH_DENY.
PRIVATE_TEXT = re.compile(
    r"/(?:\x55sers|\x68ome|\x56olumes)/|/(?:\x70rivate/\x76ar|\x76ar/\x66olders)/"
    r"|\x75ncensored|\x61bliterated",
    re.IGNORECASE | re.ASCII,
)


def _extra_deny_patterns():
    raw = os.environ.get("VF_BENCH_DENY", "")
    patterns = []
    for number, line in enumerate(raw.split("\n"), 1):
        pattern = line.strip()
        if not pattern:
            continue
        try:
            patterns.append(re.compile(pattern, re.IGNORECASE))
        except re.error:
            raise ValueError(f"Invalid VF_BENCH_DENY regex on line {number}") from None
    return patterns


EMAIL = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+", re.ASCII)
PUNCTUATION = re.compile(r"[\x3b\u2014\u2013\xb7\u2022\u22c5]")
ADDRESS4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", re.ASCII)
ADDRESS6 = re.compile(r"(?<![\w:])[\da-f:.]*:[\da-f:.]*:[\da-f:.]*(?![\w:])", re.IGNORECASE | re.ASCII)
TEXT_METRICS = {"prefill", "decode", "memory", "tg_active", "e2e", "ttft_min", "ttft_max"}
IMAGE_METRICS = {"seconds", "memory"}
CELL_KEYS = {"streams", "stop", "swapDeltaMib", "benchGuardOk", "wallSeconds", "measuredAt", "status", "metrics"}
TOKEN_KEYS = {"inputTokens", "outputTokens"}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def private_ipv4(address):
    a, b, *_ = address.packed
    return (
        a in (0, 10, 127) or a == 100 and 64 <= b <= 127 or a == 169 and b == 254
        or a == 172 and 16 <= b <= 31 or a == 192 and b == 168
    )


def private_ip(text):
    for pattern, address_type in ((ADDRESS4, IPv4Address), (ADDRESS6, IPv6Address)):
        for match in pattern.finditer(text):
            try:
                address = address_type(match.group())
            except ValueError:
                continue
            if isinstance(address, IPv4Address):
                if private_ipv4(address):
                    return True
            elif address.ipv4_mapped is not None:
                if private_ipv4(address.ipv4_mapped):
                    return True
            elif address.is_unspecified or address.is_loopback or address.packed[0] in (0xfc, 0xfd) or address.is_link_local:
                return True
    return False


def check_public(value):
    if isinstance(value, str):
        if (
            PRIVATE_TEXT.search(value)
            or EMAIL.search(value)
            or private_ip(value)
            or any(pattern.search(value) for pattern in _extra_deny_patterns())
        ):
            raise ValueError("Receipt contains private or internal text")
        if PUNCTUATION.search(value) and value not in ("\u2014", "\u2013"):
            raise ValueError("Receipt contains disallowed punctuation")
    if isinstance(value, dict):
        for key, item in value.items():
            check_public(key)
            check_public(item)
    if isinstance(value, list):
        for item in value:
            check_public(item)


class Content:
    """Read exact bytes once and verify that the input files stayed stable."""

    def __init__(self, root, *shards, hash_file=sha256_file):
        self.root = root
        self.paths = (root, *shards)
        self.base = root.parent if shards else root
        self.entries = self.scan()
        if not self.entries:
            raise ValueError("A benchmark input contains no files")
        self.fingerprint = digest([
            (name, hash_file(self.base / name))
            for name in self.entries
        ])
        self.verify()

    def scan(self):
        entries = {}

        def visit(path, ancestors):
            info = path.stat()
            if len(self.paths) == 1 and stat.S_ISDIR(info.st_mode):
                identity = (info.st_dev, info.st_ino)
                if identity in ancestors:
                    raise ValueError("Benchmark input has a directory cycle")
                for child in sorted(path.iterdir()):
                    visit(child, ancestors | {identity})
            elif stat.S_ISREG(info.st_mode):
                name = path.relative_to(self.base).as_posix() if path != self.base else ""
                entries[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            else:
                raise ValueError("Benchmark inputs must contain regular files and directories")

        for path in self.paths:
            visit(path, set())
        return entries

    def verify(self):
        if self.entries != self.scan():
            raise RuntimeError("Benchmark inputs changed during the run")


class Receipt:
    def __init__(self, path, identity, fingerprint, plan, *, input_token_ranges, cap, overwrite):
        self.path = path
        self.identity = identity
        self.fingerprint = fingerprint
        self.input_token_ranges = input_token_ranges
        self.image = input_token_ranges is None
        self.cap = cap
        self.plan = dict.fromkeys((cell.streams, cell.stop) for cell in plan)
        self.cells = {}
        if not all(PUBLIC_ID.fullmatch(identity[key]) for key in ("machine", "model", "series")):
            raise ValueError("Invalid benchmark receipt identity")
        if path.is_symlink() or path.exists() and not path.is_file():
            raise ValueError("Receipt output must be a regular file")
        if path.exists() and not overwrite:
            self.resume()

    def validate_cell(self, row):
        expected = CELL_KEYS if self.image else CELL_KEYS | TOKEN_KEYS
        if set(row) != expected or row["status"] != "ok":
            raise ValueError("Cell is outside the benchmark receipt contract")
        if (type(row["streams"]) is not int or not isinstance(row["stop"], str)
                or (row["streams"], row["stop"]) not in self.plan
                or type(row["swapDeltaMib"]) not in (int, float) or row["swapDeltaMib"] != 0
                or row["benchGuardOk"] is not True or not positive(row["wallSeconds"])):
            raise ValueError("Cell identity or guard evidence is invalid")
        timestamp = row["measuredAt"]
        if not isinstance(timestamp, str) or not UTC.fullmatch(timestamp):
            raise ValueError("Cell measurement time is invalid")
        datetime.fromisoformat(timestamp[:-1] + "+00:00")

        metrics = row["metrics"]
        expected = IMAGE_METRICS if self.image else TEXT_METRICS
        if (not isinstance(metrics, dict) or set(metrics) != expected
                or not nonnegative(metrics["memory"]) or metrics["memory"] > self.cap):
            raise ValueError("Cell metrics or physical footprint are invalid")
        if self.image:
            if not positive(metrics["seconds"]):
                raise ValueError("Image generation time must be positive")
            return
        inputs, outputs = row["inputTokens"], row["outputTokens"]
        if any(not isinstance(counts, list) or len(counts) != row["streams"] for counts in (inputs, outputs)):
            raise ValueError("Cell needs one input and output token count per stream")
        bounds = self.input_token_ranges[row["stop"]]
        cell_name = f"{row['streams']}:{row['stop']}"
        for index, count in enumerate(inputs):
            check_input_tokens(count, bounds, f"{cell_name} measured-{index}")
        if any(type(count) is not int or count != OFFICIAL_OUTPUT_TOKENS for count in outputs):
            raise ValueError(f"Cell needs {OFFICIAL_OUTPUT_TOKENS} output tokens per stream")
        active = metrics["tg_active"]
        if (not all(positive(metrics[key]) for key in ("prefill", "decode", "e2e"))
                or not all(nonnegative(metrics[key]) for key in ("ttft_min", "ttft_max"))
                or not metrics["ttft_min"] <= metrics["ttft_max"] <= metrics["e2e"]
                or active is not None and (not positive(active) or metrics["decode"] > active)):
            raise ValueError("Text time or throughput metrics are invalid")

    def cell_digest(self, row):
        return digest([self.fingerprint, row])

    def resume(self):
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            check_public(payload)
            cells = payload.pop("cells")
            if payload != self.identity or not isinstance(cells, list) or not cells:
                raise ValueError("Receipt does not match the release and inputs")
            for row in cells:
                claimed = row.pop("cellDigest")
                self.validate_cell(row)
                route = (row["streams"], row["stop"])
                if claimed != self.cell_digest(row) or route in self.cells:
                    raise ValueError("Receipt does not match the run configuration")
                self.cells[route] = dict(row, cellDigest=claimed)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Existing receipt failed validation. Choose another output or use --overwrite") from error

    def contains(self, cell):
        return (cell.streams, cell.stop) in self.cells

    def append(self, cell, result, wall):
        row = {
            **result,
            "streams": cell.streams, "stop": cell.stop, "status": "ok", "swapDeltaMib": 0,
            "benchGuardOk": True, "wallSeconds": wall,
            "measuredAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        self.validate_cell(row)
        updated = self.cells | {(cell.streams, cell.stop): dict(row, cellDigest=self.cell_digest(row))}
        payload = dict(self.identity, cells=[updated[key] for key in self.plan if key in updated])
        check_public(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".receipt-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                json.dump(payload, output, indent=2, ensure_ascii=False, allow_nan=False)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)
        self.cells = updated
