#!/usr/bin/env python3
"""Score single-request Flash-Next retrieval without persisting model replies."""
import argparse
import bisect
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import plistlib
import random
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time

from jinja2 import Environment
from tokenizers import Tokenizer

from long_quality_real import build_real


ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()


def env_path(name, default):
    """Return `$name` as a path, or `default` when the variable is unset or empty."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


# Private corpora, archived sessions and reference installs live outside the repository.
EXPERIMENT = env_path("VESPERFORGE_EXPERIMENT_ROOT", ROOT / "target/experiments")
MODELS_DIR = env_path("VESPERFORGE_MODELS_DIR", HOME / "models")
MODEL_NAME = os.environ.get("VESPERFORGE_FLASH_MODEL_NAME") or "Qwen3.8-Flash-Next-oQ4e-mtp"
BASE_MODEL = env_path("VESPERFORGE_FLASH_MODEL", MODELS_DIR / MODEL_NAME)
LONG_MODEL = EXPERIMENT / "million-models" / MODEL_NAME
RESULTS = ROOT / "target/validation/long-quality"
TARGETS = {"short": 8192, "200k": 200323, "1m": 995531}
CONTEXTS = {"short": 229376, "200k": 229376, "1m": 1000000}
REFERENCES = ("omlx", "tensorfold", "mlx-serve")
BACKENDS = (*REFERENCES, "vesperforge")
MAX_TOKENS = 120
OMLX = env_path("OMLX_CLI", next(
    (app for app in (Path("/Applications/oMLX.app"), HOME / "Source/oMLX/oMLX.app") if app.is_dir()),
    Path("/Applications/oMLX.app")) / "Contents/MacOS/omlx-cli")
TF = env_path("TENSORFOLD_NATIVE", HOME / "Source/TensorFold/tensorfold-1.3.6-macos-arm64/bin/tensorfold-native")
MLX_SERVE = env_path("MLX_SERVE_BIN", HOME / "Source/MLX-Serve/26.11.4/mlx-serve")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def masked_error(text):
    # Retain only a known error category. Error messages may echo completions.
    for pattern, tag in (
        (r"UnsupportedFlashRope", "UnsupportedFlashRope"),
        (r"unsupported Flash-Next checkpoint geometry", "unsupported_checkpoint_geometry"),
        (r"out of memory|shortfall|insufficient memory|memory pressure", "memory_limit"),
        (r"context.{0,40}(length|limit)|maximum context|too many tokens", "context_limit"),
        (r"body too large|payload too large", "request_body_limit"),
    ):
        if re.search(pattern, text, re.IGNORECASE):
            return tag
    return None


@dataclass(frozen=True)
class Probe:
    label: str
    key: str
    current: str
    retired: str
    neighbor: str

    @property
    def anchor(self):
        return f"Record {self.key} | CURRENT | stamp {self.current}.\n"

    @property
    def block(self):
        return (
            self.anchor
            + f"Record {self.key[:-1]}Z | CURRENT | stamp {self.neighbor}.\n"
            + f"Record {self.key} | RETIRED | stamp {self.retired}.\n"
        )


@dataclass(frozen=True)
class Fixture:
    prompt: str
    probes: tuple
    metadata: dict


class Fixtures:
    def __init__(self, model):
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.template = Environment().from_string((model / "chat_template.jinja").read_text())
        self.env = self.template.environment

        def raise_exception(message):
            raise ValueError(message)

        self.env.globals["raise_exception"] = raise_exception

    def render(self, user):
        return self.template.render(messages=[{"role": "user", "content": user}],
                                    tools=None, enable_thinking=False,
                                    add_generation_prompt=True, add_vision_id=False)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def make(self, size):
        target = TARGETS[size]
        rng = random.Random(785103 + target)
        stamps = iter(rng.sample(range(100000, 999999), 18))
        depths = (0.02, 0.25, 0.50, 0.75, 0.97)
        positioned = [
            Probe(f"depth_{round(depth * 100):02d}", f"XK-{rng.randrange(100000, 999999)}A",
                  *(f"VX-{next(stamps)}" for _ in range(3)))
            for depth in depths
        ]
        missing = Probe("absent", "XK-000000A", "MISSING", "", "")
        queries = [positioned[2], missing, positioned[0], positioned[4], positioned[1], positioned[3]]
        header = ("Archive export. Read the complete ledger. Each Record has a key, status, "
                  "and stamp. Only CURRENT records count. Match the whole key exactly.\n\n")
        tail = (
            "\nEnd of archive. Find the CURRENT stamp for each lookup key, in this order:\n"
            + "\n".join(probe.key for probe in queries)
            + "\nUse \"MISSING\" for a key with no CURRENT record. "
            "Return only a JSON array of six strings in the same order. "
            "Copy each stamp exactly as written."
        )
        row_id = 0
        parts = [header]
        current = len(self.encode(self.render(header)).ids) - len(self.encode(self.render("")).ids)

        def filler(count):
            nonlocal row_id
            for _ in range(count):
                row_id += 1
                yield (f"Record FL-{row_id:06d} | CURRENT | stamp "
                       f"DL-{rng.randrange(100000, 999999)}.\n")

        def fill_until(limit):
            nonlocal current
            while limit - current > 28:
                count = min(512, max(1, (limit - current) // 24))
                rows = list(filler(count))
                encodings = self.tokenizer.encode_batch(rows, add_special_tokens=False)
                for row, tokens in zip(rows, encodings):
                    if current + len(tokens.ids) > limit:
                        return
                    current += len(tokens.ids)
                    parts.append(row)

        for depth, probe in zip(depths, positioned):
            fill_until(int(target * depth))
            parts.append(probe.block)
            current += len(self.encode(probe.block).ids)
        fill_until(target - len(self.encode(tail).ids) - 110)

        # The final tokenizer pass verifies the full rendered prompt exactly.
        pad = 0
        for _ in range(4):
            prompt = self.render("".join(parts) + "Padding:" + " spare" * pad + "\n" + tail)
            encoded = self.encode(prompt)
            delta = target - len(encoded.ids)
            if delta == 0:
                break
            pad += delta
            if pad < 0 or pad > 6000:
                raise ValueError(f"{size} fixture padding out of bounds: {len(encoded.ids)} tokens, pad {pad}")
        else:
            raise ValueError("fixture did not reach the target token count")

        offsets = encoded.offsets
        positions = {
            probe.label: bisect.bisect_left(offsets, (prompt.index(probe.anchor), 0))
            for probe in positioned
        }
        for depth, probe in zip(depths, positioned):
            if abs(positions[probe.label] / target - depth) > 0.02:
                raise ValueError("fixture probe outside its target depth")
        meta = {
            "size": size, "input_tokens": target, "input_sha256": digest(prompt.encode("utf-8")),
            "input_bytes": len(prompt.encode("utf-8")), "probe_token_offsets": positions,
            "answer_order": [probe.label for probe in queries],
        }
        return Fixture(prompt, tuple(queries), meta)


def score(text, probes):
    # A fenced JSON array can carry correct retrieval but fails the output contract.
    raw = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.IGNORECASE | re.DOTALL)
    try:
        values = json.loads(fenced[1] if fenced else raw)
    except ValueError:
        values = None
    shape = isinstance(values, list) and len(values) == len(probes)
    shape = shape and all(isinstance(value, str) for value in values)
    outcomes = {}
    for index, probe in enumerate(probes):
        if not shape:
            outcome = "unscorable_format"
        elif values[index] == probe.current:
            outcome = "correct"
        elif probe.retired and values[index] == probe.retired:
            outcome = "retired_decoy"
        elif probe.neighbor and values[index] == probe.neighbor:
            outcome = "near_key_decoy"
        elif values[index] == "MISSING":
            outcome = "missed_present_key"
        else:
            outcome = "wrong_value"
        outcomes[probe.label] = outcome
    return {
        "strict_format": bool(shape and not fenced),
        "correct": sum(value == "correct" for value in outcomes.values()),
        "total": len(probes),
        "probes": outcomes,
    }


def identity(model):
    reference = json.loads((model / "config.json").read_bytes())["text_config"]
    shards = sorted(model.glob("*.safetensors"))
    return {
        "name": model.name,
        "config_sha256": digest((model / "config.json").read_bytes()),
        "tokenizer_sha256": digest((model / "tokenizer.json").read_bytes()),
        "weight_index_sha256": digest((model / "model.safetensors.index.json").read_bytes()),
        "template_sha256": digest((model / "chat_template.jinja").read_bytes()),
        "shards": len(shards),
        "tensor_bytes": sum(shard.stat().st_size for shard in shards),
        "context": reference["max_position_embeddings"],
        "rope_parameters": reference["rope_parameters"],
    }


def runtime_info(backend, native_exec=None):
    if backend == "omlx":
        launcher = OMLX
        info = plistlib.loads((OMLX.parents[1] / "Info.plist").read_bytes())
        version = info["CFBundleShortVersionString"]
    elif backend == "tensorfold":
        launcher = TF
        version = (TF.parents[1] / "VERSION").read_text().strip()
    elif backend == "mlx-serve":
        launcher = MLX_SERVE
        version = MLX_SERVE.parent.name
    else:
        launcher = native_exec
        version = None
    with launcher.open("rb") as binary:
        sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    info = {"version": version, "launcher": str(launcher), "launcher_sha256": sha256}
    if backend == "vesperforge":
        info["qsa_native_requested"] = os.environ.get("VESPERFORGE_QSA_NATIVE") == "1"
    return info


def request(port, path, body=None, timeout=8):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        connection.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


class Footprint:
    """Darwin rusage_info_v4 footprint and sampled resident set of the runtime PID."""

    class Info(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_uint8 * 16),
            ("before_resident", ctypes.c_uint64 * 6),
            ("resident", ctypes.c_uint64),
            # rusage_info_v4: 21 uint64_t fields from ri_phys_footprint to ri_logical_writes.
            ("before_peak", ctypes.c_uint64 * 21),
            ("lifetime_peak", ctypes.c_uint64),
            ("after_peak", ctypes.c_uint64 * 6),
        ]

    def __init__(self, pid, port=None, backend=None):
        self.pid, self.port, self.backend = pid, port, backend
        self.values = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        self.rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.rusage.restype = ctypes.c_int

    def sample(self):
        info = self.Info()
        if self.rusage(self.pid, 4, ctypes.byref(info)) != 0:
            return
        for key, value in (("sampled_resident_peak_bytes", info.resident),
                           ("lifetime_physical_footprint_peak_bytes", info.lifetime_peak)):
            self.values[key] = max(self.values.get(key, 0), value)
        if self.backend not in ("tensorfold", "mlx-serve"):
            return
        try:
            code, result = request(self.port, "/metrics", timeout=2)
        except (OSError, http.client.HTTPException):
            return
        if code != 200:
            return
        for line in result.splitlines():
            match = re.fullmatch(rb"(?:tensorfold:)?(device_memory_peak_bytes|gpu_memory_peak_bytes|metal_memory_peak_bytes) (\d+)", line)
            if match:
                key = match[1].decode("ascii")
                self.values[key] = max(self.values.get(key, 0), int(match[2]))

    def watch(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(2)


def launch_args(backend, size, model, scratch, port):
    net = ["--host", "127.0.0.1", "--port", str(port)]
    limit = str(CONTEXTS[size])
    if backend == "omlx":
        state = scratch / "omlx"
        registry = state / "models"
        registry.mkdir(parents=True)
        (registry / MODEL_NAME).symlink_to(model)
        settings = {
            "max_context_window": int(limit), "max_tokens": MAX_TOKENS,
            "force_sampling": False, "mtp_enabled": False, "vlm_mtp_enabled": False,
            "dflash_enabled": False, "a8_prefill_enabled": False,
            "specprefill_enabled": False, "turboquant_kv_enabled": False,
        }
        (state / "model_settings.json").write_text(json.dumps({
            "version": 1, "models": {MODEL_NAME: settings},
        }))
        return [OMLX, "serve", "--headless", "--base-path", state, "--model-dir", registry,
                "--max-concurrent-requests", "1", "--no-cache", "--no-hf-cache",
                "--memory-guard", "safe", "--log-level", "warning", *net]
    if backend == "tensorfold":
        return [TF, "serve", model, "--backend", "mlx", "--no-update-check", "--context", limit,
                "--parallel", "1", "--prompt-cache-gib", "0", "--no-drafts", "--metrics-open",
                "--no-thinking", *net]
    return [MLX_SERVE, "--model", model, "--serve", "--log-file", "off", "--no-prefix-cache-ram",
            "--max-concurrent", "1", "--ctx-size", limit, "--no-mtp", "--metrics", *net]


def terminate(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextmanager
def server(args, port, backend, stderr_categories):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", DO_NOT_TRACK="1")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

    def drain():
        for line in proc.stdout:
            tag = masked_error(line[:4096].decode(errors="replace"))
            if tag:
                stderr_categories.add(tag)

    reader = threading.Thread(target=drain, daemon=True)
    memory = Footprint(proc.pid, port, backend)
    reader.start()
    memory.thread.start()
    try:
        yield proc, memory
    finally:
        memory.stop.set()
        memory.thread.join(timeout=3)
        terminate(proc)
        reader.join(timeout=3)
        proc.stdout.close()


def model_alias(proc, port):
    for _ in range(180):
        if proc.poll() is not None:
            return None
        try:
            code, raw = request(port, "/v1/models", timeout=2)
            if code == 200:
                models = json.loads(raw)["data"]
                if models:
                    return models[0]["id"]
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            pass
        time.sleep(1)
    return None


def completion(port, model, fixture, timeout):
    start = time.monotonic()
    status, raw = request(port, "/v1/completions", {
        "model": model, "prompt": fixture.prompt, "max_tokens": MAX_TOKENS,
        "temperature": 0, "seed": 42, "stream": False,
    }, timeout)
    wall = round(time.monotonic() - start, 3)
    if status != 200:
        return {"status": "request_error", "http_status": status, "wall_seconds": wall,
                "category": masked_error(raw[:4096].decode(errors="replace"))}
    try:
        response = json.loads(raw)
        choice = response["choices"][0]
        usage = response["usage"]
        text = choice["text"]
        if not isinstance(usage, dict) or not isinstance(text, str):
            return {"status": "missing_text", "wall_seconds": wall}
    except (TypeError, ValueError, KeyError, IndexError):
        return {"status": "invalid_response", "wall_seconds": wall}
    observed = safe_count(usage.get("prompt_tokens"))
    cache_details = usage.get("prompt_tokens_details")
    cached = safe_count(cache_details.get("cached_tokens")) if isinstance(cache_details, dict) else None
    finish = choice.get("finish_reason")
    row = {
        "status": "scored" if observed == fixture.metadata["input_tokens"] else "token_count_mismatch",
        "runtime_prompt_tokens": observed, "generated_tokens": safe_count(usage.get("completion_tokens")),
        "cached_tokens": cached, "wall_seconds": wall,
        "finish_reason": finish if finish in ("stop", "length", "eos") else None,
    }
    if cached:
        row["status"] = "cached_input"
    if row["status"] == "scored":
        row["score"] = score(text, fixture.probes)
    return row


def safe_count(value):
    return value if type(value) is int and value >= 0 else None


def known_context_limit(backend, size, checkpoint):
    if backend != "tensorfold" or size != "1m":
        return None
    version = (TF.parents[1] / "VERSION").read_text().strip()
    rope = checkpoint["rope_parameters"]
    if version != "1.3.6" or rope.get("rope_type") != "yarn" or rope.get("factor") != 4:
        return None
    history = EXPERIMENT / "studio-million.jsonl"
    for line, text in enumerate(history.read_text().splitlines(), 1):
        entry = json.loads(text)
        if (entry.get("engine"), entry.get("key")) == ("tf", "flash"):
            if "UnsupportedFlashRope" in str(entry.get("startup_detail", [])):
                return {"status": "unsupported", "diagnostic_categories": ["UnsupportedFlashRope"],
                        "evidence": f"{history}:{line}", "rerun": False}
    return None


def run_reference(backend, size, fixtures, args, directory, short_control):
    categories = set()
    model = LONG_MODEL if size == "1m" else BASE_MODEL
    row = {"engine": backend, "size": size, "checkpoint": identity(model)}
    limit = known_context_limit(backend, size, row["checkpoint"])
    if limit is not None:
        return dict(row, **limit)
    try:
        with tempfile.TemporaryDirectory(prefix=".server-", dir=directory) as scratch:
            if port_in_use(args.port):
                raise RuntimeError("quality port already in use")
            command = launch_args(backend, size, model, Path(scratch), args.port)
            with server(command, args.port, backend, categories) as (proc, memory):
                alias = model_alias(proc, args.port)
                if alias is None:
                    row.update(status="startup_error", server_exit=proc.poll())
                else:
                    if short_control:
                        row["short_control"] = completion(args.port, alias, fixtures["short"], args.timeout)
                    row.update(completion(args.port, alias, fixtures[size], args.timeout))
                memory.sample()
                row["memory"] = dict(memory.values)
    except (OSError, http.client.HTTPException) as error:
        row.update(status="transport_error", error_kind=type(error).__name__)
    if categories:
        row["diagnostic_categories"] = sorted(categories)
    if row.get("status") == "startup_error" and "UnsupportedFlashRope" in categories:
        row["status"] = "unsupported"
    return row


def run_native(size, fixture, source, args):
    model = LONG_MODEL if size == "1m" else BASE_MODEL
    row = {"engine": "vesperforge", "size": size, "checkpoint": identity(model)}
    input_ids = source.encode(fixture.prompt).ids
    prompt_tokens = fixture.metadata["input_tokens"]
    if len(input_ids) != prompt_tokens:
        raise ValueError("native input changed during tokenization")
    data = json.dumps(input_ids, separators=(",", ":")).encode("ascii")
    start = time.monotonic()
    try:
        with subprocess.Popen([args.native_exec, "--quality-probe", model, str(MAX_TOKENS)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            monitor = Footprint(proc.pid)
            monitor.thread.start()
            try:
                raw, err = proc.communicate(input=data, timeout=args.timeout)
                if proc.returncode:
                    row.update(status="native_error", exit_code=proc.returncode,
                               category=masked_error(err[:4096].decode(errors="replace")))
                else:
                    row.update(score_native(raw, fixture, source))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                row.update(status="timeout")
            finally:
                monitor.stop.set()
                monitor.thread.join(timeout=3)
                terminate(proc)
                row["memory"] = dict(monitor.values)
    except OSError as error:
        row.update(status="transport_error", error_kind=type(error).__name__)
    row["wall_seconds"] = round(time.monotonic() - start, 3)
    return row


def score_native(raw, fixture, source):
    try:
        response = json.loads(raw)
        prompt_tokens = safe_count(response["input_tokens"])
        token_ids = response["generated_ids"]
        if (not isinstance(token_ids, list) or len(token_ids) > MAX_TOKENS
                or any(safe_count(token) is None for token in token_ids)):
            return {"status": "invalid_response"}
    except (ValueError, TypeError, KeyError):
        return {"status": "invalid_response"}
    if prompt_tokens != fixture.metadata["input_tokens"]:
        return {"status": "token_count_mismatch", "runtime_prompt_tokens": prompt_tokens}
    text = source.tokenizer.decode(token_ids, skip_special_tokens=True)
    return {"status": "scored", "runtime_prompt_tokens": prompt_tokens,
            "generated_tokens": len(token_ids), "score": score(text, fixture.probes)}


def port_in_use(port):
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fixtures", "run"))
    parser.add_argument("--engine", choices=BACKENDS, action="append")
    parser.add_argument("--corpus", choices=("real", "synthetic"), default="real")
    parser.add_argument("--native-exec", type=Path)
    parser.add_argument("--size", choices=tuple(TARGETS), action="append")
    parser.add_argument("--port", type=int, default=18567)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--resume", type=Path, help="append new cells to an existing quality report")
    args = parser.parse_args()
    if not 0 < args.port < 65536 or args.timeout <= 0:
        parser.error("use a valid port and a positive timeout")
    if args.resume and args.action != "run":
        parser.error("--resume requires the run action")
    engines = list(dict.fromkeys(args.engine or REFERENCES))
    sizes = list(dict.fromkeys(args.size or ("200k", "1m")))
    if args.corpus == "real" and "short" in sizes:
        parser.error("the real corpus has only 200k and 1m cases")
    if "vesperforge" in engines:
        if not args.native_exec:
            parser.error("--engine vesperforge requires --native-exec")
        args.native_exec = args.native_exec.expanduser().resolve()
    source = Fixtures(BASE_MODEL)
    if args.corpus == "real":
        fixtures = {size: build_real(source, EXPERIMENT, digest, Fixture, size)
                    for size in ("200k", "1m")}
    else:
        fixtures = {size: source.make(size) for size in TARGETS}
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "action": args.action, "corpus": args.corpus,
        "temperature": 0, "seed": 42, "max_new_tokens": MAX_TOKENS,
        "drafts": "off", "prefix_caching": "off", "requests_per_runtime_and_size": 1,
        "fixtures": [fixture.metadata for fixture in fixtures.values()],
        "runtimes": {engine: runtime_info(engine, args.native_exec) for engine in engines}
        if args.action == "run" else {},
        "results": [],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.resume:
        path = args.resume.resolve()
        if path.name != "report.json" or path.parent.parent != RESULTS.resolve():
            parser.error("resume report must be inside target/validation/long-quality")
        prior = json.loads(path.read_bytes())
        for key in ("action", "corpus", "fixtures", "temperature", "seed", "max_new_tokens",
                    "drafts", "prefix_caching"):
            if prior.get(key) != report[key]:
                parser.error(f"resume report differs in {key}")
        for engine in set(prior["runtimes"]) & set(report["runtimes"]):
            if prior["runtimes"][engine] != report["runtimes"][engine]:
                parser.error(f"{engine} runtime changed since the previous run")
        prior["runtimes"].update(report["runtimes"])
        prior.pop("finished_utc", None)
        report = prior
    else:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        directory = Path(tempfile.mkdtemp(prefix=f"{now}-{args.corpus}-{args.action}-", dir=RESULTS))
        path = directory / "report.json"
    save(path, report)
    print(f"Report {path}", flush=True)
    if args.action == "fixtures":
        return

    done = {(row["engine"], row["size"]) for row in report["results"]}
    for engine in engines:
        for size in sizes:
            if (engine, size) in done:
                continue
            print(f"start {engine} {size}", flush=True)
            if engine == "vesperforge":
                row = run_native(size, fixtures[size], source, args)
            else:
                row = run_reference(engine, size, fixtures, args, path.parent,
                                    short_control=args.corpus == "synthetic"
                                    and size == "200k" and "short" not in sizes)
            report["results"].append(row)
            details = row.get("score", {})
            print(f"{engine} {size} {row['status']} {details.get('correct', '-')}/{details.get('total', '-')}",
                  flush=True)
            save(path, report)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(path, report)
    if args.corpus == "real":
        save(RESULTS / "current.json", {"report": str(path.relative_to(RESULTS))})
    return 0 if all(row["status"] in ("scored", "unsupported") for row in report["results"]) else 1


def handle_signal(_number, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGHUP, handle_signal)
    raise SystemExit(main())
