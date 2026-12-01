#!/usr/bin/env python3
"""Run an explicit experiment plan with one build or GPU job at a time."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


JOB_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
TERMINAL = {"passed", "failed", "blocked", "unsupported", "interrupted"}


def read_plan(path):
    plan = json.loads(path.read_text())
    jobs = plan["jobs"]
    ids = set()
    for job in jobs:
        name = job["id"]
        if not JOB_ID.fullmatch(name) or name in ids:
            raise ValueError("Invalid or duplicate job ID")
        if job["kind"] not in {"build", "gpu", "cpu"}:
            raise ValueError(f"Invalid job kind for {name}")
        if not job["argv"] or not all(isinstance(arg, str) for arg in job["argv"]):
            raise ValueError(f"Invalid command for {name}")
        if not job.get("revision"):
            raise ValueError(f"Missing job revision for {name}")
        if any(dep not in ids for dep in job.get("after", [])):
            raise ValueError(f"Dependencies must precede {name}")
        if job["kind"] == "gpu":
            workload = job["workload"]
            if not all(k in workload for k in ("runtime", "model", "context", "lanes")):
                raise ValueError(f"Incomplete GPU workload for {name}")
            if not isinstance(job.get("compatible"), bool):
                raise ValueError(f"Missing compatibility decision for {name}")
            if job["compatible"] and not job.get("requires"):
                raise ValueError(f"Missing runtime files for {name}")
            if not job["compatible"] and not job.get("reason"):
                raise ValueError(f"Missing compatibility reason for {name}")
        ids.add(name)
    return jobs


def identity(job, deps):
    command = {key: value for key, value in job.items() if key not in {"id", "after"}}
    content = json.dumps({"job": command, "dependencies": sorted(deps)},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def missing_requirement(job):
    if "checkout" in job:
        git = ["git", "-C", job["checkout"]]
        revision = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True)
        changes = subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True)
        if (revision.returncode or changes.returncode or revision.stdout.strip() != job["revision"]
                or changes.stdout):
            return "checkout differs from the clean revision in the plan"
    for item in job.get("requires", []):
        path = Path(item["path"]).expanduser()
        if not path.exists():
            return "required file is absent"
        if "sha256" in item and file_hash(path) != item["sha256"]:
            return "required file fingerprint differs"
    return None


def verified_result(job, started):
    for check in job.get("verify", []):
        path = Path(check["path"]).expanduser()
        try:
            if path.stat().st_mtime < started:
                return False
            value = json.loads(path.read_text())
            for part in check.get("fields", []):
                value = value[part]
            if value != check["equals"]:
                return False
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            return False
    return True


def default_state():
    workspace = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "-C", workspace, "rev-parse", "--path-format=absolute",
                             "--git-common-dir"], capture_output=True, text=True)
    if result.returncode == 0:
        workspace = Path(result.stdout.strip()).parent
    return workspace / "target" / "validation" / "experiment-queue"


@contextmanager
def slot(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(root / "studio.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def write_record(path, record):
    fd = os.open(path.with_suffix(".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(record, stream)
        stream.write("\n")
    os.replace(path.with_suffix(".tmp"), path)


def execute(job, state, key, root, fd):
    record = {"id": job["id"], "kind": job["kind"], "key": key, "revision": job["revision"]}
    if "workload" in job:
        record["workload"] = job["workload"]
    if not job.get("compatible", True):
        return dict(record, status="unsupported", reason=job["reason"])
    absent = missing_requirement(job)
    if absent:
        return dict(record, status="blocked", reason=absent)
    if any(item["status"] != "passed" for item in state):
        return dict(record, status="blocked", reason="dependency did not pass")

    path = root / (key + ".json")
    log = root / (key + ".log")
    attempts = 1
    if path.is_file():
        attempts += json.loads(path.read_text()).get("attempts", 0)
    log = log.with_suffix(f".{attempts}.log")
    started = time.time()
    record.update(status="running", started_unix=started, attempts=attempts, log=log.name)
    write_record(path, record)
    output = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(output, "wb") as stream:
        try:
            # The child holds the lease if the runner exits before the child.
            proc = subprocess.Popen(job["argv"], cwd=job.get("cwd"), stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, pass_fds=(fd,))
            result = proc.wait()
        except OSError:
            return dict(record, status="failed", reason="command could not start",
                        finished_unix=time.time())
    status = "passed" if result == 0 and verified_result(job, started) else "failed"
    record.update(status=status, exit=result, finished_unix=time.time())
    if result == 0 and status == "failed":
        record["reason"] = "result verification failed"
    return record


def run(jobs, root, retry):
    results = {}
    for job in jobs:
        parents = [results[name] for name in job.get("after", [])]
        key = identity(job, [item["key"] for item in parents])
        path = root / (key + ".json")
        with slot(root) as fd:
            saved = json.loads(path.read_text()) if path.is_file() else None
            if saved and saved["status"] == "running":
                saved["status"] = "interrupted"
                saved["reason"] = "runner exited before recording the result"
                write_record(path, saved)
            rerun = job["id"] in retry and saved and saved["status"] in {"failed", "interrupted"}
            # A blocked dependency can pass on resume. Passed jobs always keep their receipt.
            if saved and saved["status"] in TERMINAL - {"blocked"} and not rerun:
                record = saved
            else:
                record = execute(job, parents, key, root, fd)
                write_record(path, record)
        record = dict(record, id=job["id"])
        results[job["id"]] = record
        print(json.dumps(record), flush=True)
    return int(any(row["status"] not in {"passed", "unsupported"} for row in results.values()))


def main():
    default = default_state()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=default,
                        help="Use the same absolute state directory across worktrees")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="Run pending jobs in an authorized plan")
    run_cmd.add_argument("plan", type=Path)
    run_cmd.add_argument("--retry", action="append", default=[], metavar="ID")
    run_cmd.add_argument("--dry-run", action="store_true")
    reserve = commands.add_parser("slot", help="Hold the shared lease for a supervised command")
    reserve.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.command == "slot":
            argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
            if not argv:
                parser.error("slot requires an explicit command")
            with slot(args.state) as fd:
                return subprocess.run(argv, pass_fds=(fd,)).returncode
        jobs = read_plan(args.plan)
        if args.dry_run:
            for job in jobs:
                print(json.dumps({"id": job["id"], "kind": job["kind"],
                                  "compatible": job.get("compatible", True),
                                  "after": job.get("after", [])}))
            return 0
        if set(args.retry) - {job["id"] for job in jobs}:
            parser.error("retry ID is not in the plan")
        return run(jobs, args.state, set(args.retry))
    except (KeyError, OSError, TypeError, ValueError):
        print("Experiment plan or state failed validation", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
