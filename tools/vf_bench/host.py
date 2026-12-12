"""Check hardware and reserve an idle host for a benchmark."""

from contextlib import contextmanager
import errno
import fcntl
import http.client
import json
import math
import os
from pathlib import Path
import plistlib
import re
import stat
import subprocess
import time
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError

from tools.bench_guard import parse_swap_used_mib


class HostBusy(RuntimeError):
    """The benchmark can be retried when the host is idle."""


@contextmanager
def host_lock():
    cache = Path.home() / ".cache" / "vesperforge-bench"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dir_fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(dir_fd)
        if stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
            raise RuntimeError("The benchmark lock directory must be private and owned by this user")
        lock_fd = os.open(
            "host.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            mode=0o600, dir_fd=dir_fd,
        )
    finally:
        os.close(dir_fd)
    try:
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise RuntimeError("The benchmark lock must be a regular file owned by this user")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EACCES):
                raise
            raise HostBusy("Another benchmark holds the host lock") from None
        yield lock_fd
    finally:
        os.close(lock_fd)


def sysctl(key):
    return subprocess.run(
        ["/usr/sbin/sysctl", "-n", key], check=True, timeout=5,
        capture_output=True, text=True,
    ).stdout.strip()


def detect_machine(catalog, requested):
    chip = sysctl("machdep.cpu.brand_string")
    memory = int(sysctl("hw.memsize"))
    os_version = sysctl("kern.osproductversion")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", os_version):
        raise RuntimeError("The host returned an invalid macOS version")
    swap = parse_swap_used_mib(sysctl("vm.swapusage"))
    matches = [
        machine for machine in catalog["machines"]
        if machine["hwMatch"]["chip"] == chip and machine["hwMatch"]["memoryGiB"] * 2**30 == memory
    ]
    if len(matches) != 1 or requested not in ("auto", matches[0]["id"]):
        detected = matches[0]["id"] if len(matches) == 1 else "unsupported"
        raise ValueError(f"Hardware does not match {requested} (detected {detected})")
    machine = matches[0]
    identifier = machine["hwMatch"].get("modelIdentifier")
    if identifier and sysctl("hw.model") != identifier:
        raise ValueError("Host model identifier does not match the benchmark catalog")
    if not 0 < machine["abortGiB"] < memory / 2**30:
        raise ValueError("Benchmark memory cap does not fit the host")
    return machine, {"chip": chip, "memoryGiB": memory / 2**30, "osVersion": os_version, "swapUsedMib": swap}


def dev_state(*, ignored_pid=None):
    excluded = {os.getpid(), ignored_pid}
    load = os.getloadavg()[0]
    commands = subprocess.run(
        ["/bin/ps", "-ww", "-axo", "pid=,ppid=,comm=,args="], check=True, timeout=5,
        capture_output=True, text=True,
    ).stdout.splitlines()
    processes = {}
    for line in commands:
        fields = line.split(maxsplit=3)
        if len(fields) < 3 or not all(field.isdecimal() for field in fields[:2]):
            continue
        pid, parent = map(int, fields[:2])
        executable = Path(fields[2]).name.lower()
        args = fields[3].split() if len(fields) == 4 else []
        processes[pid] = parent, executable, args

    child = ignored_pid
    while child in processes:
        parent = processes[child][0]
        if (parent <= 0 or parent in excluded or parent not in processes
                or processes[parent][1] not in ("uv", "uvx")):
            break
        excluded.add(parent)
        child = parent

    names = set()
    for pid, (_, executable, args) in processes.items():
        if pid in excluded or any(("/" + arg).endswith(("/vf_bench/cli.py", "/tools/bench"))
                                  or arg == "tools.vf_bench.cli" for arg in args):
            continue
        invoked = Path(args[0]).name.lower() if args else executable
        names.update((executable, invoked))
        if any(name.startswith("python") or name in ("uv", "uvx") for name in (executable, invoked)):
            for arg in args[1:]:
                if arg == "-c":
                    break
                if not arg.startswith("-"):
                    names.add(Path(arg).name.lower())
    return load, names


def competitors(names):
    exact = {"cargo", "rustc", "clang", "clang++", "inferd", "lossy_gate.py", "sd", "sd-cli"}
    prefixes = ("vesperforge", "llama-", "mflux", "vllm", "sglang", "native_", "omlx")
    return sorted(name for name in names if name in exact or name.startswith(prefixes))


def require_idle(max_load, *, ignored_pid=None, settle_s=0):
    deadline = time.monotonic() + settle_s if settle_s else None
    while True:
        load, names = dev_state(ignored_pid=ignored_pid)
        if competitors(names):
            raise HostBusy("Competing processes are running on the benchmark host")
        if load < max_load:
            return
        remaining = deadline - time.monotonic() if deadline is not None else 0
        if remaining <= 0:
            raise HostBusy("Host load exceeds the benchmark limit")
        time.sleep(min(5, remaining))


def read_omlx_agent(plist):
    try:
        settings = plistlib.loads(plist.read_bytes())
    except (plistlib.InvalidFileException, ExpatError) as error:
        raise ValueError("Invalid oMLX launch agent settings") from error
    if not isinstance(settings, dict):
        raise ValueError("Invalid oMLX launch agent settings")
    label = settings.get("Label", "")
    if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]*omlx[a-zA-Z0-9_.-]*", label, re.IGNORECASE):
        raise ValueError("The launch agent has no oMLX service label")
    args = settings.get("ProgramArguments", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("Invalid oMLX launch agent arguments")
    port = None
    for index, word in enumerate(args):
        if word == "--port":
            value = args[index + 1] if index + 1 < len(args) else ""
        elif word.startswith("--port="):
            value = word.removeprefix("--port=")
        else:
            continue
        if not value.isascii() or not value.isdecimal() or not 0 < int(value) <= 65535:
            raise ValueError("The oMLX launch agent has an invalid port")
        port = int(value)
    return plist, label, port


def omlx_launch_agents():
    configured = os.environ.get("VF_BENCH_OMLX_PLIST")
    if configured:
        return [read_omlx_agent(Path(configured).expanduser().resolve())]
    agents = []
    directory = Path.home() / "Library" / "LaunchAgents"
    for plist in sorted(directory.glob("*.plist")):
        if "omlx" not in plist.name.lower():
            continue
        try:
            agents.append(read_omlx_agent(plist))
        except (OSError, ValueError):
            continue
    return agents


def omlx_ports():
    ports = [port for _, _, port in omlx_launch_agents() if port is not None]
    return tuple(dict.fromkeys((*ports, 18027, 8000)))


def omlx_request(endpoint, *, status=False):
    connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=2)
    try:
        try:
            connection.connect()
        except ConnectionRefusedError:
            return None
        path = "/api/status" if status else endpoint.path or "/health"
        headers = {}
        api_key = os.environ.get("VF_BENCH_OMLX_API_KEY") if status else None
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            raise RuntimeError(f"Unknown oMLX state after HTTP {response.status} from {path}")
        if not status:
            return True
        try:
            return json.loads(response.read(2**20))
        except (ValueError, UnicodeError) as error:
            raise RuntimeError("oMLX returned invalid status data") from error
    except (OSError, http.client.HTTPException) as error:
        raise RuntimeError("Unknown oMLX state after an HTTP check error") from error
    finally:
        connection.close()


def online_omlx(url=None):
    configured = url if url is not None else os.environ.get("VF_BENCH_OMLX_URL")
    urls = [configured] if configured is not None else [
        f"http://127.0.0.1:{port}/health" for port in omlx_ports()
    ]
    online = []
    for candidate in urls:
        endpoint = urlsplit(candidate)
        if (endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1")
                or endpoint.username is not None or endpoint.query or endpoint.fragment):
            raise ValueError("Set the oMLX health endpoint to a loopback HTTP URL")
        if omlx_request(endpoint):
            online.append(endpoint)
    if len(online) > 1:
        raise HostBusy("Multiple oMLX endpoints are online. Set --omlx-url")
    return online[0] if online else None


def omlx_online(url=None):
    return online_omlx(url) is not None


def omlx_pid(endpoint):
    if endpoint is None:
        return None
    try:
        result = subprocess.run(
            ["/usr/sbin/lsof", "-nP", "-a", f"-iTCP:{endpoint.port or 80}", "-sTCP:LISTEN", "-t"],
            timeout=5, capture_output=True, text=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise HostBusy("Could not identify a single oMLX listener") from error
    pids = set(result.stdout.split())
    if (result.returncode or result.stderr or len(pids) != 1
            or not all(pid.isascii() and pid.isdecimal() and int(pid) > 0 for pid in pids)):
        raise HostBusy("Could not identify a single oMLX listener")
    return int(pids.pop())


def idle_omlx_status(endpoint, *, unloaded=False):
    status = omlx_request(endpoint, status=True)
    if not isinstance(status, dict):
        raise RuntimeError("Could not confirm that oMLX is idle")
    keys = ("active_requests", "waiting_requests", "models_loading")
    if unloaded:
        keys += ("models_loaded", "model_memory_used")
    counts = [status.get(key) for key in keys]
    if any(type(count) is not int or count < 0 for count in counts):
        raise RuntimeError("oMLX returned invalid activity counters")
    if any(counts[:3]):
        raise HostBusy("oMLX has active requests, waiting requests or models loading")
    if unloaded and any(counts[3:]):
        raise HostBusy("oMLX has loaded models or model memory in use")
    return status


class OmlxWatch:
    """Track a single online oMLX listener without changing its service state."""

    def __init__(self, url, endpoint, pid):
        self.url = url
        self.endpoint = endpoint
        self.pid = pid
        self.total, self.uptime, self.started = self.sample()

    def sample(self):
        if online_omlx(self.url) != self.endpoint or omlx_pid(self.endpoint) != self.pid:
            raise HostBusy("The tracked oMLX listener changed")
        _, names = dev_state(ignored_pid=self.pid)
        if any(name.startswith("omlx") for name in names):
            raise HostBusy("Another oMLX process is running")
        before = time.monotonic()
        status = idle_omlx_status(self.endpoint, unloaded=True)
        after = time.monotonic()
        if omlx_pid(self.endpoint) != self.pid:
            raise HostBusy("The tracked oMLX listener changed")
        uptime = status.get("uptime_seconds")
        total = status.get("total_requests")
        if (type(total) is not int or total < 0 or type(uptime) not in (int, float)
                or not math.isfinite(uptime) or uptime < 0):
            raise RuntimeError("oMLX returned invalid request totals or uptime")
        return total, uptime, (before - uptime, after - uptime)

    def check(self):
        total, uptime, started = self.sample()
        if total != self.total:
            raise HostBusy("The tracked oMLX request total changed")
        # Allow whole-second uptime rounding and small drift between the clocks.
        earliest = max(self.started[0], started[0])
        latest = min(self.started[1], started[1])
        if uptime < self.uptime or earliest > latest + 2.0:
            raise HostBusy("The tracked oMLX uptime changed unexpectedly")
        self.uptime = uptime


def launchctl(*args):
    return subprocess.run(
        ["/bin/launchctl", *args], timeout=10, capture_output=True, text=True
    )


def running_agent(service, pid):
    result = launchctl("print", service)
    if result.returncode or pid is None:
        return False
    lines = result.stdout.splitlines()
    if not lines or lines[0].strip() != f"{service} = {{":
        return False
    fields = []
    for line in lines[1:]:
        if line == "}":
            break
        if line.startswith((" ", "\t")) and line.strip():
            fields.append(line)
    else:
        return False
    if not fields:
        return False
    indent = min(len(line) - len(line.lstrip()) for line in fields)
    top = [line.strip().partition(" = ") for line in fields if len(line) - len(line.lstrip()) == indent]
    return ([value for name, _, value in top if name == "state"] == ["running"]
            and [value for name, _, value in top if name == "pid"] == [str(pid)])


class OmlxPauseGuard:
    @staticmethod
    def wait_for(endpoint, online):
        deadline = time.monotonic() + 10.0
        while True:
            if bool(omlx_request(endpoint)) == online:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("oMLX did not reach the requested state")
            time.sleep(0.2)

    @contextmanager
    def paused(self, url=None):
        endpoint = online_omlx(url)
        if endpoint is None:
            yield
            return

        pid = omlx_pid(endpoint)
        uid = os.getuid()
        owners = []
        for plist, label, _ in omlx_launch_agents():
            for domain in (f"gui/{uid}", f"user/{uid}"):
                if running_agent(f"{domain}/{label}", pid):
                    owners.append((plist, domain, label))
        if len(owners) != 1:
            yield OmlxWatch(url, endpoint, pid)
            return

        plist, domain, label = owners[0]
        service = f"{domain}/{label}"
        idle_omlx_status(endpoint)
        if omlx_pid(endpoint) != pid or not running_agent(service, pid):
            raise HostBusy("The oMLX listener or launch agent changed")
        if launchctl("bootout", service).returncode:
            raise RuntimeError("Could not pause the oMLX launch agent")
        try:
            self.wait_for(endpoint, False)
            yield
        finally:
            try:
                if not omlx_request(endpoint):
                    if launchctl("bootstrap", domain, str(plist)).returncode:
                        raise RuntimeError("Could not bootstrap oMLX")
                    self.wait_for(endpoint, True)
                if not running_agent(service, omlx_pid(endpoint)):
                    raise HostBusy("The oMLX launch agent does not own the listener during restoration")
            except HostBusy:
                raise
            except (RuntimeError, OSError, subprocess.SubprocessError) as error:
                raise RuntimeError("Could not restore the oMLX launch agent") from error
