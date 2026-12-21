#!/usr/bin/env python3
"""Check the Vesperforge release archive and its relocated harness."""

import argparse
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlencode, urlsplit

BINARY = "vesperforge-harness"
BINARIES = {"vesperforge", BINARY}
TIMEOUT = 15
ENDPOINT = ("--model", "fixture", "--base-url", "http://127.0.0.1:1/v1")
WASM_HEADER = b"\0asm\x01\0\0\0"
ASSETS = {
    "index.html": "text/html; charset=utf-8",
    "boot.js": "text/javascript; charset=utf-8",
    "assets/recovery-theme.css": "text/css; charset=utf-8",
    "assets/theme-tokens.json": "application/json; charset=utf-8",
    "pkg/vf_web.js": "text/javascript; charset=utf-8",
    "pkg/vf_web_bg.wasm": "application/wasm",
}
CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
    "connect-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'"
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unpack(archive, version, destination):
    root = f"vesperforge-{version}-aarch64-apple-darwin"
    check(archive.name == f"{root}.tar.gz", f"unexpected archive name: {archive.name}")
    digest = sha256(archive)
    checksum = archive.with_name(f"{archive.name}.sha256").read_text().split()
    check(checksum == [digest, archive.name], "archive checksum or checksum filename differs")
    executables = {f"bin/{binary}" for binary in BINARIES}
    documents = {"LICENSE", "THIRD_PARTY.md", "README.md"}
    libraries = {"lib/libmlx.dylib", "lib/libjaccl.dylib", "lib/mlx.metallib"}
    required_files = executables | documents | libraries
    library_licenses = {"lib/MLX-LICENSE", "lib/METAL-CPP-LICENSE"}
    headers = "include/mlx/backend/metal/kernels/"
    directories = {
        "", "bin", "lib", "include", "include/mlx", "include/mlx/backend",
        "include/mlx/backend/metal", headers.rstrip("/"),
    }
    with tarfile.open(archive, "r:gz") as package:
        seen = set()
        for member in package:
            name = member.name
            top, _, relative = name.partition("/")
            check(top == root and not {"", ".", ".."}.intersection(name.split("/"))
                  and "\\" not in name, f"invalid archive path: {name}")
            check(relative not in seen, f"duplicate archive entry: {name}")
            seen.add(relative)
            if relative in directories or (relative.startswith(headers) and member.isdir()):
                check(member.isdir(), f"expected directory: {name}")
            else:
                check(relative in required_files or relative in library_licenses
                      or (relative.startswith(headers) and relative.endswith(".h")),
                      f"unexpected archive entry: {name}")
                check(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.size > 0,
                      f"expected a regular, nonempty file: {name}")
                if relative in executables:
                    check(member.mode == 0o755, f"unexpected permissions: {name}")
                elif relative in documents:
                    check(member.mode == 0o644, f"unexpected permissions: {name}")
        missing = (required_files | {"", "bin", "lib"}) - seen
        check(not missing, f"incomplete archive, missing: {', '.join(sorted(missing))}")
        package.extractall(destination, filter="data")
    binary = destination / root / "bin" / BINARY
    if sys.platform == "darwin":
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--strict", binary], check=True, timeout=TIMEOUT
        )
    print(f"PASS relocated archive and SHA-256 {digest}")
    return binary


def rpc(child_args, calls, cwd, env):
    requests = [
        {"jsonrpc": "2.0", "id": index, "method": method, "params": params}
        for index, (method, params) in enumerate(calls, 1)
    ]
    result = subprocess.run(
        child_args, cwd=cwd, env=env, text=True,
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True, timeout=TIMEOUT, check=True,
    )
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    check(len(replies) == len(requests), f"unexpected RPC frames: {replies}")
    for reply, request in zip(replies, requests):
        check(reply.get("jsonrpc") == "2.0" and reply.get("id") == request["id"]
              and "result" in reply and "error" not in reply, f"unexpected RPC reply: {reply}")
    return [reply["result"] for reply in replies], result.stderr


def check_process_modes(binary, version, cwd, data, env):
    output = subprocess.run(
        [binary, "--version"], cwd=cwd, env=env, text=True,
        capture_output=True, timeout=TIMEOUT, check=True,
    )
    check(output.stdout == f"{BINARY} {version}\n" and not output.stderr, "wrong version output")
    (initialized, session), _ = rpc(
        [binary, "acp", *ENDPOINT, "--data-dir", data / "acp-data"],
        [
            ("initialize", {"protocolVersion": 1}),
            ("session/new", {"cwd": str(cwd), "mcpServers": []}),
        ],
        cwd, env,
    )
    check(initialized["protocolVersion"] == 1
          and initialized["agentInfo"]["name"] == BINARY, f"wrong ACP handshake: {initialized}")
    check(isinstance(session["sessionId"], str) and session["sessionId"], "missing ACP session ID")
    model = next(option for option in session["configOptions"] if option["id"] == "model")
    check(model["currentValue"] == "fixture"
          and [item["value"] for item in model["options"]] == ["fixture"], "wrong ACP model")

    plugin = cwd / "echo.js"
    plugin.write_text(
        """console.log("worker fixture");
exports.capabilities = {tools: ["fixture.echo"]};
exports.tools = [{name: "fixture.echo", description: "Echo", parameters: {type: "object"}}];
exports.invoke = (name, input) => ({content: input.value});
""",
        encoding="utf-8",
    )
    (worker, echo), stderr = rpc(
        [binary, "js-worker", "--timeout-ms", "1900", "--", plugin],
        [("initialize", {}), ("tool.invoke", {"name": "fixture.echo", "input": {"value": "hello"}})],
        cwd, env,
    )
    check(worker["tools"][0]["name"] == "fixture.echo" and echo["content"] == "hello", "worker echo failed")
    check(stderr == "worker fixture\n" * 2, "worker logs did not stay on stderr")
    print("PASS --version, ACP initialize and session/new, js-worker echo")


def listen_address(pipe):
    deadline = time.monotonic() + TIMEOUT
    log = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(pipe, selectors.EVENT_READ)
        while selector.select(max(0, deadline - time.monotonic())):
            chunk = os.read(pipe.fileno(), 4096)
            if not chunk:
                break
            log.extend(chunk)
            for line in log.splitlines(keepends=True):
                prefix = b"vesperforge-harness: listening on "
                if line.startswith(prefix) and line.endswith(b"\n"):
                    url = urlsplit(line.removeprefix(prefix).strip().decode("ascii"))
                    check(url.scheme == "http" and url.hostname == "127.0.0.1" and url.port,
                          f"invalid listen address: {url.geturl()}")
                    return url.hostname, url.port
    raise AssertionError(f"serve did not announce its address: {log.decode(errors='replace')}")


@contextmanager
def serve(binary, cwd, data, env, mode, *options):
    process = subprocess.Popen(
        [binary, "serve", *ENDPOINT, "--listen", "127.0.0.1:0",
         "--data-dir", data / f"{mode}-data", *options],
        cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        yield listen_address(process.stderr)
        check(process.poll() is None, f"serve exited during {mode} checks")
    finally:
        try:
            process.terminate()
            try:
                process.wait(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stderr.close()


def request(address, path, *, method="GET", status=200, body=None, **headers):
    connection = HTTPConnection(*address, timeout=TIMEOUT)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        check(response.status == status,
              f"{method} {path}: expected {status}, got {response.status}: {payload[:160]!r}")
        return response.headers, payload
    finally:
        connection.close()


def check_recovery(address, **credentials):
    _, page = request(address, "/recovery", **credentials)
    check(b"Harness recovery" in page and b"<script" not in page.lower(), "unexpected recovery HTML")
    headers, css = request(address, "/recovery/theme.css", **credentials)
    check(headers["Content-Type"] == "text/css; charset=utf-8" and css, "missing recovery CSS")


def check_assets(address, stage):
    for route in ["/", *(f"/{name}" for name in ASSETS)]:
        name = route.lstrip("/") or "index.html"
        headers, body = request(address, route)
        digest = sha256(stage / name)
        check(hashlib.sha256(body).hexdigest() == digest, f"{route}: asset SHA-256 differs")
        check(headers["Content-Type"] == ASSETS[name], f"{route}: wrong content type")
        check(headers["Content-Security-Policy"] == (CSP if name == "index.html" else None),
              f"{route}: wrong CSP")
        check(headers["X-Content-Type-Options"] == "nosniff"
              and headers["Referrer-Policy"] == "no-referrer", f"{route}: missing safety headers")
        if name == "pkg/vf_web_bg.wasm":
            check(body.startswith(WASM_HEADER), "invalid served Wasm header")
        etag = f'"{digest}"'
        check(headers["ETag"] == etag and headers["Cache-Control"] == "no-cache",
              f"{route}: wrong cache validators")
        cached, payload = request(address, route, status=304, **{"If-None-Match": etag})
        check(not payload and cached["ETag"] == etag and cached["Cache-Control"] == "no-cache",
              f"{route}: invalid 304 response")
        request(address, route, status=304, **{"If-None-Match": f'"unrelated,tag", W/{etag}'})
        print(f"PASS {route} SHA-256 {digest}, MIME, security headers and 304")
    request(address, "/boot.js", **{"If-None-Match": '"different"'})
    request(address, "/boot.js", method="HEAD", status=304, **{"If-None-Match": "*"})
    check_recovery(address)


def check_builtin_studio(address):
    _, body = request(address, "/v1/settings")
    plugins = json.loads(body)["global_plugins"]
    check(any(row["plugin_id"] == "image-studio" and row["origin"] == "user_global"
              and row["enabled"] and len(row["content_hash"] or "") == 64 for row in plugins),
          f"relocated harness did not load Image Studio: {plugins}")
    print("PASS relocated harness loads built-in Image Studio")


def check_directory(address, directory, cwd):
    _, body = request(address, "/")
    check(body == b"explicit fixture", "explicit web directory lost precedence")
    (directory / "index.html").write_text("edited fixture", encoding="utf-8")
    _, body = request(address, "/index.html")
    check(body == b"edited fixture", "explicit directory was not read live")
    (directory / "boot.js").symlink_to(cwd / "outside.txt")
    for path in ("/boot.js", "/pkg/vf_web_bg.wasm", "/assets/theme-tokens.json", "/unknown",
                 "/assets/..%2Foutside.txt"):
        request(address, path, status=404)
    check_recovery(address)
    print("PASS explicit directory precedence, live edits and missing files")


def check_token(address, token, stage):
    bearer = {"Authorization": f"Bearer {token}"}
    for path in ("/", "/index.html", "/boot.js", "/assets/recovery-theme.css",
                 "/assets/theme-tokens.json", "/pkg/vf_web.js", "/pkg/vf_web_bg.wasm",
                 "/recovery", "/recovery/theme.css"):
        request(address, path, status=401, **{"If-None-Match": "*"})
    _, login = request(address, "/", status=401, Accept="text/html")
    check(b"Sign in" in login and b'action="/auth/token"' in login, "missing browser sign-in")
    _, wasm = request(address, "/pkg/vf_web_bg.wasm", **bearer)
    check(hashlib.sha256(wasm).hexdigest() == sha256(stage / "pkg/vf_web_bg.wasm"),
          "bearer did not authorize the embedded Wasm")
    request(address, "/pkg/vf_web_bg.wasm", status=304, **bearer, **{"If-None-Match": "*"})
    headers, _ = request(
        address, "/auth/token", method="POST", status=303,
        body=urlencode({"token": token, "next": "/"}),
        **{"Content-Type": "application/x-www-form-urlencoded",
           "Origin": f"http://{address[0]}:{address[1]}"},
    )
    cookie = headers["Set-Cookie"]
    check(headers["Location"] == "/" and cookie.startswith("vf_session=")
          and "HttpOnly" in cookie and "SameSite=Strict" in cookie, "wrong session cookie")
    credentials = {"Cookie": cookie.split(";", 1)[0]}
    _, page = request(address, "/", **credentials)
    check(hashlib.sha256(page).hexdigest() == sha256(stage / "index.html"),
          "session cookie did not authorize the embedded index")
    check_recovery(address, **credentials)
    cleared, _ = request(
        address, "/auth/logout", method="POST", status=303,
        Origin=f"http://{address[0]}:{address[1]}", **credentials,
    )
    check(cleared["Location"] == "/recovery" and
          cleared["Set-Cookie"] == "vf_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0",
          "sign-out did not clear the session cookie")
    request(address, "/pkg/vf_web_bg.wasm", status=401, **credentials, **{"If-None-Match": "*"})
    request(address, "/pkg/vf_web_bg.wasm", status=304, **bearer, **{"If-None-Match": "*"})
    print("PASS token guard, sign-in, bearer, cookie, sign-out and authenticated 304")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--web-stage", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="vf-harness-smoke-") as temporary:
        root = Path(temporary).resolve()
        binary = unpack(args.archive, args.version, root)
        home, cwd, data = root / "home", root / "cwd", root / "data"
        home.mkdir()
        cwd.mkdir()
        data.mkdir()
        env = {"HOME": str(home), "TMPDIR": str(root), "PATH": os.defpath}
        check_process_modes(binary, args.version, cwd, data, env)
        (cwd / "web").mkdir()
        (cwd / "web/index.html").write_text("untrusted cwd fixture", encoding="utf-8")
        with serve(binary, cwd, data, env, "embedded") as address:
            check_assets(address, args.web_stage)
            check_builtin_studio(address)
        print("PASS embedded shell ignores cwd/web and Recovery remains available")

        directory = cwd / "explicit"
        (directory / "assets/theme-tokens.json").mkdir(parents=True)
        (directory / "index.html").write_text("explicit fixture", encoding="utf-8")
        (cwd / "outside.txt").write_text("outside fixture", encoding="utf-8")
        with serve(binary, cwd, data, env, "explicit", "--web-dir", directory) as address:
            check_directory(address, directory, cwd)

        token = "harness-release-fixture"
        with serve(binary, cwd, data, dict(env, VF_HARNESS_TOKEN=token), "token") as address:
            check_token(address, token, args.web_stage)


if __name__ == "__main__":
    main()
