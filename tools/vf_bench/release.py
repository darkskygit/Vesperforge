"""Download and check portable release archives."""

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import mmap
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid


RELEASE_TAG = re.compile(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
SHA256 = re.compile(r"[0-9a-f]{64}")
ASSETS = "https://github.com/darkskygit/Vesperforge/releases/download"
MARKER = ".vf-bench-owned"


def validate_release(tag, expected):
    if not RELEASE_TAG.fullmatch(tag):
        raise ValueError("Release must use vX.Y.Z format")
    if expected is not None and not SHA256.fullmatch(expected):
        raise ValueError("Expected tarball SHA-256 must contain 64 hexadecimal digits")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_model_file(path):
    if sys.platform != "darwin":
        return sha256_file(path)

    import fcntl

    digest = hashlib.sha256()
    block_size = 1024 * 1024
    alignment = 16 * 1024
    with path.open("rb", buffering=0) as source, mmap.mmap(-1, block_size + alignment) as storage:
        fd = source.fileno()
        fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
        remaining = os.fstat(fd).st_size
        address = ctypes.addressof(ctypes.c_char.from_buffer(storage))
        start = (-address) % alignment
        with memoryview(storage)[start:start + block_size] as buffer:
            while remaining:
                # Keep the read size aligned at EOF and hash only the bytes returned.
                count = source.readinto(buffer)
                if count != min(block_size, remaining):
                    raise OSError(errno.EIO, "Short read while hashing a model file", path)
                digest.update(buffer[:count])
                remaining -= count
    return digest.hexdigest()


def clean_env():
    return {
        key: value for key, value in os.environ.items()
        if not key.startswith(("VESPERFORGE_", "DYLD_", "MLX_", "METAL_", "MTL_"))
        and key != "VF_BENCH_OMLX_API_KEY"
    }


@contextmanager
def owned_directory(parent, prefix, *, keep=False, failure_log=None):
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=parent.resolve()))
    token = uuid.uuid4().hex
    marker = directory / MARKER
    marker.write_text(token, encoding="ascii")
    identity = directory.stat()
    succeeded = False
    try:
        yield directory
        succeeded = True
    finally:
        preserve = keep if succeeded else failure_log is not None and (directory / failure_log).is_file()
        if not preserve:
            current = directory.lstat()
            if (directory.is_symlink() or marker.is_symlink() or not marker.is_file()
                    or not os.path.samestat(identity, current)
                    or marker.read_text(encoding="ascii") != token):
                raise RuntimeError("Benchmark scratch ownership check failed")
            shutil.rmtree(directory)


def download(url, path):
    fd, name = tempfile.mkstemp(prefix=".download-", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        result = subprocess.run(
            ["/usr/bin/curl", "--disable", "--fail", "--silent", "--show-error", "--location",
             "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15",
             "--max-time", "300", "--output", str(temporary), url],
            capture_output=True, timeout=310,
        )
        if result.returncode:
            raise RuntimeError(f"Release download failed with curl exit code {result.returncode}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def extract(archive, destination, root_name):
    seen = set()
    with tarfile.open(archive, mode="r:gz") as source:
        for item in source:
            path = PurePosixPath(item.name)
            if (path.is_absolute() or not path.parts or path.parts[0] != root_name
                    or ".." in path.parts or path in seen or not (item.isdir() or item.isfile())
                    or item.issparse()):
                raise ValueError("Archive contains an unsafe or duplicate member")
            seen.add(path)
            target = destination.joinpath(*path.parts)
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(item) as stream, target.open("xb") as output:
                    shutil.copyfileobj(stream, output)
                target.chmod(0o755 if item.mode & 0o111 else 0o644)


def release_binary(root, image):
    # Remove the v0.0.55 layout when updating the v0.0.56 release.
    legacy = root / "bin/vesperforge-image"
    return legacy if image and legacy.is_file() else root / "bin/vesperforge"


@dataclass(frozen=True)
class Release:
    root: Path
    tarball_sha256: str
    binary_sha256: str
    version: str

    def binary(self, image):
        return release_binary(self.root, image)


def fetch_release(tag, expected, destination, *, image=False, cache=None):
    validate_release(tag, expected)
    root_name = f"vesperforge-{tag[1:]}-aarch64-apple-darwin"
    archive_name = root_name + ".tar.gz"
    archive = destination / archive_name
    checksum = destination / (archive_name + ".sha256")
    # Check the cached archive again and extract into this run's private directory.
    for path in (checksum, archive):
        if cache is None:
            download(f"{ASSETS}/{tag}/{path.name}", path)
        else:
            cached_path = cache / path.name
            if cached_path.is_symlink():
                raise ValueError(f"Release cache contains a symbolic link at {cached_path}")
            if not cached_path.is_file():
                raise FileNotFoundError(errno.ENOENT, "Release cache file is missing", str(cached_path))
            shutil.copyfile(cached_path, path)
    with checksum.open(encoding="ascii") as source:
        fields = source.read(1024).split()
        extra = source.read(1)
    if (extra or len(fields) not in (1, 2) or not SHA256.fullmatch(fields[0].lower())
            or len(fields) == 2 and fields[1].removeprefix("*") != archive_name):
        raise ValueError("Release checksum file is invalid")
    tar_sha = sha256_file(archive)
    if tar_sha != fields[0].lower() or expected is not None and tar_sha != expected:
        raise ValueError("Release archive SHA-256 does not match")

    extract(archive, destination, root_name)
    root = destination / root_name
    required = ["bin/vesperforge", "lib/libmlx.dylib", "lib/libjaccl.dylib", "lib/mlx.metallib"]
    measured = release_binary(root, image)
    if not all(path.is_file() and path.stat().st_size for path in (measured, *(root / name for name in required))):
        raise ValueError("Release archive is missing required runtime files")
    binary = root / "bin/vesperforge"
    result = subprocess.run(
        [str(binary), "--version"], env=clean_env(), check=True, timeout=15,
        capture_output=True, text=True,
    )
    version = result.stdout.strip()
    if version != f"vesperforge {tag[1:]}":
        raise ValueError("Release binary version does not match the tag")
    return Release(root, tar_sha, sha256_file(measured), version)
