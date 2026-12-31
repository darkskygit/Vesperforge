#!/usr/bin/env python3
"""Validate workspace release versions and emit workflow outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tomllib

INHERITED_MANIFESTS = (
    "Cargo.toml",
    "crates/vf-cli/Cargo.toml",
    "crates/vf-serve/Cargo.toml",
    "crates/vf-harness-proto/Cargo.toml",
    "crates/vf-harness/Cargo.toml",
)
TARGET = "aarch64-apple-darwin"


def read_toml(root: Path, rel: str) -> dict:
    return tomllib.loads((root / rel).read_text(encoding="utf-8"))


def resolve_release_metadata(
    root: Path,
    tag: str = "",
    include_bindgen: bool = False,
) -> dict[str, str]:
    version = read_toml(root, "Cargo.toml")["workspace"]["package"]["version"]
    for rel in INHERITED_MANIFESTS:
        inherited = read_toml(root, rel)["package"].get("version")
        if not isinstance(inherited, dict) or inherited.get("workspace") is not True:
            raise SystemExit(f"{rel} must set package.version.workspace = true")

    versions = [version, read_toml(root, "web/Cargo.toml")["workspace"]["package"]["version"]]
    packages = read_toml(root, "web/Cargo.lock")["package"]
    for name in ("vf-web", "vf-harness-proto"):
        matches = [pkg["version"] for pkg in packages if pkg["name"] == name]
        if len(matches) != 1:
            raise SystemExit(f"expected one {name} entry in web/Cargo.lock, found {len(matches)}")
        versions.append(matches[0])

    if any(other != version for other in versions):
        raise SystemExit(f"release versions differ: {versions}")

    if tag and tag != f"v{version}":
        raise SystemExit(f"tag {tag} does not match version {version}")

    metadata = {"version": version}
    if include_bindgen:
        matches = [pkg["version"] for pkg in packages if pkg["name"] == "wasm-bindgen"]
        if len(matches) != 1:
            raise SystemExit(f"expected one wasm-bindgen entry in web/Cargo.lock, found {len(matches)}")
        metadata["bindgen"] = matches[0]
    metadata["name"] = f"vesperforge-{version}-{TARGET}"
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate release versions and emit outputs.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root directory")
    parser.add_argument(
        "--tag",
        default=os.environ.get("RELEASE_TAG", ""),
        help="Optional release tag to verify against the workspace version",
    )
    parser.add_argument(
        "--include-bindgen",
        action="store_true",
        help="Also resolve and emit the locked wasm-bindgen version",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="File to append key=value lines to (defaults to GITHUB_OUTPUT when set)",
    )
    args = parser.parse_args(argv)

    metadata = resolve_release_metadata(
        args.root,
        tag=args.tag,
        include_bindgen=args.include_bindgen,
    )
    lines = [f"{key}={value}" for key, value in metadata.items()]

    output_path = args.github_output
    if output_path is None and os.environ.get("GITHUB_OUTPUT"):
        output_path = Path(os.environ["GITHUB_OUTPUT"])

    if output_path is not None:
        with output_path.open("a", encoding="utf-8") as handle:
            for line in lines:
                print(line, file=handle)
    else:
        for line in lines:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
