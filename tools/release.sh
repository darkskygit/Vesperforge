#!/usr/bin/env bash
# Release helpers shared by `.github/workflows/release.yml` and local dry runs.
#
#   tools/release.sh mlx <dir>                  fetch pinned Apple MLX into <dir>/mlx
#   tools/release.sh package <version> <mlx> <out> [harness-binary]
#                                               assemble, check and sign <out>/<name>/
#   tools/release.sh smoke <out>/<name>         run the relocated binaries
#   tools/release.sh archive <out>/<name>       write <name>.tar.gz and .sha256
#   tools/release.sh stage-harness-web <bindgen-output> <new-stage>
set -euo pipefail

MLX_VERSION=0.32.5
MLX_WHEEL=mlx_metal-${MLX_VERSION}-py3-none-macosx_26_0_arm64.whl
MLX_WHEEL_SHA256=b63657c86bcdce634536717b2415464da7b944ef09134cb96e90b3dc8ad043eb
TARGET=aarch64-apple-darwin
ENGINE_BINARIES=(vesperforge)
RUNTIME_METAL_HEADERS=(
  include/mlx/backend/metal/kernels/steel/gemm/nax.h
  include/mlx/backend/metal/kernels/unary_ops.h
  include/mlx/backend/metal/kernels/binary_ops.h
)

die() { echo "error: $*" >&2; exit 1; }

fetch_mlx() {
  local dir=$1
  mkdir -p "$dir"
  python3 -m pip download --quiet --disable-pip-version-check --no-deps --only-binary=:all: \
    --platform macosx_26_0_arm64 --python-version 3.12 \
    "mlx-metal==${MLX_VERSION}" -d "$dir/wheel"
  local wheel=$dir/wheel/$MLX_WHEEL
  [[ -f $wheel ]] || die "missing $MLX_WHEEL"
  echo "${MLX_WHEEL_SHA256}  ${wheel}" | shasum -a 256 -c -
  unzip -q -o "$wheel" 'mlx/*' 'mlx_metal-*/licenses/*' -d "$dir"
  for file in include/mlx/mlx.h include/metal_cpp/Metal/Metal.hpp \
    lib/libmlx.dylib lib/libjaccl.dylib lib/mlx.metallib \
    "${RUNTIME_METAL_HEADERS[@]}"; do
    [[ -f $dir/mlx/$file ]] || die "MLX wheel lacks $file"
  done
  cp "$dir"/mlx_metal-*/licenses/LICENSE "$dir/mlx/LICENSE"
  echo "MLX ${MLX_VERSION} at $dir/mlx"
}

# Fails if any load command or string names a build-machine path.
check_paths() {
  local file=$1 leak load_commands
  shift
  load_commands=$(otool -l "$file" | tail -n +2)
  for leak in "$@"; do
    if grep -F -- "$leak" <<< "$load_commands" >/dev/null; then
      die "$file: load commands mention $leak"
    fi
    if strings -a "$file" | grep -F -- "$leak" >/dev/null; then
      strings -a "$file" | grep -F -- "$leak" | head -5 >&2
      die "$file: strings mention $leak"
    fi
  done
}

check_minimum_macos() {
  local file=$1 load_commands=$2 minos
  minos=$(awk '/cmd LC_BUILD_VERSION/ { in_version = 1 } in_version && $1 == "minos" { print $2; exit }' <<< "$load_commands")
  [[ $minos == 26.2 ]] || die "$file: expected minimum macOS version 26.2, got $minos"
}

package() {
  local version=$1 mlx=$2 out=$3 harness=${4:-target/release/vesperforge-harness}
  [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "invalid release version: $version"
  [[ -f $harness && ! -L $harness && -x $harness ]] \
    || die "expected a regular harness executable at $harness"
  local name=vesperforge-${version}-${TARGET}
  local root=$out/$name
  local binary file load_commands rpaths
  local leaks=("$HOME" "$PWD" "$mlx")
  [[ -n ${RUNNER_TEMP:-} ]] && leaks+=("$RUNNER_TEMP")
  rm -rf "$root"
  mkdir -p "$root/bin" "$root/lib" "$root/include/mlx/backend/metal/kernels"

  for binary in "${ENGINE_BINARIES[@]}"; do
    install -m 755 "target/release/$binary" "$root/bin/$binary"
  done
  install -m 755 "$harness" "$root/bin/vesperforge-harness"
  install -m 755 "$mlx/lib/libmlx.dylib" "$mlx/lib/libjaccl.dylib" "$root/lib/"
  install -m 644 "$mlx/lib/mlx.metallib" "$root/lib/"
  for file in "${RUNTIME_METAL_HEADERS[@]}"; do
    [[ -f $mlx/$file ]] || die "MLX root lacks $file"
  done
  (cd "$mlx/include/mlx/backend/metal/kernels" && find . -type f -name '*.h' -print0) \
    | while IFS= read -r -d '' rel; do
        rel=${rel#./}
        install -d "$root/include/mlx/backend/metal/kernels/$(dirname "$rel")"
        install -m 644 "$mlx/include/mlx/backend/metal/kernels/$rel" \
          "$root/include/mlx/backend/metal/kernels/$rel"
      done
  install -m 644 "$mlx/LICENSE" "$root/lib/MLX-LICENSE"
  install -m 644 "$mlx/include/metal_cpp/LICENSE.txt" "$root/lib/METAL-CPP-LICENSE"
  install -m 644 LICENSE THIRD_PARTY.md README.md "$root/"

  [[ $(otool -D "$root/lib/libmlx.dylib" | tail -1) == "@rpath/libmlx.dylib" ]] \
    || die "libmlx.dylib install name is not @rpath/libmlx.dylib"
  for binary in "${ENGINE_BINARIES[@]}"; do
    file=$root/bin/$binary
    otool -L "$file" | awk '$1 == "@rpath/libmlx.dylib" { found = 1 } END { exit !found }' \
      || die "$binary does not load @rpath/libmlx.dylib"
    load_commands=$(otool -l "$file")
    rpaths=$(awk '/cmd LC_RPATH/ { getline; getline; print $2 }' <<< "$load_commands")
    [[ $rpaths == "@executable_path/../lib" ]] \
      || die "$binary rpaths are not exactly @executable_path/../lib: $rpaths"
    check_minimum_macos "$file" "$load_commands"
    check_paths "$file" "${leaks[@]}"
  done
  check_harness "$root/bin/vesperforge-harness" "${leaks[@]}" \
    /opt/homebrew/ /usr/local/Cellar/ /usr/local/opt/

  for file in "$root"/lib/*.dylib "$root"/bin/*; do
    codesign --force --sign - "$file"
    codesign --verify --strict "$file"
  done
  echo "packaged $root"
}

check_harness() {
  local file=$1 load_commands dependencies
  shift
  [[ $(lipo -archs "$file") == arm64 ]] || die "harness must be arm64"
  load_commands=$(otool -l "$file")
  if grep -F 'cmd LC_RPATH' <<< "$load_commands" >/dev/null; then
    die "unexpected harness rpath"
  fi
  check_minimum_macos "$file" "$load_commands"
  dependencies=$(otool -L "$file")
  if awk 'NR > 1 && ($1 !~ /^\/(usr\/lib|System\/Library)\// || $1 ~ /\/libmlx\.dylib$/) {
    invalid = 1
    print
  } END { exit !invalid }' <<< "$dependencies"; then
    die "harness loads a non-system library"
  fi
  check_paths "$file" "$@"
}

smoke() {
  local root=$1 file binary subcommand
  for file in "${RUNTIME_METAL_HEADERS[@]}"; do
    [[ -f $root/$file ]] || die "missing bundled runtime Metal header $file"
  done
  for binary in "${ENGINE_BINARIES[@]}" vesperforge-harness; do
    "$root/bin/$binary" --help >/dev/null || die "$binary --help failed"
    "$root/bin/$binary" --version >/dev/null || die "$binary --version failed"
  done
  local expected_bins actual_bins bin_dir
  expected_bins=$'vesperforge\nvesperforge-harness'
  for bin_dir in "$root/bin" "$root/libexec/bin"; do
    [[ $bin_dir == "$root/bin" || -d $bin_dir ]] || continue
    [[ -d $bin_dir ]] || die "missing binary directory $bin_dir"
    actual_bins=$(find "$bin_dir" -mindepth 1 -maxdepth 1 -exec basename {} \; | LC_ALL=C sort)
    [[ $actual_bins == "$expected_bins" ]] \
      || die "$bin_dir must contain only vesperforge and vesperforge-harness, got: ${actual_bins//$'\n'/, }"
    for binary in vesperforge vesperforge-harness; do
      [[ -x $bin_dir/$binary ]] || die "$bin_dir/$binary is not executable"
    done
  done
  for subcommand in serve image upscale; do
    "$root/bin/vesperforge" "$subcommand" --help >/dev/null || die "vesperforge $subcommand --help failed"
    "$root/bin/vesperforge" "$subcommand" --version >/dev/null || die "vesperforge $subcommand --version failed"
  done
  "$root/bin/vesperforge" probe --list >/dev/null || die "vesperforge probe --list failed"
  # One small case runs a worker through the check and the report.
  local probe_dir
  probe_dir=$(mktemp -d)
  "$root/bin/vesperforge" probe --only hw.sched.sync.v1 --out "$probe_dir/probe.json" >/dev/null \
    || die "vesperforge probe --only hw.sched.sync.v1 failed"
  grep -F '"status": "ok"' "$probe_dir/probe.json" >/dev/null || die "the probe smoke case did not pass"
  rm -rf "$probe_dir"
  DYLD_PRINT_LIBRARIES=1 "$root/bin/vesperforge" --version 2>&1 \
    | grep -F "lib/libmlx.dylib" || die "vesperforge did not load bundled libmlx.dylib"
  echo "smoke ok"
}

archive() {
  local root=${1%/}
  local parent base
  parent=$(dirname "$root")
  base=$(basename "$root")
  COPYFILE_DISABLE=1 tar -C "$parent" -czf "${root}.tar.gz" "$base"
  (cd "$parent" && shasum -a 256 "${base}.tar.gz" | tee "${base}.tar.gz.sha256")
  ls -lh "${root}.tar.gz"
}


stage_harness_web() {
  python3 - "$1" "$2" <<'PYTHON'
import json
from pathlib import Path
import shutil
import sys

generated, stage = map(Path, sys.argv[1:])
sources = {
    name: Path("web") / name
    for name in (
        "index.html", "boot.js", "assets/recovery-theme.css", "assets/theme-tokens.json"
    )
}
sources.update({
    "pkg/vf_web.js": generated / "vf_web.js",
    "pkg/vf_web_bg.wasm": generated / "vf_web_bg.wasm",
})


def stage_web():
    for source in sources.values():
        if source.is_symlink() or source.parent.is_symlink():
            raise ValueError(f"symbolic link in source path: {source}")
        if not source.is_file() or not source.stat().st_size:
            raise ValueError(f"missing or empty asset: {source}")

    json.loads(Path("web/assets/theme-tokens.json").read_bytes())
    with (generated / "vf_web_bg.wasm").open("rb") as wasm:
        if wasm.read(8) != b"\0asm\x01\0\0\0":
            raise ValueError("invalid Wasm header")
    if "vf_web_bg.wasm" not in (generated / "vf_web.js").read_text(encoding="utf-8"):
        raise ValueError("generated JavaScript must load the adjacent Wasm")

    stage.mkdir()
    for name, source in sources.items():
        target = stage / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)


try:
    stage_web()
except (OSError, ValueError) as error:
    sys.exit(f"error: {error}")
PYTHON
}

case "${1:-}" in
  mlx)     fetch_mlx "${2:?missing dir}" ;;
  package) package "${2:?missing version}" "${3:?missing mlx}" "${4:?missing out}" "${5:-}" ;;
  smoke)   smoke "${2:?missing archive dir}" ;;
  archive) archive "${2:?missing archive dir}" ;;
  stage-harness-web) stage_harness_web "${2:?missing bindgen output}" "${3:?missing staging directory}" ;;
  *)       die "usage: $0 {mlx|package|smoke|archive|stage-harness-web} ..." ;;
esac
