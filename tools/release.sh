#!/usr/bin/env bash
# Release helpers shared by `.github/workflows/release.yml` and local dry runs.
#
#   tools/release.sh mlx <dir>                  fetch pinned Apple MLX into <dir>/mlx
#   tools/release.sh package <version> <mlx> <out>
#                                               assemble, check and sign <out>/<name>/
#   tools/release.sh smoke <out>/<name>         run the relocated binaries
#   tools/release.sh archive <out>/<name>       write <name>.tar.gz and .sha256
set -euo pipefail

MLX_VERSION=0.32.5
MLX_WHEEL=mlx_metal-${MLX_VERSION}-py3-none-macosx_26_0_arm64.whl
MLX_WHEEL_SHA256=b63657c86bcdce634536717b2415464da7b944ef09134cb96e90b3dc8ad043eb
TARGET=aarch64-apple-darwin
BINARIES=(
  vesperforge
  vesperforge-serve
  vesperforge-image
  vesperforge-upscale
  vesperforge-bench
  vesperforge-check
  vesperforge-quality
  vesperforge-glm-teacher
  vesperforge-lossy-gate
)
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
  local file=$1 leak
  shift
  for leak in "$@"; do
    if otool -l "$file" | grep -F -- "$leak" >/dev/null; then
      die "$file: load commands mention $leak"
    fi
    if strings -a "$file" | grep -F -- "$leak" >/dev/null; then
      strings -a "$file" | grep -F -- "$leak" | head -5 >&2
      die "$file: strings mention $leak"
    fi
  done
}

package() {
  local version=$1 mlx=$2 out=$3
  local name=vesperforge-${version}-${TARGET}
  local root=$out/$name
  local leaks=("$HOME" "$PWD" "$mlx")
  [[ -n ${RUNNER_TEMP:-} ]] && leaks+=("$RUNNER_TEMP")
  rm -rf "$root"
  mkdir -p "$root/bin" "$root/lib" "$root/include/mlx/backend/metal/kernels"

  for binary in "${BINARIES[@]}"; do
    install -m 755 "target/release/$binary" "$root/bin/$binary"
  done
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
  for binary in "${BINARIES[@]}"; do
    local file=$root/bin/$binary rpaths
    otool -L "$file" | grep -F '@rpath/libmlx.dylib' >/dev/null \
      || die "$binary does not load @rpath/libmlx.dylib"
    rpaths=$(otool -l "$file" | awk '/cmd LC_RPATH/ { getline; getline; print $2 }')
    [[ $rpaths == "@executable_path/../lib" ]] \
      || die "$binary rpaths are not exactly @executable_path/../lib: $rpaths"
    check_paths "$file" "${leaks[@]}"
  done

  for file in "$root"/lib/*.dylib "$root"/bin/*; do
    codesign --force --sign - "$file"
  done
  echo "packaged $root"
}

smoke() {
  local root=$1
  for file in "${RUNTIME_METAL_HEADERS[@]}"; do
    [[ -f $root/$file ]] || die "missing bundled runtime Metal header $file"
  done
  for binary in vesperforge vesperforge-serve vesperforge-image vesperforge-upscale; do
    "$root/bin/$binary" --help >/dev/null || die "$binary --help failed"
  done
  for binary in vesperforge vesperforge-serve vesperforge-image vesperforge-upscale vesperforge-bench; do
    "$root/bin/$binary" --version >/dev/null || die "$binary --version failed"
  done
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

case "${1:-}" in
  mlx)     fetch_mlx "${2:?missing dir}" ;;
  package) package "${2:?missing version}" "${3:?missing mlx}" "${4:?missing out}" ;;
  smoke)   smoke "${2:?missing archive dir}" ;;
  archive) archive "${2:?missing archive dir}" ;;
  *)       die "usage: $0 {mlx|package|smoke|archive} ..." ;;
esac
