#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BINARY=""
HARNESS_BIN=""
OUT_DIR="$REPO_ROOT/target/Vesperforge.app"
VERSION=""

usage() {
    cat <<'EOF'
Usage: tools/package-macos-app.sh [--binary PATH] [--harness-bin PATH] [--out DIR] [--version VER]

Assembles an unsigned macOS Vesperforge.app bundle with a valid Info.plist.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --binary)
            [ "$#" -ge 2 ] || { echo "missing value after --binary" >&2; exit 2; }
            BINARY="$2"
            shift 2
            ;;
        --harness-bin)
            [ "$#" -ge 2 ] || { echo "missing value after --harness-bin" >&2; exit 2; }
            HARNESS_BIN="$2"
            shift 2
            ;;
        --out)
            [ "$#" -ge 2 ] || { echo "missing value after --out" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        --version)
            [ "$#" -ge 2 ] || { echo "missing value after --version" >&2; exit 2; }
            VERSION="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "$VERSION" ]; then
    VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$REPO_ROOT/web/Cargo.toml" | head -n 1)"
fi
if [ -z "$VERSION" ]; then
    VERSION="0.0.0"
fi
if ! [[ "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]]; then
    echo "invalid --version (allowed [0-9A-Za-z._+-]): $VERSION" >&2
    exit 2
fi

OUT_TRIMMED="${OUT_DIR%/}"
OUT_BASE="$(basename "$OUT_TRIMMED")"
if [[ "$OUT_TRIMMED" != *.app ]] || [ "$OUT_BASE" = ".app" ] || [ -z "$OUT_TRIMMED" ]; then
    echo "refusing --out path that is not a named .app bundle: $OUT_DIR" >&2
    exit 2
fi
OUT_DIR="$OUT_TRIMMED"

if [ -z "$BINARY" ]; then
    cargo build --manifest-path "$REPO_ROOT/web/Cargo.toml" --profile desktop-release -p vf-desktop --locked
    BINARY="$REPO_ROOT/web/target/desktop-release/vf-desktop"
fi

if [ ! -f "$BINARY" ]; then
    echo "desktop binary not found: $BINARY" >&2
    exit 1
fi

if [ -n "$HARNESS_BIN" ] && [ ! -f "$HARNESS_BIN" ]; then
    echo "harness binary not found: $HARNESS_BIN" >&2
    exit 1
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/Contents/MacOS" "$OUT_DIR/Contents/Resources"

cp "$BINARY" "$OUT_DIR/Contents/MacOS/vf-desktop"
chmod 0755 "$OUT_DIR/Contents/MacOS/vf-desktop"

if [ -n "$HARNESS_BIN" ]; then
    cp "$HARNESS_BIN" "$OUT_DIR/Contents/MacOS/vesperforge-harness"
    chmod 0755 "$OUT_DIR/Contents/MacOS/vesperforge-harness"
fi

PLIST_PATH="$OUT_DIR/Contents/Info.plist"
cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Vesperforge</string>
    <key>CFBundleExecutable</key>
    <string>vf-desktop</string>
    <key>CFBundleIdentifier</key>
    <string>dev.vesperforge.desktop</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Vesperforge</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

if command -v plutil >/dev/null 2>&1; then
    plutil -lint "$PLIST_PATH"
fi

echo "packaged $OUT_DIR (version $VERSION)"
