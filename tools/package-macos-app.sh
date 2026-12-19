#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BINARY=""
HARNESS_BIN=""
OUT_DIR="$REPO_ROOT/target/Vesperforge.app"
VERSION=""
MAKE_DMG=0
DMG_OUT=""
DMG_OUT_SET=0

usage() {
    cat <<'EOF'
Usage: tools/package-macos-app.sh [--binary PATH] [--harness-bin PATH] [--out DIR] [--version VER] [--dmg] [--dmg-out PATH]

Assembles an unsigned macOS Vesperforge.app bundle with a valid Info.plist and optionally packs an unsigned UDZO DMG.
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
        --dmg)
            MAKE_DMG=1
            shift
            ;;
        --dmg-out)
            [ "$#" -ge 2 ] || { echo "missing value after --dmg-out" >&2; exit 2; }
            MAKE_DMG=1
            DMG_OUT="$2"
            DMG_OUT_SET=1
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

if [ "$MAKE_DMG" -eq 1 ]; then
    if [ "$DMG_OUT_SET" -eq 0 ]; then
        DMG_OUT="${OUT_DIR%.app}.dmg"
    fi
    if [ -z "$DMG_OUT" ] || [[ "$DMG_OUT" == */ ]] || [ -d "$DMG_OUT" ]; then
        echo "refusing invalid --dmg-out path: $DMG_OUT" >&2
        exit 2
    fi
    DMG_BASE="$(basename "$DMG_OUT")"
    if [[ "$DMG_OUT" != *.dmg ]] || [ "$DMG_BASE" = ".dmg" ]; then
        echo "refusing --dmg-out path that is not a named .dmg file: $DMG_OUT" >&2
        exit 2
    fi
    if ! command -v hdiutil >/dev/null 2>&1; then
        echo "hdiutil is required to build a DMG" >&2
        exit 1
    fi
fi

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
    <key>CFBundleURLTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeRole</key>
            <string>Editor</string>
            <key>CFBundleURLName</key>
            <string>dev.vesperforge.desktop.url</string>
            <key>CFBundleURLSchemes</key>
            <array>
                <string>vesperforge</string>
            </array>
        </dict>
    </array>
    <key>LSMinimumSystemVersion</key>
    <string>26.2</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

if command -v plutil >/dev/null 2>&1; then
    plutil -lint "$PLIST_PATH"
fi

echo "packaged $OUT_DIR (version $VERSION)"

if [ "$MAKE_DMG" -eq 1 ]; then
    mkdir -p "$(dirname "$DMG_OUT")"
    STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/vf-dmg.XXXXXX")"
    TMP_DMG="${DMG_OUT}.tmp.$$.dmg"
    trap 'rm -rf "$STAGE_DIR" "$TMP_DMG"' EXIT
    cp -R "$OUT_DIR" "$STAGE_DIR/$(basename "$OUT_DIR")"
    ln -s /Applications "$STAGE_DIR/Applications"
    hdiutil create -volname "Vesperforge" -srcfolder "$STAGE_DIR" -ov -format UDZO "$TMP_DMG" >/dev/null
    hdiutil verify "$TMP_DMG" >/dev/null
    mv -f "$TMP_DMG" "$DMG_OUT"
    echo "packaged $DMG_OUT (version $VERSION)"
fi
