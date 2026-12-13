#!/usr/bin/env bash
# One-click Windows build: cross-compile → package the distribution zip into relama/dist/
# Usage: ./build-win.sh
set -euo pipefail
cd "$(dirname "$0")"

VERSION="$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)"

cargo zigbuild --release --target x86_64-pc-windows-gnu

ROOT="$(cd .. && pwd)"
DIST="dist"
mkdir -p "$DIST"

# Distribution zip: exe + config + jinja template, laid out flat (-j drops directory prefixes)
cp target/x86_64-pc-windows-gnu/release/relama.exe "$DIST/relama.exe"
zip -j "$DIST/relama-${VERSION}-win-x64.zip" \
    "$DIST/relama.exe" \
    "$ROOT/relama.yaml" \
    "$ROOT/templates/qwen4-chat-template-tool-reference.jinja"

echo "✅ dist/relama.exe updated, dist/relama-${VERSION}-win-x64.zip repacked"