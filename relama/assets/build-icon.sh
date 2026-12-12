#!/bin/sh
# Regenerate relama.ico from relama.svg (Windows exe icon, seven sizes: 16/24/32/48/64/128/256).
#
# Dependencies: brew install librsvg imagemagick
# Usage: cd relama && sh assets/build-icon.sh
#
# The correct order for changing the logo:
#   1. Edit the two inline SVGs in src/web/index.html (h1 + favicon; the paths must match)
#   2. Extract the favicon's data URI and overwrite assets/relama.svg with it (or edit the svg by hand)
#   3. Run this script to regenerate the ico
#   4. cargo zigbuild --release --target x86_64-pc-windows-gnu (build.rs embeds the ico into the exe)
#
# Small-size special case: at 16px the central glyph is dropped — at that size it blurs into a blob of gold dots,
# and keeping only the relay loop + the two gold dots is actually more recognizable (the full logo is kept from 24px up).

set -eu

cd "$(dirname "$0")"
svg=relama.svg

command -v rsvg-convert >/dev/null || { echo "rsvg-convert not found: brew install librsvg" >&2; exit 1; }
command -v magick >/dev/null || { echo "magick not found: brew install imagemagick" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# 16px variant: strip the path of the central glyph (starts at M11.55, ends with translate(0 -0.7))
python3 - "$svg" "$tmp/mini.svg" <<'EOF'
import re, sys, pathlib
src = pathlib.Path(sys.argv[1]).read_text()
mini = re.sub(r"<path d='M11\.55.*?</svg>", "</svg>", src, flags=re.S)
assert "M11.55" not in mini, "failed to strip the glyph path; check whether the svg changed"
pathlib.Path(sys.argv[2]).write_text(mini)
EOF

for s in 16 24 32 48 64 128 256; do
  src=$svg
  [ "$s" = 16 ] && src=$tmp/mini.svg
  rsvg-convert -w "$s" -h "$s" "$src" -o "$tmp/$s.png"
done

magick "$tmp"/16.png "$tmp"/24.png "$tmp"/32.png "$tmp"/48.png \
       "$tmp"/64.png "$tmp"/128.png "$tmp"/256.png relama.ico

echo "relama.ico generated ($(wc -c < relama.ico | tr -d ' ') bytes)"