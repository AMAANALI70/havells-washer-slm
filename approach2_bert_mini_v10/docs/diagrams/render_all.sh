#!/usr/bin/env sh
# Regenerate the Excalidraw scenes and render them to SVG with the official Excalidraw CLI.
# Needs Node.js 22+ and a local Chrome/Chromium/Edge/Firefox (https://github.com/excalidraw/cli).
set -e
cd "$(dirname "$0")"
python generate_diagrams.py
for scene in *.excalidraw; do
  npx -y @excalidraw/cli render "$scene" --out "${scene%.excalidraw}.svg"
done
