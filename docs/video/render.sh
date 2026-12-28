#!/usr/bin/env bash
# Render the explainer in four parallel parts and join them (1920x1080, 30 fps).
#   bash docs/video/render.sh [media_dir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MEDIA="${1:-$HERE/media}"
for p in Part1 Part2 Part3 Part4; do
  manim -r 1920,1080 --frame_rate 30 --media_dir "$MEDIA" --disable_caching "$HERE/explainer.py" "$p" > "$MEDIA.$p.log" 2>&1 &
done
wait
DIR="$MEDIA/videos/explainer/1080p30"
printf "file '%s'\n" "$DIR/Part1.mp4" "$DIR/Part2.mp4" "$DIR/Part3.mp4" "$DIR/Part4.mp4" > "$MEDIA/parts.txt"
ffmpeg -y -v error -f concat -safe 0 -i "$MEDIA/parts.txt" -c copy "$HERE/neeg4speed-explainer.mp4"
echo "wrote $HERE/neeg4speed-explainer.mp4"
