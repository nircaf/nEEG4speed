#!/usr/bin/env bash
# Render film.py with two workers (EEVEE leaves cores idle; each worker needs ~6.5 GB with a software
# OpenGL driver): one renders forwards from frame 1, one backwards from frame 720, finished frames are
# skipped, so they meet in the middle. Then encode the MP4.
#   bash docs/video/blender/render_film.sh OUT_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/out}"
mkdir -p "$OUT"
for r in "1 720" "720 1"; do
  set -- $r
  xvfb-run -a -s "-screen 0 1920x1080x24" blender -b --python "$HERE/film.py" -- "$OUT" "$1" "$2" > "$OUT/log_$1.txt" 2>&1 &
done
wait
python3 "$HERE/overlay_captions.py" "$OUT"
ffmpeg -y -v error -framerate 24 -i "$OUT/c_%04d.png" -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart "$HERE/../neeg4speed-film.mp4"
echo "wrote $HERE/../neeg4speed-film.mp4"
