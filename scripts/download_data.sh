#!/usr/bin/env bash
# Download CVOD01 datasets (SeaShips(7000), MODS, optionally MODD2) into DATA_DIR.
# Usage:  bash download_data.sh [DATA_DIR]            # SeaShips + MODS
#         WITH_MODD2=1 bash download_data.sh [DATA_DIR] # also MODD2 (rectified)
# Resumable: re-run after an interruption and it continues where it stopped.
set -euo pipefail

DATA_DIR="${1:-data}"
RAW="$DATA_DIR/raw"
EXT="$DATA_DIR/extracted"
mkdir -p "$RAW" "$EXT"

# name | url | expected bytes (from HTTP Content-Length, checked 2026-12-05)
DATASETS=(
  "SeaShips7000.zip|https://huggingface.co/datasets/datnguyentien204/Seaship7000/resolve/main/SeaShips(7000).zip|1230876064"
  "mods.zip|https://data.lmi.link/datasets/mods.zip|4328640949"
)
if [[ "${WITH_MODD2:-0}" == "1" ]]; then
  DATASETS+=(
    "MODD2_video_data_rectified.zip|https://data.vicos.si/borja/modd2_dataset/MODD2_video_data_rectified.zip|1719572457"
    "MODD2_annotations_v2_rectified.zip|https://data.vicos.si/borja/modd2_dataset/MODD2_annotations_v2_rectified.zip|7245134"
  )
fi

filesize() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

extract() {  # $1 = zip, $2 = target dir
  mkdir -p "$2"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -n "$1" -d "$2"
  else
    python3 -m zipfile -e "$1" "$2"
  fi
}

for entry in "${DATASETS[@]}"; do
  IFS='|' read -r name url size <<< "$entry"
  out="$RAW/$name"

  if [[ -f "$out" && "$(filesize "$out")" == "$size" ]]; then
    echo "[skip] $name already complete"
  else
    echo "[get ] $name ($(( size / 1024 / 1024 )) MiB)"
    curl -L --fail --retry 5 --retry-delay 5 -C - -o "$out" "$url"
    actual="$(filesize "$out")"
    if [[ "$actual" != "$size" ]]; then
      echo "[FAIL] $name size $actual != expected $size" >&2
      exit 1
    fi
  fi

  target="$EXT/${name%.zip}"
  if [[ -d "$target" && -n "$(ls -A "$target" 2>/dev/null)" ]]; then
    echo "[skip] $name already extracted"
  else
    echo "[unz ] $name -> $target"
    extract "$out" "$target"
  fi
done

# Sanity checks
ss="$EXT/SeaShips7000"
echo "SeaShips: $(find "$ss" -name '*.jpg' | wc -l) jpg / $(find "$ss" -name '*.xml' | wc -l) xml (expect 7000/7000)"
echo "MODS:     $(find "$EXT/mods" -name '*L.jpg' | wc -l) left frames (expect 8175)"
echo "Done. Raw zips in $RAW (delete them to save ~5.5 GB once verified)."