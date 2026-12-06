#!/usr/bin/env bash
# Download CVOD01 datasets into DATA_DIR: SeaShips(7000) + SeaDronesSee, optionally MODS / MODD2.
# Usage:  bash download_data.sh [DATA_DIR]                 # SeaShips + SeaDronesSee (~8.7 GB)
#         WITH_MODS=1 bash download_data.sh [DATA_DIR]     # also MODS (4.3 GB)
#         WITH_MODD2=1 bash download_data.sh [DATA_DIR]    # also MODD2 (rectified, 1.7 GB)
#         WITH_SDS=0 bash download_data.sh [DATA_DIR]      # skip SeaDronesSee
# Resumable: re-run after an interruption and it continues where it stopped.
# SeaDronesSee comes from the Hugging Face Hub as loose JPGs + YOLO labels (no archive), fetched
# with the `hf` CLI (huggingface_hub; falls back to `uv run hf` inside this repo).
set -euo pipefail

DATA_DIR="${1:-data}"
RAW="$DATA_DIR/raw"
EXT="$DATA_DIR/extracted"
mkdir -p "$RAW" "$EXT"

# name | url | expected bytes (from HTTP Content-Length, checked 2026-12-05)
DATASETS=(
  "SeaShips7000.zip|https://huggingface.co/datasets/datnguyentien204/Seaship7000/resolve/main/SeaShips(7000).zip|1230876064"
)
if [[ "${WITH_MODS:-0}" == "1" ]]; then
  DATASETS+=("mods.zip|https://data.lmi.link/datasets/mods.zip|4328640949")
fi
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

# SeaDronesSee (CC0, dronefreak/SeaDronesSee): data/{images,labels}/{train,val}/shard_*/ + metadata.jsonl
SDS="$EXT/SeaDronesSee"
if [[ "${WITH_SDS:-1}" == "1" ]]; then
  if command -v hf >/dev/null 2>&1; then HF=(hf); else HF=(uv run hf); fi
  echo "[get ] SeaDronesSee (~7.4 GB, loose files, resumable) -> $SDS"
  "${HF[@]}" download dronefreak/SeaDronesSee --repo-type dataset --local-dir "$SDS" \
    --include "data/*" --max-workers 16
fi

# Sanity checks
ss="$EXT/SeaShips7000"
echo "SeaShips:         $(find "$ss" -name '*.jpg' | wc -l) jpg / $(find "$ss" -name '*.xml' | wc -l) xml (expect 7000/7000)"
if [[ "${WITH_SDS:-1}" == "1" ]]; then
  echo "SeaDronesSee train: $(find "$SDS/data/images/train" -name '*.jpg' | wc -l) jpg / $(find "$SDS/data/labels/train" -name '*.txt' | wc -l) labels (expect 8930/8930)"
  echo "SeaDronesSee val:   $(find "$SDS/data/images/val" -name '*.jpg' | wc -l) jpg / $(find "$SDS/data/labels/val" -name '*.txt' | wc -l) labels (expect 1547/1547)"
fi
if [[ "${WITH_MODS:-0}" == "1" ]]; then
  echo "MODS:             $(find "$EXT/mods" -name '*L.jpg' | wc -l) left frames (expect 8175)"
fi
echo "Done. Raw zips in $RAW (delete them once verified to save space)."