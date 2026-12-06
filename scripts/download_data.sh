#!/usr/bin/env bash
# Download CVOD01 datasets into DATA_DIR: SeaShips(7000) + SeaDronesSee, optionally MODS / MODD2.
# Usage:  bash download_data.sh [DATA_DIR]                 # SeaShips + SeaDronesSee (~8.7 GB)
#         WITH_MODS=1 bash download_data.sh [DATA_DIR]     # also MODS (4.3 GB)
#         WITH_MODD2=1 bash download_data.sh [DATA_DIR]    # also MODD2 (rectified, 1.7 GB)
#         WITH_SDS=0 bash download_data.sh [DATA_DIR]      # skip SeaDronesSee
# Tuning: HF_WORKERS (default 4) parallel HF file downloads; HF_ATTEMPTS (default 30) retries.
# Resumable: re-run after an interruption and it continues where it stopped.
# Zip archives download in the background (one log each in DATA_DIR/raw/logs/) while SeaDronesSee
# (loose JPGs + YOLO labels, no archive) downloads from the Hugging Face Hub in the foreground via
# the `hf` CLI, retrying with back-off when the Hub rate-limits (HTTP 429).
set -euo pipefail

DATA_DIR="${1:-data}"
RAW="$DATA_DIR/raw"
EXT="$DATA_DIR/extracted"
LOG="$RAW/logs"
mkdir -p "$RAW" "$EXT" "$LOG"

# Use the token from `hf auth login` (or $HF_TOKEN) for every Hub request, curl included.
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)}"
export HF_TOKEN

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

fetch_zip() {  # $1 = "name|url|size"; download (resumable, verified) + extract
  local name url size out target
  local auth=()
  IFS='|' read -r name url size <<< "$1"
  out="$RAW/$name"
  if [[ "$url" == https://huggingface.co/* && -n "$HF_TOKEN" ]]; then
    auth=(-H "Authorization: Bearer $HF_TOKEN")
  fi

  if [[ -f "$out" && "$(filesize "$out")" == "$size" ]]; then
    echo "[skip] $name already complete"
  else
    echo "[get ] $name ($(( size / 1024 / 1024 )) MiB)"
    curl -L --fail --retry 20 --retry-delay 15 --retry-all-errors -C - "${auth[@]}" \
      -o "$out" "$url"
    local actual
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
  echo "[ok  ] $name"
}

# SeaDronesSee (CC0, dronefreak/SeaDronesSee): data/{images,labels}/{train,val}/shard_*/ + metadata.jsonl
SDS="$EXT/SeaDronesSee"
fetch_sds() {
  local hf=(hf)
  command -v hf >/dev/null 2>&1 || hf=(uv run hf)
  local attempt wait_s
  for attempt in $(seq 1 "${HF_ATTEMPTS:-30}"); do
    echo "[get ] SeaDronesSee (~7.4 GB, loose files) -> $SDS (attempt $attempt)"
    if "${hf[@]}" download dronefreak/SeaDronesSee --repo-type dataset --local-dir "$SDS" \
         --include "data/*" --max-workers "${HF_WORKERS:-4}"; then
      return 0
    fi
    wait_s=$(( attempt * 60 < 600 ? attempt * 60 : 600 ))
    echo "[wait] HF download stopped (rate limit?); resuming in ${wait_s}s"
    sleep "$wait_s"
  done
  return 1
}

# 1. Zip archives in the background, one log file each
pids=()
names=()
for entry in "${DATASETS[@]}"; do
  name="${entry%%|*}"
  fetch_zip "$entry" > "$LOG/${name%.zip}.log" 2>&1 &
  pids+=($!)
  names+=("$name")
  echo "[bg  ] $name -> $LOG/${name%.zip}.log   (watch: tail -f $LOG/${name%.zip}.log)"
done

# 2. SeaDronesSee in the foreground, at the same time
sds_ok=1
if [[ "${WITH_SDS:-1}" == "1" ]]; then
  fetch_sds || sds_ok=0
fi

# 3. Wait for the background downloads
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "[done] ${names[$i]}"
  else
    echo "[FAIL] ${names[$i]} — see $LOG/${names[$i]%.zip}.log" >&2
    fail=1
  fi
done
[[ "$sds_ok" == "1" ]] || { echo "[FAIL] SeaDronesSee — re-run to resume" >&2; fail=1; }

# Sanity checks
ss="$EXT/SeaShips7000"
echo "SeaShips:           $(find "$ss" -name '*.jpg' | wc -l) jpg / $(find "$ss" -name '*.xml' | wc -l) xml (expect 7000/7000)"
if [[ "${WITH_SDS:-1}" == "1" ]]; then
  echo "SeaDronesSee train: $(find "$SDS/data/images/train" -name '*.jpg' 2>/dev/null | wc -l) jpg / $(find "$SDS/data/labels/train" -name '*.txt' 2>/dev/null | wc -l) labels (expect 8930/8930)"
  echo "SeaDronesSee val:   $(find "$SDS/data/images/val" -name '*.jpg' 2>/dev/null | wc -l) jpg / $(find "$SDS/data/labels/val" -name '*.txt' 2>/dev/null | wc -l) labels (expect 1547/1547)"
fi
if [[ "${WITH_MODS:-0}" == "1" ]]; then
  echo "MODS:               $(find "$EXT/mods" -name '*L.jpg' 2>/dev/null | wc -l) left frames (expect 8175)"
fi
echo "Raw zips in $RAW (delete them once verified to save space)."
exit "$fail"