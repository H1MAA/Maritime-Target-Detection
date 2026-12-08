#!/usr/bin/env bash
# Overnight P2 run on the chosen mix: p00 = yolo26s-p2 from COCO weights, full 100-epoch schedule,
# batch 8, with the per-epoch watcher alongside. Usage (inside tmux):  bash scripts/run_p00.sh v00
# Resume after a crash:  bash scripts/run_p00.sh v00 --resume runs/p00_yolo26s_p2_mix_v00/weights/epoch<E>.pt
set -uo pipefail
cd "$(dirname "$0")/.."
MIX=${1:?usage: run_p00.sh h00|v00 [train.py options]}
shift
source scripts/run_lib.sh
CFG="configs/experiments/p00_yolo26s_p2_mix_${MIX}.yaml"
run_with_watcher "$CFG" "$@"
final_score "$CFG"
uv run python scripts/compare_runs.py | tee runs/compare_p00.md
