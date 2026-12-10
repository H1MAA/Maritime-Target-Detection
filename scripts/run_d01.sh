#!/usr/bin/env bash
# One-shot RF-DETR run (D19, 2026-12-10). The user authorised the whole chain, including the single
# held-out test score, in advance:
#   1. train d01 (RF-DETR Small, 1280, SeaShips + SDS-vessel mix v00) for at most TRAIN_HOURS
#      (default 5; on timeout training is interrupted and the best checkpoint so far is used);
#   2. score that checkpoint on SeaShips val + SDS val (threshold = max F1) and on all of MODS;
#   3. score SeaShips test + SDS test once at that threshold (reports/tables/test_final_d01.md);
#   4. refresh the run comparison.
# Run inside tmux:  tmux new -s d01 'bash scripts/run_d01.sh'   (log: runs/d01_rfdetr_small_mix_v00.log)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=d01_rfdetr_small_mix_v00
CFG=configs/experiments/$NAME.yaml
RUN=runs/$NAME
LOG=runs/$NAME.log
TRAIN_HOURS=${TRAIN_HOURS:-5}
UV="uv run --extra detr"
export PYTHONUNBUFFERED=1
mkdir -p runs
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
{
  stamp "start: train $NAME (max ${TRAIN_HOURS} h)"
  timeout --signal=INT --kill-after=10m "${TRAIN_HOURS}h" $UV python scripts/train.py --config "$CFG"
  rc=$?
  stamp "training exited with $rc (124 = time budget reached; the best checkpoint so far is used)"
  W=$RUN/checkpoint_best_total.pth
  if [ ! -f "$W" ]; then stamp "ERROR: no $W, stopping"; exit 1; fi
  stamp "val + MODS final score of $W"
  $UV python scripts/watch_epochs.py --config "$CFG" --final --weights "$W" --batch 8 || { stamp "ERROR: final score failed"; exit 1; }
  stamp "held-out test, once"
  $UV python scripts/score_test.py --config "$CFG" --weights "$W" --final \
      --table reports/tables/test_final_d01.md || { stamp "ERROR: test score failed"; exit 1; }
  $UV python scripts/compare_runs.py || true
  stamp "DONE: runs/$NAME/eval/, reports/tables/test_final_d01.md"
} 2>&1 | tee -a "$LOG"
