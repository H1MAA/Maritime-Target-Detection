#!/usr/bin/env bash
# One-shot RF-DETR run (D19, 2026-12-10). The user authorised the whole chain, including the single
# held-out test score, in advance:
#   1. train d01 (RF-DETR Small, 1280, SeaShips + SDS-vessel mix v00, 20 epochs) inside a 7-hour budget
#      that started at 01:17:51 UTC (DEADLINE_UTC); training is capped at the deadline minus
#      SCORE_RESERVE_MIN so scoring always fits (on the cap it is interrupted and last.ckpt is used);
#   2. score the LAST model (last epoch's EMA weights, last_ema.pth; fallback last.ckpt) on SeaShips val +
#      SDS val (threshold = max F1) and on all of MODS;
#   3. score SeaShips test + SDS test once at that threshold (reports/tables/test_final_d01.md);
#   4. refresh the run comparison.
# Run inside tmux:  tmux new -d -s d01 'bash scripts/run_d01.sh'   (log: runs/d01_rfdetr_small_mix_v00.log)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=d01_rfdetr_small_mix_v00
CFG=configs/experiments/$NAME.yaml
RUN=runs/$NAME
LOG=runs/$NAME.log
DEADLINE_UTC=${DEADLINE_UTC:-2026-12-10T08:17:51Z}
SCORE_RESERVE_MIN=${SCORE_RESERVE_MIN:-45}
UV="uv run --extra detr"
export PYTHONUNBUFFERED=1
mkdir -p runs
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
{
  budget=$(( $(date -u -d "$DEADLINE_UTC" +%s) - $(date -u +%s) - SCORE_RESERVE_MIN * 60 ))
  if [ "$budget" -le 600 ]; then stamp "ERROR: only ${budget}s of training budget left"; exit 1; fi
  stamp "start: train $NAME, cap ${budget}s (deadline $DEADLINE_UTC minus ${SCORE_RESERVE_MIN} min for scoring)"
  timeout --signal=INT --kill-after=5m "${budget}s" $UV python scripts/train.py --config "$CFG"
  rc=$?
  stamp "training exited with $rc (124 = time cap reached)"
  if [ -f "$RUN/last_ema.pth" ]; then W=$RUN/last_ema.pth
  elif [ -f "$RUN/last.ckpt" ]; then W=$RUN/last.ckpt
  else stamp "ERROR: no last checkpoint in $RUN, stopping"; exit 1; fi
  stamp "scoring the last model: $W"
  $UV python scripts/watch_epochs.py --config "$CFG" --final --weights "$W" --batch 8 || { stamp "ERROR: final score failed"; exit 1; }
  stamp "held-out test, once"
  $UV python scripts/score_test.py --config "$CFG" --weights "$W" --final \
      --table reports/tables/test_final_d01.md || { stamp "ERROR: test score failed"; exit 1; }
  $UV python scripts/compare_runs.py || true
  stamp "DONE: $RUN/eval/, reports/tables/test_final_d01.md"
} 2>&1 | tee -a "$LOG"
