#!/usr/bin/env bash
# h00 then v00 probes (design docs/superpowers/specs/2026-12-08-small-vessel-runs-design.md):
# e00's recipe and 100-epoch schedule, stopped after STOP_AFTER epochs (default 15), each with the
# per-epoch watcher (SeaShips val, SDS val, MODS 1/4) alongside and a final full-MODS score.
# Run inside tmux so it survives a closed SSH / Claude session:
#   tmux new -s probes      then      bash scripts/run_probes.sh      (Ctrl-b d to detach)
# Only one probe:  bash scripts/run_probes.sh v00
# Logs: runs/<name>.log (training), runs/<name>_watch.log (scores); curves in TensorBoard.
set -uo pipefail
cd "$(dirname "$0")/.."
STOP_AFTER=${STOP_AFTER:-15}
declare -A CFG=([h00]=configs/experiments/h00_yolo26s_mix_hor_tiles.yaml
                [v00]=configs/experiments/v00_yolo26s_mix_view_full.yaml)
if [ $# -gt 0 ]; then PROBES=("$@"); else PROBES=(h00 v00); fi

source scripts/run_lib.sh
for p in "${PROBES[@]}"; do          # trainings back to back; per-epoch rows decide
    run_with_watcher "${CFG[$p]}" --stop-after "$STOP_AFTER"
done
for p in "${PROBES[@]}"; do          # then the slower full-MODS scores
    final_score "${CFG[$p]}"
done
uv run python scripts/compare_runs.py | tee runs/compare_probes.md
