# Shared by run_probes.sh / run_p00.sh. run_with_watcher: train one experiment with the per-epoch
# watcher alongside (extra args go to train.py). final_score: score its newest epoch checkpoint on
# full MODS + SDS val tiles (about 10 min; run it after the GPU-heavy training).
# WATCH_ARGS (env) is passed to both watcher calls, e.g. WATCH_ARGS="--limit 50" for a smoke test.
run_with_watcher() {
    local cfg=$1; shift
    local name; name=$(basename "$cfg" .yaml)
    local run=runs/$name
    mkdir -p "$run"
    rm -f "$run/.train_done"
    echo "[$(date -u +%H:%M)] $name: training ($*), watcher -> runs/${name}_watch.log"
    uv run python scripts/watch_epochs.py --config "$cfg" --until "$run/.train_done" \
        --keep-every 5 ${WATCH_ARGS:-} >> "runs/${name}_watch.log" 2>&1 &
    local wpid=$!
    uv run python scripts/train.py --config "$cfg" "$@" 2>&1 | tee -a "runs/$name.log"
    local rc=${PIPESTATUS[0]}
    touch "$run/.train_done"
    echo "[$(date -u +%H:%M)] $name: training exited ($rc); waiting for the watcher"
    wait "$wpid"
    return "$rc"
}

final_score() {
    local cfg=$1
    local name; name=$(basename "$cfg" .yaml)
    echo "[$(date -u +%H:%M)] $name: final score (full MODS, SDS tiles)"
    uv run python scripts/watch_epochs.py --config "$cfg" --final --batch 16 ${WATCH_ARGS:-} \
        2>&1 | tee -a "runs/${name}_watch.log"
}
