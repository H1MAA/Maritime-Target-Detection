# Small-vessel runs: two data-mix probes, then a P2 run overnight

**Status:** draft for approval, revised 2026-12-08 after the user's review. Deadline Thursday 2026-12-10.
**Background:** D11 (scope), F2 (SDS viewpoint × size), D12 (the two data mixes), D13 (protocol).

## Intent
- e00 finds 0% of tiny and small MODS ships (R2).
- Tonight we choose which SeaDronesSee (SDS) subset to add to SeaShips, then train a P2 model on that mix overnight.
- The probes only need to answer two questions:
  1. Does either mix find small and distant vessels while staying level with e00 on SeaShips?
  2. Which mix is better?

## Decided (user)
- **Two probes, started exactly like e00:** COCO `yolo26s.pt` weights, the same recipe and the same 100-epoch schedule. Each is stopped after about 15 epochs.
  - **h00:** SeaShips train plus 2,104 native 1280-px tiles from the 263 near-horizontal SDS train frames.
  - **v00:** SeaShips train plus the 3,600 horizontal and oblique SDS train frames (pitch ≤ 60°), resized to 1280.
- **The comparison is per epoch,** epoch k against epoch k: e00, h00 and v00 on SeaShips, SDS and MODS.
- **Val is SeaShips val plus SDS val.** Every metric is reported three ways: combined, SeaShips only and SDS only.
- **MODS is evaluation only.** Every experiment is scored on it, and the probes are scored on it after each epoch (D13).
- **The P2 model is trained overnight** on the winning mix.

## Approaches considered for the probes
| | init / schedule | comparison | verdict |
|---|---|---|---|
| **A · from COCO, e00's 100-epoch schedule, stopped early (chosen)** | same as e00 | epoch k against e00's epoch k: same weights at the start, same learning rate at each epoch, same augmentation phase | clean. The winner can later **resume** to the full 100 epochs, so no compute is wasted |
| B · fine-tune from e00 for 10 epochs | e00 `best.pt` | against e00's final model | answers a different question ("does adding data to a trained model help?"); the winner would still need a full run from scratch for the report |
| C · from COCO with `epochs: 15` | its own short schedule | none: the learning rate decays 7× faster than in e00, so epoch k is not comparable | rejected |

**Why A must keep `epochs: 100`:** Ultralytics sets the learning rate at each epoch from the total epoch count, and turns mosaic off for the last 10 epochs. Only with the same total do h00/v00 at epoch k train under the same conditions as e00 at epoch k. Stopping early is just interrupting the run, and `resume` continues it unchanged.

## Probe settings (builder's calls, correctable)
- Everything as in e00, plus:
  - `save_period: 1` (one checkpoint per epoch);
  - `val: false`. Ultralytics' own per-epoch val would score the combined val a second time; the watcher scores it instead, with our evaluator and per dataset.
- **SDS labels are vessels only:** boat and jetski boxes are kept; swimmer, buoy and life-saving-appliance boxes are dropped and their images kept (D11).
  - This needs its own label tree, with images hard-linked so they take no disk. The existing SDS labels hold all 5 classes, and `single_cls` would turn swimmers into vessels.
- **h00 tiles** are cut to disk once: 1280 px, 20% overlap, in source pixels.
  - A box is kept if at least 50% of its area lies inside the tile, and is clipped to the tile edge.
  - The cost is about 2,104 JPEGs, roughly 1 GB.
- **The per-epoch watcher** scores each new checkpoint with our evaluator. The threshold is picked by max F1 on combined val.
  - SeaShips val (1,061 frames, about 25 s).
  - SDS val vessels as whole frames at 1280 (1,708 frames, about 90 s).
  - **MODS on a fixed 1/4 subsample**, every 4th frame of each sequence (about 1,940 frames, about 40 s). Neighbouring MODS frames are near-duplicates, so the subsample loses little; full MODS (about 2.5 min) is too slow to run every epoch.
  - It writes one row per epoch to `runs/<name>/eval_by_epoch.csv`.
  - Full MODS and SDS val on native tiles are scored once, on the final probe checkpoint.

## The e00 reference curve
- **SeaShips:** e00's `results.csv` has a val score for every epoch, but from Ultralytics' validator, not ours. They agreed on the smoke run (D5); the difference is noted in the comparison.
- **SDS and MODS:** e00 kept no per-epoch checkpoints, so there is no e00 curve. We compare against e00's final model, which finds 0 tiny and 0 small ships on MODS (R2). A probe that beats that within 15 epochs is a clear signal.
- **Noise:** early epochs jump around (e00's val AP50 went 0.898 → 0.824 from epoch 3 to 5). Compare the mean of the last 3–5 epochs, not single epochs.

## How the winner is picked
| view | bar |
|---|---|
| SeaShips val | the curve stays level with e00's at the same epochs (e00: AP50 0.948 / AP 0.617 at epoch 15) |
| SDS val vessels | recall and AP by size: native bins and bins at the 1280 input (553 tiny / 923 small) |
| MODS (1/4 subsample per epoch, full at the end) | AP50, recall at IoU 0.5 and 0.3 by size, against e00's 0 tiny / 0 small |

Winner: the clearly higher small and tiny vessel recall on SDS val and MODS, provided SeaShips stays level with e00. If neither helps, the P2 run trains on SeaShips + v00 anyway: it has the most MODS-sized vessels.

## After the choice
1. **Tonight, p00 (P2):** `yolo26s-p2.yaml` initialised from COCO `yolo26s.pt`, the same as e00/h00/v00, so it differs from the winner only in the head. Only part of the weights transfer; the P2 branch, the bottom-up neck and the detection head start fresh.
   - Winning mix, 100-epoch schedule, `patience: 30`, as in e00. If memory needs it, batch 8 instead of 16.
   - Roughly 4–5 min per epoch. It runs until stopped in the morning, or until early stopping ends it.
   - **Note for P2 (user asked to keep this):** 542 of the 902 weight tensors in the P2 model start from random weights. A staged start could help: freeze the transferred backbone for a few epochs while the new P2 branch and head learn, then unfreeze everything and continue.
     - The gain is uncertain: YOLO already trains new heads safely during its warm-up epochs.
     - In Ultralytics this means two runs: one with `freeze`, then one starting from its weights.
     - Tonight's p00 is single-stage from COCO. Use the staged start only if p00 trains unstably (loss spikes, or SeaShips val falling well below e00's curve in the first epochs), or as a later ablation.
2. **Tomorrow, if the GPU is free, in this order:**
   1. **Resume the winning probe** to its full schedule: the single-stage, data-only row.
   2. **Optional · two-stage row:** a fine-tune from e00 `best.pt` on the winning mix, about 20–30 epochs and 1–1.5 h. It shows whether staged training beats joint training, and at what compute cost.
      - The only safe order is e00 → mix, with SeaShips kept in the mix. A final SeaShips-only stage would erase the small-vessel skill, since SeaShips has no small vessels.

   The report then gets the ladder:

   | row | what it shows |
   |---|---|
   | e00 (SeaShips, COCO start) | the baseline |
   | winning mix, single-stage (resumed probe) | what the data buys |
   | winning mix, two-stage (e00 → mix) | staged vs joint training, and the compute it saves |
   | p00 (P2 on the mix) | what the P2 head buys |
3. **SeaShips test** is scored once, at the end, for the final model (the `--final` rule).

## Code needed (test-first)
1. A vessel-only SDS label tree, filtered by view (pitch bins from F2), plus the h00 tile cutter. Output goes under `data/processed/`.
2. Mixed dataset yamls: Ultralytics accepts lists of image-list files for train and val.
3. Evaluation of a mixed-data experiment: score each component dataset, pick the threshold on the combined val, write a combined / per-dataset table, bin sizes at the input scale, and score a MODS subsample.
4. The per-epoch watcher.
5. Configs `h00_…`, `v00_…` and `p00_…_p2`.

## Monitoring away from the machine (user)
- **TensorBoard, through the Vast portal.** It is already running as a supervisor service behind the portal's token login (portal entry "Tensorboard", port 6006). Nothing to install, no account, and no data leaves the instance.
- **Training curves:** Ultralytics' TensorBoard logger is switched on once with `uv run yolo settings tensorboard=True` (a user-level setting, recorded in the README). It logs the losses and learning rate per epoch to `runs/<name>/`.
- **Per-dataset curves:** the watcher writes its per-epoch numbers to TensorBoard under `runs/<name>/watch/` with a few lines of `SummaryWriter`. These are the SeaShips val, SDS val and MODS metrics, including recall by size.
- **Log folder:** TensorBoard's log folder is narrowed from all of `/workspace` to `runs/`, via `TENSORBOARD_LOG_DIR` in `/workspace/.env`, then `supervisorctl restart tensorboard`. This keeps it from crawling the dataset folders.
- **Rejected: Weights & Biases.** It would keep the curves if the instance died, but needs an account, an API key, a new dependency, and uploads metrics and validation images to an outside service. Our safeguard against losing the instance is copying `runs/` to Drive.

## Launch (user runs it)
- One shell script per step, started by the user in a tmux session over SSH, so the runs survive closing the Claude session:
  - `scripts/run_probes.sh` runs h00 then v00. Each run's watcher runs alongside it, and the output goes to `runs/<name>.log` via `tee`.
  - `scripts/run_p00.sh <h00|v00>` launches the overnight P2 run on the chosen mix.
- **Stopping at about 15 epochs while keeping the 100-epoch schedule:** `train.py` gets a `--stop-after N` option (an Ultralytics callback that ends training after epoch N).
  - Resuming later starts from the per-epoch checkpoint, which still holds the optimizer state; Ultralytics removes that state from `last.pt` at the end of a run.
  - The builder checks that resuming works before the probes start.

## Timeline (UTC; now about 17:20)
- Code and data prep: about 1–1.5 h.
- h00, then v00, 15 epochs each, with the watcher alongside: about 70–80 min each. A first look is possible at about 10 epochs.
- Decision, then the P2 launch, around 21:00–21:30.

## Left to the builder
- File names and module layout.
- How the watcher is scheduled (polling vs callback).
- Tile JPEG quality.
