# Small-vessel probes and P2 run: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the data, configs, training options, per-epoch watcher and launch scripts the user needs to run the h00/v00 probes and the p00 P2 run from tmux tonight.

**Architecture:**
- A data-prep script builds the training data:
  - a vessel-only SDS label tree (hard-linked images);
  - the h00 near-horizontal tiles;
  - one Ultralytics dataset yaml per mix, with lists of image-list files.
- `train.py` gains `--stop-after` and `--resume`.
- A watcher script scores each epoch checkpoint on SeaShips val, SDS val and a MODS subsample with the existing evaluator, picks the threshold on combined val, and writes a CSV and TensorBoard scalars.

**Tech stack:** Ultralytics 8.4.227, pycocotools, `torch.utils.tensorboard`, bash and tmux.

**Spec:** `docs/superpowers/specs/2026-12-08-small-vessel-runs-design.md`

## Global constraints
- Recipe as e00: `yolo26s.pt`, imgsz 1280, batch 16, `epochs: 100`, `patience: 30`, seed 0, `single_cls`. Plus `save_period: 1` and `val: false`. Stop after 15 epochs.
- SDS vessels are `boat` (id 1) and `jetski` (id 2) in `data/processed/seadronessee/labels`. All other boxes are dropped and their images kept.
- View bins by gimbal pitch: horizontal ≤ 10, low oblique ≤ 30, high oblique ≤ 60. h00 = horizontal; v00 = all three. Train split only, from `data/splits/seadronessee/train.txt`.
- Tiles: 1280 px, overlap 0.2, windows from `ultralytics.data.utils.tile_windows`. A box is kept if at least 50% of its area is visible, and is clipped to the tile.
- Never edit `data/splits/seaships/`. Test first. Use `uv run`. The test split is never scored here.
- Ultralytics names per-epoch checkpoints `epoch{E}.pt` with a 0-based E, so `epoch14.pt` is the 15th epoch.

## Review focus
1. A box cut by a tile edge must be clipped and either kept (≥ 50% visible) or dropped (< 50%), never left with negative or out-of-tile coordinates. Test in task 1.
2. SDS images with no vessel must still appear in the lists, with an empty label file, so they act as background. Test in task 1.
3. The watcher must skip a checkpoint that is still being written: it only takes `epoch{E}.pt` once `epoch{E+1}.pt` or `last.pt` is newer, or the training process has exited. It must never score the same epoch twice after a restart (it resumes from the CSV). Test in task 3.
4. Mapping detections back to native coordinates for the "at 1280" size bins must leave IoU unchanged: AP and recall stay the same, only the bin counts move. Test in task 3.
5. `--resume` must refuse a checkpoint whose optimizer state was removed, and say why. Test in task 2.

---

### Task 1: Mix data prep (vessel labels, view lists, h00 tiles, dataset yamls)
**Files:**
- Create: `src/mtd/data/mix.py`, `scripts/prepare_mixes.py`, `tests/data/test_mix.py`, `configs/data/mix_h00.yaml`, `configs/data/mix_v00.yaml`

**Interfaces (produced):**
- `sds_view(pitch: float | None) -> str | None`: `"horizontal" | "low_oblique" | "high_oblique" | "steep" | "nadir" | None`.
- `filter_yolo_lines(lines: list[str], keep_ids: set[int]) -> list[str]`: keeps the listed classes and remaps them to class 0.
- `crop_boxes(xyxy: np.ndarray, window: tuple[int, int, int, int], min_visible: float = 0.5) -> np.ndarray`: boxes in the window's coordinates, clipped.
- `build_mixes(cfg: dict) -> dict`: writes everything under `data/processed/mix/`.
- Outputs:
  - `data/processed/mix/sds_vessel/{images,labels}` and `data/processed/mix/h00_tiles/{images,labels}`;
  - `data/processed/mix/{h00,v00}/dataset.yaml`, where train and val are lists of `.txt` image lists;
  - a summary JSON of counts.

- [ ] Tests:
  - `test_sds_view_bins` checks the edge values 10, 30, 60, 80 and None.
  - `test_filter_yolo_lines_keeps_vessels_as_class0`.
  - `test_crop_boxes_clips_and_drops` checks a box 60% inside (kept, clipped), 40% inside (dropped), and fully inside (unchanged, shifted).
  - `test_build_mixes_on_tiny_fixture` builds a tmp SDS tree with 3 images (one horizontal with a vessel, one oblique without a vessel, one nadir) and checks the list contents and the empty label file.
- [ ] Run them and watch them fail; implement; run them and watch them pass.
- [ ] Run `uv run python scripts/prepare_mixes.py`. Expect about 2,104 h00 tiles and 3,600 v00 SDS frames, and val = SeaShips val + SDS val vessels.

### Task 2: `train.py --stop-after N` and `--resume CKPT`
**Files:**
- Modify: `scripts/train.py`, `src/mtd/engine/ultralytics_backend.py`
- Test: `tests/engine/test_ultralytics_backend.py`

**Interfaces:**
- `stop_after_callback(n: int) -> Callable[[trainer], None]`: sets `trainer.stop = True` when `trainer.epoch + 1 >= n`.
- `train(exp, run_dir, processed, stop_after=None, resume=None) -> Path`.
- `check_resumable(ckpt: Path) -> None`: raises if `optimizer` is missing from the checkpoint.

- [ ] Tests: `test_stop_after_callback` (fake trainer at epochs 13 and 14 with n = 15) and `test_check_resumable_rejects_stripped`. Red, implement, green.

### Task 3: Per-epoch watcher
**Files:**
- Create: `src/mtd/eval/multi.py`, `scripts/watch_epochs.py`, `tests/eval/test_multi.py`

**Interfaces:**
- `subsample_mods(gt: dict, every: int = 4) -> dict`: keeps every 4th frame of each sequence, by frame number; stems look like `<seq>_<frameno>L`.
- `to_input_scale(gt: dict, dets: list[dict], imgsz: int) -> tuple[dict, list]`: scales boxes and areas of each image by `imgsz / max(w, h)`.
- `merge_parts(parts: dict[str, tuple[dict, list]]) -> tuple[dict, list, dict[int, str]]`: renumbers image ids and returns which part each image came from.
- `ready_checkpoints(wdir: Path, done: set[int], trainer_alive: bool) -> list[tuple[int, Path]]`.
- Watcher CLI: `--config exp.yaml [--poll 60] [--final] [--reference e00]`. Per epoch:
  - predicts SeaShips val, SDS val (vessel GT) and the MODS subsample;
  - selects the threshold on SeaShips + SDS combined (`evaluate_split` with `threshold=None`);
  - scores each part, and SDS/MODS also at input scale, at that threshold;
  - appends to `runs/<name>/eval_by_epoch.csv` and writes `SummaryWriter(runs/<name>/watch)`.
- `--final` scores the last epoch on full MODS and on SDS val with 1280 tiles.
- `--reference e00` writes e00's `results.csv` val curve to `runs/e00_yolo26s_1280/watch`.

- [ ] Tests: `test_subsample_mods_every4`, `test_to_input_scale_keeps_iou`, `test_merge_parts_ids_unique`, `test_ready_checkpoints_skips_newest_while_alive`. Red, implement, green.

### Task 4: Configs, launch scripts, TensorBoard, README
**Files:**
- Create:
  - `configs/experiments/h00_yolo26s_mix_hor_tiles.yaml`, `v00_yolo26s_mix_view_full.yaml`;
  - `p00_yolo26s_p2_mix_h00.yaml`, `p00_yolo26s_p2_mix_v00.yaml` (model `yolo26s-p2.yaml`, `pretrained: yolo26s.pt`);
  - `scripts/run_probes.sh`, `scripts/run_p00.sh`.
- Modify: `README.md`; `tests/test_experiment_configs.py` (the new configs must load).
- Steps:
  - `run_probes.sh` runs, for h00 then v00: the watcher in the background → `train.py --stop-after 15 | tee runs/<name>.log` → stop the watcher → `watch_epochs.py --final`.
  - TensorBoard: run `uv run yolo settings tensorboard=True`; add `TENSORBOARD_LOG_DIR=/workspace/Maritime-Target-Detection/runs` to `/workspace/.env`; `supervisorctl restart tensorboard`.

### Task 5: Smoke test end to end
- [ ] `smoke` mix run: h00 data, `fraction: 0.05`, `--stop-after 2`, watcher on, with SDS and MODS capped by a `--limit` for the smoke run. Check that `epoch0.pt` and `epoch1.pt` exist, the CSV has 2 rows, and TensorBoard shows the scalars.
- [ ] Resume check: `train.py --resume runs/smoke_mix/weights/epoch1.pt --stop-after 3` reaches epoch 3.
- [ ] Full test suite green; commit.
