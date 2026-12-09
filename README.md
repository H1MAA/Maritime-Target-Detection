# Maritime Target Detection (CVOD01)

Detection of small, distant and low-contrast maritime vessels in coastal RGB imagery and video.
Primary dataset: SeaShips(7000). External generalisation check: MODS.

> Status: scaffolding. Approach, results and run instructions will be filled in as the work lands.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a CUDA 13.2-capable driver.

```bash
uv sync            # creates .venv, installs torch (cu132) + deps + the `mtd` package (editable)
```

## Data

```bash
bash scripts/download_data.sh                # SeaShips(7000) + SeaDronesSee (~8.7 GB, resumable)
WITH_MODS=1 WITH_MODD2=1 bash scripts/download_data.sh   # also MODS / MODD2 (optional)
```

Archives go to `data/raw/`, extracted datasets to `data/extracted/`. Only `data/splits/` is versioned.

| Dataset | Images | Resolution | Labels | Role |
|---|---|---|---|---|
| SeaShips(7000) | 7,000 | 1920×1080 | VOC XML, 6 ship classes | train / val / test |
| SeaDronesSee (HF mirror, CC0) | 8,930 train + 1,547 val (test unlabeled) | drone frames, multi-size | YOLO txt + COCO-style jsonl, 5 classes | small-object track |
| MODS (optional) | 8,175 stereo pairs (left used) | 1278×958 | JSON, ship / person / other | generalisation only |

## Repository layout

```
configs/      data/, augment/, experiments/   one YAML per experiment
src/mtd/      data · augment · models · engine · eval · infer · bench · viz · utils
scripts/      CLI entry points (prepare_data, train, evaluate, analyze_errors, benchmark, predict_video)
notebooks/    exploration and presentation only
tests/        unit tests
data/         raw/ · extracted/ · processed/ · splits/
reports/      technical_report.md, figures/, tables/, videos/, samples/
docs/         literature review, design notes
```

## Usage

```bash
# 1. VOC -> YOLO labels (data/processed/seaships/{images,labels}) + COCO json + EDA tables
uv run python scripts/prepare_data.py --config configs/data/seaships.yaml
# 2. EDA figures (reports/figures/eda_seaships/), samples and reports/tables/eda_seaships_summary.md
uv run python scripts/eda.py --config configs/data/seaships.yaml
# 3a. Fresh machine: rebuild the committed split (data/splits/seaships/*.txt) -- no OCR needed
uv run python scripts/apply_split.py --config configs/data/seaships.yaml
# 3b. Or re-derive it: OCR the burnt-in camera name + timestamp of every frame (resumable; ~40 min)
uv run python scripts/ocr_osd.py --config configs/data/seaships.yaml --workers 2
# 4. Leakage-safe 70/15/15 split by recording -> data/splits/seaships/, dataset.yaml,
#    reports/tables/split_seaships.md
uv run python scripts/make_split.py --config configs/data/seaships.yaml
# tests
uv run pytest
```

### Training and evaluation

One YAML per experiment in `configs/experiments/` (a row of the ablation table); outputs go to
`runs/<name>/` (weights, `experiment.yaml`, `env.json`, `eval/<split>/`).

```bash
# pipeline check (~2 min): 1 epoch on 5% of train
uv run python scripts/train.py --config configs/experiments/smoke.yaml
# baseline: YOLO26s, class-agnostic, 1280 input; then its 640-input ablation
uv run python scripts/train.py    --config configs/experiments/e00_yolo26s_1280.yaml
uv run python scripts/evaluate.py --config configs/experiments/e00_yolo26s_1280.yaml   # val
uv run python scripts/train.py    --config configs/experiments/e01_yolo26s_640.yaml
uv run python scripts/evaluate.py --config configs/experiments/e01_yolo26s_640.yaml
# SeaDronesSee small-object track: convert, split by source video, then tiled vs full-frame
uv run python scripts/prepare_data.py       --config configs/data/seadronessee.yaml
uv run python scripts/make_split_grouped.py --config configs/data/seadronessee.yaml   # or apply_split.py
uv run python scripts/train.py    --config configs/experiments/s00_yolo26s_sds_tile1280.yaml
uv run python scripts/evaluate.py --config configs/experiments/s00_yolo26s_sds_tile1280.yaml
uv run python scripts/train.py    --config configs/experiments/s01_yolo26s_sds_full1280.yaml
uv run python scripts/evaluate.py --config configs/experiments/s01_yolo26s_sds_full1280.yaml
# generalisation: a SeaShips model scored zero-shot on SeaDronesSee val (own val threshold)
uv run python scripts/evaluate.py --config configs/experiments/e00_yolo26s_1280.yaml     --data configs/data/seadronessee.yaml
#   vessel GT only (detections on other classes count as FP), optionally on native 1280 tiles
uv run python scripts/evaluate.py --config configs/experiments/e00_yolo26s_1280.yaml     --data configs/data/seadronessee.yaml --gt-classes boat,jetski --tile 1280
#   a whole external dataset with no split of its own (refused for datasets with a held-out test)
uv run python scripts/evaluate.py --config configs/experiments/e00_yolo26s_1280.yaml     --data configs/data/mods.yaml --split all
# optional DETR comparison (Apache-2.0 RF-DETR)
uv sync --extra detr
uv run python scripts/train.py --config configs/experiments/d00_rfdetr_small_1280.yaml
```

### Small-vessel probes and the P2 run (SeaShips + SeaDronesSee vessels)

Design: `docs/superpowers/specs/2026-12-08-small-vessel-runs-design.md` (D12/D13 in the decision log).

```bash
# 1. mixes: vessel-only SDS labels (hard links), h00 near-horizontal 1280 tiles (~0.4 GB), image lists
uv run python scripts/prepare_mixes.py --config configs/data/mix_h00.yaml configs/data/mix_v00.yaml
# 2. one-time monitoring setup: Ultralytics TensorBoard logging + e00's reference curve
uv run yolo settings tensorboard=True
uv run python scripts/watch_epochs.py --reference e00_yolo26s_1280
# 3. probes h00 then v00 (15 epochs of e00's 100-epoch schedule each), inside tmux
tmux new -s probes
bash scripts/run_probes.sh            # or: bash scripts/run_probes.sh v00 ; STOP_AFTER=10 bash ...
# 4. the P2 run on the chosen mix (full schedule), inside tmux
bash scripts/run_p00.sh v00           # resume: bash scripts/run_p00.sh v00 --resume runs/<name>/weights/epoch<E>.pt
# compare everything scored so far (per-epoch means and full-MODS finals)
uv run python scripts/compare_runs.py
# resume a stopped probe to its full schedule
uv run python scripts/train.py --config configs/experiments/v00_yolo26s_mix_view_full.yaml \
    --resume runs/v00_yolo26s_mix_view_full/weights/epoch14.pt
```

`watch_epochs.py` scores each `weights/epoch<E>.pt` on SeaShips val, SDS val (vessels) and every 4th
MODS frame, with the threshold selected on SeaShips + SDS val, and writes `runs/<name>/eval_by_epoch.csv`
plus TensorBoard scalars (`runs/<name>/watch`). On this Vast instance TensorBoard runs as the portal's
"Tensorboard" service, reading `runs/` (`TENSORBOARD_LOG_DIR` in `/workspace/.env`). Per-epoch
checkpoints are 100 MB; the watcher keeps every 5th and the newest (`--keep-every 5`).

p00 also trains with haze, contrast and blur augmentation: the config's top-level `augment:` list
(Albumentations classes plus `Haze` from `src/mtd/augment/maritime.py`) replaces Ultralytics' default
Albumentations step (D15, D17). The run log's `albumentations:` line should list `Haze`.

**Visual inspection (FiftyOne, D16).** SeaShips val, SDS val (vessels) and all MODS frames with every
run's final predictions (`runs/*/eval/mix_final_*`), TP/FP/FN per run, and saved patch views. It runs
in a `uv --with` overlay, so the training venv is untouched:

```bash
export FIFTYONE_DO_NOT_TRACK=true
uv run --with fiftyone python scripts/fiftyone_app.py build      # rebuild after each new final score
bash scripts/setup_fiftyone_service.sh                           # Vast: portal service on port 10100
uv run --with fiftyone python scripts/fiftyone_app.py serve      # or serve by hand on 127.0.0.1:15151
```

Useful in the App: the saved views `<run>_eval_patches` (filter `type` fp/fn) and
`<run>_never_proposed`; filter `ground_truth` by `size_1280` or `best_<run>`, and `part` / `sequence`.

`evaluate.py` scores val by default: COCO AP/AP50/AP75, AP and recall per native-pixel size bin
(√area: tiny < 16, small 16–32, medium 32–96, large > 96), the PR/F1 curve, and the confidence
threshold selected on val (`threshold_rule: max_f1` or `min_precision`). The held-out test split is
scored once at the end, with the val threshold: `evaluate.py --split test --final`.

### Runtime report and demo videos

```bash
# latency / FPS on this machine (idle GPU): reports/tables/runtime.md (+ --device cpu --out reports/tables/runtime_cpu)
uv run python scripts/benchmark.py
# demo video with ByteTrack ids at the val-selected threshold; MODD2 frames: data/extracted/MODD2_video_data_rectified/
uv run python scripts/predict_video.py --weights runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt \
    --metrics runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49/metrics.json \
    --frames-dir data/extracted/MODD2_video_data_rectified/video_data/<sequence>/framesRectified --glob '*L.jpg' \
    --fps 10 --track --out reports/videos/<name>.mp4 --stills 2
```

### Held-out test and TensorRT

```bash
# once, at the end (user-authorised): SeaShips test + SDS test at the combined-val threshold
uv run python scripts/score_test.py --config configs/experiments/p00_yolo26s_p2_mix_v00.yaml \
    --weights runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt --final
# TensorRT engines (overlay env; TensorRT 10.x), their speed and their accuracy on val
TRT="env -u UV_NO_CACHE UV_LINK_MODE=symlink UV_CACHE_DIR=/workspace/.uvcache_trt uv run \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
  --with tensorrt-cu13==10.16.1.11 --with onnx --with onnxslim"
$TRT python scripts/export_engines.py --weights runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt \
    --name p00_ep50 --precision fp32 fp16 int8 --data data/processed/mix/v00/dataset.yaml
E=runs/p00_yolo26s_p2_mix_v00/export
$TRT python scripts/benchmark.py --models p00_trt_fp16=$E/p00_ep50_fp16.engine --precision 16 \
    --out reports/tables/runtime_tensorrt
$TRT python scripts/engine_accuracy.py --config configs/experiments/p00_yolo26s_p2_mix_v00.yaml \
    --reference runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49 --weights trt_fp16=$E/p00_ep50_fp16.engine
```

## Data split

The provided SeaShips ImageSets split is random over video frames: 77% of its test images have a
near-identical train/val frame (pHash ≤ 4 bits). The split in `data/splits/seaships/` instead keeps
every *recording* (same camera, frames ≤ 300 s apart, read from the on-screen overlay by OCR) in
one split, balanced per class; no two frames of a camera within 300 s of each other are in
different splits.
Method and checks: `reports/tables/split_seaships.md`.

## Results

_TBD — see `reports/technical_report.md`._
