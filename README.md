# Maritime Target Detection (CVOD01)

Detection of small, distant and low-contrast maritime vessels in coastal RGB imagery and video.
Primary dataset: SeaShips(7000). External generalisation check: MODS.

> Status: results below; the technical report (`reports/technical_report.md`) is in progress.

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
# SeaDronesSee small-object track: convert, split by source video (s00/s01 SDS-only runs: prepared, not run;
#   superseded by the joint SeaShips + SDS mixes below, D12)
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
# DETR comparison (Apache-2.0 RF-DETR): d01 on the v00 mix (run, R14); d00 (SeaShips only) prepared, not run
uv sync --extra detr
bash scripts/run_d01.sh          # train within a time budget, score the last EMA model on val + MODS, then test once
uv run --extra detr python scripts/benchmark_rfdetr.py     # RF-DETR runtime -> reports/tables/runtime_rfdetr.md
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

**Headline: two models, a speed/accuracy trade-off.** Both are trained on the same data (SeaShips train +
SDS vessels from horizontal and oblique drone views), chosen and thresholded on val only, and scored once
on test.

| | val AP / F1 | SeaShips test AP / F1 | SDS test AP / recall | SDS test tiny recall (1280 input) | RTX 3090, 1280 input |
|---|---|---|---|---|---|
| **most accurate: RF-DETR-S (d01, R14)** | **0.690 / 0.960** | **0.765 / 0.952** | **0.616 / 0.893** | **0.812** | 28 FPS (fp16 CUDA graph; 12 FPS as scored) |
| **real-time: YOLO26s-P2 (p00, D18)** | 0.621 / 0.942 | 0.701 / 0.935 | 0.548 / 0.808 | 0.598 | **112 FPS** (TensorRT FP16) |

RF-DETR-S is better on every split (val, both tests, MODS), but slower: at its fastest (35 ms) it
takes 2.3× the YOLO model's PyTorch time and 4× its TensorRT time. RF-DETR's TensorRT speed was not measured. Unless stated otherwise, the sections below (errors,
operating points, robustness, videos) cover the YOLO model, which is called "the final model" there; RF-DETR
was trained last and has only the scores in R14 and its runtime.

**Final model (real-time):** YOLO26s with a P2 (stride-4) head, class-agnostic `vessel`, 1280 input, trained on
SeaShips train + SeaDronesSee (SDS) vessels from horizontal and oblique drone views, with haze,
contrast and blur augmentation; checkpoint of epoch 50 (`runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt`),
confidence threshold 0.271. Checkpoint (highest val F1 among the saved every-5th-epoch checkpoints; epoch
40 ties, 0.9416 vs 0.9418) and threshold (max F1) were chosen on SeaShips val + SDS val only (D18, R12);
each test split was scored once at the end (R9). Full history: `docs/decision_log.md`.
SDS sizes are given at the 1280 network input: its 4K drone frames are shrunk about 3× before the
detector sees them, so native-pixel bins (D3) would put almost no SDS vessel in the tiny bin.

### Held-out test (`reports/tables/test_final.md`)

| model | test set | AP@0.5:0.95 | AP@0.5 | P | R | F1 | FP / FN |
|---|---|---|---|---|---|---|---|
| **final (p00, epoch 50)** | SeaShips test, 1,114 images, 1,393 ships | **0.701** | 0.951 | 0.919 | 0.951 | 0.935 | 117 / 68 |
| SeaShips-only baseline (e00) | SeaShips test | 0.696 | 0.960 | 0.940 | 0.953 | 0.946 | 85 / 66 |
| **final (p00, epoch 50)** | SDS test (vessels), 1,616 images, 2,998 vessels | **0.548** | 0.869 | 0.946 | 0.808 | 0.872 | 139 / 575 |
| RF-DETR-S (d01, R14; `test_final_d01.md`) | SeaShips test | 0.765 | 0.978 | 0.934 | 0.971 | 0.952 | 96 / 40 |
| RF-DETR-S (d01, R14) | SDS test | 0.616 | 0.929 | 0.959 | 0.893 | 0.925 | 115 / 322 |

By target size (√area; native pixels, and at the 1280 network input for SDS's 4K frames):

| test set | AP tiny / small / medium / large | recall tiny / small / medium / large |
|---|---|---|
| SeaShips (no tiny or small ships) | – / – / 0.652 / 0.705 | – / – / 0.969 / 0.950 |
| SDS, native size bins | – (n = 2) / 0.352 / 0.479 / 0.665 | – (n = 2) / 0.439 / 0.804 / 0.955 |
| SDS, size at the 1280 input | | **0.598** / 0.809 / 0.953 / 1.000 (n = 1,018 / 544 / 1,331 / 105) |
| SDS, size at the 1280 input, RF-DETR-S (d01) | | **0.812** / 0.833 / 0.970 / 1.000 |

- Small-vessel training did not cost SeaShips accuracy (AP 0.701 vs 0.696). The two models use
  different val thresholds (0.271 vs 0.335), so only AP is like for like; F1 −0.011 and 32 more false
  alarms are within single-run noise.
- **Overall mAP hides small-target failure:** the SeaShips-only baseline scores AP50 0.96 on SeaShips
  but finds **none** of the tiny and 14% of the small SDS val vessels at the network input (recall 0.21
  overall, R2/R3). The final model finds 60% of vessels under 16 px at the network input on SDS test
  (84% on val).
- SDS test is lower than val, and not only because of its view mix: recall falls inside each camera
  view too (near-horizontal 0.91 → 0.64). The misses sit in a few test videos: one video of distant
  sailboats on the horizon holds 47% of them (R9, R11). With 9 videos per split, val did not contain
  this case.
- "Small" here means small in pixels, mostly in drone views. Distant vessels at eye level, against a
  shoreline (MODS, MODD2), are not solved (below).

### Model comparison on val (combined SeaShips val + SDS val; D18)

| model | what changes | thr | val AP / F1 | SeaShips AP | SDS R | SDS tiny / small R (1280 input) |
|---|---|---|---|---|---|---|
| e00 | SeaShips only, 1280 | 0.064 | 0.279 / 0.570 | 0.680 | 0.209 | 0.000 / 0.138 |
| e01 | SeaShips only, 640 (R1; SeaShips val only) | 0.505 | – | 0.663 | – | – |
| v00 | + SDS vessels (horizontal and oblique views), 15 epochs | 0.387 | 0.594 / 0.913 | 0.624 | 0.883 | 0.631 / 0.887 |
| **p00 epoch 50** | + P2 head, haze/contrast/blur, 50 epochs | 0.271 | **0.621 / 0.942** | 0.679 | 0.936 | **0.839 / 0.939** |
| p00 epoch 100 | same, end of schedule (overfits the SDS videos, R4) | 0.190 | 0.601 / 0.919 | 0.668 | 0.895 | 0.664 / 0.894 |
| *v00, mean of epochs 11–15* | equal-epoch check (per-epoch watcher, R12) | – | 0.583 / 0.923 | 0.611 | 0.911 | 0.752 / 0.911 |
| *p00, mean of epochs 11–15* | equal-epoch check | – | 0.577 / 0.917 | 0.589 | 0.901 | 0.710 / 0.894 |
| **d01 RF-DETR-S, last epoch (20)** | other detector family (DINOv2 backbone), same v00 mix, 20 epochs (D19, R14) | 0.353 | **0.690 / 0.960** | **0.762** | **0.951** | **0.893 / 0.939** |

- **The measurable improvement is the data.** Adding SDS vessels (e00 → v00) takes tiny-vessel recall
  from 0 to about 0.75 with SeaShips held. At equal epochs the P2 head plus haze/contrast/blur
  augmentation shows **no measurable gain** over v00 (rows in italics; epoch-to-epoch noise is ±0.08 on
  tiny recall), so p00's lead at epoch 50 comes from training longer (v00 was a 15-epoch probe). P2 and
  the augmentations are kept as design choices that cost about 2 ms, not as proven gains; their effects
  are also confounded with each other (D15).
- **The detector family is the other measurable gain.** RF-DETR-S on the same data beats every YOLO run
  on val, and was already ahead after its first epoch (RF-DETR's own val mAP 0.676, flat at 0.67–0.69 for
  the remaining 19 epochs, R14), so the 20-epoch budget did not hold it back. It has 3.5× the parameters
  of p00 (33.9 M vs 9.7 M) and a COCO-pretrained DINOv2 backbone, so this compares two setups as run, not
  the architectures at equal cost.

### Errors (`reports/tables/errors_test.md`, crop sheets in `reports/figures/errors/`, R11)

- **Misses dominate.** On SDS test, misses outnumber false alarms 4:1. 89% of misses are tiny or small at
  the network input, and three of the 9 test videos hold 88% of them: distant sailboats on the horizon, a
  washed-out overcast horizon, and a top-down view. On SeaShips the few misses are ships in tight groups boxed differently from the
  annotation.
- **On these test sets, false alarms are not waves or glare.** On SeaShips they are mostly real but
  unlabelled boats or parts of ships (from a sample of crops). On SDS they are people in the water (swimmers in life jackets, life rings: 35%) and buoys.
  Sun glare and port cranes gave none in the MODD2 video (R8); on MODS a few false alarms are sun
  glitter and unlabelled moored boats (R5). About 0.1 false alarms per image.

### Operating point: misses vs false alarms (`reports/tables/operating_points.md`, val)

| threshold rule (chosen on val) | thr | P | R | false alarms / image | misses | SDS tiny R (1280) |
|---|---|---|---|---|---|---|
| max F1 (reported) | 0.271 | 0.942 | 0.941 | 0.096 | 271 | 0.839 |
| recall ≥ 0.95 | 0.111 | 0.927 | 0.950 | 0.125 | 230 | 0.873 |
| recall ≥ 0.96 | 0.007 | 0.689 | 0.960 | 0.720 | 184 | 0.904 |
| precision ≥ 0.97 | 0.659 | 0.970 | 0.856 | 0.044 | 664 | 0.461 |

A missed vessel (collision risk, an unseen intruder) usually costs more than an operator dismissing a
false alarm, so a surveillance deployment should sit at or slightly below max F1. Moving from 0.271 to
0.111 removes 15% of the misses (and raises tiny-vessel recall 0.84 → 0.87) for 0.03 more false alarms
per image. That is 0.7 per second at 25 fps before tracking; requiring a track to persist over a few
frames (ByteTrack, as in the videos) removes most single-frame false alarms. Going further (recall 0.96)
costs 7.5× the false alarms. On SDS test, 279 of the 575 misses were scored below the threshold (R11),
so a lower threshold recovers part of them; the other 296 were never proposed and need better data.

### Robustness to image degradation (`reports/tables/robustness.md`, R13)

SeaShips val + SDS val re-scored under fixed perturbations (`src/mtd/augment/perturb.py`; example:
`reports/figures/robustness_examples.jpg`), each model at its own val threshold. Change in recall vs clean:

| condition | final model: SDS tiny / SeaShips | v00 (no haze/blur augmentation): SDS tiny / SeaShips |
|---|---|---|
| haze, strong (outside the training range) | −0.05 / −0.01 | −0.35 / −0.15 |
| motion blur 15 px (vibration) | −0.09 / −0.02 | −0.16 / −0.08 |
| sensor noise σ 20 | −0.49 / −0.03 | −0.38 / −0.05 |
| low light | −0.19 / −0.01 | −0.27 / −0.03 |
| JPEG q20 / overexposure / mild haze, blur, noise | −0.01 to −0.08 / ≤ −0.01 | −0.03 to −0.08 / ≤ −0.01 |

Large ships are robust under every condition; tiny vessels are not. False alarms do not rise under any
condition (precision 0.94–0.97). The final model resists haze and blur, which it was augmented for, far
better than v00, but not noise and low light, which it was not: those are the next augmentations
(caveat: p00 also differs from v00 in the P2 head and in training length).

### Generalisation to other cameras (MODS, MODD2; never trained on)

MODS was never used for the checkpoint or the threshold. It was one input when choosing the v00 data mix
over h00 (R3); v00 also won on SDS val, so that choice stands without it.

MODS (7,754 frames from a small boat in a marina and bay, 26,657 ships) is the hard external check:
final model AP50 0.159 (pycocotools; 0.154 with all-point interpolation), precision 0.68, recall 0.105
(R5, R6, D18). Most misses are boats moored against quays and
shorelines at eye level, a scene type neither training set shows. A COCO-pretrained detector, without any fine-tuning, finds
2–10× more of them than our fine-tuned v00 / p00 (R6; on the same every-4th MODS frames AP50 0.275 vs v00's 0.141, R5), so
fine-tuning narrowed "vessel" to the training scenes: the gap is training-data coverage, not target size. MODS also boxes only the hull:
with a matching rule that accepts the taller whole-vessel box, the final model's precision rises from 0.68
to 0.83 but recall only from 0.105 to 0.128 (`reports/tables/matching_check_final.md`). Against v00, the final model has higher MODS recall overall (0.105 vs 0.085; small ships 0.038 vs
0.012) but lower on large ships (0.231 vs 0.294), and on MODD2 video it keeps a close dinghy in fewer
frames (R8, R12).
RF-DETR-S (d01, same evaluator, never tuned on MODS) roughly doubles these: AP50 0.296, recall 0.226
(large ships 0.52 vs 0.23), precision 0.61; small MODS ships stay at about 4% recall, so the
data-coverage conclusion stands (R14).

### Runtime (RTX 3090, batch 1, 1920×1080 frames, end to end; `reports/tables/runtime*.md`, R7, R10)

| final model, 1280 input | ms / frame | FPS | accuracy on val |
|---|---|---|---|
| PyTorch FP16 | 15.3 | 65 | reference |
| **TensorRT FP16** | **8.9** | **112** | unchanged |
| TensorRT INT8 | 7.4 | 135 | SeaShips AP −0.02 |
| PyTorch FP32 on CPU (AMD EPYC 7B12) | 198 | 5 | – |

| RF-DETR-S (d01), 1280 input (`reports/tables/runtime_rfdetr.md`, R14) | mean ms / frame | median | FPS | boxes vs the scored model |
|---|---|---|---|---|
| PyTorch FP32, as scored | 81.3 | 81.2 | 12 | reference |
| RF-DETR predictor FP16 | 49.7 | 33.5 | 20 | identical |
| RF-DETR predictor FP16 + CUDA graph | **35.3** | 17.5 | **28** | identical |

The FP16 predictor's calls alternate between about 17 ms and 40–80 ms (40% slow), independent of the frame
and of warm-up; the cause (likely host-side pre/post-processing) was not isolated, so the mean is reported.
No TensorRT engine was built for RF-DETR.

### Visual results

Demo videos with ByteTrack ids at the operating threshold: `reports/videos/` (MODD2 sequences at 10 fps;
an SDS val drone clip). Stills: `reports/samples/`. Error crops: `reports/figures/errors/`,
`reports/figures/mods_errors/`. Interactive browsing: FiftyOne (above).
