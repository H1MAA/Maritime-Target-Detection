# Maritime Target Detection (CVOD01)

Detection of small, distant and low-contrast maritime vessels in coastal RGB imagery and video.
Primary dataset: SeaShips(7000). Small-vessel data: SeaDronesSee. External generalisation check: MODS.

<p align="center">
  <img src="reports/figures/readme/demo_modd2_rfdetr_s.gif" width="49%"
       alt="RF-DETR-S with ByteTrack ids on a MODD2 sequence filmed from a small boat">
  <img src="reports/figures/readme/demo_sds_rfdetr_s.gif" width="49%"
       alt="RF-DETR-S with ByteTrack ids on a SeaDronesSee drone clip">
</p>
<p align="center">
  <img src="reports/samples/grid_test_rfdetr_s.jpg" width="98%"
       alt="RF-DETR-S predictions (orange, with score) and labels (cyan) on SeaShips test (top) and SeaDronesSee test (bottom)">
</p>
<p align="center"><sub>RF-DETR-S with ByteTrack track ids on unseen video: MODD2 sequence filmed from a
small boat (left) and a SeaDronesSee validation drone clip (right). Bottom: held-out test images, SeaShips
(top row) and SeaDronesSee (bottom row); predictions in orange, labelled vessels in cyan.</sub></p>

> Status: results below; the technical report (`reports/technical_report.md`) is in progress.

## Contents

1. [Setup](#setup) · [Trained models and saved outputs](#trained-models-and-saved-outputs-optional)
2. [Data](#data) · [Splits](#splits) · [Training data](#training-data)
3. [Repository layout](#repository-layout)
4. [Usage](#usage) · [Training](#training) · [Evaluation](#evaluation) · [Analysis, runtime and videos](#analysis-runtime-and-videos)
5. [Results](#results)
6. [Visual results](#visual-results)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a CUDA 13.2-capable driver.

```bash
uv sync                   # creates .venv, installs torch (cu132) + deps + the `mtd` package (editable)
uv sync --extra detr      # adds RF-DETR (needed for the RF-DETR models only)
```

### Trained models and saved outputs (optional)

Weights, predictions and logs are not in git. To reuse the trained models or rebuild the tables without
retraining, download them from Google Drive: **[Google Drive folder](https://drive.google.com/drive/folders/1GU54DvHBuhtqiy-Hrk1S4lep79oW1XaP?usp=sharing)**

| download | contents |
|---|---|
| `cvod01_offgpu_bundle.tar.gz` (~870 MB) | `runs/`: eval outputs, saved predictions and logs of every experiment, plus the final weights (RF-DETR-S `runs/d01_rfdetr_small_mix_v00/last_ema.pth`, YOLO26s-P2 `runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt`); `data/processed/*/` annotations, `images.csv`, `boxes.csv` |
| `checkpoints/` (~2 GB) | every other weight at its repo path: saved YOLO26s-P2 epochs, the baseline and probe runs, the RF-DETR resume checkpoint, and the TensorRT engines (built for an RTX 3090 with TensorRT 10.16; rebuild them for other GPUs with `scripts/export_engines.py` / `scripts/export_rfdetr_trt.py`) |

```bash
# from the repo root
tar -xzf /path/to/cvod01_offgpu_bundle.tar.gz
cp -r /path/to/checkpoints/runs .            # optional: all other checkpoints
```

Images are not included: rebuild them with the commands in [Data](#data) and [Usage](#usage).

## Data

```bash
bash scripts/download_data.sh                # SeaShips(7000) + SeaDronesSee (~8.7 GB, resumable)
WITH_MODS=1 WITH_MODD2=1 bash scripts/download_data.sh   # also MODS / MODD2 (optional)
```

Archives go to `data/raw/`, extracted datasets to `data/extracted/`. Only `data/splits/` is versioned.

| Dataset | Images | Resolution | Labels | Role |
|---|---|---|---|---|
| SeaShips(7000) | 7,000 | 1920×1080 | VOC XML, 6 ship classes | train / val / test |
| SeaDronesSee (HF mirror, CC0) | 8,930 train + 1,547 val (test unlabeled) | drone frames, up to 5456×3632 | YOLO txt + COCO-style jsonl, 5 classes | small-vessel train / val / test |
| MODS | 8,175 stereo pairs (left used) | 1278×958 | JSON, ship / person / other | generalisation only, never trained on |
| MODD2 | video sequences from a small boat | 1278×958 | – | demo videos only |

All models detect one class, `vessel` (all SeaShips classes; SeaDronesSee `boat` and `jetski`).

### Splits

- **SeaShips:** 4,825 train / 1,061 val / 1,114 test. The provided split is random over video frames
  (77% of its test images have a near-identical train/val frame), so the split in `data/splits/seaships/`
  keeps every recording (same camera, frames ≤ 300 s apart, read from the on-screen timestamp by OCR) in
  one split. Method and checks: `reports/tables/split_seaships.md`.
- **SeaDronesSee:** its test labels are not public, so the labelled frames are re-split by source video:
  7,153 train / 1,708 val / 1,616 test (`data/splits/seadronessee/`).
- **Test splits** were scored once per model, at the threshold chosen on that model's val, and never used
  to choose a model, checkpoint or threshold: the SeaShips-only baseline on SeaShips test, and each of the
  two final models on SeaShips test and SeaDronesSee test.

### Training data

The final models are trained on SeaShips train plus 3,600 SeaDronesSee train frames from horizontal and
oblique camera views (7,435 vessels), resized to a 1280 input. This mix was chosen over a mix of
near-horizontal 1280 tiles in two short probe runs.

## Repository layout

```
configs/      data/, augment/, experiments/   one YAML per experiment
src/mtd/      data · augment · models · engine · eval · infer · bench · viz · utils
scripts/      CLI entry points (prepare_data, train, evaluate, analyze_errors, benchmark, predict_video)
notebooks/    exploration and presentation only
tests/        unit tests
data/         raw/ · extracted/ · processed/ · splits/
reports/      technical_report.md, figures/, tables/, videos/, samples/
docs/         literature review, experiment log (docs/decision_log.md)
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
# 5. SeaDronesSee: convert, then rebuild the committed split by source video
uv run python scripts/prepare_data.py --config configs/data/seadronessee.yaml
uv run python scripts/apply_split.py  --config configs/data/seadronessee.yaml
# 6. Training mixes (SeaShips + SeaDronesSee vessels; hard links, no copies)
uv run python scripts/prepare_mixes.py --config configs/data/mix_h00.yaml configs/data/mix_v00.yaml
# tests
uv run pytest
```

### Training

One YAML per experiment in `configs/experiments/`; outputs go to `runs/<experiment>/` (weights,
`experiment.yaml`, `env.json`, `eval/`). Replace `<experiment>` with a config name from the table.

```bash
uv run python scripts/train.py --config configs/experiments/<experiment>.yaml
# RF-DETR experiments: uv run --extra detr python scripts/train.py --config configs/experiments/<experiment>.yaml
```

| Model | Training data | `<experiment>` | Status |
|---|---|---|---|
| Pipeline check (1 epoch, 5% of data) | SeaShips | `smoke` | – |
| YOLO26s, SeaShips-only baseline, 1280 input | SeaShips | `e00_yolo26s_1280` | trained |
| YOLO26s, SeaShips-only, 640 input | SeaShips | `e01_yolo26s_640` | trained |
| YOLO26s, probe: near-horizontal tiles mix | SeaShips + SDS tiles | `h00_yolo26s_mix_hor_tiles` | 15 epochs |
| YOLO26s, probe: horizontal + oblique mix | training mix | `v00_yolo26s_mix_view_full` | 15 epochs |
| **YOLO26s-P2** (stride-4 head, haze/contrast/blur augmentation): **fastest model** | training mix | `p00_yolo26s_p2_mix_v00` | trained, epoch 50 used |
| **RF-DETR-S**: **most accurate model** | training mix | `d01_rfdetr_small_mix_v00` | trained, 20 epochs |
| YOLO26s-P2 on the tiles mix | SeaShips + SDS tiles | `p00_yolo26s_p2_mix_h00` | prepared, not run |
| RF-DETR-S, SeaShips only | SeaShips | `d00_rfdetr_small_1280` | prepared, not run |
| YOLO26s, SeaDronesSee only (tiles / full frames) | SeaDronesSee | `s00_yolo26s_sds_tile1280`, `s01_yolo26s_sds_full1280` | prepared, not run |

`scripts/run_p00.sh` and `scripts/run_d01.sh` wrap the two final runs (train, then score) for tmux.
During training, `scripts/watch_epochs.py --config <config>` scores every saved epoch on val and writes
TensorBoard scalars.

### Evaluation

```bash
C=configs/experiments/<experiment>.yaml; W=<path to the weights>
# validation: SeaShips val + SDS val (threshold = max F1 here) + MODS -> runs/<experiment>/eval/mix_final_*/
uv run python scripts/watch_epochs.py --config $C --final --weights $W
# held-out test, once, at the val threshold (refuses to rescore)
uv run python scripts/score_test.py --config $C --weights $W --final --table reports/tables/<name>.md
# single-dataset experiments (SeaShips only): COCO AP, size bins, PR curve on val
uv run python scripts/evaluate.py --config $C
# side-by-side table of every scored run
uv run python scripts/compare_runs.py
```

Metrics: COCO AP / AP50 / AP75, precision, recall and F1 at the val threshold, and AP and recall per
size bin (√area: tiny < 16 px, small 16–32, medium 32–96, large > 96). Add `--extra detr` to `uv run`
for RF-DETR weights (`last_ema.pth`).

### Analysis, runtime and videos

```bash
S=runs/<experiment>/eval/<folder with metrics.json + predictions>      # e.g. test_final_epoch49
uv run python scripts/analyze_errors.py   --scored $S --split test       # error tables + crop sheets
uv run python scripts/operating_points.py --scored $S                    # threshold vs misses / false alarms
uv run python scripts/robustness_test.py                                 # haze, blur, noise, low light
uv run python scripts/render_samples.py   --scored $S --part seaships sds --n 3 --min-gt 2 \
    --label "<model name>" --out reports/samples/<name>.jpg              # prediction grid
uv run python scripts/render_samples.py   --scored $S --part mods --split val --n 1 --min-gt 5 \
    --pick most-missed --zoom --label "<model name>" --out reports/samples/<name>.jpg   # worst MODS frame + zoom
# latency (idle GPU): YOLO models, then RF-DETR
uv run python scripts/benchmark.py --models <name>=<weights.pt> --imgsz 1280
uv run --extra detr python scripts/benchmark_rfdetr.py --weights <last_ema.pth>
# demo video with ByteTrack ids at the val threshold (any ordered frame folder, e.g. a MODD2 sequence)
uv run --extra detr python scripts/predict_video.py --weights <weights> --metrics <run>/eval/mix_final_*/metrics.json \
    --frames-dir <frames folder> --glob '*L.jpg' --fps 10 --track --label "<model name>" --out reports/videos/<name>.mp4
```

TensorRT (TensorRT 10.x in a temporary overlay environment):

```bash
TRT="env -u UV_NO_CACHE UV_LINK_MODE=symlink UV_CACHE_DIR=/workspace/.uvcache_trt uv run \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
  --with tensorrt-cu13==10.16.1.11 --with onnx --with onnxslim"
$TRT python scripts/export_engines.py --weights <weights.pt> --name <name> --precision fp16 int8 \
    --data data/processed/mix/v00/dataset.yaml
$TRT python scripts/benchmark.py --models <name>=runs/<experiment>/export/<name>_fp16.engine --precision 16
# RF-DETR: RF-DETR's own exporter (ONNX -> FP16 engine), then speed and boxes vs the scored model
$TRT --extra detr --inexact --with polygraphy --with onnxconverter-common python scripts/export_rfdetr_trt.py
$TRT --extra detr --inexact --with polygraphy --with onnxconverter-common python scripts/benchmark_rfdetr.py \
    --engine runs/d01_rfdetr_small_mix_v00/export/rfdetr_s_fp16.trt --frames 200 --out reports/tables/runtime_rfdetr_tensorrt
```

Interactive browsing of predictions, TP/FP/FN and error patches with FiftyOne:

```bash
export FIFTYONE_DO_NOT_TRACK=true
uv run --with fiftyone python scripts/fiftyone_app.py build
uv run --with fiftyone python scripts/fiftyone_app.py serve      # 127.0.0.1:15151
```

## Results

Two models, a speed/accuracy trade-off; both run in real time on an RTX 3090. Both are trained on the same
data, chosen and thresholded on val only, and scored once on the held-out test splits.

| | val AP / F1 | SeaShips test AP / F1 | SDS test AP / recall | SDS test tiny-vessel recall | RTX 3090 speed, 1280 input |
|---|---|---|---|---|---|
| **RF-DETR-S** (most accurate) | **0.690 / 0.960** | **0.765 / 0.952** | **0.616 / 0.893** | **0.812** | 72 FPS (TensorRT FP16) |
| **YOLO26s-P2** (fastest) | 0.621 / 0.942 | 0.701 / 0.935 | 0.548 / 0.808 | 0.598 | **112 FPS** (TensorRT FP16) |

Val = SeaShips val + SeaDronesSee (SDS) val. SDS sizes are measured at the 1280 network input (4K drone
frames shrink about 3×); tiny = under 16 px.

### Held-out test (`reports/tables/test_final.md`, `test_final_d01.md`)

**SeaShips test** (1,114 images, 1,393 ships; no tiny or small ships)

| model | AP | AP50 | precision | recall | F1 | false alarms | misses |
|---|---|---|---|---|---|---|---|
| RF-DETR-S | **0.765** | **0.978** | 0.934 | **0.971** | **0.952** | 96 | 40 |
| YOLO26s-P2 | 0.701 | 0.951 | 0.919 | 0.951 | 0.935 | 117 | 68 |
| YOLO26s, SeaShips-only baseline | 0.696 | 0.960 | 0.940 | 0.953 | 0.946 | 85 | 66 |

**SeaDronesSee test** (1,616 images, 2,998 vessels)

| model | AP | AP50 | precision | recall | F1 | false alarms | misses | recall tiny / small / medium / large |
|---|---|---|---|---|---|---|---|---|
| RF-DETR-S | **0.616** | **0.929** | 0.959 | **0.893** | **0.925** | 115 | 322 | **0.812** / 0.833 / 0.970 / 1.000 |
| YOLO26s-P2 | 0.548 | 0.869 | 0.946 | 0.808 | 0.872 | 139 | 575 | 0.598 / 0.809 / 0.953 / 1.000 |

Size bins at the 1280 input: n = 1,018 / 544 / 1,331 / 105 vessels.

### Model comparison on val

| model | val AP / F1 | SeaShips val AP | SDS val recall | SDS tiny / small recall |
|---|---|---|---|---|
| YOLO26s, SeaShips only | 0.279 / 0.570 | 0.680 | 0.209 | 0.000 / 0.138 |
| YOLO26s + SDS vessels (15-epoch probe) | 0.594 / 0.913 | 0.624 | 0.883 | 0.631 / 0.887 |
| YOLO26s-P2, epoch 50 | 0.621 / 0.942 | 0.679 | 0.936 | 0.839 / 0.939 |
| YOLO26s-P2, epoch 100 (overfits) | 0.601 / 0.919 | 0.668 | 0.895 | 0.664 / 0.894 |
| **RF-DETR-S, epoch 20** | **0.690 / 0.960** | **0.762** | **0.951** | **0.893 / 0.939** |

- **Overall mAP hides small-target failure:** the SeaShips-only model scores AP50 0.96 on SeaShips but
  finds none of the tiny SDS vessels. Adding SDS vessels to training is the main gain; a different
  detector family (RF-DETR-S) is the second.
- RF-DETR-S was near its best after one epoch (its val mAP stayed at 0.67–0.69 over 20 epochs).
- At equal epochs, the P2 head and haze/blur augmentation showed no measurable gain over plain YOLO26s.

### Errors, operating point and robustness (YOLO26s-P2)

- **Misses dominate** on SDS test (4:1 over false alarms); 89% of misses are tiny or small, and
  nearly half sit in one test video of distant sailboats on the horizon. False alarms are mostly unlabelled boats (SeaShips) and swimmers or
  buoys (SDS), about 0.1 per image. Crop sheets: `reports/figures/errors/`.
- **Operating point** (`reports/tables/operating_points.md`): lowering the threshold from 0.271 to 0.111
  removes 15% of misses for 0.03 more false alarms per image.
- **Robustness** (`reports/tables/robustness.md`): large ships are unaffected by any tested degradation;
  tiny-vessel recall drops 0.05 under strong haze, 0.09 under strong blur, 0.19 in low light and 0.49
  under strong sensor noise. False alarms never rise.

### Generalisation (MODS, never trained on)

| model | AP50 | precision | recall | small / large ship recall |
|---|---|---|---|---|
| RF-DETR-S | 0.296 | 0.61 | 0.226 | 0.045 / 0.516 |
| YOLO26s-P2 | 0.159 | 0.68 | 0.105 | 0.038 / 0.231 |

Most misses are boats moored against quays and shorelines at eye level, a scene type neither training
set shows: the gap is training-data coverage, not target size.

<p align="center">
  <img src="reports/samples/mods_missed_rfdetr_s.jpg" width="98%"
       alt="MODS frame: RF-DETR-S finds the close sailboat but misses the boats moored along the quay">
</p>
<p align="center"><sub>MODS frame with the most missed vessels for RF-DETR-S. Left: the close sailboat is
found (orange); the boats moored along the quay (cyan labels) are not. Right: 3.3× zoom on the quay.</sub></p>

### Runtime (RTX 3090, batch 1, 1920×1080 frames, end to end; `reports/tables/runtime*.md`)

| model, 1280 input | ms / frame | FPS | accuracy vs scored model |
|---|---|---|---|
| YOLO26s-P2, PyTorch FP16 | 15.3 | 65 | reference |
| **YOLO26s-P2, TensorRT FP16** | **8.9** | **112** | unchanged |
| YOLO26s-P2, TensorRT INT8 | 7.4 | 135 | SeaShips AP −0.02 |
| YOLO26s-P2, CPU (AMD EPYC 7B12) | 198 | 5 | – |
| RF-DETR-S, PyTorch FP32 (as scored) | 81.0 | 12 | reference |
| RF-DETR-S, PyTorch FP16 + CUDA graph | 18.9 | 53 | same boxes |
| **RF-DETR-S, TensorRT FP16** | **14.0** | **72** | same boxes (263 / 263 on 200 frames) |

RF-DETR-S has 33.9 M parameters against 9.7 M for YOLO26s-P2. RF-DETR's timings use 8 CPU threads: with
torch's default 64 threads on this 128-core host, its CPU-side pre/post-processing alternated between fast
and slow calls (TensorRT mean 37 ms, median 14 ms). YOLO's timing is the same either way (8.9 ms).

## Visual results

Demo videos with ByteTrack track ids at each model's val threshold (`reports/videos/`):

| sequence | RF-DETR-S | YOLO26s-P2 |
|---|---|---|
| MODD2 kope75, small boat in the Koper bay (415 frames, 10 fps) | [mp4](reports/videos/modd2_kope75-00-00013780-00014195_rfdetr_s.mp4) | [mp4](reports/videos/modd2_kope75-00-00013780-00014195_yolo26s_p2.mp4) |
| SDS val drone clip NorthSea 0116 (120 frames, 4 fps) | [mp4](reports/videos/sds_val_NorthSea_0116_rfdetr_s.mp4) | [mp4](reports/videos/sds_val_NorthSea_0116_yolo26s_p2.mp4) |
| four more MODD2 sequences | – | `reports/videos/modd2_*_p00.mp4` |

Prediction grids and stills: `reports/samples/` (RF-DETR-S test grid above). Error crops:
`reports/figures/errors/`, `reports/figures/mods_errors/`. Robustness examples:
`reports/figures/robustness_examples.jpg`. Full experiment log: `docs/decision_log.md`.
