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

## Data split

The provided SeaShips ImageSets split is random over video frames: 77% of its test images have a
near-identical train/val frame (pHash ≤ 4 bits). The split in `data/splits/seaships/` instead keeps
every *recording* (same camera, frames ≤ 300 s apart, read from the on-screen overlay by OCR) in
one split, balanced per class; no two frames of a camera within 300 s of each other are in
different splits.
Method and checks: `reports/tables/split_seaships.md`.

## Results

_TBD — see `reports/technical_report.md`._
