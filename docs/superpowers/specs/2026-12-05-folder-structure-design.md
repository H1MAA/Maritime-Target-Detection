# Folder structure — design (short)

**Date:** 2026-12-05 · **Size:** small change (scaffold only, no product code)

## Intent
CVOD01 is graded on engineering judgment, reproducibility and measurable improvement. The repo must let a
reviewer re-run every reported number (data prep → train → eval → error analysis → benchmark) with one
command per stage, on the RTX 3060 locally or on a cloud RTX 4090, and find the report/figures easily.

## Goals / non-goals
- Goals: clear separation of library code, entry points, experiment configs, data, outputs and the report;
  every experiment = one config file; leakage-safe split files versioned in the repo.
- Non-goals: writing any pipeline code now (only empty modules / placeholders).
- Anti-goals: notebooks that hold logic the numbers depend on; datasets or weights committed to git.

## Approaches
- **A. Package + CLI scripts + per-experiment configs** — *chosen by the user.* Reproducible, portable to cloud.
- B. Notebook-driven with a helper module — faster to start, weak reproducibility, rejected.

## Layout
```
Maritime-Target-Detection/
├── pyproject.toml  uv.lock  .python-version  .gitignore  README.md
├── configs/
│   ├── data/            seaships.yaml, mods.yaml          # paths, class names, split files
│   ├── augment/         maritime.yaml                      # augmentation policy (+ rationale comments)
│   └── experiments/     e00_baseline.yaml, e01_….yaml      # one file per ablation row in the report
├── src/mtd/                                               # importable package ("maritime target detection")
│   ├── data/            download, VOC→YOLO/COCO conversion, near-duplicate grouping, split, stats
│   ├── augment/         custom physically-plausible augs (haze, glare, vibration blur, …)
│   ├── models/          model factory + custom model yamls (e.g. P2 head)
│   ├── engine/          train / validate wrappers
│   ├── eval/            COCO metrics, size-bin breakdown, PR + threshold selection, FP/FN categorisation
│   ├── infer/           image/video prediction, SAHI slicing, tracking
│   ├── bench/           export (ONNX/TensorRT) + latency/FPS measurement
│   ├── viz/             drawing, galleries, plots
│   └── utils/           config loading, seeding, logging, paths
├── scripts/             thin CLI entry points: prepare_data, train, evaluate, analyze_errors,
│                        benchmark, predict_video  (each: `uv run python scripts/<x>.py --config …`)
├── notebooks/           01_eda.ipynb, 02_error_analysis.ipynb — exploration/presentation only
├── tests/               unit tests for conversion, split, metrics
├── data/                (git-ignored except splits/)
│   ├── raw/             downloaded archives (scripts/download_data.sh)
│   ├── extracted/       extracted originals (SeaShips7000/, mods/)
│   ├── processed/       converted datasets (YOLO/COCO)
│   └── splits/          train/val/test id lists — COMMITTED for reproducibility
├── runs/                (git-ignored) training/eval outputs per experiment
├── weights/             (git-ignored) pretrained + best checkpoints
├── reports/
│   ├── technical_report.md
│   ├── figures/  tables/  videos/  samples/
└── docs/
    ├── assignment/CVOD01.pdf
    ├── literature_review.md
    └── superpowers/specs/
```

## Calls made by Claude (correctable)
- Package name `mtd`, src layout, built with hatchling so `uv sync` installs it editable (`package = true`).
- CLI as `scripts/*.py` thin wrappers over `mtd` (not `[project.scripts]`) — simplest for reviewers to read.
- `CVOD01.pdf` moved into `docs/assignment/`.
- `git init` with a `.gitignore` covering `data/` (except `data/splits/`), `runs/`, `weights/`, `.venv/`.
- Each folder gets a placeholder (`__init__.py` / `.gitkeep`); README gets a skeleton with setup + download commands.

## Left to the builder
File contents of the pipeline modules — decided in later design/plan rounds.
