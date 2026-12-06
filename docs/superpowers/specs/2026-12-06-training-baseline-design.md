# First training run: baseline detector + framework-neutral evaluation

**Status:** approved in conversation on 2026-12-06, with approach 3 and YOLO26s. Not committed until the user says go.

## Intent
- Produce a reproducible baseline that becomes the first row of the ablation table.
- Run it on the vast.ai RTX 3090 24GB.
- Follow the interviewer's protocol:
  - class-agnostic headline metrics;
  - model and threshold selection on val only;
  - test evaluated once, at the end, with the val-selected threshold.

## Approaches considered
1. **Ultralytics YOLO with a config wrapper.** Fastest to build. It comes with export and tracking, but it is AGPL.
2. **Apache-licensed DETR (RF-DETR / D-FINE).** Stronger reported small-object AP. The costs are slower training and inference and more setup.
3. **Chosen: 1 now, plus framework-neutral evaluation.**
   - Every backend writes COCO-JSON predictions, which our own evaluator scores.
   - The evaluator gives AP per native-pixel size bin, PR/F1 curves and the threshold selection.
   - 2 can be added later as a comparison row. The user decides on DETRs after the first numbers.

## Decided
- **Baseline:** YOLO26s (COCO-pretrained), class-agnostic (`single_cls`), SeaShips split from `data/splits/seaships`.
- **Two runs:**
  - e00 at 1280, the primary run;
  - e01 at 640, which shows the effect of input size.
- **Augmentation:** Ultralytics defaults. The baseline is plain on purpose; augmentation is an ablation later.
- **DETR option:** RF-DETR is an optional `detr` extra (`uv sync --extra detr`). It trains from a Roboflow-style COCO export of our split that contains only train and valid, so test is never exposed. The config is ready but the model isn't trained yet.

## Builder's calls (correctable)
- **Experiment config** (`configs/experiments/<name>.yaml`) has these keys:
  - `name`, `data` (the data config);
  - `class_agnostic`;
  - `model: {framework, weights}`;
  - `train:`, passed straight to the framework's trainer;
  - `eval: {imgsz, conf, iou_match, threshold_rule, min_precision, size_bins}`.
- **Run directory** is `runs/<name>/`, with weights in `runs/<name>/weights/best.pt` (Ultralytics) or `.../checkpoint_best_total.pth` (RF-DETR).
  - It also holds `experiment.yaml` (a copy of the config) and `env.json` (versions, GPU, git commit).
  - `train.py` refuses to overwrite a run that already has weights unless `--force` is given.
- **Size bins**, by √area in native pixels: tiny < 16, small 16–32, medium 32–96, large > 96. These are COCO's bins with "small" split the AI-TOD way. AP uses pycocotools with a custom `areaRng`.
- **Operating point:**
  - Detections are matched to ground truth greedily by score at IoU 0.5, class-agnostic.
  - Rules: `max_f1` (default) or `min_precision` (highest recall at precision ≥ p).
  - The selected threshold is stored in `runs/<name>/eval/val/threshold.json`.
- **Test guard:** `evaluate.py --split test` requires `--final` and an existing val `threshold.json`. It never selects anything on test.
- **Outputs per split:** `predictions.json` (COCO results), `metrics.json`, `pr_curve.csv`.
