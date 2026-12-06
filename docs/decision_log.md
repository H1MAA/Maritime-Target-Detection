# Decision log

The running record behind the technical report. For each decision it gives the choice, the alternatives, the evidence and the impact. The newest entry comes last.

## D1 · Split SeaShips by recording, using OCR'd overlay timestamps (2026-12-06)
- **Choice:** 70/15/15 split of recording groups.
  - A recording group is the frames of one camera that are ≤ 300 s apart, using camera and time read from the burnt-in overlay.
  - Groups are balanced per class.
- **Alternatives considered:**
  - The provided ImageSets split.
  - pHash near-duplicate grouping. It chained into one component holding about 50% of the images.
  - Fixed blocks of image IDs. These leaked, because IDs are not globally time-ordered.
- **Evidence:**
  - The provided split leaks: 77% of its test images have a train/val twin within 4 bits of pHash.
  - Our split:
    - 0 cross-split frames within 300 s of each other;
    - class shares within 0.4 pp of each other across splits;
    - the remaining pHash similarity is shared background (closest pairs checked by eye).
  - Details: `reports/tables/split_seaships.md`.
- **Impact:** test scores measure generalisation to new passages, not memorised frames. The interviewer accepted this approach.

## D2 · Class-agnostic headline metrics (2026-12-06)
- **Choice:** a single "vessel" class (`single_cls`). The 6-class model is an extra experiment.
- **Why:** the brief's objective is reliable vessel detection, especially of small and distant targets. The interviewer confirmed that class-agnostic is acceptable.

## D3 · Size definition: native-pixel √area bins (2026-12-06)
- **Choice:** tiny < 16, small 16–32, medium 32–96, large > 96 px, measured in the original image.
- **Alternatives considered:**
  - COCO bins only (small < 32²). Too coarse for distant targets.
  - Size measured at the network input. It depends on the model, so the "small" set would change with the input size and break the resolution ablation.
- **Basis:** COCO, with the small bin split the AI-TOD way (TinyPerson, AI-TOD and SODA use similar absolute bins). Input-scale size is used only to explain failures: stride 8 means a native 32 px ship is about 2.7 cells at 1280 input.

## D4 · Baseline model: YOLO26s at 1280, plus a 640 ablation (2026-12-06)
- **Choice:**
  - YOLO26s, COCO-pretrained, with Ultralytics default augmentation.
  - Input 1280 for e00, 640 for e01, with everything else identical.
- **Alternatives considered:**
  - YOLO11s. The previous generation.
  - RF-DETR / D-FINE. Apache-licensed and reported stronger on small ships, but slower and more setup.
- **Why:** fast to train and deploy, with ONNX/TensorRT export and built-in tracking. A P2-head yaml ships with the library for a later ablation. RF-DETR is wired in as an optional comparison (`d00`), to be run once the baseline numbers are in.
- **Caveat:** Ultralytics is AGPL. That is a deployment consideration for the report.

## D5 · Evaluation protocol and threshold selection (2026-12-06)
- **Choice:**
  - Our own evaluator works on COCO-JSON predictions from any backend. It reports pycocotools AP with custom size bins.
  - Operating points use greedy class-agnostic matching at IoU 0.5.
  - The confidence threshold is selected on val (max F1 by default, or best recall at a precision floor).
  - Test is scored once, with the val threshold. The `--final` flag guards it.
- **Evidence:** on the smoke run our AP matched Ultralytics' own validation (AP50 0.003 vs 0.0032).

## F1 · Finding: SeaShips has almost no small targets (2026-12-06)
- The val split has **0 tiny and 2 small boxes out of 1,407**, and 91% of all boxes are COCO "large".
- So small-object performance cannot be measured on SeaShips alone. This motivates SeaDronesSee and/or simulated far-field targets. The choice of option A, B or C for SeaDronesSee is still open.
