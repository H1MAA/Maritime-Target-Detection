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
- So small-object performance cannot be measured on SeaShips alone. This motivates SeaDronesSee and/or simulated far-field targets (resolved in D6: option A).

## D6 · SeaDronesSee as a separate small-object track: option A (2026-12-06)
- **Choice:**
  - Train a class-agnostic detector on SeaDronesSee and report on its own held-out split.
  - Later, test SeaDronesSee pretraining on SeaShips.
  - Separately, score the SeaShips models (e00/e01) zero-shot on SeaDronesSee (option C).
- **Alternatives considered:**
  - B, joint training on a merged "vessel" class. It drops swimmers and buoys, which make up most of SeaDronesSee's small objects, and it hides whether one dataset helps or hurts the other.
  - C on its own. The viewpoint gap means it says little about small objects.
- **Class definition (builder's call):** one "object" class covering all 5 SeaDronesSee classes (swimmer, boat, jetski, buoy, life-saving appliance), since these are the maritime objects in the brief. A vessel-only variant (boat + jetski) remains possible.

## D7 · SeaDronesSee split by source video (2026-12-06)
- **Choice:** pool the official train and val (10,477 labelled images) and re-split 70/15/15 by `source`, giving 39 groups.
  - DJI videos form one group per file.
  - The Trinity stills have no frame order and their IDs run continuously, so the RGB set and the multispectral set are each one group.
  - Groups are balanced on class shares and on size-bin shares.
- **Evidence:**
  - The official val shares **34 of 34** source videos with train (100% of val images), the same leak as SeaShips.
  - Our split (dry run from the metadata): 0 shared videos; class and size-bin shares balanced within about 1–5 pp; tiny objects 5.6–5.9% in every split.
- **Limitation:** both Trinity groups land in train, so val and test contain no high-altitude Trinity stills.

## D8 · Native-resolution tiling for SeaDronesSee (2026-12-06)
- **Choice:** Ultralytics' built-in tiling, with 1280 px tiles cut in source pixels and 20% overlap, at imgsz 1280. The same tiling is used at prediction time, with tiles merged back per image.
- **Why:** frames range from 1230×932 to 5456×3632. The median object is about 40 px, and shrinking a 4K frame to 1280 cuts it to about 13 px, under 2 cells at stride 8.
- **Ablation:** s01 runs full frames resized to 1280, which measures what tiling buys.
- **Cost:** about 8–15 tiles per large frame, so epochs are long. Runs are capped with `time: 10` (hours).

## R1 · Baseline results on SeaShips val: e00 (1280) vs e01 (640) (2026-12-07)
| run | epochs (best) | train h | AP | AP50 | AP75 | AP_medium (n=128) | AP_large | conf* | P | R | F1 | FP | FN | img/s† |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e00 1280 | 84 (54) | 3.04 | 0.680 | 0.959 | 0.754 | 0.555 | 0.691 | 0.335 | 0.945 | 0.945 | 0.945 | 77 | 78 | 44 |
| e01 640 | 100 (70) | 1.27 | 0.663 | 0.951 | 0.738 | 0.566 | 0.673 | 0.505 | 0.959 | 0.923 | 0.941 | 55 | 109 | 56 |

\* The max-F1 threshold, selected on val. † End-to-end prediction throughput including disk reads; this is not the latency benchmark.

- **1280 helps a little overall, at 2.4× the training time:** +1.7 AP, +0.8 AP50, F1 0.945 vs 0.941. On SeaShips the gain is in recall: 31 fewer false negatives, but 22 more false positives at the chosen thresholds.
- **Medium targets** (n=128): recall rises from 0.844 to 0.883 at 1280, while AP_medium is slightly lower (0.555 vs 0.566). Higher resolution finds more of them but scores them less cleanly.
- **The small bin has only 2 boxes,** so AP_small (0.70 vs 0.40) is noise and is not reported as a result. SeaShips cannot rank models on small targets (see F1).
- **Detection is nearly saturated** (AP50 0.96). The AP75 gap (about 0.75) points to box tightness, not missed ships, as the main remaining error on SeaShips.
- **Single seed:** differences of 1–2 AP may be within run-to-run noise.

## D9 · Zero-shot scoring of SeaShips models: vessel GT only, every image kept (2026-12-07)
- **Choice:** when e00/e01 are scored on another dataset (`evaluate.py --data`), the GT is cut to that dataset's vessel categories by name with `--gt-classes` (SeaDronesSee: `boat,jetski`), then made class-agnostic.
  - Every image is kept, so detections on images without vessels still count as false positives.
  - Detections on the dropped classes (swimmers, buoys, life-saving appliances) count as false positives too: a vessel detector that fires on a swimmer raises a false vessel alarm.
  - The threshold is the model's own SeaShips val threshold; nothing is selected on the external data.
  - `--tile N` adds a native-tiling variant (N-pixel tiles, 20% overlap) of the same run, and `--split all` scores a whole external dataset that has no split of its own (MODS). `all` is refused for a dataset with its own train/val/test split, since its `all.json` contains that dataset's held-out test.
- **Alternatives considered:**
  - All SeaDronesSee classes as GT (D6's "object" class). SeaShips has no swimmers or buoys, so recall would measure the label mismatch, not vessel detection.
  - Non-vessel boxes as ignore regions, where detections on them are neither TP nor FP. It is fairer on precision, but needs ignore handling in both pycocotools and our greedy matcher. Not done; the error analysis can instead count how many false positives overlap a non-vessel box.
  - Dropping images without vessels. It hides false alarms on open water, which is the main operational cost.
  - Re-selecting the threshold on the external data. That would be selection on the data being scored.
- **Evidence (SeaDronesSee val, our split):**
  - 1,708 images and 12,474 boxes, of which 3,203 are vessels, in 1,364 images. The other 344 images have no vessel.
  - Vessel boxes by native size: 0 tiny, 150 small, 1,326 medium, 1,727 large. Across all classes it is 729 tiny and 4,011 small, almost all swimmers and buoys.
- **Impact:**
  - The vessel-only zero-shot numbers measure transfer to a new viewpoint (top-down drone) and resolution, **not** tiny-vessel detection: SeaDronesSee has no tiny vessels. Small-object performance comes from the SeaDronesSee-trained runs (s00/s01) over all classes.
  - Precision is pessimistic wherever the model fires on swimmers or buoys. Report it with that caveat.
  - Output folders carry the options, e.g. `eval/seadronessee_val_tile1280_gt-boat+jetski/`, and `metrics.json` records `gt_classes` and `predict_args`.

## D10 · MODS as an external distant-vessel test set: exhaustive left frames, ship GT only (2026-12-07)
- **Choice:**
  - MODS (USV obstacle-detection benchmark, 94 sequences from 7 sites, 1278×958) is converted from its left frames only (`src/mtd/data/mods.py`, `configs/data/mods.yaml`).
  - It has no split. It is scored whole (`evaluate.py --data configs/data/mods.yaml --split all`) and never used for any selection.
  - The SeaShips models are scored against `ship` boxes only (`--gt-classes ship`, as in D9), with their own SeaShips val threshold.
  - The 421 frames flagged non-exhaustive are left out (`exhaustive_only: true`): 6 stru02 sequences, plus 170 single frames inside exhaustive sequences. In those frames not every obstacle is boxed, so a correct detection could count as a false positive. 7,754 frames remain.
  - `negative` boxes (400 kept frames, 405 in all) are dropped. On inspection they mark the USV's own equipment at the bottom edge of the frame, not an obstacle.
  - Stems are `<sequence>_<frameno>L`. Frame numbers restart per recording: 1,964 file names occur in more than one sequence, and none of these are byte-identical images.
- **Alternatives considered:**
  - Keeping all 8,175 frames. It inflates false positives where annotation is incomplete.
  - Scoring `ship + person + other`. SeaShips has no buoys or swimmers (see D9).
  - Using the right stereo frames too. They are near-duplicates of the left ones and add no independent evidence.
- **Evidence (after conversion):**
  - 7,754 frames and 44,332 boxes, with 0 out-of-bounds and 0 degenerate boxes. 6,356 frames contain a ship and 1,398 don't.
  - `ship` boxes by native size: **3,672 tiny, 8,944 small**, 11,388 medium, 2,653 large. Compare SeaShips val (0 tiny, 2 small) and SeaDronesSee val vessels (0 tiny, 150 small).
- **Caveats:**
  - Ship boxes cover the hull only, with sailboat masts excluded; SeaShips boxes include the superstructure. This costs IoU mainly at the stricter thresholds of AP50:95.
  - Kayaks and rowing boats around `person` boxes, and boats moored behind the annotated water edge, are not boxed as ships. A vessel detection on them counts as a false positive.
  - The kope100 `ignore_mask.png` only covers the black undistortion border (about 5% of pixels, no box inside it) and is not used.
- **Impact:** MODS is the only set here with thousands of tiny and small vessels, so its recall by size is the main zero-shot evidence on distant targets.

## R2 · SeaShips test (e00) and zero-shot transfer to SeaDronesSee and MODS (2026-12-07)
**SeaShips held-out test, e00, at the val threshold 0.335 (`--split test --final`):**
- AP 0.696 · AP50 0.960 · AP75 0.772 · AP_medium 0.618 (n=64) · AP_large 0.701.
- P 0.940 · R 0.953 · F1 0.946 (TP 1327, FP 85, FN 66).
- This matches val (AP 0.680, AP50 0.959, F1 0.945), so the val-selected threshold and model carry over to new recordings.
- **Protocol note:** the user authorised this run on 2026-12-07, before the SeaDronesSee / RF-DETR work. Nothing has been selected on test. The test may be scored again for the final model; any later choice made after this date must be justified on val only.

**Zero-shot (SeaShips-trained, own val threshold; vessel GT only, see D9/D10):**

| dataset | model | AP | AP50 | AP tiny / small / medium / large | conf | P | R | F1 | recall tiny / small / medium / large |
|---|---|---|---|---|---|---|---|---|---|
| SDS val, full frame | e00 | 0.070 | 0.230 | – / 0.000 / 0.027 / 0.114 | 0.335 | 0.792 | 0.132 | 0.226 | – / 0.000 / 0.043 / 0.211 |
| SDS val, tile 1280 | e00 | 0.101 | 0.279 | – / 0.002 / 0.108 / 0.108 | 0.335 | 0.762 | 0.215 | 0.336 | – / 0.007 / 0.241 / 0.214 |
| SDS val, full frame | e01 | 0.080 | 0.202 | – / 0.000 / 0.018 / 0.136 | 0.505 | 0.711 | 0.123 | 0.210 | – / 0.000 / 0.007 / 0.223 |
| SDS val, tile 1280 | e01 | 0.077 | 0.224 | – / 0.000 / 0.094 / 0.080 | 0.505 | 0.589 | 0.144 | 0.232 | – / 0.000 / 0.140 / 0.160 |
| MODS all (7,754 frames) | e00 | 0.044 | 0.109 | 0.000 / 0.006 / 0.088 / 0.095 | 0.335 | 0.693 | 0.053 | 0.098 | 0.000 / 0.000 / 0.081 / 0.184 |
| MODS all (7,754 frames) | e01 | 0.032 | 0.095 | 0.004 / 0.007 / 0.074 / 0.050 | 0.505 | 0.668 | 0.036 | 0.068 | 0.000 / 0.000 / 0.056 / 0.118 |

Box counts: SDS val has 3,203 vessels (0 tiny, 150 small, 1,326 medium, 1,727 large). MODS has 26,657 ships (3,672 tiny, 8,944 small, 11,388 medium, 2,653 large).

- **The SeaShips models do not transfer.** Recall is 4–22% at their own threshold, and **0 for tiny and small vessels on both datasets**. A detector trained only on SeaShips does not answer the small/distant-target part of the brief.
- **The cause is appearance and confidence, not box conventions** (e00 on MODS, checked on rendered frames; GT and predictions align).
  - With any score allowed, 47% of large MODS ships have a detection at IoU ≥ 0.5. At conf 0.335 only 18% do.
  - Loosening IoU to 0.3 adds only 13 pp, so hull-only boxes are a minor factor.
  - MODS ships are mostly yachts, sailboats and small craft. SeaShips' six classes are cargo, ore, container, passenger and fishing ships, so the scores collapse out of domain.
- **Native tiling helps e00 on SDS** (AP 0.070 → 0.101, recall 0.132 → 0.215, medium recall 0.043 → 0.241): 4K drone frames shrunk 3× lose most vessels. For e01 it is mixed, since its 1280 tiles are still halved to 640.
- **Precision stays at 0.59–0.79.** At the SeaShips threshold the models are conservative, not noisy, out of domain.
- **Implication:** the small-object evidence has to come from models trained on small targets, i.e. SDS (s00/s01). MODS stays the external check for any SeaShips + SDS model.

## D11 · Scope from the brief: class-agnostic vessels, SeaShips test headline, MODS test-only (2026-12-07)
- **Choice (user, after reading CVOD01 together):**
  - The scored target is class-agnostic **vessels**.
  - Other "relevant sea targets" (swimmers, buoys, life-saving appliances) are named as a limitation and a production extension.
  - The SeaShips hidden test is the headline.
  - MODS is used only as an external test.
- **Brief wording:**
  - Business requirement 1: "Detect maritime vessels / relevant sea targets in coastal or open-sea RGB imagery and video."
  - MODS / MODD2: "may be used only for qualitative or additional generalization analysis. It should not replace the main SeaShips test because the label taxonomy and task definition differ."
  - Expected analysis: "Whether overall mAP hides poor performance on small or distant targets."
- **Alternatives considered:**
  - A second "other sea target" class trained from SeaDronesSee. It is closer to the wording, but cannot be tested on SeaShips, and MODS defines `other` differently.
  - Training on part of MODS. The brief rules it out.
- **Consequence:**
  - The priority requirement (small, distant targets) cannot be measured on the headline test: SeaShips test has 0 tiny and 0 small boxes (R2). The report must say so and support the small-target claims with MODS recall by size, SeaDronesSee val, and simulated far-field SeaShips.
  - D6's all-class "object" definition for SeaDronesSee is superseded for the main model: SeaDronesSee contributes vessels (boat + jetski).
- **Evidence for the next step:**
  - On MODS, e00 has **no** detection on any tiny ship, even at conf 0.001 and IoU ≥ 0.3. It covers 2.4% of small ships at IoU ≥ 0.5 (4.4% at IoU ≥ 0.3), against 31% of medium and 47% of large ones.
  - MODS frames already run at native scale at imgsz 1280, so this is not a downscaling loss. The model has never seen vessels this small: the smallest 5% of SeaShips vessels are about 75 px.
