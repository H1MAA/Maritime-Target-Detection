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

## F2 · Finding: SeaDronesSee vessels by camera angle and size (2026-12-08)
Gimbal pitch is degrees below the horizon (0 = level, 90 = straight down). The Trinity stills have no pitch but are nadir by design; the M210 1080p frames have no pitch. "Native" is √area in source pixels; "at 1280" is after resizing the whole frame to 1280 on its long side. Tiles are native 1280 px with 20% overlap.

**SDS train (7,153 images, 11,685 vessels = boat + jetski):**

| viewpoint | images | with vessel | vessels | % of vessels | native tiny / small / med / large | at 1280: tiny / small / med / large | median native px | 1280 tiles |
|---|---|---|---|---|---|---|---|---|
| near horizontal (≤ 10°) | 263 | 257 | 981 | 8.4 | 52 / 333 / 479 / 117 | 645 / 219 / 117 / 0 | 37 | 2,104 |
| low oblique (10–30°) | 1,483 | 1,384 | 3,699 | 31.7 | 5 / 283 / 1,775 / 1,636 | 803 / 1,260 / 1,426 / 210 | 84 | 11,864 |
| high oblique (30–60°) | 1,854 | 1,279 | 2,755 | 23.6 | 0 / 23 / 350 / 2,382 | 80 / 293 / 2,077 / 305 | 143 | 14,832 |
| steep (60–80°) | 332 | 227 | 374 | 3.2 | 0 / 0 / 37 / 337 | 0 / 37 / 298 / 39 | 165 | 2,656 |
| nadir (≥ 80°) | 615 | 399 | 737 | 6.3 | 7 / 384 / 222 / 124 | 7 / 377 / 223 / 130 | 29 | 1,595 |
| Trinity stills (nadir, no pitch) | 1,338 | 1,097 | 2,548 | 21.8 | 1 / 7 / 1,498 / 1,042 | 747 / 1,141 / 579 / 81 | 83 | 32,112 |
| M210 1080p (no pitch) | 1,268 | 405 | 591 | 5.1 | 0 / 89 / 332 / 170 | 15 / 185 / 253 / 138 | 57 | 2,536 |
| **total** | 7,153 | 5,048 | 11,685 | 100 | 65 / 1,119 / 4,693 / 5,808 | 2,297 / 3,512 / 4,973 / 903 | 95 | 67,699 |

Grouped: not nadir (horizontal + oblique ≤ 60°) is 3,600 images and 63.7% of vessels; near nadir (> 60° plus Trinity) is 2,285 images and 31.3%; unknown pitch is 5.1%.

**SDS val (1,708 images, 3,203 vessels)** has no nadir frames (D7): horizontal 150 images / 457 vessels (14.3%), low oblique 488 / 1,364 (42.6%), high oblique 903 / 1,317 (41.1%), steep 167 / 65 (2.0%). At 1280: 553 tiny and 923 small vessels; native: 0 tiny, 150 small.

**Size match with MODS** (vessel √area percentiles 5 / 25 / 50 / 75 / 95):
- MODS ships, native: 10 / 21 / 34 / 58 / 131.
- SDS train vessels, whole frame resized to 1280: 10 / 18 / 32 / 51 / 120.
- SeaShips train: 74 / 164 / 275 / 424 / 636.

**What follows:**
- Resizing whole SDS frames to 1280 gives almost exactly the MODS size distribution: 2,297 tiny and 3,512 small vessels in train, against 65 and 1,119 at native size.
- Native tiling yields small vessels only in the near-horizontal and nadir frames. It costs 67,699 tiles per epoch, 14× SeaShips train; the Trinity stills alone are 32,112 tiles for 22% of the vessels.
- Near-horizontal frames at native size are the closest match to MODS in both viewpoint and size (median 37 px vs 34), at only 2,104 tiles.
- SeaShips zoom-out cannot supply MODS-sized vessels: the median ship would have to shrink about 9×.

## D12 · Two data-mix runs before choosing the small-vessel model (2026-12-08, planned)
- **Choice (user):** two 50-epoch runs on the e00 recipe (YOLO26s, 1280, class-agnostic), each adding one SDS subset to SeaShips train:
  - **h00 · SeaShips + near-horizontal SDS on native tiles:** 4,825 SeaShips images + 2,104 tiles from the 263 near-horizontal train frames. The tiles are cut to disk once (about 1 GB), because Ultralytics' `tile` applies to a whole dataset, not a subset. SeaShips is about 70% of the samples.
  - **v00 · SeaShips + horizontal and oblique SDS frames resized to 1280:** 4,825 SeaShips images + 3,600 SDS frames (263 + 1,483 + 1,854; 2,920 with a vessel, so 680 are background-only). SeaShips is about 57% of the samples. Vessels by view: 981 horizontal / 3,699 low oblique / 2,755 high oblique.
- **Why:** to measure whether MODS-like viewpoint at native size (h00) or a varied viewpoint at MODS-like sizes (v00) helps small and distant vessels, without losing SeaShips.
- **Data handling (D11):** SDS swimmer, buoy and life-saving-appliance boxes are dropped and their images kept as background.
- **Open:** the scoring protocol for the comparison, the P2 head (planned for the chosen mix) and the starting weights.

## D13 · Probe protocol: fine-tune from e00, combined val, MODS as a monitored generalisation check (2026-12-08)
- **Choice (user):**
  - Val for mixed-data runs is SeaShips val plus SDS val. Results are reported combined and for each dataset alone.
  - MODS is never trained on, but every experiment is scored on it, and the h00/v00 probes are scored on it after each epoch.
- **Consequence:** MODS informs which data mix is chosen, so it is no longer a fully independent test. The report must say so; the SeaShips test stays untouched until the final model.
- **Probe start (user):** h00 and v00 start from COCO `yolo26s.pt` with e00's 100-epoch schedule and are stopped after about 15 epochs. The comparison is epoch k against epoch k, against e00's own curve.
  - The total epoch count must stay at 100: Ultralytics sets the learning rate at each epoch, and when mosaic switches off, from that total.
  - The winner can later resume to its full schedule.
  - Rejected: fine-tuning from e00, which answers a different question, and `epochs: 15`, whose learning-rate schedule is not comparable to e00's.
  - Design: `docs/superpowers/specs/2026-12-08-small-vessel-runs-design.md`.
- **Multi-stage training (user, 2026-12-08):** a two-stage row (e00 → winning mix, about 20–30 epochs) is an optional extra for tomorrow, run after the winning probe is resumed.
  - For: about 3–5× less compute; starts from maritime features; SeaShips stays in the mix, so it is not forgotten.
  - Against: e00's features are tuned to large ships, and it confounds data with extra training. It is therefore an extra row, not a replacement for the single-stage one.
  - The usual order (auxiliary data first, a target-only stage last) is ruled out: a SeaShips-only last stage would erase the small-vessel skill.
- **P2 staged start (to revisit when P2 runs):** freeze the transferred backbone for a few epochs while the new P2 branch and head learn (542 of 902 tensors are new), then unfreeze. The gain is uncertain, since YOLO's warm-up already protects new heads. Tonight's p00 is single-stage from COCO; use the staged start only if p00 trains unstably, or as a later ablation.

## D14 · Probe and P2 build notes (2026-12-08)
- **P2 batch:** `yolo26s-p2` at 1280 runs out of memory at batch 16 on the 24 GB RTX 3090, and peaks at 16.2 GB at batch 8. p00 therefore uses batch 8. Ultralytics accumulates gradients to a nominal batch of 64 (`nbs`), so the effective batch matches e00's.
- **GPU sharing:** h00/v00 training at batch 16 takes about 19.8 GB; with the watcher predicting alongside (batch 4), the peak is about 22 GB.
- **Checkpoints:** each per-epoch checkpoint is 100 MB, since it includes the optimizer state. The watcher keeps every 5th plus the newest (`--keep-every 5`), so a stopped run can always be resumed.
- **Resume checked:** a run stopped with `--stop-after` and resumed from `epoch<E>.pt` continues the same learning-rate schedule (smoke test: epochs 1–2, then 3–4).
- **e00 on the probes' protocol** (threshold 0.064, max F1 on SeaShips val + SDS val; full MODS):
  - SeaShips val: AP50 0.959, AP 0.680. This equals R1, so the watcher agrees with `evaluate.py`.
  - SDS val: recall 0.209.
  - MODS: AP50 0.109, recall 0.098, tiny 0.000, small 0.003.
  - The combined-val threshold is far lower than e00's own 0.335, which raises MODS recall from 0.053 to 0.098. **Compare runs only at thresholds chosen by the same rule.**

## R3 · Probe results and the appearance test (2026-12-08)
**Probes at epoch 15** (`runs/compare_probes.md`; threshold = max F1 on SeaShips val + SDS val; full MODS):

| run | thr | SeaShips AP50 / AP | SDS R | SDS tiny / small R @1280 | MODS AP50 | MODS R | MODS tiny / small R |
|---|---|---|---|---|---|---|---|
| e00 (final, D14) | 0.064 | 0.959 / 0.680 | 0.209 | 0.000 / 0.138 | 0.109 | 0.098 | 0.000 / 0.003 |
| h00 epoch 15 | 0.209 | 0.951 / 0.614 | 0.680 | 0.454 / 0.673 | 0.094 | 0.072 | 0.000 / 0.002 |
| v00 epoch 15 | 0.387 | 0.943 / 0.624 | 0.883 | 0.631 / 0.887 | 0.143 | 0.085 | 0.004 / 0.012 |

- Both probes track e00's SeaShips curve at equal epochs; the SDS share does not hurt SeaShips.
- v00 beats h00 on every view, and on MODS AP50 (+50%). **v00 is the chosen mix.**

**Appearance test** (`scripts/appearance_test.py`, `reports/tables/appearance_test.md`, crops in `reports/figures/appearance/`). For each GT vessel: the best score of any overlapping detection, kept down to conf 0.001, with size bins at the 1280 input. For v00:

| | n | no detection at any score (IoU 0.5 / 0.1) | seen, below threshold | found |
|---|---|---|---|---|
| SDS tiny | 553 | 8.1% / 2.0% | 28.7% | 63.1% |
| MODS tiny | 3,672 | **95.3% / 87.5%** | 4.4% | 0.4% |
| MODS small | 8,941 | **87.1% / 77.1%** | 11.6% | 1.2% |

- **Size is not the barrier.** At the same pixel size, v00 proposes 92% of tiny SDS vessels but only 5% of tiny MODS ships.
- **Most MODS small ships are not even proposed:** their objectness is below 0.001, so the model treats them as background. A low threshold or a lower operating point cannot recover them. Loose matching (IoU 0.1) recovers only 8–10 points, so hull-only boxes are a minor factor.
- **By eye** (crop grids):
  - The missed ships are mostly moored or harbour boats against piers, buildings, hills and other boats, many in haze.
  - The ships found are isolated boats on open water near the horizon.
  - The model has learned "small object on open water = vessel". Context and appearance, not pixel size, decide what it proposes.
- **Implications:**
  - P2 (more spatial detail) addresses size, so it is not expected to move MODS much. It is still the test for SDS tiny recall (63%).
  - The MODS gap needs appearance and context variety in training: vessels against shoreline and harbour backgrounds, haze, and low-angle views. MODS itself cannot be trained on (D11), so this is a limitation and a production next step.

## D15 · Closing the MODS context gap: options, and what runs now (2026-12-08)
R3 shows the MODS misses are context and appearance (moored or harbour boats against shore clutter, haze), not size. MODS cannot be trained on (D11), so the fix has to come from SeaShips/SDS or outside data. Options:

| | option | what it adds | cost |
|---|---|---|---|
| A | **Far-field SeaShips composites**: shrink SeaShips frames 2–4× and tile them into a grid (plus haze), and add a far-field SeaShips val built the same way | small vessels *in shoreline and harbour context*, which SDS (open water, drone view) lacks | a mix builder, ~15-epoch probe |
| B | Copy-paste small boats onto shoreline backgrounds | context variety | blending artefacts; more code |
| C | **Haze, contrast and blur augmentation** | the photometric side of MODS (haze, flat contrast, soft focus) | small; done (below) |
| D | External data (SMD, ABOShips) | real shoreline small vessels | download, licence and label mapping; least time |

- **Recommended:** A + C. **Sequencing (user, 2026-12-08):** launch P2 now with C; probe A (with C) against v00 tomorrow, 15 epochs, same protocol (D13); B and D are recorded for the report's next steps.
- **C as run in p00** (`augment:` in `configs/experiments/p00_yolo26s_p2_mix_v00.yaml`, transforms in `src/mtd/augment/maritime.py`):
  - `Haze` p 0.3: I = J·t + A(1 − t), t ∈ [0.6, 0.9], airlight 190–240 (slightly blue), t falls by 0.2 toward the top of the frame so the far field is hazier.
  - `RandomBrightnessContrast` p 0.3: brightness ±0.1, contrast −0.4…+0.1 (mostly contrast loss).
  - `OneOf(GaussianBlur 3–5, MotionBlur 3–7)` p 0.2; kernels kept small so tiny boats survive.
  - These replace Ultralytics' default Albumentations list (blur/median/gray/CLAHE at p 0.01). HSV, mosaic, scale and flip are unchanged.
  - Example grid: `reports/figures/augment/maritime_augs.jpg`.
- **Confound:** p00 differs from v00 in both the P2 head and C, so p00 vs v00 cannot separate the two. A clean split needs a v00 + C row (or p00 without C); tomorrow's option-A probe with C gives a second data point on C.

## D16 · FiftyOne for visual inspection across datasets (2026-12-08)
- **Need:** browse SeaShips val, SDS val (vessels) and MODS side by side, with each model's predictions, filter by size bin and score, and look at missed vessels as patches.
- **Choice: FiftyOne**, as an optional `viz` dependency with `scripts/fiftyone_app.py`. It loads the saved `predictions_{seaships,sds,mods}.json` from each run's `mix_final_*` folder (e00, h00, v00, later p00) as per-model label fields, runs its COCO-style evaluation per model (TP/FP/FN tags), and opens the patches view.
- **Why not our own grids:** the appearance-test crops (R3) answer one question; FiftyOne answers ad-hoc ones (which boats does v00 find that e00 misses? what do FPs on SDS look like?) without new code each time.
- **Built:** dataset `cvod01` (10,523 images: SeaShips val 1,061, SDS val 1,708, MODS 7,754) with e00, h00 and v00. Its per-run recall matches the scored metrics exactly (v00: SeaShips 0.921, SDS 0.883, MODS 0.085), so FiftyOne's IoU-0.5 matching agrees with ours. Each GT box also carries `best_<run>`, the appearance-test score (−1 = never proposed). FiftyOne runs through `uv run --with fiftyone`, an overlay env, so the training venv is unchanged.
- **Serving:** on port 10100 behind the Caddy token edge (an `/etc/portal.yaml` entry), so it is reachable from the portal; telemetry off (`FIFTYONE_DO_NOT_TRACK=true`); images stay on the instance. CPU only, so it runs alongside training.

## D17 · Augmentations through the config (2026-12-08)
- Experiment configs take a top-level `augment:` list of `{name, p, **kwargs}` (an Albumentations class or `Haze`; `OneOf` nests `transforms:`). The backend builds the transforms and passes them as Ultralytics' `augmentations` train arg; setting `augmentations` under `train:` is refused.
- Ultralytics stores them in checkpoints with `A.to_dict` and restores them in the dataloader with `A.from_dict`. If a restore fails, Ultralytics logs one line and **silently trains without any Albumentations step**, so the backend imports `mtd.augment.maritime` before training or resuming. Check the `albumentations:` line in the run log lists Haze.

## R4 · P2 run (p00) results and the late-epoch overfitting check (2026-12-09)
**Final, end of run (epoch 100)** (`runs/compare_p00.md`; threshold = max F1 on SeaShips val + SDS val; full MODS):

| run | thr | SeaShips AP50 / AP | SDS R | SDS tiny / small R @1280 | SDS tiled tiny / small R | MODS AP50 | MODS R | MODS small R |
|---|---|---|---|---|---|---|---|---|
| e00 (D14) | 0.064 | 0.959 / 0.680 | 0.209 | 0.000 / 0.138 | – | 0.109 | 0.098 | 0.003 |
| v00 epoch 15 (R3) | 0.387 | 0.943 / 0.624 | 0.883 | 0.631 / 0.887 | 0.904 / 0.923 | 0.143 | 0.085 | 0.012 |
| p00 epoch 100 | 0.190 | 0.937 / 0.668 | 0.895 | 0.664 / 0.894 | 0.738 / 0.919 | 0.094 | 0.063 | 0.009 |

- **The per-epoch curve** (`runs/p00_yolo26s_p2_mix_v00/eval_by_epoch.csv`; means over 5 epochs) peaks around epochs 46–50:
  - SeaShips AP 0.679, SDS tiny R 0.809, MODS AP50 0.154 (every 4th frame).
  - After that, SeaShips stays flat while SDS tiny R falls to about 0.70 and MODS AP50 to about 0.10.
  - The combined val ranks epochs 40–54 best (val AP, AP50 and F1). **The run's checkpoint should be chosen by val, which points to epoch 50 (`epoch49.pt`), not the end of the run.**
- **Train-vs-val check** (`scripts/overfit_check.py`, `reports/tables/overfit_check_p00_yolo26s_p2_mix_v00.md`). The same metrics on 1,500 sampled SDS training frames and 500 SeaShips training frames as on val, at epochs 25/50/90/100:

| epoch | SDS AP train / val | SDS AP tiny train / val | SDS tiny R@0.25 train / val | tiny never proposed train / val | tiny median best score train / val | SeaShips AP train / val |
|---|---|---|---|---|---|---|
| 25 | 0.733 / 0.589 | 0.515 / 0.358 | 0.916 / 0.738 | 4.8% / 8.5% | 0.68 / 0.59 | 0.798 / 0.646 |
| 50 | 0.794 / 0.592 | 0.612 / 0.396 | 0.935 / 0.841 | 3.5% / 7.1% | 0.69 / 0.64 | 0.866 / 0.679 |
| 90 | 0.838 / 0.574 | 0.671 / 0.354 | 0.940 / 0.687 | 1.6% / 11.9% | 0.75 / 0.57 | 0.905 / 0.674 |
| 100 | 0.842 / 0.565 | 0.674 / 0.339 | 0.941 / 0.633 | 1.8% / 14.3% | 0.75 / 0.51 | 0.908 / 0.668 |

- **Confirmed: memorisation of the training videos after epoch 50.**
  - From epoch 50 to 100, tiny vessels on SDS train keep improving: AP 0.61 → 0.67, never proposed 3.5% → 1.8%.
  - On SDS val (other source videos, D7) they get worse: AP 0.40 → 0.34, never proposed 7.1% → 14.3%.
  - The train–val gap in tiny AP grows from 0.22 to 0.34.
  - SeaShips shows the same pattern more mildly: train AP +0.04, val −0.01.
- **It is not only a lower score.** Val tiny vessels lose rank (AP) and are increasingly not proposed at all. A lower threshold would not recover them.
- **Why SDS is prone to it:** 3,600 training frames from few videos, with near-duplicate neighbouring frames; small vessels are a minority of the loss next to SeaShips' large boxes; the low-learning-rate tail lets the model fit those particular scenes.
- **Implications:**
  1. Select checkpoints by combined val (epoch 50 for p00).
  2. Schedules of about 50 epochs on this mix.
  3. Thin out the SDS training frames (every k-th frame per video) to cut near-duplicates.
  4. More varied data (D15 option A) is the real fix for MODS.
- **Caveats:**
  - p00 vs v00 still mixes the P2 head and the augments (D15).
  - v00 has no long-schedule curve, so whether P2 overfits more than the baseline is untested.

## R5 · Why MODS fails: diagnosis, matching rules, error balance and class mismatch (2026-12-09)
**Diagnosis (data and recipe, not capacity; no conversion bug).** Checked: MODS boxes are `[x, y, w, h]` (area = w·h for all 63,985 raw obstacles), processed images are byte-identical to the rectified left frames, overlays align on every site, the 421 non-exhaustive frames and `negative` boxes are out, native size = input size (scale 1.0016), prediction ids map correctly.
- **COCO-pretrained YOLO26s, `boat` class only, no fine-tuning**, at its own SeaShips + SDS val threshold (0.400), every 4th MODS frame: AP50 0.275, recall 0.239, tiny / small recall 0.070 / 0.142. v00 on the same frames: 0.141, 0.085, 0.003 / 0.012. The same network sees MODS boats before our training; fine-tuning on SeaShips + SDS (about 190 distinct scenes, 56–87% near-duplicate frames) narrows "vessel" to those scenes. On SeaShips val the COCO model is far worse (AP50 0.52), which is why it was fine-tuned.
- MODS AP50 falls from the first epochs (v00 best at epoch 1, 0.207; p00 5-epoch means 0.177 → 0.097) while SeaShips AP rises. The p00 "peak at epochs 46–50" (R4) is inside the ±0.03 epoch-to-epoch noise and is not a MODS optimum; epoch 50 stays the val-based choice.
- MODS scenes: 54% of ships from one marina (kope103); 43% crowded (another ship within half a box width) vs 11% in SDS train; size is matched (median 34 vs 36 px at the 1280 input); P2 adds nothing on MODS.
- Image quality is secondary: v00 SDS val tiny recall 0.62 sharp, 0.54 hazed (t = 0.7), 0.34 heavily softened.

**Matching rules** (`scripts/matching_check.py`, `src/mtd/eval/lenient.py`, `reports/tables/matching_check.md`). Each run at its own val threshold, all 7,754 MODS frames. `hull` = at least 50% of the hull box inside a detection of matching width (x-IoU ≥ 0.5) and at most 4× taller.

| run | rule | MODS AP | P | R | FP | small / medium recall |
|---|---|---|---|---|---|---|
| v00 | IoU 0.5 | 0.140 | 0.657 | 0.085 | 1,174 | 0.012 / 0.118 |
| v00 | IoU 0.3 | 0.226 | 0.830 | 0.107 | 584 | 0.016 / 0.154 |
| v00 | hull | 0.241 | 0.846 | 0.109 | 529 | 0.016 / 0.160 |
| v00 | IoU 0.1 | 0.281 | 0.886 | 0.114 | 392 | 0.019 / 0.167 |
| p00 (ep. 100) | IoU 0.5 / hull | 0.088 / 0.175 | 0.574 / 0.846 | 0.063 / 0.093 | 1,254 / 454 | 0.009 / 0.013 |
| e00 | IoU 0.5 / hull | 0.106 / 0.153 | 0.530 / 0.657 | 0.098 / 0.121 | 2,312 / 1,688 | 0.003 / 0.004 |
| COCO boat (every 4th) | IoU 0.5 / hull | 0.275 / 0.388 | 0.374 / 0.463 | 0.239 / 0.295 | – | 0.142 / 0.196 |

- **The box convention explains the precision problem, not the recall problem.** Under the hull rule v00's MODS AP rises 0.140 → 0.241 and precision 0.66 → 0.85; recall only 0.085 → 0.109. Three quarters of v00's IoU-0.5 false positives are the right boat with a taller box (795 of 1,174) and the hull rule turns 645 of them into true positives. On SDS (same box convention as training) the rules change AP by only 0.02.
- IoU 0.1 is not used as a headline: it starts matching group boxes in crowded marinas (COCO-boat recall 0.31 at IoU 0.2 → 0.48 at IoU 0.1). The hull rule is the reported lenient number.

**Error balance at the operating point** (hull rule unless noted):

| | FP : FN (boxes) | FN never proposed | FN proposed below thr | FP per image | images TP / FN / FP / TN |
|---|---|---|---|---|---|
| MODS v00 | 529 : 23,759 | 17,244 (73%) | 6,515 | 0.07 | 2,708 / 3,648 / 115 / 1,283 |
| MODS p00 | 454 : 24,167 | 20,331 (84%) | 3,836 | 0.06 | 2,323 / 4,033 / 73 / 1,325 |
| SDS v00 | 162 : 337 | 75 (22%) | 262 | 0.09 | 1,266 / 98 / 13 / 331 |
| SDS p00 | 171 : 293 | 109 (37%) | 184 | 0.10 | 1,282 / 82 / 8 / 336 |

(Image level: positive = the frame holds a vessel, flagged = any detection at the threshold. Box-level TN does not exist for a detector.)
- **The models lean heavily towards misses.** On MODS there are 45–53 misses per false alarm, and most misses are never proposed at any score (R3), so no threshold fixes them. On SDS they lean the same way but mildly (about 2 misses per false alarm), and most misses are proposed below the threshold, so a lower operating point would buy recall there.
- Frames without a vessel are rarely flagged (MODS v00: 115 of 1,398; SDS: 13 of 344), so false alarms per frame are already low.

**Class mismatch between the datasets** (`scripts/class_mismatch_check.py`; crops in `reports/figures/mods_errors/`):
- **SDS jetski is the weak class:** v00 recall 0.57 (n = 480) vs boat 0.94 (n = 2,723); jetskis are 55% of v00's SDS misses. MODS has no jetski class (not checked whether any jetskis appear in its frames), SeaShips has none. SDS buoys and swimmers are background in training (boxes dropped, images kept): 2,033 buoys in 1,584 v00 train frames, median 21 px, seen from a drone; MODS `other` boxes are median 11.5 px, 12% medium, seen at eye level.
- **MODS `other` (17,238 boxes: buoys, mooring floats, marker posts) causes 16% of v00's MODS false alarms** (191 of 1,174 at IoU 0.5): large white mooring floats and buoys are boat-shaped. SDS buoys were background in training, but those are small buoys seen from above.
- **MODS `person`** (437; kayakers, rowers, paddleboards whose craft is not boxed as a ship): 1–10 false alarms per run, negligible.
- **SDS swimmers** cause 62 of v00's 199 SDS false alarms (31%), buoys 19.
- **Background false alarms on MODS** (187 for v00) are mostly real but unlabelled objects or structures: masts and sails of moored yachts, boats moored behind the annotated water edge, lamp posts and cranes against an over-exposed sky, the USV's own deck and crew, sun glitter.
- **Box extent:** MODS hull only, masts excluded; SeaShips and SDS whole vessel (above).
- **Vessel types:** SeaShips is six large commercial classes; SDS is small motorboats, RIBs and jetskis seen from a drone; MODS is mostly yachts, sailboats and small craft at eye level, crowded in marinas.
- **Proposed fixes:** report MODS with the hull rule next to strict IoU 0.5; re-label MODS ship boxes to the whole vessel (or relabel a sample, to measure the convention effect exactly) as a production step; add COCO boat images to training (D15 option D) for the recall gap; hard-negative buoys and floats in training for the `other` false alarms.

## R6 · SDS background check, ignore-region scoring and who the missed MODS ships are (2026-12-09)
**SDS non-vessel classes re-checked.** `build_mix` (src/mtd/data/mix.py) writes `mix/sds_vessel/labels` with boat + jetski only (`filter_yolo_lines`, ids 1, 2 → class 0) and keeps every frame; v00 and p00 train on `mix/v00/dataset.yaml` with `single_cls: true`. Checked on the files: 0 non-vessel lines in the 3,600 v00 SDS train label files, the label count per frame equals its boat + jetski count, 7,435 vessels (= summary.json), 1,584 frames hold buoys and 680 frames have no vessel at all; the Ultralytics label cache holds class 0 only for SDS frames. So SDS swimmers, buoys and life-saving appliances are unlabelled background in training and val. e00 never saw SDS.

**Ignore-region scoring** (`matching_check.py --ignore-variants`, `reports/tables/matching_check_ignore.md`; `ignored_detections` in src/mtd/eval/lenient.py): boxes of a class outside the vessel definition become ignore regions; a detection that is not a TP and matches one under the same rule counts neither as TP nor FP. Each run at its own val threshold.

| | rule | v00 AP | v00 P | v00 R | v00 FP | p00 AP | p00 R |
|---|---|---|---|---|---|---|---|
| MODS, as scored | IoU 0.5 / hull | 0.140 / 0.241 | 0.657 / 0.846 | 0.085 / 0.109 | 1,174 / 529 | 0.088 / 0.175 | 0.063 / 0.093 |
| MODS, `other` ignored | IoU 0.5 / hull | 0.147 / 0.256 | 0.692 / 0.891 | 0.085 / 0.109 | 1,004 / 355 | 0.090 / 0.179 | 0.063 / 0.093 |
| SDS, boat + jetski | IoU 0.5 / hull | 0.932 / 0.951 | 0.934 / 0.946 | 0.883 / 0.895 | 199 / 162 | 0.923 / 0.945 | 0.895 / 0.909 |
| SDS, boat only (jetski ignored) | IoU 0.5 / hull | 0.959 / 0.977 | 0.928 / 0.941 | 0.938 / 0.949 | 199 / 162 | 0.952 / 0.974 | 0.942 / 0.957 |

- Ignoring MODS buoys/floats lifts v00 precision to 0.89 (hull) and leaves recall unchanged; dropping jetskis from SDS lifts recall 0.88 → 0.94. Both are reported as sensitivity rows, not headlines: jetskis are vessels in the brief, and buoys are correctly not vessels.

**Who are the missed MODS ships?** (`scripts/fn_breakdown.py`, `reports/tables/mods_fn_breakdown.md`; missed = not found under the hull rule NOR IoU 0.3, so not a box-convention miss.) v00 misses 23,715 of 26,657 ships this way, 17,034 of them never proposed at any score; p00 misses 24,139 (20,236 never proposed).

| group | ships | v00 recall | p00 recall | COCO boat recall (every 4th frame) |
|---|---|---|---|---|
| large (> 96 px) | 2,663 | 0.349 | 0.272 | 0.550 |
| medium (32–96) | 11,381 | 0.162 | 0.146 | 0.388 |
| small (16–32) | 8,941 | 0.017 | 0.014 | 0.198 |
| tiny (< 16) | 3,672 | 0.004 | 0.002 | 0.099 |
| isolated (no ship within half a box width) | 15,171 | 0.128 | 0.114 | 0.330 |
| crowded | 11,486 | 0.088 | 0.069 | 0.264 |

- Misses are not explained by occlusion (216 ships have another ship over ≥ 30% of them), cut-off boxes (575 touch the frame edge), or mast-height boxes (66 misses have a same-width detection > 4× taller at the threshold). Even large, isolated ships are found only a third of the time.
- Crop sheets (`reports/figures/mods_errors/v00_{missed,found}_isolated_medium_large.jpg`, 24 random medium/large isolated ships each): found ships are boats on open water seen against water or sky; missed ones are moored against quays, buildings and harbour clutter, behind posts, or sailboats low on the far shoreline, and MODS `ship` also boxes kayaks and rowing boats. They are ships, but in scenes our training data does not show (SeaShips: large commercial ships in shipping lanes; SDS: small craft from a drone on open water). The COCO model finds 2–10× more of every group, so the gap is the narrow training distribution, not the size of the boats.

**FiftyOne** (`scripts/fiftyone_app.py lenient`): eval_<run>_iou03 and a `hull_<run>` attribute on every GT box and detection; saved views `mods_<run>_fn_iou50` and `mods_<run>_fn_hull_iou03` per run.

## D18 · Final model: p00 at epoch 50 (`epoch49.pt`), threshold 0.271 (2026-12-09)
Chosen on the combined val (SeaShips val + SDS val) only; MODS columns are shown for information and were not used.

| run | thr | val AP / AP50 / F1 | SeaShips val AP / AP50 | SDS val AP / R | SDS tiny / small R @1280 | MODS AP50 / R (not used) |
|---|---|---|---|---|---|---|
| e00 (SeaShips only) | 0.064 | 0.279 / 0.483 / 0.570 | 0.680 / 0.959 | 0.070 / 0.209 | 0.000 / 0.138 | 0.109 / 0.098 |
| v00 epoch 15 | 0.387 | 0.594 / 0.932 / 0.913 | 0.624 / 0.943 | 0.582 / 0.883 | 0.631 / 0.887 | 0.143 / 0.085 |
| **p00 epoch 50** | **0.271** | **0.621 / 0.945 / 0.942** | **0.679 / 0.962** | **0.592 / 0.936** | **0.839 / 0.939** | 0.159 / 0.105 |
| p00 epoch 100 | 0.190 | 0.601 / 0.925 / 0.919 | 0.668 / 0.937 | 0.565 / 0.895 | 0.664 / 0.894 | 0.094 / 0.063 |

- Among these candidates p00 at epoch 50 is best on every val metric. Among p00's own saved checkpoints (every 5th epoch) it has the highest val F1, tied with epoch 40 (0.9418 vs 0.9416; epoch 40 has slightly higher val AP / AP50), see R12. It keeps SeaShips at e00's level (AP 0.679 vs 0.680) while SDS tiny-vessel recall goes from 0 to 0.84.
- Scores: `runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49/metrics.json` (`watch_epochs.py --final --weights .../epoch49.pt`).
- Held-out test score: R9 (authorised by the user on 2026-12-09).

## R7 · Runtime (2026-12-09)
`scripts/benchmark.py` → `reports/tables/runtime.md` (GPU) and `runtime_cpu.md`. RTX 3090, batch 1, SeaShips val frames (1920×1080) decoded in memory, 300 timed calls, Ultralytics predict end to end (letterbox, inference, NMS-free post-processing).

| model | input | GPU fp16 ms (FPS) | GPU fp32 ms | inference part (fp16) | GFLOPs (square input) | CPU fp32 ms (FPS) |
|---|---|---|---|---|---|---|
| e00 / v00 | 640 | 10.5–10.7 (93–95) | 9.9–10.1 | 8.1–8.3 | 22.7 | – |
| e00 / v00 | 1280 | 13.0–13.3 (75–77) | 12.3–12.5 | 8.6–8.9 | 93.9 | – |
| **p00 (final)** | 640 | 12.8 (78) | 12.1 | 10.3 | 27.2 | 65.7 (15) |
| **p00 (final)** | 1280 | **15.3 (65)** | 15.3 | 10.9 | 111.6 | 198.4 (5) |

- On the 3090 at batch 1 the detectors are overhead-bound, not compute-bound: 4× the FLOPs (640 → 1280) adds only 2.5 ms, and fp16 is no faster than fp32. The P2 head costs about 2 ms. The final model runs at 65 FPS end to end, well above a 25–30 FPS camera.
- On CPU the cost follows the FLOPs (66 → 198 ms), which is what an edge device would see: an edge deployment needs an exported engine (TensorRT / ONNX Runtime, fp16 or int8) and likely 640–960 input or tiling only of the horizon band. Not measured: TensorRT, Jetson-class hardware, int8.
- The per-frame latency in the demo videos (banner) includes tracking and drawing and is not the benchmark number.

## R8 · Demo videos on MODD2 and SDS val, and a qualitative check of the final model (2026-12-09)
`scripts/predict_video.py` (ByteTrack with thresholds at the operating point, `src/mtd/viz/video.py`) → `reports/videos/*.mp4` (H.264, 63 MB in total, in git) with a `.json` summary each, and stills in `reports/samples/`. MODD2 (rectified left frames, 10 fps, USV in the Koper bay; never trained on, not used for any choice) was downloaded for this: `data/extracted/MODD2_video_data_rectified/` (the MODD2 zip only; `WITH_MODD2=1 download_data.sh` would also fetch the other datasets). SDS clip: val video NorthSea_Fri_DJI_0116 (frames every 15th, shown at 4 fps).

| clip | scene | frames | p00 ep50: frames with a detection | v00 ep15 | e00 |
|---|---|---|---|---|---|
| MODD2 kope67-…62671 | haze; rubber dinghy close, moored sailboat, ship on the horizon | 400 | 175 | **342** | 26 |
| MODD2 kope75-…13780 | motorboat crossing open water, port on the far shore | 415 | 360 | 389 | 360 |
| MODD2 kope71-…11800 | low sun glare, port cranes, no boat | 200 | 0 (no false alarm) | 2 | 2 |
| MODD2 kope67-…60561 | distant boats on a hazy horizon | 400 | 0 | 0 | 2 |
| MODD2 kope81-…21520 | cruise ship alongside, marina | 300 | 50 | 101 | 220 |
| SDS val NorthSea 0116 | drone, low oblique: boats, jetski, swimmers, buoys | 120 | 120 | – | – |

(Counts with plain prediction at each run's own threshold, no GT; MODD2 annotations were not downloaded. In the rendered videos only confirmed tracks are drawn, so counts there are slightly lower.)
- **No false alarms on sun glare and cranes**, and the SDS clip looks as on val (boats and jetskis boxed, swimmers and buoys not).
- **p00's val gains do not carry over to eye-level footage:** on the dinghy clip v00 keeps the dinghy in 342 of 400 frames, p00 in 175 (scores 0.12–0.16 where v00 has 0.5–0.7). Distant boats on the hazy horizon are missed by every model. This matches MODS (R5/R6) and is reported as a limitation; the final model stays the val choice (D18). Whether the P2 head, the haze/contrast/blur augments or the longer schedule causes it is not separable here (D15 confound).

## R9 · Held-out test: p00 epoch 50 on SeaShips test and SDS test (2026-12-09)
**Authorised by the user on 2026-12-09** ("do both": write the code and score). Scored once with `scripts/score_test.py --final` at the combined-val threshold 0.271 (nothing selected on test; the script refuses to rescore). `reports/tables/test_final.md`, `runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49/`.

| model | test set | vessels | AP | AP50 | AP75 | P | R | F1 | FP | FN | AP medium / large | R by native size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **p00 ep50** | SeaShips test (1,114 img) | 1,393 | **0.701** | 0.951 | 0.788 | 0.919 | 0.951 | 0.935 | 117 | 68 | 0.652 / 0.705 | medium 0.969, large 0.950 |
| e00 (R2) | SeaShips test | 1,393 | 0.696 | 0.960 | 0.772 | 0.940 | 0.953 | 0.946 | 85 | 66 | 0.618 / 0.701 | medium 0.969, large 0.952 |
| **p00 ep50** | SDS test (1,616 img, vessels) | 2,998 | 0.548 | 0.869 | 0.595 | 0.946 | 0.808 | 0.872 | 139 | 575 | tiny 0.26, small 0.35, medium 0.48, large 0.67 | at 1280 input: tiny 0.598, small 0.809, medium 0.953, large 1.000 |

- **SeaShips:** the small-vessel model keeps the SeaShips-only baseline's level on new recordings (AP 0.701 vs 0.696, AP75 +0.016, AP50 −0.009); it trades a little precision (32 more FP) at its own threshold. SeaShips test has no tiny or small ships (F1), so it cannot show the small-target gain.
- **SDS test is the unbiased small-target number** (SDS val chose the checkpoint and the threshold): recall 0.81, tiny vessels at the 1280 input 0.60. Lower than val (0.94 and 0.84). By camera view (gimbal pitch, F2); correction in R12: recall also falls inside views, so the cause is a few test videos rather than the view mix alone:

| SDS view | val vessels / recall | test vessels / recall |
|---|---|---|
| horizontal (≤ 10°) | 457 / 0.91 | **914 / 0.64** |
| low oblique (10–30°) | 1,364 / 0.95 | 733 / 0.83 |
| high oblique (30–60°) | 1,317 / 0.93 | 451 / 0.97 |
| steep (60–80°) | 65 / 0.97 | 57 / 0.65 |
| nadir (≥ 80°, not trained on) | 0 / – | 491 / 0.82 |
| unknown pitch | 0 / – | 352 / 0.99 |

  The weakest case is near-horizontal views (distant vessels near the horizon, the brief's hard case), where val had too few vessels from too few videos to show it. Implication for the report: SDS val (9 videos) is too small to estimate the view mix; per-view reporting and more horizontal-view footage are next steps. e00 was not scored on SDS test (its SDS val recall was 0.21, R2).

## R10 · TensorRT on the RTX 3090 (2026-12-09)
`scripts/export_engines.py` (`src/mtd/infer/export.py`): batch-1, dynamic-shape engines up to 1280 (rectangular letterbox as in PyTorch) at FP32, FP16 and INT8 (calibrated on 25% of SeaShips + SDS val). TensorRT 10.16 (cu13) in a `uv --with` overlay; TensorRT 11 needs NVIDIA ModelOpt through Ultralytics, which would replace torch. Engines in `runs/p00_yolo26s_p2_mix_v00/export/` (46 / 23 / 14 MB).

**Speed** (`scripts/benchmark.py`, `reports/tables/runtime_tensorrt.md`; same protocol as R7, SeaShips frames, batch 1, end to end):

| p00 ep50 | 640 ms (FPS) | 1280 ms (FPS) | inference part at 1280 | speed-up at 1280 (end to end / inference) |
|---|---|---|---|---|
| PyTorch fp16 (R7) | 12.8 (78) | 15.3 (65) | 10.9 | 1.0× |
| TensorRT fp32 | 6.6 (151) | 13.5 (74) | 9.1 | 1.1× / 1.2× |
| **TensorRT fp16** | 4.7 (214) | **8.9 (112)** | 4.4 | **1.7× / 2.5×** |
| TensorRT int8 | 4.3 (235) | 7.4 (135) | 3.0 | 2.1× / 3.6× |

**Accuracy on val** at the same threshold (`scripts/engine_accuracy.py`, `reports/tables/tensorrt_accuracy.md`):

| | SeaShips AP / AP50 / F1 | SDS AP / AP50 / R | SDS tiny / small R @1280 |
|---|---|---|---|
| PyTorch fp16 | 0.679 / 0.962 / 0.946 | 0.592 / 0.937 / 0.936 | 0.839 / 0.939 |
| TensorRT fp16 | 0.679 / 0.962 / 0.946 | 0.594 / 0.938 / 0.936 | 0.837 / 0.940 |
| TensorRT int8 | 0.657 / 0.953 / 0.941 | 0.584 / 0.936 / 0.941 | 0.859 / 0.939 |

- **FP16 TensorRT is the deployment choice:** 1.7× end to end (112 FPS at 1280) with no accuracy change. INT8 adds 1.5 ms more and costs 0.02 SeaShips AP (box tightness); its calibration used val images, so its val score is slightly optimistic. INT8 would need calibration on train frames (or QAT) before use.
- **The 3.2 ms CPU letterbox now dominates** at 1280 (36% of FP16's 8.9 ms): moving pre-processing to the GPU (or DeepStream / a CUDA resize) is the next speed-up. At 640, FP16 runs 214 FPS, but 640 loses small targets (R1).
- Not measured: Jetson / edge hardware, multi-stream batching, DLA.

## R11 · Error analysis on SeaShips test and SDS test, final model (2026-12-10)
`scripts/analyze_errors.py` (`src/mtd/eval/errors.py`) on `runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49`, threshold 0.271, IoU 0.5 → `reports/tables/errors_test.md`, `reports/tables/errors_{seaships,sds}_test.csv` (every error, for tagging), crop sheets `reports/figures/errors/{seaships,sds}_test_{fp,fn}.jpg` (random 30 each, seed 0; error box red, other detections orange, GT vessels cyan, non-vessel GT yellow). Test was already scored (R9); nothing here feeds back into the model.

**Counts.**

| | FP (per image) | FP causes | FN | FN never proposed / below threshold |
|---|---|---|---|---|
| SeaShips test (1,114 img) | 117 (0.11) | localisation 66, background 51 | 68 (2 medium, 66 large) | 43 / 25 |
| SDS test (1,616 img) | 139 (0.09) | localisation 53, swimmer 48, background 28, buoy 10 | 575 (at 1280 input: 409 tiny, 104 small, 62 medium) | 296 / 279 |

**What the sheets show** (by eye on the random samples; counts are of the sample):
- **SeaShips FP:** of 16 `background` FPs, 12 are real vessels that are not labelled (small boats by the shore or beside a big ship, ships cut off at the frame edge) and 4 are a part of a larger labelled ship (the hull of a crane barge). None is a wave, wake, glare or shore structure. `localisation` FPs are boxes that split one ship or merge two moored side by side. SeaShips labels the main ships of a frame, so part of its "FP" is label incompleteness.
- **SeaShips FN:** large ships in groups, mostly one recording of fishing boats moored side by side: the model boxes the group or a different split than the annotator (an FN plus a `localisation` FP for the same boats), ships behind another ship, ships cut off at the edge. These are box-grouping errors on targets the model does see, not missed targets.
- **SDS FP:** people in the water (swimmers in life jackets, holding orange life rings or yellow rescue boards: 35% of FPs, scores up to 0.8) and the red channel buoy. Several `localisation`/`background` FPs are correct boats whose GT box is offset from the boat (annotation drift in a few SDS videos).
- **SDS FN:** 88% in three of the 9 test videos: **47% (268) in NorthSea_Fri_DJI_0110**, a horizontal view of distant sailboats on the horizon (tiny after the 3× downscale; a sail shape seen in no training set); 21% (120) in DJI_0032, an overcast, washed-out horizon; 21% (118) in NorthSea_Sat_DJI_0131, mostly a nadir view (not trained on, D12). 89% of all SDS test misses are tiny or small at the 1280 input. In the sample: 16 distant sailboats, 8 white boats faded in haze (some with offset GT), 3 red mooring buoys labelled `boat` (the same buoy type is labelled `buoy` elsewhere: label noise), 2 close jetskis with riders (localisation).

**Conclusions for the report.**
- The brief's confusers (waves, glare, wakes, shore structures, birds) are **not** where the final model's false alarms come from on SeaShips or SDS: FPs are unlabelled real vessels, grouping disagreements, and people/rescue gear in the water. On MODD2 sun glare and port cranes produced no false alarm (R8).
- **The dominant error is missed distant vessels near the horizon** (SDS horizontal views, MODS/MODD2 eye level), plus vessel types missing from training (sailboats). Highest-impact next change: more horizon-view and eye-level training data with small craft and sailboats (D15 options A/D), and native-resolution tiling of the horizon band (on SDS val, 1280 tiles raise tiny recall 0.839 → 0.882 but lower small/medium recall and AP 0.592 → 0.570, so it needs tuning, e.g. tiling only the band around the horizon).
- Label quality limits the measurable precision on SeaShips (unlabelled small boats) and recall on SDS (offset boxes, buoys labelled as boats); a production dataset needs a labelling pass on these cases.

**Final model on MODS under the matching rules** (`reports/tables/matching_check_final.md`, all frames, threshold 0.271): IoU 0.5 AP 0.154, P 0.681, R 0.105, FP 1,309; hull rule AP 0.234, P 0.833, R 0.128, FP 685. Same pattern as v00 (R5): the box convention explains the precision gap, not the recall gap.

## R12 · Corrections after an independent review of the analysis (2026-12-10)
A review agent read the brief, this log, the README and the tables (read-only). Its findings were checked against the files; the ones below were confirmed and fixed in the README (and here):
- **P2 + augmentation gain not shown.** Per-epoch watcher, means of epochs 11–15: v00 val AP 0.583, F1 0.923, SeaShips AP 0.611, SDS tiny R 0.752; p00 0.577, 0.917, 0.589, 0.710 (v00 tiny R ranges 0.63–0.85 over those epochs). At equal epochs P2 + haze/contrast/blur gives no measurable gain; p00 epoch 50's lead over v00 epoch 15 comes from the longer schedule (v00 was a 15-epoch probe). The measurable improvement is the data (e00 → v00: SDS tiny R 0 → ~0.75). P2 and the augments stay in the final model as design choices (~2 ms), not proven gains.
- **Checkpoint rule stated precisely (D18):** highest val F1 among saved checkpoints (every 5th epoch): epoch 50 0.9418, epoch 40 0.9416 (epoch 40: val AP 0.626 vs 0.621). MODS was not used; epoch 50 happens to have a local MODS high (0.162 vs 0.140 at epoch 40).
- **MODS and choices:** MODS was one input to choosing v00 over h00 (R3, D13); v00 also wins on SDS val, so the choice stands. MODS was never used for checkpoints or thresholds. The README no longer says "never used for a choice".
- **SDS test drop (R9):** recall falls within views (horizontal 0.91 → 0.64, steep 0.97 → 0.65), so the view mix alone does not explain it; the misses sit in a few videos (R11).
- **e00 on SDS:** none of the tiny and 14% of the small val vessels at the 1280 input (R3), not "0% of small".
- **Noise:** SDS native AP_tiny (n = 2) removed from the README. e00 vs p00 on SeaShips test use different val thresholds; only AP is like for like.
- **MODS numbers:** AP50 0.159 is pycocotools (D18), 0.154 the all-point interpolation in `matching_check_final.md`. R6's missed-ship breakdown and "COCO 2–10×" use v00 and p00 **epoch 100**. Final model vs v00 on MODS: higher recall (0.105 vs 0.085, small 0.038 vs 0.012), lower large recall (0.231 vs 0.294); on MODD2 it keeps the close dinghy in fewer frames (R8). Both reported.
- **"False alarms are not waves or glare"** limited to SeaShips/SDS test (sample-based); MODS has some sun-glitter FPs (R5).
- **Added:** operating-point table on val (`scripts/operating_points.py`, `reports/tables/operating_points.md`): max F1 0.271 → P 0.942 / R 0.941 / 0.096 FP per image; recall ≥ 0.95 at 0.111 → 0.927 / 0.950 / 0.125 (−15% misses, tiny R 0.84 → 0.87); recall ≥ 0.96 needs 0.007 (0.72 FP per image); precision ≥ 0.97 at 0.659 → tiny R 0.46. SeaShips test prediction stills (`scripts/render_samples.py`, `reports/samples/seaships_test_*.jpg`).
- README Usage marks the s00/s01 (SDS-only) and d00 (RF-DETR) commands as prepared, not run.

## R13 · Robustness test: SeaShips val + SDS val under fixed perturbations (2026-12-10)
`scripts/robustness_test.py` with `src/mtd/augment/perturb.py` (deterministic per image) → `reports/tables/robustness.md`, example `reports/figures/robustness_examples.jpg`. Each model at its own combined-val threshold; every image decoded once and all conditions predicted together. Conditions: haze (t 0.8, inside p00's haze augmentation range; t 0.5, outside), motion blur 7 / 15 px (vibration, platform motion), Gaussian noise σ 8 / 20, JPEG q20, overexposure (gain 1.3 + 30), low light (gain 0.4 + σ 4 noise). The training augmentations (D15) cover haze, contrast loss and blur (3–7 px); noise, JPEG and exposure shifts are not trained on.

**Δ recall vs clean** (SDS tiny = < 16 px at the 1280 input; clean: p00 0.839, v00 0.631):

| condition | p00 ep50 (final): SDS tiny / SDS all / SeaShips | v00 ep15: SDS tiny / SDS all / SeaShips |
|---|---|---|
| haze mild (t 0.8) | −0.01 / −0.00 / +0.00 | −0.06 / −0.03 / −0.01 |
| haze strong (t 0.5) | **−0.05** / −0.02 / −0.01 | **−0.35** / −0.13 / −0.15 |
| blur mild (7 px) | −0.02 / +0.00 / −0.01 | −0.07 / −0.01 / −0.01 |
| blur strong (15 px) | **−0.09** / −0.02 / −0.02 | **−0.16** / −0.06 / −0.08 |
| noise mild (σ 8) | −0.08 / −0.02 / −0.01 | −0.08 / −0.01 / −0.00 |
| noise strong (σ 20) | **−0.49** / −0.14 / −0.03 | −0.38 / −0.10 / −0.05 |
| JPEG q20 | −0.06 / −0.01 / −0.01 | −0.03 / −0.01 / −0.01 |
| overexposed | −0.02 / −0.02 / −0.01 | −0.04 / −0.02 / −0.00 |
| low light | **−0.19** / −0.04 / −0.01 | −0.27 / −0.08 / −0.03 |

- **Large vessels are robust:** SeaShips recall drops ≤ 0.025 for the final model under every condition. **Tiny vessels carry the risk:** the same perturbations cost them up to 0.49 recall.
- **False alarms do not rise** under any condition (SDS precision 0.94–0.97); degradations make the model quieter, not noisier.
- **Augmentation evidence:** p00 is far more robust than v00 to the conditions it was augmented for (strong haze −0.05 vs −0.35 tiny recall, −0.01 vs −0.15 on SeaShips; strong blur −0.09 vs −0.16), but not to those it was not (strong noise −0.49 vs −0.38, low light −0.19 vs −0.27, JPEG −0.06 vs −0.03). This is the pattern expected if haze/blur augmentation buys robustness without changing clean accuracy (R12). Caveat: p00 also differs in the P2 head and in 50 vs 15 epochs.
- **Implications:** sensor noise and low light are the weak points for tiny targets (add noise / gain / low-light augmentation, or denoise before detection; for night operations a thermal channel); strong haze is handled.

## D19 · RF-DETR on the same mix: one-shot run in a 7-hour budget (2026-12-10, relaunched 01:27 UTC)
- **Why:** the literature review's alternative (WUTDet: DETR-family about +20 AP_small over same-size YOLOs on shore-based small ships; Apache-2.0 licence) was prepared (d00) but never run; R12 showed the YOLO-side changes (P2, augmentation) give no measurable gain, so a different detector family is the remaining architecture question.
- **Run d01** (`configs/experiments/d01_rfdetr_small_mix_v00.yaml`): RF-DETR Small (DINOv2 backbone, COCO-pretrained), 1280 input, the **same v00 mix as p00** (SeaShips train + SDS vessels, horizontal/oblique views; exported by `export_roboflow_mix`, train/valid only), 20 epochs, batch 4 × grad accum 4, lr 1e-4, RF-DETR's default multi-scale and EMA. Measured ~16.5 min per epoch incl. val (2.3 it/s, 8,425 images), 10.1 GB peak (16 GB reserved); the GPU is ~88% busy, so a bigger batch was not worth a restart.
- **Protocol:** scored model = **the last epoch's EMA weights** (`last_ema.pth`; user's choice, 2026-12-10), so no checkpoint is selected; threshold = max F1 on SeaShips val + SDS val (`watch_epochs.py --final`); MODS scored for information; **SeaShips test + SDS test scored once at the end, authorised in advance by the user on 2026-12-10** ("the script should run training, evaluate then test on held-out data one shot").
- **Budget:** 7 h from the first launch (01:17:51 → 08:17:51 UTC, user, 2026-12-10). `scripts/run_d01.sh` caps training at the deadline minus 45 min for scoring (SIGINT, then `last.ckpt`). A first 14-epoch launch (01:17) was stopped after 9 minutes for this change; with `checkpoint_interval: 1` it would also have written a 543 MB archive per epoch and filled the disk, so the config now keeps one `last.ckpt`. Log: `runs/d01_rfdetr_small_mix_v00.log`; TensorBoard under `runs/d01_rfdetr_small_mix_v00/`.
- **Caveats for the comparison with p00:** a short schedule for a DETR (RF-DETR's default is 100 epochs), last epoch vs p00's val-chosen checkpoint, RF-DETR's own augmentation (no haze/blur), no tiling at eval; SDS val tiles are not scored for d01 (Ultralytics-only).

## R14 · RF-DETR-S (d01) results: val, MODS, held-out test and runtime (2026-12-10)
Run of D19 finished cleanly: training 01:27 → 06:51 UTC (20 epochs), scoring of `last_ema.pth` on val + MODS (`runs/d01_rfdetr_small_mix_v00/eval/mix_final_last_ema/`), then SeaShips test + SDS test once at 07:18 (`reports/tables/test_final_d01.md`, `eval/test_final_last_ema/`). Threshold 0.353 = max F1 on SeaShips val + SDS val.

**Training curve (RF-DETR's own val mAP50:95, mix val):** 0.676 after epoch 1, peak 0.687 at epoch 5, 0.690 at epoch 20; between them it stays at 0.67–0.69 while training loss falls 5.3 → 3.3. It was near its plateau after one epoch, so the 20-epoch budget (D19) did not limit it; more epochs would mostly fit the training set.

| | p00 ep50 (final YOLO, D18) | d01 RF-DETR-S last epoch |
|---|---|---|
| val AP / F1 (combined, our evaluator) | 0.621 / 0.942 | **0.690 / 0.960** |
| SeaShips val AP · SDS val R · SDS val tiny / small R (1280 input) | 0.679 · 0.936 · 0.839 / 0.939 | **0.762 · 0.951 · 0.893 / 0.939** |
| SeaShips test AP / AP50 / F1 (FP / FN) | 0.701 / 0.951 / 0.935 (117 / 68) | **0.765 / 0.978 / 0.952 (96 / 40)** |
| SDS test AP / AP50 / R / F1 (FP / FN) | 0.548 / 0.869 / 0.808 / 0.872 (139 / 575) | **0.616 / 0.929 / 0.893 / 0.925 (115 / 322)** |
| SDS test R tiny / small at the 1280 input | 0.598 / 0.809 | **0.812 / 0.833** |
| MODS (all frames, never tuned on) AP50 / P / R | 0.159 / 0.68 / 0.105 | **0.296** / 0.61 / **0.226** |
| MODS R small / large | 0.038 / 0.231 | 0.045 / 0.516 |
| params · end-to-end ms at 1280, RTX 3090 | 9.7 M · 15.3 (PyTorch FP16), 8.9 (TensorRT FP16) | 33.9 M · 81.3 (FP32 as scored), 35.3 (FP16 CUDA graph) |

- **RF-DETR-S is the most accurate model on every split**, and the choice rests on val (+0.07 AP, +0.018 F1), so promoting it is not test-driven. The biggest gain is where the project is hardest: SDS test tiny recall 0.60 → 0.81, SDS test misses 575 → 322. The SDS val→test drop (R9) remains (R 0.951 → 0.893).
- **MODS improves but is not solved:** recall doubles, almost all of it on large ships (0.23 → 0.52); small MODS ships stay at 4%. R5/R6 (training-data coverage) still holds.
- **Runtime** (`scripts/benchmark_rfdetr.py` → `reports/tables/runtime_rfdetr.md`; batch 1, 50 SeaShips val frames, 300 timed calls): FP32 eager 81.3 ms (12 FPS); RF-DETR's `inference()` predictor FP32 80.1 ms, FP16 49.7 ms (20 FPS), FP16 + CUDA graph 35.3 ms mean / 17.5 ms median (28 FPS). Both FP16 variants keep every box of the scored FP32 model above the threshold (52/52, IoU ≥ 0.5). FP16 calls alternate between about 17 ms and 40–80 ms (≈40% slow) independent of frame and warm-up; cause not isolated (likely host-side pre/post-processing on the shared CPU), so the mean is the reported figure. No TensorRT engine for RF-DETR.
- **Headline (README):** two models, a speed/accuracy trade-off: RF-DETR-S most accurate (≈28 FPS at best), YOLO26s-P2 real-time (112 FPS TensorRT). D18 stays the final real-time model; errors, operating points, robustness and videos exist only for it.
- **Caveats:** single run and seed; last epoch, no checkpoint selection; 3.5× the parameters and a different pretrained backbone (DINOv2), so this compares setups as run, not architectures at equal cost; RF-DETR used its own augmentation (no haze/blur) and was not robustness-tested; SDS val tiles not scored for d01.
- **Videos and samples (2026-12-10, after the benchmark):** `scripts/predict_video.py` now runs RF-DETR checkpoints (FP16 predictor) with the same ByteTrack settings as YOLO (`src/mtd/infer/track.py` feeds RF-DETR boxes to Ultralytics' BYTETracker with `tracker_config`). Rendered with explicit model names in the banner: MODD2 kope75 (415 frames, 10 fps) and the SDS val clip NorthSea 0116 (120 frames, every 15th source frame at 4 fps) for RF-DETR-S and YOLO26s-P2; the two older p00 videos of these sequences were replaced by the `_yolo26s_p2` versions (same detections). MODD2 kope75: RF-DETR 1.40 detections / frame, 403 of 415 frames with a detection, 6 tracks ≥ 10 frames; YOLO 0.91, 338, 5. On the SDS clip tracks break often (median 4 frames) because consecutive processed frames are 0.5 s apart. Test grid: `reports/samples/grid_test_rfdetr_s.jpg` (`render_samples.py --part seaships sds --min-gt 2`, saved test predictions, no new inference). README GIFs in `reports/figures/readme/`.
- **README restructured for examiners** (2026-12-10): headline GIFs + grid, contents, data/splits/training mix, one training and one evaluation block with an experiment table, shortened results; internal run codes and decision ids removed from the README (they remain here and in config/run names).
- **README follow-ups** (2026-12-10): GIFs re-made at the same 640×375 size (MODD2 cropped to the SDS clip's aspect, sky removed); held-out test split into a SeaShips table and an SDS table; MODS miss example `reports/samples/mods_missed_rfdetr_s.jpg` = the MODS frame with the most missed vessels for RF-DETR-S at its val threshold (`render_samples.py --pick most-missed --zoom`): kope103 frame 00030900, 17 missed vessels, the close sailboat found, the boats moored along the quay missed.
- **RF-DETR TensorRT and the latency fix** (2026-12-10, user-requested before closing): `scripts/export_rfdetr_trt.py` (RF-DETR's own exporter: ONNX, then a TensorRT 10.16 FP16 engine, batch 1, 1280) → `runs/d01_rfdetr_small_mix_v00/export/rfdetr_s_fp16.trt` (66 MB). `benchmark_rfdetr.py --engine` → `reports/tables/runtime_rfdetr_tensorrt.md`: **14.0 ms mean (72 FPS)**, p99 14.9 ms, every box of the scored FP32 model kept (263/263 above the threshold on 200 SeaShips val frames). **Cause of the bimodal FP16 latency found:** torch's default 64 CPU threads on this 128-core host; the slow calls are RF-DETR's CPU-side pre/post-processing contending for threads (TensorRT: mean 37 ms, median 13.6 ms at 64 threads; 13.7 ms at 8, 14.5 ms at 1). `benchmark_rfdetr.py` now sets `--threads 8` by default; re-measured: FP32 eager 81.0 ms, FP16 predictor 24.3 ms, FP16 CUDA graph 18.9 ms (53 FPS), all unimodal. YOLO TensorRT FP16 re-checked at 8 threads: 8.9 ms, unchanged. **Headline update:** both models are real-time on the RTX 3090 (RF-DETR-S 72 FPS, YOLO26s-P2 112 FPS, both TensorRT FP16), so RF-DETR-S costs 1.6× the latency for +0.06 to +0.07 AP; YOLO26s-P2 is "fastest", no longer "the real-time model". MODD2 frames (`data/extracted/MODD2_video_data_rectified`) deleted to free disk for the TensorRT install; re-download with `WITH_MODD2=1`.

