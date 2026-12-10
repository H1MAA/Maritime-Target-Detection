# ⚠️ SUPER IMPORTANT: project state and the next step to take (updated 2026-12-10)

Internal working file (not part of the submission). Read this first when you come back. It records where the work stopped, what exists where, the
data facts behind the next decision, and the exact next step. Details are in
`docs/decision_log.md` (D1–D19, F1–F2, R1–R14) and `notebooks/01_data_overview.ipynb`. What the brief
requires, and how far each deliverable is, is in §7.

---

## 1 · Where we stopped (updated 2026-12-10)

- **Final model (D18):** p00 = YOLO26s + P2 head on SeaShips + SDS vessels (v00 mix) with haze/contrast/blur, **epoch 50** (`runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt`), threshold **0.271**, chosen on combined val only.
- **Held-out test scored once (R9, user-authorised 2026-12-09):** SeaShips test AP 0.701 / AP50 0.951 / F1 0.935 (e00: 0.696 / 0.960 / 0.946); SDS test AP50 0.869, R 0.808, tiny R at 1280 input 0.598. Do not rescore (`score_test.py` refuses).
- **Done since 12-08:** MODS diagnosis, matching rules, class mismatch, missed-ship breakdown (R5, R6); runtime PyTorch and TensorRT (R7, R10: FP16 engine 8.9 ms / 112 FPS at 1280, lossless); demo videos on MODD2 + SDS val with ByteTrack (R8, `reports/videos/`); error analysis with crop sheets on SeaShips/SDS test (R11); README Results section.
- **Remaining (no GPU needed):** technical report (`reports/technical_report.md` is a stub); README approach + assumptions. Operating points are done (R12, `reports/tables/operating_points.md`).
- **RF-DETR-S d01 done (D19, R14):** most accurate on every split (val AP 0.690 vs 0.621; SeaShips test AP 0.765; SDS test R 0.893, tiny R 0.812; MODS AP50 0.296) but 28 FPS at best vs YOLO's 112 FPS TensorRT. README headline = both models (speed/accuracy trade-off). Test scored once; do not rescore.
- **Robustness sweep done (R13).** Review corrections and operating points: R12.
- **Not done, report as limitations:** P2 vs augment confound (D15), single seed, RF-DETR not robustness-tested and no TensorRT for it, no relabelled MODS sample, SDS label noise (R11), no edge hardware.
- **Deadline: Thursday 2026-12-10.**

## 2 · What survives a lost machine

The Vast instance has **no persistent volume** (`workspace_is_volume: false`), so everything outside
git is lost if it is destroyed.

| what | where it lives now | how to get it back |
|---|---|---|
| code, configs, tests, splits, decision log, this file, notebook | **GitHub** (`main`, pushed 2026-12-07) | `git clone` |
| `runs/` (all weights incl. every 5th p00 epoch, TensorRT engines, all eval outputs and predictions, logs) | **Google Drive** (user sync; last full copy 2026-12-07, re-sync after 2026-12-10) | copy back to `runs/` |
| off-GPU bundle (2026-12-10): `runs/` eval outputs + predictions + logs + final weights (e00/e01/h00/v00/p00 ep50), `data/processed/*/annotations` + `images.csv`/`boxes.csv` (455 MB) | `/workspace/cvod01_offgpu_bundle.tar.gz` → **sync to Drive** | `tar -xzf` in the repo root |
| demo videos, error sheets, tables, figures | **GitHub** (`reports/`) | `git clone` |
| raw / extracted / processed data | nowhere (not versioned) | rebuild, see below |

**Rebuild on a fresh machine:**

```bash
uv sync
WITH_MODS=1 bash scripts/download_data.sh            # SeaShips + SeaDronesSee + MODS (resumable)
uv run python scripts/prepare_data.py --config configs/data/seaships.yaml
uv run python scripts/apply_split.py   --config configs/data/seaships.yaml
uv run python scripts/prepare_data.py --config configs/data/seadronessee.yaml
uv run python scripts/apply_split.py   --config configs/data/seadronessee.yaml
uv run python scripts/prepare_data.py --config configs/data/mods.yaml   # no split: scored whole
uv run pytest -q                                      # 176 passed on 2026-12-07
```

Then restore `runs/` from Drive (or extract the off-GPU bundle).

**CPU-only machine:** `uv sync` pulls torch from the CUDA 13.2 index (Windows/Linux x86 wheels exist and fall back to CPU; there are none for macOS, where `[tool.uv.sources]` would need a CPU index). Report writing, README, tables and figures from saved predictions need no GPU and no images except for new crops. Cross-dataset evals need `runs/<exp>/eval/val/threshold.json`
(e00: 0.33545, e01: 0.505) as well as the weights.

## 3 · What is done

| step | result | where |
|---|---|---|
| SeaShips leakage-safe split by recording | train 4,825 / val 1,061 / test 1,114 | D1, `reports/tables/split_seaships.md` |
| Baselines e00 (YOLO26s @1280) and e01 (@640) | val AP 0.680 / 0.663 | R1 |
| SeaDronesSee converted and split by source video | 7,153 / 1,708 / 1,616, 0 shared videos | D7, `reports/tables/split_seadronessee.md` |
| Eval options for zero-shot runs | `--gt-classes`, `--tile N`, `--split all` (external data only) | D9, `scripts/evaluate.py` |
| MODS converter | 7,754 exhaustive left frames, `negative` boxes dropped | D10, `src/mtd/data/mods.py` |
| **SeaShips held-out test, e00** (authorised by the user) | AP 0.696, AP50 0.960, F1 0.946 @0.335 | R2 |
| Zero-shot e00/e01 on SDS val and MODS | recall 4–22%; **0 on tiny/small vessels** | R2 |
| Data overview of all three datasets | tables, plots, sample frames | `notebooks/01_data_overview.ipynb` |

**Test-set note:** SeaShips test has been scored twice: e00 (R2, 2026-12-07) and the final p00 epoch 50 (R9, 2026-12-09, with SDS test). Neither was used for any choice.
Nothing was selected on it. Any later model choice must still be justified on val only (R2).

## 4 · The three datasets (facts for the decision)

| | SeaShips(7000) | SeaDronesSee | MODS |
|---|---|---|---|
| platform / viewpoint | fixed **shore** surveillance cameras, near-horizontal, 16 camera ids | **drones** (DJI Mavic, M210, Trinity fixed-wing); mostly oblique / top-down, **743 frames near-horizontal** (gimbal pitch ≤ 10°) | camera on an **unmanned surface vehicle**, ~1 m above water, moving |
| images | 7,000 | 10,477 (official train + val pooled) | 7,754 (of 8,175 left frames) |
| resolution | 1920×1080 | 3840×2160 (6,830), 1920×1080 (1,834), 5456×3632 incl. portrait (1,338), ~1230×933 (475) | 1278×958 |
| boxes / image | 1.3 | 6.4 | 5.7 |
| classes (instances) | ore carrier 2,199 · fishing boat 2,190 · bulk cargo carrier 1,952 · general cargo ship 1,505 · container ship 901 · passenger ship 474 | swimmer 43,302 · boat 15,236 · buoy 4,949 · jetski 2,650 · life-saving appliances 1,253 | ship 26,657 · other (buoys, debris, poles) 17,238 · person 437 |
| metadata | camera id + timestamp (OCR of the burnt-in overlay) | drone, source video, frame no, altitude (5–260 m), gimbal pitch; missing for M210 1080p + Trinity (3,172 images) | sequence (88), site (7), frame no, IMU roll/pitch/yaw, GPS, water-edge polylines, stereo calibration |

**Vessels only** (the one class all three share), by native √area:

| | tiny < 16 | small 16–32 | medium 32–96 | large > 96 | median √area |
|---|---|---|---|---|---|
| SeaShips (all 6 classes) | 0 | 15 | 784 | 8,422 | 275 px |
| SeaDronesSee (boat + jetski) | 67 | 1,802 | 7,112 | 8,905 | 95 px |
| MODS (ship) | **3,672** | **8,944** | 11,388 | 2,653 | 34 px |

## 5 · Findings that shape the next decision

1. **The small and distant vessels are almost all in MODS.** That is currently our external test set
   (D10), never trained on. SeaShips and SDS together have 67 tiny vessels.
2. **Only "vessel" is common to all three.** Swimmers, buoys and life-saving appliances (SDS) and
   person/other (MODS) each exist in one dataset only.
3. **Vessel types differ:** SeaShips is large commercial traffic; MODS is mostly sailboats, yachts and
   small craft; SDS boats are small motorboats and RIBs, mostly seen from above. This, not box
   conventions, is why the zero-shot recall collapsed (R2).
4. **Shore and USV objects lie on a thin horizon band** (box-centre y ≈ 0.35–0.55 in SeaShips, ≈ 0.57
   in MODS). Drone objects spread over the frame, but about 740 SDS frames are horizon views too.
5. **Resolution varies up to 4×.** Resizing a 4K drone frame to 1280 shrinks objects 3×; native tiling
   raised e00's SDS recall from 0.132 to 0.215 (R2).
6. **Compute so far is small:** e00/e01 trained (3.0 h and 1.3 h). An SDS epoch costs about 3 min at
   full frame and 20–25 min tiled.

## 6 · Approach choice (decided 2026-12-08: joint SeaShips + SDS vessels, then P2; kept for history)

**Settled on 2026-12-07 from the brief (CVOD01.pdf, not in git) and the user:**
- **Target:** class-agnostic **vessels**. The brief says "maritime vessels / relevant sea targets in
  coastal or open-sea RGB imagery and video". Other sea targets (swimmers, buoys) are reported as a
  limitation and a production extension.
- **Headline:** the SeaShips hidden test. The brief: MODS "should not replace the main SeaShips test".
- **MODS is test-only.** The brief: it "may be used only for qualitative or additional generalization
  analysis". Training on MODS is ruled out.
- **The central tension to state in the report:** the brief's priority is small and distant targets,
  but SeaShips test has 0 tiny and 0 small boxes. The brief asks "whether overall mAP hides poor
  performance on small or distant targets", so the small-target evidence must come from MODS recall
  by size, SDS val, and simulated far-field SeaShips.
- **Evidence for the next choice:** on MODS, e00 makes **no** detection on tiny ships even at conf
  0.001 and IoU 0.3, and finds 2–4% of small ones. Inference-only tricks (SAHI / tiling) cannot fix
  what the model never proposes; small vessels must be seen in training.

### Would SAHI-style tiling on e00 help zero-shot on MODS?

Only a little, and not for tiny ships. On MODS, e00's best match per GT ship at **any** confidence:

| size | n | IoU ≥ 0.5 | IoU ≥ 0.3 |
|---|---|---|---|
| tiny | 3,672 | 0.000 | 0.000 |
| small | 8,944 | 0.024 | 0.044 |
| medium | 11,388 | 0.310 | 0.375 |
| large | 2,653 | 0.474 | 0.600 |

- Tiling helps by upsampling each tile: 640-px tiles at imgsz 1280 make objects 2× larger. A 12-px
  boat becomes 24 px, still far below anything SeaShips taught the model (5th percentile about 75 px).
- Reaching SeaShips-like sizes would need about 4× upsampling (~320-px tiles, ~16 per frame). That
  means about 16× the latency, upscaled blur, and more glitter false alarms.
- It is still worth measuring: `--tile 640` costs about 15 min of GPU on all of MODS and gives the
  report an honest "inference-only" row.

### Label handling (proposed; part of the design doc)

Every dataset maps to one class, `vessel`:

| mismatch | proposal | why |
|---|---|---|
| SeaShips' 6 ship types | all become `vessel` | already done (D2) |
| SDS swimmer / buoy / life-saving appliance | drop the boxes, keep the images, so these objects count as background | the system must not raise a vessel alarm on them. Matches how we score (D9). Blacking them out would add unrealistic patches. |
| MODS person / other / negative | not trained on; excluded from GT, so detections on them count as false alarms | D10 |
| Box extent: SeaShips and SDS box the whole vessel, MODS only the hull (no masts) | don't retrain to match. On MODS, report AP50 as primary and recall at IoU 0.3 as a sensitivity check, and explain why AP50:95 is depressed there | MODS's own protocol uses 15% overlap. At IoU 0.3, e00's large-ship coverage rises from 47% to 60% |

### The approaches (open: the user picks one)

**A · Inference-only: tiling / SAHI on e00.**
- Cost: about 15 min of GPU.
- Gain: helps medium ships; cannot create small-ship detections the model never learned.
- Role: a baseline row, not the solution.

**B · Sequential transfer: fine-tune e00 on SDS vessels, then test on MODS.**
- Drifts the model away from SeaShips, which is the headline test.
- SDS vessels are mostly top-down at a median of 95 px, with only 67 tiny and 1,802 small ones. B
  teaches viewpoint more than small size.

**C · One joint vessel model (recommended).**
- **Data:** SeaShips train plus SDS vessel frames, with SDS cropped at native resolution so small
  boats keep their real pixel size.
- **Zoom-out scale augmentation on SeaShips:** a wider mosaic scale range, so ships appear at 10–40
  px. This is physically plausible as simulated distance and is the only source of small *ship-type*
  vessels. Add haze and blur so tiny ships are not unrealistically crisp.
- **Training:** fine-tune from e00 to save compute (rough estimate 3–5 GPU-hours, to be firmed up in
  the design doc).
- **Selection:** on SeaShips val (the headline must not drop) plus SDS val small-vessel recall. MODS
  stays untouched until the final external check. SAHI is measured on top of C as an inference
  option.
- **Why:** it targets the brief's priority, protects the headline, and gives a clean comparison:
  e00 (SeaShips only) vs C (plus small vessels), on the same three test views.

**Suggested order:** run A's measurement first (15 min, baseline row), then write the design doc for
C, get it approved, then plan.

**After the choice:**
1. Write a short design doc in `docs/superpowers/specs/`, get it approved, then plan.
2. Only then train. Candidates already configured: `s01` (SDS full frame, cheap), `s00` (SDS tiled,
   expensive), `d00` (RF-DETR). They may change with the chosen design.

**Still on the list (do not start without the user):** FP/FN error analysis of e00 on SeaShips val by
cause; simulated far-field SeaShips val (downscaled frames); RF-DETR comparison.

## 7 · What the brief (CVOD01) requires, and where we stand

**Deliverable status on 2026-12-10** (the tables below are the 2026-12-07 snapshot, kept for history):

| # | deliverable | status |
|---|---|---|
| 1 | repository | done: 244 tests; data → split → train → eval → test → export → video scripts |
| 2 | README | Results done; approach + assumptions still to write |
| 3 | technical report | **to write** (stub); source = decision log |
| 4 | P, R, F1, mAP@0.5, mAP@0.5:0.95, by size | done: val (D18), test (R9), `reports/tables/test_final.md` |
| 5 | error analysis with FP/FN examples | done: R5, R6, R11, `reports/figures/errors/`, `reports/figures/mods_errors/` |
| 6 | sample images + video | done: `reports/videos/` (6 MODD2 + 1 SDS clip, ByteTrack), `reports/samples/` |
| 7 | runtime | done: R7 (PyTorch GPU/CPU), R10 (TensorRT FP32/FP16/INT8) |
| bonus | tracking | done in the videos (ByteTrack at the operating threshold) |
| req 3 | robustness across variation | done: perturbation sweep on val (R13), augmentations (D15), glare clip (R8) |


The PDF is kept outside git (`.gitignore`: `docs/assignment/*.pdf`). This section transcribes its
requirements so the work can continue without it. Status as of 2026-12-07.

**Objective:** "Design, implement, and evaluate a practical vision solution for detecting **small and
distant maritime targets** in RGB images/video." It is intentionally open-ended: the candidate
selects and justifies the complete technical approach.

**Introduction (the confusers to expect):** targets "may occupy only a few pixels and may be
confused with waves, wakes, sun glitter, haze, horizon clutter, coastline structures, birds, or
sensor noise". The goal is to show engineering judgment in data preparation, model selection, error
analysis and deployment trade-offs.

### 7.1 Business requirements

| # | requirement (brief wording, shortened) | status |
|---|---|---|
| 1 | Detect maritime vessels / relevant sea targets in coastal or open-sea RGB imagery **and video** | vessels on images done (e00); video not started. Scope: vessels (D11) |
| 2 | Prioritise reliable detection of **small, distant, low-contrast** targets, keeping false alarms practical | **open, the main gap**: no small-target capability yet (R2, D11). Approach C targets it |
| 3 | Robustness across scale, viewpoint, illumination, haze, reflections, waves, wakes, partial occlusion, camera vibration | not addressed yet. Augmentation policy and error analysis to come |
| 4 | Evidence of generalisation beyond the easiest training examples | started: zero-shot on SDS and MODS (R2). To repeat for the final model |
| 5 | Practical performance: accuracy metrics **and inference speed/latency** | accuracy done; latency benchmark not started (only end-to-end img/s) |
| 6 | Known limitations, failure cases, changes before production | not written yet. Notes so far: AGPL licence (D4), vessel-only scope (D11), MODS label mismatch (D10) |

"No architecture, detector family, augmentation policy, image resolution, training recipe, or
post-processing method is prescribed. The candidate must make and justify these decisions."

### 7.2 Main problems to investigate

| problem | what the brief asks | status |
|---|---|---|
| Small-object sensitivity | how target size affects the detector, and how the approach handles very small objects | evidence collected (R1 resolution ablation, R2 by size, MODS ceiling in §6); the fix is the open approach |
| False positives | most common false alarms (waves, glare, wakes, horizon/shore structures, birds, clutter), the evidence for the root cause, how to reduce them | not started |
| False negatives | missed targets, especially distant or low-contrast; **business cost of a miss vs a false alarm** and how it changes the operating point | not started. The threshold rule exists (`max_f1` / `min_precision`, D5), but the cost argument is not written |
| Data augmentation | realistic maritime variation; why each is physically plausible and which failure mode it targets; avoid unrealistic scenes | not started. Candidate set in `docs/literature_review.md` §4; zoom-out in approach C |
| Model selection | choose on the problem, not popularity; trade off small-object accuracy, recall, latency, memory, resolution, model size, deployment | partly: YOLO26s chosen (D4), 1280 vs 640 ablation (R1); RF-DETR-S d01 run on the same mix (R14): more accurate, slower |

### 7.3 Dataset and evaluation protocol (from the brief)

- **SeaShips** is the primary development dataset: six vessel categories, real coastline
  surveillance video.
- **Split:** about 70 / 15 / 15 train / val / hidden in-domain test, separated by source video or
  sequence. Ours is by recording (D1); the interviewer accepted it.
- **MODS / MODD2** is optional, "only for qualitative or additional generalization analysis. It
  should not replace the main SeaShips test because the label taxonomy and task definition differ"
  (D10, D11).

### 7.4 Expected candidate analysis (the report must answer each)

| question | status |
|---|---|
| What the data distribution looks like and which cases are most difficult | data facts done (§4, notebook, EDA tables); "most difficult cases" needs the error analysis |
| Why the selected model/architecture fits the business problem | partial (D4); final choice pending |
| Why the selected augmentations fit, and what risks they introduce | not started |
| How the confidence / operating threshold was chosen and how it shifts FP vs FN | method done (D5, val-selected max-F1); the FP/FN discussion is not written |
| **Whether overall mAP hides poor performance on small or distant targets** | yes, and we can show it: SeaShips AP50 0.96 vs 0 tiny/small recall on MODS (R2). Central point of the report |
| Which error categories dominate, and which next change would have the highest impact | not started (error analysis) |
| What changes a real-time or edge deployment would need | not started (export, latency, quantisation) |

### 7.5 Deliverables

| # | deliverable | status |
|---|---|---|
| 1 | Source code / repository: self-contained, reproducible, clearly structured | in progress: 176 tests; data → split → train → eval scripts work |
| 2 | README: setup, run instructions, dataset preparation, assumptions, chosen approach | partial: setup and commands done; "Results" says TBD; approach and assumptions not written |
| 3 | Short technical report: design decisions, model/data choices, experiments, trade-offs, production considerations | **only a stub**: `reports/technical_report.md` has section headings only. The decision log is its source |
| 4 | Quantitative evaluation: P, R, F1, mAP@0.5, mAP@0.5:0.95, broken down by target size | done for e00/e01 (val, e00 test, zero-shot); `scripts/evaluate.py` |
| 5 | Error analysis: representative FPs and FNs, likely causes, proposed fixes | not started (no `analyze_errors` script yet) |
| 6 | Visual results: sample images and **at least one short video** with predictions in realistic maritime scenes | not started (`reports/videos/` is empty; no `predict_video` script yet) |
| 7 | Runtime report: measured FPS and/or latency on the hardware used | not started (no benchmark script yet; `src/mtd/bench/` is empty) |
| bonus | Temporal consistency or tracking on video (not required) | not started |

**Format:** "short technical report", about 5 pages with detail in appendices (interviewer). Our
own constraints: a reproducible inference and eval script, and the held-out test unused for
selection.

**Evaluation emphasis:** "engineering judgment, measurable improvement, error analysis, and clear
reasoning — not use of a specific model family." The interviewer added that the reasoning behind
each choice is graded as much as the scores.

**Deadline: Thursday 2026-12-10** (user, 2026-12-08). This replaces the earlier estimate of
2026-12-19, which assumed the full 2 weeks of the brief.

**Not started at all (must fit in the remaining time):**
1. the small-target model (approach C or alternative);
2. FP/FN error analysis by cause;
3. augmentation policy with justification;
4. latency/FPS benchmark;
5. demo video;
6. README results and approach;
7. the technical report itself.

## 8 · Housekeeping notes

- **Repo hard rules** (from the task brief):
  - Test splits are held out; only the user authorises `--split test --final`.
  - Never edit `data/splits/seaships/`.
  - Code changes are test-first.
  - Use `uv run` for everything; long jobs run in tmux with `tee runs/<name>.log`.
  - Commit messages are one line with a prefix, no trailers; push only when the user says so.
- **Pre-existing lint findings:** `ruff check` on the whole repo reports 17, all in files not touched
  since: `scripts/eda.py`, `scripts/make_split*.py`, `src/mtd/data/dedup.py`, `src/mtd/viz/eda.py`.
- **Notebook size:** `notebooks/01_data_overview.ipynb` is committed with outputs (about 8 MB). It was
  executed with a temporary `uv run --with nbformat --with nbclient`; `nbformat` is not a project
  dependency.
