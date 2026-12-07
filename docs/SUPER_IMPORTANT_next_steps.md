# ⚠️ SUPER IMPORTANT: project state and the next step to take (2026-12-07)

Read this first when you come back. It records where the work stopped, what exists where, the
data facts behind the next decision, and the exact next step. Details are in
`docs/decision_log.md` (D1–D10, F1, R1–R2) and `notebooks/01_data_overview.ipynb`.

---

## 1 · Where we stopped

- **We are in a design discussion, not in the middle of a task.** Nothing is running and nothing is
  half-built.
- The Task-6 run (s01) was **not** started. The user paused to rethink the overall approach first,
  because the three datasets differ in viewpoint, classes and object size, and the zero-shot results
  (R2) showed that a SeaShips-only model does not solve the small/distant-vessel part of the brief.
- **The next step is to answer the open question in §6.** Then pick an approach, write a short design
  doc, and only then spend GPU time.

## 2 · What survives a lost machine

The Vast instance has **no persistent volume** (`workspace_is_volume: false`), so everything outside
git is lost if it is destroyed.

| what | where it lives now | how to get it back |
|---|---|---|
| code, configs, tests, splits, decision log, this file, notebook | **GitHub** (`main`, pushed 2026-12-07) | `git clone` |
| `runs/` (e00/e01 weights `best.pt`, all eval outputs incl. the SeaShips test run, logs) | **Google Drive** (copied by the user, 2026-12-07) | copy back to `runs/` |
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

Then restore `runs/` from Drive. Cross-dataset evals need `runs/<exp>/eval/val/threshold.json`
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

**Test-set note:** SeaShips test has been scored **once, for e00**, before the SDS / RF-DETR work.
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

## 6 · ➡️ NEXT STEP: choose the approach (scope is settled, see D11)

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

**Open: which approach.** Inference-only tiling on e00, vs fine-tuning e00 on SDS vessels, vs one
joint vessel model (SeaShips + SDS vessels + zoom-out scale augmentation). See the conversation of
2026-12-07, or the design doc once written.

**After the choice:**
1. Write a short design doc in `docs/superpowers/specs/`, get it approved, then plan.
2. Only then train. Candidates already configured: `s01` (SDS full frame, cheap), `s00` (SDS tiled,
   expensive), `d00` (RF-DETR). They may change with the chosen design.

**Still on the list (do not start without the user):** FP/FN error analysis of e00 on SeaShips val by
cause; simulated far-field SeaShips val (downscaled frames); RF-DETR comparison.

## 7 · Housekeeping notes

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
