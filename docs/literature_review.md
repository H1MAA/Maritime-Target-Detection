# Literature Review: Detecting Small, Distant, Low-Contrast Vessels in RGB Imagery

*Scope: work from 2022–2026, plus a few older references that are still widely used. Compiled 2026-12-05 using web search, because the academic-search service was down. Some numbers come only from abstracts or search snippets because the full text was paywalled or blocked. These are marked **[snippet only]**. Any number marked **[unverified]** could not be checked at all.*

## 1. SeaShips: what has been reported

SeaShips [1] contains 31,455 frames at 1920×1080, from 45 coastal cameras around Hengqin, Zhuhai, with six classes. Only **SeaShips(7000)** (7,000 images, 9,221 boxes [14]) can be downloaded publicly [2]. The original paper reports two things that matter here. Fishing boats are the weakest class because they are small (about 70×130 px). Multi-scale training gave YOLOv2 about +2 mAP, because a 416 px input "is too small for 1920×1080 images" [1].

| Paper (year, venue) | Detector / input | SeaShips result |
|---|---|---|
| S3Det [3] (2024, ACCV) | YOLOv8 + EfficientNetV2 + Gold-YOLO neck + NWD loss + "Feedback Small-Cut&Paste" | YOLOv8 baseline: P 97.6, R 97.1, **mAP50 98.7, mAP50:90 84.0**. S3Det: 99.0 / 84.0. RT-DETR: 98.1 / 79.4. YOLOv7: 99.2 / 80.8 |
| YOLOSeaShip [4] (2024, Eur. J. Remote Sensing) | YOLOv7-tiny + partial conv + parameter-free attention | mAP 0.976, 119.8 FPS **[snippet only]** |
| C-YOLO (2026, Applied Sciences) [5] | improved YOLOv7 | mAP50:95 0.552 vs 0.509 baseline **[snippet only]** |
| KAN-YOLO (2025, Multimedia Systems) [6] | YOLO variant | mAP50:95 82.7 **[snippet only]** |

**Takeaway:** mAP@0.5 on SeaShips(7000) has saturated at about 98–99%. The ablation in S3Det [3] shows that NWD loss, copy-paste, and a new neck each add only +0.1–0.3 points. Absolute mAP50:95 values range from 55 to 84 across papers. That range suggests the papers use incompatible splits and protocols. None of the SeaShips papers I could read describes a split grouped by video. A headline mAP50 close to 99% should therefore be treated as an in-distribution, probably leaky ceiling, not as evidence of good small-target performance.

**Leakage mechanism.** SeaShips frames were sampled every 50 frames (about 2 s) from 1-minute clips. Empty or repeated frames were removed by hand, but frames from the same clip were kept [1]. A random image-level split therefore puts near-identical views of the same ship in both train and test. The assignment brief asks for splits by source sequence for exactly this reason. Leakage-aware splitting is standard practice in other maritime ML work, where data is grouped by vessel or recording day [7]. Practical fix: cluster frames by perceptual hash, timestamp or filename adjacency, and box geometry, then split by cluster.

## 2. Small-object techniques that help

- **Input resolution first.** At 640 px, a 1920 px frame is downscaled 3×, so a 30 px boat becomes about 10 px. Higher resolution is the cheapest lever [1][16].
- **P2 (stride-4) head.** Ultralytics ships `yolov8-p2.yaml` and `yolo26-p2.yaml`; I checked both in the repository. A SeaShips paper with a YOLOv8 P2 head reports gains [8] **[snippet only]**. LiM-YOLO (2025) argues that shifting to P2–P4 and dropping P5 is better than only adding P2 [9]. The cost is higher compute and memory.
- **Slicing (SAHI).** Slicing at inference alone gave +5.1 to +6.8 AP on VisDrone/xView. Adding slice-aided fine-tuning raised the total gain to +12.7 to +14.5 AP [10]. It is detector-agnostic and MIT-licensed, but latency scales with the number of tiles. In the MaCVi 2024 detection track, the 3rd-place team used SAHI with 640 px tiles and 20% overlap [12].
- **Wasserstein box similarity (NWD).** NWD replaces IoU in assignment, NMS, and loss for tiny boxes. It gave +4.3 AP on AI-TOD-v2 [11]. On SeaShips the gain was only +0.1 to +0.2 [3]. Expect it to help mainly the sub-16 px regime.
- **Horizon-aware cropping and super-resolution.** MODAN [13] (JMSE 2023) finds the horizon, applies SRCNN to the band around it, runs separate far-field and near-field detectors, and merges them with weighted box fusion. It reports +7% AP and 59% fewer false detections than earlier multifocal methods **[snippet only]**. This is a cheap structural prior for fixed coastal cameras.
- **Assignment for tiny objects.** YOLO26 claims "STAL", a small-target-aware label assignment **[unverified, secondary sources only]** [17].

## 3. Real-time detector families and licences

The WUTDet benchmark (2026) [14] is the most relevant recent comparison: 100k shore-based images with dense small ships. Tested at 640 px:

| Model | AP50:95 | AP_small | FPS (bs16) | Licence |
|---|---|---|---|---|
| YOLOv8-S / YOLO11-S / YOLOv12-S | 62.5 / 62.6 / 62.4 | 33.5 / 33.9 / 33.4 | 60 / 57 / 30 | AGPL-3.0 |
| RT-DETR-R50 | 65.9 | 46.0 | 10 | Apache-2.0 |
| D-FINE-S | 71.4 | 56.1 | 31 | Apache-2.0 |
| DEIM-D-FINE-S | 71.8 | 56.7 | 31 | Apache-2.0 |

In that benchmark, DETR-family models with deformable multi-scale attention beat same-size YOLOs by more than 20 AP_small, at roughly half the speed. The lightweight LW-DETR-S did not (35.9 AP_small). RF-DETR (2025) [15] is a NAS-searched DINOv2-backbone DETR. It is the first real-time model above 60 COCO AP, but there are no maritime results for it yet. RF-DETR N/S/M/L are Apache-2.0, while XL/2XL use the PML-1.0 licence (checked in the repository README).

**Licences (from the GitHub API, Dec 2026).** AGPL-3.0: Ultralytics (YOLOv8/11/26, plus RT-DETR inside Ultralytics), YOLOv10, YOLOv12, YOLOv13. GPL-3.0: original YOLOv9. Apache-2.0: RT-DETR/RT-DETRv2 (original repo), D-FINE, DEIM, RF-DETR N–L. MIT: SAHI, ByteTrack, BoT-SORT, OC-SORT, MultimediaTechLab YOLO. DEIMv2 is **non-commercial only**. For a take-home, AGPL is acceptable. For production, the Apache-2.0 DETRs avoid copyleft.

## 4. Maritime false positives and plausible augmentation

- **Reflections and glitter.** These reduce mAP by 1.2–9.6 points across detectors. A heatmap-based sliding filter removes 34.6% of false positives with little loss of true positives (Yalçın & Ekenel, BMVC-W 2024) [18]. In the MaCVi 2023 detection track, most false positives were reflections [19].
- **Temporal context.** WaSR-T (IROS 2022) uses short frame stacks to tell reflections from objects. It produces 41% fewer false positives overall and over 53% fewer inside the danger zone on MODS [20].
- **Wakes.** HullWake (2026) notes that detectors rely on wakes, which causes false positives on wake-like clutter and misses for stationary hulls. It proposes hull-first supervision [21] (preprint).
- **Shore structures and mooring posts.** MaCVi 2023 found that atypical objects and distant buoys were missed by every method [19]. The LaRS protocol does not penalise detections over land [12].
- **Augmentation evidence is thin.** Copy-paste for small objects gave +7.1% relative small-object AP on COCO [22]. Ghiasi et al. (CVPR 2021) is the main Simple Copy-Paste reference [23]. A 2026 UAV study found that plain copy-paste *hurt* in adverse weather (sharp pasted edges) while MixUp helped [24] **[snippet only]**. Fog simulation improved robustness in remote-sensing ship detection, but no mAP figures were available [25] **[snippet only]**. I found **no maritime ablation** for motion blur or low-light augmentation.

**Physically plausible augmentation set** (my synthesis, not a published recipe): scale jitter / zoom-out (distance); atmospheric-scattering haze *I = J·t + A(1−t)* with *t* falling toward the horizon; gamma/low-light shifts with sensor noise; small-kernel motion blur (vibration) and JPEG artefacts; feather-blended small-boat copy-paste restricted to the water near the horizon [24]; horizontal flip. Avoid vertical flips, large rotations, and hue shifts that make the sea an unrealistic colour.

## 5. MODS/MODD2 and MaCVi lessons

**MODS benchmark.** MODS [26] (T-ITS 2021) has about 81k USV stereo frames and over 60k annotated objects. The protocol is obstacle-centric: F1 over the whole image and within the danger zone. In the evaluation code, matching uses a minimum box overlap of 15% and a minimum area of 25 px. MODD2 [27] is an earlier USV dataset from the same group. Its taxonomy (boat/obstacle, from a USV viewpoint) differs from SeaShips, so use it only for class-agnostic, qualitative generalisation, as the brief says.

**MaCVi workshop results.**
- **2023 (MODS detection).** DetectoRS won with F1_avg 0.546. Danger-zone F1 was about 0.97 for everyone, while class-aware F1 was only 0.22–0.27. Distant buoys were not detected by anyone [19].
- **2024 (LaRS detection, IoU ≥ 0.3).** Plain YOLOv8x with broad pre-training won (F1 51.5), ahead of Co-DETR (43.6) and YOLOv8+CBAM+SAHI (39.8). Multi-scale test-time augmentation *hurt* Co-DETR [12]. Lesson: data and pre-training matter more than architecture tweaks.
- **2025–2026.** The tracks shifted to segmentation, thermal, multimodal, and chart association. Tiny and ambiguous objects remain open problems [28][29].

## 6. Video: tracking and temporal consistency

ByteTrack [30], BoT-SORT [31], and OC-SORT [32] are all MIT-licensed and detector-agnostic.
- **MaCVi 2024 USV tracking (BoaTrack).** The winner used YOLOv8x with BoT-SORT and no re-identification (HOTA 0.215). The low scores were attributed to domain gap and crowded harbours [12].
- **SeaDronesSee-MOT.** Top entries used ByteTrack-style two-stage association with camera-motion compensation [12].
- **Airborne maritime sequences.** BoT-SORT gave 12 ID switches versus 63 for ByteTrack [33] **[snippet only]**.
- **Low-confidence detections.** ByteTrack's association of low-score boxes is useful for faint distant boats. Requiring a detection to persist for N frames is a simple way to cut transient glitter false positives, which echoes the WaSR-T result [20].

## 7. Recommended approach for this assignment

**Primary plan: high-resolution YOLO with a P2 head (Ultralytics, already in `pyproject.toml`).**
1. **Split.** Make a leakage-aware split. If the interviewer's split is not provided, group frames by pHash plus filename-adjacency clusters, using roughly 70/15/15. Report a random split *only* as a contrast, to show inflation.
2. **Baselines.** Train YOLO11s or YOLO26s at 640 px and at 1280 px. Then try `yolov8s-p2` or `yolo26s-p2` at 1280 px. Ablate one factor at a time: resolution, then P2, then augmentation, then SAHI.
3. **Augmentation.** Apply the maritime set from Section 4 and justify each item against a specific failure mode.
4. **Evaluation.** Use pycocotools, with size bins defined in *original* pixels (for example <16², 16²–32², 32²–96², >96²). Report P/R/F1 at a chosen operating point, plus a PR curve. Keep FP/FN galleries tagged by cause (glint, wake, shore, occlusion, tiny).
5. **Inference.** Use SAHI only as an optional far-field mode, for example on the horizon band.
6. **Runtime.** Measure on the RTX 3060 6 GB with FP16 and a TensorRT export. Report latency at 640, 960, and 1280 px.
7. **Video.** Add ByteTrack or BoT-SORT (built in), with N-frame confirmation to suppress transient false positives.

**Alternative plan: Apache-2.0 real-time DETR.** Use D-FINE-S or DEIM-D-FINE-S, or RF-DETR-S/M, trained on the 4090 at the highest resolution memory allows. WUTDet [14] gives the motivation: about +20 AP_small over same-size YOLOs on shore-based small ships. The costs are slower inference (about 2× slower than YOLO-S) and a more complex training setup. This also gives a commercially clean licence. In either plan, MODS/MODD2 is used only as a class-agnostic "vessel" check of how well the model transfers.

## References

1. Shao et al., "SeaShips," IEEE TMM 20(10), 2018. https://doi.org/10.1109/TMM.2018.2865686 (PDF: https://sites.ucmerced.edu/files/wdu/files/seaship.pdf)
2. SeaShips repo / SeaShips(7000) download. https://github.com/jiaming-wang/SeaShips
3. Li et al., "Spotlight on Small-scale Ship Detection (S3Det)," ACCV 2024. https://openaccess.thecvf.com/content/ACCV2024/html/Li_Spotlight_on_Small-scale_Ship_Detection_Empowering_YOLO_with_Advanced_Techniques_ACCV_2024_paper.html
4. Jiang, Cai, Wang, "YOLOSeaShip," Eur. J. Remote Sensing 57(1), 2024. https://doi.org/10.1080/22797254.2024.2307613
5. "Research on Ship Target Detection in Complex Sea Surface Scenarios Based on Improved YOLOv7," Applied Sciences 16(4):1769, 2026. https://www.mdpi.com/2076-3417/16/4/1769
6. "KAN-YOLO," Multimedia Systems, 2025. https://link.springer.com/article/10.1007/s00530-025-02209-2
7. "UniqueShip: Mitigating Data Leakage in Acoustic Ship Classification Benchmarks," 2026. https://arxiv.org/pdf/2609.13659
8. YOLOv8 + P2 + MobileViT/GSConv on SeaShips, Electronics 12(22):4666, 2023. https://mdpi.com/2079-9292/12/22/4666/htm
9. "LiM-YOLO: Pyramid Level Shift for Ship Detection," 2025. https://arxiv.org/pdf/2512.09700
10. Akyon et al., "Slicing Aided Hyper Inference and Fine-tuning," ICIP 2022. https://arxiv.org/abs/2202.06934 ; https://github.com/obss/sahi
11. Xu et al., "Detecting tiny objects in aerial images: NWD and a new benchmark," ISPRS JPRS 190, 2022. https://arxiv.org/abs/2206.13996
12. Kiefer et al., "2nd Workshop on Maritime Computer Vision (MaCVi) 2024," WACVW 2024. https://arxiv.org/abs/2311.14762
13. Yoon, Jalal, Cho, "MODAN," JMSE 11(10):1890, 2023. https://doi.org/10.3390/jmse11101890
14. Liang et al., "WUTDet: A 100K-Scale Ship Detection Dataset," 2026. https://arxiv.org/abs/2604.07759
15. Robinson et al., "RF-DETR," 2025. https://arxiv.org/abs/2511.09554 ; https://github.com/roboflow/rf-detr
16. Ultralytics P2/P6 discussion. https://github.com/orgs/ultralytics/discussions/8227 ; configs: https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models
17. "YOLO26: Key Architectural Enhancements," 2025. https://arxiv.org/abs/2509.25164
18. Yalçın & Ekenel, "Impact of Surface Reflections in Maritime Obstacle Detection," BMVC-W 2024. https://arxiv.org/abs/2410.08713
19. Kiefer et al., "1st MaCVi 2023: Challenge Results," WACVW 2023. https://arxiv.org/abs/2211.13508
20. Žust & Kristan, "Temporal Context for Robust Maritime Obstacle Detection (WaSR-T)," IROS 2022. https://arxiv.org/abs/2203.05352
21. "Hull First, Wake Second (HullWake)," 2026 preprint. https://arxiv.org/abs/2608.26665
22. Kisantal et al., "Augmentation for small object detection," 2019. https://arxiv.org/abs/1902.07296
23. Ghiasi et al., "Simple Copy-Paste," CVPR 2021. https://arxiv.org/abs/2012.07177
24. "Optimizing Data Augmentation for Real-Time Small UAV Detection," 2026. https://arxiv.org/pdf/2604.19999
25. Liao et al., "Effective Ship Detection" (fog simulation). https://ira.lib.polyu.edu.hk/bitstream/10397/114879/1/Liao_Effective_Ship_Detection.pdf
26. Bovcon et al., "MODS," IEEE T-ITS 2021. https://arxiv.org/abs/2105.02359 ; https://github.com/bborja/mods_evaluation
27. MODD / MODD2 resources. https://github.com/bborja/modd ; https://github.com/rokm/macvi-usv-odce-toolkit
28. Kiefer et al., "3rd MaCVi 2025: Challenge Results," WACVW 2025. https://arxiv.org/abs/2501.10343
29. "4th Workshop on Maritime Computer Vision (MaCVi): Challenge Overview," CVPRW 2026. https://arxiv.org/abs/2604.13244
30. Zhang et al., "ByteTrack," ECCV 2022. https://arxiv.org/abs/2110.06864
31. Aharon et al., "BoT-SORT," 2022. https://arxiv.org/abs/2206.14651
32. Cao et al., "Observation-Centric SORT," CVPR 2023. https://arxiv.org/abs/2203.14360
33. "Multi-Modal GNN-Inspired Vessel Identification and Tracking for UAV Maritime Surveillance," 2026. https://arxiv.org/pdf/2610.13220
34. Also relevant: Peng et al., "D-FINE," ICLR 2025, https://arxiv.org/abs/2410.13842 ; Huang et al., "DEIM," CVPR 2025, https://arxiv.org/abs/2412.04234 ; Lv et al., "RT-DETRv2," 2024, https://arxiv.org/abs/2407.17140 ; Zhao et al., "RT-DETR," CVPR 2024, https://arxiv.org/abs/2304.08069 ; YOLOv12, https://arxiv.org/abs/2502.12524
