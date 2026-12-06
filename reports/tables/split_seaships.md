# Split report — seaships

**Method.** Each frame's burnt-in overlay (camera name + timestamp) is read with OCR (`scripts/ocr_osd.py`); camera and date are smoothed by a ±3-frame majority vote. A *recording group* joins frames of the same camera taken within 300 s of each other (chained). *Continuity links* join frames ≤ 3 ids apart whose ship box carries over (same class, IoU ≥ 0.3) or whose background pHash differs by ≤ 10 bits. A link between two timed frames merges their recordings only if their times agree (≤ 300 s; this repairs misread camera names); frames without a confirmed time join the one recording they share the most links with. Links never override the clock: a fixed camera's background looks alike on every day. Whole groups are assigned to splits by a 5000-trial search + local refinement for split size and per-class instance balance (seed 0).

Timestamp readable for **98.3%** of images; per-image metadata in `data/splits/seaships/osd_metadata.csv`.

## Sizes

|       |   images |
|:------|---------:|
| train |     4825 |
| val   |     1061 |
| test  |     1114 |

Recording groups: 259 (median 16 images, p90 56, max 266).

**Leakage checks.** Smallest time gap between two frames of the same camera in different splits: **305 s** (> 300 s by construction). Continuity links crossing splits whose timestamps are ≤ 300 s apart (any camera reading): **0**. The other 729 crossing links (of 16,191) join frames the clock puts on different passages, or frames without a time.

## Images per camera

| camera   |   train |   val |   test |   all |
|:---------|--------:|------:|-------:|------:|
| 001      |       1 |     0 |      1 |     2 |
| 002      |     894 |    86 |     29 |  1009 |
| 005      |     561 |   222 |    256 |  1039 |
| 006      |       0 |    37 |      0 |    37 |
| 007      |       0 |    11 |      0 |    11 |
| 009      |      35 |     3 |      0 |    38 |
| 010      |     132 |     9 |      0 |   141 |
| 011      |     663 |   204 |     99 |   966 |
| 018      |       5 |     0 |      0 |     5 |
| 021      |       9 |     2 |      5 |    16 |
| 101      |      19 |    12 |      1 |    32 |
| 104      |      45 |    26 |     32 |   103 |
| 194      |       1 |     0 |      0 |     1 |
| 211      |    2334 |   426 |    685 |  3445 |
| 214      |      15 |     5 |      0 |    20 |
| 902      |       1 |     0 |      0 |     1 |
| unread   |     110 |    18 |      6 |   134 |

## Class share of instances

| cls                | train   | val   | test   | all   |
|:-------------------|:--------|:------|:-------|:------|
| bulk cargo carrier | 21.2%   | 21.2% | 21.2%  | 21.2% |
| container ship     | 9.7%    | 10.1% | 9.6%   | 9.8%  |
| fishing boat       | 23.8%   | 23.7% | 23.8%  | 23.8% |
| general cargo ship | 16.4%   | 16.1% | 16.3%  | 16.3% |
| ore carrier        | 23.8%   | 23.8% | 23.9%  | 23.8% |
| passenger ship     | 5.1%    | 5.0%  | 5.2%   | 5.1%  |

## Residual similarity: test image → nearest train/val image (pHash)

| split                |   test images | identical hash (0 bits)   | ≤2 bits   | ≤4 bits   |
|:---------------------|--------------:|:--------------------------|:----------|:----------|
| provided (ImageSets) |         3,500 | 13.6%                     | 49.7%     | 77.2%     |
| this split           |         1,114 | 5.5%                      | 36.1%     | 63.5%     |

pHash mostly encodes the fixed camera background, so low distances remain between different passages filmed by the same camera; see `reports/samples/split_seaships_closest_pairs.jpg` (closest pairs, test left).

