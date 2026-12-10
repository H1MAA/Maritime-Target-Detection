# Error analysis (test, `scripts/analyze_errors.py`)

`runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49` at threshold 0.271 (selected on val), IoU 0.5. Sheets: `reports/figures/errors/<part>_test_{fp,fn}.jpg` (random 30, seed 0).

## seaships

1114 images · TP 1325 · FP 117 (0.11 per image) · FN 68

**False positives by cause:** localisation 66 (56%), background 51 (44%)

**Missed vessels by size (native) and kind:**

| size | missed | below threshold | never proposed | median best score (below thr) |
|---|---|---|---|---|
| medium | 2 | 1 | 1 | 0.27 |
| large | 66 | 24 | 42 | 0.01 |

## sds

1616 images · TP 2423 · FP 139 (0.09 per image) · FN 575

**False positives by cause:** localisation 53 (38%), swimmer 48 (35%), background 28 (20%), buoy 10 (7%)

**Missed vessels by size (1280 input) and kind:**

| size | missed | below threshold | never proposed | median best score (below thr) |
|---|---|---|---|---|
| tiny | 409 | 232 | 177 | 0.04 |
| small | 104 | 21 | 83 | 0.05 |
| medium | 62 | 26 | 36 | 0.11 |

