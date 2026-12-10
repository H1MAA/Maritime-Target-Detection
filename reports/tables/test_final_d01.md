# Held-out test (`scripts/score_test.py`)

d01_rfdetr_small_mix_v00 `last_ema.pth` at the combined-val threshold 0.353 (not selected on test). Vessels only, class-agnostic, IoU 0.5 for P/R/F1. Size bins: native-pixel sqrt(area) (tiny < 16, small 16-32, medium 32-96, large > 96); SDS also at the 1280 input.

| model | test set | images | vessels | AP | AP50 | AP75 | P | R | F1 | TP | FP | FN | AP tiny / small / medium / large | R tiny / small / medium / large |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d01 | seaships | 1114 | 1393 | 0.765 | 0.978 | 0.876 | 0.934 | 0.971 | 0.952 | 1353 | 96 | 40 | – / – / 0.691 / 0.769 | – (n=0) / – (n=0) / 0.984 (n=64) / 0.971 (n=1329) |
| d01 | sds | 1616 | 2998 | 0.616 | 0.929 | 0.668 | 0.959 | 0.893 | 0.925 | 2676 | 115 | 322 | 0.080 / 0.468 / 0.546 / 0.719 | 1.000 (n=2) / 0.831 (n=533) / 0.823 (n=1093) / 0.972 (n=1370) |
| e00 (R2, thr 0.335) | seaships | 1114 | 1393 | 0.696 | 0.960 | 0.772 | 0.940 | 0.953 | 0.946 | 1327 | 85 | 66 | – / – / 0.618 / 0.701 | – (n=0) / – (n=0) / 0.969 (n=64) / 0.952 (n=1329) |

SDS test recall by size at the 1280 input (tiny / small / medium / large): 0.812 (n=1018) / 0.833 (n=544) / 0.970 (n=1331) / 1.000 (n=105).
