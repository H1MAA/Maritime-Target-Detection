# Held-out test (`scripts/score_test.py`)

p00_yolo26s_p2_mix_v00 `epoch49.pt` at the combined-val threshold 0.271 (not selected on test). Vessels only, class-agnostic, IoU 0.5 for P/R/F1. Size bins: native-pixel sqrt(area) (tiny < 16, small 16-32, medium 32-96, large > 96); SDS also at the 1280 input.

| model | test set | images | vessels | AP | AP50 | AP75 | P | R | F1 | TP | FP | FN | AP tiny / small / medium / large | R tiny / small / medium / large |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p00 | seaships | 1114 | 1393 | 0.701 | 0.951 | 0.788 | 0.919 | 0.951 | 0.935 | 1325 | 117 | 68 | – / – / 0.652 / 0.705 | – (n=0) / – (n=0) / 0.969 (n=64) / 0.950 (n=1329) |
| p00 | sds | 1616 | 2998 | 0.548 | 0.869 | 0.595 | 0.946 | 0.808 | 0.872 | 2423 | 139 | 575 | 0.263 / 0.352 / 0.479 / 0.665 | 1.000 (n=2) / 0.439 (n=533) / 0.804 (n=1093) / 0.955 (n=1370) |
| e00 (R2, thr 0.335) | seaships | 1114 | 1393 | 0.696 | 0.960 | 0.772 | 0.940 | 0.953 | 0.946 | 1327 | 85 | 66 | – / – / 0.618 / 0.701 | – (n=0) / – (n=0) / 0.969 (n=64) / 0.952 (n=1329) |

SDS test recall by size at the 1280 input (tiny / small / medium / large): 0.598 (n=1018) / 0.809 (n=544) / 0.953 (n=1331) / 1.000 (n=105).
