# Operating points on val (`scripts/operating_points.py`)

`runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49`, SeaShips val + SDS val (vessels), 2769 images, IoU 0.5. Thresholds chosen on this combined val. FP/img x 25 = false alarms per second on a 25 fps stream before any tracking.

| rule | thr | P | R | F1 | FP | FN | FP/img | SeaShips P / R | SDS P / R | SDS FP/img | SDS tiny / small R (1280) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| max F1 (reported) | 0.271 | 0.942 | 0.941 | 0.942 | 265 | 271 | 0.096 | 0.939 / 0.953 | 0.944 / 0.936 | 0.104 | 0.839 / 0.939 |
| precision >= 0.97 | 0.659 | 0.970 | 0.856 | 0.910 | 121 | 664 | 0.044 | 0.975 / 0.891 | 0.968 / 0.841 | 0.052 | 0.461 / 0.867 |
| recall >= 0.95 | 0.111 | 0.927 | 0.950 | 0.938 | 347 | 230 | 0.125 | 0.914 / 0.962 | 0.933 / 0.945 | 0.128 | 0.873 / 0.944 |
| recall >= 0.96 | 0.007 | 0.689 | 0.960 | 0.803 | 1994 | 184 | 0.720 | 0.786 / 0.974 | 0.653 / 0.954 | 0.950 | 0.904 / 0.948 |
| fixed 0.10 | 0.100 | 0.925 | 0.950 | 0.937 | 356 | 229 | 0.129 | 0.912 / 0.962 | 0.931 / 0.945 | 0.132 | 0.873 / 0.944 |
| fixed 0.50 | 0.500 | 0.955 | 0.920 | 0.937 | 198 | 371 | 0.072 | 0.960 / 0.930 | 0.953 / 0.915 | 0.084 | 0.740 / 0.932 |
