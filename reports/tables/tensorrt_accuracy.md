# TensorRT engines: accuracy on val (`scripts/engine_accuracy.py`)

SeaShips val + SDS val (vessels) at the PyTorch model's combined-val threshold 0.271.

| model | seaships/AP | seaships/AP50 | seaships/P | seaships/R | seaships/F1 | sds/AP | sds/AP50 | sds/P | sds/R | sds/F1 | sds/R_tiny_in | sds/R_small_in |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch fp16 (reference) | 0.679 | 0.962 | 0.939 | 0.953 | 0.946 | 0.592 | 0.937 | 0.944 | 0.936 | 0.940 | 0.839 | 0.939 |
| trt_fp32 | 0.680 | 0.962 | 0.939 | 0.953 | 0.946 | 0.594 | 0.937 | 0.945 | 0.936 | 0.940 | 0.837 | 0.939 |
| trt_fp16 | 0.679 | 0.962 | 0.939 | 0.953 | 0.946 | 0.594 | 0.938 | 0.945 | 0.936 | 0.941 | 0.837 | 0.940 |
| trt_int8 | 0.657 | 0.953 | 0.927 | 0.956 | 0.941 | 0.584 | 0.936 | 0.935 | 0.941 | 0.938 | 0.859 | 0.939 |
