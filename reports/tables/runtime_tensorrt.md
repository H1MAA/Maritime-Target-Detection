# Runtime report (`scripts/benchmark.py`)

NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · ultralytics 8.4.227 · CPU AMD EPYC 7B12 64-Core Processor. Batch 1, 50 seaships frames decoded in memory, 300 timed calls after 30 warm-up. End-to-end = letterbox + inference + post-processing (YOLO26 is NMS-free), CUDA-synchronised; the split is Ultralytics' own.

| model | input | precision | device | params (M) | GFLOPs | mean ms | p50 | p90 | p99 | FPS | pre / infer / post ms | peak GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p00_trt_fp32 | 640 | TensorRT fp32 | 0 | – | – | 6.6 | 6.6 | 6.7 | 7.0 | 151 | 1.3 / 4.3 / 0.8 | 17 |
| p00_trt_fp32 | 1280 | TensorRT fp32 | 0 | – | – | 13.5 | 13.5 | 13.6 | 14.3 | 74 | 3.2 / 9.1 / 0.9 | 35 |
| p00_trt_fp16 | 640 | TensorRT fp16 | 0 | – | – | 4.7 | 4.7 | 4.7 | 4.8 | 214 | 1.3 / 2.4 / 0.8 | 17 |
| p00_trt_fp16 | 1280 | TensorRT fp16 | 0 | – | – | 8.9 | 8.9 | 9.0 | 9.1 | 112 | 3.2 / 4.4 / 1.0 | 35 |
| p00_trt_int8 | 640 | TensorRT int8 | 0 | – | – | 4.3 | 4.3 | 4.3 | 4.4 | 235 | 1.3 / 2.0 / 0.8 | 17 |
| p00_trt_int8 | 1280 | TensorRT int8 | 0 | – | – | 7.4 | 7.4 | 7.4 | 7.7 | 135 | 3.2 / 3.0 / 0.9 | 35 |
