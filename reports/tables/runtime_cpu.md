# Runtime report (`scripts/benchmark.py`)

CPU · torch 2.15.0+cu132 · ultralytics 8.4.227 · CPU AMD EPYC 7B12 64-Core Processor. Batch 1, 10 seaships frames decoded in memory, 20 timed calls after 3 warm-up. End-to-end = letterbox + inference + post-processing (YOLO26 is NMS-free), CUDA-synchronised; the split is Ultralytics' own.

| model | input | precision | device | params (M) | GFLOPs | mean ms | p50 | p90 | p99 | FPS | pre / infer / post ms | peak GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p00 | 640 | fp32 | cpu | 9.7 | 27.2 | 65.7 | 65.3 | 67.6 | 70.1 | 15 | 1.5 / 62.8 / 0.7 | – |
| p00 | 1280 | fp32 | cpu | 9.7 | 111.6 | 198.4 | 197.4 | 203.9 | 204.8 | 5 | 4.4 / 172.1 / 0.8 | – |
