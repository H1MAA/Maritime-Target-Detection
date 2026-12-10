# RF-DETR runtime (`scripts/benchmark_rfdetr.py`)

d01 RF-DETR-S `last_ema.pth`, 33.9 M parameters, 1280 input. NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · rfdetr ?. Batch 1, 50 SeaShips val frames decoded in memory, 300 timed calls after 30 warm-up; end-to-end = resize + forward + post-processing, CUDA-synchronised. 'Boxes kept' compares detections above the val threshold 0.353 with the eager fp32 path (the one scored), IoU >= 0.5.

| variant | mean ms | p50 | p90 | p99 | FPS | peak GPU MB | boxes (eager fp32) | eager boxes kept |
|---|---|---|---|---|---|---|---|---|
| eager fp32 | 81.3 | 81.2 | 81.7 | 82.6 | 12 | 384 | 52 (52) | 1.000 |
| predictor fp32 | 80.1 | 80.0 | 80.5 | 83.5 | 12 | 514 | 52 (52) | 1.000 |
| predictor fp16 | 49.7 | 33.5 | 79.4 | 86.3 | 20 | 474 | 52 (52) | 1.000 |
| predictor fp16 cudagraph | 35.3 | 17.5 | 65.7 | 82.7 | 28 | 286 | 52 (52) | 1.000 |
