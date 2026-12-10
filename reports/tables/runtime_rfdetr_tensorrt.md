# RF-DETR runtime (`scripts/benchmark_rfdetr.py`)

d01 RF-DETR-S `last_ema.pth`, 33.9 M parameters, 1280 input. NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · rfdetr ? · 8 CPU threads. Batch 1, 200 SeaShips val frames decoded in memory, 300 timed calls after 30 warm-up; end-to-end = resize + forward + post-processing, CUDA-synchronised. 'Boxes kept' compares detections above the val threshold 0.353 with the eager fp32 path (the one scored), IoU >= 0.5.

| variant | mean ms | p50 | p90 | p99 | FPS | peak GPU MB | boxes (eager fp32) | eager boxes kept |
|---|---|---|---|---|---|---|---|---|
| eager fp32 | 81.3 | 81.2 | 81.9 | 82.8 | 12 | 384 | 263 (263) | 1.000 |
| TensorRT FP16 (rfdetr_s_fp16.trt) | 14.0 | 13.9 | 14.0 | 14.9 | 72 | 198 | 263 (263) | 1.000 |
