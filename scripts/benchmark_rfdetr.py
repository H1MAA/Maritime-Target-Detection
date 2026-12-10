"""Runtime of the RF-DETR model (d01) on this machine, the counterpart of `scripts/benchmark.py`.

Batch 1, SeaShips val frames decoded into memory (RGB numpy, no disk reads), conf 0.001 like scoring.
End-to-end ms per frame = resize + normalise + forward + post-processing, CUDA-synchronised wall time.
Variants:
- eager fp32: `RFDETR.from_checkpoint(...).predict` (the path `scripts/watch_epochs.py` scored with);
- predictor fp32 / fp16: `model.inference(compile=False, dtype=...)` (RF-DETR's optimised snapshot);
- predictor fp16 cudagraph: `model.inference(compile=True, dtype=float16)` (fixed batch 1 and shape).
For each optimised variant, detections above the val threshold are matched to the eager fp32 ones
(IoU >= 0.5) so a precision loss shows up. Run on an idle GPU.

    uv run --extra detr python scripts/benchmark_rfdetr.py
Writes reports/tables/runtime_rfdetr.md and .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.bench.latency import latency_stats, time_fn
from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def agreement(ref: list[np.ndarray], other: list[np.ndarray]) -> dict:
    """Share of reference boxes with an IoU >= 0.5 partner in `other`, and the box-count difference."""
    hit = sum(int((iou_matrix(r, o).max(1) >= 0.5).sum()) if len(r) and len(o) else 0
              for r, o in zip(ref, other))
    n_ref, n_oth = sum(len(r) for r in ref), sum(len(o) for o in other)
    return {"ref_boxes": n_ref, "boxes": n_oth, "matched": hit / max(n_ref, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", default="runs/d01_rfdetr_small_mix_v00/last_ema.pth")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--engine", help="exported TensorRT engine (scripts/export_rfdetr_trt.py): timed against eager fp32 only")
    ap.add_argument("--threads", type=int, default=8,
                    help="torch CPU threads; the default 64 on this 128-core host makes pre/post-processing bimodal")
    ap.add_argument("--out", default="reports/tables/runtime_rfdetr")
    args = ap.parse_args()

    import torch
    import rfdetr

    torch.set_num_threads(args.threads)
    from rfdetr import RFDETR

    metrics = json.loads((REPO_ROOT / "runs/d01_rfdetr_small_mix_v00/eval/mix_final_last_ema/metrics.json")
                         .read_text())
    thr = metrics["threshold"]
    gt, img_dir = load_part("seaships", mods_every=1, limit=args.frames)
    frames = [cv2.cvtColor(cv2.imread(str(img_dir / im["file_name"])), cv2.COLOR_BGR2RGB)
              for im in gt["images"]]

    model = RFDETR.from_checkpoint(str(REPO_ROOT / args.weights), trust_checkpoint=True)
    params = sum(p.numel() for p in model.model.model.parameters()) / 1e6
    variants = [("eager fp32", lambda: model)]
    if args.engine:                       # the eager model stays first: it is the box reference
        from rfdetr import RFDETRInference

        variants.append((f"TensorRT FP16 ({Path(args.engine).name})",
                         lambda: RFDETRInference(str(REPO_ROOT / args.engine), device="cuda:0")))
    variants += [] if args.engine else [(f"predictor {n}", (lambda kw=kw: model.inference(**kw))) for n, kw in [
        ("fp32", {"compile": False, "dtype": torch.float32}),
        ("fp16", {"compile": False, "dtype": torch.float16}),
        ("fp16 cudagraph", {"compile": True, "batch_size": 1, "dtype": torch.float16})]]

    rows, ref = [], None
    for name, make in variants:
        try:
            runner = make()
        except Exception as e:                                   # one failing backend must not stop the rest
            print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
            rows.append({"variant": name, "error": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        kw = {"threshold": 0.001, "include_source_image": False}
        boxes = []
        for f in frames:                                         # accuracy pass (also warms up)
            d = runner.predict(f, **kw)
            d = d[0] if isinstance(d, list) else d
            boxes.append(np.asarray(d.xyxy)[np.asarray(d.confidence) >= thr])
        torch.cuda.reset_peak_memory_stats()
        i = {"k": 0}

        def call():
            runner.predict(frames[i["k"] % len(frames)], **kw)
            i["k"] += 1

        times = time_fn(call, args.warmup, args.iters, sync=torch.cuda.synchronize)
        row = {"variant": name, **latency_stats(times), "peak_mem_MB": torch.cuda.max_memory_allocated() / 2**20}
        if ref is None:
            ref = boxes
        row.update(agreement(ref, boxes))
        rows.append(row)
        print(f"{name}: {row['mean_ms']:.1f} ms, {row['fps']:.0f} FPS, matched {row['matched']:.3f}", flush=True)
        if runner is not model:
            del runner
            torch.cuda.empty_cache()

    env = {"device_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "rfdetr": rfdetr.__version__ if hasattr(rfdetr, "__version__") else "?"}
    res = {"env": env, "weights": args.weights, "params_M": params, "resolution": 1280, "threshold": thr,
           "n_frames": len(frames), "warmup": args.warmup, "iters": args.iters, "rows": rows}
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = ["# RF-DETR runtime (`scripts/benchmark_rfdetr.py`)", "",
         (f"d01 RF-DETR-S `{Path(args.weights).name}`, {params:.1f} M parameters, 1280 input. "
          f"{env['device_name']} · torch {env['torch']} · rfdetr {env['rfdetr']} · {args.threads} CPU threads. Batch 1, {len(frames)} SeaShips val "
          f"frames decoded in memory, {args.iters} timed calls after {args.warmup} warm-up; end-to-end = resize + "
          "forward + post-processing, CUDA-synchronised. 'Boxes kept' compares detections above the val threshold "
          f"{thr:.3f} with the eager fp32 path (the one scored), IoU >= 0.5."), "",
         "| variant | mean ms | p50 | p90 | p99 | FPS | peak GPU MB | boxes (eager fp32) | eager boxes kept |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            L.append(f"| {r['variant']} | failed: {r['error']} |  |  |  |  |  |  |  |")
            continue
        L.append(f"| {r['variant']} | {r['mean_ms']:.1f} | {r['p50_ms']:.1f} | {r['p90_ms']:.1f} | {r['p99_ms']:.1f}"
                 f" | {r['fps']:.0f} | {r['peak_mem_MB']:.0f} | {r['boxes']} ({r['ref_boxes']}) | {r['matched']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
