"""Export a trained YOLO checkpoint to TensorRT engines (R9): batch 1, dynamic shapes up to imgsz,
one engine per precision, written to runs/<run>/export/<name>_<precision>.engine.

Needs TensorRT in an overlay env (the training venv stays unchanged). TensorRT 11 drops the
FP16/INT8 builder flags and Ultralytics then needs NVIDIA ModelOpt, so 10.x is used:

    env -u UV_NO_CACHE UV_LINK_MODE=symlink UV_CACHE_DIR=/workspace/.uvcache_trt \\
      uv run --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \\
      --with tensorrt-cu13==10.16.1.11 --with onnx --with onnxslim \\
      python scripts/export_engines.py --weights runs/p00_.../weights/epoch49.pt --name p00_ep50 \\
      --precision fp32 fp16 int8 --data data/processed/mix/v00/dataset.yaml
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.infer.export import engine_kwargs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--precision", nargs="+", default=["fp16"], choices=["fp32", "fp16", "int8"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--data", help="calibration dataset yaml for int8 (its val images)")
    ap.add_argument("--fraction", type=float, default=0.25, help="share of the dataset used to calibrate")
    args = ap.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLO

    out = Path(args.weights).resolve().parent.parent / "export"
    out.mkdir(exist_ok=True)
    for p in args.precision:
        src = out / f"{args.name}_{p}.pt"           # the engine is written next to its .pt
        shutil.copy(args.weights, src)
        f = YOLO(str(src)).export(**engine_kwargs(p, args.imgsz, args.data, args.fraction))
        src.unlink()
        Path(src.with_suffix(".onnx")).unlink(missing_ok=True)
        print(p, "->", f, flush=True)


if __name__ == "__main__":
    main()
