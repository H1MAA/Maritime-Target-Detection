"""TensorRT engine of the RF-DETR model (d01) with RF-DETR's own exporter: ONNX, then a TensorRT
engine at the 1280 training resolution, batch 1 (FP16 by default). Needs TensorRT in an overlay env:

    env -u UV_NO_CACHE UV_LINK_MODE=symlink UV_CACHE_DIR=/workspace/.uvcache_trt uv run --extra detr --inexact \\
      --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \\
      --with tensorrt-cu13==10.16.1.11 --with onnx --with polygraphy --with onnxconverter-common \\
      python scripts/export_rfdetr_trt.py
Writes runs/d01_rfdetr_small_mix_v00/export/rfdetr_s_fp16.engine (+ the intermediate ONNX).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.utils.config import REPO_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", default="runs/d01_rfdetr_small_mix_v00/last_ema.pth")
    ap.add_argument("--out-dir", default="runs/d01_rfdetr_small_mix_v00/export")
    ap.add_argument("--fp32", action="store_true", help="FP32 engine instead of FP16")
    args = ap.parse_args()
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(str(REPO_ROOT / args.weights), trust_checkpoint=True)
    name = "rfdetr_s_fp32" if args.fp32 else "rfdetr_s_fp16"
    path = model.export(output_dir=str(REPO_ROOT / args.out_dir), format="tensorrt", fp16=not args.fp32,
                        batch_size=1, output_name=name)
    print("engine:", path)


if __name__ == "__main__":
    main()
