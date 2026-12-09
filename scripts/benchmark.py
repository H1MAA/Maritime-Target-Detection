"""Runtime report (deliverable 7): latency and FPS of the trained detectors on this machine.

Batch 1, images decoded into memory first (no disk reads), Ultralytics predict at conf 0.001
(the scoring setting, so post-processing sees the most boxes). For each model x input size x precision:
- end-to-end ms per frame (letterbox + inference + post-processing, CUDA-synchronised wall time);
- Ultralytics' own preprocess / inference / postprocess split (its Profile syncs CUDA);
- peak GPU memory, parameters and GFLOPs.
Frames are SeaShips val (1920x1080 coastal camera) by default; --source mods uses MODS (1278x958).
Run it on an idle GPU.

    uv run python scripts/benchmark.py
    uv run python scripts/benchmark.py --models p00=runs/p00_.../weights/epoch49.pt --imgsz 1280 --device cpu --iters 20
Writes reports/tables/runtime.md and .json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.bench.latency import latency_stats, time_fn
from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT
from mtd.utils.env import env_info

MODELS = {"e00": "runs/e00_yolo26s_1280/weights/best.pt",
          "v00": "runs/v00_yolo26s_mix_view_full/weights/epoch14.pt",
          "p00": "runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt"}


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []:
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def bench_one(weights: Path, frames: list[np.ndarray], imgsz: int, precision: int, device: str,
              warmup: int, iters: int) -> dict:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    cuda = device != "cpu"
    from ultralytics.utils.torch_utils import get_flops

    engine = Path(weights).suffix != ".pt"             # exported (TensorRT): precision is baked in
    params = None if engine else sum(x.numel() for x in model.model.parameters())
    gflops = None if engine else get_flops(model.model, imgsz=imgsz)
    kw = {"imgsz": imgsz, "conf": 0.001, "max_det": 300, "verbose": False, "device": device,
          **({} if engine else {"quantize": precision if cuda else 32})}
    model.predict(frames[0], **kw)                         # build the predictor
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    i = {"k": 0}
    split = {"preprocess": [], "inference": [], "postprocess": []}

    def call():
        r = model.predict(frames[i["k"] % len(frames)], **kw)[0]
        i["k"] += 1
        if i["k"] > warmup:
            for k, v in split.items():
                v.append(r.speed[k])

    times = time_fn(call, warmup, iters, sync=torch.cuda.synchronize if cuda else None)
    prec = Path(weights).stem.rsplit("_", 1)[-1] if engine else f"fp{precision}" if cuda else "fp32"
    row = {"imgsz": imgsz, "precision": ("TensorRT " if engine else "") + prec, "device": device,
           "params_M": None if params is None else params / 1e6, "gflops": gflops, **latency_stats(times),
           **{f"{k}_ms": float(np.mean(v)) for k, v in split.items()}}
    if cuda:
        row["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
    return row


def fmt(x) -> str:
    return "–" if x is None else f"{x:.1f}"


def to_markdown(res: dict) -> str:
    e = res["env"]
    L = ["# Runtime report (`scripts/benchmark.py`)", "",
         (f"{e['device_name']} · torch {e['torch']} · ultralytics {e['ultralytics']} · CPU {e['cpu']}. "
          f"Batch 1, {res['n_frames']} {res['source']} frames decoded in memory, {res['iters']} timed "
          f"calls after {res['warmup']} warm-up. End-to-end = letterbox + inference + "
          "post-processing (YOLO26 is NMS-free), CUDA-synchronised; the split is Ultralytics' own."),
         "", ("| model | input | precision | device | params (M) | GFLOPs | mean ms | p50 | p90 | p99 | "
              "FPS | pre / infer / post ms | peak GPU MB |"), "|---" * 13 + "|"]
    for r in res["rows"]:
        mem = f"{r['peak_mem_MB']:.0f}" if "peak_mem_MB" in r else "–"
        L.append(f"| {r['model']} | {r['imgsz']} | {r['precision']} | {r['device']} | {fmt(r['params_M'])} | "
                 f"{fmt(r['gflops'])} | {r['mean_ms']:.1f} | {r['p50_ms']:.1f} | {r['p90_ms']:.1f} | "
                 f"{r['p99_ms']:.1f} | {r['fps']:.0f} | {r['preprocess_ms']:.1f} / {r['inference_ms']:.1f}"
                 f" / {r['postprocess_ms']:.1f} | {mem} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[f"{k}={v}" for k, v in MODELS.items()])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640, 1280])
    ap.add_argument("--precision", nargs="+", type=int, default=[16, 32], choices=[16, 32])
    ap.add_argument("--device", default="0")
    ap.add_argument("--source", default="seaships", choices=["seaships", "mods"])
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="reports/tables/runtime")
    args = ap.parse_args()

    gt, img_dir = load_part(args.source, mods_every=1, limit=args.frames)
    frames = [cv2.imread(str(img_dir / im["file_name"])) for im in gt["images"]]
    import torch
    import ultralytics

    env = {"device_name": torch.cuda.get_device_name(0) if args.device != "cpu" else "CPU",
           "torch": torch.__version__, "ultralytics": ultralytics.__version__,
           "cpu": cpu_name(), "git": env_info()["git_commit"]}
    precisions = args.precision if args.device != "cpu" else [32]
    rows = []
    for spec in args.models:
        name, w = spec.split("=", 1)
        for imgsz in args.imgsz:
            for p in precisions:
                r = {"model": name, **bench_one(REPO_ROOT / w, frames, imgsz, p, args.device,
                                                 args.warmup, args.iters)}
                rows.append(r)
                print(f"{name} {imgsz} fp{p}: {r['mean_ms']:.1f} ms, {r['fps']:.0f} FPS", flush=True)
    res = {"env": env, "source": args.source, "n_frames": len(frames), "warmup": args.warmup,
           "iters": args.iters, "rows": rows}
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
