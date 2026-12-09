"""Does an exported engine keep the model's accuracy? Scores SeaShips val + SDS val (vessels) with each
given weights file at the PyTorch model's combined-val threshold (no re-selection) and compares
AP / AP50 / P / R / F1 and SDS recall by size at the 1280 input (R9).

Run in the TensorRT overlay env (see scripts/export_engines.py):
    ... python scripts/engine_accuracy.py --config configs/experiments/p00_yolo26s_p2_mix_v00.yaml \\
        --reference runs/p00_.../eval/mix_final_epoch49 --weights fp16=runs/p00_.../export/p00_ep50_fp16.engine ...
Writes reports/tables/tensorrt_accuracy.md and .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_epochs import part_metrics, predict

from mtd.eval.multi import load_part
from mtd.eval.protocol import load_mix_val_threshold
from mtd.utils.config import load_config, repo_path

KEYS = ("AP", "AP50", "P", "R", "F1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--reference", required=True, help="the PyTorch model's mix_final_<ckpt> folder")
    ap.add_argument("--weights", nargs="+", required=True, help="name=path to an exported model")
    ap.add_argument("--out", default="reports/tables/tensorrt_accuracy")
    args = ap.parse_args()

    exp = load_config(repo_path(args.config))
    ref_dir = repo_path(args.reference)
    thr = load_mix_val_threshold(ref_dir)
    ref = json.loads((ref_dir / "metrics.json").read_text())
    parts = {p: load_part(p, 1, None) for p in ("seaships", "sds")}
    rows = {"pytorch fp16 (reference)": ref}
    for spec in args.weights:
        name, w = spec.split("=", 1)
        row = {}
        for p, (gt, img_dir) in parts.items():
            dets = predict(exp, repo_path(w), gt, img_dir, 1)
            row.update(part_metrics(p, gt, dets, thr, imgsz=exp["eval"]["imgsz"] if p == "sds" else None))
        rows[name] = row
        print(name, {k: round(row[f"seaships/{k}"], 3) for k in KEYS},
              {k: round(row[f"sds/{k}"], 3) for k in KEYS}, flush=True)
    cols = [f"{p}/{k}" for p in ("seaships", "sds") for k in KEYS] + ["sds/R_tiny_in", "sds/R_small_in"]
    L = ["# TensorRT engines: accuracy on val (`scripts/engine_accuracy.py`)", "",
         f"SeaShips val + SDS val (vessels) at the PyTorch model's combined-val threshold {thr:.3f}.", "",
         "| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in rows.items():
        L.append(f"| {name} | " + " | ".join("–" if r.get(c) is None else f"{r[c]:.3f}" for c in cols) + " |")
    out = repo_path(args.out)
    out.with_suffix(".json").write_text(json.dumps({"threshold": thr, "rows": rows}, indent=1))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
