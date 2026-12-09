"""Train-vs-val check for a run's checkpoints: is the late-epoch drop in small-vessel recall
memorisation of the training videos? Same metrics on a sample of training frames and on val.

    uv run python scripts/overfit_check.py --run p00_yolo26s_p2_mix_v00 --epochs 25 50 90 100

Thresholds: a fixed 0.25, and each checkpoint's combined-val threshold from eval_by_epoch.csv.
Writes reports/tables/overfit_check_<run>.md and .json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watch_epochs import predict

from mtd.eval.coco_eval import filter_gt_classes, to_agnostic
from mtd.eval.generalisation import gap_row, subset_gt
from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT, load_config


def train_sample(list_file: Path, gt_file: Path, classes, n: int, seed: int):
    paths = [Path(p) for p in list_file.read_text().split()]
    random.Random(seed).shuffle(paths)
    paths = paths[:n]
    gt = json.loads(gt_file.read_text())
    if classes:
        gt = filter_gt_classes(gt, classes)
    gt = to_agnostic(gt)
    return subset_gt(gt, [p.name for p in paths]), paths[0].parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p00_yolo26s_p2_mix_v00")
    ap.add_argument("--epochs", nargs="+", type=int, default=[25, 50, 90, 100], help="1-based")
    ap.add_argument("--n-sds", type=int, default=1500)
    ap.add_argument("--n-ss", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    run_dir = REPO_ROOT / "runs" / args.run
    exp = load_config(run_dir / "experiment.yaml")
    mix = REPO_ROOT / "data/processed/mix" / Path(exp["data"]).stem.removeprefix("mix_")
    per_epoch = pd.read_csv(run_dir / "eval_by_epoch.csv").set_index("epoch")
    sets = {
        "sds_train": train_sample(mix / "sds_train.txt", REPO_ROOT / "data/processed/seadronessee/annotations/train.json",
                                  ["boat", "jetski"], args.n_sds, 0),
        "sds_val": load_part("sds", 1, None),
        "ss_train": train_sample(mix / "seaships_train.txt", REPO_ROOT / "data/processed/seaships/annotations/train.json",
                                 None, args.n_ss, 0),
        "ss_val": load_part("seaships", 1, None),
    }
    rows = []
    for e in args.epochs:
        w = run_dir / "weights" / f"epoch{e - 1}.pt"
        thr = float(per_epoch.loc[e, "threshold"])
        for name, (gt, img_dir) in sets.items():
            dets = predict(exp, w, gt, img_dir, args.batch)
            row = gap_row(gt, dets, {"0.25": 0.25, "val_thr": thr}, exp["eval"]["imgsz"])
            rows.append({"epoch": e, "set": name, "val_thr": thr, **row})
            print(f"epoch {e} {name}: AP {row['AP']:.3f} R_tiny@0.25 {row['R_tiny@0.25']} "
                  f"tiny median best {row['tiny_median_best']}", flush=True)
    out = REPO_ROOT / "reports/tables" / f"overfit_check_{args.run}"
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    df = pd.DataFrame(rows)
    cols = ["epoch", "set", "n_images", "AP", "AP50", "AP_tiny", "AP_small", "n_tiny", "R_tiny@0.25",
            "R_small@0.25", "R_tiny@val_thr", "R_small@val_thr", "val_thr", "tiny_median_best", "tiny_never"]
    md = df[cols].sort_values(["set", "epoch"]).round(3).to_markdown(index=False)
    out.with_suffix(".md").write_text(f"# Train vs val by checkpoint: {args.run}\n\nSizes at the "
                                      f"{exp['eval']['imgsz']} input. Train = random sample of the mix's "
                                      f"training frames (seed 0).\n\n{md}\n")
    print(md)


if __name__ == "__main__":
    main()
