"""Evaluate a trained experiment on val (selects the confidence threshold) or, once, on test.

Writes runs/<name>/eval/<split>/{predictions.json, metrics.json, pr_curve.csv}; val also writes
threshold.json. Test requires --final and reuses the val threshold; nothing is selected on test.

With --data another dataset is scored (generalisation test, e.g. a SeaShips model on
SeaDronesSee) into eval/<dataset>_<split>/, using the model's own val threshold. --gt-classes
keeps only the GT boxes of the named categories (e.g. the vessels of a multi-class dataset); every
image stays, so detections on images without vessels still count as false positives. --tile N
predicts with Ultralytics' native tiling (N source pixels per tile, 20% overlap) instead of the
experiment's own prediction setup. --split all (only with --data) scores a whole external dataset
that has no split of its own (annotations/all.json, e.g. MODS) and is never used for selection.

Usage: uv run python scripts/evaluate.py --config configs/experiments/e00_yolo26s_1280.yaml
       uv run python scripts/evaluate.py --config ... --split test --final
       uv run python scripts/evaluate.py --config ... --data configs/data/seadronessee.yaml
       uv run python scripts/evaluate.py --config ... --data ... --gt-classes boat,jetski
       uv run python scripts/evaluate.py --config ... --data ... --tile 1280
       uv run python scripts/evaluate.py --config ... --data configs/data/mods.yaml --split all
"""

import argparse
import json
import sys
import time

import pandas as pd
from tqdm import tqdm

from mtd.engine import get_backend
from mtd.eval.coco_eval import evaluate_split, filter_gt_classes, to_agnostic
from mtd.eval.cross import check_cross_options, eval_dir_name, parse_class_list, with_tiling
from mtd.eval.protocol import check_split_access, load_val_threshold, save_val_threshold
from mtd.infer.predict import to_coco_results
from mtd.utils.config import load_config, repo_path


def fmt(x):
    return "–" if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test", "all"],
                    help="all: a whole external dataset, only with --data")
    ap.add_argument("--final", action="store_true", help="allow the held-out test split")
    ap.add_argument("--weights", help="default: the run's best checkpoint")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--data", help="score another dataset's split (generalisation test)")
    ap.add_argument("--gt-classes", type=parse_class_list, metavar="A,B",
                    help="with --data: keep only GT boxes of these categories (by name)")
    ap.add_argument("--tile", type=int, metavar="N",
                    help="with --data: predict on native N-pixel tiles (20%% overlap)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    exp = load_config(repo_path(args.config))
    data_cfg = load_config(repo_path(args.data or exp["data"]))
    processed = repo_path(data_cfg["out_dir"])
    cross = bool(args.data) and data_cfg["name"] != load_config(repo_path(exp["data"]))["name"]
    try:
        check_split_access(args.split, args.final, data_cfg if cross else None)
        check_cross_options(cross, args.gt_classes, args.tile)
        if args.tile:
            exp = with_tiling(exp, args.tile)
    except (PermissionError, ValueError) as e:
        sys.exit(str(e))
    backend = get_backend(exp["model"]["framework"])
    run_dir = repo_path("runs") / exp["name"]
    weights = repo_path(args.weights) if args.weights else backend.best_weights(run_dir)
    if not weights.exists():
        sys.exit(f"no weights at {weights}")
    ev = exp.get("eval") or {}
    imgsz, conf = ev["imgsz"], ev.get("conf", 0.001)
    rule, min_p = ev.get("threshold_rule", "max_f1"), ev.get("min_precision")
    # test (and any cross-dataset run) reuses the threshold selected on this model's own val split
    threshold = load_val_threshold(run_dir) if args.split == "test" or cross else None

    agnostic = bool(exp.get("class_agnostic", True))
    gt = json.loads((processed / "annotations" / f"{args.split}.json").read_text())
    if args.gt_classes:
        gt = filter_gt_classes(gt, args.gt_classes)
    if agnostic:
        gt = to_agnostic(gt)
    paths = [processed / "images" / im["file_name"] for im in gt["images"]]

    t0 = time.time()
    preds = backend.predict(exp, weights, paths, imgsz, conf, batch=args.batch)
    dets = to_coco_results(tqdm(preds, total=len(paths), desc=f"predict {args.split}"),
                           gt["images"], agnostic)
    secs = time.time() - t0
    res = evaluate_split(gt, dets, ev.get("iou_match", 0.5), rule, min_p, threshold)

    out = run_dir / "eval" / eval_dir_name(args.split, data_cfg["name"] if cross else None,
                                           args.gt_classes, args.tile)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(dets))
    c = res.pop("curve")
    pd.DataFrame({"threshold": c.thresholds, "precision": c.precision, "recall": c.recall,
                  "f1": c.f1}).to_csv(out / "pr_curve.csv", index=False, lineterminator="\n")
    meta = {"experiment": exp["name"], "dataset": data_cfg["name"], "split": args.split,
            "weights": str(weights), "gt_classes": args.gt_classes,
            "predict_args": ev.get("predict_args"),
            "imgsz": imgsz, "conf_floor": conf, "iou_match": ev.get("iou_match", 0.5),
            "threshold_source": "own val" if threshold is not None else rule,
            "predict_seconds": round(secs, 1), "predict_images_per_s": round(len(paths) / secs, 2)}
    (out / "metrics.json").write_text(json.dumps({**meta, **res}, indent=2) + "\n")
    if args.split == "val" and not cross:
        save_val_threshold(run_dir, res["operating_point"]["threshold"], rule, min_p)

    cm, op, rs = res["coco"], res["operating_point"], res["recall_by_size"]
    print(f"\n{exp['name']} — {data_cfg['name']} {args.split} "
          f"({res['n_images']} images, {res['n_gt']} boxes)")
    print(f"AP {fmt(cm['AP'])} | AP50 {fmt(cm['AP50'])} | AP75 {fmt(cm['AP75'])}")
    print(" | ".join(f"AP_{b} {fmt(cm[f'AP_{b}'])}" for b in rs))
    print(f"@ conf {op['threshold']:.3f} ({meta['threshold_source']}): P {op['precision']:.3f} "
          f"R {op['recall']:.3f} F1 {op['f1']:.3f}  (TP {op['tp']}, FP {op['fp']}, FN {op['fn']})")
    print("recall by size: " + " | ".join(
        f"{b} {fmt(v['recall'])} (n={v['n']})" for b, v in rs.items()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
