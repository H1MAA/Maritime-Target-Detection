"""Score every per-epoch checkpoint of a run on SeaShips val, SDS val (vessels) and MODS (D13).

While a run trains (save_period: 1), this polls runs/<name>/weights/epoch<E>.pt and, per epoch:
selects the confidence threshold on SeaShips val + SDS val combined (max F1), scores each dataset
at it (native size bins, plus input-scale bins for SDS and MODS, plus MODS recall at IoU 0.3),
appends a row to runs/<name>/eval_by_epoch.csv and writes TensorBoard scalars to runs/<name>/watch.
MODS is scored on every 4th frame of each sequence per epoch; --final scores all of it.
MODS is never trained on; using it to compare runs is recorded in D13.

Usage:
  uv run python scripts/watch_epochs.py --config configs/experiments/h00_....yaml --until runs/h00_.../.train_done
  uv run python scripts/watch_epochs.py --config ... --final            # last epoch: full MODS + SDS tiles
  uv run python scripts/watch_epochs.py --config configs/experiments/e00_yolo26s_1280.yaml --final --weights runs/e00_yolo26s_1280/weights/best.pt
  uv run python scripts/watch_epochs.py --reference e00_yolo26s_1280    # e00's SeaShips val curve -> TensorBoard
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd

from mtd.engine import get_backend
from mtd.eval.coco_eval import evaluate_split, filter_gt_classes, to_agnostic
from mtd.eval.cross import with_tiling
from mtd.eval.multi import merge_parts, ready_checkpoints, subsample_mods, to_input_scale
from mtd.infer.predict import to_coco_results
from mtd.utils.config import load_config, repo_path

# part -> (data config, GT file, vessel categories or None for all)
PARTS = {
    "seaships": ("configs/data/seaships.yaml", "val.json", None),
    "sds": ("configs/data/seadronessee.yaml", "val.json", ["boat", "jetski"]),
    "mods": ("configs/data/mods.yaml", "all.json", ["ship"]),
}
VAL_PARTS = ("seaships", "sds")       # threshold selection
BINS = ("tiny", "small", "medium", "large")


def load_part(name: str, mods_every: int, limit: int | None) -> tuple[dict, Path]:
    cfg_path, gt_file, classes = PARTS[name]
    root = repo_path(load_config(repo_path(cfg_path))["out_dir"])
    gt = json.loads((root / "annotations" / gt_file).read_text())
    if classes:
        gt = filter_gt_classes(gt, classes)
    gt = to_agnostic(gt)
    if name == "mods" and mods_every > 1:
        gt = subsample_mods(gt, mods_every)
    if limit:
        keep = {im["id"] for im in gt["images"][:limit]}
        gt = {**gt, "images": gt["images"][:limit],
              "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
    return gt, root / "images"


def predict(exp, weights, gt, img_dir, batch):
    backend = get_backend(exp["model"]["framework"])
    ev = exp["eval"]
    paths = [img_dir / im["file_name"] for im in gt["images"]]
    preds = backend.predict(exp, weights, paths, ev["imgsz"], ev.get("conf", 0.001), batch=batch)
    return to_coco_results(preds, gt["images"], True)


def part_metrics(prefix: str, gt: dict, dets: list, thr: float, imgsz: int | None = None,
                 iou30: bool = False) -> dict:
    r = evaluate_split(gt, dets, 0.5, threshold=thr)
    c, op, rs = r["coco"], r["operating_point"], r["recall_by_size"]
    out = {f"{prefix}/AP": c["AP"], f"{prefix}/AP50": c["AP50"], f"{prefix}/P": op["precision"],
           f"{prefix}/R": op["recall"], f"{prefix}/F1": op["f1"]}
    out.update({f"{prefix}/R_{b}": rs[b]["recall"] for b in BINS})
    out.update({f"{prefix}/n_{b}": rs[b]["n"] for b in BINS})
    if imgsz:
        g2, d2 = to_input_scale(gt, dets, imgsz)
        rs2 = evaluate_split(g2, d2, 0.5, threshold=thr, with_ap=False)["recall_by_size"]
        out.update({f"{prefix}/R_{b}_in": rs2[b]["recall"] for b in BINS})
        out.update({f"{prefix}/n_{b}_in": rs2[b]["n"] for b in BINS})
    if iou30:
        rs3 = evaluate_split(gt, dets, 0.3, threshold=thr, with_ap=False)
        out[f"{prefix}/R_iou30"] = rs3["operating_point"]["recall"]
        out.update({f"{prefix}/R_{b}_iou30": rs3["recall_by_size"][b]["recall"] for b in BINS})
    return out


def score(exp: dict, weights: Path, parts: dict, batch: int, sds_tiles: bool = False) -> dict:
    """One row: threshold from combined val, then every part at it."""
    imgsz = exp["eval"]["imgsz"]
    dets = {name: predict(exp, weights, gt, img_dir, batch) for name, (gt, img_dir) in parts.items()}
    gt_val, dets_val, _ = merge_parts({p: (parts[p][0], dets[p]) for p in VAL_PARTS})
    comb = evaluate_split(gt_val, dets_val, 0.5, rule=exp["eval"].get("threshold_rule", "max_f1"),
                          min_precision=exp["eval"].get("min_precision"))
    thr = comb["operating_point"]["threshold"]
    row = {"threshold": thr, "val/AP": comb["coco"]["AP"], "val/AP50": comb["coco"]["AP50"],
           "val/P": comb["operating_point"]["precision"], "val/R": comb["operating_point"]["recall"],
           "val/F1": comb["operating_point"]["f1"]}
    row.update(part_metrics("seaships", parts["seaships"][0], dets["seaships"], thr))
    row.update(part_metrics("sds", parts["sds"][0], dets["sds"], thr, imgsz=imgsz))
    row.update(part_metrics("mods", parts["mods"][0], dets["mods"], thr, imgsz=imgsz, iou30=True))
    if sds_tiles:
        gt, img_dir = parts["sds"]
        tiled = predict(with_tiling(exp, 1280), weights, gt, img_dir, batch)
        row.update(part_metrics("sds_tile1280", gt, tiled, thr, imgsz=imgsz))
    return row


def write_row(run_dir: Path, epoch: int, row: dict) -> None:
    from torch.utils.tensorboard import SummaryWriter

    path = run_dir / "eval_by_epoch.csv"
    row = {"epoch": epoch, **row}
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    tb = SummaryWriter(str(run_dir / "watch"))
    for k, v in row.items():
        if k != "epoch" and v is not None and not k.split("/")[-1].startswith("n_"):
            tb.add_scalar(k, float(v), epoch)
    tb.close()


def done_epochs(run_dir: Path) -> set[int]:
    path = run_dir / "eval_by_epoch.csv"
    return set() if not path.exists() else {int(e) - 1 for e in pd.read_csv(path).epoch}


def fmt(row: dict) -> str:
    def g(k):
        v = row.get(k)
        return "–" if v is None else f"{v:.3f}"
    return (f"thr {g('threshold')} | SS AP50 {g('seaships/AP50')} AP {g('seaships/AP')} | "
            f"SDS R {g('sds/R')} tiny/small@in {g('sds/R_tiny_in')}/{g('sds/R_small_in')} | "
            f"MODS AP50 {g('mods/AP50')} R {g('mods/R')} tiny/small {g('mods/R_tiny')}/"
            f"{g('mods/R_small')} (IoU.3 {g('mods/R_tiny_iou30')}/{g('mods/R_small_iou30')})")


def write_reference(name: str) -> None:
    """e00-style run without per-epoch checkpoints: its own (Ultralytics) SeaShips val curve."""
    from torch.utils.tensorboard import SummaryWriter

    run_dir = repo_path("runs") / name
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    tb = SummaryWriter(str(run_dir / "watch"))
    for _, r in df.iterrows():
        e = int(r["epoch"])
        for tag, col in (("seaships/AP50", "metrics/mAP50(B)"), ("seaships/AP", "metrics/mAP50-95(B)"),
                         ("seaships/P", "metrics/precision(B)"), ("seaships/R", "metrics/recall(B)")):
            tb.add_scalar(tag, float(r[col]), e)
    tb.close()
    print(f"wrote {len(df)} epochs of {name}'s SeaShips val curve (Ultralytics validator) "
          f"to {run_dir / 'watch'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--until", help="stop once this file exists and every checkpoint is scored")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between checks")
    ap.add_argument("--mods-every", type=int, default=4, help="MODS frames per sequence: every Nth")
    ap.add_argument("--keep-every", type=int, default=0,
                    help="after scoring, delete epoch<E>.pt unless E+1 is a multiple of this or "
                         "it is the newest (saves disk; 0 keeps all)")
    ap.add_argument("--final", action="store_true",
                    help="score one checkpoint on full MODS and SDS val tiles, then exit")
    ap.add_argument("--weights", help="with --final: the checkpoint (default: newest epoch<E>.pt)")
    ap.add_argument("--reference", metavar="RUN", help="write RUN's results.csv curve to TensorBoard")
    ap.add_argument("--batch", type=int, default=4, help="prediction batch (small: shares the GPU with training)")
    ap.add_argument("--limit", type=int, help="images per dataset (smoke tests only)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.reference:
        write_reference(args.reference)
        return
    if not args.config:
        sys.exit("--config is required")
    exp = load_config(repo_path(args.config))
    run_dir = repo_path("runs") / exp["name"]
    wdir = run_dir / "weights"

    if args.final:
        if args.weights:
            weights = repo_path(args.weights)
        else:
            ckpts = ready_checkpoints(wdir, set(), training=False)
            weights = ckpts[-1][1] if ckpts else run_dir / "weights" / "last.pt"
        parts = {p: load_part(p, 1, args.limit) for p in PARTS}
        t0 = time.time()
        row = score(exp, weights, parts, args.batch, sds_tiles=True)
        out = run_dir / "eval" / f"mix_final_{Path(weights).stem}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(
            {"experiment": exp["name"], "weights": str(weights), "mods": "all frames",
             "threshold_source": "max F1 on SeaShips val + SDS val (vessels)",
             "seconds": round(time.time() - t0, 1), **row}, indent=2) + "\n")
        print(f"{exp['name']} {Path(weights).name}: {fmt(row)}\n-> {out / 'metrics.json'}")
        return

    parts = {p: load_part(p, args.mods_every, args.limit) for p in PARTS}
    print(" | ".join(f"{p}: {len(g['images'])} images, {len(g['annotations'])} boxes"
                     for p, (g, _) in parts.items()), flush=True)
    done = done_epochs(run_dir)
    until = repo_path(args.until) if args.until else None
    while True:
        training = until is None or not until.exists()
        for e, ckpt in ready_checkpoints(wdir, done, training):
            t0 = time.time()
            row = score(exp, ckpt, parts, args.batch)
            write_row(run_dir, e + 1, row)
            done.add(e)
            print(f"[{time.strftime('%H:%M:%S')}] epoch {e + 1} ({time.time() - t0:.0f} s): "
                  f"{fmt(row)}", flush=True)
            if args.keep_every:
                newest = max(int(p.stem[5:]) for p in wdir.glob("epoch*.pt"))
                for old in done:
                    p = wdir / f"epoch{old}.pt"
                    if p.exists() and old != newest and (old + 1) % args.keep_every:
                        p.unlink()
        if not training and not ready_checkpoints(wdir, done, training=False):
            break
        time.sleep(args.poll)
    print(f"watcher done: {len(done)} epochs in {run_dir / 'eval_by_epoch.csv'}")


if __name__ == "__main__":
    main()
