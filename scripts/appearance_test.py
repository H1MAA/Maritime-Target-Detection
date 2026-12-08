"""Appearance test: are small MODS ships never proposed, or proposed with a low score?

Reads the detections saved by `watch_epochs.py --final` (conf >= 0.001) for each run and, per
dataset (SDS val vessels, MODS ships) and size bin at the network input (1280 long side), reports
the share of GT boxes whose best overlapping detection (IoU >= 0.5, and a loose >= 0.1 that forgives
MODS's hull-only boxes) falls in each score bucket. Writes reports/tables/appearance_test.md and
crop grids (missed / low score / found) to reports/figures/appearance/.

Usage: uv run python scripts/appearance_test.py [--runs e00=runs/e00_.../eval/mix_final_best ...]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mtd.data.stats import size_bin
from mtd.eval.appearance import BUCKETS, best_match_scores, bucket_shares
from mtd.eval.multi import load_part, to_input_scale
from mtd.eval.pr import box_iou
from mtd.utils.config import repo_path

DEFAULT_RUNS = {
    "e00": "runs/e00_yolo26s_1280/eval/mix_final_best",
    "h00": "runs/h00_yolo26s_mix_hor_tiles/eval/mix_final_epoch14",
    "v00": "runs/v00_yolo26s_mix_view_full/eval/mix_final_epoch14",
}
IMGSZ = 1280
SHOW_BINS = ("tiny", "small", "medium")


def xyxy(boxes):
    b = np.array(boxes, float).reshape(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def per_gt(gt: dict, dets: list, iou_thr: float) -> pd.DataFrame:
    """One row per GT box: image, native box, input-scale size bin, best score and its box."""
    gt_in, _ = to_input_scale(gt, [], IMGSZ)
    bin_in = {a["id"]: size_bin(a["area"]) for a in gt_in["annotations"]}
    by_img_gt, by_img_det = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        by_img_gt[a["image_id"]].append(a)
    for d in dets:
        by_img_det[d["image_id"]].append(d)
    files = {im["id"]: im["file_name"] for im in gt["images"]}
    rows = []
    for img_id, anns in by_img_gt.items():
        g = xyxy([a["bbox"] for a in anns])
        dd = by_img_det.get(img_id, [])
        d, s = xyxy([x["bbox"] for x in dd]), np.array([x["score"] for x in dd], float)
        best = best_match_scores(g, d, s, iou_thr)
        idx = (np.where(box_iou(g, d) >= iou_thr, s[None, :], -np.inf).argmax(1)
               if len(d) else np.zeros(len(g), int))
        for a, gb, b, i in zip(anns, g, best, idx):
            rows.append({"file": files[img_id], "gt": gb, "bin": bin_in[a["id"]], "best": b,
                         "det": d[i] if np.isfinite(b) else None})
    return pd.DataFrame(rows)


def crop_grid(df: pd.DataFrame, img_dir: Path, title: str, n: int = 12, tile: int = 128,
              seed: int = 0) -> np.ndarray:
    """One row of n crops (GT green, best detection orange) with a title strip."""
    pick = df.sample(min(n, len(df)), random_state=seed) if len(df) else df
    tiles = []
    for _, r in pick.iterrows():
        img = cv2.imread(str(img_dir / r["file"]))
        x1, y1, x2, y2 = r["gt"]
        side = max(64, 4 * max(x2 - x1, y2 - y1))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h, w = img.shape[:2]
        X1, Y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        X2, Y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        crop = img[Y1:Y2, X1:X2].copy()
        k = tile / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * k), int(crop.shape[0] * k)),
                          interpolation=cv2.INTER_NEAREST if k > 2 else cv2.INTER_AREA)

        for b, color in ((r["gt"], (0, 200, 0)), (r["det"], (0, 140, 255))):
            if b is not None:
                p = [int((b[0] - X1) * k), int((b[1] - Y1) * k),
                     int((b[2] - X1) * k), int((b[3] - Y1) * k)]
                cv2.rectangle(crop, p[:2], p[2:], color, 1)
        canvas = np.full((tile + 14, tile, 3), 255, np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        label = "none" if not np.isfinite(r["best"]) else f"{r["best"]:.2f}"
        cv2.putText(canvas, label, (2, tile + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        tiles.append(canvas)
    while len(tiles) < n:
        tiles.append(np.full((tile + 14, tile, 3), 255, np.uint8))
    row = np.hstack(tiles)
    head = np.full((18, row.shape[1], 3), 235, np.uint8)
    cv2.putText(head, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return np.vstack([head, row])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="*", metavar="NAME=DIR")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    runs = dict(r.split("=", 1) for r in args.runs) if args.runs else DEFAULT_RUNS
    parts = {p: load_part(p, 1, None) for p in ("sds", "mods")}
    fig_dir = repo_path("reports/figures/appearance")
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, d in runs.items():
        d = repo_path(d)
        if not (d / "predictions_mods.json").exists():
            print(f"skip {name}: no saved predictions in {d}")
            continue
        thr = json.loads((d / "metrics.json").read_text())["threshold"]
        for part, (gt, img_dir) in parts.items():
            dets = json.loads((d / f"predictions_{part}.json").read_text())
            for iou in (0.5, 0.1):
                df = per_gt(gt, dets, iou)
                for b in SHOW_BINS:
                    sub = df[df.bin == b]
                    found = sub.best[np.isfinite(sub.best)]
                    rows.append({"run": name, "dataset": part, "bin @1280": b, "IoU": iou,
                                 "n": len(sub), "thr": round(thr, 3),
                                 **{k: (None if v is None else round(100 * v, 1))
                                    for k, v in bucket_shares(sub.best.to_numpy(), thr).items()},
                                 "median score if seen": round(float(found.median()), 3)
                                 if len(found) else None})
                if iou == 0.5:
                    for b in ("tiny", "small"):
                        sub = df[df.bin == b]
                        groups = [("no detection at any score", sub[~np.isfinite(sub.best)]),
                                  (f"seen, score < thr {thr:.2f}",
                                   sub[np.isfinite(sub.best) & (sub.best < thr)]),
                                  (f"found, score >= thr {thr:.2f}", sub[sub.best >= thr])]
                        grid = np.vstack([crop_grid(g, img_dir, f"{name} {part} {b} @1280: {t} "
                                                    f"({len(g)} of {len(sub)})")
                                          for t, g in groups])
                        cv2.imwrite(str(fig_dir / f"{name}_{part}_{b}.jpg"), grid,
                                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    table = pd.DataFrame(rows)
    out = repo_path("reports/tables/appearance_test.md")
    head = ("# Appearance test: share of GT vessels (%) by the best score of any overlapping "
            "detection\n\nPredictions down to conf 0.001; size bins at the 1280 input; `thr` = the "
            "run's threshold (max F1 on SeaShips + SDS val). 'no detection' = never proposed; "
            "'< thr' buckets = seen but scored below the operating point. Bucket columns: "
            + ", ".join(BUCKETS) + ".\n\n")
    out.write_text(head + table.to_markdown(index=False) + "\n")
    print(table.to_markdown(index=False))
    print(f"\n-> {out}\n-> {fig_dir}")


if __name__ == "__main__":
    main()
