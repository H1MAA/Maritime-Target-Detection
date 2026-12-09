"""Train-vs-val generalisation check (overfitting diagnosis, 2026-12-09): the same metrics on a
sample of training images and on val, per checkpoint. Sizes are binned at the network input."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from mtd.data.stats import SIZE_BINS
from mtd.eval.appearance import best_match_scores
from mtd.eval.coco_eval import evaluate_split
from mtd.eval.multi import to_input_scale


def _xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def subset_gt(gt: dict, file_names) -> dict:
    keep = set(file_names)
    images = [im for im in gt["images"] if im["file_name"] in keep]
    ids = {im["id"] for im in images}
    return {**gt, "images": images, "annotations": [a for a in gt["annotations"] if a["image_id"] in ids]}


def gap_row(gt: dict, dets: list[dict], thresholds: dict[str, float], imgsz: int) -> dict:
    """AP/AP50 (+AP per size bin), recall per size bin at each named threshold, and for tiny GT the
    median best score of any overlapping detection (IoU 0.5) and the share never proposed."""
    g, d = to_input_scale(gt, dets, imgsz)
    first = evaluate_split(g, d, 0.5, threshold=next(iter(thresholds.values())))
    c = first["coco"]
    row = {"n_images": len(g["images"]), "AP": c["AP"], "AP50": c["AP50"]}
    row.update({f"AP_{b}": c.get(f"AP_{b}") for b in SIZE_BINS})
    for name, thr in thresholds.items():
        rs = evaluate_split(g, d, 0.5, threshold=thr, with_ap=False)["recall_by_size"]
        row.update({f"R_{b}@{name}": rs[b]["recall"] for b in SIZE_BINS})
        row.update({f"n_{b}": rs[b]["n"] for b in SIZE_BINS})
    by_gt, by_dt = defaultdict(list), defaultdict(list)
    for a in g["annotations"]:
        if np.sqrt(a["bbox"][2] * a["bbox"][3]) < 16:
            by_gt[a["image_id"]].append(a["bbox"])
    for x in d:
        by_dt[x["image_id"]].append(x)
    best = []
    for iid, boxes in by_gt.items():
        ds = by_dt[iid]
        best += list(best_match_scores([_xyxy(b) for b in boxes], [_xyxy(x["bbox"]) for x in ds],
                                       [x["score"] for x in ds], 0.5))
    best = np.array(best, float)
    row["tiny_never"] = float(np.isneginf(best).mean()) if best.size else None
    row["tiny_median_best"] = float(np.median(np.where(np.isneginf(best), 0.0, best))) if best.size else None
    return row
