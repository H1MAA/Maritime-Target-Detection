"""Framework-neutral evaluation of COCO-format detections.

AP comes from pycocotools with size bins on native-pixel sqrt(area): tiny < 16, small 16-32,
medium 32-96, large > 96 (COCO's bins, with "small" split as in AI-TOD). The operating point
(P/R/F1 at a confidence threshold) uses greedy class-agnostic matching from `mtd.eval.pr`.
"""

from __future__ import annotations

import contextlib
import copy
import io
from collections import defaultdict

import numpy as np

from mtd.data.stats import SIZE_BINS, size_bin
from mtd.eval.pr import match_image, metrics_at, pr_curve, recall_by_bin_at, select_threshold

AREA_RANGES = {"all": (0, 1e10), "tiny": (0, 16**2), "small": (16**2, 32**2),
               "medium": (32**2, 96**2), "large": (96**2, 1e10)}


def to_agnostic(coco: dict, name: str = "vessel") -> dict:
    """Copy of a COCO dict with every box in one category (id 1)."""
    out = copy.deepcopy(coco)
    out["categories"] = [{"id": 1, "name": name}]
    for a in out["annotations"]:
        a["category_id"] = 1
    return out


def filter_gt_classes(coco: dict, names: list[str]) -> dict:
    """Copy of a COCO dict with only the boxes of the named categories; every image is kept, so
    detections on images left without boxes still count as false positives."""
    by_name = {c["name"]: c for c in coco["categories"]}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise KeyError(f"categories {unknown} not in the GT; it has {sorted(by_name)}")
    keep = {by_name[n]["id"] for n in names}
    out = copy.deepcopy(coco)
    out["categories"] = [c for c in out["categories"] if c["id"] in keep]
    out["annotations"] = [a for a in out["annotations"] if a["category_id"] in keep]
    return out


def coco_ap(gt: dict, dets: list[dict]) -> dict:
    """AP@[.5:.95], AP50, AP75 and AP/AR(100 dets) per size bin; None where a bin has no GT."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    keys = ["AP", "AP50", "AP75", "AR"] + [f"{m}_{b}" for b in SIZE_BINS for m in ("AP", "AR")]
    if not dets:
        has = {b: any(lo <= a["area"] < hi for a in gt["annotations"])
               for b, (lo, hi) in AREA_RANGES.items()}
        out = dict.fromkeys(keys, 0.0)
        for b in SIZE_BINS:
            if not has[b]:
                out[f"AP_{b}"] = out[f"AR_{b}"] = None
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
        cd = cg.loadRes(copy.deepcopy(dets))
        ev = COCOeval(cg, cd, "bbox")
        ev.params.areaRng = [list(r) for r in AREA_RANGES.values()]
        ev.params.areaRngLbl = list(AREA_RANGES)
        ev.evaluate()
        ev.accumulate()

    prec, rec = ev.eval["precision"], ev.eval["recall"]  # [T,R,K,A,M], [T,K,A,M]

    def mean(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else None

    out = {"AP": mean(prec[:, :, :, 0, -1]), "AP50": mean(prec[0, :, :, 0, -1]),
           "AP75": mean(prec[5, :, :, 0, -1]), "AR": mean(rec[:, :, 0, -1])}
    for a, b in enumerate(AREA_RANGES):
        if b != "all":
            out[f"AP_{b}"] = mean(prec[:, :, :, a, -1])
            out[f"AR_{b}"] = mean(rec[:, :, a, -1])
    return out


def evaluate_split(gt: dict, dets: list[dict], iou_match: float = 0.5, rule: str = "max_f1",
                   min_precision: float | None = None, threshold: float | None = None,
                   with_ap: bool = True) -> dict:
    """COCO AP + operating point. `threshold=None` selects one (val); pass the val one for test.
    `with_ap=False` skips pycocotools (`coco` is None) when only the operating point is needed."""
    gt_by_img, det_by_img = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    for d in dets:
        det_by_img[d["image_id"]].append(d)

    def xyxy(items):
        b = np.array([x["bbox"] for x in items], float).reshape(-1, 4)
        b[:, 2:] += b[:, :2]
        return b

    scores, tps, gt_scores, bins = [], [], [], []
    for img in gt["images"]:
        g, d = gt_by_img.get(img["id"], []), det_by_img.get(img["id"], [])
        s = np.array([x["score"] for x in d], float)
        tp, gs = match_image(xyxy(g), xyxy(d), s, iou_match)
        scores.append(s), tps.append(tp), gt_scores.append(gs)
        bins += [size_bin(a["area"]) for a in g]
    scores = np.concatenate(scores) if scores else np.zeros(0)
    tps = np.concatenate(tps) if tps else np.zeros(0, bool)
    gt_scores = np.concatenate(gt_scores) if gt_scores else np.zeros(0)
    n_gt = len(gt_scores)

    curve = pr_curve(scores, tps, n_gt)
    if threshold is None:
        threshold = select_threshold(curve, rule, min_precision)
    return {
        "coco": coco_ap(gt, dets) if with_ap else None,
        "operating_point": metrics_at(scores, tps, n_gt, threshold),
        "recall_by_size": recall_by_bin_at(gt_scores, np.array(bins), threshold, SIZE_BINS),
        "curve": curve,
        "n_images": len(gt["images"]),
        "n_gt": n_gt,
        "n_dets": len(dets),
    }
