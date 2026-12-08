"""Appearance test: are missed targets never proposed, or proposed with a low score?

For each GT box, the highest score of any detection overlapping it at an IoU floor (not one-to-one
matching), from predictions kept down to the eval floor (conf 0.001). "No detection" at any score
points to size/resolution (the target is never proposed); a detection below the operating threshold
points to appearance/domain (the target is seen but scored as unlikely).
"""

from __future__ import annotations

import numpy as np

from mtd.eval.pr import box_iou

BUCKETS = ("no detection", "< 0.05", "0.05-0.2", "0.2-thr", ">= thr")


def best_match_scores(gt: np.ndarray, dets: np.ndarray, scores: np.ndarray,
                      iou_thr: float) -> np.ndarray:
    """Per GT box (xyxy), the max score of detections with IoU >= iou_thr; -inf when none."""
    gt, dets = np.asarray(gt, float).reshape(-1, 4), np.asarray(dets, float).reshape(-1, 4)
    out = np.full(len(gt), -np.inf)
    if len(gt) == 0 or len(dets) == 0:
        return out
    ok = box_iou(gt, dets) >= iou_thr
    s = np.where(ok, np.asarray(scores, float)[None, :], -np.inf)
    return s.max(1)


def bucket_shares(best: np.ndarray, threshold: float) -> dict:
    """Share of GT boxes per best-score bucket (BUCKETS order); None for an empty set."""
    best = np.asarray(best, float)
    if best.size == 0:
        return dict.fromkeys(BUCKETS)
    t = threshold  # lower buckets stop at the threshold, so a low one (e.g. 0.064) never overlaps
    edges = [(-np.inf, -np.inf), (0, min(0.05, t)), (0.05, min(0.2, t)), (0.2, t), (t, np.inf)]
    shares = {BUCKETS[0]: float(np.isneginf(best).mean())}
    for name, (lo, hi) in zip(BUCKETS[1:], edges[1:]):
        if name == ">= thr":
            shares[name] = float((best >= lo).mean())
        else:
            shares[name] = float(((best >= lo) & (best < hi) & ~np.isneginf(best)).mean())
    return shares
