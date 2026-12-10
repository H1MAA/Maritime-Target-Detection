"""Operating-point metrics: class-agnostic matching, PR/F1 curve, confidence-threshold selection.

Matching is greedy by descending score at a fixed IoU, one detection per ground truth. Because a
detection never affects the matches of higher-scored ones, matching all detections once and then
cutting at a threshold equals matching after the cut: one matching pass serves every threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes a (N,4) and b (M,4)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def match_image(gt: np.ndarray, dets: np.ndarray, scores: np.ndarray,
                iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching of one image.

    Returns (tp per detection, in input order; score of the detection matched to each GT, or -inf).
    """
    tp = np.zeros(len(dets), bool)
    gt_score = np.full(len(gt), -np.inf)
    if len(gt) == 0 or len(dets) == 0:
        return tp, gt_score
    iou = box_iou(dets, gt)
    taken = np.zeros(len(gt), bool)
    for d in np.argsort(-scores, kind="stable"):
        cand = np.where(taken, -1.0, iou[d])
        g = int(cand.argmax())
        if cand[g] >= iou_thr:
            taken[g], tp[d], gt_score[g] = True, True, scores[d]
    return tp, gt_score


@dataclass
class PRCurve:
    thresholds: np.ndarray  # descending distinct scores; a detection counts if score >= threshold
    precision: np.ndarray
    recall: np.ndarray

    @property
    def f1(self) -> np.ndarray:
        s = self.precision + self.recall
        return np.divide(2 * self.precision * self.recall, s, out=np.zeros_like(s), where=s > 0)


def pr_curve(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> PRCurve:
    """Precision/recall at every distinct score (ties form a single operating point)."""
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], tp[order].astype(float)
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    last = np.r_[s[1:] != s[:-1], True][: len(s)]  # last index of each run of equal scores
    ctp, cfp = ctp[last], cfp[last]
    return PRCurve(thresholds=s[last], precision=ctp / (ctp + cfp), recall=ctp / max(n_gt, 1))


def select_threshold(curve: PRCurve, rule: str = "max_f1", min_precision: float | None = None,
                     min_recall: float | None = None) -> float:
    """Confidence threshold by `max_f1`, `min_precision` (highest recall with P >= min) or
    `min_recall` (highest threshold, i.e. fewest false alarms, with R >= min)."""
    if rule == "max_f1":
        return float(curve.thresholds[int(curve.f1.argmax())])
    if rule == "min_precision":
        ok = np.flatnonzero(curve.precision >= min_precision)
        if not len(ok):
            raise ValueError(f"precision never reaches {min_precision}")
        return float(curve.thresholds[ok[curve.recall[ok].argmax()]])
    if rule == "min_recall":
        ok = np.flatnonzero(curve.recall >= min_recall)
        if not len(ok):
            raise ValueError(f"recall never reaches {min_recall}")
        return float(curve.thresholds[ok[0]])          # thresholds descend: the first is the highest
    raise ValueError(f"unknown threshold rule {rule!r}")


def metrics_at(scores: np.ndarray, tp: np.ndarray, n_gt: int, threshold: float) -> dict:
    keep = scores >= threshold
    n_tp, n_fp = int(tp[keep].sum()), int((~tp[keep]).sum())
    p = n_tp / (n_tp + n_fp) if n_tp + n_fp else 0.0
    r = n_tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"threshold": threshold, "precision": p, "recall": r, "f1": f1,
            "tp": n_tp, "fp": n_fp, "fn": n_gt - n_tp}


def recall_by_bin_at(gt_score: np.ndarray, bins: np.ndarray, threshold: float,
                     order: Sequence[str]) -> dict:
    """Recall per GT size bin at a threshold (`gt_score` from `match_image`)."""
    out = {}
    for b in order:
        m = bins == b
        out[b] = {"n": int(m.sum()),
                  "recall": float((gt_score[m] >= threshold).mean()) if m.any() else None}
    return out
