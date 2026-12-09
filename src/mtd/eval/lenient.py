"""Matching rules beyond IoU 0.5, image-level confusion and false-positive causes.

Used for MODS, whose ship boxes cover the hull only while SeaShips/SDS-trained models box the whole
vessel (cabin, people, mast): a correct detection there is often the same width but about 2x taller
and fails IoU 0.5. Rules:
- `iou`: plain IoU (any threshold, e.g. 0.3 or 0.1).
- `hull`: the share of the GT box inside the detection (threshold e.g. 0.5), provided the
  detection is about the same width (1-D IoU of the x-extents >= 0.5) and at most `MAX_H_RATIO`
  times taller than the GT. This accepts "same boat, taller box" and rejects one big box over a
  group of boats or a box that merely contains the hull somewhere.
Matching stays greedy by score and one-to-one, as in `mtd.eval.pr.match_image`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mtd.eval.pr import PRCurve, box_iou

MIN_X_IOU = 0.5
MAX_H_RATIO = 4.0


def _inter(dets: np.ndarray, gt: np.ndarray) -> np.ndarray:
    lt = np.maximum(dets[:, None, :2], gt[None, :, :2])
    rb = np.minimum(dets[:, None, 2:], gt[None, :, 2:])
    return np.clip(rb - lt, 0, None).prod(-1)


def pair_similarity(gt: np.ndarray, dets: np.ndarray, rule: str) -> np.ndarray:
    """(n_dets, n_gt) similarity under `rule` ('iou' or 'hull'); boxes are xyxy."""
    gt, dets = np.asarray(gt, float).reshape(-1, 4), np.asarray(dets, float).reshape(-1, 4)
    if rule == "iou":
        return box_iou(dets, gt)
    if rule != "hull":
        raise ValueError(f"unknown matching rule {rule!r}")
    area_g = (gt[:, 2:] - gt[:, :2]).prod(-1)
    ioa_g = np.divide(_inter(dets, gt), area_g[None, :], out=np.zeros((len(dets), len(gt))),
                      where=area_g[None, :] > 0)
    xo = np.clip(np.minimum(dets[:, None, 2], gt[None, :, 2])
                 - np.maximum(dets[:, None, 0], gt[None, :, 0]), 0, None)
    xu = np.maximum(dets[:, None, 2], gt[None, :, 2]) - np.minimum(dets[:, None, 0], gt[None, :, 0])
    x_iou = np.divide(xo, xu, out=np.zeros_like(xo), where=xu > 0)
    h_ratio = (dets[:, 3] - dets[:, 1])[:, None] / np.maximum(gt[:, 3] - gt[:, 1], 1e-9)[None, :]
    return np.where((x_iou >= MIN_X_IOU) & (h_ratio <= MAX_H_RATIO), ioa_g, 0.0)


def match_image_rule(gt: np.ndarray, dets: np.ndarray, scores: np.ndarray, rule: str,
                     thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching under `rule`; same outputs as `mtd.eval.pr.match_image`."""
    tp = np.zeros(len(dets), bool)
    gt_score = np.full(len(gt), -np.inf)
    if len(gt) == 0 or len(dets) == 0:
        return tp, gt_score
    sim = pair_similarity(gt, dets, rule)
    taken = np.zeros(len(gt), bool)
    for d in np.argsort(-scores, kind="stable"):
        cand = np.where(taken, -1.0, sim[d])
        g = int(cand.argmax())
        if cand[g] >= thr:
            taken[g], tp[d], gt_score[g] = True, True, scores[d]
    return tp, gt_score


def ignored_detections(dets: np.ndarray, tp: np.ndarray, ignore: np.ndarray, rule: str,
                       thr: float) -> np.ndarray:
    """Detections to leave out of scoring: not a TP and matching an ignore box (a class outside
    the vessel definition, e.g. SDS jetski or MODS `other`) under the same rule and threshold.
    Several detections may fall on one ignore box (as COCO crowd regions)."""
    tp = np.asarray(tp, bool)
    if len(ignore) == 0 or len(dets) == 0:
        return np.zeros(len(dets), bool)
    return ~tp & (pair_similarity(ignore, dets, rule).max(1) >= thr)


def ap_from_curve(curve: PRCurve) -> float:
    """All-point interpolated AP (VOC 2010+ / COCO-style envelope) from a PR curve."""
    r = np.r_[0.0, curve.recall]
    p = np.r_[1.0 if len(curve.precision) else 0.0, curve.precision]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def image_confusion(n_gt: Sequence[int], n_det: Sequence[int]) -> dict:
    """Image-level confusion: an image is positive if it has a GT vessel, flagged if it has a
    detection at the operating threshold."""
    g, d = np.asarray(n_gt) > 0, np.asarray(n_det) > 0
    return {"tp": int((g & d).sum()), "fn": int((g & ~d).sum()),
            "fp": int((~g & d).sum()), "tn": int((~g & ~d).sum())}


def fp_causes(fps: np.ndarray, vessels: np.ndarray, others: np.ndarray,
              min_iou: float = 0.1) -> list[str]:
    """Cause of each false-positive box: 'localisation' (overlaps a vessel GT at IoU >= min_iou),
    'other_class' (on a non-vessel GT box: IoU >= min_iou, or >= half that box inside it) or
    'background'."""
    fps = np.asarray(fps, float).reshape(-1, 4)
    vessels, others = np.asarray(vessels, float).reshape(-1, 4), np.asarray(others, float).reshape(-1, 4)
    iou_v = box_iou(fps, vessels) if len(vessels) else np.zeros((len(fps), 0))
    iou_o = box_iou(fps, others) if len(others) else np.zeros((len(fps), 0))
    area_o = (others[:, 2:] - others[:, :2]).prod(-1)
    ioa_o = _inter(fps, others) / np.maximum(area_o, 1e-9)[None, :] if len(others) else iou_o
    out = []
    for i in range(len(fps)):
        if iou_v.shape[1] and iou_v[i].max() >= min_iou:
            out.append("localisation")
        elif iou_o.shape[1] and (iou_o[i].max() >= min_iou or ioa_o[i].max() >= 0.5):
            out.append("other_class")
        else:
            out.append("background")
    return out
