"""Per-image error records for the error analysis (deliverable 5, `scripts/analyze_errors.py`).

At the operating threshold, with greedy IoU-0.5 matching (`mtd.eval.lenient.match_image_rule`):
- each false positive gets a cause: `localisation` (on a vessel, box not good enough or a duplicate),
  `other_class` (on a labelled non-vessel such as an SDS swimmer or buoy; the class is kept) or
  `background` (nothing labelled there);
- each missed vessel is `below_threshold` (some detection matches it at a lower score; its best score
  is kept) or `never_proposed` (no matching detection at any saved score).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mtd.eval.lenient import fp_causes, match_image_rule
from mtd.eval.pr import box_iou


def image_errors(vessels: np.ndarray, others: np.ndarray, other_names: Sequence[str],
                 dets: np.ndarray, scores: np.ndarray, thr: float, iou: float = 0.5) -> dict:
    """{'tp': int, 'fp': [{box, score, cause, on_class}], 'fn': [{box, kind, best_score}]}; xyxy."""
    V = np.asarray(vessels, float).reshape(-1, 4)
    O = np.asarray(others, float).reshape(-1, 4)
    D = np.asarray(dets, float).reshape(-1, 4)
    S = np.asarray(scores, float).ravel()
    tp, gs = match_image_rule(V, D, S, "iou", iou)
    out = {"tp": int((tp & (S >= thr)).sum()), "fp": [], "fn": []}
    fp = np.where(~tp & (S >= thr))[0]
    if len(fp):
        causes = fp_causes(D[fp], V, O)
        for k, c in zip(fp, causes):
            on = None
            if c == "other_class":
                ov = box_iou(D[k:k + 1], O)[0]
                inter = (np.clip(np.minimum(D[k, 2], O[:, 2]) - np.maximum(D[k, 0], O[:, 0]), 0, None)
                         * np.clip(np.minimum(D[k, 3], O[:, 3]) - np.maximum(D[k, 1], O[:, 1]), 0, None))
                ioa = inter / np.maximum((O[:, 2:] - O[:, :2]).prod(1), 1e-9)
                on = other_names[int(np.argmax(np.maximum(ov, ioa)))]
            out["fp"].append({"box": D[k].tolist(), "score": float(S[k]), "cause": c, "on_class": on})
    for g, s in zip(V, gs):
        if s >= thr:
            continue
        never = bool(np.isneginf(s))
        out["fn"].append({"box": g.tolist(), "kind": "never_proposed" if never else "below_threshold",
                          "best_score": None if never else float(s)})
    return out


def crop_window(box: Sequence[float], w: int, h: int, scale: float = 3.0,
                min_size: int = 96) -> tuple[int, int, int, int]:
    """Square-ish window around a box: `scale` x its longer side (at least `min_size`), shifted to
    stay inside the image."""
    x1, y1, x2, y2 = box
    side = max(max(x2 - x1, y2 - y1) * scale, min_size)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    wx, wy = min(side, w), min(side, h)
    a = round(min(max(cx - wx / 2, 0), w - wx))
    b = round(min(max(cy - wy / 2, 0), h - wy))
    return a, b, round(a + wx), round(b + wy)
