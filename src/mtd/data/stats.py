"""Per-box and per-image statistics for EDA."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mtd.data.voc import VocRecord

# COCO thresholds (32^2, 96^2) plus a "tiny" bin below 16^2 for far-field targets.
SIZE_BINS = ("tiny", "small", "medium", "large")
_EDGES = (16**2, 32**2, 96**2)


def size_bin(area: float) -> str:
    for name, edge in zip(SIZE_BINS, _EDGES):
        if area < edge:
            return name
    return SIZE_BINS[-1]


def box_table(records: Sequence[VocRecord], input_size: int = 640) -> pd.DataFrame:
    """One row per box. `*_in` columns are sizes after letterbox-resizing the long side to `input_size`."""
    rows = []
    for rec in records:
        scale = input_size / max(rec.width, rec.height)
        for o in rec.objects:
            w, h = o.xmax - o.xmin, o.ymax - o.ymin
            area, area_in = w * h, w * h * scale**2
            rows.append({
                "image": rec.filename, "cls": o.name, "img_w": rec.width, "img_h": rec.height,
                "x1": o.xmin, "y1": o.ymin, "x2": o.xmax, "y2": o.ymax,
                "w": w, "h": h, "area": area, "sqrt_area": float(np.sqrt(max(area, 0))),
                "aspect": w / h if h > 0 else np.nan,
                "cx_rel": (o.xmin + o.xmax) / 2 / rec.width,
                "cy_rel": (o.ymin + o.ymax) / 2 / rec.height,
                "area_in": area_in, "sqrt_area_in": float(np.sqrt(max(area_in, 0))),
                "bin_native": size_bin(area), "bin_in": size_bin(area_in),
            })
    return pd.DataFrame(rows)


def image_intensity_stats(img_bgr: np.ndarray) -> dict[str, float]:
    """Mean luminance (brightness) and its std (global RMS contrast) on a 0-255 scale."""
    gray = img_bgr.astype(np.float64) @ np.array([0.114, 0.587, 0.299])  # BGR -> luma
    return {"brightness": float(gray.mean()), "contrast": float(gray.std())}
