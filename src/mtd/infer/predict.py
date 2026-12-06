"""Backend-neutral prediction records -> COCO results json."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

# One prediction record per image: (file_name, xyxy (N,4), scores (N,), class ids (N,), 0-based)
Prediction = tuple[str, np.ndarray, np.ndarray, np.ndarray]


def to_coco_results(preds: Iterable[Prediction], images: Sequence[dict],
                    class_agnostic: bool) -> list[dict]:
    ids = {im["file_name"]: im["id"] for im in images}
    out = []
    for file_name, boxes, scores, labels in preds:
        image_id = ids[file_name]
        for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            out.append({"image_id": image_id, "category_id": 1 if class_agnostic else int(c) + 1,
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5)})
    return out
