"""Conversion of VOC records to YOLO label lines and COCO json."""

from __future__ import annotations

from collections.abc import Sequence

from mtd.data.voc import VocRecord


def clip_box(x1, y1, x2, y2, w, h):
    """Clamp a corner-format box to the image [0, w] x [0, h]."""
    return max(0, min(x1, w)), max(0, min(y1, h)), max(0, min(x2, w)), max(0, min(y2, h))


def _clipped_boxes(rec: VocRecord, class_names: Sequence[str]):
    """Yield (class_index, x1, y1, x2, y2) for boxes with positive area after clipping."""
    index = {n: i for i, n in enumerate(class_names)}
    for o in rec.objects:
        if o.name not in index:
            raise KeyError(f"unknown class {o.name!r} in {rec.filename}")
        x1, y1, x2, y2 = clip_box(o.xmin, o.ymin, o.xmax, o.ymax, rec.width, rec.height)
        if x2 > x1 and y2 > y1:
            yield index[o.name], x1, y1, x2, y2


def voc_to_yolo_lines(rec: VocRecord, class_names: Sequence[str]) -> list[str]:
    """YOLO format: `cls cx cy w h`, all normalised by image size."""
    W, H = rec.width, rec.height
    return [
        f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
        for c, x1, y1, x2, y2 in _clipped_boxes(rec, class_names)
    ]


def records_to_coco(records: Sequence[VocRecord], class_names: Sequence[str]) -> dict:
    """COCO detection json. Category ids are 1-based; image ids follow record order (1-based)."""
    images, annotations = [], []
    for img_id, rec in enumerate(records, start=1):
        images.append({"id": img_id, "file_name": rec.filename,
                       "width": rec.width, "height": rec.height})
        for c, x1, y1, x2, y2 in _clipped_boxes(rec, class_names):
            w, h = x2 - x1, y2 - y1
            annotations.append({"id": len(annotations) + 1, "image_id": img_id,
                                "category_id": c + 1, "bbox": [x1, y1, w, h],
                                "area": w * h, "iscrowd": 0})
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)],
    }
