"""SeaDronesSee (Hugging Face mirror dronefreak/SeaDronesSee) -> our YOLO/COCO layout.

The mirror ships data/images/{train,val}/shard_*/ with one metadata.jsonl per shard: file name,
drone, source video, frame number, altitude, gimbal pitch and absolute COCO boxes [x, y, w, h] with
category names. Its official test split has no labels and is not used. Image sizes come from the
JPEG headers (the metadata has none); boxes are clipped to the image like SeaShips'.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from mtd.data.prepare import write_dataset
from mtd.data.voc import VocObject, VocRecord

META_COLUMNS = ("orig_split", "drone", "source", "frame_no", "altitude_m", "gimbal_pitch_deg")


def read_sds_metadata(root: str | Path) -> list[dict]:
    """One row per image, in (split, shard, file) order."""
    rows = []
    for split in ("train", "val"):
        for meta in sorted((Path(root) / "data" / "images" / split).glob("*/metadata.jsonl")):
            for line in meta.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rows.append({"file": r["file_name"], "image": meta.parent / r["file_name"],
                             "orig_split": split, "drone": r.get("drone"),
                             "source": r.get("source"), "frame_no": r.get("frame_no"),
                             "altitude_m": r.get("altitude_m"),
                             "gimbal_pitch_deg": r.get("gimbal_pitch_deg"),
                             "boxes": r["objects"]["bbox"], "categories": r["objects"]["category"]})
    return rows


def prepare_sds_dataset(root: str | Path, out: str | Path, class_names: Sequence[str],
                        input_size: int = 1280, workers: int = 8) -> dict:
    rows = read_sds_metadata(root)
    unknown = sorted({c for r in rows for c in r["categories"]} - set(class_names))
    if unknown:
        raise KeyError(f"classes not in config: {unknown}")

    records, report = [], {"n_images": 0, "n_boxes": 0, "boxes_out_of_bounds": 0,
                           "boxes_degenerate": 0, "images_without_objects": 0}
    for r in rows:
        with Image.open(r["image"]) as im:  # header only
            w, h = im.size
        objs = []
        for (x, y, bw, bh), c in zip(r["boxes"], r["categories"]):
            objs.append(VocObject(c, x, y, x + bw, y + bh))
            report["boxes_out_of_bounds"] += x < 0 or y < 0 or x + bw > w or y + bh > h
            report["boxes_degenerate"] += bw <= 0 or bh <= 0
        records.append(VocRecord(r["file"], w, h, objs))
        report["n_images"] += 1
        report["n_boxes"] += len(objs)
        report["images_without_objects"] += not objs

    meta = [{k: r[k] for k in META_COLUMNS} for r in rows]
    write_dataset(records, [r["image"] for r in rows], meta, Path(out), class_names, input_size,
                  workers)
    (Path(out) / "quality_report.json").write_text(json.dumps(report, indent=2))
    return report
