"""MODS (Bovcon et al., USV obstacle-detection benchmark) -> our YOLO/COCO layout. Left frames only.

mods.json lists 94 sequences (7 USV sites: kope100-104, stru01-02), each with annotated left frames
`sequences/<seq>/frames/<frameno>L.jpg` (1278x958). Obstacles are COCO boxes [x, y, w, h] of type
ship / person / other; type `negative` marks the USV's own equipment at the frame edge and is
dropped. Frame numbers restart per recording, so stems are `<seq>_<frameno>L`. A frame is
exhaustively annotated if its own `exhaustive` flag says so, else its sequence's; with
`exhaustive_only` the others are left out, since a true detection there could count as a false
positive.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from mtd.data.prepare import write_dataset
from mtd.data.voc import VocObject, VocRecord

META_COLUMNS = ("source", "site", "frame_no", "roll", "pitch", "yaw")
DROPPED_TYPES = ("negative",)


def read_mods_frames(root: str | Path) -> list[dict]:
    """One row per annotated left frame, in mods.json order."""
    root = Path(root)
    seqs = json.loads((root / "mods.json").read_text())["dataset"]["sequences"]
    rows = []
    for s in seqs:
        rel = s["path"].strip("/")  # "<seq>/frames"
        seq = rel.split("/")[0]
        for f in s["frames"]:
            name = f["image_file_name"]
            if not name.endswith("L.jpg"):
                continue
            rows.append({"file": f"{seq}_{name}", "image": root / "sequences" / rel / name,
                         "source": seq, "site": seq.split("-")[0], "frame_no": int(name[:-5]),
                         "exhaustive": bool(f.get("exhaustive", s["exhaustive"])),
                         "roll": f.get("roll"), "pitch": f.get("pitch"), "yaw": f.get("yaw"),
                         "obstacles": f["obstacles"]})
    return rows


def prepare_mods_dataset(root: str | Path, out: str | Path, class_names: Sequence[str],
                         input_size: int = 1280, workers: int = 8,
                         exhaustive_only: bool = True) -> dict:
    rows = read_mods_frames(root)
    unknown = sorted({o["type"] for r in rows for o in r["obstacles"]}
                     - set(class_names) - set(DROPPED_TYPES))
    if unknown:
        raise KeyError(f"classes not in config: {unknown}")

    report = {"n_images": 0, "n_boxes": 0, "boxes_negative_dropped": 0, "boxes_out_of_bounds": 0,
              "boxes_degenerate": 0, "images_without_objects": 0,
              "non_exhaustive_frames_dropped": []}
    kept, records = [], []
    for r in rows:
        if exhaustive_only and not r["exhaustive"]:
            report["non_exhaustive_frames_dropped"].append(Path(r["file"]).stem)
            continue
        with Image.open(r["image"]) as im:  # header only
            w, h = im.size
        objs = []
        for o in r["obstacles"]:
            if o["type"] in DROPPED_TYPES:
                report["boxes_negative_dropped"] += 1
                continue
            x, y, bw, bh = o["bbox"]
            objs.append(VocObject(o["type"], x, y, x + bw, y + bh))
            report["boxes_out_of_bounds"] += x < 0 or y < 0 or x + bw > w or y + bh > h
            report["boxes_degenerate"] += bw <= 0 or bh <= 0
        kept.append(r)
        records.append(VocRecord(r["file"], w, h, objs))
        report["n_images"] += 1
        report["n_boxes"] += len(objs)
        report["images_without_objects"] += not objs

    meta = [{k: r[k] for k in META_COLUMNS} for r in kept]
    write_dataset(records, [r["image"] for r in kept], meta, Path(out), class_names, input_size,
                  workers)
    (Path(out) / "quality_report.json").write_text(json.dumps(report, indent=2))
    return report
