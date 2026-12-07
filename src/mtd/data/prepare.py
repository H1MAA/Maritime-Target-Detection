"""Turn a VOC-format dataset into YOLO labels + COCO json + EDA tables."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image
from tqdm import tqdm

from mtd.data.convert import records_to_coco, voc_to_yolo_lines
from mtd.data.dedup import phash64
from mtd.data.stats import box_table, image_intensity_stats
from mtd.data.voc import VocRecord, parse_voc


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # same volume: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def _original_splits(root: Path) -> dict[str, str]:
    """stem -> split name from ImageSets/Main/{train,val,test}.txt (trainval is the union, skipped)."""
    out = {}
    for split in ("train", "val", "test"):
        f = root / "ImageSets" / "Main" / f"{split}.txt"
        if f.exists():
            out.update({s.strip(): split for s in f.read_text().split() if s.strip()})
    return out


def _image_stats(path: Path) -> dict:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)  # 1/4 res is plenty for global stats
    stats = image_intensity_stats(img)
    stats["phash"] = f"{phash64(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)):016x}"
    return stats


def prepare_voc_dataset(root: str | Path, out: str | Path, class_names: Sequence[str],
                        input_size: int = 640, workers: int = 8) -> dict:
    root, out = Path(root), Path(out)
    for d in ("images", "labels", "annotations"):
        (out / d).mkdir(parents=True, exist_ok=True)
    splits = _original_splits(root)
    xml_paths = sorted((root / "Annotations").glob("*.xml"))

    records: list[VocRecord] = []
    report = {"n_images": 0, "n_boxes": 0, "boxes_out_of_bounds": 0, "boxes_degenerate": 0,
              "images_without_objects": [], "xml_size_mismatch": [], "unknown_classes": []}
    for xp in xml_paths:
        rec = parse_voc(xp)
        img_path = root / "JPEGImages" / f"{xp.stem}.jpg"
        with Image.open(img_path) as im:  # header only; real size wins over the XML
            w, h = im.size
        if (w, h) != (rec.width, rec.height):
            report["xml_size_mismatch"].append(xp.stem)
            rec = replace(rec, width=w, height=h)
        rec = replace(rec, filename=img_path.name)
        records.append(rec)

        report["n_images"] += 1
        report["n_boxes"] += len(rec.objects)
        if not rec.objects:
            report["images_without_objects"].append(xp.stem)
        for o in rec.objects:
            if o.xmin < 0 or o.ymin < 0 or o.xmax > w or o.ymax > h:
                report["boxes_out_of_bounds"] += 1
            if o.xmax <= o.xmin or o.ymax <= o.ymin:
                report["boxes_degenerate"] += 1
            if o.name not in class_names and o.name not in report["unknown_classes"]:
                report["unknown_classes"].append(o.name)
    if report["unknown_classes"]:
        raise KeyError(f"classes not in config: {report['unknown_classes']}")

    meta = [{"orig_split": splits.get(Path(r.filename).stem, "")} for r in records]
    write_dataset(records, [root / "JPEGImages" / r.filename for r in records], meta, out,
                  class_names, input_size, workers)

    (out / "quality_report.json").write_text(json.dumps(report, indent=2))
    return report


def write_dataset(records: Sequence[VocRecord], sources: Sequence[Path], meta: Sequence[dict],
                  out: Path, class_names: Sequence[str], input_size: int = 640,
                  workers: int = 8) -> None:
    """Shared output of every dataset: images/ (hardlinks), labels/ (YOLO), annotations/all.json
    (COCO), images.csv (per-image size, metadata, brightness/contrast, pHash) and boxes.csv."""
    out = Path(out)
    for d in ("images", "labels", "annotations"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for rec, src in zip(records, sources):
        stem = Path(rec.filename).stem
        _link_or_copy(src, out / "images" / rec.filename)
        lines = voc_to_yolo_lines(rec, class_names)
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    (out / "annotations" / "all.json").write_text(json.dumps(records_to_coco(records, class_names)))

    paths = [out / "images" / r.filename for r in records]
    with ThreadPoolExecutor(workers) as pool:
        img_stats = list(tqdm(pool.map(_image_stats, paths), total=len(paths), desc="image stats"))
    images = pd.DataFrame([
        {"stem": Path(r.filename).stem, "file": r.filename, "width": r.width, "height": r.height,
         "n_objects": len(r.objects), **m, **st}
        for r, m, st in zip(records, meta, img_stats)
    ])
    images.to_csv(out / "images.csv", index=False)
    box_table(records, input_size=input_size).to_csv(out / "boxes.csv", index=False)
