"""SeaShips + SeaDronesSee vessel mixes for joint training (design 2026-12-08, D12/D13).

SDS boxes are cut to vessels (boat, jetski) as class 0, in a label tree of hard-linked images;
other boxes (swimmers, buoys, life-saving appliances) are dropped and their images kept as
background. SDS train frames are chosen by camera view (gimbal pitch) and used either as whole
frames (Ultralytics resizes them to imgsz) or as native-pixel tiles cut to disk. Each mix gets an
Ultralytics dataset.yaml whose train/val are lists of image-list files (SeaShips + SDS).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

# upper pitch bound (degrees below the horizon, inclusive) -> view; F2 in docs/decision_log.md
VIEW_BINS = ((10.0, "horizontal"), (30.0, "low_oblique"), (60.0, "high_oblique"))
STEEP_MAX = 80.0  # (60, 80) steep, >= 80 nadir


def sds_view(pitch: float | None) -> str | None:
    """Camera view of an SDS frame from its gimbal pitch; None when the pitch is unknown."""
    if pitch is None or (isinstance(pitch, float) and math.isnan(pitch)):
        return None
    for hi, name in VIEW_BINS:
        if pitch <= hi:
            return name
    return "steep" if pitch < STEEP_MAX else "nadir"


def filter_yolo_lines(lines: Iterable[str], keep_ids: set[int]) -> list[str]:
    """Keep YOLO label lines of the given classes, remapped to class 0."""
    out = []
    for line in lines:
        parts = line.split()
        if parts and int(parts[0]) in keep_ids:
            out.append(" ".join(["0", *parts[1:]]))
    return out


def crop_boxes(xyxy: np.ndarray, window: tuple[int, int, int, int],
               min_visible: float = 0.5) -> np.ndarray:
    """Boxes (N,4 xyxy, image pixels) seen through `window`, in window coordinates, clipped to
    it; a box is kept when at least `min_visible` of its area lies inside."""
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    x1, y1, x2, y2 = window
    c = np.stack([np.clip(xyxy[:, 0], x1, x2), np.clip(xyxy[:, 1], y1, y2),
                  np.clip(xyxy[:, 2], x1, x2), np.clip(xyxy[:, 3], y1, y2)], 1)
    full = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    vis = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    keep = (vis > 0) & (vis >= min_visible * np.maximum(full, 1e-9))
    return c[keep] - np.array([x1, y1, x1, y1], float)


def _yolo_to_xyxy(lines: list[str], w: int, h: int) -> np.ndarray:
    a = np.array([[float(v) for v in ln.split()[1:5]] for ln in lines], float).reshape(-1, 4)
    return np.stack([(a[:, 0] - a[:, 2] / 2) * w, (a[:, 1] - a[:, 3] / 2) * h,
                     (a[:, 0] + a[:, 2] / 2) * w, (a[:, 1] + a[:, 3] / 2) * h], 1)


def _xyxy_to_yolo(xyxy: np.ndarray, w: int, h: int) -> list[str]:
    return [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} "
            f"{(y2 - y1) / h:.6f}" for x1, y1, x2, y2 in xyxy]


def _link(src: Path, dst: Path) -> None:
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())


def _write_list(path: Path, files: Iterable[Path]) -> int:
    files = [str(Path(f).resolve()) for f in files]
    path.write_text("".join(f + "\n" for f in files), newline="\n")
    return len(files)


def link_vessel_tree(sds_dir: Path, vessel_dir: Path, files: Iterable[str],
                     keep_ids: set[int]) -> None:
    """vessel_dir/images (hard links) + labels (vessels only, class 0) for the given SDS files."""
    (vessel_dir / "images").mkdir(parents=True, exist_ok=True)
    (vessel_dir / "labels").mkdir(parents=True, exist_ok=True)
    for f in files:
        stem = Path(f).stem
        _link(sds_dir / "images" / f, vessel_dir / "images" / f)
        src = sds_dir / "labels" / f"{stem}.txt"
        lines = filter_yolo_lines(src.read_text().splitlines() if src.exists() else [], keep_ids)
        (vessel_dir / "labels" / f"{stem}.txt").write_text(
            "".join(ln + "\n" for ln in lines), newline="\n")


def cut_tiles(image: Path, label: Path, out_dir: Path, size: int, overlap: float,
              min_visible: float) -> list[tuple[Path, int]]:
    """Cut one frame into native-pixel tiles (Ultralytics' tile_windows) with clipped labels.
    Returns (tile path, number of boxes) per tile; empty tiles are kept as background."""
    from ultralytics.data.utils import tile_windows

    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    boxes = _yolo_to_xyxy(label.read_text().splitlines() if label.exists() else [], w, h)
    out = []
    for x1, y1, x2, y2 in tile_windows((h, w), size, overlap):
        name = f"{image.stem}_{x1}_{y1}"
        tile_path = out_dir / "images" / f"{name}.jpg"
        crop = crop_boxes(boxes, (x1, y1, x2, y2), min_visible)
        if not tile_path.exists():
            cv2.imwrite(str(tile_path), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out_dir / "labels" / f"{name}.txt").write_text(
            "".join(ln + "\n" for ln in _xyxy_to_yolo(crop, x2 - x1, y2 - y1)), newline="\n")
        out.append((tile_path, len(crop)))
    return out


def _n_boxes(label: Path) -> int:
    return sum(1 for ln in label.read_text().splitlines() if ln.strip())


def build_mix(cfg: dict) -> dict:
    """Write the vessel tree, the SDS train subset (whole frames or tiles), the image lists and
    dataset.yaml of one mix. Paths in `cfg` are absolute or relative to the working directory."""
    out, vessel_dir = Path(cfg["out_dir"]), Path(cfg["vessel_dir"])
    ss_dir, sds_dir, splits = (Path(cfg[k]) for k in ("seaships_dir", "sds_dir", "sds_splits"))
    out.mkdir(parents=True, exist_ok=True)
    keep_ids, views = set(cfg["sds_vessel_ids"]), set(cfg["sds_views"])

    images = pd.read_csv(sds_dir / "images.csv", dtype={"stem": str})
    images["view"] = [sds_view(p) for p in images.gimbal_pitch_deg]
    by_stem = images.set_index("stem")
    split = {s: splits.joinpath(f"{s}.txt").read_text().split() for s in ("train", "val")}
    train = by_stem.loc[split["train"]]
    train = train[train.view.isin(views)]
    val = by_stem.loc[split["val"]]
    link_vessel_tree(sds_dir, vessel_dir, list(train.file) + list(val.file), keep_ids)

    if cfg["sds_mode"] == "full":
        sds_train = [vessel_dir / "images" / f for f in train.file]
        n_vessels = sum(_n_boxes(vessel_dir / "labels" / f"{Path(f).stem}.txt") for f in train.file)
    elif cfg["sds_mode"] == "tiles":
        tdir = out / "tiles"
        (tdir / "images").mkdir(parents=True, exist_ok=True)
        (tdir / "labels").mkdir(parents=True, exist_ok=True)
        sds_train, n_vessels = [], 0
        for f in train.file:
            for path, n in cut_tiles(vessel_dir / "images" / f,
                                     vessel_dir / "labels" / f"{Path(f).stem}.txt", tdir,
                                     cfg["tile"], cfg["tile_overlap"], cfg["min_visible"]):
                sds_train.append(path)
                n_vessels += n
    else:
        raise ValueError(f"sds_mode must be 'full' or 'tiles', not {cfg['sds_mode']!r}")

    def seaships(s):
        return [ss_dir / ln.strip() for ln in (ss_dir / f"{s}.txt").read_text().splitlines()
                if ln.strip()]

    lists = {"seaships_train": seaships("train"), "sds_train": sds_train,
             "seaships_val": seaships("val"), "sds_val": [vessel_dir / "images" / f for f in val.file]}
    counts = {k: _write_list(out / f"{k}.txt", v) for k, v in lists.items()}
    dataset = {"path": str(out.resolve()),
               "train": [str((out / f"{k}.txt").resolve()) for k in ("seaships_train", "sds_train")],
               "val": [str((out / f"{k}.txt").resolve()) for k in ("seaships_val", "sds_val")],
               "names": {0: "vessel"}}
    (out / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), newline="\n")
    summary = {"name": cfg["name"], "sds_mode": cfg["sds_mode"], "sds_views": sorted(views),
               "sds_frames": len(train), "sds_train_images": counts["sds_train"],
               "sds_train_vessels": int(n_vessels), "seaships_train": counts["seaships_train"],
               "seaships_val": counts["seaships_val"], "sds_val": counts["sds_val"]}
    summary["seaships_share"] = round(
        counts["seaships_train"] / (counts["seaships_train"] + counts["sds_train"]), 3)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
