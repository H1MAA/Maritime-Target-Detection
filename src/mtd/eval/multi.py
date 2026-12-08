"""Helpers for scoring one model on several datasets at once (mixed-data runs, D13).

The confidence threshold is selected on the combined val of the parts the model was trained for
(SeaShips + SDS), then every part, plus MODS, is scored at it. Size bins can also be taken at the
network input scale ("what the detector sees"), next to the native-pixel bins of D3.
"""

from __future__ import annotations

import copy
import re
import time
from collections import defaultdict
from pathlib import Path

MODS_STEM = re.compile(r"^(?P<seq>.+)_(?P<frame>\d+)L$")
CKPT = re.compile(r"^epoch(\d+)\.pt$")


def subsample_mods(gt: dict, every: int = 4) -> dict:
    """Every `every`-th frame (by frame number) of each MODS sequence; stems `<seq>_<frame>L`."""
    by_seq = defaultdict(list)
    for im in gt["images"]:
        m = MODS_STEM.match(Path(im["file_name"]).stem)
        if not m:
            raise ValueError(f"not a MODS frame name: {im['file_name']}")
        by_seq[m["seq"]].append((int(m["frame"]), im))
    keep = {im["id"] for frames in by_seq.values()
            for i, (_, im) in enumerate(sorted(frames, key=lambda t: t[0])) if i % every == 0}
    out = copy.deepcopy(gt)
    out["images"] = [im for im in out["images"] if im["id"] in keep]
    out["annotations"] = [a for a in out["annotations"] if a["image_id"] in keep]
    return out


def to_input_scale(gt: dict, dets: list[dict], imgsz: int) -> tuple[dict, list[dict]]:
    """Copies with each image's boxes scaled by imgsz / max(w, h): size bins then count pixels at
    the network input. IoU is scale-invariant, so matching and AP are unchanged."""
    scale = {im["id"]: imgsz / max(im["width"], im["height"]) for im in gt["images"]}
    g = copy.deepcopy(gt)
    for im in g["images"]:
        s = scale[im["id"]]
        im["width"], im["height"] = im["width"] * s, im["height"] * s
    for a in g["annotations"]:
        s = scale[a["image_id"]]
        a["bbox"] = [v * s for v in a["bbox"]]
        a["area"] = a["bbox"][2] * a["bbox"][3]
    d = copy.deepcopy(dets)
    for x in d:
        x["bbox"] = [v * scale[x["image_id"]] for v in x["bbox"]]
    return g, d


def merge_parts(parts: dict[str, tuple[dict, list[dict]]]) -> tuple[dict, list[dict], dict]:
    """One GT/detections pair from several, with image and annotation ids renumbered; returns
    (gt, dets, {new image id: part name})."""
    images, anns, dets, owner = [], [], [], {}
    for name, (gt, dt) in parts.items():
        remap = {}
        for im in gt["images"]:
            new = len(images) + 1
            remap[im["id"]] = new
            owner[new] = name
            images.append({**im, "id": new})
        for a in gt["annotations"]:
            anns.append({**a, "id": len(anns) + 1, "image_id": remap[a["image_id"]]})
        dets += [{**d, "image_id": remap[d["image_id"]]} for d in dt]
    cats = next(iter(parts.values()))[0]["categories"]
    return {"images": images, "annotations": anns, "categories": cats}, dets, owner


def ready_checkpoints(wdir: Path, done: set[int], training: bool,
                      min_age_s: float = 20.0) -> list[tuple[int, Path]]:
    """Per-epoch checkpoints (`epoch<E>.pt`, E 0-based) not scored yet, oldest first. While the
    run is training, a file younger than `min_age_s` may still be being written and is skipped."""
    if not Path(wdir).is_dir():
        return []
    now, out = time.time(), []
    for p in Path(wdir).iterdir():
        m = CKPT.match(p.name)
        if not m or int(m[1]) in done:
            continue
        if training and now - p.stat().st_mtime < min_age_s:
            continue
        out.append((int(m[1]), p))
    return sorted(out)
