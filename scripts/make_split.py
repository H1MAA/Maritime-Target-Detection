"""Leakage-safe train/val/test split by recording (camera + timestamp), plus a leakage report.

Run after prepare_data.py and ocr_osd.py.
Usage: uv run python scripts/make_split.py --config configs/data/seaships.yaml
"""

import argparse
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from mtd.data.dedup import hamming_matrix
from mtd.data.osd import fill_by_neighbours, parse_camera, parse_date, parse_time
from mtd.data.split import group_split, min_cross_split_time_gap, recording_groups, temporal_links
from mtd.data.split_io import write_split_files
from mtd.utils.config import load_config, repo_path


def osd_metadata(images: pd.DataFrame, raw: pd.DataFrame, radius: int) -> pd.DataFrame:
    """Camera, date, time and epoch seconds per image (images sorted by id)."""
    raw = raw.set_index("stem").reindex(images.stem).fillna("")
    camera = fill_by_neighbours([parse_camera(t) for t in raw.bottom], radius)
    date = fill_by_neighbours([parse_date(t) for t in raw.top], radius)
    time = [parse_time(t) for t in raw.top]
    secs = [datetime.fromisoformat(f"{d}T{t}").timestamp() if d and t else np.nan
            for d, t in zip(date, time)]
    return pd.DataFrame({"stem": images.stem, "camera": camera, "date": date, "time": time,
                         "seconds": secs})


def nearest(h: np.ndarray, query: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query index: nearest pool index and its Hamming distance."""
    D = np.vstack([hamming_matrix(h[query[i:i + 500]], h[pool]) for i in range(0, len(query), 500)])
    return pool[D.argmin(1)], D.min(1)


def pair_sheet(images, boxes, data, pairs, labels, out, n=6):
    def tile(i):
        f = images.file[i]
        img = cv2.imread(str(data / "images" / f))
        for r in boxes[boxes.image == f].itertuples():
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 255), 4)
        img = cv2.resize(img, (480, 270))
        cv2.putText(img, f"{images.stem[i]} {labels[i]}", (6, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
        return img
    rows = [np.hstack([tile(a), tile(b)]) for a, b in pairs[:n]]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(repo_path(args.config))
    sc, name, data = cfg["split"], cfg["name"], repo_path(cfg["out_dir"])
    splits_dir = repo_path(sc["out_dir"])

    images = (pd.read_csv(data / "images.csv", dtype={"stem": str, "orig_split": str}).fillna("")
              .assign(_id=lambda d: d.stem.astype(int)).sort_values("_id").reset_index(drop=True))
    boxes = pd.read_csv(data / "boxes.csv")
    per_image = boxes.groupby("image")
    box_lists = [[(r.cls, (r.x1, r.y1, r.x2, r.y2)) for r in per_image.get_group(f).itertuples()]
                 if f in per_image.groups else [] for f in images.file]
    labels = [[c for c, _ in bl] for bl in box_lists]  # balance splits on box instances
    h = np.array([int(x, 16) for x in images.phash], dtype=np.uint64)

    meta = osd_metadata(images, pd.read_csv(data / "osd_raw.csv", dtype=str), sc["osd_fill_radius"])
    links = temporal_links(box_lists, h, sc["max_gap"], sc["iou_thr"], sc["hash_thr"])
    cams = [c if isinstance(c, str) else None for c in meta.camera]
    secs = meta.seconds.tolist()
    groups = recording_groups(cams, secs, sc["max_dt"], links)
    split = group_split(groups, labels, sc["ratios"], sc["trials"], sc["seed"])

    write_split_files(data, splits_dir, images.stem.tolist(), split, cfg["classes"])
    meta.assign(group=groups, split=split).drop(columns="seconds").to_csv(
        splits_dir / "osd_metadata.csv", index=False, lineterminator="\n")

    # ---- report -------------------------------------------------------------------------------
    gsize = pd.Series(groups).value_counts()
    sizes = pd.Series(split).value_counts().reindex(["train", "val", "test"])
    cam_table = pd.crosstab(meta.camera.fillna("unread"), split).reindex(
        columns=["train", "val", "test"]).assign(all=lambda d: d.sum(axis=1))
    inst = boxes.merge(pd.DataFrame({"file": images.file, "split": split}), left_on="image",
                       right_on="file")
    cls_share = (inst.groupby("split").cls.value_counts(normalize=True).unstack(0)
                 .reindex(columns=["train", "val", "test"]))
    cls_share["all"] = inst.cls.value_counts(normalize=True)
    tgap = min_cross_split_time_gap(cams, secs, split)
    crossing = [(i, j) for i, j in links if split[i] != split[j]]
    near = sum(abs(secs[i] - secs[j]) <= sc["max_dt"] for i, j in crossing)  # nan -> False

    orig = images.orig_split.to_numpy()
    rows = []
    for tag, s in [("provided (ImageSets)", orig), ("this split", split)]:
        q, p = np.flatnonzero(s == "test"), np.flatnonzero(np.isin(s, ["train", "val"]))
        _, d = nearest(h, q, p)
        rows.append({"split": tag, "test images": f"{len(q):,}",
                     "identical hash (0 bits)": f"{np.mean(d == 0):.1%}",
                     "≤2 bits": f"{np.mean(d <= 2):.1%}", "≤4 bits": f"{np.mean(d <= 4):.1%}"})
    leak = pd.DataFrame(rows).set_index("split")
    q, p = np.flatnonzero(split == "test"), np.flatnonzero(np.isin(split, ["train", "val"]))
    nn, d = nearest(h, q, p)
    sheet = repo_path(f"reports/samples/split_{name}_closest_pairs.jpg")
    pair_sheet(images, boxes, data, [(q[k], nn[k]) for k in np.argsort(d, kind="stable")], split, sheet)

    readable = meta.seconds.notna().mean()
    md = [f"# Split report — {name}", "",
          "**Method.** Each frame's burnt-in overlay (camera name + timestamp) is read with OCR "
          f"(`scripts/ocr_osd.py`); camera and date are smoothed by a ±{sc['osd_fill_radius']}-frame "
          f"majority vote. A *recording group* joins frames of the same camera taken within "
          f"{sc['max_dt']} s of each other (chained). *Continuity links* join frames ≤ "
          f"{sc['max_gap']} ids apart whose ship box carries over (same class, IoU ≥ "
          f"{sc['iou_thr']}) or whose background pHash differs by ≤ {sc['hash_thr']} bits. A link "
          f"between two timed frames merges their recordings only if their times agree (≤ "
          f"{sc['max_dt']} s; this repairs misread camera names); frames without a confirmed time "
          f"join the one recording they share the most links with. Links never override the "
          f"clock: a fixed camera's background looks alike on every day. Whole groups are "
          f"assigned to splits by a {sc['trials']}-trial search + local refinement for split size "
          f"and per-class instance balance (seed {sc['seed']}).", "",
          f"Timestamp readable for **{readable:.1%}** of images; per-image metadata in "
          f"`{(splits_dir / 'osd_metadata.csv').relative_to(repo_path('.')).as_posix()}`.", "",
          "## Sizes", "", sizes.to_frame("images").to_markdown(), "",
          f"Recording groups: {len(gsize):,} (median {gsize.median():.0f} images, "
          f"p90 {gsize.quantile(.9):.0f}, max {gsize.max()}).", "",
          f"**Leakage checks.** Smallest time gap between two frames of the same camera in "
          f"different splits: **{tgap:.0f} s** (> {sc['max_dt']} s by construction). Continuity "
          f"links crossing splits whose timestamps are ≤ {sc['max_dt']} s apart (any camera "
          f"reading): **{near}**. The other {len(crossing) - near} crossing links (of "
          f"{len(links):,}) join frames the clock puts on different passages, or frames without a "
          f"time.", "",
          "## Images per camera", "", cam_table.to_markdown(), "",
          "## Class share of instances", "", cls_share.map(lambda x: f"{x:.1%}").to_markdown(), "",
          "## Residual similarity: test image → nearest train/val image (pHash)", "",
          leak.to_markdown(), "",
          "pHash mostly encodes the fixed camera background, so low distances remain between "
          "different passages filmed by the same camera; see "
          f"`{sheet.relative_to(repo_path('.')).as_posix()}` (closest pairs, test left).", ""]
    out = repo_path(f"reports/tables/split_{name}.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
