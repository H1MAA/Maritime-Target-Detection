"""EDA figures for a detection dataset (box table + image table from `prepare_voc_dataset`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mtd.data.eda import cross_split_nearest, random_pair_distances  # noqa: E402
from mtd.viz.style import SEQ_BLUE, SERIES, TEXT_2, apply_style  # noqa: E402

SIZE_EDGES = {"tiny | small": 16, "small | medium": 32, "medium | large": 96}  # sqrt(area), px


def _save(fig, out: Path, name: str) -> Path:
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def class_counts(boxes: pd.DataFrame, out: Path) -> Path:
    counts = boxes["cls"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(counts.index, counts.values, color=SERIES[0], height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v:,}  ({v / counts.sum():.0%})", va="center", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("instances")
    ax.set_title(f"Instances per class (n = {counts.sum():,} boxes)")
    return _save(fig, out, "eda_class_counts.png")


def target_size(boxes: pd.DataFrame, out: Path, input_sizes: Sequence[int]) -> Path:
    long_side = boxes[["img_w", "img_h"]].max(axis=1)
    bins = np.logspace(np.log10(4), np.log10(1500), 60)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    series = [("native", 1.0)] + [(f"{s}px input", s / long_side) for s in sorted(input_sizes, reverse=True)]
    for (_, scale), color in zip(series, SERIES):
        ax.hist(boxes["sqrt_area"] * scale, bins=bins, histtype="step", color=color, linewidth=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    for name, x in SIZE_EDGES.items():
        ax.axvline(x, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(x, ax.get_ylim()[1], name + " ", rotation=90, va="top", ha="right", fontsize=8,
                color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlabel("target size  √(w·h)  [px, log scale]")
    ax.set_ylabel("boxes")
    ax.set_title("Target size at native resolution vs after resizing to network input")
    ax.legend([plt.Line2D([], [], color=c) for c in SERIES[:len(series)]], [s[0] for s in series],
              loc="upper right")
    return _save(fig, out, "eda_target_size.png")


def size_by_class(boxes: pd.DataFrame, out: Path) -> Path:
    order = boxes.groupby("cls")["sqrt_area"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.boxplot([boxes.loc[boxes.cls == c, "sqrt_area"] for c in order], orientation="horizontal", widths=0.5,
               tick_labels=list(order), showfliers=True, patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": SERIES[0]},
               medianprops={"color": SERIES[0], "linewidth": 2},
               whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]},
               flierprops={"marker": "o", "markersize": 2, "markerfacecolor": SERIES[0],
                           "markeredgecolor": "none", "alpha": 0.4})
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("target size  √(w·h)  [px, native, log scale]")
    ax.set_title("Target size per class")
    return _save(fig, out, "eda_size_by_class.png")


def box_centers(boxes: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    h = ax.hist2d(boxes["cx_rel"], boxes["cy_rel"], bins=[64, 36], range=[[0, 1], [0, 1]],
                  cmap=SEQ_BLUE, cmin=1)
    ax.invert_yaxis()
    ax.set_aspect(9 / 16)
    ax.grid(False)
    q05, q95 = boxes["cy_rel"].quantile([0.05, 0.95])
    for q in (q05, q95):
        ax.axhline(q, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1)
    ax.text(0.01, q05, " 5th–95th pct of box centres", va="bottom", fontsize=8, color=TEXT_2)
    fig.colorbar(h[3], ax=ax, label="boxes", shrink=0.8)
    ax.set_xlabel("box centre x / image width")
    ax.set_ylabel("box centre y / image height")
    ax.set_title("Where targets appear in the frame")
    return _save(fig, out, "eda_box_centers.png")


def box_shape(boxes: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    hb = ax.hexbin(boxes["w"], boxes["h"], xscale="log", yscale="log", gridsize=40, cmap=SEQ_BLUE,
                   mincnt=1)
    fig.colorbar(hb, ax=ax, label="boxes")
    ax.set_xlabel("box width [px, native]")
    ax.set_ylabel("box height [px, native]")
    ax.set_title(f"Box shape (median w/h = {boxes['w'].div(boxes['h']).median():.1f})")
    return _save(fig, out, "eda_box_shape.png")


def objects_per_image(images: pd.DataFrame, out: Path) -> Path:
    counts = images["n_objects"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(counts.index.astype(str), counts.values, color=SERIES[0], width=0.6)
    for x, v in zip(counts.index.astype(str), counts.values):
        ax.text(x, v, f"{v / counts.sum():.0%}", ha="center", va="bottom", fontsize=9, color=TEXT_2)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("objects in image")
    ax.set_ylabel("images")
    ax.set_title("Objects per image")
    return _save(fig, out, "eda_objects_per_image.png")


def brightness(images: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(images["brightness"], bins=60, color=SERIES[0])
    ax.set_xlabel("mean image luminance [0–255]")
    ax.set_ylabel("images")
    ax.set_title("Illumination spread")
    return _save(fig, out, "eda_brightness.png")


def split_leakage(images: pd.DataFrame, out: Path) -> Path:
    near = cross_split_nearest(images, query=["test"], pool=["train", "val"])
    rand = random_pair_distances(images, n=5000, seed=0)
    # imagehash's pHash thresholds at the median, so each hash has 32 set bits and distances are even.
    bins = np.arange(-1, 44, 2)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for vals, color in [(near, SERIES[0]), (rand, SERIES[1])]:
        weights = np.full(len(vals), 1 / len(vals))
        ax.hist(vals, bins=bins, weights=weights, histtype="step", color=color, linewidth=2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("perceptual-hash Hamming distance (0 = near-identical frame)")
    ax.set_ylabel("share of images / pairs")
    ax.set_title(f"Provided split leaks: {np.mean(near <= 4):.0%} of test images have a "
                 f"near-twin (≤4 bits) in train/val")
    ax.legend([plt.Line2D([], [], color=c) for c in SERIES[:2]],
              ["test → nearest train/val", "random pair"], loc="upper right")
    return _save(fig, out, "eda_split_leakage.png")


def make_eda_figures(boxes: pd.DataFrame, images: pd.DataFrame, out: str | Path,
                     input_sizes: Sequence[int]) -> list[Path]:
    apply_style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return [class_counts(boxes, out), target_size(boxes, out, input_sizes), size_by_class(boxes, out),
            box_centers(boxes, out), box_shape(boxes, out), objects_per_image(images, out),
            brightness(images, out), split_leakage(images, out)]


def smallest_targets_grid(boxes: pd.DataFrame, images_dir: str | Path, out: str | Path,
                          n: int = 12, context: float = 4.0, tile: int = 256) -> Path:
    """Crops around the `n` smallest boxes (with `context`× surrounding area) in a grid.

    The target box is yellow; every other ground-truth box of the same image is cyan, so an
    unboxed vessel in a crop is a missing label.
    """
    tiles = []
    for r in boxes.nsmallest(n, "area").itertuples():
        img = cv2.imread(str(Path(images_dir) / r.image))
        for o in boxes[boxes.image == r.image].itertuples():
            if o.Index != r.Index:
                cv2.rectangle(img, (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2)), (255, 255, 0), 2)
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 255), 2)
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        half = max(r.w, r.h) * context / 2
        x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
        x2, y2 = int(min(cx + half, img.shape[1])), int(min(cy + half, img.shape[0]))
        crop = img[y1:y2, x1:x2].copy()
        crop = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, f"{r.cls} {int(r.w)}x{int(r.h)}px", (4, tile - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
    cols = min(4, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    return out
