"""Exploratory data analysis: figures, smallest-target samples and a markdown summary.

Run after prepare_data.py.
Usage: uv run python scripts/eda.py --config configs/data/seaships.yaml
"""

import argparse
import sys

import numpy as np
import pandas as pd

from mtd.data.eda import cross_split_nearest, random_pair_distances, size_bin_shares
from mtd.utils.config import load_config, repo_path
from mtd.viz.eda import make_eda_figures, smallest_targets_grid


def pct(x: float) -> str:
    return f"{x:.1%}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(repo_path(args.config))
    name, data = cfg["name"], repo_path(cfg["out_dir"])
    sizes = cfg["eda"]["input_sizes"]

    boxes = pd.read_csv(data / "boxes.csv")
    images = pd.read_csv(data / "images.csv", dtype={"stem": str, "orig_split": str}).fillna("")

    figs = make_eda_figures(boxes, images, repo_path(f"reports/figures/eda_{name}"), sizes)
    grid = smallest_targets_grid(boxes, data / "images",
                                 repo_path(f"reports/samples/eda_{name}_smallest_targets.jpg"))

    long_side = int(boxes[["img_w", "img_h"]].max(axis=1).median())
    shares = pd.DataFrame({"native": size_bin_shares(boxes)} |
                          {f"{s}px input": size_bin_shares(boxes, s / long_side) for s in sizes})
    per_class = (boxes.groupby("cls")
                 .agg(instances=("cls", "size"), median_size=("sqrt_area", "median"),
                      p10_size=("sqrt_area", lambda x: x.quantile(0.1)),
                      median_aspect=("aspect", "median"))
                 .sort_values("instances", ascending=False).round(1))
    near = cross_split_nearest(images, ["test"], ["train", "val"])
    rand = random_pair_distances(images)
    q = boxes["sqrt_area"].quantile([0.01, 0.05, 0.1, 0.25, 0.5, 0.75])

    md = [f"# EDA summary — {name}", "",
          f"Images: {len(images):,} · boxes: {len(boxes):,} · classes: {boxes['cls'].nunique()} · "
          f"resolution: {long_side}px long side", "",
          "## Target size  √(w·h)", "",
          "Quantiles at native resolution (px): " +
          ", ".join(f"p{int(k * 100)} = {v:.0f}" for k, v in q.items()), "",
          "Share of boxes per size bin (tiny < 16² ≤ small < 32² ≤ medium < 96² ≤ large):", "",
          shares.map(pct).to_markdown(), "",
          "## Per class", "", per_class.to_markdown(), "",
          "## Position", "",
          f"Box-centre y (fraction of height): p5 = {boxes.cy_rel.quantile(.05):.2f}, "
          f"median = {boxes.cy_rel.median():.2f}, p95 = {boxes.cy_rel.quantile(.95):.2f}", "",
          "## Scene", "",
          f"Objects per image: {images.n_objects.value_counts().sort_index().to_dict()}", "",
          f"Mean luminance: p1 = {images.brightness.quantile(.01):.0f}, "
          f"median = {images.brightness.median():.0f}, p99 = {images.brightness.quantile(.99):.0f}", "",
          "## Provided split (ImageSets/Main) leakage", "",
          f"Split sizes: {images.orig_split.value_counts().to_dict()}", "",
          f"Nearest perceptual-hash distance test → train/val: median = {np.median(near):.0f} bits; "
          f"≤4 bits: {pct(np.mean(near <= 4))}; ≤8 bits: {pct(np.mean(near <= 8))}", "",
          f"Random image pairs: median = {np.median(rand):.0f} bits; p5 = {np.quantile(rand, .05):.0f} bits", "",
          "## Artifacts", ""] + [f"- `{p.relative_to(repo_path('.')).as_posix()}`" for p in figs + [grid]]

    out = repo_path(f"reports/tables/eda_{name}_summary.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
