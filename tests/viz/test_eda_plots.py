import cv2
import numpy as np
import pandas as pd

from mtd.viz.eda import make_eda_figures, smallest_targets_grid


def tables(n=40, seed=0):
    rng = np.random.default_rng(seed)
    w, h = rng.uniform(20, 900, n), rng.uniform(10, 300, n)
    boxes = pd.DataFrame({
        "image": [f"{i % 10:06d}.jpg" for i in range(n)], "cls": rng.choice(["a", "b", "c"], n),
        "img_w": 1920, "img_h": 1080, "x1": 10.0, "y1": 10.0, "x2": 10 + w, "y2": 10 + h,
        "w": w, "h": h, "area": w * h, "sqrt_area": np.sqrt(w * h),
        "cx_rel": rng.uniform(0, 1, n), "cy_rel": rng.uniform(0.3, 0.6, n)})
    images = pd.DataFrame({
        "stem": [f"{i:06d}" for i in range(10)], "file": [f"{i:06d}.jpg" for i in range(10)],
        "n_objects": 4, "brightness": rng.uniform(80, 150, 10), "contrast": rng.uniform(30, 60, 10),
        "orig_split": ["train", "val", "test", "test", "train"] * 2,
        "phash": [f"{int(x):016x}" for x in rng.integers(0, 2**62, 10)]})
    return boxes, images


def test_make_eda_figures_writes_every_png(tmp_path):
    boxes, images = tables()
    paths = make_eda_figures(boxes, images, tmp_path, input_sizes=[640, 1280])
    assert len(paths) >= 7
    assert all(p.suffix == ".png" and p.stat().st_size > 0 for p in paths)


def test_smallest_targets_grid_writes_image(tmp_path):
    boxes, _ = tables()
    for f in boxes["image"].unique():
        cv2.imwrite(str(tmp_path / f), np.zeros((1080, 1920, 3), np.uint8))
    out = smallest_targets_grid(boxes, tmp_path, tmp_path / "grid.jpg", n=4)
    assert cv2.imread(str(out)) is not None
