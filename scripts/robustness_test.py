"""Robustness test (business requirement 3): SeaShips val + SDS val (vessels) under fixed image
perturbations (`src/mtd/augment/perturb.py`: haze, motion blur, sensor noise, JPEG, over/under
exposure), scored at each model's own combined-val threshold (no re-selection). Every image is
decoded once; its clean copy and all perturbed copies go through each model as one batch.

The final model p00 was trained with haze / contrast / blur augmentation; v00 (same data, no P2 head,
15 epochs, default augmentation) is shown for reference only: the two differ in more than the
augmentation (D15 confound).

    uv run python scripts/robustness_test.py
Writes reports/tables/robustness.md and .json, and reports/figures/robustness_examples.jpg.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_epochs import part_metrics

from mtd.augment.perturb import CONDITIONS, perturb
from mtd.engine.ultralytics_backend import predict_kwargs
from mtd.eval.multi import load_part
from mtd.eval.protocol import load_mix_val_threshold
from mtd.utils.config import REPO_ROOT, load_config, repo_path

MODELS = {"p00 ep50 (final)": ("configs/experiments/p00_yolo26s_p2_mix_v00.yaml",
                               "runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt",
                               "runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49"),
          "v00 ep15": ("configs/experiments/v00_yolo26s_mix_view_full.yaml",
                       "runs/v00_yolo26s_mix_view_full/weights/epoch14.pt",
                       "runs/v00_yolo26s_mix_view_full/eval/mix_final_epoch14")}
NAMES = ["clean", *CONDITIONS]


def load_variants(path: Path, seed: int) -> list[np.ndarray]:
    img = cv2.imread(str(path))
    return [perturb(img, n, seed) for n in NAMES]


def example_sheet(path: Path, out: Path, box: list[float] | None = None) -> None:
    """Every condition on one frame, cropped to a third of the frame around `box` (a vessel)."""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    cx, cy = ((box[0] + box[2] / 2), (box[1] + box[3] / 2)) if box else (w / 2, h / 2)
    x0 = int(min(max(cx - w / 6, 0), w - w // 3))
    y0 = int(min(max(cy - h / 6, 0), h - h // 3))
    tiles = []
    for n in NAMES:
        t = cv2.resize(perturb(img, n, 0)[y0:y0 + h // 3, x0:x0 + w // 3], (320, 180))
        cv2.putText(t, n, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--limit", type=int, help="images per part (smoke test)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="reports/tables/robustness")
    args = ap.parse_args()
    from ultralytics import YOLO

    models = {}
    for name, (cfg, w, final) in MODELS.items():
        exp = load_config(repo_path(cfg))
        kw = predict_kwargs(exp, exp["eval"]["imgsz"], exp["eval"].get("conf", 0.001))
        models[name] = (YOLO(str(repo_path(w))), kw, load_mix_val_threshold(repo_path(final)), exp)
    res = {"conditions": NAMES, "thresholds": {m: v[2] for m, v in models.items()}, "rows": {}}
    t0 = time.time()
    for part in ("seaships", "sds"):
        gt, img_dir = load_part(part, 1, args.limit)
        if part == "sds":
            big = max(gt["annotations"], key=lambda x: x["area"] if 32**2 <= x["area"] <= 96**2 else 0)
            im0 = next(i for i in gt["images"] if i["id"] == big["image_id"])
            example_sheet(img_dir / im0["file_name"], REPO_ROOT / "reports" / "figures" / "robustness_examples.jpg",
                          big["bbox"])
        dets = {(m, n): [] for m in models for n in NAMES}
        with ThreadPoolExecutor(args.workers) as pool:
            futs = [pool.submit(load_variants, img_dir / im["file_name"], im["id"]) for im in gt["images"]]
            for k, (im, fut) in enumerate(zip(gt["images"], futs)):
                variants = fut.result()
                futs[k] = None                               # free the decoded frames
                for m, (model, kw, _, _) in models.items():
                    for n, r in zip(NAMES, model.predict(variants, **kw)):
                        b = r.boxes
                        for (x1, y1, x2, y2), s in zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy().tolist()):
                            dets[(m, n)].append({"image_id": im["id"], "category_id": 1, "score": round(s, 5),
                                                 "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]})
                if k % 200 == 0:
                    print(f"{part} {k}/{len(gt['images'])} ({time.time() - t0:.0f} s)", flush=True)
        for m, (_, _, thr, exp) in models.items():
            for n in NAMES:
                row = part_metrics(part, gt, dets[(m, n)], thr, imgsz=exp["eval"]["imgsz"] if part == "sds" else None)
                ev = row  # keys like seaships/AP
                ev[f"{part}/n_images"] = len(gt["images"])
                res["rows"].setdefault(m, {}).setdefault(n, {}).update(ev)
        print(part, "scored", flush=True)
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(to_markdown(res))
    print(to_markdown(res))


def to_markdown(res: dict) -> str:
    cols = [("seaships/AP50", "SS AP50"), ("seaships/R", "SS R"), ("sds/AP50", "SDS AP50"), ("sds/R", "SDS R"),
            ("sds/R_tiny_in", "SDS tiny R"), ("sds/R_small_in", "SDS small R"), ("sds/P", "SDS P")]
    L = ["# Robustness test (`scripts/robustness_test.py`)", "",
         ("SeaShips val + SDS val (vessels), each model at its own combined-val threshold "
          f"({', '.join(f'{m}: {t:.3f}' for m, t in res['thresholds'].items())}). Perturbations: "
          "`src/mtd/augment/perturb.py`; haze_mild is inside p00's training augmentation range, the rest "
          "are not trained on. Δ = change vs clean. SDS sizes at the 1280 input. Example: "
          "`reports/figures/robustness_examples.jpg`."), ""]
    for m, rows in res["rows"].items():
        L += [f"## {m}", "", "| condition | " + " | ".join(c for _, c in cols) + " | Δ SDS tiny R | Δ SS R |",
              "|---" * (len(cols) + 3) + "|"]
        clean = rows["clean"]
        for n in res["conditions"]:
            r = rows[n]
            cells = " | ".join("–" if r.get(k) is None else f"{r[k]:.3f}" for k, _ in cols)
            dt = r["sds/R_tiny_in"] - clean["sds/R_tiny_in"]
            ds = r["seaships/R"] - clean["seaships/R"]
            L.append(f"| {n} | {cells} | {dt:+.3f} | {ds:+.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
