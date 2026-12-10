"""Sample images with predictions (deliverable 6) from a scored folder's saved predictions, no
inference: detections at the folder's threshold (orange, with score) and GT vessels (thin cyan) on
random frames, one per recording/video where possible. Several parts give one grid row per part.

    uv run python scripts/render_samples.py --scored runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49 \\
        --part seaships --split test --n 6 --label "YOLO26s-P2"
    uv run python scripts/render_samples.py --scored runs/d01_rfdetr_small_mix_v00/eval/test_final_last_ema \\
        --part seaships sds --n 3 --label "RF-DETR-S" --out reports/samples/grid_test_rfdetr_s.jpg
Writes reports/samples/<part>_<split>_<file>.jpg (not with --out) and a montage (3 per row; default
<part>_<split>_montage.jpg).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.eval.lenient import match_image_rule
from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT, repo_path
from mtd.viz.video import draw_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--part", nargs="+", default=["seaships"], choices=["seaships", "sds", "mods"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-gt", type=int, default=0, help="only frames with at least this many GT vessels")
    ap.add_argument("--pick", default="spread", choices=["spread", "most-missed"],
                    help="spread over the split, or the frames with the most missed vessels (one per sequence)")
    ap.add_argument("--zoom", action="store_true", help="add a zoomed panel of the missed vessels after each frame")
    ap.add_argument("--label", default="YOLO26s-P2", help="model name in each banner")
    ap.add_argument("--out", help="montage path (default reports/samples/<part>_<split>_montage.jpg)")
    args = ap.parse_args()
    tiles = []
    for part in args.part:
        tiles += render_part(args, part)
    h = min(t.shape[0] for t in tiles)
    tiles = [t[:h] for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % min(3, len(tiles)))      # fill the last row
    k = min(3, len(tiles))
    rows = [np.hstack(tiles[i:i + k]) for i in range(0, len(tiles), k)]
    out = repo_path(args.out) if args.out else REPO_ROOT / "reports" / "samples" / f"{args.part[0]}_{args.split}_montage.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", len(tiles), "samples and", out)


def zoom_missed(frame: np.ndarray, img: np.ndarray, gt: np.ndarray, D: list, xyxy) -> np.ndarray:
    """640-wide crop of the annotated frame around the vessels with no detection (IoU >= 0.5)."""
    _, gs = match_image_rule(gt, np.array([xyxy(x["bbox"]) for x in D]).reshape(-1, 4),
                             np.array([x["score"] for x in D]), "iou", 0.5)
    miss = gt[np.isinf(gs)] if np.isinf(gs).any() else gt
    off = frame.shape[0] - img.shape[0]                    # banner strip above the image
    h, w = img.shape[:2]
    cw = min(w, 0.3 * w)                                   # about 3.3x zoom
    ch = cw * (h + off) / w                                # same aspect as the full tiles
    ctr = (miss[:, :2] + miss[:, 2:]) / 2                  # window centred on the densest group of misses
    inside = [(np.abs(ctr[:, 0] - c[0]) < cw / 2) & (np.abs(ctr[:, 1] - c[1]) < ch / 2) for c in ctr]
    best = int(np.argmax([m.sum() for m in inside]))
    cx, cy = ctr[inside[best]].mean(0)
    n_in = int(inside[best].sum())
    X1 = int(np.clip(cx - cw / 2, 0, w - cw))
    Y1 = int(np.clip(cy - ch / 2, 0, h - ch))
    crop = frame[off + Y1:off + Y1 + int(ch), X1:X1 + int(cw)].copy()
    crop = cv2.resize(crop, (640, round(640 * (h + off) / w)), interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop, f"zoom x{w / cw:.1f}: {n_in} of {int(np.isinf(gs).sum())} missed vessels (cyan, no orange box)",
                (8, crop.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return crop


def render_part(args, part: str) -> list[np.ndarray]:
    d = repo_path(args.scored)
    thr = json.loads((d / "metrics.json").read_text())["threshold"]
    gt, img_dir = load_part(part, 1, None, split=args.split)
    dets, anns = defaultdict(list), defaultdict(list)
    for x in json.loads((d / f"predictions_{part}.json").read_text()):
        if x["score"] >= thr:
            dets[x["image_id"]].append(x)
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)
    random.seed(args.seed)
    # spread over the split: n evenly spaced blocks of the (recording-ordered) image list, one random frame each
    xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]  # noqa: E731
    ims = [im for im in gt["images"] if len(anns[im["id"]]) >= args.min_gt]
    if args.pick == "most-missed":
        missed = {}
        for im in ims:
            g = np.array([xyxy(a["bbox"]) for a in anns[im["id"]]]).reshape(-1, 4)
            D = dets[im["id"]]
            _, gs = match_image_rule(g, np.array([xyxy(x["bbox"]) for x in D]).reshape(-1, 4),
                                     np.array([x["score"] for x in D]), "iou", 0.5)
            missed[im["id"]] = int(np.isinf(gs).sum())
        picks, seen = [], set()
        for im in sorted(ims, key=lambda im: -missed[im["id"]]):
            seq = im["file_name"].split("_")[0]
            if seq not in seen:
                picks.append(im)
                seen.add(seq)
            if len(picks) == args.n:
                break
    else:
        picks = [random.choice(ims[i * len(ims) // args.n:(i + 1) * len(ims) // args.n]) for i in range(args.n)]
    out_dir = REPO_ROOT / "reports" / "samples"
    tiles = []
    for im in picks:
        img = cv2.imread(str(img_dir / im["file_name"]))
        D = dets[im["id"]]
        frame = draw_frame(img, np.array([xyxy(x["bbox"]) for x in D]).reshape(-1, 4), np.array([x["score"] for x in D]),
                           gt=np.array([xyxy(a["bbox"]) for a in anns[im["id"]]]).reshape(-1, 4),
                           banner=f"{args.label} | {part} {args.split} {im['file_name']} | thr {thr:.2f} | "
                                  f"{len(D)} det / {len(anns[im['id']])} GT")
        if not args.out:                              # a named grid does not overwrite the per-image stills
            cv2.imwrite(str(out_dir / f"{part}_{args.split}_{Path(im['file_name']).stem}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA))
        if args.zoom:
            tiles += [zoom_missed(frame, img, np.array([xyxy(a["bbox"]) for a in anns[im["id"]]]).reshape(-1, 4), D, xyxy)]
    return tiles


if __name__ == "__main__":
    main()
