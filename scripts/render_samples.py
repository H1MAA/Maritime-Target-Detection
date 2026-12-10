"""Sample images with predictions (deliverable 6) from a scored folder's saved predictions, no
inference: detections at the folder's threshold (orange, with score) and GT vessels (thin cyan) on
random frames, one per recording/video where possible.

    uv run python scripts/render_samples.py --scored runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49 \\
        --part seaships --split test --n 6
Writes reports/samples/<part>_<split>_<file>.jpg and a 2x3 montage <part>_<split>_montage.jpg.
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

from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT, repo_path
from mtd.viz.video import draw_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--part", default="seaships", choices=["seaships", "sds"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = repo_path(args.scored)
    thr = json.loads((d / "metrics.json").read_text())["threshold"]
    gt, img_dir = load_part(args.part, 1, None, split=args.split)
    dets, anns = defaultdict(list), defaultdict(list)
    for x in json.loads((d / f"predictions_{args.part}.json").read_text()):
        if x["score"] >= thr:
            dets[x["image_id"]].append(x)
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)
    random.seed(args.seed)
    # spread over the split: n evenly spaced blocks of the (recording-ordered) image list, one random frame each
    ims = gt["images"]
    picks = [random.choice(ims[i * len(ims) // args.n:(i + 1) * len(ims) // args.n]) for i in range(args.n)]
    out_dir = REPO_ROOT / "reports" / "samples"
    tiles = []
    for im in picks:
        img = cv2.imread(str(img_dir / im["file_name"]))
        xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
        D = dets[im["id"]]
        frame = draw_frame(img, np.array([xyxy(x["bbox"]) for x in D]).reshape(-1, 4), np.array([x["score"] for x in D]),
                           gt=np.array([xyxy(a["bbox"]) for a in anns[im["id"]]]).reshape(-1, 4),
                           banner=f"final model p00 ep50 | {args.part} {args.split} {im['file_name']} | thr {thr:.2f} | "
                                  f"{len(D)} det / {len(anns[im['id']])} GT")
        cv2.imwrite(str(out_dir / f"{args.part}_{args.split}_{Path(im['file_name']).stem}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1]))))
    h = min(t.shape[0] for t in tiles)
    tiles = [t[:h] for t in tiles]
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
    cv2.imwrite(str(out_dir / f"{args.part}_{args.split}_montage.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", len(picks), "samples and", out_dir / f"{args.part}_{args.split}_montage.jpg")


if __name__ == "__main__":
    main()
