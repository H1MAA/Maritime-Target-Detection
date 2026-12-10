"""Error analysis (deliverable 5): false positives and missed vessels of one scored model on SeaShips
and SDS, as counts and crop sheets.

Reads a scored folder (`runs/<run>/eval/test_final_<ckpt>` or `mix_final_<ckpt>`): its
predictions_<part>.json and its threshold (selected on val). Per part, with every GT class kept so
false positives on SDS swimmers / buoys are named (`src/mtd/eval/errors.py`):
- FP by cause (localisation / other_class with the class / background) and FN by kind
  (below the threshold / never proposed) and by size (native sqrt(area); SDS also at the 1280 input);
- crop sheets of random FPs and FNs (seed 0): the error box thick red, other detections at the
  threshold orange, GT vessels cyan, non-vessel GT yellow; label = cause or kind, score, size;
- a CSV of every error for manual tagging.

    uv run python scripts/analyze_errors.py --scored runs/p00_yolo26s_p2_mix_v00/eval/test_final_epoch49 --split test
Writes reports/figures/errors/<part>_<split>_{fp,fn}.jpg, reports/tables/errors_<split>.md and
reports/tables/errors_<part>_<split>.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.data.stats import size_bin
from mtd.eval.errors import crop_window, image_errors
from mtd.eval.multi import PARTS, part_gt_file
from mtd.utils.config import REPO_ROOT, load_config, repo_path

RED, ORANGE, CYAN, YELLOW = (40, 40, 230), (48, 114, 244), (230, 200, 0), (0, 220, 255)
BINS = ("tiny", "small", "medium", "large")


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def collect(part: str, split: str, preds: list, thr: float, imgsz: int) -> tuple[list, dict]:
    cfg_path, _, vessel_names = PARTS[part]
    root = repo_path(load_config(repo_path(cfg_path))["out_dir"])
    gt = json.loads((root / "annotations" / part_gt_file(part, split)).read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    vessel = set(vessel_names or names.values())
    anns, dets = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)
    for d in preds:
        dets[d["image_id"]].append(d)
    recs, n_tp = [], 0
    for im in gt["images"]:
        a = anns[im["id"]]
        V = [xyxy(x["bbox"]) for x in a if names[x["category_id"]] in vessel]
        O = [(xyxy(x["bbox"]), names[x["category_id"]]) for x in a if names[x["category_id"]] not in vessel]
        D = dets[im["id"]]
        e = image_errors(np.array(V), np.array([b for b, _ in O]), [n for _, n in O],
                         np.array([xyxy(d["bbox"]) for d in D]), np.array([d["score"] for d in D]), thr)
        n_tp += e["tp"]
        scale = imgsz / max(im["width"], im["height"])
        ctx = {"file": str(root / "images" / im["file_name"]), "w": im["width"], "h": im["height"],
               "vessels": V, "others": [b for b, _ in O],
               "dets": [xyxy(d["bbox"]) for d in D if d["score"] >= thr]}
        for f in e["fp"]:
            recs.append({"type": "fp", **f, **ctx})
        for f in e["fn"]:
            b = f["box"]
            area = (b[2] - b[0]) * (b[3] - b[1])
            recs.append({"type": "fn", **f, **ctx, "size": size_bin(area),
                         "size_in": size_bin(area * scale**2)})
    return recs, {"n_images": len(gt["images"]), "tp": n_tp}


def sheet(recs: list, path: Path, n: int, cols: int = 6, cell: int = 220) -> int:
    random.seed(0)
    pick = random.sample(recs, min(n, len(recs)))
    tiles = []
    for r in pick:
        img = cv2.imread(r["file"])
        for b in r["vessels"]:
            cv2.rectangle(img, *_pts(b), CYAN, 1)
        for b in r["others"]:
            cv2.rectangle(img, *_pts(b), YELLOW, 1)
        for b in r["dets"]:
            cv2.rectangle(img, *_pts(b), ORANGE, 1)
        cv2.rectangle(img, *_pts(r["box"]), RED, 2)
        x1, y1, x2, y2 = crop_window(r["box"], r["w"], r["h"], scale=3.0, min_size=96)
        c = cv2.resize(img[y1:y2, x1:x2], (cell, cell), interpolation=cv2.INTER_AREA)
        if r["type"] == "fp":
            label = f"{r['on_class'] or r['cause']} {r['score']:.2f}"
        else:
            s = "never" if r["best_score"] is None else f"best {r['best_score']:.2f}"
            label = f"{r['size']} {s}"
        cv2.rectangle(c, (0, 0), (cell, 16), (0, 0, 0), -1)
        cv2.putText(c, f"{Path(r['file']).stem} {label}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    if not tiles:
        return 0
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(pick)


def _pts(b):
    return (round(b[0]), round(b[1])), (round(b[2]), round(b[3]))


def summary(part: str, recs: list, info: dict) -> list[str]:
    fp = [r for r in recs if r["type"] == "fp"]
    fn = [r for r in recs if r["type"] == "fn"]
    cause = Counter(r["on_class"] or r["cause"] for r in fp)
    L = [f"## {part}", "",
         (f"{info['n_images']} images · TP {info['tp']} · FP {len(fp)} ({len(fp) / info['n_images']:.2f} per image) "
         f"· FN {len(fn)}"), "",
         "**False positives by cause:** " + ", ".join(f"{k} {v} ({v / max(len(fp), 1):.0%})"
                                                      for k, v in cause.most_common()), ""]
    key = "size_in" if part == "sds" else "size"
    L += [f"**Missed vessels by size ({'1280 input' if key == 'size_in' else 'native'}) and kind:**", "",
          "| size | missed | below threshold | never proposed | median best score (below thr) |",
          "|---|---|---|---|---|"]
    for b in BINS:
        x = [r for r in fn if r[key] == b]
        if not x:
            continue
        below = [r["best_score"] for r in x if r["kind"] == "below_threshold"]
        med = f"{np.median(below):.2f}" if below else "–"
        L.append(f"| {b} | {len(x)} | {len(below)} | {len(x) - len(below)} | {med} |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scored", required=True, help="folder with metrics.json + predictions_<part>.json")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--parts", nargs="+", default=["seaships", "sds"])
    ap.add_argument("--n", type=int, default=30, help="crops per sheet")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    d = repo_path(args.scored)
    thr = json.loads((d / "metrics.json").read_text())["threshold"]
    L = [f"# Error analysis ({args.split}, `scripts/analyze_errors.py`)", "",
         (f"`{d.relative_to(REPO_ROOT)}` at threshold {thr:.3f} (selected on val), IoU 0.5. Sheets: "
          f"`reports/figures/errors/<part>_{args.split}_{{fp,fn}}.jpg` (random {args.n}, seed 0)."), ""]
    for part in args.parts:
        recs, info = collect(part, args.split, json.loads((d / f"predictions_{part}.json").read_text()),
                             thr, args.imgsz)
        fig = REPO_ROOT / "reports" / "figures" / "errors"
        for t in ("fp", "fn"):
            sheet([r for r in recs if r["type"] == t], fig / f"{part}_{args.split}_{t}.jpg", args.n)
        with open(REPO_ROOT / "reports" / "tables" / f"errors_{part}_{args.split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["type", "image", "x1", "y1", "x2", "y2", "score_or_best", "cause_or_kind", "on_class", "size"])
            for r in recs:
                s = r.get("score", r.get("best_score"))
                w.writerow([r["type"], Path(r["file"]).name, *[round(v, 1) for v in r["box"]],
                            "" if s is None else round(s, 3), r.get("cause", r.get("kind")),
                            r.get("on_class") or "", r.get("size", "")])
        L += summary(part, recs, info)
        print(part, "done", flush=True)
    out = REPO_ROOT / "reports" / "tables" / f"errors_{args.split}.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
