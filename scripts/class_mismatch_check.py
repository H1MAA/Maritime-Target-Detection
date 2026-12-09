"""Class-level look at the vessel / non-vessel mismatch: recall per vessel class (SDS boat vs jetski,
MODS ship) and which non-vessel GT class (MODS other/person, SDS swimmer/buoy/life-saving appliance)
the IoU-0.5 false positives sit on. Run from the repo root: uv run python scripts/class_mismatch_check.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from mtd.eval.pr import box_iou, match_image

R = {"v00": "runs/v00_yolo26s_mix_view_full/eval/mix_final_epoch14", "p00": "runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch99",
     "e00": "runs/e00_yolo26s_1280/eval/mix_final_best"}
def xy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
for part, gtf, ves in [("mods", "data/processed/mods/annotations/all.json", {"ship"}),
                       ("sds", "data/processed/seadronessee/annotations/val.json", {"boat", "jetski"})]:
    gt = json.loads(Path(gtf).read_text()); cn = {c["id"]: c["name"] for c in gt["categories"]}
    by = defaultdict(list)
    for a in gt["annotations"]: by[a["image_id"]].append((cn[a["category_id"]], xy(a["bbox"])))
    for run, d in R.items():
        thr = json.loads(Path(f"{d}/metrics.json").read_text())["threshold"]
        dets = defaultdict(list)
        for x in json.loads(Path(f"{d}/predictions_{part}.json").read_text()):
            if x["score"] >= thr: dets[x["image_id"]].append((xy(x["bbox"]), x["score"]))
        fp_on = Counter(); hit = Counter(); tot = Counter()
        for im in gt["images"]:
            i = im["id"]; objs = by[i]
            V = np.array([b for c, b in objs if c in ves], float).reshape(-1, 4)
            vcls = [c for c, b in objs if c in ves]
            D = np.array([b for b, s in dets[i]], float).reshape(-1, 4); S = np.array([s for b, s in dets[i]])
            tp, gs = match_image(V, D, S, 0.5)
            for c, g in zip(vcls, gs): tot[c] += 1; hit[c] += g >= thr
            fps = D[~tp]
            if len(fps):
                vi = box_iou(fps, V) if len(V) else np.zeros((len(fps), 0))
                for k in range(len(fps)):
                    if vi.shape[1] and vi[k].max() >= 0.1: continue
                    best, bc = 0, None
                    for c, b in objs:
                        if c in ves: continue
                        b = np.array([b], float); io = box_iou(fps[k:k+1], b)[0, 0]
                        inter = np.clip(np.minimum(fps[k, 2:], b[0, 2:]) - np.maximum(fps[k, :2], b[0, :2]), 0, None).prod()
                        ioa = inter / max((b[0, 2]-b[0, 0])*(b[0, 3]-b[0, 1]), 1e-9)
                        if (io >= 0.1 or ioa >= 0.5) and max(io, ioa) > best: best, bc = max(io, ioa), c
                    if bc: fp_on[bc] += 1
        print(part, run, "recall by vessel class:", {c: f"{hit[c]/tot[c]:.3f} (n={tot[c]})" for c in tot}, "| FP on non-vessel GT by class:", dict(fp_on))
