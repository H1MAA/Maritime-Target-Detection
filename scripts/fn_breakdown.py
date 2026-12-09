"""Which MODS ships are missed, and are they different from the ones found?

For each run's saved MODS predictions at its own val threshold, every GT ship is marked found / missed
under IoU 0.5, IoU 0.3 and the hull rule (src/mtd/eval/lenient.py). The ships missed under BOTH
lenient rules (hull and IoU 0.3: not a box-convention miss) are broken down by:
- size at the 1280 input (tiny < 16, small 16-32, medium 32-96, large > 96 px, sqrt area);
- crowding: another ship box within half this box's width (left/right) and overlapping it in height;
- overlap: another ship box covering >= 30% of this one (occluded / packed side by side);
- touching the frame edge (cut off);
- scene: the MODS sequence (kope103 is one marina with 54% of all ships);
- whether the run proposed it below the threshold or never at all (either lenient rule, any score).
Recall in each group is compared with the COCO-pretrained `boat` class (no fine-tuning, R5) on every
4th frame, when its predictions are given, to show which groups our fine-tuning lost.

    uv run python scripts/fn_breakdown.py --coco <coco_boat_mods.json>:0.39990234375
Writes reports/tables/mods_fn_breakdown.md and .json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matching_check import RUNS, load_gt, size_bin, xyxy

from mtd.eval.lenient import match_image_rule
from mtd.eval.multi import MODS_STEM, subsample_mods, to_input_scale
from mtd.utils.config import REPO_ROOT

SEQ_GROUP = re.compile(r"^(kope\d+)")


def ship_table(gt: dict, vessel_ids: set) -> list[dict]:
    """One row per GT ship (1280 input scale) with its context attributes."""
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in vessel_ids:
            by_img[a["image_id"]].append(xyxy(a["bbox"]))
    rows = []
    for im in gt["images"]:
        B = np.array(by_img[im["id"]], float).reshape(-1, 4)
        m = MODS_STEM.match(Path(im["file_name"]).stem)
        seq = m["seq"] if m else "?"
        g = SEQ_GROUP.match(seq)
        for k, b in enumerate(B):
            w, h = b[2] - b[0], b[3] - b[1]
            others = np.delete(B, k, 0)
            crowded = overlap = False
            if len(others):
                gap = np.maximum(others[:, 0] - b[2], b[0] - others[:, 2])     # horizontal gap
                v_ov = np.minimum(others[:, 3], b[3]) - np.maximum(others[:, 1], b[1])
                crowded = bool(((gap < 0.5 * w) & (v_ov > 0)).any())
                ix = np.clip(np.minimum(others[:, 2], b[2]) - np.maximum(others[:, 0], b[0]), 0, None)
                iy = np.clip(np.minimum(others[:, 3], b[3]) - np.maximum(others[:, 1], b[1]), 0, None)
                overlap = bool((ix * iy >= 0.3 * w * h).any())
            edge = b[0] <= 1 or b[1] <= 1 or b[2] >= im["width"] - 1 or b[3] >= im["height"] - 1
            rows.append({"image_id": im["id"], "k": k, "box": b, "seq": seq,
                         "scene": g[1] if g else seq, "size": size_bin(float(np.sqrt(w * h))),
                         "crowded": crowded, "overlap": overlap, "edge": bool(edge)})
    return rows


def found_flags(gt: dict, vessel_ids: set, dets: list[dict], thr: float) -> dict[str, np.ndarray]:
    """Per GT ship (ship_table order): found at the threshold under each rule, and its best
    score under either lenient rule at any confidence (-inf: never proposed)."""
    by_img_gt, by_img_d = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in vessel_ids:
            by_img_gt[a["image_id"]].append(xyxy(a["bbox"]))
    for d in dets:
        by_img_d[d["image_id"]].append((xyxy(d["bbox"]), d["score"]))
    out = {"iou0.5": [], "iou0.3": [], "hull": [], "best": []}
    for im in gt["images"]:
        G = np.array(by_img_gt[im["id"]], float).reshape(-1, 4)
        D = np.array([b for b, _ in by_img_d[im["id"]]], float).reshape(-1, 4)
        S = np.array([s for _, s in by_img_d[im["id"]]], float)
        gss = {}
        for name, rule, t in (("iou0.5", "iou", 0.5), ("iou0.3", "iou", 0.3), ("hull", "hull", 0.5)):
            _, gss[name] = match_image_rule(G, D, S, rule, t)
            out[name].append(gss[name] >= thr)
        out["best"].append(np.maximum(gss["iou0.3"], gss["hull"]))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def group_recall(rows, found, keys) -> dict:
    res = {}
    for key in keys:
        vals = defaultdict(list)
        for r, f in zip(rows, found):
            vals[str(r[key])].append(f)
        res[key] = {v: (len(x), float(np.mean(x))) for v, x in sorted(vals.items())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["v00", "p00"])
    ap.add_argument("--coco", help="<COCO boat MODS predictions json>:<threshold> (every 4th frame)")
    ap.add_argument("--out", default="reports/tables/mods_fn_breakdown")
    args = ap.parse_args()

    gt, vids, _ = load_gt("mods", 1)
    keys = ("size", "crowded", "overlap", "edge", "scene")
    res = {"runs": {}}
    for every in (1, 4):
        g = gt if every == 1 else subsample_mods(gt, every)
        g_in, _ = to_input_scale(g, [], 1280)
        rows = ship_table(g_in, vids)
        keep = {im["id"] for im in g["images"]}
        tag = "all" if every == 1 else "every4"
        res[f"n_ships_{tag}"] = len(rows)
        res[f"share_{tag}"] = group_recall(rows, np.ones(len(rows)), keys)
        for run in args.runs:
            d = REPO_ROOT / RUNS[run]
            thr = json.loads((d / "metrics.json").read_text())["threshold"]
            dets = [x for x in json.loads((d / "predictions_mods.json").read_text())
                    if x["image_id"] in keep]
            _, dets = to_input_scale(g, dets, 1280)
            f = found_flags(g_in, vids, dets, thr)
            missed = ~f["hull"] & ~f["iou0.3"]
            r = res["runs"].setdefault(run, {})
            r[tag] = {"n_missed_lenient": int(missed.sum()),
                      "missed_never_proposed": int((missed & np.isneginf(f["best"])).sum()),
                      "recall_lenient": group_recall(rows, ~missed, keys),
                      "missed_share": group_recall([x for x, m in zip(rows, missed) if m],
                                                   np.ones(int(missed.sum())), keys)}
            print(run, tag, "done", flush=True)
        if every == 4 and args.coco:
            path, thr = args.coco.rsplit(":", 1)
            dets = [x for x in json.loads(Path(path).read_text()) if x["image_id"] in keep]
            _, dets = to_input_scale(g, dets, 1280)
            f = found_flags(g_in, vids, dets, float(thr))
            res["runs"].setdefault("coco_boat", {})["every4"] = {
                "recall_lenient": group_recall(rows, f["hull"] | f["iou0.3"], keys)}
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(to_markdown(res))
    print(to_markdown(res))


def to_markdown(res: dict) -> str:
    L = ["# Missed MODS ships: who are they? (`scripts/fn_breakdown.py`)", "",
         ("Missed = not found at the run's val threshold under the hull rule NOR IoU 0.3 (so not a "
          "box-convention miss). Recall = share found under either lenient rule. Sizes at the 1280 "
          "input. COCO boat = pretrained YOLO26s `boat` class, no fine-tuning, every 4th frame."), ""]
    runs = res["runs"]
    for key in ("size", "crowded", "overlap", "edge", "scene"):
        groups = list(res["share_all"][key])
        L += [f"## {key}", "", "| group | ships (all frames) | " + " | ".join(
            f"{r} recall | {r} share of misses" for r in runs if "all" in runs[r])
            + " | every 4th: " + " | ".join(f"{r} recall" for r in runs) + " |",
            "|---" * (2 + 2 * sum("all" in runs[r] for r in runs) + len(runs)) + "|"]
        for grp in groups:
            n = res["share_all"][key][grp][0]
            cells = [grp, str(n)]
            for r in runs:
                if "all" in runs[r]:
                    rec = runs[r]["all"]["recall_lenient"][key].get(grp, (0, float("nan")))[1]
                    ms = runs[r]["all"]["missed_share"][key].get(grp, (0, 0))[0]
                    cells += [f"{rec:.3f}", f"{ms / max(runs[r]['all']['n_missed_lenient'], 1):.2f}"]
            for r in runs:
                rec = runs[r]["every4"]["recall_lenient"][key].get(grp, (0, float("nan")))[1]
                cells.append(f"{rec:.3f}")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    for r in runs:
        if "all" in runs[r]:
            a = runs[r]["all"]
            L.append(f"- {r}: {a['n_missed_lenient']} of {res['n_ships_all']} ships missed under both "
                     f"lenient rules; {a['missed_never_proposed']} of them never proposed at any score.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
