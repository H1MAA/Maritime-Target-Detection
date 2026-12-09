"""How much of the MODS (and SDS) score is the matching rule, and which way do the errors lean?

For each run's saved final predictions (runs/<run>/eval/mix_final_*/predictions_{mods,sds}.json)
and its own combined-val threshold:
- AP and P/R/F1/TP/FP/FN at the threshold under IoU 0.5 / 0.3 / 0.2 / 0.1 and the `hull` rule
  (src/mtd/eval/lenient.py: >= 50% of the GT inside a detection of about the same width, at most
  4x taller - MODS boxes the hull only);
- recall by size at the 1280 input;
- image-level TP/FN/FP/TN (does a frame with / without vessels get flagged?);
- the cause of each false positive (box on a vessel but failing the rule, on a non-vessel GT box
  such as a MODS buoy/person or an SDS swimmer/buoy, or on background) and whether each missed
  vessel was proposed below the threshold or never proposed.
Nothing is selected here: thresholds come from each run's metrics.json (SeaShips + SDS val).

    uv run python scripts/matching_check.py
    uv run python scripts/matching_check.py --extra coco_boat=<preds_mods.json>:0.3999 --mods-every 4
    uv run python scripts/matching_check.py --ignore-variants   # MODS other / SDS jetski ignored
Writes reports/tables/matching_check.md and .json (_ignore.md/.json with --ignore-variants).
An ignore region removes the detections matching it (same rule) from scoring: neither TP nor FP.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.eval.lenient import (
    ap_from_curve,
    fp_causes,
    ignored_detections,
    image_confusion,
    match_image_rule,
)
from mtd.eval.multi import PARTS, subsample_mods, to_input_scale
from mtd.eval.pr import metrics_at, pr_curve
from mtd.utils.config import REPO_ROOT, load_config, repo_path

RUNS = {"e00": "runs/e00_yolo26s_1280/eval/mix_final_best",
        "v00": "runs/v00_yolo26s_mix_view_full/eval/mix_final_epoch14",
        "p00": "runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch99"}
RULES = [("iou", 0.5), ("iou", 0.3), ("iou", 0.2), ("iou", 0.1), ("hull", 0.5)]
BINS = ("tiny", "small", "medium", "large")
# --ignore-variants: (part, vessel classes, classes whose boxes become ignore regions)
VARIANTS = {"mods, other ignored": ("mods", ["ship"], ["other"]),
            "sds, boat only (jetski ignored)": ("sds", ["boat"], ["jetski"])}


def size_bin(s: float) -> str:
    return "tiny" if s < 16 else "small" if s < 32 else "medium" if s < 96 else "large"


def xyxy(b) -> list[float]:
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def load_gt(part: str, every: int, vessels=None, ignore=()):
    """Full GT (all classes) of a part with the ids of its vessel classes (default: the part's
    vessel definition) and of the classes to ignore."""
    cfg_path, gt_file, vessel_names = PARTS[part]
    vessel_names = vessels or vessel_names
    root = repo_path(load_config(repo_path(cfg_path))["out_dir"])
    gt = json.loads((root / "annotations" / gt_file).read_text())
    if part == "mods" and every > 1:
        gt = subsample_mods(gt, every)
    vessel_ids = {c["id"] for c in gt["categories"] if c["name"] in vessel_names}
    ignore_ids = {c["id"] for c in gt["categories"] if c["name"] in ignore}
    assert len(ignore_ids) == len(ignore), f"unknown ignore classes {ignore}"
    return gt, vessel_ids, ignore_ids


def score_run(gt: dict, vessel_ids: set, dets: list[dict], thr: float,
              ignore_ids: frozenset = frozenset()) -> dict:
    gt, dets = to_input_scale(gt, dets, 1280)
    ids = [im["id"] for im in gt["images"]]
    ves, oth, ign = defaultdict(list), defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        c = a["category_id"]
        (ves if c in vessel_ids else ign if c in ignore_ids else oth)[a["image_id"]].append(
            xyxy(a["bbox"]))
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append((xyxy(d["bbox"]), d["score"]))
    arr = {i: (np.array([b for b, _ in by_img[i]], float).reshape(-1, 4),
               np.array([s for _, s in by_img[i]], float)) for i in ids}
    G = {i: np.array(ves[i], float).reshape(-1, 4) for i in ids}
    O = {i: np.array(oth[i], float).reshape(-1, 4) for i in ids}
    I = {i: np.array(ign[i], float).reshape(-1, 4) for i in ids}
    gt_bins = np.array([size_bin(np.sqrt((g[2] - g[0]) * (g[3] - g[1]))) for i in ids for g in G[i]])
    n_gt = len(gt_bins)

    out = {"n_images": len(ids), "n_vessels": n_gt, "threshold": thr,
           "n_vessels_by_bin": {b: int((gt_bins == b).sum()) for b in BINS}, "rules": {}}
    for rule, t in RULES:
        name = f"{rule}{t}"
        scores, tps, gscores, fp_boxes, n_ignored = [], [], [], Counter(), 0
        for i in ids:
            D, S = arr[i]
            tp, gs = match_image_rule(G[i], D, S, rule, t)
            live = ~ignored_detections(D, tp, I[i], rule, t)
            n_ignored += int((live == 0)[S >= thr].sum())
            scores.append(S[live]); tps.append(tp[live]); gscores.append(gs)
            keep = (S >= thr) & ~tp & live
            if keep.any():
                fp_boxes.update(fp_causes(D[keep], G[i], O[i]))
        s, tp, gs = np.concatenate(scores), np.concatenate(tps), np.concatenate(gscores)
        m = metrics_at(s, tp, n_gt, thr)
        row = {"AP": ap_from_curve(pr_curve(s, tp, n_gt)), **{k: m[k] for k in
               ("precision", "recall", "f1", "tp", "fp", "fn")},
               "recall_by_bin": {b: float((gs[gt_bins == b] >= thr).mean()) if (gt_bins == b).any()
                                 else None for b in BINS},
               "fp_causes": dict(fp_boxes),
               "fn_below_thr": int(((gs > -np.inf) & (gs < thr)).sum()),
               "fn_never": int((gs == -np.inf).sum()), "ignored_dets": n_ignored}
        out["rules"][name] = row
    n_det = [int(((arr[i][1] >= thr) & ~ignored_detections(
        arr[i][0], match_image_rule(G[i], *arr[i], "hull", 0.5)[0], I[i], "hull", 0.5)).sum())
        for i in ids]
    out["images"] = image_confusion([len(G[i]) for i in ids], n_det)
    out["images_with_only_other_objects"] = int(sum(1 for i in ids if not len(G[i]) and len(O[i])))
    out["fp_per_image"] = out["rules"]["iou0.5"]["fp"] / len(ids)
    return out


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def to_markdown(res: dict) -> str:
    L = ["# Matching-rule check and error balance (MODS, SDS val)", "",
         ("Generated by `scripts/matching_check.py`. Threshold = each run's max-F1 threshold on "
          "SeaShips val + SDS val. Sizes at the 1280 input. `hull` = >= 50% of the GT box inside a "
          "detection whose width matches (x-IoU >= 0.5) and which is at most 4x taller."), ""]
    for key, runs in res.items():
        L += [f"## {key}", ""]
        first = next(iter(runs.values()))
        bins = ", ".join(f"{b} {n}" for b, n in first["n_vessels_by_bin"].items())
        L += [f"{first['n_images']} images, {first['n_vessels']} vessels ({bins}).", ""]
        L += ["| run | rule | AP | P | R | F1 | TP | FP | FN | R tiny / small / medium / large |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for run, r in runs.items():
            for name, x in r["rules"].items():
                rb = " / ".join(fmt(x["recall_by_bin"][b]) for b in BINS)
                L.append(f"| {run} | {name} | {fmt(x['AP'])} | {fmt(x['precision'])} | "
                         f"{fmt(x['recall'])} | {fmt(x['f1'])} | {x['tp']} | {x['fp']} | {x['fn']} | {rb} |")
        L += ["", "**Error balance (IoU 0.5, and the hull rule):**", "",
              ("| run | rule | FP : FN | FP on vessel (box rule) | FP on non-vessel GT | "
               "FP on background | FN proposed below thr | FN never proposed | FP per image |"),
              "|---|---|---|---|---|---|---|---|---|"]
        for run, r in runs.items():
            for name in ("iou0.5", "hull0.5"):
                x = r["rules"][name]
                c = x["fp_causes"]
                L.append(f"| {run} | {name} | {x['fp']} : {x['fn']} | {c.get('localisation', 0)} | "
                         f"{c.get('other_class', 0)} | {c.get('background', 0)} | {x['fn_below_thr']} | "
                         f"{x['fn_never']} | {x['fp'] / r['n_images']:.3f} |")
        L += ["", ("**Image level** (positive = the frame has a vessel; flagged = a detection at "
                   "the threshold):"), "",
              "| run | TP | FN | FP | TN | frames without vessel that hold other objects |",
              "|---|---|---|---|---|---|"]
        for run, r in runs.items():
            im = r["images"]
            L.append(f"| {run} | {im['tp']} | {im['fn']} | {im['fp']} | {im['tn']} | "
                     f"{r['images_with_only_other_objects']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--extra", nargs="*", default=[],
                    help="name=<MODS predictions json>:<threshold>, scored on MODS only")
    ap.add_argument("--mods-every", type=int, default=1)
    ap.add_argument("--out", default="reports/tables/matching_check")
    ap.add_argument("--ignore-variants", action="store_true",
                    help="score VARIANTS instead (MODS `other` / SDS jetski as ignore regions); "
                         "writes <out>_ignore.md/.json")
    args = ap.parse_args()

    if args.ignore_variants:
        jobs = [(key, part, ves, ign) for key, (part, ves, ign) in VARIANTS.items()]
        args.out += "_ignore"
    else:
        jobs = [(p, p, None, ()) for p in ("mods", "sds")]
    res = {}
    for key, part, ves, ign in jobs:
        every = args.mods_every if part == "mods" else 1
        gt, vids, iids = load_gt(part, every, ves, ign)
        keep = {im["id"] for im in gt["images"]}
        key = f"{key} (every {every}th frame)" if every > 1 else key
        res[key] = {}
        for run in args.runs:
            d = REPO_ROOT / RUNS[run]
            thr = json.loads((d / "metrics.json").read_text())["threshold"]
            dets = [x for x in json.loads((d / f"predictions_{part}.json").read_text())
                    if x["image_id"] in keep]
            res[key][run] = score_run(gt, vids, dets, thr, iids)
            print(key, run, "done", flush=True)
        if part == "mods":
            for spec in args.extra:
                name, rest = spec.split("=", 1)
                path, thr = rest.rsplit(":", 1)
                dets = [x for x in json.loads(Path(path).read_text()) if x["image_id"] in keep]
                res[key][name] = score_run(gt, vids, dets, float(thr), iids)
                print(key, name, "done", flush=True)
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
