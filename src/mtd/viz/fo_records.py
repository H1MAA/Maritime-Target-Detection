"""Plain records for the FiftyOne inspection dataset (D16), kept free of the fiftyone import so
they can be tested in the project env. `scripts/fiftyone_app.py` turns them into samples."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from mtd.data.stats import size_bin
from mtd.eval.appearance import best_match_scores
from mtd.eval.lenient import match_image_rule
from mtd.eval.multi import MODS_STEM


def run_field(run: str, stem: str, unique: bool) -> str:
    """Field name for one final score: the run's prefix (e00, v00, p00), plus the checkpoint stem
    when a run has several finals."""
    prefix = run.split("_")[0]
    return prefix if unique else f"{prefix}_{stem.removeprefix('mix_final_')}"


def discover_finals(runs_dir: Path, exclude: tuple[str, ...] = ("smoke",)) -> list[tuple[str, Path]]:
    """(field name, folder) for every `runs/<run>/eval/mix_final_*` with a metrics.json."""
    by_run = defaultdict(list)
    for d in sorted(Path(runs_dir).glob("*/eval/mix_final_*")):
        run = d.parent.parent.name
        if run not in exclude and (d / "metrics.json").exists():
            by_run[run].append(d)
    return [(run_field(run, d.name, len(ds) == 1), d) for run, ds in sorted(by_run.items()) for d in ds]


def _xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def _rel(b, w, h):
    return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]


def image_records(gt: dict, image_dir: Path, part: str, runs: dict[str, tuple[list[dict], float]],
                  low_conf: float, imgsz: int) -> list[dict]:
    """One record per GT image. Boxes are FiftyOne-relative [x, y, w, h]. Per run: `pred` holds
    detections >= the run's threshold, `low` those in [low_conf, threshold); each GT box carries
    the best score of any detection overlapping it at IoU 0.5 at any confidence (-1: none)."""
    anns, dets = defaultdict(list), {r: defaultdict(list) for r in runs}
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)
    for r, (ds, _) in runs.items():
        for d in ds:
            dets[r][d["image_id"]].append(d)
    out = []
    for im in gt["images"]:
        w, h, iid = im["width"], im["height"], im["id"]
        scale = imgsz / max(w, h)
        boxes = [a["bbox"] for a in anns[iid]]
        g = [{"box": _rel(b, w, h), "size_native": size_bin(b[2] * b[3]),
              "size_1280": size_bin(b[2] * b[3] * scale**2), "best": {}} for b in boxes]
        rec = {"filepath": str(Path(image_dir) / im["file_name"]), "part": part, "gt": g,
               "sequence": None, "pred": {}, "low": {}}
        if part == "mods":
            m = MODS_STEM.match(Path(im["file_name"]).stem)
            rec["sequence"] = m["seq"] if m else None
        for r, (_, thr) in runs.items():
            ds = dets[r][iid]
            best = best_match_scores([_xyxy(b) for b in boxes], [_xyxy(d["bbox"]) for d in ds],
                                     [d["score"] for d in ds], 0.5)
            for gi, s in zip(g, best):
                gi["best"][r] = -1.0 if np.isneginf(s) else float(s)
            rec["pred"][r] = [{"box": _rel(d["bbox"], w, h), "score": d["score"]} for d in ds if d["score"] >= thr]
            rec["low"][r] = [{"box": _rel(d["bbox"], w, h), "score": d["score"]} for d in ds
                             if low_conf <= d["score"] < thr]
        out.append(rec)
    return out


def rule_status(gt: list, dets: list, scores: list, rule: str, thr: float
                ) -> tuple[list[str], list[str]]:
    """'tp'/'fn' per GT box and 'tp'/'fp' per detection under a lenient matching rule
    (`mtd.eval.lenient`). Boxes are FiftyOne-relative [x, y, w, h]: every rule is invariant to
    scaling x and y separately, so no image size is needed. Pass only the detections at the
    operating threshold: greedy matching by score then equals matching all of them."""
    g = np.array([_xyxy(b) for b in gt], float).reshape(-1, 4)
    d = np.array([_xyxy(b) for b in dets], float).reshape(-1, 4)
    tp, gs = match_image_rule(g, d, np.asarray(scores, float), rule, thr)
    return (["tp" if s > -np.inf else "fn" for s in gs], ["tp" if t else "fp" for t in tp])
