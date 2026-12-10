"""Operating points of the final model on val (brief: "how the threshold changes FP and FN behaviour").

From the saved val predictions of a mixed-data model (`mix_final_<ckpt>/predictions_{seaships,sds}.json`,
conf >= 0.001), thresholds are chosen on SeaShips val + SDS val combined by several rules (max F1, the
reported one; precision >= 0.97; recall >= 0.95 / 0.96) plus two fixed values, and each is shown with
precision, recall, false alarms per image and misses, overall and per dataset (SDS tiny / small
recall at the 1280 input). CPU only; nothing is selected on test.

    uv run python scripts/operating_points.py --scored runs/p00_yolo26s_p2_mix_v00/eval/mix_final_epoch49
Writes reports/tables/operating_points.md and .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_epochs import part_metrics

from mtd.eval.coco_eval import evaluate_split
from mtd.eval.multi import load_part, merge_parts
from mtd.eval.pr import select_threshold
from mtd.utils.config import REPO_ROOT, repo_path

RULES = [("max F1 (reported)", {"rule": "max_f1"}),
         ("precision >= 0.97", {"rule": "min_precision", "min_precision": 0.97}),
         ("recall >= 0.95", {"rule": "min_recall", "min_recall": 0.95}),
         ("recall >= 0.96", {"rule": "min_recall", "min_recall": 0.96}),
         ("fixed 0.10", None), ("fixed 0.50", None)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default="reports/tables/operating_points")
    args = ap.parse_args()

    d = repo_path(args.scored)
    parts = {p: (load_part(p, 1, None)[0], json.loads((d / f"predictions_{p}.json").read_text()))
             for p in ("seaships", "sds")}
    gt, dets, _ = merge_parts(parts)
    curve = evaluate_split(gt, dets, 0.5, with_ap=False)["curve"]
    rows = []
    for name, rule in RULES:
        thr = select_threshold(curve, **rule) if rule else float(name.split()[-1])
        op = evaluate_split(gt, dets, 0.5, threshold=thr, with_ap=False)["operating_point"]
        row = {"rule": name, "threshold": thr, "n_images": len(gt["images"]), **op}
        for p, (g, ds) in parts.items():
            m = part_metrics(p, g, ds, thr, imgsz=args.imgsz if p == "sds" else None)
            fp = evaluate_split(g, ds, 0.5, threshold=thr, with_ap=False)["operating_point"]["fp"]
            row.update({f"{p}/P": m[f"{p}/P"], f"{p}/R": m[f"{p}/R"], f"{p}/fp_per_image": fp / len(g["images"])})
            if p == "sds":
                row.update({"sds/R_tiny_in": m["sds/R_tiny_in"], "sds/R_small_in": m["sds/R_small_in"]})
        rows.append(row)
    out = REPO_ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    L = ["# Operating points on val (`scripts/operating_points.py`)", "",
         (f"`{d.relative_to(REPO_ROOT)}`, SeaShips val + SDS val (vessels), {rows[0]['n_images']} images, "
          "IoU 0.5. Thresholds chosen on this combined val. FP/img x 25 = false alarms per second on a "
          "25 fps stream before any tracking."), "",
         ("| rule | thr | P | R | F1 | FP | FN | FP/img | SeaShips P / R | SDS P / R | SDS FP/img | "
          "SDS tiny / small R (1280) |"), "|---" * 12 + "|"]
    for r in rows:
        L.append(f"| {r['rule']} | {r['threshold']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
                 f"{r['fp']} | {r['fn']} | {r['fp'] / r['n_images']:.3f} | {r['seaships/P']:.3f} / {r['seaships/R']:.3f} | "
                 f"{r['sds/P']:.3f} / {r['sds/R']:.3f} | {r['sds/fp_per_image']:.3f} | "
                 f"{r['sds/R_tiny_in']:.3f} / {r['sds/R_small_in']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
