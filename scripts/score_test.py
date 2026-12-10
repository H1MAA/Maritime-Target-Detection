"""Held-out test score of a mixed-data model (SeaShips test + SDS test, vessels), once, at the end.

The threshold is the one the model's `mix_final_<ckpt>/metrics.json` selected on SeaShips val + SDS
val (D13); nothing is selected on test. Needs --final, and refuses to overwrite an existing test
score. Per part: COCO AP / AP50 / AP75 and AP per native size bin, P / R / F1 / TP / FP / FN at the
threshold, recall per size bin (native, and at the 1280 input for SDS).

    uv run python scripts/score_test.py --config configs/experiments/p00_yolo26s_p2_mix_v00.yaml \\
        --weights runs/p00_yolo26s_p2_mix_v00/weights/epoch49.pt --final
Writes runs/<run>/eval/test_final_<ckpt>/{metrics.json, predictions_<part>.json} and
reports/tables/test_final.md (with e00's SeaShips test score, R2, for comparison).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_epochs import predict

from mtd.eval.coco_eval import evaluate_split
from mtd.eval.multi import load_part, to_input_scale
from mtd.eval.protocol import check_split_access, load_mix_val_threshold
from mtd.utils.config import load_config, repo_path

BINS = ("tiny", "small", "medium", "large")
TEST_PARTS = ("seaships", "sds")


def part_scores(gt: dict, dets: list, thr: float, imgsz: int | None) -> dict:
    r = evaluate_split(gt, dets, 0.5, threshold=thr)
    out = {"n_images": r["n_images"], "n_gt": r["n_gt"], "coco": r["coco"],
           "operating_point": r["operating_point"], "recall_by_size": r["recall_by_size"]}
    if imgsz:
        g2, d2 = to_input_scale(gt, dets, imgsz)
        out["recall_by_size_input"] = evaluate_split(g2, d2, 0.5, threshold=thr,
                                                     with_ap=False)["recall_by_size"]
    return out


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def to_markdown(res: dict, e00: dict | None) -> str:
    L = ["# Held-out test (`scripts/score_test.py`)", "",
         (f"{res['experiment']} `{Path(res['weights']).name}` at the combined-val threshold "
          f"{res['threshold']:.3f} (not selected on test). Vessels only, class-agnostic, IoU 0.5 for "
          "P/R/F1. Size bins: native-pixel sqrt(area) (tiny < 16, small 16-32, medium 32-96, large "
          "> 96); SDS also at the 1280 input."), "",
         ("| model | test set | images | vessels | AP | AP50 | AP75 | P | R | F1 | TP | FP | FN | "
         "AP tiny / small / medium / large | R tiny / small / medium / large |"), "|---" * 15 + "|"]

    def row(name, part, s, rs_key="recall_by_size"):
        c, op, rs = s["coco"], s["operating_point"], s[rs_key]
        ap = " / ".join(fmt(c.get(f"AP_{b}")) for b in BINS)
        rr = " / ".join(fmt(rs[b]["recall"]) + f" (n={rs[b]['n']})" for b in BINS)
        return (f"| {name} | {part} | {s['n_images']} | {s['n_gt']} | {fmt(c['AP'])} | {fmt(c['AP50'])} | "
                f"{fmt(c['AP75'])} | {fmt(op['precision'])} | {fmt(op['recall'])} | {fmt(op['f1'])} | "
                f"{op['tp']} | {op['fp']} | {op['fn']} | {ap} | {rr} |")

    run = res["experiment"].split("_")[0]
    for part in TEST_PARTS:
        L.append(row(run, part, res["parts"][part]))
    if e00:
        L.append(row("e00 (R2, thr 0.335)", "seaships", e00))
    s = res["parts"]["sds"]
    rr = " / ".join(fmt(s["recall_by_size_input"][b]["recall"]) + f" (n={s['recall_by_size_input'][b]['n']})"
                    for b in BINS)
    L += ["", f"SDS test recall by size at the 1280 input (tiny / small / medium / large): {rr}."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--final", action="store_true", help="allow the held-out test splits")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--table", default="reports/tables/test_final.md", help="markdown output")
    args = ap.parse_args()
    check_split_access("test", args.final)

    exp = load_config(repo_path(args.config))
    weights = repo_path(args.weights)
    run_dir = repo_path("runs") / exp["name"]
    thr = load_mix_val_threshold(run_dir / "eval" / f"mix_final_{weights.stem}")
    out = run_dir / "eval" / f"test_final_{weights.stem}"
    if (out / "metrics.json").exists():
        sys.exit(f"{out / 'metrics.json'} exists: the test split is scored once")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = {"experiment": exp["name"], "weights": str(weights), "threshold": thr,
           "threshold_source": "max F1 on SeaShips val + SDS val (vessels), from mix_final",
           "scored_at": time.strftime("%Y-%m-%d %H:%M"), "parts": {}}
    for part in TEST_PARTS:
        gt, img_dir = load_part(part, 1, None, split="test")
        dets = predict(exp, weights, gt, img_dir, args.batch)
        (out / f"predictions_{part}.json").write_text(json.dumps(dets))
        res["parts"][part] = part_scores(gt, dets, thr, exp["eval"]["imgsz"] if part == "sds" else None)
        op = res["parts"][part]["operating_point"]
        print(f"{part}: AP50 {res['parts'][part]['coco']['AP50']:.3f} AP {res['parts'][part]['coco']['AP']:.3f} "
              f"P {op['precision']:.3f} R {op['recall']:.3f} F1 {op['f1']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    e00_path = repo_path("runs/e00_yolo26s_1280/eval/test/metrics.json")
    e00 = json.loads(e00_path.read_text()) if e00_path.exists() else None
    md = to_markdown(res, e00)
    repo_path(args.table).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
