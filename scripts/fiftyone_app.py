"""FiftyOne dataset for looking at SeaShips val, SDS val (vessels) and MODS with every model's
final predictions (D16). Runs in a throwaway overlay env, so the training venv is untouched:

    export FIFTYONE_DO_NOT_TRACK=true
    uv run --with fiftyone python scripts/fiftyone_app.py build          # (re)builds "cvod01"
    uv run --with fiftyone python scripts/fiftyone_app.py serve --port 15151

Fields per sample: `ground_truth` (GT vessels; attributes size_native, size_1280, best_<run>),
`<run>` (detections >= the run's threshold), `<run>_low` (low_conf .. threshold), `part`, `sequence`
(MODS). `evaluate_detections` adds eval_<run> = tp/fp/fn on boxes and per-sample counts. Saved views:
`<run>_eval_patches` (TP/FP/FN crops) and `<run>_never_proposed` (GT with no detection at any score).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.eval.multi import load_part
from mtd.utils.config import REPO_ROOT
from mtd.viz.fo_records import discover_finals, image_records

PARTS = ("seaships", "sds", "mods")


def build(args) -> None:
    import fiftyone as fo
    from fiftyone import ViewField as F

    finals = discover_finals(REPO_ROOT / "runs")
    if args.runs:
        finals = [(f, d) for f, d in finals if f in args.runs]
    print("runs:", ", ".join(f"{f} <- {d.relative_to(REPO_ROOT)}" for f, d in finals))
    if fo.dataset_exists(args.name):
        fo.delete_dataset(args.name)
    ds = fo.Dataset(args.name, persistent=True)
    for part in args.parts:
        gt, image_dir = load_part(part, mods_every=args.mods_every, limit=args.limit)
        keep = {im["id"] for im in gt["images"]}
        runs = {}
        for field, d in finals:
            thr = json.loads((d / "metrics.json").read_text())["threshold"]
            dets = [x for x in json.loads((d / f"predictions_{part}.json").read_text())
                    if x["image_id"] in keep]
            runs[field] = (dets, thr)
        samples = []
        for r in image_records(gt, image_dir, part, runs, args.low_conf, args.imgsz):
            s = fo.Sample(filepath=r["filepath"], tags=[part], part=part, sequence=r["sequence"])
            s["ground_truth"] = fo.Detections(detections=[
                fo.Detection(label="vessel", bounding_box=g["box"], size_native=g["size_native"],
                             size_1280=g["size_1280"], **{f"best_{k}": v for k, v in g["best"].items()})
                for g in r["gt"]])
            for field in runs:
                s[field] = fo.Detections(detections=[
                    fo.Detection(label="vessel", bounding_box=p["box"], confidence=p["score"])
                    for p in r["pred"][field]])
                s[f"{field}_low"] = fo.Detections(detections=[
                    fo.Detection(label="vessel", bounding_box=p["box"], confidence=p["score"])
                    for p in r["low"][field]])
            samples.append(s)
        ds.add_samples(samples)
        print(f"{part}: {len(samples)} images")
    ds.compute_metadata()
    for field, _ in finals:
        key = f"eval_{field.replace('-', '_')}"
        ds.evaluate_detections(field, gt_field="ground_truth", eval_key=key, iou=0.5)
        ds.save_view(f"{field}_eval_patches", ds.to_evaluation_patches(key))
        ds.save_view(f"{field}_never_proposed",
                     ds.filter_labels("ground_truth", F(f"best_{field}") < 0).to_patches("ground_truth"))
    print(ds)


def serve(args) -> None:
    import fiftyone as fo

    session = fo.launch_app(fo.load_dataset(args.name), port=args.port, address=args.address,
                            remote=True)
    session.wait(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", default="cvod01")
    b.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    b.add_argument("--runs", nargs="*", help="field names to load (default: every mix_final_*)")
    b.add_argument("--mods-every", type=int, default=1, help="1 = every MODS frame, as the finals")
    b.add_argument("--low-conf", type=float, default=0.05)
    b.add_argument("--imgsz", type=int, default=1280)
    b.add_argument("--limit", type=int, help="images per part (smoke test)")
    s = sub.add_parser("serve")
    s.add_argument("--name", default="cvod01")
    s.add_argument("--port", type=int, default=15151)
    s.add_argument("--address", default="127.0.0.1")
    args = ap.parse_args()
    {"build": build, "serve": serve}[args.cmd](args)


if __name__ == "__main__":
    main()
