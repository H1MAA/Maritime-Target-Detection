"""RF-DETR backend (Apache-2.0, `uv sync --extra detr`): optional comparison to the YOLO baseline.

RF-DETR trains from a Roboflow-style COCO folder. `export_roboflow` builds one from our split with
hardlinked images and only train/ + valid/, so the held-out test split is never exposed to it.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

from mtd.eval.coco_eval import to_agnostic
from mtd.infer.predict import Prediction

VARIANTS = {"rfdetr-nano": "RFDETRNano", "rfdetr-small": "RFDETRSmall",
            "rfdetr-medium": "RFDETRMedium", "rfdetr-base": "RFDETRBase",
            "rfdetr-large": "RFDETRLarge"}
OWNED = ("dataset_dir", "output_dir", "run_test", "dataset_file")
ROBOFLOW_SPLITS = {"train": "train", "val": "valid"}  # ours -> Roboflow folder name; no test


def variant_class_name(weights: str) -> str:
    try:
        return VARIANTS[weights]
    except KeyError:
        raise ValueError(f"unknown RF-DETR variant {weights!r}; one of {list(VARIANTS)}") from None


def best_weights(run_dir: str | Path) -> Path:
    return Path(run_dir) / "checkpoint_best_total.pth"


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_roboflow(processed: str | Path, out: str | Path, class_agnostic: bool) -> Path:
    processed, out = Path(processed), Path(out)
    for ours, theirs in ROBOFLOW_SPLITS.items():
        d = out / theirs
        d.mkdir(parents=True, exist_ok=True)
        coco = json.loads((processed / "annotations" / f"{ours}.json").read_text())
        if class_agnostic:
            coco = to_agnostic(coco)
        for im in coco["images"]:
            _link(processed / "images" / im["file_name"], d / im["file_name"])
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
    return out


def train_kwargs(exp: dict, dataset_dir: str | Path, run_dir: str | Path) -> dict:
    train = dict(exp.get("train") or {})
    clash = [k for k in OWNED if k in train]
    if clash:
        raise ValueError(f"remove {clash} from `train:`; the runner sets them")
    return {**train, "dataset_file": "roboflow", "dataset_dir": str(dataset_dir),
            "output_dir": str(run_dir), "run_test": False}


def train(exp: dict, run_dir: Path, processed: Path) -> Path:
    import rfdetr

    agnostic = bool(exp.get("class_agnostic", True))
    rf = export_roboflow(processed, processed / ("rfdetr_agnostic" if agnostic else "rfdetr"),
                         agnostic)
    n_cls = len(json.loads((rf / "train" / "_annotations.coco.json").read_text())["categories"])
    model = getattr(rfdetr, variant_class_name(exp["model"]["weights"]))(num_classes=n_cls)
    model.train(**train_kwargs(exp, rf, run_dir))
    return best_weights(run_dir)


def predict(exp: dict, weights: str | Path, image_paths: Sequence[Path], imgsz: int, conf: float,
            batch: int = 8) -> Iterator[Prediction]:
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(str(weights), trust_checkpoint=True)  # our own checkpoint
    for i in range(0, len(image_paths), batch):
        chunk = [str(p) for p in image_paths[i:i + batch]]
        dets = model.predict(chunk, threshold=conf)
        for p, d in zip(chunk, dets if isinstance(dets, list) else [dets]):
            yield Path(p).name, d.xyxy, d.confidence, d.class_id.astype(int)
