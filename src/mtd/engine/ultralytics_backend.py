"""Ultralytics backend: YOLO (YOLO26 / YOLO11, incl. P2 heads from model yamls) and RT-DETR."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from mtd.infer.predict import Prediction

OWNED = ("data", "project", "name", "single_cls", "exist_ok")  # set by the runner, not the config


def model_class_name(weights: str | Path) -> str:
    return "RTDETR" if "rtdetr" in Path(weights).name.lower() else "YOLO"


def _load(weights: str | Path, pretrained: str | None = None):
    import ultralytics

    model = getattr(ultralytics, model_class_name(weights))(str(weights))
    if pretrained:  # e.g. yolo26s-p2.yaml initialised from yolo26s.pt (matching layers only)
        model.load(pretrained)
    return model


def best_weights(run_dir: str | Path) -> Path:
    return Path(run_dir) / "weights" / "best.pt"


def train_kwargs(exp: dict, data_yaml: str | Path, run_dir: str | Path) -> dict:
    train = dict(exp.get("train") or {})
    clash = [k for k in OWNED if k in train]
    if clash:
        raise ValueError(f"remove {clash} from `train:`; the runner sets them")
    run_dir = Path(run_dir)
    return {**train, "data": str(data_yaml), "project": str(run_dir.parent), "name": run_dir.name,
            "exist_ok": True, "single_cls": bool(exp.get("class_agnostic", True))}


def train(exp: dict, run_dir: Path, processed: Path) -> Path:
    m = exp["model"]
    _load(m["weights"], m.get("pretrained")).train(
        **train_kwargs(exp, processed / "dataset.yaml", run_dir))
    return best_weights(run_dir)


def predict_kwargs(exp: dict, imgsz: int, conf: float) -> dict:
    """Ultralytics predict args; `eval.predict_args` adds e.g. native tiling (tile, tile_overlap)."""
    extra = dict((exp.get("eval") or {}).get("predict_args") or {})
    core = {"imgsz": imgsz, "conf": conf, "quantize": 16, "max_det": 300, "verbose": False}
    clash = [k for k in ("imgsz", "conf") if k in extra]
    if clash:
        raise ValueError(f"set {clash} under `eval:` directly, not in predict_args")
    return {**core, **extra}


def predict(exp: dict, weights: str | Path, image_paths: Sequence[Path], imgsz: int, conf: float,
            batch: int = 16) -> Iterator[Prediction]:
    model = _load(weights)
    kwargs = predict_kwargs(exp, imgsz, conf)
    for i in range(0, len(image_paths), batch):
        chunk = [str(p) for p in image_paths[i:i + batch]]
        for r in model.predict(chunk, **kwargs):
            b = r.boxes
            yield (Path(r.path).name, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                   b.cls.cpu().numpy().astype(int))
