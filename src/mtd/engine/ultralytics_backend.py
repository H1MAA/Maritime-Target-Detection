"""Ultralytics backend: YOLO (YOLO26 / YOLO11, incl. P2 heads from model yamls) and RT-DETR."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from mtd.infer.predict import Prediction

OWNED = ("data", "project", "name", "single_cls", "exist_ok",  # set by the runner, not the config
         "augmentations")                                           # built from top-level `augment:`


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
    kw = {**train, "data": str(data_yaml), "project": str(run_dir.parent), "name": run_dir.name,
          "exist_ok": True, "single_cls": bool(exp.get("class_agnostic", True))}
    if exp.get("augment"):  # replaces Ultralytics' default Albumentations list (blur/CLAHE at p=0.01)
        from mtd.augment.maritime import build_augmentations

        kw["augmentations"] = build_augmentations(exp["augment"])
    return kw


def stop_after_callback(n: int):
    """`on_fit_epoch_end` callback that ends training after the n-th epoch (1-based) while the
    schedule (learning rate, close_mosaic) still follows the configured `epochs`. The epoch's
    checkpoints are saved before the callback runs, so `weights/epoch{n-1}.pt` can be resumed."""
    if n < 1:
        raise ValueError(f"--stop-after must be >= 1, not {n}")

    def cb(trainer) -> None:
        if trainer.epoch + 1 >= n:
            trainer.stop = True

    return cb


def check_resumable(ckpt: str | Path) -> None:
    """Refuse a checkpoint without optimizer state: Ultralytics strips it from last.pt/best.pt at
    the end of a run, so a stopped run resumes from its per-epoch checkpoint (save_period: 1)."""
    import torch

    ckpt = Path(ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not state.get("optimizer"):
        raise ValueError(f"{ckpt} has no optimizer state (stripped at the end of a run); resume "
                         "from runs/<name>/weights/epoch<E>.pt instead")


def train(exp: dict, run_dir: Path, processed: Path, stop_after: int | None = None,
          resume: str | Path | None = None) -> Path:
    m = exp["model"]
    import mtd.augment.maritime  # noqa: F401  registers Haze so A.from_dict restores it (resume, workers)

    if resume:
        check_resumable(resume)
        model = _load(resume)
    else:
        model = _load(m["weights"], m.get("pretrained"))
    if stop_after:
        model.add_callback("on_fit_epoch_end", stop_after_callback(stop_after))
    if resume:  # the checkpoint carries the original train args (epochs, data, project, name)
        model.train(resume=str(resume))
    else:
        model.train(**train_kwargs(exp, processed / "dataset.yaml", run_dir))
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
