"""TensorRT export settings for the runtime report (R9): one dynamic-shape engine per precision, so
letterboxed rectangular inputs (e.g. 1280x736 for 16:9 frames) run as with the PyTorch model."""

from __future__ import annotations

PRECISION = {"fp32": None, "fp16": 16, "int8": 8}


def engine_kwargs(precision: str, imgsz: int, data: str | None = None,
                  fraction: float = 1.0) -> dict:
    """Ultralytics `export` arguments for a batch-1 dynamic TensorRT engine up to imgsz x imgsz.
    INT8 needs a calibration dataset (Ultralytics reads its val images)."""
    if precision not in PRECISION:
        raise ValueError(f"precision must be one of {sorted(PRECISION)}, not {precision!r}")
    kw = {"format": "engine", "imgsz": imgsz, "dynamic": True, "batch": 1, "simplify": True,
          "device": 0}
    if PRECISION[precision]:
        kw["quantize"] = PRECISION[precision]
    if precision == "int8":
        if not data:
            raise ValueError("INT8 export needs a calibration dataset (data=...)")
        kw.update(data=data, fraction=fraction)
    return kw
