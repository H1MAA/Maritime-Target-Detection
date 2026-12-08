"""Maritime photometric augmentations: haze, contrast loss and blur.

Ultralytics takes a list of Albumentations transforms through the ``augmentations``
train arg and serialises it into checkpoints with ``A.to_dict``, so every transform
here must be a real ``A.ImageOnlyTransform`` (``A.Lambda`` is refused).
"""

from __future__ import annotations

from typing import Any

import albumentations as A
import numpy as np


class Haze(A.ImageOnlyTransform):
    """Atmospheric scattering model I = J*t + A*(1 - t).

    ``t`` (transmission) is drawn from ``t_range``; ``A`` (airlight) is a light grey drawn
    from ``airlight_range`` with a slight blue tint. With ``gradient`` > 0 the haze is
    denser at the top of the frame (far field) and lighter at the bottom (near field):
    t falls linearly by ``gradient`` from bottom row to top row.
    """

    def __init__(
        self,
        t_range: tuple[float, float] = (0.6, 0.9),
        airlight_range: tuple[int, int] = (190, 240),
        gradient: float = 0.2,
        p: float = 0.3,
    ):
        super().__init__(p=p)
        self.t_range = tuple(float(v) for v in t_range)
        self.airlight_range = tuple(int(v) for v in airlight_range)
        self.gradient = float(gradient)

    def get_params(self) -> dict[str, Any]:
        return {
            "t": self.py_random.uniform(*self.t_range),
            "airlight": self.py_random.uniform(*self.airlight_range),
        }

    def apply(self, img: np.ndarray, t: float = 1.0, airlight: float = 220.0, **_) -> np.ndarray:
        h = img.shape[0]
        # rows: 0 (top, far) .. h-1 (bottom, near); t_row is t at the bottom, t - gradient at top
        ramp = np.linspace(self.gradient, 0.0, h, dtype=np.float32) if self.gradient else 0.0
        t_row = np.clip(t - ramp, 0.05, 1.0)
        t_map = np.broadcast_to(t_row, (h,)).reshape(h, 1, 1).astype(np.float32)
        air = np.array([airlight, airlight, min(airlight + 10.0, 255.0)], np.float32)
        if img.shape[2] != 3:
            air = np.full(img.shape[2], airlight, np.float32)
        out = img.astype(np.float32) * t_map + air * (1.0 - t_map)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("t_range", "airlight_range", "gradient")


_CUSTOM = {"Haze": Haze}


def build_augmentations(specs: list[dict[str, Any]] | None) -> list[A.BasicTransform]:
    """Build transforms from config entries ``{name: <class>, p: .., **kwargs}``.

    ``name`` is ``Haze`` or any Albumentations class; list values become tuples.
    ``OneOf`` takes ``transforms: [spec, ...]``.
    """
    out = []
    for spec in specs or []:
        spec = dict(spec)
        name = spec.pop("name")
        cls = _CUSTOM.get(name) or getattr(A, name, None)
        if cls is None:
            raise ValueError(f"unknown augmentation {name!r}")
        if "transforms" in spec:
            spec["transforms"] = build_augmentations(spec["transforms"])
        kwargs = {k: tuple(v) if isinstance(v, list) and k != "transforms" else v
                  for k, v in spec.items()}
        out.append(cls(**kwargs))
    return out
