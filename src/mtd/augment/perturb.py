"""Fixed, deterministic image perturbations for the robustness test (brief, business requirement 3).

Each condition is a physically plausible degradation of a maritime camera frame (BGR uint8, as read by
OpenCV), at a fixed severity so runs are comparable:
- haze_mild / haze_strong: atmospheric scattering I = J*t + A*(1 - t), denser toward the top of the
  frame (far field), as `mtd.augment.maritime.Haze`. Mild (t 0.8) is inside the training augmentation
  range (t 0.6-0.9); strong (t 0.5) is outside it.
- blur_mild / blur_strong: linear motion blur in a random direction (camera vibration, platform
  motion), 7 and 15 px kernels at native resolution.
- noise_mild / noise_strong: Gaussian sensor noise, sigma 8 and 20 (grey levels).
- jpeg_q20: heavy JPEG compression (low-bandwidth video links).
- overexposed: gain 1.3 + 30 (sun glare, auto-exposure overshoot), clipped.
- low_light: gain 0.4 plus sigma-4 noise (dusk; sensor noise rises with gain).
The training augmentations (D15) cover haze, contrast loss and mild blur; noise, JPEG, strong blur and
exposure shifts are not trained on, so they test robustness outside the augmentation policy.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def _haze(img: np.ndarray, t: float, airlight: float = 220.0, gradient: float = 0.2) -> np.ndarray:
    h = img.shape[0]
    t_row = np.clip(t - np.linspace(gradient, 0.0, h, dtype=np.float32), 0.05, 1.0).reshape(h, 1, 1)
    air = np.array([min(airlight + 10.0, 255.0), airlight, airlight], np.float32)   # BGR, blue tint
    return np.clip(img.astype(np.float32) * t_row + air * (1.0 - t_row) + 0.5, 0, 255).astype(np.uint8)


def _motion_blur(img: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    return cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))


def _noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    _ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _gain(img: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)


CONDITIONS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "haze_mild": lambda im, r: _haze(im, 0.8),
    "haze_strong": lambda im, r: _haze(im, 0.5),
    "blur_mild": lambda im, r: _motion_blur(im, 7, r),
    "blur_strong": lambda im, r: _motion_blur(im, 15, r),
    "noise_mild": lambda im, r: _noise(im, 8, r),
    "noise_strong": lambda im, r: _noise(im, 20, r),
    "jpeg_q20": lambda im, r: _jpeg(im, 20),
    "overexposed": lambda im, r: _gain(im, 1.3, 30),
    "low_light": lambda im, r: _noise(_gain(im, 0.4, 0), 4, r),
}


def perturb(img: np.ndarray, name: str, seed: int) -> np.ndarray:
    """The image under condition `name` ('clean' = unchanged); same seed, same result."""
    if name == "clean":
        return img
    return CONDITIONS[name](img, np.random.default_rng(seed))
