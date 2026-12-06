"""On-screen display (OSD) overlay of the SeaShips surveillance cameras: timestamp + camera name.

Every frame carries a burnt-in overlay: date and time (top-left) and camera name (bottom-left),
e.g. "2017-08-22 星期二 13:35:03" / "北山咀东HQ211球机". Reading it gives the capture time and
camera of every image, which groups frames into recordings for a leakage-safe split.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

_TIME = re.compile(r"(\d{1,3}):(\d{2}):(\d{2})")
_DATE = re.compile(r"(20\d{2})[-年./]\s*(\d{1,2})\D{1,3}(\d{1,2})")
# "H" + any run of Q/J (OCR doubles them) + 1-3 digits; Z and O are frequent misreads of 2 and 0.
_CAMERA = re.compile(r"H[QJ]*\s*([0-9ZO]{1,3})")


def parse_time(text: str) -> str | None:
    """'HH:MM:SS' from OCR text, or None. A leading misread glyph ('016:16:15') is dropped."""
    norm = re.sub(r"\s*[:：]\s*", ":", text)
    for m in reversed(list(_TIME.finditer(norm))):
        h, mi, s = int(m.group(1)[-2:]), int(m.group(2)), int(m.group(3))
        if h < 24 and mi < 60 and s < 60:
            return f"{h:02d}:{mi:02d}:{s:02d}"
    return None


def parse_date(text: str) -> str | None:
    """'YYYY-MM-DD' from '2017-08-22' or '2017年08月5日' style OCR text, or None."""
    for m in _DATE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def parse_camera(text: str) -> str | None:
    """Camera number ('211', '005', ...) from names like '北山咀东HQ211球机', or None."""
    m = _CAMERA.search(text)
    if not m:
        return None
    digits = m.group(1).replace("Z", "2").replace("O", "0")
    return digits.zfill(3) if digits.strip("0") else None


def fill_by_neighbours(values: Sequence[str | None], radius: int) -> list[str | None]:
    """Replace each value by the strict majority of its +-radius window (None ignored), if any.

    Fills OCR gaps and fixes isolated misreads in time-ordered sequences; a value without a
    strict local majority is kept as is.
    """
    out = []
    for i, v in enumerate(values):
        window = [w for w in values[max(0, i - radius):i + radius + 1] if w is not None]
        if window:
            top, count = Counter(window).most_common(1)[0]
            if count * 2 > len(window):
                out.append(top)
                continue
        out.append(v)
    return out

# Crops (y0, y1, x0, x1) of a 1920x1080 frame that contain the overlay text.
TOP_CROP = (0, 110, 0, 1500)
BOTTOM_CROP = (930, 1080, 0, 1200)


def make_engine(threads: int = 4):
    """RapidOCR (PP-OCRv4, onnxruntime CPU) tuned for one-line overlay strips."""
    from rapidocr_onnxruntime import RapidOCR

    # det_limit_type "max": do not upscale the thin strip (the default "min 736" makes it ~10x
    # larger and ~4x slower); the overlay is never rotated, so the angle classifier is skipped.
    return RapidOCR(use_cls=False, det_limit_type="max", det_limit_side_len=1500,
                    intra_op_num_threads=threads, inter_op_num_threads=1)


def read_osd(engine, img_bgr: np.ndarray) -> tuple[str, str]:
    """Raw OCR text of the top (date/time) and bottom (camera) overlay strips, '|'-joined."""
    out = []
    for y0, y1, x0, x1 in (TOP_CROP, BOTTOM_CROP):
        res, _ = engine(img_bgr[y0:y1, x0:x1])
        out.append("|".join(r[1] for r in (res or [])))
    return out[0], out[1]
