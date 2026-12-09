"""Demo-video helpers (deliverable 6): frame ordering, drawing, the ffmpeg H.264 writer command and a
ByteTrack config aligned with the operating threshold. `scripts/predict_video.py` runs the model."""

from __future__ import annotations

import re
from collections.abc import Iterable

import cv2
import numpy as np

DET = (48, 114, 244)     # BGR of the report palette's orange (#f47230): detections
GT = (230, 200, 0)       # BGR cyan-ish: ground truth, thin
TEXT = (255, 255, 255)


def natural_sorted(names: Iterable[str]) -> list[str]:
    """Sort so that numbers compare numerically (frame9 < frame10)."""
    def key(s: str):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]
    return sorted(names, key=key)


def draw_frame(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray, ids: np.ndarray | None = None,
               gt: np.ndarray | None = None, banner: str | None = None) -> np.ndarray:
    """Copy of a BGR frame with GT boxes (thin), detections (score or track id + score) and, if
    given, a banner line in a black strip added above the image."""
    out = img.copy()
    h = out.shape[0]
    th = max(1, round(h / 540))                     # 2 px at 1080p
    fs = 0.45 * th
    for b in (gt if gt is not None else np.zeros((0, 4))):
        x1, y1, x2, y2 = map(int, np.round(b))
        cv2.rectangle(out, (x1, y1), (x2, y2), GT, 1)
    for k, (b, s) in enumerate(zip(np.asarray(boxes).reshape(-1, 4), np.asarray(scores).ravel())):
        x1, y1, x2, y2 = map(int, np.round(b))
        cv2.rectangle(out, (x1, y1), (x2, y2), DET, th)
        label = f"#{int(ids[k])} {s:.2f}" if ids is not None and k < len(ids) else f"{s:.2f}"
        cv2.putText(out, label, (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, fs, DET, th,
                    cv2.LINE_AA)
    if banner:                                      # a strip above the image, so nothing is hidden
        bh = int(22 * th)
        strip = np.zeros((bh, out.shape[1], 3), np.uint8)
        cv2.putText(strip, banner, (6, bh - 6 * th), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, TEXT, th,
                    cv2.LINE_AA)
        out = np.vstack([strip, out])
    return out


def output_size(w: int, h: int, max_width: int | None) -> tuple[int, int]:
    """Video frame size: the input size, or scaled down to `max_width` (aspect kept, even sizes)."""
    if not max_width or w <= max_width:
        return w, h
    nw = max_width - max_width % 2
    nh = round(h * nw / w)
    return nw, nh + nh % 2


def ffmpeg_cmd(path: str, w: int, h: int, fps: float) -> list[str]:
    """ffmpeg reading raw BGR frames on stdin and writing browser-playable H.264 (yuv420p, padded
    to even sizes, faststart)."""
    vf = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if w % 2 or h % 2 else []
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *vf, "-c:v", "libx264", "-preset", "medium",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]


def tracker_config(threshold: float) -> dict:
    """Ultralytics ByteTrack settings with the first-stage and new-track thresholds at the
    detector's operating threshold (defaults are 0.25) and the second stage at half of it."""
    return {"tracker_type": "bytetrack", "track_high_thresh": threshold,
            "track_low_thresh": round(threshold / 2, 4), "new_track_thresh": threshold,
            "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True}
