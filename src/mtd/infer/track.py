"""ByteTrack for detectors outside Ultralytics (RF-DETR): Ultralytics' own BYTETracker with the same
settings as `scripts/predict_video.py --track` uses for YOLO (`mtd.viz.video.tracker_config`), fed
plain xyxy boxes and scores, so both models' videos are tracked identically."""

from __future__ import annotations

import numpy as np


class ByteTrackBoxes:
    def __init__(self, threshold: float):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        from mtd.viz.video import tracker_config

        self.threshold = threshold
        self.tracker = BYTETracker(IterableSimpleNamespace(**tracker_config(threshold)))  # buffer in frames, as for YOLO

    def update(self, boxes: np.ndarray, scores: np.ndarray, img: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One frame. `boxes` xyxy in image pixels; pass detections down to half the operating threshold
        (ByteTrack's second stage). Returns the confirmed tracks: boxes (N, 4), scores (N,), ids (N,)."""
        from ultralytics.engine.results import Boxes

        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        data = np.concatenate([boxes, scores[:, None], np.zeros((len(boxes), 1))], 1)
        out = self.tracker.update(Boxes(data, img.shape[:2]).numpy(), img)
        if len(out) == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        return out[:, :4], out[:, 5], out[:, 4].astype(int)
