"""Demo video (deliverable 6, tracking bonus): run a detector over an ordered frame sequence and write
a browser-playable H.264 mp4 with the detections, optional ByteTrack ids and a banner (model,
threshold, frame, latency). Frames come from a folder (natural sort; e.g. MODD2 sequences, 10 fps)
or a list file. The operating threshold is the run's val-selected one (`--metrics`).

    uv run python scripts/predict_video.py --weights runs/p00_.../weights/epoch49.pt \\
        --metrics runs/p00_.../eval/mix_final_epoch49/metrics.json \\
        --frames-dir data/extracted/MODD2_video_data_rectified/<seq>/frames --glob '*L.jpg' \\
        --fps 10 --track --out reports/videos/modd2_<seq>_p00.mp4 --stills 3

RF-DETR checkpoints (`.pth`) run through RF-DETR's FP16 predictor and are tracked by the same ByteTrack
settings (`mtd.infer.track`); run them with `uv run --extra detr`.

Writes the mp4, <out>.json (frames, latency, detections and track statistics) and, with --stills N,
N evenly spaced annotated frames to reports/samples/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtd.infer.track import ByteTrackBoxes
from mtd.utils.config import REPO_ROOT
from mtd.viz.video import draw_frame, ffmpeg_cmd, natural_sorted, output_size, tracker_config


def frame_paths(args) -> list[Path]:
    if args.list:
        paths = [Path(p.strip()) for p in Path(args.list).read_text().splitlines() if p.strip()]
    else:
        paths = [Path(p) for p in natural_sorted(str(p) for p in Path(args.frames_dir).glob(args.glob))]
    paths = paths[args.start::args.step]
    return paths[:args.max_frames] if args.max_frames else paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--threshold", type=float)
    g.add_argument("--metrics", help="metrics.json whose `threshold` is the operating point")
    s = ap.add_mutually_exclusive_group(required=True)
    s.add_argument("--frames-dir")
    s.add_argument("--list", help="text file with one frame path per line, in order")
    ap.add_argument("--glob", default="*.jpg")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--track", action="store_true", help="ByteTrack ids (thresholds at the operating point)")
    ap.add_argument("--label", help="banner text before the frame counter (default: weights' run)")
    ap.add_argument("--max-width", type=int, default=1920, help="scale the video down to this width")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", type=int, default=0, help="save N annotated frames to reports/samples/")
    args = ap.parse_args()

    thr = args.threshold if args.threshold is not None else json.loads(Path(args.metrics).read_text())["threshold"]
    paths = frame_paths(args)
    if not paths:
        raise SystemExit("no frames")
    rfdetr = args.weights.endswith(".pth")
    if rfdetr:
        import torch
        from rfdetr import RFDETR

        model = RFDETR.from_checkpoint(args.weights, trust_checkpoint=True).inference(
            compile=False, dtype=torch.float16)
    else:
        from ultralytics import YOLO

        model = YOLO(args.weights)
    run = Path(args.weights).parent if rfdetr else Path(args.weights).parent.parent
    label = args.label or run.name.split("_")[0]
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    banner_h = draw_frame(first, np.zeros((0, 4)), np.zeros(0), banner="x").shape[0] - h
    ow, oh = output_size(w, h + banner_h, args.max_width)
    proc = subprocess.Popen(ffmpeg_cmd(str(out), ow, oh, args.fps), stdin=subprocess.PIPE)
    tracker = rf_tracker = None
    if args.track and rfdetr:
        rf_tracker = ByteTrackBoxes(thr)
    elif args.track:
        tracker = Path(tempfile.mkdtemp()) / "bytetrack_op.yaml"
        tracker.write_text(yaml.safe_dump(tracker_config(thr)))
    still_at = set(np.linspace(0, len(paths) - 1, args.stills).round().astype(int)) if args.stills else set()
    lat, n_det, track_len = [], [], Counter()
    for i, p in enumerate(paths):
        img = first if i == 0 else cv2.imread(str(p))
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        kw = {"imgsz": args.imgsz, "verbose": False, "quantize": 16}
        ids = None
        if rfdetr:
            t0 = time.perf_counter()
            d = model.predict(img[:, :, ::-1].copy(), threshold=thr / 2 if rf_tracker else thr,
                              include_source_image=False)
            d = d[0] if isinstance(d, list) else d
            boxes, scores = np.asarray(d.xyxy, float), np.asarray(d.confidence, float)
            if rf_tracker:
                boxes, scores, ids = rf_tracker.update(boxes, scores, img)
                track_len.update(ids.tolist())
            ms = (time.perf_counter() - t0) * 1000
        elif tracker:
            r = model.track(img, persist=True, tracker=str(tracker), conf=thr / 2, **kw)[0]
        else:
            r = model.predict(img, conf=thr, **kw)[0]
        if not rfdetr:
            b = r.boxes
            boxes, scores = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
            ids = b.id.cpu().numpy().astype(int) if tracker and b.id is not None else None
            if tracker:                               # show confirmed tracks only
                keep = np.ones(len(boxes), bool) if ids is not None else np.zeros(len(boxes), bool)
                boxes, scores = boxes[keep], scores[keep]
                track_len.update(ids.tolist() if ids is not None else [])
            ms = sum(r.speed.values())
        lat.append(ms)
        n_det.append(len(boxes))
        banner = f"{label} | thr {thr:.2f} | {p.parent.name}/{p.name} | {ms:.0f} ms"
        frame = draw_frame(img, boxes, scores, ids=ids, banner=banner)
        if (ow, oh) != frame.shape[1::-1]:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        proc.stdin.write(frame.tobytes())
        if i in still_at:
            sd = REPO_ROOT / "reports" / "samples"
            sd.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sd / f"{out.stem}_{i:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    lengths = np.array(list(track_len.values()))
    summary = {"weights": args.weights, "threshold": thr, "frames": len(paths), "fps": args.fps,
               "first": str(paths[0]), "last": str(paths[-1]), "mean_latency_ms": float(np.mean(lat)),
               "detections_per_frame": float(np.mean(n_det)), "frames_with_detection": int(np.sum(np.array(n_det) > 0)),
               "tracks": len(lengths),
               "median_track_frames": float(np.median(lengths)) if len(lengths) else None,
               "tracks_ge_10_frames": int((lengths >= 10).sum()) if len(lengths) else 0}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
