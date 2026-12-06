"""OCR the burnt-in timestamp + camera overlay of every image (resumable, multi-process).

Writes raw text to <out_dir>/osd_raw.csv; parse it with scripts/make_split.py.
Usage: uv run python scripts/ocr_osd.py --config configs/data/seaships.yaml [--workers 4]
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from tqdm import tqdm

from mtd.data.osd import make_engine, read_osd
from mtd.utils.config import load_config, repo_path

_ENGINE = None


def _init(threads: int) -> None:
    global _ENGINE
    _ENGINE = make_engine(threads)


def _ocr(path: str) -> tuple[str, str, str]:
    top, bottom = read_osd(_ENGINE, cv2.imread(path))
    return Path(path).stem, top, bottom


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads per worker")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = repo_path(load_config(repo_path(args.config))["out_dir"])
    out = data / "osd_raw.csv"

    done = set()
    if out.exists():
        with open(out, encoding="utf-8", newline="") as f:
            done = {row["stem"] for row in csv.DictReader(f)}
    todo = sorted(str(p) for p in (data / "images").glob("*.jpg") if p.stem not in done)
    print(f"{len(done)} done, {len(todo)} to go")

    new_file = not out.exists()
    with open(out, "a", encoding="utf-8", newline="") as f, \
            ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as pool:
        w = csv.writer(f)
        if new_file:
            w.writerow(["stem", "top", "bottom"])
        for row in tqdm(pool.map(_ocr, todo, chunksize=8), total=len(todo), desc="OCR"):
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
