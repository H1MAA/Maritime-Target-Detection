"""Materialise the committed split (data/splits/<name>/*.txt) on a fresh machine.

Writes the YOLO image lists, dataset.yaml and per-split COCO json into the processed folder without
re-running the overlay OCR. Run after prepare_data.py.
Usage: uv run python scripts/apply_split.py --config configs/data/seaships.yaml
"""

import argparse
import sys

import pandas as pd

from mtd.data.split_io import read_split_lists, write_split_files
from mtd.utils.config import load_config, repo_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(repo_path(args.config))
    data, splits_dir = repo_path(cfg["out_dir"]), repo_path(cfg["split"]["out_dir"])

    stems, split = read_split_lists(splits_dir)
    images = set(pd.read_csv(data / "images.csv", dtype={"stem": str}).stem)
    missing, unknown = images - set(stems), set(stems) - images
    if missing or unknown:
        sys.exit(f"split lists do not match {data / 'images.csv'}: "
                 f"{len(missing)} images without a split, {len(unknown)} unknown stems")

    write_split_files(data, splits_dir, stems, split, cfg["classes"])
    print(pd.Series(split).value_counts().reindex(["train", "val", "test"]).to_string())
    print(f"wrote {data / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
