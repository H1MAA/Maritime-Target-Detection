"""Convert a VOC dataset (SeaShips) to YOLO labels + COCO json and compute EDA tables.

Usage: uv run python scripts/prepare_data.py --config configs/data/seaships.yaml
"""

import argparse
import json

from mtd.data.prepare import prepare_voc_dataset
from mtd.utils.config import load_config, repo_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(repo_path(args.config))
    report = prepare_voc_dataset(repo_path(cfg["root"]), repo_path(cfg["out_dir"]), cfg["classes"],
                                 input_size=cfg["eda"]["input_sizes"][0], workers=args.workers)
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
