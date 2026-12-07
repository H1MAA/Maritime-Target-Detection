"""Convert a dataset to YOLO labels + COCO json and compute EDA tables.

`format` in the data config: voc (SeaShips, default), seadronessee or mods.
Usage: uv run python scripts/prepare_data.py --config configs/data/seaships.yaml
       uv run python scripts/prepare_data.py --config configs/data/seadronessee.yaml
       uv run python scripts/prepare_data.py --config configs/data/mods.yaml
"""

import argparse
import json
from functools import partial

from mtd.data.mods import prepare_mods_dataset
from mtd.data.prepare import prepare_voc_dataset
from mtd.data.sds import prepare_sds_dataset
from mtd.utils.config import load_config, repo_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seaships.yaml")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(repo_path(args.config))
    prepare = {"voc": prepare_voc_dataset, "seadronessee": prepare_sds_dataset,
               "mods": partial(prepare_mods_dataset,
                               exhaustive_only=cfg.get("exhaustive_only", True)),
               }[cfg.get("format", "voc")]
    report = prepare(repo_path(cfg["root"]), repo_path(cfg["out_dir"]), cfg["classes"],
                     input_size=cfg["eda"]["input_sizes"][0], workers=args.workers)
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
