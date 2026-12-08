"""Build the SeaShips + SeaDronesSee vessel mixes (configs/data/mix_*.yaml) for joint training.

Needs the processed + split SeaShips and SeaDronesSee (prepare_data.py, apply_split.py). Writes
data/processed/mix/sds_vessel (hard links + vessel-only labels), the mix's image lists, tiles (if
any), dataset.yaml and summary.json.
Usage: uv run python scripts/prepare_mixes.py --config configs/data/mix_h00.yaml configs/data/mix_v00.yaml
"""

import argparse
import json
import sys

from mtd.data.mix import build_mix
from mtd.utils.config import load_config, repo_path

PATH_KEYS = ("out_dir", "vessel_dir", "seaships_dir", "sds_dir", "sds_splits")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for path in args.config:
        cfg = load_config(repo_path(path))
        cfg = {**cfg, **{k: str(repo_path(cfg[k])) for k in PATH_KEYS}}
        print(json.dumps(build_mix(cfg), indent=2))


if __name__ == "__main__":
    main()
