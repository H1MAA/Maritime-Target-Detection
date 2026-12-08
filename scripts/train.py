"""Train one experiment (configs/experiments/<name>.yaml) into runs/<name>/.

Usage: uv run python scripts/train.py --config configs/experiments/e00_yolo26s_1280.yaml [--force]
       ... --stop-after 15            end after epoch 15; the schedule still follows `epochs`
       ... --resume runs/<name>/weights/epoch14.pt [--stop-after 30]   continue a stopped run
Then:  uv run python scripts/evaluate.py --config <same config> --split val
"""

import argparse
import json
import shutil
import sys
import time

from mtd.engine import get_backend
from mtd.utils.config import load_config, repo_path
from mtd.utils.env import env_info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="retrain even if the run has weights")
    ap.add_argument("--stop-after", type=int, metavar="N",
                    help="end training after epoch N (1-based), keeping the configured schedule")
    ap.add_argument("--resume", metavar="CKPT",
                    help="continue a stopped run from a per-epoch checkpoint (epoch<E>.pt)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg_path = repo_path(args.config)
    exp = load_config(cfg_path)
    processed = repo_path(load_config(repo_path(exp["data"]))["out_dir"])
    if not (processed / "dataset.yaml").exists():
        sys.exit(f"{processed / 'dataset.yaml'} missing: run prepare_data.py and apply_split.py")
    backend = get_backend(exp["model"]["framework"])
    run_dir = repo_path("runs") / exp["name"]
    if backend.best_weights(run_dir).exists() and not (args.force or args.resume):
        sys.exit(f"{backend.best_weights(run_dir)} exists; pass --force to retrain")

    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        shutil.copy(cfg_path, run_dir / "experiment.yaml")
        (run_dir / "env.json").write_text(json.dumps(env_info(), indent=2) + "\n")
    t0 = time.time()
    kw = {}
    if args.stop_after or args.resume:
        if exp["model"]["framework"] != "ultralytics":
            sys.exit("--stop-after/--resume are implemented for ultralytics runs only")
        kw = {"stop_after": args.stop_after, "resume": repo_path(args.resume) if args.resume else None}
    best = backend.train(exp, run_dir, processed, **kw)
    print(f"\ntrained {exp['name']} in {(time.time() - t0) / 3600:.2f} h -> {best}")
    print(f"next: uv run python scripts/evaluate.py --config {args.config} --split val")


if __name__ == "__main__":
    main()
