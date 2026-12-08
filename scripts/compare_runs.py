"""Compare runs scored by scripts/watch_epochs.py: per-epoch means and final full-MODS scores.

Prints markdown: (1) the mean of each run's last N scored epochs (default 3), (2) every run's
mix_final_*/metrics.json (threshold from SeaShips + SDS val; full MODS; SDS val tiles), with e00's
best.pt as the reference row.
Usage: uv run python scripts/compare_runs.py [--last 3] [--runs h00_... v00_...]
"""

import argparse
import json
import sys

import pandas as pd

from mtd.utils.config import repo_path

COLS = ["threshold", "seaships/AP50", "seaships/AP", "seaships/R", "sds/AP50", "sds/R",
        "sds/R_tiny_in", "sds/R_small_in", "mods/AP50", "mods/R", "mods/R_tiny", "mods/R_small",
        "mods/R_medium", "mods/R_tiny_iou30", "mods/R_small_iou30"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--last", type=int, default=3)
    ap.add_argument("--runs", nargs="*")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    runs = repo_path("runs")
    names = args.runs or sorted(p.parent.name for p in runs.glob("*/eval_by_epoch.csv"))

    rows = []
    for n in names:
        path = runs / n / "eval_by_epoch.csv"
        if path.exists():
            df = pd.read_csv(path).sort_values("epoch")
            tail = df.tail(args.last)
            rows.append({"run": n, "epochs": f"{int(tail.epoch.min())}-{int(tail.epoch.max())}",
                         **tail.reindex(columns=COLS).mean().round(3).to_dict()})
    if rows:
        print(f"## Mean of the last {args.last} scored epochs (MODS: every 4th frame)\n")
        print(pd.DataFrame(rows).to_markdown(index=False))

    finals = []
    for f in sorted(runs.glob("*/eval/mix_final_*/metrics.json")):
        m = json.loads(f.read_text())
        finals.append({"run": m["experiment"], "weights": f.parent.name.removeprefix("mix_final_"),
                       **{c: (round(m[c], 3) if m.get(c) is not None else None) for c in COLS}})
    if finals:
        print("\n## Final checkpoints (full MODS; threshold from SeaShips + SDS val)\n")
        print(pd.DataFrame(finals).to_markdown(index=False))


if __name__ == "__main__":
    main()
