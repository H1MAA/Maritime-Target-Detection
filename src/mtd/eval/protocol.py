"""Evaluation protocol guards: the held-out test split is scored once, with the val threshold.

Model and threshold selection happen on val only. Scoring test needs an explicit --final flag
and a threshold already chosen on val; nothing is ever selected on test. `all` scores a whole
external dataset (e.g. MODS) that has no split of its own and is never used for any selection.
"""

from __future__ import annotations

import json
from pathlib import Path

SPLITS = ("val", "test", "all")


def check_split_access(split: str, final: bool, external: dict | None = None) -> None:
    """`external`: the data config of a dataset other than the model's own (evaluate.py --data)."""
    if split not in SPLITS:
        raise ValueError(f"evaluate on one of {SPLITS}, not {split!r}")
    if split == "test" and not final:
        raise PermissionError("the test split is held out: pass --final to score it (once, at the "
                              "end, with the threshold selected on val)")
    if split == "all":
        if external is None:
            raise PermissionError("--split all scores a whole external dataset: pass --data with "
                                  "a dataset the model was not trained on")
        if "split" in external:
            raise PermissionError(f"{external['name']} has its own train/val/test split; --split "
                                  "all would score its held-out test: use --split val")


def _threshold_file(run_dir: str | Path) -> Path:
    return Path(run_dir) / "eval" / "val" / "threshold.json"


def save_val_threshold(run_dir: str | Path, threshold: float, rule: str,
                       min_precision: float | None) -> Path:
    path = _threshold_file(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"threshold": threshold, "rule": rule,
                                "min_precision": min_precision}, indent=2) + "\n")
    return path


def load_val_threshold(run_dir: str | Path) -> float:
    path = _threshold_file(run_dir)
    if not path.exists():
        raise FileNotFoundError(f"no val threshold at {path}: run evaluate.py --split val first")
    return float(json.loads(path.read_text())["threshold"])


def load_mix_val_threshold(final_dir: str | Path) -> float:
    """Threshold of a mixed-data model (D13): the one its `mix_final_<ckpt>/metrics.json` selected on
    SeaShips val + SDS val. Test scoring reuses it; nothing is selected on test."""
    path = Path(final_dir) / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"no combined-val final score at {path}: run watch_epochs.py --final first")
    m = json.loads(path.read_text())
    if "val" not in str(m.get("threshold_source", "")):
        raise ValueError(f"{path}: threshold not selected on val ({m.get('threshold_source')!r})")
    return float(m["threshold"])
