"""Evaluation protocol guards: the held-out test split is scored once, with the val threshold.

Model and threshold selection happen on val only. Scoring test needs an explicit --final flag
and a threshold already chosen on val; nothing is ever selected on test.
"""

from __future__ import annotations

import json
from pathlib import Path

SPLITS = ("val", "test")


def check_split_access(split: str, final: bool) -> None:
    if split not in SPLITS:
        raise ValueError(f"evaluate on one of {SPLITS}, not {split!r}")
    if split == "test" and not final:
        raise PermissionError("the test split is held out: pass --final to score it (once, at the "
                              "end, with the threshold selected on val)")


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
