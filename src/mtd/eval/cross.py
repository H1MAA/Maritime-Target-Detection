"""Options for cross-dataset (zero-shot) evaluation: a model scored on a dataset it was not trained
on, with its own val threshold. These options change what is scored, so they are refused on the
model's own dataset, where val selects the threshold and must stay comparable across runs.
"""

from __future__ import annotations

import copy

TILE_OVERLAP = 0.2  # as in the SDS tiled run (s00)


def parse_class_list(text: str) -> list[str]:
    """'boat,jetski' -> ['boat', 'jetski']."""
    return [c.strip() for c in text.split(",") if c.strip()]


def check_cross_options(cross: bool, gt_classes: list[str] | None = None,
                        tile: int | None = None) -> None:
    used = [flag for flag, v in (("--gt-classes", gt_classes), ("--tile", tile)) if v]
    if used and not cross:
        raise ValueError(f"{', '.join(used)} only apply to a cross-dataset run: pass --data with "
                         "another dataset (on the model's own val they would change the threshold)")


def with_tiling(exp: dict, tile: int, overlap: float = TILE_OVERLAP) -> dict:
    """Copy of an experiment that predicts with Ultralytics' native tiling (`tile` source pixels
    per tile, merged back per image), set through `eval.predict_args`."""
    if exp["model"]["framework"] != "ultralytics":
        raise ValueError(f"--tile uses ultralytics' native tiling, not {exp['model']['framework']}")
    out = copy.deepcopy(exp)
    ev = out.setdefault("eval", {})
    ev["predict_args"] = {**(ev.get("predict_args") or {}), "tile": tile, "tile_overlap": overlap}
    return out


def eval_dir_name(split: str, dataset: str | None = None, gt_classes: list[str] | None = None,
                  tile: int | None = None) -> str:
    """Output folder under runs/<name>/eval/: the split, or <dataset>_<split>[_tileN][_gt-a+b]."""
    if dataset is None:
        return split
    name = f"{dataset}_{split}"
    if tile:
        name += f"_tile{tile}"
    if gt_classes:
        name += "_gt-" + "+".join(gt_classes)
    return name
