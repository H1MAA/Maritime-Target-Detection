"""Write split membership as stem lists (versioned), YOLO image lists + dataset yaml, COCO subsets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import yaml

TRAIN_SPLITS = ("train", "val", "test")


def write_split_files(processed: str | Path, splits_dir: str | Path, stems: Sequence[str],
                      split: Sequence[str], class_names: Sequence[str]) -> None:
    processed, splits_dir = Path(processed), Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[str]] = {}
    for stem, s in sorted(zip(stems, split)):
        by_split.setdefault(s, []).append(stem)

    for s, members in by_split.items():
        (splits_dir / f"{s}.txt").write_text("\n".join(members) + "\n", newline="\n")

    coco = json.loads((processed / "annotations" / "all.json").read_text())
    for s in TRAIN_SPLITS:
        members = by_split.get(s, [])
        (processed / f"{s}.txt").write_text(
            "".join(f"./images/{m}.jpg\n" for m in members), newline="\n")
        files = {f"{m}.jpg" for m in members}
        images = [im for im in coco["images"] if im["file_name"] in files]
        ids = {im["id"] for im in images}
        subset = {"images": images, "categories": coco["categories"],
                  "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}
        (processed / "annotations" / f"{s}.json").write_text(json.dumps(subset))

    dataset = {"path": processed.resolve().as_posix(), "train": "train.txt", "val": "val.txt",
               "test": "test.txt", "names": dict(enumerate(class_names))}
    (processed / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), newline="\n")


def read_split_lists(splits_dir: str | Path) -> tuple[list[str], list[str]]:
    """(stems, split per stem) from the versioned <split>.txt stem lists of `splits_dir`."""
    stems: list[str] = []
    split: list[str] = []
    for path in sorted(Path(splits_dir).glob("*.txt")):
        members = path.read_text().split()
        stems += members
        split += [path.stem] * len(members)
    seen: set[str] = set()
    dupes = sorted({s for s in stems if s in seen or seen.add(s)})
    if dupes:
        raise ValueError(f"images listed in more than one split: {dupes[:10]}")
    return stems, split
