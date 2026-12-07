"""Leakage-safe split by a metadata key (SeaDronesSee: source video), plus a split report.

Every image of one group (e.g. all frames of one video) lands in one split; groups are assigned
by a random search + local refinement that balances split sizes, class instances and (optionally)
size-bin instances. Run after prepare_data.py.
Usage: uv run python scripts/make_split_grouped.py --config configs/data/seadronessee.yaml
"""

import argparse
import sys

import pandas as pd

from mtd.data.split import balance_labels, group_split, key_groups
from mtd.data.split_io import write_split_files
from mtd.utils.config import load_config, repo_path

SPLITS = ["train", "val", "test"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data/seadronessee.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(repo_path(args.config))
    sc, name, data = cfg["split"], cfg["name"], repo_path(cfg["out_dir"])
    splits_dir = repo_path(sc["out_dir"])

    images = pd.read_csv(data / "images.csv", dtype={"stem": str}).sort_values("stem",
                                                                               ignore_index=True)
    boxes = pd.read_csv(data / "boxes.csv")
    per = boxes.groupby("image")
    cls = [per.get_group(f).cls.tolist() if f in per.groups else [] for f in images.file]
    size = [per.get_group(f).bin_native.tolist() if f in per.groups else [] for f in images.file]
    key = sc["group_by"]
    groups = key_groups(images[key].tolist())
    labels = balance_labels(cls, size, sc.get("balance_sizes", False))
    split = group_split(groups, labels, sc["ratios"], sc["trials"], sc["seed"])
    write_split_files(data, splits_dir, images.stem.tolist(), split, cfg["classes"])

    # ---- report -------------------------------------------------------------------------------
    images["split"] = split
    sizes = images.split.value_counts().reindex(SPLITS)
    inst = boxes.merge(images[["file", "split"]], left_on="image", right_on="file")

    def share(col):
        t = inst.groupby("split")[col].value_counts(normalize=True).unstack(0).reindex(
            columns=SPLITS)
        t["all"] = inst[col].value_counts(normalize=True)
        return t.map(lambda x: f"{x:.1%}" if pd.notna(x) else "–")

    per_group = (images.groupby(key).agg(images=("stem", "size"), split=("split", "first"),
                                         drone=("drone", "first"))
                 .sort_values("images", ascending=False))
    def overlap(held: pd.Series, train: pd.Series) -> dict:
        shared = set(held) & set(train)
        return {f"held-out {key}s also in train": f"{len(shared)} of {held.nunique()}",
                "held-out images affected": f"{held.isin(shared).mean():.1%}"}

    leak_rows = {}
    if "orig_split" in images:
        o = images.set_index("orig_split")[key]
        leak_rows["official val vs train"] = overlap(o.get("val", pd.Series(dtype=str)),
                                                     o.get("train", pd.Series(dtype=str)))
    ours = images.set_index("split")[key]
    leak_rows["this split: val vs train"] = overlap(ours.get("val"), ours.get("train"))
    leak_rows["this split: test vs train+val"] = overlap(
        ours.get("test"), pd.concat([ours.get("train"), ours.get("val")]))
    leak = pd.DataFrame(leak_rows).T

    md = [f"# Split report — {name}", "",
          f"**Method.** Official train and val are pooled ({len(images):,} labelled images) and "
          f"re-split {int(sc['ratios']['train'] * 100)}/{int(sc['ratios']['val'] * 100)}/"
          f"{int(sc['ratios']['test'] * 100)} by `{key}`: every image of one group stays in one "
          f"split. Groups are assigned by a {sc['trials']}-trial search + local refinement that "
          f"balances split sizes and per-class"
          f"{' and per-size-bin' if sc.get('balance_sizes') else ''} instance shares "
          f"(seed {sc['seed']}).", "",
          "## Sizes", "", sizes.to_frame("images").to_markdown(), "",
          f"Groups: {len(per_group)} (largest {per_group.images.max()} images, median "
          f"{per_group.images.median():.0f}).", "",
          "## Leakage", "", leak.to_markdown(), "",
          "## Images per drone", "",
          pd.crosstab(images.drone, images.split).reindex(columns=SPLITS).to_markdown(), "",
          "## Class share of instances", "", share("cls").to_markdown(), "",
          "## Size-bin share of instances (native-pixel √area)", "",
          share("bin_native").reindex(["tiny", "small", "medium", "large"]).to_markdown(), "",
          f"## Groups ({key} → split)", "", per_group.to_markdown(), ""]
    out = repo_path(f"reports/tables/split_{name}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md[:14]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
