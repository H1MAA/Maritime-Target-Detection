"""Leakage-safe split for frames sampled from surveillance video.

Every SeaShips frame carries a burnt-in camera name and timestamp (read by `mtd.data.osd`).
Frames of the same camera within `max_dt` seconds of each other form one recording group;
frames whose timestamp could not be read are attached to a recording through consecutive-id
continuity (ship box carries over, or near-identical background). Whole groups are assigned to
train / val / test, balancing split sizes and per-class instance shares.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np

from mtd.data.dedup import hamming_matrix

Box = tuple[str, tuple[float, float, float, float]]  # (class, (x1, y1, x2, y2))


def max_same_class_iou(a: Sequence[Box], b: Sequence[Box]) -> float:
    """Highest IoU between any two boxes of the same class in two images."""
    best = 0.0
    for ca, (ax1, ay1, ax2, ay2) in a:
        for cb, (bx1, by1, bx2, by2) in b:
            if ca != cb:
                continue
            iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            best = max(best, inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter))
    return best


def temporal_links(boxes: Sequence[Sequence[Box]], hashes: np.ndarray, max_gap: int,
                   iou_thr: float, hash_thr: int) -> list[tuple[int, int]]:
    """Links (i, j), 0 < j - i <= max_gap, between time-ordered frames of the same recording.

    Box carry-over handles pan/tilt cameras (background hash unstable); hash similarity handles
    static views where different ships enter and leave.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    links = []
    for g in range(1, max_gap + 1):
        idx = np.arange(len(boxes) - g)
        xor = np.bitwise_xor(hashes[idx], hashes[idx + g])
        dist = hamming_matrix(xor, np.zeros(1, dtype=np.uint64))[:, 0]  # popcount of xor
        for i in idx:
            if dist[i] <= hash_thr or max_same_class_iou(boxes[i], boxes[i + g]) >= iou_thr:
                links.append((int(i), int(i + g)))
    return sorted(links)


def assign_blocks(blocks: np.ndarray, labels: Sequence[str | Sequence[str]],
                  ratios: Mapping[str, float], trials: int = 2000, seed: int = 0) -> np.ndarray:
    """Split name per block (index = block id) balancing split sizes and per-split class shares.

    `labels` holds one class per image, or a list of classes per image (one per box) to balance
    instances. Random search over block orderings (each fills splits to their target image
    counts), then a local search that moves single blocks between splits while the cost decreases.
    """
    per_image = [[lab] if isinstance(lab, str) else list(lab) for lab in labels]
    n_blocks = blocks.max() + 1
    sizes = np.bincount(blocks, minlength=n_blocks)
    names = list(ratios)
    target = np.array([ratios[s] for s in names])
    edges = np.cumsum(target) * len(blocks)
    classes = sorted({c for labs in per_image for c in labs})
    col = {c: k for k, c in enumerate(classes)}
    counts = np.zeros((n_blocks, len(classes)))  # instances per (block, class)
    for blk, labs in zip(blocks, per_image):
        for c in labs:
            counts[blk, col[c]] += 1
    overall = counts.sum(0) / counts.sum()

    def cost(assign: np.ndarray) -> float:  # assign: split index per block
        per_split = np.zeros((len(names), len(classes)))
        np.add.at(per_split, assign, counts)
        n = per_split.sum(1)
        if (n == 0).any():
            return np.inf
        share = n / n.sum()
        dist = per_split / n[:, None]
        # size error relative to target + class-share error relative to the class's overall share
        # (worst class per split + mean over classes, so one badly-off class cannot hide)
        return float((np.abs(share - target) / target).sum()
                     + (rel := np.abs(dist - overall) / overall).max(1).sum() + rel.mean(1).sum())

    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(trials):
        order = rng.permutation(n_blocks)
        mid = np.cumsum(sizes[order]) - sizes[order] / 2  # block centre on the cumulative axis
        assign = np.empty(n_blocks, dtype=np.int64)
        assign[order] = np.minimum(np.searchsorted(edges, mid), len(names) - 1)
        c = cost(assign)
        if c < best_cost:
            best, best_cost = assign, c

    # local refinement: move single blocks to another split while that lowers the cost
    improved = True
    while improved:
        improved = False
        for b in range(n_blocks):
            for s in range(len(names)):
                if s == best[b]:
                    continue
                cand = best.copy()
                cand[b] = s
                c = cost(cand)
                if c < best_cost - 1e-12:
                    best, best_cost, improved = cand, c, True
    return np.array(names)[best]


def _union_find(n: int):
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        parent[find(i)] = find(j)

    return find, union


def recording_groups(cameras: Sequence[str | None], seconds: Sequence[float | None], max_dt: float,
                     links: Sequence[tuple[int, int]]) -> np.ndarray:
    """Group id per image: one recording = same camera, frames within `max_dt` s (chained).

    Timestamps decide whenever they can: a frame is *timed* when its time chain holds at least two
    frames (an isolated time is likely an OCR misread). `links` (id-neighbour continuity) only
    place the untimed frames: untimed frames joined by links form a component, and the component
    joins the single timed recording it shares the most links with. Between two frames with a
    read time, a link counts only if the times agree (within `max_dt`; it then repairs a misread or
    unread camera name): a fixed camera's background looks alike on every day, so a link never
    overrides the clock.
    """
    n = len(cameras)
    find, union = _union_find(n)
    by_cam: dict[str, list[int]] = {}
    for i, (c, t) in enumerate(zip(cameras, seconds)):
        if c is not None and t is not None and not np.isnan(t):
            by_cam.setdefault(c, []).append(i)
    for idx in by_cam.values():
        idx.sort(key=lambda i: seconds[i])
        for a, b in pairwise(idx):
            if seconds[b] - seconds[a] <= max_dt:
                union(a, b)
    t = np.array([np.nan if x is None else x for x in seconds], dtype=float)
    for i, j in links:  # times agree but the camera reads differ (or one is unread): trust time
        if abs(t[i] - t[j]) <= max_dt:  # False when either time is unknown
            union(i, j)
    rec = np.array([find(i) for i in range(n)])
    timed = np.bincount(rec, minlength=n)[rec] >= 2

    ufind, uunion = _union_find(n)
    for i, j in links:
        if not timed[i] and not timed[j]:
            uunion(i, j)
    votes: dict[int, Counter] = {}
    for i, j in links:
        if timed[i] != timed[j]:
            u, w = (j, i) if timed[i] else (i, j)
            votes.setdefault(ufind(u), Counter())[rec[w]] += 1
    keys = []
    for i in range(n):
        if timed[i]:
            keys.append(("rec", int(rec[i])))
        else:
            v = votes.get(ufind(i))
            keys.append(("rec", v.most_common(1)[0][0]) if v else ("untimed", ufind(i)))
    _, groups = np.unique([f"{k}:{x}" for k, x in keys], return_inverse=True)
    return groups


def group_split(groups: np.ndarray, labels: Sequence[str | Sequence[str]],
                ratios: Mapping[str, float], trials: int = 2000, seed: int = 0) -> np.ndarray:
    """Split name per image; every group goes to exactly one split."""
    groups = np.asarray(groups)
    return assign_blocks(groups, labels, ratios, trials, seed)[groups]


def min_cross_split_time_gap(cameras: Sequence[str | None], seconds: Sequence[float | None],
                             split: Sequence[str]) -> float:
    """Smallest time gap (s) between two images of the same camera that are in different splits."""
    best = np.inf
    by_cam: dict[str, list[tuple[float, str]]] = {}
    for c, t, s in zip(cameras, seconds, split):
        if c is not None and t is not None and not np.isnan(t):
            by_cam.setdefault(c, []).append((t, s))
    for items in by_cam.values():
        items.sort()
        last: dict[str, float] = {}
        for t, s in items:
            for other, tl in last.items():
                if other != s:
                    best = min(best, t - tl)
            last[s] = t
    return float(best)


def key_groups(keys: Sequence[str | None]) -> np.ndarray:
    """Group id per image from a metadata key (e.g. SeaDronesSee source video)."""
    missing = [i for i, k in enumerate(keys) if k is None or (isinstance(k, float) and np.isnan(k))]
    if missing:
        raise ValueError(f"images without a group key: {missing[:10]}")
    _, groups = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    return groups


def balance_labels(classes: Sequence[Sequence[str]], sizes: Sequence[Sequence[str]],
                   balance_sizes: bool) -> list[list[str]]:
    """Per-image instance labels for `assign_blocks`; optionally size-bin tokens too, so tiny and
    small targets are spread over the splits like the classes are."""
    if not balance_sizes:
        return [list(c) for c in classes]
    return [list(c) + [f"size:{s}" for s in sz] for c, sz in zip(classes, sizes)]
