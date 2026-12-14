"""CRCHistoPhenotypes re-split by source image (never by nucleus) and nested low-label subsets."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .labels import class_to_index
from .manifest import sha256_file


def scan_crc(root, classes, filename_regex: str) -> list[dict]:
    """One row per image file under root/<any split dir>/<class>/; the shipped split is kept only as provenance."""
    root, rx, idx = Path(root), re.compile(filename_regex), class_to_index(classes)
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        cls, m = p.parent.name, rx.match(p.name)
        if cls not in idx:
            raise ValueError(f"unexpected class folder '{cls}' for {p}")
        if not m:
            raise ValueError(f"filename does not match filename_regex: {p}")
        rows.append({"path": p.relative_to(root).as_posix(), "shipped_split": p.parent.parent.name, "class": cls,
                     "label": idx[cls], "src_image": int(m.group("src")), "nucleus": int(m.group("nucleus")),
                     "sha256": sha256_file(p)})
    if not rows:
        raise ValueError(f"no images found under {root}")
    return rows


def drop_exact_duplicates(rows: list[dict]) -> tuple[list[dict], dict]:
    """Keep the first file (by path) of each identical-content group; drop whole groups with conflicting labels."""
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["path"]):
        groups[r["sha256"]].append(r)
    kept, dropped, conflicts = [], [], []
    for g in groups.values():
        if len({r["class"] for r in g}) > 1:
            conflicts.append([r["path"] for r in g])
            continue
        kept.append(g[0])
        dropped += [r["path"] for r in g[1:]]
    kept.sort(key=lambda r: r["path"])
    return kept, {"n_in": len(rows), "n_kept": len(kept), "dropped_duplicates": dropped, "dropped_label_conflicts": conflicts}


class SplitBalanceError(ValueError):
    pass


def check_class_balance(rows: list[dict], classes, splits, min_class_share: float = 0.0,
                        class_key: str = "class", split_key: str = "split") -> None:
    """Hard failure if any class is missing from a split, or its share of that split is below the minimum."""
    for s in splits:
        sub = Counter(r[class_key] for r in rows if r[split_key] == s)
        n = sum(sub.values())
        for c in classes:
            if sub[c] == 0:
                raise SplitBalanceError(f"class '{c}' is missing from split '{s}'")
            if sub[c] / n < min_class_share:
                raise SplitBalanceError(
                    f"class '{c}' is {sub[c] / n:.4f} of split '{s}' ({sub[c]}/{n}), below min_class_share={min_class_share}")


def split_by_group(rows: list[dict], ratios: dict, seed: int, group_key: str = "src_image", classes=None,
                   min_class_share: float = 0.0, n_trials: int = 1000, class_key: str = "class") -> list[dict]:
    """Class-balanced grouping: assign whole groups to splits. Returns new rows with a 'split' column.

    ``n_trials`` seeded shuffles of the groups are tried; each puts the same number of groups in
    each split, and the one whose per-class distribution over splits is closest to the group ratios
    wins (first best trial on ties). Selection uses labels only, is fully determined by ``seed`` and
    does not depend on row order. Fails hard (:class:`SplitBalanceError`) if a class is missing from
    any split or its share of a split is below ``min_class_share``.
    """
    names = [k for k, v in ratios.items() if v > 0]
    if abs(sum(ratios.values()) - 1.0) > 1e-6 or any(v < 0 for v in ratios.values()):
        raise ValueError(f"split ratios must be non-negative and sum to 1, got {ratios}")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    groups = sorted({r[group_key] for r in rows})
    if len(groups) < len(names):
        raise ValueError(f"{len(groups)} groups cannot fill {len(names)} splits")
    counts = {k: max(1, round(ratios[k] * len(groups))) for k in names[:-1]}
    counts[names[-1]] = len(groups) - sum(counts.values())
    if counts[names[-1]] < 1:
        raise ValueError(f"ratios {ratios} leave no groups for '{names[-1]}' with {len(groups)} groups")
    classes = list(classes) if classes is not None else sorted({r[class_key] for r in rows})
    per_group = defaultdict(Counter)
    for r in rows:
        per_group[r[group_key]][r[class_key]] += 1
    total = Counter(r[class_key] for r in rows)
    absent = [c for c in classes if not total[c]]
    if absent:
        raise SplitBalanceError(f"classes {absent} do not occur in the data at all")
    target = {k: counts[k] / len(groups) for k in names}
    best = None
    for t in range(n_trials):
        order = list(groups)
        random.Random(f"split|{seed}|{t}").shuffle(order)
        assign, i, score = {}, 0, 0.0
        for k in names:
            got = Counter()
            for g in order[i:i + counts[k]]:
                assign[g] = k
                got.update(per_group[g])
            i += counts[k]
            score += sum((got[c] / total[c] - target[k]) ** 2 for c in classes)
        if best is None or score < best[0] - 1e-12:
            best = (score, assign)
    out = [{**r, "split": best[1][r[group_key]]} for r in rows]
    check_class_balance(out, classes, names, min_class_share, class_key)
    return out


def label_fraction_subsets(rows: list[dict], fractions, seed: int, split: str = "train") -> dict:
    """Nested, class-stratified subsets of the training split: {fraction: sorted paths}. Smaller ⊂ larger."""
    by_class = defaultdict(list)
    for r in rows:
        if r["split"] == split:
            by_class[r["class"]].append(r["path"])
    out = {f: [] for f in fractions}
    for cls in sorted(by_class):
        paths = sorted(by_class[cls])
        random.Random(f"labels|{seed}|{cls}").shuffle(paths)
        for f in fractions:
            if not 0 < f <= 1:
                raise ValueError(f"label fraction must be in (0, 1], got {f}")
            out[f] += paths[:max(1, round(f * len(paths)))]
    return {f: sorted(v) for f, v in out.items()}


def split_report(rows: list[dict], group_key: str = "src_image") -> dict:
    rep = {}
    for s in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == s]
        per = dict(sorted(Counter(r["class"] for r in sub).items()))
        rep[s] = {"n": len(sub), "groups": len({r[group_key] for r in sub}), "per_class": per,
                  "class_share": {c: round(v / len(sub), 4) for c, v in per.items()}}
    return rep
