"""M3: class-balanced grouping of source images, with hard failures and per-split class counts."""
from collections import Counter

import pytest

from crcdiff.manifest import assert_disjoint
from crcdiff.splits import (SplitBalanceError, check_class_balance, drop_exact_duplicates, scan_crc, split_by_group,
                            split_report)

RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
CLASSES = ["epithelial", "fibroblast", "inflammatory", "others"]


def _skewed_rows():
    """30 source images; the rare class 'others' occurs in only 9 of them, with very uneven counts."""
    out, n = [], 0
    for src in range(1, 31):
        per = {"epithelial": 20 + src % 7, "fibroblast": 10 + src % 5, "inflammatory": 15 + src % 3,
               "others": (3 * src if src % 10 in (1, 4, 7) else 0)}
        for cls, k in per.items():
            for _ in range(k):
                n += 1
                out.append({"path": f"train/{cls}/img{src}_{n}.jpeg", "class": cls, "src_image": src, "sha256": f"h{n}"})
    return out


def test_balanced_split_has_every_class_in_every_split_and_reports_counts():
    rows = _skewed_rows()
    out = split_by_group(rows, RATIOS, seed=0, classes=CLASSES, min_class_share=0.05)
    assert_disjoint(out, "src_image")
    rep = split_report(out)
    assert {k: v["groups"] for k, v in rep.items()} == {"train": 18, "val": 6, "test": 6}
    for s in ("train", "val", "test"):
        assert set(rep[s]["per_class"]) == set(CLASSES) and min(rep[s]["per_class"].values()) > 0
        assert rep[s]["class_share"]["others"] >= 0.05
        assert sum(rep[s]["per_class"].values()) == rep[s]["n"]


def test_balanced_split_is_closer_to_the_ratios_than_a_single_shuffle():
    rows = _skewed_rows()
    total = Counter(r["class"] for r in rows)

    def worst(out):
        rep = split_report(out)
        return max(abs(rep[s]["per_class"].get(c, 0) / total[c] - RATIOS[s]) for s in RATIOS for c in CLASSES)

    balanced = worst(split_by_group(rows, RATIOS, seed=0, classes=CLASSES))
    single = []
    for seed in range(10):
        try:
            single.append(worst(split_by_group(rows, RATIOS, seed=seed, classes=CLASSES, n_trials=1)))
        except SplitBalanceError:
            single.append(1.0)
    assert balanced < sorted(single)[len(single) // 2]


def test_balanced_split_fixed_seed_and_row_order_independent():
    rows = _skewed_rows()
    key = lambda out: {r["path"]: r["split"] for r in out}  # noqa: E731
    a = key(split_by_group(rows, RATIOS, seed=3, classes=CLASSES))
    assert a == key(split_by_group(rows, RATIOS, seed=3, classes=CLASSES))
    assert a == key(split_by_group(list(reversed(rows)), RATIOS, seed=3, classes=CLASSES))
    assert a != key(split_by_group(rows, RATIOS, seed=4, classes=CLASSES))


def test_missing_class_is_a_hard_failure():
    rows = [r for r in _skewed_rows() if r["class"] != "others" or r["src_image"] == 1]  # rare class in ONE image only
    with pytest.raises(SplitBalanceError, match="missing from split"):
        split_by_group(rows, RATIOS, seed=0, classes=CLASSES)
    with pytest.raises(SplitBalanceError, match="do not occur"):
        split_by_group([r for r in rows if r["class"] != "others"], RATIOS, seed=0, classes=CLASSES)


def test_class_share_below_configured_minimum_is_a_hard_failure():
    rows = _skewed_rows()
    with pytest.raises(SplitBalanceError, match="below min_class_share=0.5"):
        split_by_group(rows, RATIOS, seed=0, classes=CLASSES, min_class_share=0.5)
    out = split_by_group(rows, RATIOS, seed=0, classes=CLASSES)
    check_class_balance(out, CLASSES, ["train", "val", "test"], 0.05)
    with pytest.raises(SplitBalanceError):
        check_class_balance([r for r in out if not (r["split"] == "val" and r["class"] == "others")], CLASSES, ["val"])


def test_duplicate_policy_is_unchanged(crc_tree):
    """Conflicting-label duplicates: the whole group is dropped. Same-label duplicates: exactly one is kept."""
    root, classes, rx = crc_tree
    kept, _ = drop_exact_duplicates(scan_crc(root, classes, rx))
    paths = {r["path"] for r in kept}
    assert not paths & {"train/epithelial/img5_9003.jpeg", "test/fibroblast/img9_9004.jpeg"}
    assert len(paths & {"train/others/img3_9001.jpeg", "train/others/img17_9002.jpeg"}) == 1
