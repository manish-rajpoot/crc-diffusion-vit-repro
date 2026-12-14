from collections import Counter
from pathlib import Path

import pytest

from crcdiff.config import load_config
from crcdiff.manifest import assert_disjoint
from crcdiff.splits import drop_exact_duplicates, label_fraction_subsets, scan_crc, split_by_group, split_report

ROOT = Path(__file__).resolve().parents[1]
RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}


@pytest.fixture
def rows(crc_tree):
    root, classes, rx = crc_tree
    return drop_exact_duplicates(scan_crc(root, classes, rx))[0]


def test_scan_parses_source_image_and_label(crc_tree):
    root, classes, rx = crc_tree
    rows = scan_crc(root, classes, rx)
    assert {r["src_image"] for r in rows} == set(range(1, 21))
    assert all(r["label"] == classes.index(r["class"]) for r in rows)
    assert all(r["path"].split("/")[1] == r["class"] for r in rows)


def test_scan_rejects_unparseable_filename(crc_tree):
    root, classes, rx = crc_tree
    (root / "train" / "others" / "mystery.jpeg").write_bytes(b"x")
    with pytest.raises(ValueError, match="filename_regex"):
        scan_crc(root, classes, rx)


def test_exact_duplicates_removed_and_label_conflicts_dropped(crc_tree):
    root, classes, rx = crc_tree
    all_rows = scan_crc(root, classes, rx)
    kept, rep = drop_exact_duplicates(all_rows)
    assert rep["dropped_duplicates"] == ["train/others/img3_9001.jpeg"]
    assert len(rep["dropped_label_conflicts"]) == 1 and len(rep["dropped_label_conflicts"][0]) == 2
    assert len(kept) == len(all_rows) - 3 and len({r["sha256"] for r in kept}) == len(kept)


def test_shipped_split_leaks_source_images(rows):
    with pytest.raises(AssertionError, match="leakage"):
        assert_disjoint(rows, "src_image", split_key="shipped_split")


def test_new_split_is_disjoint_by_source_image(rows):
    out = split_by_group(rows, RATIOS, seed=0)
    assert_disjoint(out, "src_image")
    assert_disjoint(out, "sha256")
    rep = split_report(out)
    assert {k: v["groups"] for k, v in rep.items()} == {"train": 12, "val": 4, "test": 4}
    assert sum(v["n"] for v in rep.values()) == len(rows)


@pytest.mark.parametrize("ratios,groups", [({"train": 0.7, "val": 0.1, "test": 0.2}, (14, 2, 4)),
                                           ({"train": 0.5, "val": 0.25, "test": 0.25}, (10, 5, 5)),
                                           ({"train": 0.8, "val": 0.0, "test": 0.2}, (16, 0, 4))])
def test_split_ratios_are_configurable(rows, ratios, groups):
    rep = split_report(split_by_group(rows, ratios, seed=0))
    assert tuple(rep.get(k, {"groups": 0})["groups"] for k in ("train", "val", "test")) == groups


def test_split_is_deterministic_and_seed_dependent(rows):
    a, b, c = (split_by_group(rows, RATIOS, seed=s) for s in (0, 0, 1))
    assert a == b and a != c


def test_split_ignores_row_order(rows):
    key = lambda out: {r["path"]: r["split"] for r in out}
    assert key(split_by_group(rows, RATIOS, 0)) == key(split_by_group(list(reversed(rows)), RATIOS, 0))


@pytest.mark.parametrize("bad", [{"train": 0.6, "val": 0.2, "test": 0.3}, {"train": 1.2, "val": -0.2, "test": 0.0}])
def test_invalid_ratios_rejected(rows, bad):
    with pytest.raises(ValueError):
        split_by_group(rows, bad, seed=0)


def test_label_fractions_nested_stratified_train_only(rows):
    out = split_by_group(rows, RATIOS, seed=0)
    train = {r["path"]: r["class"] for r in out if r["split"] == "train"}
    subs = label_fraction_subsets(out, [0.1, 0.2, 1.0], seed=0)
    assert set(subs[0.1]) < set(subs[0.2]) < set(subs[1.0]) == set(train)
    full = Counter(train.values())
    for f in (0.1, 0.2):
        got = Counter(train[p] for p in subs[f])
        assert got == {c: max(1, round(f * n)) for c, n in full.items()}
    assert subs == label_fraction_subsets(out, [0.1, 0.2, 1.0], seed=0)
    assert subs[0.1] != label_fraction_subsets(out, [0.1], seed=1)[0.1]


@pytest.mark.localdata
@pytest.mark.parametrize("name", ["Biomedical_small", "Biomedical_complete"])
def test_local_crc_copy_resplit_removes_leakage(name):
    """File names and hashes only; no image is decoded and no model is run."""
    cfg = load_config()["crc_histo"]
    root = ROOT / "Datasets" / name
    if not root.exists():
        pytest.skip(f"{root} not present")
    rows = scan_crc(root, cfg["classes"], cfg["filename_regex"])
    with pytest.raises(AssertionError, match="leakage"):
        assert_disjoint(rows, "src_image", split_key="shipped_split")
    rows, _ = drop_exact_duplicates(rows)
    out = split_by_group(rows, {"train": 0.5, "val": 0.25, "test": 0.25}, seed=0)
    assert_disjoint(out, "src_image")
    assert_disjoint(out, "sha256")
    assert len(out) == len(rows)
