import copy
import io

import pytest

from crcdiff.acquire import DownloadCapError, acquire, cross_role_duplicates, members_by_class, plan, sample_members
from crcdiff.config import ConfigError, load_config
from crcdiff.manifest import read_manifest, sha256_file, write_manifest

ROLES = ["train", "val", "test"]


def test_listing_maps_every_file_to_a_configured_class(fake_repo):
    cfg, factory, root = fake_repo
    by_class, rep = members_by_class(cfg, "tcga20k", factory, root)
    assert rep["per_class"] == {c: 6 for c in cfg["starc9"]["classes"]}
    assert rep["skipped"] == {"non_image:txt": 1}
    by_class, rep = members_by_class(cfg, "train", factory, root)
    assert rep["per_class"] == {c: 12 for c in cfg["starc9"]["classes"]}


def test_listing_is_cached_per_revision(fake_repo):
    cfg, factory, root = fake_repo
    members_by_class(cfg, "tcga20k", factory, root)
    n = len(factory.readers)
    members_by_class(cfg, "tcga20k", factory, root)
    assert len(factory.readers) == n


def test_sampling_is_seeded_and_not_the_first_n(fake_repo):
    cfg, factory, root = fake_repo
    by_class, _ = members_by_class(cfg, "train", factory, root)
    names = lambda picked: {c: [m["name"] for _, m in v] for c, v in picked.items()}
    a, b = names(sample_members(by_class, 3, 0, "train")), names(sample_members(by_class, 3, 0, "train"))
    other = names(sample_members(by_class, 3, 1, "train"))
    first_n = {c: sorted(m["name"] for _, m in v)[:3] for c, v in by_class.items()}
    assert a == b and a != other and a != first_n
    assert all(len(v) == 3 and len(set(v)) == 3 for v in a.values())


def test_sampling_all_and_too_many(fake_repo):
    cfg, factory, root = fake_repo
    by_class, _ = members_by_class(cfg, "train", factory, root)
    assert all(len(v) == 12 for v in sample_members(by_class, "all", 0, "train").values())
    with pytest.raises(ValueError, match="only 12"):
        sample_members(by_class, 13, 0, "train")


def test_undecided_roles_block_the_plan(fake_repo):
    _, factory, root = fake_repo
    with pytest.raises(ConfigError, match="undecided"):
        plan(load_config(), ROLES, factory, root)


def test_total_cap_is_enforced_before_any_tile_is_fetched(fake_repo):
    cfg, factory, root = fake_repo
    cfg = copy.deepcopy(cfg)
    cfg["starc9"]["download"]["max_total_tiles"] = 35  # smoke plan needs 36
    with pytest.raises(DownloadCapError):
        acquire(cfg, ROLES, factory, root)
    assert not (root / cfg["paths"]["data_root"] / "starc9").exists()


def test_same_source_cannot_serve_two_roles(fake_repo):
    cfg, factory, root = fake_repo
    cfg = copy.deepcopy(cfg)
    cfg["starc9"]["roles"]["val"] = cfg["starc9"]["roles"]["test"]
    with pytest.raises(ValueError, match="assigned to both"):
        plan(cfg, ROLES, factory, root)


def test_acquire_writes_cache_at_configured_resolution_with_hashes(fake_repo):
    from PIL import Image

    cfg, factory, root = fake_repo
    rows, stats = acquire(cfg, ROLES, factory, root)
    assert stats["tiles"] == len(rows) == 36 <= cfg["starc9"]["download"]["max_total_tiles"]
    assert stats["requests"] <= 36 + 11  # one request per tile (+ none for cached listings)
    idx = {c: i for i, c in enumerate(cfg["starc9"]["classes"])}
    for r in rows:
        assert r["label"] == idx[r["class"]] and f"/{r['class']}/" in r["cache_path"]
        assert sha256_file(root / r["cache_path"]) == r["cache_sha256"]
        assert Image.open(root / r["cache_path"]).size == (64, 64) and (r["orig_w"], r["orig_h"]) == (32, 32)
    assert {r["role"]: r["source"] for r in rows} == {"train": "train", "val": "stanford_small", "test": "tcga20k"}
    assert cross_role_duplicates(rows) == []


def test_roles_and_resolution_follow_the_config_not_the_proposal(fake_repo):
    from PIL import Image

    cfg, factory, root = fake_repo
    cfg = copy.deepcopy(cfg)
    cfg["starc9"]["roles"].update(val="tcga20k", test="stanford_large")
    cfg["starc9"]["tiles_per_class"].update(train=1, val=2, test=3)
    cfg["image"]["resolution"] = 48
    cfg["starc9"]["download"]["max_total_tiles"] = 54  # local fake zips, nothing is downloaded
    rows, _ = acquire(cfg, ROLES, factory, root)
    assert {r["role"]: r["source"] for r in rows} == {"train": "train", "val": "tcga20k", "test": "stanford_large"}
    assert len(rows) == 9 * (1 + 2 + 3) and {r["cache_res"] for r in rows} == {48}
    assert Image.open(root / rows[0]["cache_path"]).size == (48, 48)


def test_acquire_is_reproducible_and_reuses_originals(fake_repo):
    cfg, factory, root = fake_repo
    rows1, _ = acquire(cfg, ROLES, factory, root)
    rows2, stats2 = acquire(cfg, ROLES, factory, root)
    assert rows1 == rows2 and stats2["bytes_fetched"] == 0
    h1 = write_manifest(rows1, root / "m1.csv", sort_keys=["role", "class", "member"])
    h2 = write_manifest(list(reversed(rows2)), root / "m2.csv", sort_keys=["role", "class", "member"])
    assert h1 == h2


def test_manifest_roundtrip_and_tamper_detection(fake_repo):
    cfg, factory, root = fake_repo
    rows, _ = acquire(cfg, ["train"], factory, root)
    write_manifest(rows, root / "m.csv", sort_keys=["class", "member"])
    back = read_manifest(root / "m.csv")
    assert len(back) == len(rows) and back[0].keys() == rows[0].keys()
    with (root / "m.csv").open("ab") as f:
        f.write(b"x\n")
    with pytest.raises(ValueError, match="SHA-256"):
        read_manifest(root / "m.csv")


def test_cross_role_duplicate_detection():
    rows = [{"orig_sha256": "a", "role": "train"}, {"orig_sha256": "a", "role": "test"}, {"orig_sha256": "b", "role": "val"}]
    assert cross_role_duplicates(rows) == ["a"]
