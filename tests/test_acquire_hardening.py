"""M4 and the minor review items: resume/verify, atomic writes, expected totals, strict evaluation
sources, unique cache paths, cross-role duplicates, manifest sidecar."""
import copy
import zipfile

import pytest

import crcdiff.acquire as acq
from conftest import png_bytes
from crcdiff.acquire import CountMismatchError, LeakageError, acquire, manifest_path, members_by_class, plan, run_acquisition
from crcdiff.labels import UnknownClassError
from crcdiff.manifest import read_manifest, sha256_file, write_manifest

ROLES = ["train", "val", "test"]


def _orig(cfg, root, row):
    return root / cfg["paths"]["data_root"] / "starc9" / row["source"] / row["class"] / row["member"].split("/")[-1]


def test_corrupt_or_truncated_original_is_refetched_not_reused(fake_repo):
    cfg, factory, root = fake_repo
    rows1, _ = acquire(cfg, ROLES, factory, root)
    a, b = _orig(cfg, root, rows1[0]), _orig(cfg, root, rows1[1])
    good = a.read_bytes()
    a.write_bytes(good[:-10])                  # truncated (interrupted download)
    b.write_bytes(bytes(len(b.read_bytes())))  # right size, wrong content (CRC differs)
    rows2, stats = acquire(cfg, ROLES, factory, root)
    assert stats["stale_originals_refetched"] == 2 and stats["fetched"] == 2 and stats["reused"] == 34
    assert rows2 == rows1 and a.read_bytes() == good


def test_resume_after_interruption_fetches_only_the_missing_tiles(fake_repo):
    cfg, factory, root = fake_repo
    rows1, _ = acquire(cfg, ROLES, factory, root)
    for r in rows1[:5]:
        _orig(cfg, root, r).unlink()
        (root / r["cache_path"]).unlink()
    rows2, stats = acquire(cfg, ROLES, factory, root)
    assert stats["fetched"] == 5 and stats["reused"] == 31 and rows2 == rows1
    assert all((root / r["cache_path"]).is_file() for r in rows2)


def test_writes_are_atomic_and_leave_no_temp_files(fake_repo, monkeypatch):
    import crcdiff.manifest as man

    cfg, factory, root = fake_repo
    calls, real = [], man.os.replace
    monkeypatch.setattr(man.os, "replace", lambda s, d: (calls.append((str(s), str(d))), real(s, d))[1])
    acquire(cfg, ["train"], factory, root)
    assert len(calls) >= 36 and all(s.endswith(".tmp") and not d.endswith(".tmp") for s, d in calls)
    assert not list(root.rglob("*.tmp"))


def test_atomic_rename_retries_a_briefly_locked_file_then_gives_up_cleanly(tmp_path, monkeypatch):
    import crcdiff.manifest as man

    real, calls = man.os.replace, []

    def flaky(s, d):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        return real(s, d)

    monkeypatch.setattr(man.time, "sleep", lambda s: None)
    monkeypatch.setattr(man.os, "replace", flaky)
    man.atomic_write_bytes(tmp_path / "a.bin", b"data")
    assert (tmp_path / "a.bin").read_bytes() == b"data" and len(calls) == 3

    def locked(s, d):
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(man.os, "replace", locked)
    with pytest.raises(PermissionError):
        man.atomic_write_bytes(tmp_path / "b.bin", b"data", attempts=3)
    assert not (tmp_path / "b.bin").exists() and not list(tmp_path.glob("*.tmp"))


def test_token_is_read_from_the_named_environment_variable_only(fake_repo, monkeypatch):
    cfg, _, _ = fake_repo
    seen = {}
    monkeypatch.setattr(acq, "HttpRangeReader", lambda url, **kw: seen.update(kw) or "reader")
    monkeypatch.setenv("MY_TOKEN_VAR", "hf_abc")
    cfg["starc9"]["download"]["token_env"] = "MY_TOKEN_VAR"
    acq.default_reader_factory(cfg)("x.zip")
    assert seen["token"] == "hf_abc"
    monkeypatch.delenv("MY_TOKEN_VAR")
    acq.default_reader_factory(cfg)("x.zip")
    assert seen["token"] is None
    assert "hf_abc" not in str(cfg)


def test_expected_total_mismatch_is_fatal(fake_repo):
    cfg, factory, root = fake_repo
    cfg["starc9"]["sources"]["tcga20k"]["expected_total"] = 20000
    with pytest.raises(CountMismatchError, match="expected 20000"):
        plan(cfg, ROLES, factory, root)


def test_unknown_class_folder_is_fatal_for_evaluation_sources(fake_repo, tmp_path):
    cfg, factory, root = fake_repo
    cfg["starc9"]["sources"]["tcga20k"]["expected_total"] = None
    with zipfile.ZipFile(tmp_path / "repo" / cfg["starc9"]["sources"]["tcga20k"]["path"], "a") as z:
        z.writestr("TCGA-FOLDER/XYZ/XYZ_0001.png", png_bytes(999))
    with pytest.raises(UnknownClassError, match="unknown class folders"):
        plan(cfg, ["train", "test"], factory, root)
    _, rep = members_by_class(cfg, "tcga20k", factory, root)  # non-strict: reported, never guessed
    assert rep["skipped"]["unknown_class:XYZ"] == 1


def test_cache_paths_must_be_unique(fake_repo, tmp_path):
    cfg, factory, root = fake_repo
    cfg["starc9"]["sources"]["stanford_small"]["expected_total"] = None
    cfg["starc9"]["tiles_per_class"]["val"] = "all"
    cfg["starc9"]["download"]["max_total_tiles"] = 200
    with zipfile.ZipFile(tmp_path / "repo" / cfg["starc9"]["sources"]["stanford_small"]["path"], "a") as z:
        z.writestr("SMALL-FOLDER/extra/ADI/ADI_0001.png", png_bytes(998))  # same class and file name as an existing tile
    with pytest.raises(ValueError, match="not unique"):
        acquire(cfg, ["val"], factory, root)
    assert not (root / cfg["paths"]["data_root"] / "starc9").exists()  # refused before any download


def test_run_acquisition_writes_manifest_and_verifies_counts(fake_repo):
    cfg, factory, root = fake_repo
    out = run_acquisition(cfg, ROLES, factory, root)
    assert out["tiles"] == 36 and out["cross_role_exact_duplicates"] == 0
    assert out["per_role"]["train"] == {c: 2 for c in cfg["starc9"]["classes"]}
    path = manifest_path(cfg, ROLES, root)
    assert path.is_file() and sha256_file(path) == out["manifest_sha256"] and len(read_manifest(path)) == 36
    other = copy.deepcopy(cfg)
    other["train"]["lr"] = 123.0                    # training settings do not rename the data manifest
    assert manifest_path(other, ROLES, root) == path
    other["starc9"]["download"]["sample_seed"] = 1  # data settings do
    assert manifest_path(other, ROLES, root) != path


def test_cross_role_duplicates_raise_and_no_manifest_is_written(fake_repo, monkeypatch):
    cfg, factory, root = fake_repo
    real = acq.acquire

    def leaky(*a, **k):
        rows, stats = real(*a, **k)
        test_row = next(r for r in rows if r["role"] == "test")
        next(r for r in rows if r["role"] == "train")["orig_sha256"] = test_row["orig_sha256"]
        return rows, stats

    monkeypatch.setattr(acq, "acquire", leaky)
    with pytest.raises(LeakageError, match="more than one role"):
        run_acquisition(cfg, ROLES, factory, root)
    assert not manifest_path(cfg, ROLES, root).exists()


def test_acquisition_script_uses_the_checked_entry_point():
    """The script must go through run_acquisition (which raises on duplicates), not write a manifest itself."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "s2_acquire.py").read_text(encoding="utf-8")
    names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)}
    assert "run_acquisition" in names and "write_manifest" not in names and "acquire" not in names


def test_missing_cache_file_or_wrong_count_fails_verification(fake_repo):
    cfg, factory, root = fake_repo
    rows, stats = acquire(cfg, ROLES, factory, root)
    with pytest.raises(CountMismatchError, match="expected"):
        acq.verify_counts(cfg, rows[1:], stats, root)
    (root / rows[0]["cache_path"]).unlink()
    with pytest.raises(CountMismatchError, match="cache file missing"):
        acq.verify_counts(cfg, rows, stats, root)


def test_read_manifest_requires_the_sha256_sidecar(tmp_path):
    rows = [{"a": "1", "b": "x"}, {"a": "0", "b": "y"}]
    write_manifest(rows, tmp_path / "m.csv", sort_keys=["a"])
    assert [r["a"] for r in read_manifest(tmp_path / "m.csv")] == ["0", "1"]
    (tmp_path / "m.csv.sha256").unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        read_manifest(tmp_path / "m.csv")
    assert len(read_manifest(tmp_path / "m.csv", verify=False)) == 2


def test_write_manifest_sorts_only_when_asked(tmp_path):
    rows = [{"a": "2"}, {"a": "1"}]
    h_unsorted = write_manifest(rows, tmp_path / "u.csv")
    h_sorted = write_manifest(rows, tmp_path / "s.csv", sort_keys=["a"])
    assert [r["a"] for r in read_manifest(tmp_path / "u.csv")] == ["2", "1"] and h_unsorted != h_sorted
    assert "only when" in write_manifest.__doc__
