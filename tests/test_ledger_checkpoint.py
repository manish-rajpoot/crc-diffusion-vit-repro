"""M5 (ledger audit fields) and M2 (single checkpoint module that accepts only this project's checkpoints)."""
import subprocess

import pytest
import torch

from crcdiff import checkpoint, ledger
from crcdiff.checkpoint import UntrustedCheckpointError

COMMIT = "a" * 40
RUN = {"experiment_id": "e1", "status": "Tested", "config_hash": "c1", "seed": 0, "split_hash": None, "counts": {},
       "duration_s": 1.0, "metrics": {}, "git_commit": COMMIT, "git_dirty": False, "manifest_hashes": {"starc9": "b" * 64},
       "init_fingerprint": "f" * 16, "external_reference": False, "test_evaluated": False, "resumed_from_step": None,
       "commits_touched": [COMMIT]}


@pytest.mark.parametrize("field", ["git_commit", "git_dirty", "manifest_hashes", "init_fingerprint",
                                   "external_reference", "test_evaluated", "config_hash", "split_hash"])
def test_run_row_requires_audit_fields(tmp_path, field):
    row = {k: v for k, v in RUN.items() if k != field}
    with pytest.raises(ValueError, match=field):
        ledger.append(tmp_path / "l.jsonl", row)
    assert not (tmp_path / "l.jsonl").exists()


@pytest.mark.parametrize("field,bad", [("git_commit", "abc123"), ("git_dirty", "no"), ("manifest_hashes", {"starc9": "short"}),
                                       ("manifest_hashes", "x"), ("init_fingerprint", ""), ("external_reference", None),
                                       ("test_evaluated", 0)])
def test_run_row_rejects_malformed_audit_fields(tmp_path, field, bad):
    with pytest.raises(ValueError, match=field):
        ledger.append(tmp_path / "l.jsonl", {**RUN, field: bad})


def test_rows_are_appended_with_kind_and_read_back(tmp_path):
    p = tmp_path / "l.jsonl"
    ledger.append(p, RUN)
    ledger.append(p, {"experiment_id": "e1", "status": "started", "config_hash": "c1", "checkpoint_sha256": "d" * 64,
                      "manifest_hashes": {"starc9": "b" * 64}, "metrics": {}, "git_commit": COMMIT, "git_dirty": True},
                  kind="final_test_eval")
    assert [r["kind"] for r in ledger.read(p)] == ["run", "final_test_eval"]
    assert len(ledger.read(p, kind="final_test_eval")) == 1 and ledger.read(p, kind="checkpoint") == []
    with pytest.raises(ValueError, match="unknown ledger row kind"):
        ledger.append(p, RUN, kind="other")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        ledger.append(p, {"experiment_id": "e1"}, kind="final_test_eval")


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    return tmp_path


def test_git_state_reports_commit_and_code_dirtiness(repo):
    st = ledger.git_state(repo)
    assert len(st["git_commit"]) == 40 and st["git_dirty"] is False
    (repo / "docs" / "note.md").write_text("docs do not change results\n")
    (repo / "paper.pdf").write_bytes(b"%PDF")
    assert ledger.git_state(repo)["git_dirty"] is False
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert ledger.git_state(repo)["git_dirty"] is True
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "src" / "new.py").write_text("y = 1\n")  # untracked code also counts
    assert ledger.git_state(repo)["git_dirty"] is True


def test_git_state_fails_outside_a_repository(tmp_path):
    with pytest.raises(RuntimeError):
        ledger.git_state(tmp_path / "nowhere")


# ---- checkpoint.py -------------------------------------------------------------------------------------------------

@pytest.fixture
def saved(repo):
    led, path = repo / "runs" / "ledger.jsonl", repo / "runs" / "ck" / "e1.pt"
    state = {"model": {"w": torch.arange(6.0).reshape(2, 3)}, "step": 7}
    digest = checkpoint.save_checkpoint(path, state, experiment_id="e1", config_hash="c1", step=7, ledger_path=led, root=repo)
    return led, path, digest


@pytest.mark.gpu
def test_checkpoint_roundtrip_is_registered_and_verified(saved):
    led, path, digest = saved
    row = ledger.read(led, kind="checkpoint")[0]
    assert row["checkpoint_sha256"] == digest and row["experiment_id"] == "e1" and len(row["git_commit"]) == 40
    assert not list(path.parent.glob("*.tmp"))
    out = checkpoint.load_checkpoint(path, experiment_id="e1", config_hash="c1", ledger_path=led)
    assert out["sha256"] == digest and out["step"] == 7
    assert out["state"]["model"]["w"].is_cuda and out["state"]["model"]["w"].sum().item() == 15.0
    lin = torch.nn.Linear(3, 2, bias=False).cuda()
    checkpoint.restore(lin, {"weight": out["state"]["model"]["w"]})
    assert torch.equal(lin.weight.detach(), out["state"]["model"]["w"])


@pytest.mark.parametrize("want", [{"experiment_id": "other", "config_hash": "c1"}, {"experiment_id": "e1", "config_hash": "zz"}])
def test_checkpoint_from_another_experiment_or_config_is_refused(saved, want):
    led, path, _ = saved
    with pytest.raises(UntrustedCheckpointError, match="another experiment"):
        checkpoint.load_checkpoint(path, ledger_path=led, **want)


def test_external_checkpoint_is_refused_before_deserialising(saved, monkeypatch):
    """A file this project did not write (e.g. downloaded pretrained weights) never reaches torch.load."""
    led, path, _ = saved
    foreign = path.with_name("imagenet_vit.pt")
    torch.save({"format": checkpoint.FORMAT, "experiment_id": "e1", "config_hash": "c1", "step": 0, "state": {}}, foreign)

    def boom(*a, **k):
        raise AssertionError("torch.load reached for an unregistered file")

    monkeypatch.setattr(torch, "load", boom)
    with pytest.raises(UntrustedCheckpointError, match="not in the ledger"):
        checkpoint.load_checkpoint(foreign, experiment_id="e1", config_hash="c1", ledger_path=led)


def test_tampered_checkpoint_and_missing_ledger_and_urls_are_refused(saved, tmp_path):
    led, path, _ = saved
    with pytest.raises(UntrustedCheckpointError, match="not in the ledger"):
        checkpoint.load_checkpoint(path, experiment_id="e1", config_hash="c1", ledger_path=tmp_path / "empty.jsonl")
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(UntrustedCheckpointError, match="not in the ledger"):
        checkpoint.load_checkpoint(path, experiment_id="e1", config_hash="c1", ledger_path=led)
    with pytest.raises(UntrustedCheckpointError, match="local files only"):
        checkpoint.load_checkpoint("https://example.invalid/vit.pt", experiment_id="e1", config_hash="c1", ledger_path=led)
