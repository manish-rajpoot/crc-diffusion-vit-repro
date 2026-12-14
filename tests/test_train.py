"""Part 5: metrics, schedule, seeded data order, augmentation, test-set seal, checkpoint/resume, ledger rows."""
import copy
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import png_bytes
from crcdiff import ledger
from crcdiff.config import config_hash, load_config
from crcdiff.data import TestSealError, augment, batch_indices, channel_stats, load_tiles, rows_for_role
from crcdiff.manifest import sha256_bytes
from crcdiff.metrics import auroc_binary, classification_metrics, expected_calibration_error
from crcdiff.train import NonFiniteLossError, experiment_paths, final_test_evaluation, lr_at, train_run

ROOT = Path(__file__).resolve().parents[1]


# ---- metrics --------------------------------------------------------------------------------------------------------

def test_metrics_match_hand_computed_values():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    logits = np.full((6, 3), -5.0)
    logits[np.arange(6), pred] = 5.0
    m = classification_metrics(logits, y, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class_f1"] == pytest.approx({"a": 0.5, "b": 0.8, "c": 2 / 3})
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert m["n"] == 6 and m["ece_bins"] == 15


def test_auroc_handles_ties_and_degenerate_classes():
    assert auroc_binary([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert auroc_binary([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert auroc_binary([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert np.isnan(auroc_binary([0.1, 0.2], [0, 0]))


def test_ece_is_zero_when_calibrated_and_large_when_overconfident():
    prob = np.array([[1.0, 0.0]] * 4)
    assert expected_calibration_error(prob, np.array([0, 0, 0, 0])) == pytest.approx(0.0)
    assert expected_calibration_error(prob, np.array([1, 1, 1, 1])) == pytest.approx(1.0)
    half = np.array([[0.75, 0.25]] * 4)
    assert expected_calibration_error(half, np.array([0, 0, 0, 1])) == pytest.approx(0.0)


# ---- schedule, data order, augmentation ------------------------------------------------------------------------------

def test_lr_schedule_warms_up_linearly_then_decays_to_zero():
    assert lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_at(9, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(55, 1.0, 10, 100) == pytest.approx(0.5)
    assert lr_at(100, 1.0, 10, 100) == pytest.approx(0.0, abs=1e-12)
    assert lr_at(0, 1.0, 0, 100) == pytest.approx(1.0)


def test_data_order_is_a_pure_function_of_seed_and_step():
    n, bs = 50, 8
    a = [batch_indices(n, bs, 0, s).tolist() for s in range(20)]
    assert a == [batch_indices(n, bs, 0, s).tolist() for s in range(20)]
    assert a != [batch_indices(n, bs, 1, s).tolist() for s in range(20)]
    assert all(len(b) == bs for b in a)
    stream = [i for b in a for i in b]
    assert sorted(stream[:n]) == list(range(n)) and sorted(stream[n:2 * n]) == list(range(n))  # each epoch covers all
    assert stream[:n] != stream[n:2 * n] and stream[:n] != list(range(n))
    assert batch_indices(n, bs, 0, 13).tolist() == a[13]  # resume at any step gives the same batch


ACFG = {"hflip": True, "vflip": True, "rot90": True, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2}


@pytest.mark.gpu
def test_augmentation_is_seeded_and_keeps_shape_and_range():
    x = torch.rand(16, 3, 32, 32, device="cuda")
    a, b, c = augment(x, ACFG, 0, 5), augment(x, ACFG, 0, 5), augment(x, ACFG, 0, 6)
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, x)
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
    assert torch.equal(augment(x, {}, 0, 5), x)
    geo = augment(x, {"hflip": True, "vflip": True, "rot90": True}, 0, 5)  # geometry only permutes pixels
    assert torch.allclose(geo.sum((1, 2, 3)), x.sum((1, 2, 3)), atol=1e-3)


# ---- fixtures: a tiny project with git, cached tiles and a manifest ---------------------------------------------------

@pytest.fixture
def project(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "README").write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    cfg = load_config([ROOT / "config" / "smoke.yaml"])
    cfg["image"]["resolution"] = 32
    cfg["model"]["vit"].update(num_layers=1, num_heads=2, hidden_dim=32, mlp_dim=64)
    cfg["train"].update(total_steps=6, warmup_steps=2, eval_every=3, batch_size=8, eval_batch_size=16, lr=1e-3)
    rows, n = [], 0
    for role, per_class in (("train", 4), ("val", 2), ("test", 2)):
        for label, cls in enumerate(cfg["starc9"]["classes"]):
            for _ in range(per_class):
                n += 1
                data = png_bytes(n, 32)
                rel = f"cache/{role}/{cls}/t{n}.png"
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / rel).write_bytes(data)
                rows.append({"role": role, "class": cls, "label": str(label), "cache_path": rel, "cache_res": "32",
                             "cache_sha256": sha256_bytes(data)})
    return cfg, rows, tmp_path, {"starc9": "a" * 64}


def _tiles(rows, root, role, **kw):
    return load_tiles(rows_for_role(rows, role, **kw), root)


# ---- test-set seal ----------------------------------------------------------------------------------------------------

def test_test_role_is_sealed_without_final(project):
    _, rows, root, _ = project
    with pytest.raises(TestSealError, match="sealed"):
        rows_for_role(rows, "test")
    with pytest.raises(TestSealError):
        rows_for_role(rows, "test", final=False)
    assert len(rows_for_role(rows, "test", final=True)) == 18
    assert {r["role"] for r in rows_for_role(rows, "val")} == {"val"}
    with pytest.raises(ValueError, match="no rows"):
        rows_for_role(rows, "nonexistent")


def test_loader_verifies_tile_hashes(project):
    _, rows, root, _ = project
    x, y = _tiles(rows, root, "train")
    assert x.shape == (36, 3, 32, 32) and x.dtype == torch.uint8 and y.tolist() == [int(r["label"]) for r in rows[:36]]
    mean, std = channel_stats(x)
    assert len(mean) == 3 and all(0 < m < 1 for m in mean) and all(s > 0 for s in std)
    (root / rows[0]["cache_path"]).write_bytes(png_bytes(12345, 32))
    with pytest.raises(ValueError, match="manifest hash"):
        _tiles(rows, root, "train")


def test_sweep_script_never_requests_the_test_set():
    sweep = (ROOT / "scripts" / "s3_baseline_sweep.py").read_text(encoding="utf-8")
    assert '"--final"' not in sweep and "final_test_evaluation" not in sweep
    single = (ROOT / "scripts" / "s3_train_classifier.py").read_text(encoding="utf-8")
    assert single.count("final_test_evaluation(") == 1 and "if a.final:" in single
    assert 'rows_for_role(rows, "test"' not in single


@pytest.mark.gpu
def test_model_selection_on_the_test_role_is_refused(project):
    cfg, rows, root, hashes = project
    cfg["train"]["eval_role"] = "test"
    with pytest.raises(TestSealError, match="model selection"):
        train_run(cfg, "e", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)


# ---- training run, ledger, checkpoint/resume ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_run_trains_exact_step_budget_and_writes_an_auditable_ledger_row(project):
    cfg, rows, root, hashes = project
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    row = train_run(cfg, "exp1", tr, va, hashes, root, log=lambda s: None)
    assert row["kind"] == "run" and row["status"] == "Fully executed" and row["config_hash"] == config_hash(cfg)
    assert row["counts"] == {"train": 36, "val": 18, "optimizer_steps": 6, "batch_size": 8, "samples_seen": 48,
                             "n_synthetic": 0, "real_samples_seen": 48, "synthetic_samples_seen": 0}
    assert row["lambda"] == 0.0 and row["arm"] == "none" and row["execution"]["synthetic_in_host_ram"] is False
    assert [h["step"] for h in row["metrics"]["history"]] == [3, 6]
    assert row["test_evaluated"] is False and row["external_reference"] is False and row["pretrained"] is False
    assert row["manifest_hashes"] == hashes and len(row["git_commit"]) == 40 and len(row["init_fingerprint"]) == 16
    assert 0 <= row["metrics"]["best"]["macro_f1"] <= 1 and row["metrics"]["best_step"] in (3, 6)
    assert row["execution"]["tiles_on_gpu"] is True and row["execution"]["torch_cpu_threads"] >= 1
    p = experiment_paths(cfg, "exp1", root)
    assert p["best"].is_file() and p["final"].is_file() and not p["last"].exists()
    cks = ledger.read(p["ledger"], kind="checkpoint")
    assert row["checkpoint_sha256"] in {c["checkpoint_sha256"] for c in cks}
    assert row["final_checkpoint_sha256"] == cks[-1]["checkpoint_sha256"] and cks[-1]["step"] == 6
    assert row["test_checkpoint"] == "final" and row["resumed_from_step"] is None
    assert row["commits_touched"] == [row["git_commit"]] and row["determinism"]["deterministic"] is False
    assert ledger.verify_chain(p["ledger"])["rows"] == len(ledger.read(p["ledger"]))
    assert ledger.read(p["ledger"], kind="final_test_eval") == []
    n_rows = len(ledger.read(p["ledger"]))
    again = train_run(cfg, "exp1", tr, va, hashes, root, log=lambda s: None)  # a finished run is not repeated
    assert again["time"] == row["time"] and len(ledger.read(p["ledger"])) == n_rows


@pytest.mark.gpu
def test_gpu_gather_gives_the_same_batches_as_cpu_gather(project):
    """Moving the tiles to the GPU must not change what the model sees."""
    _, rows, root, _ = project
    x, y = _tiles(rows, root, "train")
    xg, yg = x.cuda(), y.cuda()
    for step in (0, 3, 7):
        idx = batch_indices(len(x), 8, 0, step)
        assert torch.equal(x[idx].cuda(), xg[idx.cuda()]) and torch.equal(y[idx].cuda(), yg[idx.cuda()])


def test_execution_settings_do_not_change_the_config_hash():
    """tiles_on_gpu / CPU threads are execution-only: an interrupted run must resume under the same hash."""
    cfg = load_config([ROOT / "config" / "amendment1.yaml", ROOT / "config" / "baselines_s3.yaml"])
    assert "tiles_on_gpu" not in cfg["train"] and "cpu_threads" not in cfg["train"]


@pytest.mark.gpu
def test_equal_step_budget_across_arms_and_seeded_reproducible_init(project):
    cfg, rows, root, hashes = project
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    aug = copy.deepcopy(cfg)
    aug["train"]["augmentation"]["kind"] = "classical"
    a = train_run(cfg, "none", tr, va, hashes, root, log=lambda s: None)
    b = train_run(aug, "classical", tr, va, hashes, root, log=lambda s: None)
    assert a["counts"]["optimizer_steps"] == b["counts"]["optimizer_steps"] == 6
    assert a["counts"]["samples_seen"] == b["counts"]["samples_seen"]
    assert a["init_fingerprint"] == b["init_fingerprint"] and a["config_hash"] != b["config_hash"]
    other = copy.deepcopy(cfg)
    other["seed"] = 1
    assert train_run(other, "seed1", tr, va, hashes, root, log=lambda s: None)["init_fingerprint"] != a["init_fingerprint"]


@pytest.mark.gpu
def test_interrupted_run_resumes_from_its_verified_checkpoint(project):
    cfg, rows, root, hashes = project
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")

    def crash(msg):
        if "step 3/6" in msg:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_run(cfg, "exp", tr, va, hashes, root, log=crash)
    p = experiment_paths(cfg, "exp", root)
    assert p["last"].is_file() and ledger.read(p["ledger"], kind="run") == []
    msgs = []
    row = train_run(cfg, "exp", tr, va, hashes, root, log=msgs.append)
    assert any("resumed from verified checkpoint at step 3" in m for m in msgs)
    assert row["resumes"] == 1 and [h["step"] for h in row["metrics"]["history"]] == [3, 6]
    assert row["resumed_from_step"] == 3 and row["resume_steps"] == [3] and len(row["commits_touched"]) == 1
    assert row["counts"]["optimizer_steps"] == 6


@pytest.mark.gpu
def test_resume_refuses_a_checkpoint_that_is_not_this_runs_own(project):
    from crcdiff.checkpoint import UntrustedCheckpointError

    cfg, rows, root, hashes = project
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    p = experiment_paths(cfg, "exp", root)
    p["dir"].mkdir(parents=True)
    torch.save({"format": "crcdiff-checkpoint-v1", "experiment_id": "exp", "config_hash": config_hash(cfg), "step": 3,
                "state": {}}, p["last"])  # e.g. a file copied in from elsewhere: never registered in the ledger
    with pytest.raises(UntrustedCheckpointError):
        train_run(cfg, "exp", tr, va, hashes, root, log=lambda s: None)


@pytest.mark.gpu
def test_non_finite_loss_stops_the_run_at_that_step(project):
    cfg, rows, root, hashes = project
    cfg["train"].update(lr=1e30, total_steps=30, eval_every=30, warmup_steps=1)
    with pytest.raises(NonFiniteLossError, match="step"):
        train_run(cfg, "nan", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)
    assert ledger.read(experiment_paths(cfg, "nan", root)["ledger"], kind="run") == []


# ---- final test evaluation ---------------------------------------------------------------------------------------------

@pytest.mark.gpu
def test_final_test_evaluation_needs_the_flag_is_logged_and_runs_once(project):
    cfg, rows, root, hashes = project
    train_run(cfg, "exp", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)
    led = experiment_paths(cfg, "exp", root)["ledger"]
    with pytest.raises(TestSealError, match="--final"):
        final_test_evaluation(cfg, "exp", rows, hashes, root)
    assert ledger.read(led, kind="final_test_eval") == []
    out = final_test_evaluation(cfg, "exp", rows, hashes, root, final=True)
    logged = ledger.read(led, kind="final_test_eval")
    assert [r["status"] for r in logged] == ["started", "completed"] and out["counts"] == {"test": 18}
    assert 0 <= out["metrics"]["macro_f1"] <= 1 and logged[0]["checkpoint_sha256"] == logged[1]["checkpoint_sha256"]
    run = ledger.read(led, kind="run")[-1]  # decision 16: the final-step checkpoint, not the best-validation one
    assert logged[0]["checkpoint_sha256"] == run["final_checkpoint_sha256"]
    with pytest.raises(TestSealError, match="already used"):
        final_test_evaluation(cfg, "exp", rows, hashes, root, final=True)
    with pytest.raises(RuntimeError, match="no completed training run"):
        final_test_evaluation(cfg, "never_trained", rows, hashes, root, final=True)
