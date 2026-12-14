"""S8: synthetic mixing in the classifier trainer (decisions 36-38): union batch stream, class balance, lambda = 0
equals the real-only (S3) stream, nested prefixes, shard/manifest verification, resume, and static checks of the
S8 scripts (validation only, never the test set)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from crcdiff import ledger, pool
from crcdiff.config import config_hash, load_config
from crcdiff.data import batch_indices, epoch_permutation, gather_mixed, mixed_stream_counts
from crcdiff.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_train import _tiles, project  # noqa: E402,F401  (fixture reused)

N_CLASSES, N_REAL_PC, BS, STEPS = 9, 2000, 32, 22500
CFG_FILES = [ROOT / "config" / "amendment1.yaml", ROOT / "config" / "baselines_s3.yaml", ROOT / "config" / "s8_arms.yaml"]


def fake_pool(root, n_classes=9, per_round=2, rounds=10, res=8, name="pool"):
    """A tiny nested pool on disk; pixel (0,0,0) of image (class c, index i) encodes (c, i). Returns manifest path, sha."""
    shards = []
    for r in range(rounds):
        for c in range(n_classes):
            x = np.zeros((per_round, 3, res, res), dtype=np.uint8)
            for j, (_, i) in enumerate(pool.round_items(r, per_round, c)):
                x[j, 0, 0, 0], x[j, 1, 0, 0] = c, i
            rel = pool.shard_relpath(name, r, c, f"C{c}")
            shards.append({"path": rel, "sha256": pool.save_shard(root, rel, x), "round": r + 1, "class": c,
                           "class_name": f"C{c}", "n": per_round, "index_start": per_round * r,
                           "index_end": per_round * (r + 1)})
    mf = Path(root) / name / pool.MANIFEST_NAME
    settings = {"pool_id": name, "per_class_per_round": per_round, "rounds": rounds, "resolution": res}
    return mf, pool.write_manifest(mf, settings, shards)


def real_labels(n_pc=N_REAL_PC):
    return torch.arange(N_CLASSES).repeat_interleave(n_pc)


# ---- union stream ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lam", [0.5, 1, 3, 5])
def test_full_stream_synthetic_share_and_class_balance(lam):
    n_real, n_syn = N_CLASSES * N_REAL_PC, int(lam * N_CLASSES * N_REAL_PC)
    y_syn = torch.arange(N_CLASSES).repeat_interleave(n_syn // N_CLASSES)
    c = mixed_stream_counts(n_real, n_syn, BS, 0, STEPS, real_labels(), y_syn)
    total = STEPS * BS
    assert c["real_samples_seen"] + c["synthetic_samples_seen"] == total
    assert abs(c["synthetic_samples_seen"] / total / (lam / (1 + lam)) - 1) < 0.01
    for k in c["per_class_samples_seen"]:
        assert abs(k / (total / N_CLASSES) - 1) < 0.01


def test_lambda_zero_stream_equals_the_s3_real_only_stream():
    n = N_CLASSES * N_REAL_PC
    x = torch.arange(n, dtype=torch.int64)[:, None].expand(n, 4).contiguous().to(torch.uint8)
    y = real_labels()
    for step in (0, 1, 561, 562, 11_249, 22_499):
        idx = batch_indices(n + 0, BS, 0, step)
        gx, gy = gather_mixed(idx, n, x, y)
        assert torch.equal(gx, x[idx]) and torch.equal(gy, y[idx])
    c = mixed_stream_counts(n, 0, BS, 0, 50)
    assert c == {"real_samples_seen": 50 * BS, "synthetic_samples_seen": 0}
    with pytest.raises(IndexError):
        gather_mixed(torch.tensor([n]), n, x, y)


def test_mixed_gather_keeps_batch_positions_and_labels():
    n_real, n_syn = 20, 30
    x_r = torch.arange(n_real).to(torch.uint8)[:, None, None, None].expand(n_real, 3, 2, 2).contiguous()
    x_s = (100 + torch.arange(n_syn)).to(torch.uint8)[:, None, None, None].expand(n_syn, 3, 2, 2).contiguous()
    y_r, y_s = torch.arange(n_real) % 9, (torch.arange(n_syn) + 4) % 9
    for step in range(10):
        idx = batch_indices(n_real + n_syn, 8, 3, step)
        x, y = gather_mixed(idx, n_real, x_r, y_r, x_s, y_s)
        for j, i in enumerate(idx.tolist()):
            want = (i, y_r[i]) if i < n_real else (100 + i - n_real, y_s[i - n_real])
            assert int(x[j, 0, 0, 0]) == want[0] and int(y[j]) == int(want[1])


def test_resume_reproduces_the_same_union_batch_stream():
    n = 18_000 * 4
    first = [batch_indices(n, BS, 1, s).tolist() for s in range(2240, 2260)]
    epoch_permutation.cache_clear()  # a new process after an interruption
    assert [batch_indices(n, BS, 1, s).tolist() for s in range(2250, 2260)] == first[10:]


# ---- pool prefix -------------------------------------------------------------------------------------------------------

def test_prefixes_are_nested_balanced_and_labelled_by_requested_class(tmp_path):
    mf, sha = fake_pool(tmp_path)
    x1, y1, it1, info1 = pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 8)
    x3, y3, it3, info3 = pool.load_lambda_prefix(tmp_path, mf, sha, 3, 4, 9, 8)
    assert info1["n_synthetic"] == 36 and info3["n_synthetic"] == 108 and info1["rounds"] == 2 and info3["rounds"] == 6
    assert set(it1) < set(it3) and info1["pool_manifest_sha256"] == sha
    pos3 = {item: k for k, item in enumerate(it3)}
    for k, (c, i) in enumerate(it1):
        assert torch.equal(x1[k], x3[pos3[(c, i)]]) and int(x1[k, 0, 0, 0]) == c and int(x1[k, 1, 0, 0]) == i
        assert int(y1[k]) == c
    assert torch.bincount(y3).tolist() == [12] * 9 and not x1.is_cuda


def test_corrupted_missing_or_unlisted_shards_and_wrong_manifest_are_refused(tmp_path):
    mf, sha = fake_pool(tmp_path)
    with pytest.raises(ValueError, match="manifest hash"):
        pool.load_lambda_prefix(tmp_path, mf, "0" * 64, 1, 4, 9, 8)
    with pytest.raises(ValueError, match="resolution"):
        pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 16)
    man = json.loads(mf.read_text())
    target = tmp_path / man["shards"][3]["path"]  # round 1, class 3
    good = target.read_bytes()
    target.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ValueError, match="manifest hash"):
        pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 8)
    target.unlink()
    with pytest.raises(FileNotFoundError):
        pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 8)
    target.write_bytes(good)
    man["shards"] = [s for s in man["shards"] if not (s["round"] == 2 and s["class"] == 5)]
    mf2 = tmp_path / "pool" / "m2.json"
    sha2 = pool.write_manifest(mf2, man["settings"], man["shards"])
    pool.load_lambda_prefix(tmp_path, mf2, sha2, 0.5, 4, 9, 8)  # round 1 only: fine
    with pytest.raises(ValueError, match="no shard"):
        pool.load_lambda_prefix(tmp_path, mf2, sha2, 1, 4, 9, 8)


# ---- config and scripts ------------------------------------------------------------------------------------------------

def test_s8_config_keeps_the_recipe_and_points_at_the_accepted_pool():
    import s8_train_arm as arm

    cfg = arm.arm_config(CFG_FILES, [], "lam3", 1)
    t = cfg["train"]
    assert (t["lr"], t["weight_decay"], t["warmup_steps"], t["total_steps"], t["batch_size"], t["grad_clip"]) == \
        (1e-4, 0.05, 2812, 22500, 32, 1.0)
    assert cfg["model"]["vit"]["dropout"] == 0.1 and t["amp_dtype"] == "bfloat16" and t["deterministic"] is False
    assert t["augmentation"]["kind"] == "classical" and t["synthetic"]["lambda"] == 3.0 and cfg["seed"] == 1
    assert t["synthetic"]["pool_manifest_sha256"].startswith("8b07de90") and cfg["image"]["resolution"] == 128
    assert arm.arm_settings("none") == ("none", 0.0) and arm.arm_settings("lam0.5") == ("classical", 0.5)
    assert arm.experiment_id(cfg, "lam3", 1) == "s8_vit_b16_128px_lam3_seed1"
    hashes = {config_hash(arm.arm_config(CFG_FILES, [], a, s)) for a in ("none", "classical", "lam1") for s in (0, 1)}
    assert len(hashes) == 6
    order = cfg["s8"]["order"]
    assert order[0][0] == "lam1" and sum(len(v) for v in order.values()) == 17


def test_s8_scripts_never_touch_the_test_set():
    for name in ("s8_train_arm.py", "s8_run_arms.py", "s8_loader_benchmark.py", "s8_reuse_baseline.py"):
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "final_test_evaluation" not in src and "final=True" not in src and "tcga20k" not in src.lower()
        assert '"test")' not in src and "'--final'" not in src and '"--final"' not in src


# ---- GPU: the trainer with synthetic tiles -----------------------------------------------------------------------------

def _syn_cfg(cfg, root, lam=1.0):
    mf, sha = fake_pool(root, per_round=2, rounds=4, res=32)
    cfg = copy.deepcopy(cfg)
    cfg["train"]["augmentation"]["kind"] = "classical"
    cfg["train"]["synthetic"] = {"lambda": lam, "n_real_per_class": 4, "pool_manifest": str(mf), "pool_manifest_sha256": sha}
    x, y, _, info = pool.load_lambda_prefix(root, mf, sha, lam, 4, 9, 32)
    return cfg, (x, y, info)


@pytest.mark.gpu
def test_mixed_run_records_counts_pool_hash_and_resumes(project):
    from crcdiff.train import experiment_paths, train_run

    cfg, rows, root, hashes = project
    cfg, syn = _syn_cfg(cfg, root)
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")

    def crash(msg):
        if "step 3/6" in msg:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_run(cfg, "mix", tr, va, hashes, root, log=crash, synthetic=syn)
    row = train_run(cfg, "mix", tr, va, hashes, root, log=lambda s: None, synthetic=syn)
    want = mixed_stream_counts(36, 36, 8, cfg["seed"], 6)
    assert row["resumes"] == 1 and row["counts"]["n_synthetic"] == 36 and row["lambda"] == 1.0
    assert {k: row["counts"][k] for k in want} == want and want["synthetic_samples_seen"] > 0
    assert row["synthetic"]["pool_manifest_sha256"] == cfg["train"]["synthetic"]["pool_manifest_sha256"]
    assert row["arm"] == "lambda1" and row["counts"]["val"] == 18 and row["test_evaluated"] is False
    assert "per_class_f1" in row["metrics"]["final"] and experiment_paths(cfg, "mix", root)["final"].is_file()
    assert ledger.verify_chain(experiment_paths(cfg, "mix", root)["ledger"])["rows"] > 0


@pytest.mark.gpu
def test_trainer_refuses_inconsistent_synthetic_inputs(project):
    from crcdiff.train import train_run

    cfg, rows, root, hashes = project
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    mcfg, syn = _syn_cfg(cfg, root)
    with pytest.raises(ValueError, match="no synthetic"):
        train_run(mcfg, "a", tr, va, hashes, root, log=lambda s: None)
    with pytest.raises(ValueError, match="lambda = 0"):
        train_run(cfg, "b", tr, va, hashes, root, log=lambda s: None, synthetic=syn)
    with pytest.raises(ValueError, match="host RAM"):
        train_run(mcfg, "c", tr, va, hashes, root, log=lambda s: None, synthetic=(syn[0].cuda(), syn[1], syn[2]))
    with pytest.raises(ValueError, match="expected 36"):
        train_run(mcfg, "d", tr, va, hashes, root, log=lambda s: None, synthetic=(syn[0][:9], syn[1][:9], syn[2]))
    other = copy.deepcopy(mcfg)
    other["train"]["synthetic"]["pool_manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="pool manifest"):
        train_run(other, "e", tr, va, hashes, root, log=lambda s: None, synthetic=syn)


def test_real_pool_manifest_hash_matches_decision_35():
    mf = ROOT / "runs" / "s7_pool" / "s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0" / "manifest.json"
    if not mf.exists():
        pytest.skip("pool not present on this machine")
    cfg = load_config(CFG_FILES)
    assert sha256_file(mf) == cfg["train"]["synthetic"]["pool_manifest_sha256"]
