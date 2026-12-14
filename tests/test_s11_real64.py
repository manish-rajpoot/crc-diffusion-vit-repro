"""S11 Part 1: compute-matched real64 control (decision 63) -- part A is the baseline stream (= the added-data real
part), part B is a seeded real stream independent of part A, every batch has 64 real tiles, resume reproduces the
stream; the S10 added-data settings are unchanged."""
import copy
import sys
from pathlib import Path

import pytest
import torch

from crcdiff import added_data, ledger
from crcdiff.config import config_hash
from crcdiff.data import augment, batch_indices, gather_mixed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from test_train import _tiles, project  # noqa: E402,F401  (fixture reused)

S11 = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s11.yaml")]
S10 = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s10.yaml")]
N, STEPS = 18000, 22500
SAMPLE_STEPS = [0, 1, 561, 562, 563, 1124, 1125, 11249, 22499] + list(range(0, STEPS, 997))


def r64_cfg(seed=0):
    from s11_train_real64 import real64_config

    return real64_config(S11, [], seed)


def add_cfg(seed=0):
    from s10_train_adddata import adddata_config

    return adddata_config(S10, [], seed)


def test_real64_config_is_the_added_data_recipe_with_a_real_second_part():
    import s11_train_real64 as s11

    cfg, ref = r64_cfg(1), add_cfg(1)
    for k in ("lr", "weight_decay", "warmup_steps", "total_steps", "batch_size", "grad_clip", "amp_dtype", "deterministic",
              "augmentation", "label_smoothing", "eval_every", "eval_role"):
        assert cfg["train"][k] == ref["train"][k], k
    assert cfg["model"] == ref["model"] and cfg["image"] == ref["image"] and cfg["seed"] == 1
    assert cfg["train"]["synthetic"]["lambda"] == 0
    s = added_data.settings(cfg)
    assert s["second_part"] == "real" and (s["real_per_step"], s["synthetic_per_step"]) == (32, 32)
    assert s["synthetic_stream_seed_offset"] == added_data.settings(ref)["synthetic_stream_seed_offset"] == 1000
    assert s11.experiment_id(cfg, 1) == "s11_vit_b16_128px_real64_seed1"
    assert len({config_hash(r64_cfg(k)) for k in (0, 1, 2)}) == 3
    c = added_data.stream_counts(N, N, s, 0, STEPS)
    assert c["real_samples_seen"] == 1_440_000 and c["synthetic_samples_seen"] == 0
    bad = copy.deepcopy(cfg)
    bad["train"]["synthetic"]["lambda"] = 1
    with pytest.raises(ValueError, match="lambda must be 0"):
        added_data.settings(bad)


def test_s10_added_data_settings_and_config_hash_unchanged_by_the_real_mode():
    s = added_data.settings(add_cfg(0))
    assert s["second_part"] == "synthetic" and s["lambda"] == 1.0
    assert "second_part" not in add_cfg(0)["train"]["added_data"]  # S10 config hash keeps its old key set


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_part_a_equals_the_baseline_stream_and_the_added_data_real_part(seed):
    s, sa = added_data.settings(r64_cfg(seed)), added_data.settings(add_cfg(seed))
    for step in SAMPLE_STEPS:
        a, b = added_data.batch_parts(N, N, s, seed, step)
        a10, _ = added_data.batch_parts(N, N, sa, seed, step)
        assert torch.equal(a, batch_indices(N, 32, seed, step)) and torch.equal(a, a10)
        assert torch.equal(b, batch_indices(N, 32, seed + 1000, step))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_part_b_is_seeded_and_independent_of_part_a(seed):
    s = added_data.settings(r64_cfg(seed))
    steps = range(0, 2250)  # four epochs of each stream
    overlap, same_pos = 0, 0
    for step in steps:
        a, b = added_data.batch_parts(N, N, s, seed, step)
        a2, b2 = added_data.batch_parts(N, N, s, seed, step)
        assert torch.equal(b, b2) and torch.equal(a, a2)  # seeded: a pure function of (seed, step)
        overlap += len(set(a.tolist()) & set(b.tolist()))
        same_pos += int((a == b).sum())
    # independent uniform streams: expected shared tiles per step = 32 * 32 / 18000 = 0.057
    assert overlap / len(steps) < 0.2 and same_pos <= 5
    # each epoch of part B is a permutation of all real training tiles (same law as the synthetic stream)
    ep = torch.cat([added_data.batch_parts(N, N, s, seed, k)[1] for k in range(N // 32)])
    tail = batch_indices(N, 32, seed + 1000, N // 32)[: N - len(ep)]
    assert sorted(torch.cat([ep, tail]).tolist()) == list(range(N))
    # different seeds give different part-B streams
    other = added_data.settings(r64_cfg((seed + 1) % 3))
    assert not torch.equal(b, added_data.batch_parts(N, N, other, (seed + 1) % 3, steps[-1])[1])


def test_every_batch_has_64_real_tiles_part_a_first_with_the_baseline_augmentation():
    cfg = r64_cfg(2)
    s, aug = added_data.settings(cfg), cfg["train"]["augmentation"]
    g = torch.Generator().manual_seed(0)
    xr = torch.randint(0, 256, (N, 3, 4, 4), generator=g, dtype=torch.uint8)
    yr = torch.arange(9).repeat_interleave(2000)
    for step in SAMPLE_STEPS:
        a, b = added_data.batch_parts(N, N, s, 2, step)
        x, y, n_a = added_data.build_batch(xr, yr, xr, yr, a, b, aug, 2, 1000, step)  # part B from the real tiles
        assert x.shape[0] == 64 and n_a == 32 and torch.equal(y, torch.cat([yr[a], yr[b]]))
        bx, _ = gather_mixed(batch_indices(N, 32, 2, step), N, xr, yr)
        assert torch.equal(x[:32], augment(bx.float().div(255), aug, 2, step))
        assert torch.equal(x[32:], augment(xr[b].float().div(255), aug, 1002, step))
    full = added_data.stream_counts(N, N, s, 2, 1125, yr, yr)
    assert full["real_samples_seen"] == 1125 * 64 and full["synthetic_samples_seen"] == 0
    assert sum(full["per_class_real_part_a_samples_seen"]) == sum(full["per_class_real_part_b_samples_seen"]) == 36_000
    assert sum(full["per_class_real_samples_seen"]) == 72_000


def _r64(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["train"]["augmentation"]["kind"] = "classical"
    cfg["train"]["synthetic"] = {"lambda": 0}
    cfg["train"]["added_data"] = {"second_part": "real", "real_per_step": cfg["train"]["batch_size"],
                                  "extra_real_per_step": 8, "extra_real_stream_seed_offset": 1000}
    return cfg


@pytest.mark.gpu
def test_real64_resume_reproduces_the_stream_and_records_real_counts(project, monkeypatch):
    cfg, rows, root, hashes = project
    cfg = _r64(cfg)
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    seen = {}
    orig = added_data.batch_parts

    def rec(tag):
        def f(n_r, n_s, s, seed, step):
            out = orig(n_r, n_s, s, seed, step)
            seen.setdefault(tag, []).append((step, out[0].tolist(), out[1].tolist()))
            return out
        return f

    monkeypatch.setattr(added_data, "batch_parts", rec("straight"))
    added_data.added_data_run(cfg, "straight", tr, va, None, hashes, root, log=lambda s: None)

    def crash(msg):
        if "step 3/6" in msg:
            raise KeyboardInterrupt

    monkeypatch.setattr(added_data, "batch_parts", rec("resumed"))
    with pytest.raises(KeyboardInterrupt):
        added_data.added_data_run(cfg, "resumed", tr, va, None, hashes, root, log=crash)
    row = added_data.added_data_run(cfg, "resumed", tr, va, None, hashes, root, log=lambda s: None)
    assert row["resumes"] == 1 and row["resumed_from_step"] == 3
    assert seen["resumed"] == seen["straight"] and [s[0] for s in seen["resumed"]] == list(range(6)) * 2
    c = row["counts"]
    assert c["real_samples_seen"] == 6 * 16 and c["synthetic_samples_seen"] == 0 and c["n_synthetic"] == 0
    assert row["arm"] == "real64" and row["lambda"] == 0 and row["synthetic"]["second_part"] == "real"
    assert row["execution"]["synthetic_in_host_ram"] is False and row["test_evaluated"] is False
    assert row["batch_composition"]["extra_real_per_step"] == 8
    from crcdiff.train import experiment_paths

    assert experiment_paths(cfg, "resumed", root)["final"].is_file()
    assert ledger.verify_chain(experiment_paths(cfg, "resumed", root)["ledger"])["rows"] > 0


@pytest.mark.gpu
def test_real64_refuses_synthetic_tiles(project):
    cfg, rows, root, hashes = project
    cfg = _r64(cfg)
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    with pytest.raises(ValueError, match="no synthetic"):
        added_data.added_data_run(cfg, "x", tr, va, (tr[0], tr[1], {}), hashes, root, log=lambda s: None)


def test_s11_training_script_never_touches_a_test_role():
    src = (ROOT / "scripts" / "s11_train_real64.py").read_text(encoding="utf-8")
    assert "final_test_evaluation" not in src and "final=True" not in src and "tcga20k" not in src.lower()
    assert '"test")' not in src and "--final" not in src and "load_lambda_prefix" not in src
