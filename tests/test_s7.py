"""S7: nested pool bookkeeping (rounds, lambda prefixes, shards, manifest, resume), the guided-pass mode of the
sampler (concat vs separate), the pool config overlay, and static checks of the S7 scripts."""
from pathlib import Path

import numpy as np
import pytest

from crcdiff import pool
from crcdiff.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_rounds_are_nested_and_class_balanced():
    per_round, k = 1000, 9
    for r in range(10):
        for c in range(k):
            items = pool.round_items(r, per_round, c)
            assert items[0] == (c, 1000 * r) and items[-1] == (c, 1000 * r + 999) and len(items) == per_round
    first_two = [i for r in range(2) for i in pool.round_items(r, per_round, 4)]
    assert [i for _, i in first_two] == list(range(2000))


def test_lambda_maps_to_round_prefixes():
    assert [pool.rounds_for_lambda(lam, 2000, 1000) for lam in (0.5, 1, 3, 5)] == [1, 2, 6, 10]
    with pytest.raises(ValueError):
        pool.rounds_for_lambda(0.7, 2000, 1000)


def test_shard_roundtrip_hash_and_format(tmp_path):
    x = np.random.default_rng(0).integers(0, 256, (5, 3, 8, 8), dtype=np.uint8)
    sha = pool.save_shard(tmp_path, "p/round01/0_ADI.npy", x)
    e = {"path": "p/round01/0_ADI.npy", "sha256": sha, "n": 5}
    assert np.array_equal(pool.load_shard(tmp_path, e), x)
    with pytest.raises(ValueError, match="hash"):
        pool.load_shard(tmp_path, {**e, "sha256": "0" * 64})
    with pytest.raises(ValueError):
        pool.encode_shard(x.astype(np.float32))


def test_manifest_resume_verifies_hashes_and_refuses_other_settings(tmp_path):
    x = np.zeros((2, 3, 4, 4), dtype=np.uint8)
    shards = []
    for c in range(2):
        rel = pool.shard_relpath("pool", 0, c, f"C{c}")
        shards.append({"path": rel, "sha256": pool.save_shard(tmp_path, rel, x), "round": 1, "class": c, "n": 2})
    mf = tmp_path / "pool" / pool.MANIFEST_NAME
    settings = {"steps": 25, "guidance": 3.0}
    sha = pool.write_manifest(mf, settings, shards)
    assert len(sha) == 64
    got = pool.verified_shards(pool.read_manifest(mf), tmp_path, settings)
    assert set(got) == {(1, 0), (1, 1)}
    (tmp_path / shards[1]["path"]).unlink()  # a missing shard is regenerated, not trusted
    assert set(pool.verified_shards(pool.read_manifest(mf), tmp_path, settings)) == {(1, 0)}
    (tmp_path / shards[0]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        pool.verified_shards(pool.read_manifest(mf), tmp_path, settings)
    with pytest.raises(ValueError, match="different settings"):
        pool.verified_shards(pool.read_manifest(mf), tmp_path, {**settings, "guidance": 2.0})
    assert pool.verified_shards(None, tmp_path, settings) == {}


def test_telemetry_summary_counts_thermal_slowdown():
    smp = [{"temp_c": 70.0, "hw_thermal_slowdown": "Not Active", "sw_thermal_slowdown": "Not Active"},
           {"temp_c": 80.0, "hw_thermal_slowdown": "Active", "sw_thermal_slowdown": "Not Active"}]
    t = pool.telemetry_summary(smp)
    assert t["max_temp_c"] == 80.0 and t["thermal_slowdown_frac"] == 0.5
    assert pool.all_finite([1.0, 2]) and not pool.all_finite([1.0, float("nan")])


def test_pool_config_changes_only_sampling_and_pool_keys():
    base = load_config([ROOT / "config" / "amendment1.yaml"])
    over = load_config([ROOT / "config" / "amendment1.yaml", ROOT / "config" / "s7_pool.yaml"])
    s = over["generator"]["sample"]
    assert s["steps"] == 25 and s["guidance_scale"] == 3.0 and s["eta"] == 0.0 and s["seed"] == 0
    assert s["guided_mode"] in ("concat", "separate") and over["pool"]["rounds"] == 10
    assert over["pool"]["per_class_per_round"] == 1000
    for c in (base, over):
        c.pop("pool", None)
        c["generator"].pop("sample")
    assert base == over  # the generator's config hash (which finds the trained run) is unchanged


def test_pool_script_is_flagged_and_never_reads_the_test_role():
    src = (ROOT / "scripts" / "s7_make_pool.py").read_text(encoding="utf-8")
    assert '"external_evaluation_tool": True' in src and '"test_evaluated": False' in src
    assert "final=True" not in src and '"test"' not in src.replace('["train", "val", "test"]', "")
    assert 'load_generator(gcfg, gen_id, ROOT, "ema")' in src and "assert eval_role != TEST_ROLE" in src
    assert "label_fidelity_report(" in src and "memorisation_check(" in src
    assert "subprocess" not in src
    for name in ("s7_diag.py", "s7_sampling_bench.py"):
        s2 = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "final=True" not in s2 and "evaluation_tools" not in s2


@pytest.mark.gpu
def test_guided_modes_agree_and_bad_mode_is_refused():
    import torch

    from crcdiff import sampling
    from test_generator import _tiny_cfg, _unet

    gcfg = _tiny_cfg()["generator"]
    m = _unet().eval()
    items = sampling.pool_plan({0: 2, 5: 2})
    a = sampling.sample_items(m, items, gcfg, 5, 3.0, 0, 32, batch_size=4, guided_mode="concat")
    b = sampling.sample_items(m, items, gcfg, 5, 3.0, 0, 32, batch_size=4, guided_mode="separate")
    d = (a.int() - b.int()).abs()
    assert d.float().mean().item() < 0.5 and d.max().item() <= 8
    w1 = sampling.sample_items(m, items, gcfg, 5, 1.0, 0, 32, batch_size=4, guided_mode="separate")
    assert not torch.equal(w1, b)
    with pytest.raises(ValueError, match="guided_mode"):
        sampling.sample_items(m, items, gcfg, 5, 3.0, 0, 32, batch_size=4, guided_mode="fast")
