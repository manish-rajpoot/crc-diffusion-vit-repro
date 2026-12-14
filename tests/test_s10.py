"""S10: added-data arm (decision 55) -- the real stream equals the baseline stream, every batch is 32 real + 32 synthetic,
shard / manifest verification, resume reproduces the stream; the lr-edge rule of the queue (decision 54); static checks
that the S10 scripts never read a test role."""
import copy
import sys
from pathlib import Path

import pytest
import torch

from crcdiff import added_data, ledger, pool
from crcdiff.config import config_hash, load_config
from crcdiff.data import augment, batch_indices, gather_mixed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from test_s8 import fake_pool  # noqa: E402
from test_train import _tiles, project  # noqa: E402,F401  (fixture reused)

S10 = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s10.yaml")]
N, STEPS = 18000, 22500
SAMPLE_STEPS = [0, 1, 561, 562, 563, 1124, 1125, 11249, 22499] + list(range(0, STEPS, 997))


def s10_cfg(seed=0):
    from s10_train_adddata import adddata_config

    return adddata_config(S10, [], seed)


# ---- recipe and config ---------------------------------------------------------------------------------------------

def test_added_data_config_keeps_the_baseline_recipe_and_the_accepted_pool():
    import s10_train_adddata as s10

    cfg = s10_cfg(1)
    t = cfg["train"]
    assert (t["lr"], t["weight_decay"], t["warmup_steps"], t["total_steps"], t["batch_size"], t["grad_clip"]) == \
        (1e-4, 0.05, 2812, 22500, 32, 1.0)
    assert cfg["model"]["vit"]["dropout"] == 0.1 and t["amp_dtype"] == "bfloat16" and t["deterministic"] is False
    assert t["augmentation"]["kind"] == "classical" and cfg["image"]["resolution"] == 128 and cfg["seed"] == 1
    assert t["synthetic"]["pool_manifest_sha256"] == \
        "8b07de90a73b7ab70d0923913ef751db7014582e4877e21e85c1043d6b4c9703"
    s = added_data.settings(cfg)
    assert (s["real_per_step"], s["synthetic_per_step"], s["lambda"]) == (32, 32, 1.0)
    assert s10.experiment_id(cfg, 1) == "s10_vit_b16_128px_adddata_lam1_seed1"
    assert len({config_hash(s10_cfg(k)) for k in (0, 1, 2)}) == 3
    c = stream = added_data.stream_counts(N, N, s, 0, STEPS)
    assert c["real_samples_seen"] == 720_000 == STEPS * 32 and stream["synthetic_samples_seen"] == 720_000
    bad = copy.deepcopy(cfg)
    bad["train"]["added_data"]["real_per_step"] = 64
    with pytest.raises(ValueError, match="real_per_step"):
        added_data.settings(bad)


# ---- (a) the real stream equals the baseline stream ------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_real_stream_equals_the_baseline_real_only_stream(seed):
    s = added_data.settings(s10_cfg(seed))
    for step in SAMPLE_STEPS:
        ridx, sidx = added_data.batch_parts(N, N, s, seed, step)
        base = batch_indices(N, 32, seed, step)  # the classical baseline / lambda = 0 stream of train_run
        assert torch.equal(ridx, base)
        assert not torch.equal(sidx, base)  # the synthetic stream is a separate stream
        assert torch.equal(sidx, batch_indices(N, 32, seed + 1000, step))


def test_real_half_of_the_batch_is_the_baseline_batch_including_augmentation():
    cfg = s10_cfg(0)
    s, aug = added_data.settings(cfg), cfg["train"]["augmentation"]
    g = torch.Generator().manual_seed(0)
    xr, yr = torch.randint(0, 256, (N, 3, 8, 8), generator=g, dtype=torch.uint8), torch.arange(9).repeat_interleave(2000)
    xs, ys = torch.randint(0, 256, (N, 3, 8, 8), generator=g, dtype=torch.uint8), torch.arange(9).repeat_interleave(2000)
    for step in SAMPLE_STEPS[:8]:
        ridx, sidx = added_data.batch_parts(N, N, s, 0, step)
        x, y, n_r = added_data.build_batch(xr, yr, xs, ys, ridx, sidx, aug, 0, 1000, step)
        bx, by = gather_mixed(batch_indices(N, 32, 0, step), N, xr, yr)  # baseline gather (lambda 0)
        assert torch.equal(x[:32], augment(bx.float().div(255), aug, 0, step)) and torch.equal(y[:32], by)


# ---- (b) every batch has 32 real and 32 synthetic --------------------------------------------------------------------

def test_every_batch_has_32_real_then_32_synthetic_tiles():
    cfg = s10_cfg(2)
    s, aug = added_data.settings(cfg), cfg["train"]["augmentation"]
    xr = torch.zeros((N, 3, 4, 4), dtype=torch.uint8)            # real tiles: all 0
    xs = torch.full((N, 3, 4, 4), 255, dtype=torch.uint8)        # synthetic tiles: all 255
    yr, ys = torch.arange(9).repeat_interleave(2000), torch.arange(9).repeat_interleave(2000)
    no_aug = {**aug, "kind": "none"}
    for step in SAMPLE_STEPS:
        ridx, sidx = added_data.batch_parts(N, N, s, 2, step)
        x, y, n_r = added_data.build_batch(xr, yr, xs, ys, ridx, sidx, no_aug, 2, 1000, step)
        assert x.shape[0] == 64 and n_r == 32 and len(ridx) == 32 and len(sidx) == 32
        assert bool((x[:32] == 0).all()) and bool((x[32:] == 1).all())
        assert torch.equal(y[32:], ys[sidx]) and int(sidx.max()) < N
    full = added_data.stream_counts(N, N, s, 2, 1125, yr, ys)
    assert full["real_samples_seen"] == full["synthetic_samples_seen"] == 1125 * 32
    assert sum(full["per_class_real_samples_seen"]) == sum(full["per_class_synthetic_samples_seen"]) == 36_000
    assert max(full["per_class_synthetic_samples_seen"]) - min(full["per_class_synthetic_samples_seen"]) < 400


# ---- (c) shard verification ------------------------------------------------------------------------------------------

def test_lambda1_prefix_is_pool_indices_0_to_2000_per_class_of_the_accepted_manifest():
    import json

    cfg = s10_cfg(0)
    mf = ROOT / cfg["train"]["synthetic"]["pool_manifest"]
    if not mf.exists():
        pytest.skip("pool not present on this machine")
    data = mf.read_bytes()
    assert pool.sha256_bytes(data) == cfg["train"]["synthetic"]["pool_manifest_sha256"]
    man = json.loads(data)
    per_round = int(man["settings"]["per_class_per_round"])
    r = pool.rounds_for_lambda(1.0, 2000, per_round)
    for c in range(9):
        got = sorted((e["index_start"], e["index_end"]) for e in man["shards"] if e["class"] == c and e["round"] <= r)
        assert got[0][0] == 0 and got[-1][1] == 2000 and all(a[1] == b[0] for a, b in zip(got, got[1:]))


def test_tampered_shard_or_wrong_manifest_is_refused_and_inconsistent_synthetic_inputs_are_rejected(tmp_path):
    mf, sha = fake_pool(tmp_path)
    with pytest.raises(ValueError, match="manifest hash"):
        pool.load_lambda_prefix(tmp_path, mf, "0" * 64, 1, 4, 9, 8)
    import json

    man = json.loads(mf.read_text())
    target = tmp_path / man["shards"][0]["path"]
    good = target.read_bytes()
    target.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(ValueError, match="manifest hash"):
        pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 8)
    target.write_bytes(good)
    x, y, _, info = pool.load_lambda_prefix(tmp_path, mf, sha, 1, 4, 9, 8)
    cfg = copy.deepcopy(s10_cfg(0))
    cfg["train"]["synthetic"].update(n_real_per_class=4, pool_manifest_sha256=sha)
    s = added_data.settings(cfg)
    added_data.check_synthetic(cfg, (x, y, info), s, 9)
    with pytest.raises(ValueError, match="pool manifest"):
        added_data.check_synthetic(cfg, (x, y, {**info, "pool_manifest_sha256": "f" * 64}), s, 9)
    with pytest.raises(ValueError, match="lambda"):
        added_data.check_synthetic(cfg, (x, y, {**info, "lambda": 3.0}), s, 9)
    with pytest.raises(ValueError, match="expected 36"):
        added_data.check_synthetic(cfg, (x[:9], y[:9], info), s, 9)


# ---- (d) GPU: resume reproduces the stream; ledger row --------------------------------------------------------------

def _add_cfg(cfg, root):
    mf, sha = fake_pool(root, per_round=2, rounds=4, res=32)
    cfg = copy.deepcopy(cfg)
    cfg["train"]["augmentation"]["kind"] = "classical"
    cfg["train"]["synthetic"] = {"lambda": 1.0, "n_real_per_class": 4, "pool_manifest": str(mf), "pool_manifest_sha256": sha}
    cfg["train"]["added_data"] = {"real_per_step": cfg["train"]["batch_size"], "synthetic_per_step": 8,
                                  "synthetic_stream_seed_offset": 1000}
    x, y, _, info = pool.load_lambda_prefix(root, mf, sha, 1.0, 4, 9, 32)
    return cfg, (x, y, info)


@pytest.mark.gpu
def test_added_data_resume_reproduces_the_stream_and_records_counts(project, monkeypatch):
    cfg, rows, root, hashes = project
    cfg, syn = _add_cfg(cfg, root)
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
    added_data.added_data_run(cfg, "straight", tr, va, syn, hashes, root, log=lambda s: None)

    def crash(msg):
        if "step 3/6" in msg:
            raise KeyboardInterrupt

    monkeypatch.setattr(added_data, "batch_parts", rec("resumed"))
    with pytest.raises(KeyboardInterrupt):
        added_data.added_data_run(cfg, "resumed", tr, va, syn, hashes, root, log=crash)
    row = added_data.added_data_run(cfg, "resumed", tr, va, syn, hashes, root, log=lambda s: None)
    assert row["resumes"] == 1 and row["resumed_from_step"] == 3
    # training steps 0-2 (interrupted run) + 3-5 (resumed), then the replay of stream_counts for the ledger row
    assert seen["resumed"] == seen["straight"] and [s[0] for s in seen["resumed"]] == list(range(6)) * 2
    c = row["counts"]
    assert c["real_samples_seen"] == 6 * 8 and c["synthetic_samples_seen"] == 6 * 8 and c["batch_size"] == 16
    assert row["batch_composition"]["real_per_step"] == 8 and row["batch_composition"]["synthetic_per_step"] == 8
    assert row["pool_manifest_sha256"] == cfg["train"]["synthetic"]["pool_manifest_sha256"]
    assert row["arm"] == "adddata_lam1" and row["test_evaluated"] is False and row["eval_role"] == "val"
    assert row["execution"]["peak_gpu_mem_gb"]["allocated_gb"] > 0 and row["final_checkpoint_sha256"]
    from crcdiff.train import experiment_paths

    assert experiment_paths(cfg, "resumed", root)["final"].is_file()
    assert ledger.verify_chain(experiment_paths(cfg, "resumed", root)["ledger"])["rows"] > 0


@pytest.mark.gpu
def test_added_data_run_refuses_synthetic_tiles_on_the_gpu(project):
    cfg, rows, root, hashes = project
    cfg, syn = _add_cfg(cfg, root)
    tr, va = _tiles(rows, root, "train"), _tiles(rows, root, "val")
    with pytest.raises(ValueError, match="host RAM"):
        added_data.added_data_run(cfg, "g", tr, va, (syn[0].cuda(), syn[1], syn[2]), hashes, root, log=lambda s: None)


# ---- queue: lr-edge rule (decision 54) ------------------------------------------------------------------------------

def test_lr_edge_rule_adopts_only_a_strictly_higher_seed0_f1(monkeypatch):
    import s10_run_queue as q

    Q = q.Queue()
    grid = {3e-5: 0.60, 1e-4: 0.59, 3e-4: 0.50}
    for edge, want in ((0.60, False), (0.5999, False), (0.6001, True)):
        f1 = {**{("rq2", "scratch", 0.1, lr, 0): v for lr, v in grid.items()}, ("rq2", "scratch", 0.1, 1e-5, 0): edge}
        monkeypatch.setattr(Q, "f1", lambda job, f1=f1: f1.get(job))
        assert Q.adopted("scratch", 0.1) is want
        assert Q.selected_lr("scratch", 0.1) == (1e-5 if want else 3e-5)
        jobs = Q.all_jobs()
        extra = [j for j in jobs if j[1:3] == ("scratch", 0.1) and j[-1] != 0]
        assert extra == ([("rq2", "scratch", 0.1, 1e-5, 1), ("rq2", "scratch", 0.1, 1e-5, 2)] if want else [])
    assert Q.combos == [("scratch", 0.1), ("scratch", 0.2), ("scratch", 1.0), ("starc9_real", 1.0),
                        ("starc9_real_synth_lam0.5", 0.1), ("imagenet_reference", 0.2)]
    jobs = Q.all_jobs()
    assert jobs[-3:] == [("add", 0), ("add", 1), ("add", 2)] and jobs[0][3] == 1e-5 and jobs[0][4] == 0


def test_lr_edge_runs_use_the_unchanged_s9_recipe():
    import s10_run_queue as q
    from crcdiff.finetune import run_config

    Q = q.Queue()
    s9 = load_config([ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s9.yaml")])
    a = Q.cfg_of(("rq2", "scratch", 0.1, 1e-5, 0))
    b = run_config(s9, "scratch", 0.1, 3e-5, 0)
    a2, b2 = copy.deepcopy(a), copy.deepcopy(b)
    for c in (a2, b2):
        c["rq2"]["run"]["lr"] = c["train"]["lr"] = 0
    assert a2 == b2 and a["train"]["lr"] == 1e-5 and "s10" not in a


def test_s10_scripts_never_touch_a_test_role():
    for name in ("s10_train_adddata.py", "s10_run_queue.py"):
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "final_test_evaluation" not in src and "final=True" not in src and "tcga20k" not in src.lower()
        assert '"test")' not in src and "--final" not in src
    src = (ROOT / "src" / "crcdiff" / "added_data.py").read_text(encoding="utf-8")
    assert "final=True" not in src and "load_tiles" not in src and "pretrained=True" not in src


def test_selection_annotation_rows_pass_ledger_validation(monkeypatch):
    import s10_run_queue as q

    Q, rows = q.Queue(), []
    monkeypatch.setattr(q.ledger, "read", lambda *a, **k: [])
    monkeypatch.setattr(q.ledger, "append", lambda path, row, kind: (q.ledger._validate(kind, row), rows.append(row)))
    monkeypatch.setattr(Q, "selected_lr", lambda a, f: 3e-5)
    Q.record_selection()
    assert len(rows) == 1 and len(rows[0]["s10_rq2_selected_lrs"]) == 12
    assert len(rows[0]["refers_to_row"]["experiment_ids"]) == 36
