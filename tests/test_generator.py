"""S4 Part 1: class-conditional DDPM generator (null class, label dropout, EMA, resume, ledger) and DDIM sampling.

Required unit tests: (a) the class embedding receives gradients; (b) outputs differ across labels; (c) the null
class is distinct from the real classes; (d) no pretrained weights; (e) training touches only manifest tiles of
role train. Tiny models and 32 px tiles only.
"""
import subprocess
from pathlib import Path

import pytest
import torch

from conftest import png_bytes
from crcdiff import data, generator, ledger, sampling
from crcdiff.config import config_hash, load_config
from crcdiff.device import NoGpuError
from crcdiff.manifest import sha256_bytes
from crcdiff.models import PretrainedWeightsError, build_unet, init_fingerprint
from crcdiff.train import experiment_paths

ROOT = Path(__file__).resolve().parents[1]
TINY_UNET = {"block_out_channels": [32, 64], "layers_per_block": 1, "attention_levels": 1, "pretrained": False,
             "external_reference": False}
N_CLS = 9


def _tiny_cfg():
    cfg = load_config([ROOT / "config" / "smoke.yaml"])
    cfg["image"]["resolution"] = 32
    cfg["model"]["unet"].update(TINY_UNET)
    cfg["generator"].update(epochs=2, batch_size=8, warmup_steps=2, checkpoint_every=3, log_every=2, lr=1e-3)
    return cfg


@pytest.fixture
def project(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "README").write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    cfg = _tiny_cfg()
    rows, n = [], 0
    for role, per_class in (("train", 2), ("val", 1), ("test", 1)):
        for label, cls in enumerate(cfg["starc9"]["classes"]):
            for _ in range(per_class):
                n += 1
                rel = f"cache/{role}/{cls}/t{n}.png"
                d = png_bytes(n, 32)
                if role == "train":  # val/test files do not even exist: reading one would fail
                    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                    (tmp_path / rel).write_bytes(d)
                rows.append({"role": role, "class": cls, "label": str(label), "cache_path": rel, "cache_res": "32",
                             "cache_sha256": sha256_bytes(d)})
    return cfg, rows, tmp_path, {"starc9": "a" * 64}


def _unet(seed=0, null_class=True):
    return build_unet(TINY_UNET, N_CLS, 32, seed=seed, null_class=null_class).cuda()


# ---- (d) random init only -----------------------------------------------------------------------------------------

def test_null_class_adds_exactly_one_embedding_row():
    assert build_unet(TINY_UNET, N_CLS, 32, seed=0, null_class=True).class_embedding.num_embeddings == N_CLS + 1
    assert build_unet(TINY_UNET, N_CLS, 32, seed=0).class_embedding.num_embeddings == N_CLS


@pytest.mark.parametrize("key,value", [("pretrained", True), ("weights", "x"), ("resume_from", "a.pt"), ("hub_id", "a/b")])
def test_d_generator_config_cannot_introduce_weights(key, value):
    cfg = _tiny_cfg()
    cfg["model"]["unet"][key] = value
    with pytest.raises(PretrainedWeightsError):
        generator.build_generator(cfg)


def test_d_generator_is_random_init_and_never_loads_weights(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("attempted to load weights")

    from diffusers import UNet2DModel

    monkeypatch.setattr(torch, "load", boom)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", boom)
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", boom)
    monkeypatch.setattr(UNet2DModel, "from_pretrained", boom)
    cfg = _tiny_cfg()
    a, b = generator.build_generator(cfg), generator.build_generator(cfg)
    cfg["seed"] = 1
    c = generator.build_generator(cfg)
    assert init_fingerprint(a) == init_fingerprint(b) != init_fingerprint(c)


# ---- (a)-(c) conditioning ------------------------------------------------------------------------------------------

@pytest.mark.gpu
def test_a_class_embedding_receives_gradients():
    m = _unet()
    x, t = torch.randn(4, 3, 32, 32, device="cuda"), torch.tensor([10, 200, 500, 900], device="cuda")
    y = torch.tensor([0, 3, 8, N_CLS], device="cuda")  # includes the null class
    m(x, t, class_labels=y).sample.pow(2).mean().backward()
    g = m.class_embedding.weight.grad
    assert g is not None and torch.isfinite(g).all()
    used, unused = g[y].abs().sum(1), g[[1, 2]].abs().sum(1)
    assert (used > 0).all() and (unused == 0).all()


@pytest.mark.gpu
def test_b_outputs_differ_across_labels():
    m = _unet().eval()
    x, t = torch.randn(1, 3, 32, 32, device="cuda").repeat(N_CLS, 1, 1, 1), torch.full((N_CLS,), 300, device="cuda")
    with torch.no_grad():
        out = m(x, t, class_labels=torch.arange(N_CLS, device="cuda")).sample
    d = (out[:, None] - out[None]).abs().flatten(2).mean(-1)
    assert (d + torch.eye(N_CLS, device="cuda") > 1e-6).all(), "two labels gave identical outputs"


@pytest.mark.gpu
def test_c_null_class_is_distinct_from_every_real_class():
    m = _unet().eval()
    emb = m.class_embedding.weight
    assert all(not torch.equal(emb[N_CLS], emb[c]) for c in range(N_CLS))
    x, t = torch.randn(1, 3, 32, 32, device="cuda").repeat(N_CLS + 1, 1, 1, 1), torch.full((N_CLS + 1,), 300, device="cuda")
    with torch.no_grad():
        out = m(x, t, class_labels=torch.arange(N_CLS + 1, device="cuda")).sample
    assert ((out[:N_CLS] - out[N_CLS]).abs().flatten(1).mean(1) > 1e-6).all()


@pytest.mark.gpu
def test_label_dropout_uses_only_the_null_index_at_the_configured_rate():
    y = torch.randint(0, N_CLS, (20000,), device="cuda")
    out = generator.drop_labels(y, 0.1, N_CLS, torch.Generator(device="cuda").manual_seed(0))
    dropped = out == N_CLS
    assert 0.09 < dropped.float().mean().item() < 0.11
    assert torch.equal(out[~dropped], y[~dropped]) and out.max().item() == N_CLS
    assert torch.equal(generator.drop_labels(y, 0.0, N_CLS, None), y)


def test_ema_decay_warms_up_and_is_capped():
    assert generator.ema_decay(0.9999, 0) == pytest.approx(0.1)
    assert generator.ema_decay(0.9999, 10**7) == 0.9999


# ---- (e) data: training role only ------------------------------------------------------------------------------------

def test_e_generator_data_is_the_train_role_only(project, monkeypatch):
    cfg, rows, root, _ = project
    seen = []
    real = data.load_tiles

    def spy(rs, r, **kw):
        seen.extend(x["role"] for x in rs)
        return real(rs, r, **kw)

    monkeypatch.setattr(generator, "load_tiles", spy)
    x, y, h, n = generator.training_tiles(rows, root)  # val/test files do not exist: they are never opened
    assert set(seen) == {"train"} and n == len(x) == 18 and sorted(y.tolist()) == sorted([i // 2 for i in range(18)])
    assert h == generator.subset_hash([r for r in rows if r["role"] == "train"])
    assert h != generator.subset_hash([r for r in rows if r["role"] != "test"])


def test_e_subset_hash_ignores_row_order(project):
    _, rows, _, _ = project
    tr = [r for r in rows if r["role"] == "train"]
    assert generator.subset_hash(tr) == generator.subset_hash(list(reversed(tr)))


def test_generator_source_reads_no_other_role():
    src = (ROOT / "src" / "crcdiff" / "generator.py").read_text(encoding="utf-8")
    assert '"val"' not in src and '"test"' not in src and "final=True" not in src


# ---- training loop, resume, ledger ------------------------------------------------------------------------------------

@pytest.mark.gpu
def test_tiny_generator_run_writes_a_complete_ledger_row(project):
    cfg, rows, root, hashes = project
    x, y, h, _ = generator.training_tiles(rows, root)
    row = generator.train_generator(cfg, "g", x, y, hashes, h, root, log=lambda s: None)
    p = experiment_paths(cfg, "g", root)
    assert row["kind"] == "generator" and row["counts"]["optimizer_steps"] == 5  # ceil(2 * 18 / 8)
    assert row["train_subset_sha256"] == h and row["num_class_embeds"] == N_CLS + 1 and row["pretrained"] is False
    assert row["resumed_from_step"] is None and row["commits_touched"] == [ledger.git_state(root)["git_commit"]]
    assert row["determinism"]["deterministic"] is True and row["test_evaluated"] is False
    assert p["final"].is_file() and p["last"].is_file()  # last.pt is kept (S5, review F1)
    assert ledger.verify_chain(p["ledger"])["rows"] == len(ledger.read(p["ledger"]))
    model, sha, _ = generator.load_generator(cfg, "g", root)
    assert sha == row["final_checkpoint_sha256"] and model.class_embedding.num_embeddings == N_CLS + 1
    assert generator.train_generator(cfg, "g", x, y, hashes, h, root, log=lambda s: None)["time"] == row["time"]


@pytest.mark.gpu
def test_interrupted_generator_run_resumes_with_the_same_stream(project):
    cfg, rows, root, hashes = project
    x, y, h, _ = generator.training_tiles(rows, root)
    full = generator.train_generator(cfg, "full", x, y, hashes, h, root, log=lambda s: None)
    assert generator.train_generator(cfg, "cut", x, y, hashes, h, root, log=lambda s: None, stop_after=3) is None
    assert experiment_paths(cfg, "cut", root)["last"].is_file()
    resumed = generator.train_generator(cfg, "cut", x, y, hashes, h, root, log=lambda s: None)
    assert resumed["resumed_from_step"] == 3 and resumed["resumes"] == 1
    assert [r["step"] for r in resumed["metrics"]["history"]] == [r["step"] for r in full["metrics"]["history"]]
    assert resumed["metrics"]["loss_last"] == pytest.approx(full["metrics"]["loss_last"], rel=0.05)


@pytest.mark.gpu
def test_two_one_epoch_segments_equal_one_uninterrupted_run(project):
    """S5 F1: --stop-at-epoch segments (step-aligned toy epochs) reproduce the uninterrupted run exactly."""
    from crcdiff import checkpoint

    cfg, rows, root, hashes = project
    cfg["generator"].update(epochs=2, batch_size=6, checkpoint_every=100, log_every=1)  # 18 tiles: 3 steps/epoch
    x, y, h, _ = generator.training_tiles(rows, root)
    chash = config_hash(cfg)
    whole = generator.train_generator(cfg, "whole", x, y, hashes, h, root, log=lambda s: None)
    seg1 = generator.train_generator(cfg, "seg", x, y, hashes, h, root, log=lambda s: None, stop_at_epoch=1)
    assert seg1["kind"] == "segment" and seg1["step"] == 3 and seg1["already_done"] is False
    assert config_hash(cfg) == chash  # stopping is not part of the config
    led = experiment_paths(cfg, "seg", root)["ledger"]
    assert not [r for r in ledger.read(led, kind="generator") if r["experiment_id"] == "seg"]  # no generator row yet
    again = generator.train_generator(cfg, "seg", x, y, hashes, h, root, log=lambda s: None, stop_at_epoch=1)
    assert again["already_done"] is True and again["step"] == 3
    final = generator.train_generator(cfg, "seg", x, y, hashes, h, root, log=lambda s: None, stop_at_epoch=2)
    assert final["kind"] == "generator" and final["config_hash"] == whole["config_hash"] == chash
    assert final["resume_steps"] == [3] and [(s["from_step"], s["to_step"]) for s in final["segments"]] == [(0, 3), (3, 6)]
    seg_rows = [r for r in ledger.read(led, kind="checkpoint") if r["experiment_id"] == "seg" and r.get("segment_end")]
    assert [(r["epoch"], r["step"]) for r in seg_rows] == [(1, 3)]
    assert [r["loss"] for r in final["metrics"]["history"]] == [r["loss"] for r in whole["metrics"]["history"]]
    states = []
    for eid, row in (("whole", whole), ("seg", final)):
        p = experiment_paths(cfg, eid, root)
        assert p["last"].is_file()  # kept after the final epoch
        ck = checkpoint.load_checkpoint(p["final"], experiment_id=eid, config_hash=chash, ledger_path=led)
        assert ck["sha256"] == row["final_checkpoint_sha256"]
        states.append(ck["state"])
    for k in ("model", "ema"):
        assert all(torch.equal(states[0][k][n], states[1][k][n]) for n in states[0][k]), k
    assert ledger.verify_chain(led)["rows"] == len(ledger.read(led))


def test_generator_and_classifier_refuse_to_start_without_cuda(project, monkeypatch):
    """Runtime CUDA assertion: no training starts (and nothing is written) when CUDA is unavailable."""
    from crcdiff.train import train_run

    cfg, rows, root, hashes = project
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    x = torch.zeros(18, 3, 32, 32, dtype=torch.uint8)
    y = torch.zeros(18, dtype=torch.long)
    with pytest.raises(NoGpuError):
        generator.train_generator(cfg, "g", x, y, hashes, "b" * 64, root)
    cfg["train"].update(total_steps=2, warmup_steps=1, eval_every=1)
    with pytest.raises(NoGpuError):
        train_run(cfg, "c", (x, y), (x, y), hashes, root)
    assert not (root / cfg["paths"]["ledger"]).exists()


# ---- sampling ---------------------------------------------------------------------------------------------------------

def test_pool_plan_is_nested_and_seeds_are_independent_of_batching():
    small, big = sampling.pool_plan({0: 2, 1: 2}), sampling.pool_plan({0: 4, 1: 4})
    for c in (0, 1):
        assert [it for it in small if it[0] == c] == [it for it in big if it[0] == c][:2]
    seeds = {sampling.image_seed(0, c, i) for c, i in big}
    assert len(seeds) == len(big) and sampling.image_seed(0, 0, 0) != sampling.image_seed(1, 0, 0)


@pytest.mark.gpu
@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_ddim_sampling_is_nested_and_reproducible(guidance):
    gcfg = _tiny_cfg()["generator"]
    m = _unet().eval()
    small = sampling.sample_items(m, sampling.pool_plan({0: 2, 5: 2}), gcfg, 5, guidance, 0, 32, batch_size=3)
    big = sampling.sample_items(m, sampling.pool_plan({0: 3, 5: 3}), gcfg, 5, guidance, 0, 32, batch_size=4)
    assert small.dtype == torch.uint8 and small.shape == (4, 3, 32, 32)
    prefix = torch.cat([big[0:2], big[3:5]])
    diff = (small.int() - prefix.int()).abs()  # same images; batch composition only changes bf16 rounding
    assert diff.float().mean().item() < 0.5 and diff.max().item() <= 8


@pytest.mark.gpu
def test_guidance_changes_the_samples_and_needs_a_null_class():
    gcfg = _tiny_cfg()["generator"]
    m = _unet().eval()
    items = sampling.pool_plan({3: 2})
    a = sampling.sample_items(m, items, gcfg, 5, 1.0, 0, 32, batch_size=2)
    b = sampling.sample_items(m, items, gcfg, 5, 3.0, 0, 32, batch_size=2)
    assert not torch.equal(a, b)
    with pytest.raises(ValueError, match="null class"):
        sampling.sample_items(m, items, {**gcfg, "null_class": False}, 5, 3.0, 0, 32, batch_size=2)


def test_generator_config_is_complete_and_hashable():
    cfg = load_config()
    g = cfg["generator"]
    assert g["epochs"] == "TBD" and g["label_dropout"] == 0.1 and g["prediction_type"] == "epsilon"
    assert g["num_train_timesteps"] == 1000 and g["beta_schedule"] == "linear" and g["batch_size"] == 16
    assert g["deterministic"] is True and cfg["train"]["deterministic"] is False
    assert cfg["crc_histo"]["split"]["min_class_share"] == 0.05
    assert config_hash(cfg) != config_hash({**cfg, "generator": {**g, "label_dropout": 0.2}})


@pytest.mark.gpu
def test_deterministic_mode_sets_and_clears_every_flag():
    from crcdiff.device import set_determinism

    on = set_determinism(True)
    assert on["deterministic"] and on["cudnn_deterministic"] and not on["cudnn_benchmark"]
    assert on["deterministic_algorithms"] and on["deterministic_warn_only"] and on["cublas_workspace_config"]
    assert not on["sdpa_flash"] and not on["sdpa_mem_efficient"]
    off = set_determinism(False)
    assert not off["deterministic_algorithms"] and not off["cudnn_deterministic"] and off["sdpa_mem_efficient"]


@pytest.mark.gpu
def test_deterministic_generator_steps_are_bitwise_repeatable(project):
    cfg, rows, root, hashes = project
    x, y, h, _ = generator.training_tiles(rows, root)
    cfg["generator"]["epochs"] = 1
    a = generator.train_generator(cfg, "d1", x, y, hashes, h, root, log=lambda s: None)
    b = generator.train_generator(cfg, "d2", x, y, hashes, h, root, log=lambda s: None)
    assert [r["loss"] for r in a["metrics"]["history"]] == [r["loss"] for r in b["metrics"]["history"]]
