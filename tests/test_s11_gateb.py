"""S11 Part 2 / 4: Gate B freeze list, sealed-test path (same preprocessing as validation, stored predictions, once per
checkpoint), the S3 classical seed-0 checkpoint through the sealed path (no test data), bootstrap statistics, and the
exploratory tools (perturbations; attention hook equals softmax(QK^T/sqrt(d)); rollout rows sum to 1)."""
import ast
import copy
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from crcdiff import checkpoint, exploratory as ex, gate_b, ledger, train
from crcdiff.acquire import resize_to_cache
from crcdiff.config import load_config
from crcdiff.data import TestSealError, load_tiles, rows_for_role
from crcdiff.manifest import sha256_bytes, sha256_file
from crcdiff.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from test_train import _tiles, project  # noqa: E402,F401  (fixture reused)

LEDGER = ROOT / "runs" / "ledger.jsonl"
S3_ID = "s3_vit_b16_128px_classical_lr0.0001_seed0"


# ---- (a) freeze list ------------------------------------------------------------------------------------------------

def test_starc9_plan_is_the_36_frozen_checkpoints():
    plan = gate_b.starc9_plan()
    ids = [p[0] for p in plan]
    assert len(plan) == 36 == len(set(ids))
    arms = [p[1] for p in plan]
    assert arms.count("none") == arms.count("classical") == arms.count("adddata_lam1") == arms.count("real64") == 3
    assert sum(a.startswith("lambda") for a in arms) == 12 and sum(a.startswith("control_") for a in arms) == 12
    assert S3_ID in ids and ids[-3:] == [f"s11_vit_b16_128px_real64_seed{s}" for s in range(3)]


@pytest.mark.skipif(not LEDGER.exists(), reason="project ledger not present")
def test_crc_plan_follows_the_lr_selection_annotation_and_the_ledger_resolves_every_non_real64_checkpoint():
    plan = gate_b.crc_plan(LEDGER)
    assert len(plan) == 36 and len({p[0] for p in plan}) == 36
    assert {(a, f) for _, a, f, _ in plan} == {(a, f) for a in gate_b.CRC_ARMS for f in gate_b.FRACTIONS}
    for eid, arm, f, lr in plan:
        assert f"_f{f:g}_lr{lr:g}_seed" in eid and arm in eid
    for eid, *_ in gate_b.starc9_plan()[:-3] + plan:
        run, ck, src = gate_b.resolve(LEDGER, eid)
        assert ck["experiment_id"] == eid and not run["test_evaluated"]
        assert src == ("annotation" if eid == S3_ID else "run_row")


def test_check_rows_reports_missing_and_tampered_files(tmp_path, monkeypatch):
    f = tmp_path / "runs" / "checkpoints" / "e1" / "final.pt"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"abc")
    sha = sha256_bytes(b"abc")
    info = {"run": {"test_evaluated": False, "external_reference": False}, "final_sha256": sha}
    monkeypatch.setattr(checkpoint, "completed_final", lambda path, eid: info)
    row = {"experiment_id": "e1", "role": "starc9", "arm": "classical", "checkpoint_path": "runs/checkpoints/e1/final.pt",
           "sha256": sha}
    probs = gate_b.check_rows([row], "x", tmp_path)
    assert all("role" in p for p in probs)  # only the row counts are wrong
    f.write_bytes(b"abd")
    assert any("file SHA-256 differs" in p for p in gate_b.check_rows([row], "x", tmp_path))
    f.unlink()
    assert any("missing" in p for p in gate_b.check_rows([row], "x", tmp_path))
    assert any("differs from the ledger" in p or "!=" in p
               for p in gate_b.check_rows([{**row, "sha256": "0" * 64}], "x", tmp_path))
    assert any("duplicate" in p for p in gate_b.check_rows([row, row], "x", tmp_path))


def test_csv_round_trip():
    rows = [{k: f"{k}{i}" for k in gate_b.FREEZE_COLUMNS} for i in range(3)]
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.csv"
        p.write_text(gate_b.to_csv(rows), encoding="utf-8")
        assert gate_b.read_csv(p) == rows
        assert gate_b.to_csv(rows).splitlines()[0] == ",".join(gate_b.FREEZE_COLUMNS)


# ---- (b) sealed-test preprocessing equals the validation preprocessing ---------------------------------------------

def _png(seed, size):
    from PIL import Image

    g = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(g.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_tcga_tiles_go_through_the_same_resize_and_loader_as_validation_tiles(tmp_path):
    rows = []
    for role in ("val", "test"):
        for i in range(6):
            data, _ = resize_to_cache(_png(i, 256), 128, "lanczos")  # the acquisition cache step of every role
            rel = f"cache/{role}/t{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(data)
            rows.append({"role": role, "label": str(i % 3), "cache_path": rel, "cache_res": "128", "cache_sha256": sha256_bytes(data)})
    xv, yv = load_tiles(rows_for_role(rows, "val"), tmp_path)
    xt, yt, meta = train.starc9_test_loader(rows, tmp_path)()
    assert torch.equal(xv, xt) and torch.equal(yv, yt) and xt.dtype == torch.uint8 and xt.shape == (6, 3, 128, 128)
    assert meta["keys"] == [r["cache_path"] for r in rows if r["role"] == "test"] and meta["groups"] is None
    with pytest.raises(TestSealError):
        rows_for_role(rows, "test")


@pytest.mark.skipif(not (ROOT / "manifests").exists(), reason="manifests not present")
def test_real_manifest_caches_validation_and_tcga_tiles_identically():
    from crcdiff.acquire import manifest_path
    from crcdiff.manifest import read_manifest

    cfg = load_config([ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml")])
    p = manifest_path(cfg, ["train", "val", "test"], ROOT)
    if not p.exists():
        pytest.skip("manifest not present")
    rows = read_manifest(p)
    keys = {(r["role"], r["cache_res"], r["resize_method"]) for r in rows if r["role"] in ("val", "test")}
    assert keys == {("val", "128", "lanczos"), ("test", "128", "lanczos")}  # same resize for both roles
    assert {(r["orig_w"], r["orig_h"]) for r in rows if r["role"] == "test"} == {("256", "256")}
    odd = [r for r in rows if r["role"] == "val" and (r["orig_w"], r["orig_h"]) != ("256", "256")]
    assert len(odd) == 6 and {(r["class"], r["orig_w"]) for r in odd} == {("MUS", "224")}  # known source sizes


def test_crc_test_split_uses_the_crc_validation_loader(tmp_path):
    from PIL import Image

    from crcdiff.finetune import crc_rows_for_split, load_crc_tiles

    cfg = load_config([ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s9.yaml")])
    cfg["crc_histo"]["root"] = "crc"
    rows = []
    for split in ("val", "test"):
        for i in range(5):
            buf = io.BytesIO()
            Image.fromarray(np.random.default_rng(i).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(buf, "JPEG")
            rel = f"{split}/img{i}_1.jpeg"
            (tmp_path / "crc" / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "crc" / rel).write_bytes(buf.getvalue())
            rows.append({"path": rel, "label": str(i % 4), "src_image": str(i), "sha256": sha256_bytes(buf.getvalue()),
                         "split": split})
    rz = cfg["rq2"]["input_resize"]
    xv, yv = load_crc_tiles(crc_rows_for_split(rows, "val"), tmp_path / "crc", rz["to"], rz["from"], rz["method"])
    xt, yt, meta = gate_b.crc_test_loader(cfg, tmp_path, rows)()
    assert torch.equal(xv, xt) and torch.equal(yv, yt) and xt.shape == (5, 3, 128, 128)
    assert meta["groups"] == [str(i) for i in range(5)]


@pytest.mark.gpu
def test_validation_and_test_paths_give_identical_normalised_tensors(project, monkeypatch):
    cfg, rows, root, hashes = project
    rows = [r for r in rows if r["role"] != "test"]
    rows += [{**r, "role": "test"} for r in rows if r["role"] == "val"]  # the same tiles as test role
    seen = []
    orig = train.predict

    def rec(model, x_u8, norm, bs, amp):
        dev = next(model.parameters()).device
        seen.append(norm(x_u8.to(dev).float().div(255)).cpu())
        return orig(model, x_u8, norm, bs, amp)

    monkeypatch.setattr(train, "predict", rec)
    run = train.train_run(cfg, "exp", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)
    val_input = seen[-1]
    out = train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True,
                                      expected_sha256=run["final_checkpoint_sha256"])
    assert torch.equal(seen[-1], val_input)
    assert out["metrics"]["macro_f1"] == pytest.approx(run["metrics"]["final"]["macro_f1"], abs=1e-12)


# ---- (b) stored metrics, predictions and the once-only rule ---------------------------------------------------------

@pytest.mark.gpu
def test_sealed_evaluation_stores_metrics_and_float16_predictions_and_refuses_a_second_use(project):
    cfg, rows, root, hashes = project
    run = train.train_run(cfg, "exp", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)
    led = train.experiment_paths(cfg, "exp", root)["ledger"]
    with pytest.raises(checkpoint.UntrustedCheckpointError, match="frozen"):
        train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True, expected_sha256="0" * 64)
    assert ledger.read(led, kind="final_test_eval") == []  # refused before the started row
    out = train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True, test_role="starc9_test_tcga20k",
                                      expected_sha256=run["final_checkpoint_sha256"], predictions_dir="preds")
    m = out["metrics"]
    for k in ("macro_f1", "accuracy", "balanced_accuracy", "auroc_macro_ovr", "ece", "nll", "per_class_f1"):
        assert k in m
    assert m["ece_bins"] == 15 and len(m["confusion_matrix"]["matrix"]) == 9
    assert sum(map(sum, m["confusion_matrix"]["matrix"])) == 18 == out["counts"]["starc9_test_tcga20k"]
    p = root / out["predictions_path"]
    assert sha256_file(p) == out["predictions_sha256"]
    with np.load(p, allow_pickle=False) as z:
        assert z["prob"].dtype == np.float16 and z["prob"].shape == (18, 9) and len(z["keys"]) == 18
        assert np.allclose(z["prob"].astype(np.float32).sum(1), 1, atol=1e-2)
        assert np.array_equal(z["y"], [int(r["label"]) for r in rows if r["role"] == "test"])
    assert [r["status"] for r in ledger.read(led, kind="final_test_eval")] == ["started", "completed"]
    for kw in ({}, {"expected_sha256": run["final_checkpoint_sha256"]}):
        with pytest.raises(TestSealError, match="already used"):
            train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True, **kw)


@pytest.mark.gpu
def test_a_started_but_unfinished_evaluation_is_never_repeated(project):
    cfg, rows, root, hashes = project
    run = train.train_run(cfg, "exp", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)

    def boom():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True,
                                    expected_sha256=run["final_checkpoint_sha256"], load_test=boom)
    with pytest.raises(TestSealError, match="already used"):
        train.final_test_evaluation(cfg, "exp", rows, hashes, root, final=True,
                                    expected_sha256=run["final_checkpoint_sha256"])


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "runs" / "checkpoints" / S3_ID / "final.pt").exists(), reason="S3 checkpoint not present")
def test_s3_classical_seed0_final_loads_through_the_sealed_path_without_test_data():
    note = [a for a in ledger.read(LEDGER, kind="annotation") if a.get("final_checkpoint_sha256")
            and a["refers_to_experiment_id"] == S3_ID][0]
    path = ROOT / gate_b.final_path(S3_ID)
    ck = checkpoint.load_final_checkpoint(path, experiment_id=S3_ID, ledger_path=LEDGER)
    assert ck["sha256"] == note["final_checkpoint_sha256"] == sha256_file(path)
    assert ck["final_source"] == "annotation" and ck["step"] == 22500
    assert {"model", "mean", "std"} <= set(ck["state"])
    cfg = load_config([ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml")])
    from crcdiff.models import build_vit

    m = build_vit(cfg["model"]["vit"], 9, 128, 0)
    checkpoint.restore(m, ck["state"]["model"])  # strict: architecture matches


# ---- (c) statistics -------------------------------------------------------------------------------------------------

def test_macro_f1_matches_the_metrics_module_and_bootstrap_uses_the_same_indices():
    import s11_test_stats as st

    g = np.random.default_rng(0)
    y = g.integers(0, 4, 500)
    logits = g.normal(size=(500, 4)) + 2 * np.eye(4)[y]
    assert st.macro_f1(y, logits.argmax(1), 4) == pytest.approx(classification_metrics(logits, y)["macro_f1"], abs=1e-12)
    models = {("a", 0): {"pred": logits.argmax(1)}, ("b", 0): {"pred": logits.argmax(1)}}
    F = st.bootstrap(models, y, 4, 50, 1)
    assert np.array_equal(F[("a", 0)], F[("b", 0)])  # identical predictions -> identical replicates (same indices)
    F2 = st.bootstrap(models, y, 4, 50, 1)
    assert np.array_equal(F[("a", 0)], F2[("a", 0)])
    groups = np.repeat(np.arange(20).astype(str), 25)
    Fc = st.bootstrap(models, y, 4, 50, 1, groups)
    assert Fc[("a", 0)].shape == (50,) and not np.array_equal(Fc[("a", 0)], F[("a", 0)])


def test_stats_labels_and_no_p_values():
    src = (ROOT / "scripts" / "s11_test_stats.py").read_text(encoding="utf-8")
    assert "tile-level, ignores patient clustering (no patient IDs)" in src
    assert "p_value" not in src and "pvalue" not in src and "ttest" not in src and "scipy" not in src


# ---- Part 4 tools ----------------------------------------------------------------------------------------------------

def test_perturbations_are_deterministic_and_well_formed():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (5, 3, 32, 32), generator=g, dtype=torch.uint8)
    dev = "cuda" if torch.cuda.is_available() else None
    if dev is None:
        pytest.skip("no GPU")
    for name in ex.PERTURBATIONS:
        a, b = ex.perturb(x, name, 11, dev), ex.perturb(x, name, 11, dev)
        assert a.dtype == torch.uint8 and a.shape == x.shape and torch.equal(a, b), name
        assert not torch.equal(a, x), name
    flat = torch.full((2, 3, 16, 16), 0.4)
    assert torch.allclose(ex.gaussian_blur(flat, 2.0), flat, atol=1e-6)
    xf = x.float().div(255).clamp(0.05, 1)
    assert torch.allclose(ex.hed_perturb(xf, torch.ones(5, 3), torch.zeros(5, 3)), xf, atol=1e-4)
    assert torch.allclose(ex.rotate(xf, torch.zeros(5)), xf, atol=1e-5)


@pytest.mark.gpu
def test_attention_hook_equals_softmax_qk_and_rollout_rows_sum_to_one():
    from crcdiff.models import build_vit

    m = build_vit({"patch_size": 4, "num_layers": 3, "num_heads": 2, "hidden_dim": 16, "mlp_dim": 32, "dropout": 0.0},
                  3, 16, 0).cuda().eval()
    x = torch.rand(4, 3, 16, 16, device="cuda")
    inputs = {}
    hooks = [blk.ln_1.register_forward_hook(lambda mod, i, o, k=k: inputs.__setitem__(k, o.detach()))
             for k, blk in enumerate(m.encoder.layers)]
    with torch.no_grad():
        plain = m(x)
        with ex.AttentionRecorder(m) as rec:
            out = m(x)
    for h in hooks:
        h.remove()
    assert torch.allclose(out, plain, atol=1e-5) and len(rec.maps) == 3
    for k, blk in enumerate(m.encoder.layers):
        a = blk.self_attention
        d = a.embed_dim // a.num_heads
        q, kk, _ = (inputs[k] @ a.in_proj_weight.T + a.in_proj_bias).chunk(3, -1)
        q, kk = (t.view(4, -1, a.num_heads, d).transpose(1, 2) for t in (q, kk))
        manual = torch.softmax(q @ kk.transpose(-1, -2) / d ** 0.5, -1)
        assert rec.maps[k].shape == (4, 2, 17, 17) and torch.allclose(rec.maps[k], manual, atol=1e-5)
    r = ex.rollout(rec.maps)
    assert torch.allclose(r.sum(-1), torch.ones(4, 17, device="cuda"), atol=1e-5)
    p = ex.cls_patch_distribution(r)
    ent, top = ex.concentration(p, 0.10)
    assert torch.allclose(p.sum(-1), torch.ones(4, device="cuda"), atol=1e-5)
    assert bool((ent <= np.log(16) + 1e-5).all()) and bool(((top > 0) & (top <= 1 + 1e-6)).all())
    assert all("forward" not in vars(blk.self_attention) for blk in m.encoder.layers)  # recorder removed


@pytest.mark.gpu
def test_exploratory_script_hook_self_check_passes():
    import s11_exploratory

    ok, msg = s11_exploratory.hook_self_check("cuda")
    assert ok, msg


# ---- static: only the Gate B script opens a test role ---------------------------------------------------------------

def test_only_the_gate_b_script_and_s3_single_run_call_the_sealed_evaluation():
    callers = set()
    for p in sorted((ROOT / "scripts").glob("*.py")):
        if "final_test_evaluation(" in p.read_text(encoding="utf-8"):
            callers.add(p.name)
    assert callers == {"s3_train_classifier.py", "s11_test_eval.py"}
    for name in ("s11_exploratory.py", "s11_test_stats.py", "s11_freeze.py", "s11_run_queue.py", "s11_train_real64.py"):
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "final=True" not in src and "rows_for_role(rows, \"test\"" not in src and "crc_test_loader" not in src, name
    tree = ast.parse((ROOT / "scripts" / "s11_exploratory.py").read_text(encoding="utf-8"))
    roles = [n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "rows_for_role"]
    assert roles == ["val"]
