"""S9: sealed-test checkpoint path (S3 annotation-registered final.pt), backbone loading with a new head, label
fractions, the CRC test seal, fine-tuning resume, control schedules, and the external-reference AST rules."""
import ast
import copy
import json
import sys
from pathlib import Path

import pytest
import torch

from crcdiff import checkpoint, finetune, ledger
from crcdiff.checkpoint import UntrustedCheckpointError
from crcdiff.config import load_config
from crcdiff.data import TestSealError
from crcdiff.models import build_vit
from crcdiff.train import experiment_paths, resolve_test_checkpoint, train_run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from ast_guard import REFERENCE_IMPORTERS, REFERENCE_MODULE, violations  # noqa: E402
from test_train import _tiles, project  # noqa: E402,F401  (fixture reused)

S9 = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s9.yaml")]
LEDGER = ROOT / "runs" / "ledger.jsonl"
S3_CLASSICAL = "s3_vit_b16_128px_classical_lr0.0001_seed0"
S3_FINAL = ROOT / "runs" / "checkpoints" / S3_CLASSICAL / "final.pt"
NEEDS_S3 = pytest.mark.skipif(not S3_FINAL.exists(), reason="S3 checkpoint not present (runs/ is not in Git)")
TINY = {"patch_size": 16, "dropout": 0.1, "num_layers": 1, "num_heads": 2, "hidden_dim": 32, "mlp_dim": 64}


def s9_cfg():
    return load_config(S9)


# ---- Part 1 (d): the sealed-test code path accepts the S3 classical seed-0 final.pt (no test data is read) ----------

@pytest.mark.gpu
@NEEDS_S3
def test_sealed_test_path_accepts_the_annotation_registered_s3_final_checkpoint(monkeypatch):
    import crcdiff.data
    import crcdiff.train

    def no_data(*a, **k):
        raise AssertionError("no tile may be read by this test")

    monkeypatch.setattr(crcdiff.data, "load_tiles", no_data)
    monkeypatch.setattr(crcdiff.train, "load_tiles", no_data)
    from s8_train_arm import arm_config

    cfg = arm_config(S9[:3], [], "classical", 0)
    ck = resolve_test_checkpoint(cfg, S3_CLASSICAL, ROOT)
    note = [a for a in ledger.read(LEDGER, kind="annotation") if a["refers_to_experiment_id"] == S3_CLASSICAL
            and a.get("final_checkpoint_sha256")][-1]
    assert ck["final_source"] == "annotation" and ck["sha256"] == note["final_checkpoint_sha256"]
    assert not ck["run_row"].get("final_checkpoint_sha256")  # the run row predates the field
    assert ck["step"] == 22500 and ck["experiment_id"] == S3_CLASSICAL
    # S9 asserted no test read yet; after Gate B (S11) the checkpoint was tested exactly once (started + completed),
    # on the annotation-registered final checkpoint.
    tests = [r for r in ledger.read(LEDGER, kind="final_test_eval") if r["experiment_id"] == S3_CLASSICAL]
    assert len(tests) <= 2 and sorted(r["status"] for r in tests) in ([], ["completed", "started"])
    assert all(r["checkpoint_sha256"] == note["final_checkpoint_sha256"] for r in tests)


@pytest.mark.gpu
@NEEDS_S3
def test_rq2_builder_loads_the_s3_backbone_and_initialises_a_new_four_class_head():
    from s9_finetune import builder

    cfg = finetune.run_config(s9_cfg(), "starc9_real", 0.1, 1e-4, 0)
    model, info = builder(cfg, "starc9_real", 0)()
    assert info["init"] == "starc9_real" and info["init_experiment_id"] == S3_CLASSICAL
    assert info["init_final_source"] == "annotation" and info["external_reference"] is False
    assert info["head_dropped"] == ["heads.head.bias", "heads.head.weight"] and info["head_new"] == info["head_dropped"]
    assert tuple(model.heads.head.weight.shape) == (4, 768)
    src = checkpoint.load_final_checkpoint(ROOT / "runs/checkpoints" / S3_CLASSICAL / "final.pt", experiment_id=S3_CLASSICAL,
                                           ledger_path=LEDGER)["state"]["model"]
    own = model.state_dict()
    assert all(torch.equal(own[k].cuda(), v) for k, v in src.items() if not k.startswith("heads."))


# ---- head replacement and checkpoint verification (tiny models) -----------------------------------------------------

@pytest.mark.gpu
def test_restore_backbone_keeps_the_new_head_and_refuses_mismatched_shapes():
    src = build_vit(TINY, 9, 32, seed=0)
    dst = build_vit(TINY, 4, 32, seed=1)
    head0 = {k: v.clone() for k, v in dst.state_dict().items() if k.startswith("heads.")}
    info = checkpoint.restore_backbone(dst, src.state_dict())
    s, d = src.state_dict(), dst.state_dict()
    assert all(torch.equal(s[k], d[k]) for k in s if not k.startswith("heads."))
    assert all(torch.equal(head0[k], d[k]) for k in head0) and info["dropped"] == sorted(head0)
    other = build_vit({**TINY, "hidden_dim": 16, "mlp_dim": 32}, 9, 32, seed=0)
    with pytest.raises(UntrustedCheckpointError, match="does not match"):
        checkpoint.restore_backbone(build_vit(TINY, 4, 32, seed=1), other.state_dict())


@pytest.mark.gpu
def test_final_checkpoint_loading_refuses_hash_mismatch_and_non_final_files(project):
    cfg, rows, root, hashes = project
    train_run(cfg, "pre", _tiles(rows, root, "train"), _tiles(rows, root, "val"), hashes, root, log=lambda s: None)
    p = experiment_paths(cfg, "pre", root)
    ck = checkpoint.load_final_checkpoint(p["final"], experiment_id="pre", ledger_path=p["ledger"])
    assert ck["final_source"] == "run_row" and ck["step"] == 6
    tampered = p["dir"] / "tampered.pt"
    tampered.write_bytes(p["final"].read_bytes() + b"x")
    with pytest.raises(UntrustedCheckpointError, match="not in the ledger"):
        checkpoint.load_final_checkpoint(tampered, experiment_id="pre", ledger_path=p["ledger"])
    with pytest.raises(UntrustedCheckpointError, match="not the registered final-step"):
        checkpoint.load_final_checkpoint(p["best"], experiment_id="pre", ledger_path=p["ledger"])
    with pytest.raises(UntrustedCheckpointError, match="no completed training run"):
        checkpoint.load_final_checkpoint(p["final"], experiment_id="other", ledger_path=p["ledger"])


# ---- label fractions and the CRC test seal (manifest metadata; real files) --------------------------------------------

def test_label_fractions_are_nested_stratified_and_train_only():
    cfg = s9_cfg()
    rows, sha = finetune.crc_manifest(cfg, ROOT)
    sub = {f: finetune.fraction_rows(cfg, ROOT, rows, sha, f) for f in cfg["rq2"]["fractions"]}
    paths = {f: {r["path"] for r in v} for f, v in sub.items()}
    assert paths[0.1] < paths[0.2] < paths[1.0]
    assert {len(v) for v in paths.values()} == {1341, 2682, 13410}
    assert all(r["split"] == "train" for v in sub.values() for r in v)
    full = {c: sum(r["class"] == c for r in sub[1.0]) for c in cfg["crc_histo"]["classes"]}
    for f in (0.1, 0.2):
        for c, n in full.items():
            assert abs(sum(r["class"] == c for r in sub[f]) - f * n) <= 1
    with pytest.raises(ValueError, match="not in the label-fraction file"):
        finetune.fraction_rows(cfg, ROOT, rows, sha, 0.5)
    with pytest.raises(ValueError, match="another split manifest"):
        finetune.fraction_rows(cfg, ROOT, rows, "0" * 64, 0.1)


def test_no_crc_test_rows_are_reachable(monkeypatch):
    cfg = s9_cfg()
    rows, _ = finetune.crc_manifest(cfg, ROOT)
    with pytest.raises(TestSealError, match="sealed"):
        finetune.crc_rows_for_split(rows, "test")
    seen = []
    monkeypatch.setattr(finetune, "load_crc_tiles", lambda r, *a, **k: seen.extend(r) or (None, None))
    for f in cfg["rq2"]["fractions"]:
        finetune.load_rq2_data(cfg, ROOT, f)
    assert seen and not any(r["split"] == "test" for r in seen)
    cfg["train"]["eval_role"] = "test"
    with pytest.raises(TestSealError):
        finetune.load_rq2_data(cfg, ROOT, 0.1)
    for name in ("s9_finetune.py", "s9_imagenet_reference.py", "s9_train_control.py", "s9_run_queue.py", "s9_data_checks.py"):
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "final=True" not in src and "final_test_evaluation" not in src and "--final" not in src
    assert "load_tiles" not in (ROOT / "scripts" / "s9_data_checks.py").read_text(encoding="utf-8")


# ---- fine-tuning run: schedule, ledger row, resume reproduces the batch stream ------------------------------------------

def _tiny_ft(root):
    cfg = finetune.run_config(s9_cfg(), "scratch", 1.0, 1e-3, 0)
    cfg["model"]["vit"].update(TINY)
    cfg["rq2"].update(min_steps=6, epochs=1, n_evals=2)
    cfg["rq2"]["input_resize"]["to"] = 32
    cfg["train"].update(batch_size=8, eval_batch_size=16)
    g = torch.Generator().manual_seed(0)
    tr = (torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8, generator=g), torch.arange(20) % 4)
    va = (torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8, generator=g), torch.arange(8) % 4)

    def build():
        return build_vit(cfg["model"]["vit"], 4, 32, cfg["seed"]), {"init": "scratch", "init_checkpoint_sha256": None,
                                                                    "external_reference": False}
    return cfg, tr, va, build


def test_rq2_schedule_follows_decision_45():
    cfg = s9_cfg()
    got = {n: finetune.schedule(cfg, n) for n in (1341, 2682, 13410)}
    assert [got[n]["total_steps"] for n in (1341, 2682, 13410)] == [1000, 1000, 4191]
    assert got[13410]["warmup_steps"] == 419 and got[1341]["warmup_steps"] == 100


@pytest.mark.gpu
def test_finetune_resume_reproduces_the_batch_stream(project, monkeypatch, tmp_path):
    _, _, root, _ = project
    hashes = {"crc_histo": "b" * 64, "crc_label_fractions": "c" * 64}
    calls, real = [], finetune.batch_indices
    monkeypatch.setattr(finetune, "batch_indices", lambda n, bs, seed, step: calls.append((step, real(n, bs, seed, step).tolist()))
                        or real(n, bs, seed, step))
    cfg, tr, va, build = _tiny_ft(root)
    whole = finetune_once(cfg, "whole", tr, va, hashes, root, build)
    reference = list(calls)
    calls.clear()

    class Stop(Exception):
        pass

    def stop_after_first_eval(msg):
        if "step 3/6" in msg:
            raise Stop

    with pytest.raises(Stop):
        finetune.finetune_run(cfg, "cut", tr, va, hashes, root, build, log=stop_after_first_eval)
    assert experiment_paths(cfg, "cut", root)["last"].is_file()
    row = finetune.finetune_run(cfg, "cut", tr, va, hashes, root, build, log=lambda s: None)
    assert calls == reference and [c[0] for c in calls] == list(range(6))
    assert row["resumed_from_step"] == 3 and row["resumes"] == 1
    assert [h["step"] for h in row["metrics"]["history"]] == [h["step"] for h in whole["metrics"]["history"]] == [3, 6]
    for k in ("init", "init_checkpoint_sha256", "fraction", "lr", "seed", "eval_role", "test_evaluated", "external_reference"):
        assert k in row
    assert row["eval_role"] == "val" and row["test_evaluated"] is False and row["init"] == "scratch"
    assert row["external_reference"] is False and experiment_paths(cfg, "cut", root)["final"].is_file()


def finetune_once(cfg, eid, tr, va, hashes, root, build):
    return finetune.finetune_run(cfg, eid, tr, va, hashes, root, build, log=lambda s: None)


@pytest.mark.gpu
def test_finetune_refuses_a_builder_that_does_not_match_the_arm(project):
    _, _, root, _ = project
    cfg, tr, va, build = _tiny_ft(root)

    def external():
        m, info = build()
        return m, {**info, "external_reference": True}

    with pytest.raises(ValueError, match="external_reference"):
        finetune.finetune_run(cfg, "x", tr, va, {"crc_histo": "b" * 64}, root, external, log=lambda s: None)
    bad = copy.deepcopy(cfg)
    bad["train"]["eval_role"] = "test"
    with pytest.raises(TestSealError):
        finetune.finetune_run(bad, "y", tr, va, {"crc_histo": "b" * 64}, root, build, log=lambda s: None)


# ---- equal-real-exposure controls (decision 44) ------------------------------------------------------------------------

def test_control_schedules_match_decision_44():
    from s9_train_control import control_config, experiment_id

    got = {}
    for st in (15000, 11250, 5625, 3750):
        c = control_config(S9, [], st, 1)
        t = c["train"]
        got[st] = (t["total_steps"], t["warmup_steps"], t["eval_every"], t["total_steps"] * t["batch_size"])
        assert t["lr"] == 1e-4 and t["augmentation"]["kind"] == "classical" and t["synthetic"]["lambda"] == 0
        assert c["model"]["vit"]["dropout"] == 0.1 and t["eval_role"] == "val" and t["deterministic"] is False
        assert t["total_steps"] // t["eval_every"] >= 5
    assert got == {15000: (15000, 1875, 1125, 480000), 11250: (11250, 1406, 1125, 360000),
                   5625: (5625, 703, 1125, 180000), 3750: (3750, 468, 750, 120000)}
    assert experiment_id(control_config(S9, [], 3750, 2), 3750, 2) == "s9_vit_b16_128px_classical_realexp120k_seed2"
    with pytest.raises(ValueError, match="approved control lengths"):
        control_config(S9, [], 22500, 0)


def test_queue_order_and_lr_grid():
    from s9_run_queue import FIRST, Queue

    q = Queue([str(p) for p in S9], [])
    jobs = q.all_jobs()
    assert jobs[0] == FIRST == ("rq2", "scratch", 1.0, 1e-4, 0)
    kinds = [j[0] for j in jobs]
    assert kinds == sorted(kinds, key=["rq2", "control", "ref"].index)  # RQ2, then controls, then the reference
    assert sum(k == "control" for k in kinds) == 12 and sum(k == "rq2" for k in kinds) == 45 and sum(k == "ref" for k in kinds) == 15
    grid = [j for j in jobs if j[0] == "rq2" and j[4] == 0]
    assert len(grid) == 27 and {j[3] for j in grid} == {3e-5, 1e-4, 3e-4}
    assert all(j[3] is None for j in jobs if j[0] in ("rq2", "ref") and j[4] != 0)  # lr not known before the grid ran


def test_queue_reports_render_with_fake_results(tmp_path, monkeypatch):
    import shutil

    import s9_run_queue as sq

    (tmp_path / "docs").mkdir()
    (tmp_path / "logs").mkdir()
    shutil.copy(ROOT / "docs" / "s9_data_checks.json", tmp_path / "docs")
    q = sq.Queue([str(p) for p in S9], [])
    monkeypatch.setattr(sq, "ROOT", tmp_path)

    def fake(eid, f1, steps):
        return {"experiment_id": eid, "duration_s": 600.0, "counts": {"optimizer_steps": steps},
                "metrics": {"final": {"macro_f1": f1, "accuracy": f1, "ece": 0.05,
                                      "per_class_f1": {c: f1 for c in ("a", "b", "c", "d")}}}, "telemetry": None}
    for s in (0, 1, 2):
        q.results[("control", 3750, s)] = fake("ctl", 0.90 + s / 1000, 3750)
    for lr in q.q["lrs"]:
        q.results[("rq2", "scratch", 0.1, lr, 0)] = fake("g", 0.5 + lr, 1000)
    best = q.chosen_lr("scratch", 0.1)
    assert best == 3e-4
    for s in (1, 2):
        q.results[("rq2", "scratch", 0.1, best, s)] = fake("s", 0.6, 1000)
    q.write_log()
    q.write_handoff("FINISHED", "now", "resume-cmd")
    text = (tmp_path / "docs" / "handoff_S9.md").read_text(encoding="utf-8")
    assert "STATUS: FINISHED" in text and "|3,750|120k|" in text and "0.9000/0.9010/0.9020" in text and "lam5:" in text and "|scratch|0.1|0.0003|" in text
    assert "verify_chain PASS" in text and "resume-cmd" in text and len(text.split()) < 400
    assert (tmp_path / "logs" / "s9_queue.md").is_file()


# ---- external reference isolation (decision 47) ---------------------------------------------------------------------

def test_reference_module_is_the_only_place_for_external_weights():
    ref = "import timm\nimport huggingface_hub\nm = timm.create_model('vit_base_patch16_224', pretrained=True)"
    assert violations(ref, f"src/crcdiff/{REFERENCE_MODULE}") == []
    for other in ("src/crcdiff/finetune.py", "src/crcdiff/models.py", "scripts/s9_finetune.py",
                  "scripts/s9_imagenet_reference.py", "src/crcdiff/train.py"):
        assert violations(ref, other), other
    for still_bad in ("import torch\nsd = torch.load('x.pth')", "m.load_state_dict(sd)",
                      "from huggingface_hub import hf_hub_download\nhf_hub_download('a/b', 'w.bin')",
                      "import safetensors.torch", "m = f(pretrained=flag)", "d = torch.device('cpu')"):
        assert violations(still_bad, f"src/crcdiff/{REFERENCE_MODULE}"), still_bad
    imp = "from crcdiff.reference_arms import build_imagenet_reference"
    assert violations(imp, "scripts/s9_imagenet_reference.py") == []
    for bad in ("scripts/s9_finetune.py", "scripts/s9_run_queue.py", "src/crcdiff/finetune.py", "src/crcdiff/train.py"):
        assert violations(imp, bad), bad
    assert violations("from .reference_arms import ARM", "src/crcdiff/finetune.py")


def test_nothing_else_imports_the_reference_module_or_external_weight_libraries():
    sources = sorted((ROOT / "src" / "crcdiff").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    importers = set()
    for p in sources:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] + [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else [])
            if any(n.rsplit(".", 1)[-1] == "reference_arms" for n in names):
                importers.add(p.name)
    assert importers == REFERENCE_IMPORTERS
    for p in sources:
        if p.name == REFERENCE_MODULE:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "import timm" not in txt and "import huggingface_hub" not in txt and "pretrained=True" not in txt, p.name
    assert json.loads(json.dumps(load_config(S9)["rq2"]["reference"]))["timm_model"].startswith("vit_base_patch16")
