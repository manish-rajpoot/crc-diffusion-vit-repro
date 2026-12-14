"""S6 Part 1: label-fidelity confusion matrix, the sampler/guidance sweep bookkeeping (toy runs), and a GPU check that
the sweep's guidance-1.0 sampling reproduces the S5 epoch-100 evaluation images for the same pool seed."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from crcdiff import ledger, sweep
from crcdiff.metrics import label_fidelity_report

ROOT = Path(__file__).resolve().parents[1]
GIT = {"git_commit": "a" * 40, "git_dirty": False}
CLASSES = ["ADI", "BLD", "FCT", "LYM", "MUC", "MUS", "NCS", "NOR", "TUM"]


# ---- confusion matrix ----------------------------------------------------------------------------------------------

def test_confusion_matrix_sums_to_the_number_of_images_and_matches_the_summary():
    rng = np.random.default_rng(0)
    req = np.repeat(np.arange(9), [112] + [111] * 8)
    pred = np.where(rng.random(len(req)) < 0.4, req, rng.integers(0, 9, len(req)))
    lf = label_fidelity_report(req, pred, CLASSES)
    cm = np.array(lf["confusion"]["matrix"])
    assert cm.shape == (9, 9) and cm.sum() == len(req) == lf["n"] == 1000
    assert lf["confusion"]["rows"] == "requested" and lf["confusion"]["classes"] == CLASSES
    assert (cm.sum(1) == np.bincount(req, minlength=9)).all() and (cm.sum(0) == np.bincount(pred, minlength=9)).all()
    assert lf["accuracy"] == round(float((req == pred).mean()), 4)
    for c, name in enumerate(CLASSES):
        assert lf["per_class_accuracy"][name] == round(float((pred[req == c] == c).mean()), 4)
        assert lf["predicted_share"][name] == round(float((pred == c).mean()), 4)
        assert cm[c, c] == int(((req == c) & (pred == c)).sum())


def test_eval_and_sweep_scripts_record_the_confusion_matrix():
    for name in ("s5_eval_checkpoint.py", "s6_sweep.py"):
        assert "label_fidelity_report(" in (ROOT / "scripts" / name).read_text(encoding="utf-8")


def test_sweep_script_is_flagged_uses_final_ema_and_never_reads_the_test_role():
    src = (ROOT / "scripts" / "s6_sweep.py").read_text(encoding="utf-8")
    assert '"external_evaluation_tool": True' in src and '"test_evaluated": False' in src
    assert "final=True" not in src and '"test"' not in src.replace('["train", "val", "test"]', "")
    assert 'load_generator(cfg, gen_id, ROOT, "ema")' in src and "assert eval_role != TEST_ROLE" in src
    assert "subprocess" not in src  # one process: one GPU job


def test_sweep_grid_and_ids():
    g = sweep.grid([25, 50], [1.0, 1.5, 2.0, 3.0])
    assert len(g) == 8 and g[0] == (25, 1.0) and g[-1] == (50, 3.0)
    ids = {sweep.config_id("gen", s, w) for s, w in g}
    assert len(ids) == 8 and "s6_sweep_gen_ddim25_w1.50" in ids


# ---- toy sweep: resume, table, handoff, stop cases -------------------------------------------------------------------

def _row(eid, steps, w, lf=0.4, fid=60.0, thermal=0.0):
    return {"experiment_id": eid, "status": "Fully executed", "config_hash": "c", "manifest_hashes": {"starc9": "b" * 64},
            "generator_checkpoint_sha256": "d" * 64, "reference_set": "stanford_small",
            "metrics": {"label_fidelity": {"accuracy": lf, "per_class_accuracy": {c: lf for c in CLASSES}},
                        "fid": {"synthetic_vs_real_train": {"fid": fid}, "synthetic_vs_real_stanford_small": {"fid": fid + 5},
                                "reference_real_stanford_small_same_n_vs_real_train": {"fid": 29.4},
                                "reference_real_train_same_n_vs_real_stanford_small": {"fid": 31.0}},
                        "memorisation": {"median_nn_dist_synthetic_to_train": 10.5, "median_nn_dist_real_heldout_to_train": 11.0,
                                         "frac_synthetic_below_real_p01": 0.003},
                        "sampling": {"n": 1000, "steps": steps, "guidance": w, "seconds": 100.0, "pool_seed": 0},
                        "telemetry": {"max_temp_c": 75.0, "thermal_slowdown_frac": thermal}, "peak_vram_gib": 3.2,
                        "seconds": 400.0},
            "external_evaluation_tool": True, "test_evaluated": False, **GIT}


class ToySweep:
    def __init__(self, tmp_path, fid=None, thermal=None):
        self.led, self.calls = tmp_path / "ledger.jsonl", []
        self.fid, self.thermal = fid or {}, thermal or {}
        ledger.append(self.led, {"refers_to_experiment_id": "toy", "refers_to_row": 0, "note": "start", **GIT}, kind="annotation")
        self.opts = {"generator_id": "gen", "configs": sweep.grid([25, 50], [1.0, 1.5, 2.0, 3.0]),
                     "table_path": tmp_path / "logs" / "s6_sweep.md", "table_name": "logs/s6_sweep.md",
                     "handoff_path": tmp_path / "docs" / "handoff_S6.md", "ledger_path": self.led, "resume_cmd": "toy-resume",
                     "max_thermal_frac": 0.10}

    def evaluate(self, s, w):
        self.calls.append((s, w))
        ledger.append(self.led, _row(sweep.config_id("gen", s, w), s, w, fid=self.fid.get((s, w), 60.0),
                                     thermal=self.thermal.get((s, w), 0.0)), kind="evaluation")

    def read(self, s, w):
        rows = [r for r in ledger.read(self.led, kind="evaluation") if r["experiment_id"] == sweep.config_id("gen", s, w)]
        return rows[-1] if rows else None

    def drive(self):
        lines = []
        out = sweep.drive(self.opts, self.evaluate, self.read, out=lines.append)
        return out, lines, self.opts["handoff_path"].read_text(encoding="utf-8")


def test_sweep_finishes_writes_table_and_handoff_and_resume_skips_finished(tmp_path):
    toy = ToySweep(tmp_path)
    (status, _), lines, handoff = toy.drive()
    assert status == sweep.FINISHED and len(toy.calls) == 8 and len(lines) == 8  # one line per configuration
    table = toy.opts["table_path"].read_text(encoding="utf-8")
    assert table.count("\n| 25 |") == 4 and table.count("\n| 50 |") == 4 and "ADI 0.40" in table
    assert "**STATUS: finished**" in handoff and "verify_chain PASS" in handoff and "toy-resume" in handoff
    assert "29.4 / 31.0" in handoff and len(handoff.split()) < 300
    toy.calls.clear()
    (status, _), lines, _ = toy.drive()  # rerun: every configuration has a row
    assert status == sweep.FINISHED and toy.calls == [] and all("already done" in x for x in lines)


def test_sweep_resume_runs_only_missing_configurations(tmp_path):
    toy = ToySweep(tmp_path)
    for s, w in [(25, 1.0), (25, 1.5), (50, 2.0)]:
        toy.evaluate(s, w)
    toy.calls.clear()
    (status, _), _, _ = toy.drive()
    assert status == sweep.FINISHED and len(toy.calls) == 5 and (25, 1.0) not in toy.calls and (50, 2.0) not in toy.calls


def test_sweep_stops_on_thermal_slowdown_and_on_non_finite_metrics(tmp_path):
    toy = ToySweep(tmp_path / "a", thermal={(25, 1.5): 0.2})
    (status, reason), _, handoff = toy.drive()
    assert status == sweep.STOPPED and "thermal" in reason and toy.calls == [(25, 1.0), (25, 1.5)]
    assert "**STATUS: stopped**" in handoff
    toy = ToySweep(tmp_path / "b", fid={(25, 2.0): float("nan")})
    (status, reason), _, handoff = toy.drive()
    assert status == sweep.FAILED and "non-finite" in reason and len(toy.calls) == 3
    assert "**STATUS: failed**" in handoff


def test_sweep_reports_an_exception_as_failed(tmp_path):
    toy = ToySweep(tmp_path)

    def boom(s, w):
        raise RuntimeError("CUDA out of memory")

    status, reason = sweep.drive(toy.opts, boom, toy.read, out=lambda s: None)
    assert status == sweep.FAILED and "out of memory" in reason
    assert "**STATUS: failed**" in toy.opts["handoff_path"].read_text(encoding="utf-8")


# ---- GPU: guidance 1.0 reproduces the S5 epoch-100 sampling ------------------------------------------------------------

GEN_ID = "s5_ddpm_128px_e100_seed0"
S5_GRID = ROOT / "runs" / "s5_eval" / GEN_ID / "e100_grid.png"


@pytest.mark.skipif(not (S5_GRID.exists() and (ROOT / "runs" / "checkpoints" / GEN_ID / "final.pt").exists()),
                    reason="needs the S5 generator checkpoint and its epoch-100 evaluation grid (local runs/)")
def test_sweep_guidance_1_reproduces_s5_epoch_100_sampling():
    import torch
    from PIL import Image

    from crcdiff.config import load_config
    from crcdiff.generator import load_generator

    spec = importlib.util.spec_from_file_location("s6_sweep_under_test", ROOT / "scripts" / "s6_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cfg = load_config([ROOT / "config" / "amendment1.yaml"], ["generator.deterministic=false"])
    cfg["generator"]["epochs"], cfg["seed"] = 100.0, 0  # float, as the training script stored it
    g = cfg["generator"]
    model, _, _ = load_generator(cfg, GEN_ID, ROOT, "ema")  # final.pt (the S5 evaluation used last.pt at e100)
    k = len(cfg["starc9"]["classes"])
    per_class = {c: 8 for c in range(k)}  # the S5 grid shows images (class, 0..7) of its balanced plan
    items = [(c, i) for c in range(k) for i in range(8)]
    syn = mod.sample_images(model, g, items, 25, 1.0, g["sample"]["seed"], cfg["image"]["resolution"])
    new = mod.class_grid(syn, per_class).astype(np.int16)
    old = np.asarray(Image.open(S5_GRID).convert("RGB")).astype(np.int16)
    assert new.shape == old.shape
    diff = np.abs(new - old)
    print(f"S5-e100 reproduction: mean |diff| {diff.mean():.3f}, max {diff.max()}, frac>16 {(diff > 16).mean():.5f}")
    # bf16 autocast, non-deterministic kernels and a different batch composition: small pixel differences only
    assert diff.mean() < 2.0 and (diff > 16).mean() < 0.01, (float(diff.mean()), float((diff > 16).mean()))
    del model
    torch.cuda.empty_cache()
