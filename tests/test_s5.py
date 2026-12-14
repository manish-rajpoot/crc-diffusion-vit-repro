"""S5 Part 1: evaluation fixes F3-F5, the periodic evaluation script, and the segment driver (toy runs)."""
from pathlib import Path

import pytest
import torch

from crcdiff import ledger, segments

ROOT = Path(__file__).resolve().parents[1]
GIT = {"git_commit": "a" * 40, "git_dirty": False}


def _et():
    import sys

    sys.modules.pop("crcdiff.evaluation_tools", None)
    exec("import crcdiff.evaluation_tools", {"__name__": "__main__"})
    from crcdiff import evaluation_tools as et

    return et


# ---- F3: versions recorded and pinned ------------------------------------------------------------------------------

def test_f3_package_versions_are_recorded_and_pinned():
    import pytorch_fid
    import scipy

    v = _et().package_versions()
    assert v == {"pytorch_fid": pytorch_fid.__version__, "scipy": scipy.__version__, "torch": torch.__version__}
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pins = dict(line.split("==") for line in req.splitlines() if "==" in line and not line.startswith("#"))
    assert pins["pytorch-fid"] == pytorch_fid.__version__ and pins["scipy"] == scipy.__version__
    assert pins["torch"] == torch.__version__ and "diffusers" in pins
    assert '"packages": package_versions()' in (ROOT / "src" / "crcdiff" / "evaluation_tools.py").read_text(encoding="utf-8")


# ---- F4: same-n real-vs-real reference -----------------------------------------------------------------------------

@pytest.mark.gpu
def test_f4_fid_report_has_a_reference_at_the_synthetic_n():
    et = _et()
    g = torch.Generator(device="cuda").manual_seed(0)
    syn, train, val = (torch.randn(n, 16, device="cuda", generator=g, dtype=torch.float64) for n in (50, 400, 300))
    rep = et.fid_report(syn, train, val, "stanford_small", seed=0)
    assert et.same_n_key(rep) == "reference_real_stanford_small_same_n_vs_real_train"
    ref = rep["reference_real_stanford_small_same_n_vs_real_train"]
    assert (ref["n_a"], ref["n_b"]) == (50, 400) and rep["synthetic_vs_real_train"]["n_a"] == 50
    assert rep["reference_real_train_vs_real_stanford_small"]["n_b"] == 300
    idx = et.same_n_subsample(300, 50, 0, "cuda")
    assert torch.equal(idx, et.same_n_subsample(300, 50, 0, "cuda")) and len(set(idx.tolist())) == 50
    assert ref["fid"] == pytest.approx(et.fid_from_features(val[idx], train)["fid"])
    with pytest.raises(ValueError):
        et.same_n_subsample(10, 11, 0, "cuda")


# ---- F5: memorisation check ----------------------------------------------------------------------------------------

@pytest.mark.gpu
def test_f5_nearest_distances_match_brute_force():
    et = _et()
    g = torch.Generator(device="cuda").manual_seed(1)
    a, b = torch.randn(300, 32, device="cuda", generator=g), torch.randn(700, 32, device="cuda", generator=g)
    want = torch.cdist(a.double(), b.double(), compute_mode="donot_use_mm_for_euclid_dist").min(1).values
    assert torch.allclose(et.nearest_distances(a, b, chunk=64), want, atol=1e-8)


@pytest.mark.gpu
def test_f5_memorised_copies_are_flagged_and_fresh_samples_are_not():
    et = _et()
    g = torch.Generator(device="cuda").manual_seed(2)
    train = torch.randn(2000, 32, device="cuda", generator=g, dtype=torch.float64)
    heldout = torch.randn(200, 32, device="cuda", generator=g, dtype=torch.float64)
    copies = train[:200] + 1e-6
    m = et.memorisation_check(copies, heldout, train)
    assert m["frac_synthetic_below_real_p01"] == 1.0 and m["median_nn_dist_synthetic_to_train"] < 1e-3
    fresh = et.memorisation_check(torch.randn(200, 32, device="cuda", generator=g, dtype=torch.float64), heldout, train)
    assert fresh["frac_synthetic_below_real_p01"] < 0.05
    assert fresh["median_nn_dist_synthetic_to_train"] == pytest.approx(fresh["median_nn_dist_real_heldout_to_train"], rel=0.1)
    with pytest.raises(ValueError, match="same n"):
        et.memorisation_check(copies[:10], heldout, train)


# ---- evaluation script and driver: sealed test set, flags, segment flags ---------------------------------------------

def test_eval_script_is_flagged_never_reads_the_test_role_and_uses_last_pt():
    src = (ROOT / "scripts" / "s5_eval_checkpoint.py").read_text(encoding="utf-8")
    assert '"external_evaluation_tool": True' in src and '"test_evaluated": False' in src
    assert "final=True" not in src and '"test"' not in src.replace('["train", "val", "test"]', "")
    assert 'paths["last"]' in src and 'state"]["ema"]' in src and "checkpoint.load_checkpoint" in src
    assert "assert eval_role != TEST_ROLE" in src


def test_driver_runs_one_gpu_step_at_a_time():
    src = (ROOT / "scripts" / "s5_run_generator.py").read_text(encoding="utf-8")
    assert "--stop-at-epoch" in src and "proc.poll()" in src and "Popen" in src
    assert src.count("subprocess.Popen(") == 1  # one launcher, called synchronously for train then eval


# ---- driver toy runs: table and handoff in the finished / stopped / failed cases --------------------------------------

def _eval_row(epoch, lf, fid, sha):
    return {"experiment_id": f"s5_eval_toy_e{epoch:03d}", "status": "Fully executed", "config_hash": "c", "epoch": epoch,
            "manifest_hashes": {"starc9": "b" * 64}, "generator_checkpoint_sha256": sha,
            "metrics": {"label_fidelity": {"accuracy": lf},
                        "fid": {"synthetic_vs_real_train": {"fid": fid},
                                "reference_real_stanford_small_same_n_vs_real_train": {"fid": 12.5}},
                        "memorisation": {"median_nn_dist_synthetic_to_train": 9.0, "median_nn_dist_real_heldout_to_train": 8.0,
                                         "frac_synthetic_below_real_p01": 0.0},
                        "all_losses_finite": True, "seconds": 3.0},
            "external_evaluation_tool": True, "test_evaluated": False, **GIT}


class Toy:
    """Fake GPU steps writing real ledger rows; quality per epoch from ``lf``/``fid``."""

    def __init__(self, tmp_path, lf, fid, train_rc=None, throttle=0.0):
        self.led, self.lf, self.fid, self.train_rc, self.throttle = tmp_path / "ledger.jsonl", lf, fid, train_rc or {}, throttle
        self.calls = []
        ledger.append(self.led, {"refers_to_experiment_id": "toy", "refers_to_row": 0, "note": "start", **GIT}, kind="annotation")
        self.opts = {"experiment_id": "toy", "epochs": 3, "segment": 1, "tripwire_epoch": 1, "min_label_fidelity": 0.30,
                     "max_fid": 300.0, "max_thermal_frac": 0.10, "state_path": tmp_path / "logs" / "state.json",
                     "table_path": tmp_path / "logs" / "s5_segments.md", "handoff_path": tmp_path / "docs" / "handoff_S5.md",
                     "ledger_path": self.led, "handoff_extra": ["**Resume / rerun command:** `toy`"]}

    def train(self, e):
        self.calls.append(("train", e))
        return {"rc": self.train_rc.get(e, 0), "seconds": 10.0, "loss_last": 0.05, "thermal_abort": None,
                "segment": {"img_per_s": 40.0, "peak_vram_gib": 6.1},
                "telemetry": {"max_temp_c": 75.0, "thermal_slowdown_frac": self.throttle}}

    def evaluate(self, e):
        self.calls.append(("eval", e))
        ledger.append(self.led, _eval_row(e, self.lf[e], self.fid[e], f"{e:064x}"), kind="evaluation")
        return {"rc": 0, "seconds": 3.0, "telemetry": {"max_temp_c": 70.0}}

    def read(self, e):
        rows = [r for r in ledger.read(self.led, kind="evaluation") if r["epoch"] == e]
        return rows[-1] if rows else None

    def drive(self, **extra):
        lines = []
        out = segments.drive({**self.opts, **extra}, self.train, self.evaluate, self.read, out=lines.append)
        return out, lines, self.opts["handoff_path"].read_text(encoding="utf-8")


def test_driver_finished_run_writes_table_and_final_handoff_and_reruns_skip(tmp_path):
    toy = Toy(tmp_path, lf={1: 0.5, 2: 0.6, 3: 0.7}, fid={1: 250.0, 2: 200.0, 3: 150.0})
    (status, reason), lines, handoff = toy.drive()
    assert status == segments.FINISHED and reason == "" and len(lines) == 3  # one line per segment
    assert toy.calls == [("train", 1), ("eval", 1), ("train", 2), ("eval", 2), ("train", 3), ("eval", 3)]
    assert "**STATUS: finished**" in handoff and "verify_chain PASS" in handoff
    assert ledger.verify_chain(toy.led)["head_hash"] in handoff and "Resume / rerun command" in handoff
    assert f"e3 `{3:064x}"[:20] in handoff and len(handoff.split()) < 300
    tab = toy.opts["table_path"].read_text(encoding="utf-8")
    assert tab.count("\n| ") == 4 and "| 3 | 0.700 | 150.0 | 12.5 | 9.00 / 8.00 | 0.000 | 75 | no | 40.0 | 13 |" in tab
    toy.calls.clear()
    assert toy.drive()[0][0] == segments.FINISHED and toy.calls == []  # rerun: finished segments are skipped


def test_driver_stops_at_the_tripwire_and_does_not_silently_continue(tmp_path):
    toy = Toy(tmp_path, lf={1: 0.2, 2: 0.6, 3: 0.7}, fid={1: 250.0, 2: 200.0, 3: 150.0})
    (status, reason), lines, handoff = toy.drive()
    assert status == segments.STOPPED and "label fidelity 0.200 < 0.3" in reason
    assert toy.calls == [("train", 1), ("eval", 1)] and "STOP" in lines[0]
    assert "**STATUS: stopped by tripwire** - label fidelity" in handoff and "verify_chain PASS" in handoff
    assert "final.pt:** not written" in handoff
    toy.calls.clear()
    (status, reason), _, _ = toy.drive()
    assert status == segments.STOPPED and "earlier tripwire" in reason and toy.calls == []
    (status, _), _, _ = toy.drive(continue_after_tripwire=True)
    assert status == segments.FINISHED and toy.calls == [("train", 2), ("eval", 2), ("train", 3), ("eval", 3)]


def test_driver_fid_tripwire_and_failed_and_thermal_cases(tmp_path):
    (st, reason), _, h = Toy(tmp_path / "a", lf={1: 0.5}, fid={1: 350.0}).drive()
    assert st == segments.STOPPED and "FID vs train 350.0 > 300" in reason
    toy = Toy(tmp_path / "b", lf={1: 0.5, 2: 0.5, 3: 0.5}, fid={1: 99.0, 2: 99.0, 3: 99.0}, train_rc={2: 1})
    (st, reason), _, h = toy.drive()
    assert st == segments.FAILED and "epoch 2 exited with code 1" in reason and "**STATUS: failed**" in h
    toy.train_rc = {}
    assert toy.drive()[0][0] == segments.FINISHED  # a rerun after a failure resumes at the failed segment
    toy = Toy(tmp_path / "c", lf={1: 0.5}, fid={1: 99.0}, train_rc={1: 3})
    (st, reason), _, h = toy.drive()
    assert st == segments.STOPPED and "non-finite" in reason
    toy = Toy(tmp_path / "d", lf={1: 0.5}, fid={1: 99.0}, throttle=0.2)
    (st, reason), _, h = toy.drive()
    assert st == segments.STOPPED and "thermal slowdown active in 20%" in reason and toy.calls == [("train", 1)]
