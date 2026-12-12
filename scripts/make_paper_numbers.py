"""Single source of numbers for the paper (S12 Part 1, decision 78). CPU only; no training, no test-set access.

  python scripts/make_paper_numbers.py [--out results]

Inputs (read only):
  * runs/ledger.jsonl - every number below comes from a ledger row; verify_chain must pass;
  * the stored sealed-test prediction .npz files named by the completed final_test_eval rows (SHA-256 checked against
    the ledger), used only for the bootstrap intervals, which are recomputed with scripts/s11_test_stats.py
    (2,000 resamples, seed from config/s11.yaml) and must reproduce docs/s11_test_arms.csv and
    docs/s11_test_contrasts.csv to 1e-9;
  * docs/gateB_checkpoints.csv - the committed Gate B freeze list (which experiment ids form each arm); every entry
    is matched to exactly one ledger run row and one completed test row with the same checkpoint SHA-256.
Outputs: <out>/paper_numbers.json and <out>/tables/*.csv. Every row carries its experiment ids and the ledger head
hash. No timestamps are written, so a re-run on the same ledger gives byte-identical files.
The script stops (non-zero exit) if verify_chain fails, if any expected ledger row is missing or duplicated, or if
any cross-check fails.
"""
import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from crcdiff import gate_b, ledger  # noqa: E402
from crcdiff.config import load_config  # noqa: E402

import s11_test_stats as st  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
FREEZE = ROOT / "docs" / "gateB_checkpoints.csv"
GENERATOR_ID = "s5_ddpm_128px_e100_seed0"
POOL_EVAL_ID = "s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0_eval_rounds01-10"
POOL_BENCH_ID = "s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0"
ROBUSTNESS_ID = "s11_exploratory_robustness"
PER_CLASS_ARMS = ("classical", "lambda0.5", "adddata_lam1", "real64")
PER_CLASS_CONTRASTS = (("adddata_lam1", "real64"), ("adddata_lam1", "classical"), ("real64", "classical"),
                       ("lambda0.5", "classical"))
CONFUSION_ARMS = ("classical", "adddata_lam1")
TOL = 1e-9
POST_HOC = "POST HOC (decision 74): observation, not a pre-registered result"
EXPLORATORY = "EXPLORATORY (validation data only; not used for claims of benefit)"


def fail(msg):
    raise SystemExit(f"make_paper_numbers: {msg}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ms(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else float("nan"))


def one(rows, what):
    if len(rows) != 1:
        fail(f"expected exactly one ledger row for {what}, found {len(rows)}")
    return rows[0]


# ----------------------------------------------------------------------------------------------- ledger access
class Ledger:
    def __init__(self, path):
        try:
            self.chain = ledger.verify_chain(path)
        except ledger.ChainError as e:
            fail(f"verify_chain FAILED: {e}")
        self.rows = ledger.read(path)
        self.head = self.chain["head_hash"]

    def by(self, kind, experiment_id, status=None):
        return [r for r in self.rows if r.get("kind", "run") == kind and r.get("experiment_id") == experiment_id
                and (status is None or r.get("status") == status)]


def frozen(L, freeze):
    """Per freeze entry: the single ledger run row and the single completed test row (checkpoint SHA-256 checked)."""
    out = []
    for f in freeze:
        run = one(L.by("run", f["experiment_id"]), f"run {f['experiment_id']}")
        test = one(L.by("final_test_eval", f["experiment_id"], "completed"), f"test {f['experiment_id']}")
        if test["checkpoint_sha256"] != f["sha256"]:
            fail(f"{f['experiment_id']}: tested checkpoint differs from the freeze list")
        if int(run["metrics"]["final"]["step"]) != int(f["final_step"]):
            fail(f"{f['experiment_id']}: final validation step differs from the freeze list")
        out.append({"f": f, "run": run, "test": test})
    return out


def arm_key(f):
    return f["arm"] if f["role"] == "starc9" else (st.CRC_NAMES[f["arm"]], f"{float(f['lambda_or_fraction']):g}")


def groups(entries, role):
    g = {}
    for e in entries:
        if e["f"]["role"] == role:
            g.setdefault(arm_key(e["f"]), []).append(e)
    for k, v in g.items():
        v.sort(key=lambda e: int(e["f"]["seed"]))
        if [int(e["f"]["seed"]) for e in v] != list(gate_b.SEEDS):
            fail(f"{k}: seeds {[e['f']['seed'] for e in v]} != {list(gate_b.SEEDS)}")
    return g


def ids(entries):
    return [e["f"]["experiment_id"] for e in entries]


# ----------------------------------------------------------------------------------------------- tables
def t_generator_pool(L):
    gen = one(L.by("generator", GENERATOR_ID), GENERATOR_ID)
    ev = one(L.by("evaluation", POOL_EVAL_ID), POOL_EVAL_ID)
    bench = one(L.by("benchmark", POOL_BENCH_ID), POOL_BENCH_ID)
    m = ev["metrics"]
    rows = []

    def add(section, quantity, value, cls="", n_a="", n_b="", reference="", eid=POOL_EVAL_ID):
        rows.append({"section": section, "quantity": quantity, "class": cls, "value": value, "n_synthetic": n_a,
                     "n_reference": n_b, "reference": reference, "experiment_ids": [eid]})

    c = gen["counts"]
    add("generator", "optimizer_steps", c["optimizer_steps"], eid=GENERATOR_ID)
    add("generator", "epochs", c["epochs"], eid=GENERATOR_ID)
    add("generator", "samples_seen", c["samples_seen"], eid=GENERATOR_ID)
    add("generator", "train_tiles", c["train"], eid=GENERATOR_ID)
    add("generator", "duration_min", gen["duration_s"] / 60, eid=GENERATOR_ID)
    add("generator", "peak_vram_gib", gen["metrics"]["peak_vram_gib"], eid=GENERATOR_ID)
    add("pool", "images", bench["metrics"]["images"], eid=POOL_BENCH_ID)
    add("pool", "sampling_min", bench["metrics"]["sampling_seconds"] / 60, eid=POOL_BENCH_ID)
    ps = ev["pool_settings"]
    for k in ("sampler", "steps", "guidance", "eta", "resolution"):
        add("pool", f"setting_{k}", ps[k])
    for name, v in sorted(m["fid_summary"].items()):
        ref = "real_train" if name.endswith("real_train") else "real_stanford_small"
        add("fid", name, v["fid"], n_a=v["n_a"], n_b=v["n_b"], reference=ref)
    lf = m["label_fidelity"]
    add("label_fidelity", "accuracy_overall", lf["accuracy"], n_a=lf["n"],
        reference=f"classifier {lf['classifier_experiment_id']}")
    for cls, v in lf["per_class_accuracy"].items():
        add("label_fidelity", "per_class_accuracy", v, cls=cls, n_a=lf["n"] // len(lf["per_class_accuracy"]),
            reference=f"classifier {lf['classifier_experiment_id']}")
    for cls, v in lf["predicted_share"].items():
        add("label_fidelity", "predicted_share", v, cls=cls, n_a=lf["n"],
            reference=f"classifier {lf['classifier_experiment_id']}")
    mem = m["memorisation"]
    for k in sorted(mem):
        if k not in ("feature_space",) and not k.startswith("n_"):
            add("memorisation", k, mem[k], n_a=mem["n_synthetic"], n_b=mem["n_train"], reference=mem["feature_space"])
    return rows, lf


def t_generator_selection(L):
    """Generator checkpoints (S5, every 10 epochs, 1,000 samples) and the S6 sampler/guidance sweep (1,000 samples)."""
    rows = []
    for r in L.rows:
        e = r.get("experiment_id", "")
        if r.get("kind") != "evaluation" or r.get("status") != "Fully executed":
            continue
        if e.startswith(f"s5_eval_{GENERATOR_ID}_e"):
            stage, label = "S5 checkpoint (DDIM 25, w 1)", f"epoch {int(r['epoch'])}"
        elif e.startswith(f"s6_sweep_{GENERATOR_ID}_"):
            stage, label = "S6 sweep (final checkpoint)", e.rsplit("_", 2)[-2] + " " + e.rsplit("_", 1)[-1]
        else:
            continue
        m = r["metrics"]
        rows.append({"stage": stage, "setting": label, "sampler_steps": m["sampling"]["steps"],
                     "guidance": m["sampling"]["guidance"], "n_synthetic": m["fid"]["synthetic_vs_real_train"]["n_a"],
                     "fid_vs_real_train": m["fid"]["synthetic_vs_real_train"]["fid"],
                     "fid_vs_real_stanford_small": m["fid"]["synthetic_vs_real_stanford_small"]["fid"],
                     "fid_real_reference_same_n": m["fid"]["reference_real_stanford_small_same_n_vs_real_train"]["fid"],
                     "label_fidelity": m["label_fidelity"]["accuracy"], "experiment_ids": [e]})
    if len(rows) != 18:
        fail(f"generator selection: expected 10 S5 + 8 S6 evaluation rows, found {len(rows)}")
    return rows


VAL_METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "auroc_macro_ovr", "ece", "nll")


def t_validation(g, role):
    rows = []
    for k, es in g.items():
        fin = [e["run"]["metrics"]["final"] for e in es]
        rec = {"arm": k if role == "starc9" else k[0], "fraction": "" if role == "starc9" else k[1],
               "lr": es[0]["f"]["lr"], "checkpoint": "final step", "step": int(fin[0]["step"]),
               "n_val": es[0]["run"]["counts"]["val"], "n_seeds": len(es)}
        for s, x in zip(gate_b.SEEDS, fin):
            rec[f"macro_f1_seed{s}"] = x["macro_f1"]
        for met in VAL_METRICS:
            rec[f"{met}_mean"], rec[f"{met}_sd"] = ms([x[met] for x in fin])
        rec["experiment_ids"] = ids(es)
        rows.append(rec)
    return rows


def t_test(arm_rows, g, role):
    out = []
    for a in arm_rows:
        k = a["arm"] if role == "starc9" else (a["arm"], a["fraction"])
        es = g[k]
        if [round(v, 15) for v in a["macro_f1_per_seed"]] != [round(e["test"]["metrics"]["macro_f1"], 15) for e in es]:
            fail(f"{k}: bootstrap module and ledger disagree on per-seed macro-F1")
        rec = {"arm": a["arm"], "fraction": a["fraction"], "n_seeds": a["n_seeds"]}
        for s, v in zip(gate_b.SEEDS, a["macro_f1_per_seed"]):
            rec[f"macro_f1_seed{s}"] = v
        for met in VAL_METRICS:
            rec[f"{met}_mean"], rec[f"{met}_sd"] = a[f"{met}_mean"], a[f"{met}_sd"]
        rec["macro_f1_ci95_lo"], rec["macro_f1_ci95_hi"] = a["macro_f1_ci95"]
        rec["ci_label"] = st.LABEL[role]
        rec["n_test"] = es[0]["test"]["metrics"]["n"]
        rec["experiment_ids"] = ids(es)
        out.append(rec)
    return out


def t_contrasts(con_rows, g, role):
    out = []
    for c in con_rows:
        x, r = c["contrast"].split(" - ")
        kx, kr = (x, r) if role == "starc9" else ((x, c["fraction"]), (r, c["fraction"]))
        rec = {"contrast": c["contrast"], "fraction": c["fraction"], "kind": c["kind"]}
        for s, v in zip(gate_b.SEEDS, c["per_seed_points"]):
            rec[f"points_seed{s}"] = v
        rec.update({"mean_points": c["mean_points"], "sd_points": c["sd_points"],
                    "ci95_lo_points": c["ci95_points"][0], "ci95_hi_points": c["ci95_points"][1],
                    "ci_label": c["ci_label"], "n_boot": c["n_boot"],
                    "decision65_rule_met": c.get("decision65_rule_met", ""),
                    "experiment_ids": ids(g[kx]) + ids(g[kr])})
        out.append(rec)
    return out


def f1_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def t_per_class(g):
    rows, diffs, check = [], [], 0.0
    pc = {}
    classes = None
    for arm in PER_CLASS_ARMS:
        per_seed = []
        for e in g[arm]:
            cmd = e["test"]["metrics"]["confusion_matrix"]
            if cmd["rows"] != "true" or cmd["columns"] != "predicted":
                fail(f"{e['f']['experiment_id']}: unexpected confusion-matrix orientation")
            classes = classes or cmd["classes"]
            if cmd["classes"] != classes:
                fail("class order differs between confusion matrices")
            f1 = f1_from_cm(cmd["matrix"])
            led = e["test"]["metrics"]["per_class_f1"]
            check = max(check, max(abs(f1[i] - led[c]) for i, c in enumerate(classes)))
            check = max(check, abs(f1.mean() - e["test"]["metrics"]["macro_f1"]))
            per_seed.append(f1)
        pc[arm] = np.array(per_seed)
        for i, c in enumerate(classes):
            v = [float(x) for x in pc[arm][:, i]]
            mu, sd = ms(v)
            rows.append({"arm": arm, "class": c, **{f"f1_seed{s}": x for s, x in zip(gate_b.SEEDS, v)},
                         "f1_mean": mu, "f1_seed_sd": sd, "analysis": POST_HOC, "experiment_ids": ids(g[arm])})
    if check > TOL:
        fail(f"per-class F1 from confusion matrices differs from the ledger by {check:.3e}")
    for x, r in PER_CLASS_CONTRASTS:
        for i, c in enumerate(classes):
            v = [float(100 * (a - b)) for a, b in zip(pc[x][:, i], pc[r][:, i])]
            mu, sd = ms(v)
            diffs.append({"contrast": f"{x} - {r}", "class": c,
                          **{f"points_seed{s}": d for s, d in zip(gate_b.SEEDS, v)},
                          "mean_points": mu, "seed_sd_points": sd, "analysis": POST_HOC,
                          "experiment_ids": ids(g[x]) + ids(g[r])})
    return rows, diffs, check, classes


def t_confusion(g, classes):
    rows = []
    for arm in CONFUSION_ARMS:
        cm = sum(np.asarray(e["test"]["metrics"]["confusion_matrix"]["matrix"], dtype=np.int64) for e in g[arm])
        for i, c in enumerate(classes):
            rows.append({"arm": arm, "true_class": c, **{p: int(cm[i, j]) for j, p in enumerate(classes)},
                         "row_total": int(cm[i].sum()), "aggregation": "sum over 3 seeds", "experiment_ids": ids(g[arm])})
    return rows


def t_robustness(L, g):
    r = one(L.by("evaluation", ROBUSTNESS_ID, "completed"), ROBUSTNESS_ID)
    m = r["metrics"]
    if m["label"] != EXPLORATORY:
        fail("robustness row is not labelled exploratory")
    out = []
    for x in m["rows"]:
        out.append({"arm": x["arm"], "perturbation": x["perturbation"], "macro_f1_clean_mean": x["macro_f1_clean_mean"],
                    "macro_f1_perturbed_mean": x["macro_f1_pert_mean"],
                    **{f"macro_f1_drop_points_seed{s}": v for s, v in zip(gate_b.SEEDS, x["macro_f1_drop_points_per_seed"])},
                    "macro_f1_drop_points_mean": x["macro_f1_drop_points_mean"],
                    "macro_f1_drop_points_seed_sd": x["macro_f1_drop_points_seed_sd"],
                    "macro_f1_drop_ci95_lo": x["macro_f1_drop_points_ci95"][0],
                    "macro_f1_drop_ci95_hi": x["macro_f1_drop_points_ci95"][1],
                    "accuracy_drop_points_mean": x["accuracy_drop_points_mean"],
                    "accuracy_drop_points_seed_sd": x["accuracy_drop_points_seed_sd"],
                    "ci_label": m["ci"], "analysis": EXPLORATORY,
                    "experiment_ids": [ROBUSTNESS_ID] + ids(g[x["arm"]])})
    return out


def t_compute(L, g_s, g_c):
    rows = []

    def gpu(es):
        mems = [(e["run"].get("execution") or {}).get("peak_gpu_mem_gb") for e in es]
        if all(mems):
            return max(x["allocated_gb"] for x in mems), max(x["reserved_gb"] for x in mems), ""
        return "", "", "not recorded in the ledger for these runs"

    def samples(e):
        c = e["run"]["counts"]
        syn = c.get("synthetic_samples_seen")
        if syn is None:
            if e["f"]["role"] == "starc9" and float(e["f"]["lambda_or_fraction"]) > 0:
                fail(f"{e['f']['experiment_id']}: synthetic samples not recorded for a synthetic arm")
            syn = 0
        real = c.get("real_samples_seen", c["samples_seen"] - syn)
        if real + syn != c["samples_seen"]:
            fail(f"{e['f']['experiment_id']}: real + synthetic != samples_seen")
        return real, syn

    for stage, g in (("RQ1 STARC-9 training", g_s), ("RQ2 CRC fine-tuning (pretraining counted in RQ1 rows)", g_c)):
        for k, es in g.items():
            steps = {e["run"]["counts"]["optimizer_steps"] for e in es}
            bs = {e["run"]["counts"]["batch_size"] for e in es}
            if len(steps) != 1 or len(bs) != 1:
                fail(f"{k}: step count or batch size differs between seeds")
            rs = [samples(e) for e in es]
            mins = [e["run"]["duration_s"] / 60 for e in es]
            alloc, res, note = gpu(es)
            rows.append({"stage": stage, "arm": k if isinstance(k, str) else k[0],
                         "fraction": "" if isinstance(k, str) else k[1], "n_runs": len(es),
                         "optimizer_steps": steps.pop(), "batch_size": bs.pop(),
                         "real_samples_seen_mean": statistics.mean(r for r, _ in rs),
                         "synthetic_samples_seen_mean": statistics.mean(s for _, s in rs),
                         "minutes_per_run_median": statistics.median(mins), "minutes_per_run_min": min(mins),
                         "minutes_per_run_max": max(mins), "peak_gpu_allocated_gb": alloc,
                         "peak_gpu_reserved_gb": res, "note": note, "experiment_ids": ids(es)})
    gen = one(L.by("generator", GENERATOR_ID), GENERATOR_ID)
    bench = one(L.by("benchmark", POOL_BENCH_ID), POOL_BENCH_ID)
    rows.append({"stage": "generator training", "arm": "conditional DDPM", "fraction": "", "n_runs": 1,
                 "optimizer_steps": gen["counts"]["optimizer_steps"], "batch_size": gen["counts"]["batch_size"],
                 "real_samples_seen_mean": gen["counts"]["samples_seen"], "synthetic_samples_seen_mean": 0,
                 "minutes_per_run_median": gen["duration_s"] / 60, "minutes_per_run_min": gen["duration_s"] / 60,
                 "minutes_per_run_max": gen["duration_s"] / 60, "peak_gpu_allocated_gb": "",
                 "peak_gpu_reserved_gb": "", "note": f"peak VRAM {gen['metrics']['peak_vram_gib']} GiB (torch peak, GiB)",
                 "experiment_ids": [GENERATOR_ID]})
    rows.append({"stage": "synthetic pool sampling", "arm": "DDIM 25, guidance 3", "fraction": "", "n_runs": 1,
                 "optimizer_steps": "", "batch_size": "", "real_samples_seen_mean": "",
                 "synthetic_samples_seen_mean": bench["metrics"]["images"],
                 "minutes_per_run_median": bench["metrics"]["sampling_seconds"] / 60,
                 "minutes_per_run_min": bench["metrics"]["sampling_seconds"] / 60,
                 "minutes_per_run_max": bench["metrics"]["sampling_seconds"] / 60, "peak_gpu_allocated_gb": "",
                 "peak_gpu_reserved_gb": "", "note": "images generated (not seen in training)",
                 "experiment_ids": [POOL_BENCH_ID]})
    return rows


# ----------------------------------------------------------------------------------------------- S11 check
def check_s11(results):
    """Recomputed bootstrap results must equal the committed S11 CSVs to 1e-9 (same code path as st.main)."""
    flat = lambda d: {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()}  # noqa: E731
    worst = 0.0
    for name, idx in (("s11_test_arms.csv", 0), ("s11_test_contrasts.csv", 1)):
        new = [flat(r) for role in results for r in results[role][idx]]
        with open(ROOT / "docs" / name, encoding="utf-8", newline="") as fh:
            old = list(csv.DictReader(fh))
        if len(old) != len(new):
            fail(f"{name}: {len(old)} committed rows vs {len(new)} recomputed")
        for o, n in zip(old, new):
            for k, v in n.items():
                ov = o.get(k, "")
                if isinstance(v, bool) or isinstance(v, str) and not v.startswith("["):
                    if str(v) != ov:
                        fail(f"{name}: {k} '{ov}' != '{v}'")
                    continue
                a = np.atleast_1d(np.asarray(json.loads(v) if isinstance(v, str) else v, dtype=np.float64))
                b = np.atleast_1d(np.asarray(json.loads(ov) if ov.startswith("[") else float(ov), dtype=np.float64))
                if a.shape != b.shape:
                    fail(f"{name}: {k} shape differs")
                d = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
                if not np.array_equal(np.isnan(a), np.isnan(b)) or d > TOL:
                    fail(f"{name}: {k} differs by {d:.3e}")
                worst = max(worst, d)
    return worst


# ----------------------------------------------------------------------------------------------- writing
def cell(v):
    if isinstance(v, list):
        return ";".join(map(str, v))
    if isinstance(v, float):
        return repr(v)
    return str(v)


def csv_bytes(rows, head):
    cols = list(dict.fromkeys(k for r in rows for k in r)) + ["ledger_head"]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([cell(r.get(c, "")) if c != "ledger_head" else head for c in cols])
    return buf.getvalue().encode("utf-8")


WALLCLOCK_NOTE = ("Minutes are ledger wall-clock (duration_s) and include laptop sleep (decision 59); "
                  "the median per arm is reported, the mean is not (decision 81).")


TABLES = {  # file stem -> description (written into paper_numbers.json)
    "t1_generator_pool_quality": "Generator training and the 90,000-image pool: FID, label fidelity per class, memorisation",
    "t1b_generator_selection": "Generator checkpoint curve (S5) and sampler/guidance sweep (S6), 1,000 samples each",
    "t2_rq1_validation": "RQ1 validation (Stanford-small, final-step checkpoints), all arms, mean +/- SD and per seed",
    "t3_rq1_test_tcga20k": "RQ1 sealed test on TCGA-20K, all arms (tile-level intervals, optimistic)",
    "t3b_rq1_test_contrasts": "RQ1 sealed-test paired contrasts on TCGA-20K (macro-F1 points)",
    "t4_rq2_validation": "RQ2 validation on the CRC validation split, final-step checkpoints at the selected lrs",
    "t4b_rq2_test_crc": "RQ2 sealed test on the CRC test split (source-image cluster bootstrap)",
    "t4c_rq2_test_contrasts": "RQ2 sealed-test paired contrasts (macro-F1 points)",
    "t5_per_class_f1_tcga20k": "Per-class F1 on TCGA-20K from the stored confusion matrices (post hoc)",
    "t5b_per_class_f1_diff_tcga20k": "Per-class F1 differences on TCGA-20K (points, post hoc)",
    "t5c_confusion_tcga20k_seedsum": "Confusion matrices on TCGA-20K summed over 3 seeds (rows true, columns predicted)",
    "t6_robustness_exploratory": "Robustness drops on validation tiles (exploratory)",
    "t7_compute_budget": ("Compute and data budget per arm (steps, samples seen, minutes per run as the median of the arm "
                          "with min and max, peak GPU memory). " + WALLCLOCK_NOTE),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.out)

    L = Ledger(LEDGER)
    freeze = gate_b.read_csv(FREEZE)
    if len(freeze) != 72:
        fail(f"freeze list has {len(freeze)} entries, expected 72")
    entries = frozen(L, freeze)
    g_s, g_c = groups(entries, "starc9"), groups(entries, "crc")

    s11 = load_config([ROOT / "config" / "s11.yaml"])["s11"]
    results = {role: st.analyse(role, freeze, s11) for role in ("starc9", "crc")}
    s11_diff = check_s11(results)

    t1, lf = t_generator_pool(L)
    pc, pcd, pc_check, classes = t_per_class(g_s)
    tables = {
        "t1_generator_pool_quality": t1,
        "t1b_generator_selection": t_generator_selection(L),
        "t2_rq1_validation": t_validation(g_s, "starc9"),
        "t3_rq1_test_tcga20k": t_test(results["starc9"][0], g_s, "starc9"),
        "t3b_rq1_test_contrasts": t_contrasts(results["starc9"][1], g_s, "starc9"),
        "t4_rq2_validation": t_validation(g_c, "crc"),
        "t4b_rq2_test_crc": t_test(results["crc"][0], g_c, "crc"),
        "t4c_rq2_test_contrasts": t_contrasts(results["crc"][1], g_c, "crc"),
        "t5_per_class_f1_tcga20k": pc,
        "t5b_per_class_f1_diff_tcga20k": pcd,
        "t5c_confusion_tcga20k_seedsum": t_confusion(g_s, classes),
        "t6_robustness_exploratory": t_robustness(L, g_s),
        "t7_compute_budget": t_compute(L, g_s, g_c),
    }
    for name, rows in tables.items():
        if not rows:
            fail(f"table {name} is empty")

    (out / "tables").mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in tables.items():
        b = csv_bytes(rows, L.head)
        (out / "tables" / f"{name}.csv").write_bytes(b)
        files[f"tables/{name}.csv"] = sha256_bytes(b)
    doc = {
        "generated_by": "scripts/make_paper_numbers.py",
        "ledger": {"path": "runs/ledger.jsonl", "verify_chain": "PASS", "rows": L.chain["rows"],
                   "legacy_rows": L.chain["legacy_rows"], "head_hash": L.head},
        "inputs": {"freeze_list": {"path": "docs/gateB_checkpoints.csv", "sha256": sha256_bytes(FREEZE.read_bytes()),
                                   "entries": len(freeze)},
                   "bootstrap": {"resamples": int(s11["stats"]["bootstrap_resamples"]),
                                 "seed": int(s11["stats"]["bootstrap_seed"]), "source": "config/s11.yaml"},
                   "test_predictions_sha256": {**results["starc9"][2]["predictions"], **results["crc"][2]["predictions"]}},
        "verification": {
            "s11_csv_max_abs_diff": s11_diff, "s11_csv_tolerance": TOL,
            "per_class_f1_cm_vs_ledger_max_abs_diff": pc_check,
            "tcga20k_ledger_vs_float16_macro_f1_max_abs_diff": results["starc9"][2]["max_abs_macro_f1_ledger_vs_float16"],
            "crc_ledger_vs_float16_macro_f1_max_abs_diff": results["crc"][2]["max_abs_macro_f1_ledger_vs_float16"]},
        "test_sets": {"tcga20k": {"n_tiles": results["starc9"][2]["n_tiles"], "interval": st.LABEL["starc9"]},
                      "crc_test": {"n_nuclei": results["crc"][2]["n_tiles"], "n_source_images": results["crc"][2]["n_clusters"],
                                   "interval": st.LABEL["crc"]}},
        "files_sha256": files,
        "tables": {name: {"description": TABLES[name], "rows": rows} for name, rows in tables.items()},
    }
    b = (json.dumps(doc, indent=1, ensure_ascii=True) + "\n").encode("utf-8")
    (out / "paper_numbers.json").write_bytes(b)
    print(f"verify_chain PASS rows={L.chain['rows']} head={L.head}")
    print(f"S11 CSV reproduction max |diff| {s11_diff:.2e}; per-class CM vs ledger {pc_check:.2e}")
    print(f"wrote {out / 'paper_numbers.json'} ({sha256_bytes(b)[:12]}) and {len(files)} tables")


if __name__ == "__main__":
    main()
