"""Gate B statistics (S11 Part 2c / 3, decisions 57, 65, 66): CPU only, on the stored test predictions. No p-values.

  python scripts/s11_test_stats.py

Inputs: the completed final_test_eval ledger rows of the 72 frozen checkpoints and their float16 prediction .npz files
(SHA-256 checked against the ledger). Outputs: docs/s11_test_tables.md, docs/s11_test_arms.csv,
docs/s11_test_contrasts.csv, docs/s11_test_summary.json (no images, no npz).
  * per arm: mean +/- SD over seeds of the ledger metrics (macro-F1, accuracy, balanced accuracy, macro AUROC, ECE,
    NLL);
  * per-seed paired differences (macro-F1 points) vs the classical baseline (STARC-9) / scratch (CRC) and vs the
    matching control (lambda x vs its equal-real-exposure control, added-data vs real64; C vs B per fraction);
  * 95 % percentile intervals of the seed-averaged macro-F1 difference from 2,000 bootstrap resamples, the SAME
    resampled indices for every arm: TCGA-20K tile-level ("tile-level, ignores patient clustering (no patient IDs)");
    CRC test cluster bootstrap over its source images ("source-image cluster bootstrap (20 images; patient identity
    unknown)").
Point estimates are the ledger metrics (float32 logits); bootstrap replicates use the argmax of the stored float16
probabilities (the full-data macro-F1 recomputed from them is reported next to the ledger value as a check).
The pre-registered rule of decision 65 (mean >= 1.0 point and all three seeds positive) is evaluated mechanically for
the primary contrasts only; the driver and this script interpret nothing else.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from crcdiff import gate_b, ledger  # noqa: E402
from crcdiff.config import load_config  # noqa: E402
from crcdiff.manifest import sha256_file  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "auroc_macro_ovr", "ece", "nll")
LABEL = {"starc9": "tile-level, ignores patient clustering (no patient IDs)",
         "crc": "source-image cluster bootstrap (20 images; patient identity unknown)"}
STARC9_ARMS = ["none", "classical", "lambda0.5", "lambda1", "lambda3", "lambda5", "control_realexp480k",
               "control_realexp360k", "control_realexp180k", "control_realexp120k", "adddata_lam1", "real64"]
STARC9_CONTRASTS = ([(a, "classical", "vs baseline") for a in STARC9_ARMS if a != "classical"]
                    + [(f"lambda{lam:g}", f"control_{k}", "vs matching control") for k, lam in gate_b.REALEXP.items()]
                    + [("adddata_lam1", "real64", "vs matching control (primary, decision 65a)")])
CRC_NAMES = {"scratch": "scratch", "starc9_real": "B", "starc9_real_synth_lam0.5": "C", "imagenet_reference": "A (ImageNet, external)"}


def macro_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(1) + cm.sum(0)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def load_role(role, freeze):
    """{(arm key, seed): {"row", "pred"}} plus the shared labels / keys / groups of one role."""
    done = {r["experiment_id"]: r for r in ledger.read(LEDGER, kind="final_test_eval") if r["status"] == "completed"}
    out, y, keys, groups = {}, None, None, None
    for f in (r for r in freeze if r["role"] == role):
        row = done.get(f["experiment_id"])
        if row is None:
            raise SystemExit(f"{f['experiment_id']}: no completed test evaluation")
        if row["checkpoint_sha256"] != f["sha256"]:
            raise SystemExit(f"{f['experiment_id']}: evaluated checkpoint differs from the freeze list")
        path = ROOT / row["predictions_path"]
        if sha256_file(path) != row["predictions_sha256"]:
            raise SystemExit(f"{path}: prediction file hash differs from the ledger")
        with np.load(path, allow_pickle=False) as z:
            prob, yy, kk = z["prob"], z["y"].astype(np.int64), z["keys"]
            gg = z["groups"] if "groups" in z.files else None
        if y is None:
            y, keys, groups = yy, kk, gg
        elif not (np.array_equal(y, yy) and np.array_equal(keys, kk)):
            raise SystemExit(f"{f['experiment_id']}: tile order / labels differ between arms")
        arm = f["arm"] if role == "starc9" else (f["arm"], float(f["lambda_or_fraction"]))
        out[(arm, int(f["seed"]))] = {"row": row, "pred": prob.astype(np.float32).argmax(1)}
    return out, y, keys, groups


def bootstrap(models, y, k, n_boot, seed, groups=None):
    """F[model] = array of macro-F1 over the same n_boot resamples (tile-level or cluster-level)."""
    rng = np.random.default_rng(seed)
    names = list(models)
    F = {m: np.empty(n_boot) for m in names}
    if groups is not None:
        ug = np.unique(groups)
        members = [np.flatnonzero(groups == g) for g in ug]
    for b in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        yb = y[idx]
        for m in names:
            F[m][b] = macro_f1(yb, models[m]["pred"][idx], k)
    return F


def ms(v):
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else float("nan"))


def analyse(role, freeze, s11):
    models, y, keys, groups = load_role(role, freeze)
    k = int(y.max()) + 1
    nb, bs = int(s11["stats"]["bootstrap_resamples"]), int(s11["stats"]["bootstrap_seed"])
    F = bootstrap(models, y, k, nb, bs, groups if role == "crc" else None)
    if role == "starc9":
        arms = sorted({a for a, _ in models}, key=STARC9_ARMS.index)
    else:
        arms = sorted({a for a, _ in models}, key=lambda a: (a[1], list(CRC_NAMES).index(a[0])))
    seeds = sorted({s for _, s in models})
    check = max(abs(macro_f1(y, models[m]["pred"], k) - models[m]["row"]["metrics"]["macro_f1"]) for m in models)
    arm_rows = []
    for a in arms:
        rec = {"role": role, "arm": a if role == "starc9" else CRC_NAMES[a[0]],
               "fraction": "" if role == "starc9" else f"{a[1]:g}", "n_seeds": len(seeds)}
        for met in METRICS:
            mu, sd = ms([models[(a, s)]["row"]["metrics"][met] for s in seeds])
            rec[f"{met}_mean"], rec[f"{met}_sd"] = mu, sd
        rec["macro_f1_per_seed"] = [models[(a, s)]["row"]["metrics"]["macro_f1"] for s in seeds]
        boot = np.mean([F[(a, s)] for s in seeds], axis=0)
        rec["macro_f1_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        arm_rows.append(rec)
    if role == "starc9":
        pairs = [(x, r, why) for x, r, why in STARC9_CONTRASTS]
    else:
        pairs = []
        for f in gate_b.FRACTIONS:
            pairs += [(("starc9_real_synth_lam0.5", f), ("starc9_real", f), "C vs B (primary, decision 65b)"),
                      (("starc9_real", f), ("scratch", f), "B vs scratch"),
                      (("starc9_real_synth_lam0.5", f), ("scratch", f), "C vs scratch"),
                      (("imagenet_reference", f), ("scratch", f), "A (external reference) vs scratch")]
    con_rows = []
    for x, r, why in pairs:
        per = [100 * (models[(x, s)]["row"]["metrics"]["macro_f1"] - models[(r, s)]["row"]["metrics"]["macro_f1"])
               for s in seeds]
        d = 100 * (np.mean([F[(x, s)] for s in seeds], axis=0) - np.mean([F[(r, s)] for s in seeds], axis=0))
        name = (lambda a: a) if role == "starc9" else (lambda a: CRC_NAMES[a[0]])
        rec = {"role": role, "contrast": f"{name(x)} - {name(r)}", "kind": why,
               "fraction": "" if role == "starc9" else f"{x[1]:g}",
               "per_seed_points": per, "mean_points": statistics.mean(per),
               "sd_points": statistics.stdev(per) if len(per) > 1 else float("nan"),
               "ci95_points": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "ci_label": LABEL[role],
               "n_boot": nb}
        if "primary" in why:
            rec["decision65_rule_met"] = bool(rec["mean_points"] >= 1.0 and all(v > 0 for v in per))
        con_rows.append(rec)
    info = {"n_tiles": int(len(y)), "n_classes": k, "n_models": len(models), "seeds": seeds,
            "n_clusters": int(len(np.unique(groups))) if (role == "crc" and groups is not None) else None,
            "max_abs_macro_f1_ledger_vs_float16": check,
            "predictions": {models[m]["row"]["experiment_id"]: models[m]["row"]["predictions_sha256"] for m in models}}
    return arm_rows, con_rows, info


def f4(v):
    return "-" if v is None or (isinstance(v, float) and v != v) else f"{v:.4f}"


def markdown(results):
    out = ["# S11 Gate B sealed test results (generated by scripts/s11_test_stats.py)", "",
           "Each checkpoint evaluated once (docs/gateB_checkpoints.csv). Point estimates: ledger metrics, mean +/- SD "
           "over 3 seeds. Intervals: 95 % percentile bootstrap of the seed-averaged macro-F1 (2,000 resamples, same "
           "indices for every arm). No p-values.", ""]
    for role, title in (("starc9", "STARC-9 checkpoints on TCGA-20K"), ("crc", "RQ2 checkpoints on the CRC test split")):
        arms, cons, info = results[role]
        out += [f"## {title}", "", f"n = {info['n_tiles']} tiles, {info['n_classes']} classes"
                + (f", {info['n_clusters']} source images" if info["n_clusters"] else "")
                + f"; interval type: {LABEL[role]}. Ledger vs float16 macro-F1 max |diff| "
                  f"{info['max_abs_macro_f1_ledger_vs_float16']:.2e}.", "",
                "|arm|frac|macro-F1|95% CI|acc|bal. acc|AUROC|ECE|NLL|", "|---|---|---|---|---|---|---|---|---|"]
        for a in arms:
            out.append(f"|{a['arm']}|{a['fraction']}|{a['macro_f1_mean']:.4f}+/-{a['macro_f1_sd']:.4f}|"
                       f"{a['macro_f1_ci95'][0]:.4f}-{a['macro_f1_ci95'][1]:.4f}|{a['accuracy_mean']:.4f}|"
                       f"{a['balanced_accuracy_mean']:.4f}|{a['auroc_macro_ovr_mean']:.4f}|{a['ece_mean']:.4f}|"
                       f"{a['nll_mean']:.4f}|")
        out += ["", "|contrast|frac|kind|per seed (points)|mean|95% CI (points)|rule 65|",
                "|---|---|---|---|---|---|---|"]
        for c in cons:
            rule = "" if "decision65_rule_met" not in c else ("met" if c["decision65_rule_met"] else "not met")
            out.append(f"|{c['contrast']}|{c['fraction']}|{c['kind']}|{' / '.join(f'{v:+.2f}' for v in c['per_seed_points'])}|"
                       f"{c['mean_points']:+.2f}|{c['ci95_points'][0]:+.2f} to {c['ci95_points'][1]:+.2f}|{rule}|")
        out.append("")
    return "\n".join(out)


def handoff_md(results):
    out = ["**Sealed tests (macro-F1, mean over 3 seeds; full tables docs/s11_test_tables.md)**", ""]
    arms, cons, _ = results["starc9"]
    out.append("TCGA-20K: " + ", ".join(f"{a['arm']} {a['macro_f1_mean']:.4f}" for a in arms) + ".")
    out += ["", "|contrast|frac|per seed|mean|95% CI|rule 65|", "|---|---|---|---|---|---|"]
    for role in ("starc9", "crc"):
        for c in results[role][1]:
            if "primary" in c["kind"] or (c["contrast"].endswith("- classical")
                                          and c["contrast"].split(" ")[0] in ("adddata_lam1", "real64", "lambda0.5")):
                rule = "" if "decision65_rule_met" not in c else ("met" if c["decision65_rule_met"] else "not met")
                out.append(f"|{c['contrast']}|{c['fraction'] or 'TCGA'}|{'/'.join(f'{v:+.2f}' for v in c['per_seed_points'])}|"
                           f"{c['mean_points']:+.2f}|{c['ci95_points'][0]:+.2f}..{c['ci95_points'][1]:+.2f}|{rule}|")
    arms = results["crc"][0]
    out += ["", "CRC test: " + "; ".join(f"{a['arm']} f{a['fraction']} {a['macro_f1_mean']:.4f}" for a in arms) + ".",
            f"Intervals: TCGA {LABEL['starc9']}; CRC {LABEL['crc']}."]
    return "\n".join(out)


def main():
    s11 = load_config([ROOT / "config" / "s11.yaml"])["s11"]
    freeze = gate_b.read_csv(ROOT / "docs" / "gateB_checkpoints.csv")
    results = {role: analyse(role, freeze, s11) for role in ("starc9", "crc")}
    (ROOT / "docs" / "s11_test_tables.md").write_text(markdown(results) + "\n", encoding="utf-8")
    flat = lambda d: {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()}  # noqa: E731
    for name, idx in (("s11_test_arms.csv", 0), ("s11_test_contrasts.csv", 1)):
        rows = [flat(r) for role in results for r in results[role][idx]]
        with open(ROOT / "docs" / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    summary = {"results": {r: {"arms": v[0], "contrasts": v[1], "info": v[2]} for r, v in results.items()},
               "handoff_md": handoff_md(results)}
    (ROOT / "docs" / "s11_test_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(handoff_md(results), flush=True)


if __name__ == "__main__":
    main()
