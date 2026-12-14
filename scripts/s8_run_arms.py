"""S8 queue driver (decision 38): RQ1 arms x seeds, seed-major, one GPU job at a time, resumable. Validation only.

  python scripts/s8_run_arms.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml

Each run is its own process (scripts/s8_train_arm.py) logging to logs/s8_<experiment>.log; finished runs are skipped
(ledger), an interrupted run resumes from its verified checkpoint. After every run logs/s8_arms.md is rewritten; on
finish or stop docs/handoff_S8.md is overwritten. Tripwires (catastrophe checks, not results): first run (lambda 1,
seed 0) longer than 90 min or final validation macro-F1 < 0.70; any non-finite value; GPU above 86 C for > 10% of a
run's samples or thermal slowdown in > 10% of them. The driver never selects a lambda and never reads the test set.
"""
import argparse
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from crcdiff import ledger  # noqa: E402
from crcdiff.train import completed_run  # noqa: E402
from s8_train_arm import arm_config, experiment_id  # noqa: E402

ARMS = ["none", "classical", "lam0.5", "lam1", "lam3", "lam5"]
FIRST = (0, "lam1")
LEDGER = ROOT / "runs" / "ledger.jsonl"
S3_NONE_SEED0 = "s3_vit_b16_128px_none_lr0.0001_seed0"


def finite(v) -> bool:
    if isinstance(v, dict):
        return all(finite(x) for x in v.values())
    if isinstance(v, list):
        return all(finite(x) for x in v)
    return not isinstance(v, float) or math.isfinite(v)


def s3_row(eid):
    rows = [r for r in ledger.read(LEDGER, kind="run") if r["experiment_id"] == eid and r["status"] == "Fully executed"]
    return rows[-1] if rows else None


def reused_ok(eid) -> bool:
    """The S3 run has a final-step checkpoint registered by scripts/s8_reuse_baseline.py (Part 1)."""
    return any(a["refers_to_experiment_id"] == eid and a.get("final_checkpoint_sha256")
               for a in ledger.read(LEDGER, kind="annotation"))


def summary(row: dict, reused: bool) -> dict:
    f, tel = row["metrics"]["final"], row.get("telemetry") or {}
    max_c = tel.get("max_temp_c") or (tel.get("temp_c") or {}).get("max")
    return {"eid": row["experiment_id"], "minutes": row["duration_s"] / 60, "f1": f["macro_f1"], "acc": f["accuracy"],
            "ece": f["ece"], "bacc": f["balanced_accuracy"], "auroc": f["auroc_macro_ovr"], "max_c": max_c,
            "hot_frac": tel.get("hot_frac"), "thermal_frac": tel.get("thermal_slowdown_frac"),
            "best_step": row["metrics"]["best_step"], "best_f1": row["metrics"]["best"]["macro_f1"],
            "real_seen": row["counts"].get("real_samples_seen", row["counts"]["samples_seen"]),
            "syn_seen": row["counts"].get("synthetic_samples_seen", 0), "reused": reused, "row": row}


def thermal_flag(s) -> bool:
    return bool((s["hot_frac"] or 0) > 0.10 or (s["thermal_frac"] or 0) > 0.10)


def fmt(v, p=3):
    return "-" if v is None else f"{v:.{p}f}"


def write_log(queue, results, cfg_tw):
    lines = ["# S8 RQ1 arms (validation = Stanford-small; final-step metrics; TCGA-20K sealed)", "",
             "|arm|seed|minutes|val macro-F1|accuracy|ECE|max GPU C|thermal flag|best step (F1)|", "|---|---|---|---|---|---|---|---|---|"]
    for seed, arm in queue:
        s = results.get((seed, arm))
        if s is None:
            lines.append(f"|{arm}|{seed}|pending||||||")
            continue
        tag = " (S3, reused)" if s["reused"] else ""
        lines.append(f"|{arm}{tag}|{seed}|{s['minutes']:.1f}|{s['f1']:.4f}|{s['acc']:.4f}|{s['ece']:.4f}|{fmt(s['max_c'], 0)}|"
                     f"{'yes' if thermal_flag(s) else 'no'}|{s['best_step']} ({s['best_f1']:.4f})|")
    (ROOT / "logs" / "s8_arms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ms(vals, p=4):
    if not vals:
        return "-"
    return f"{statistics.mean(vals):.{p}f} +/- {statistics.stdev(vals):.{p}f}" if len(vals) > 1 else f"{vals[0]:.{p}f} (n=1)"


def write_handoff(status, queue, results, started, resume_cmd, notes):
    chain = ledger.verify_chain(LEDGER)
    seeds = sorted({s for s, _ in queue})
    out = [f"# Handoff S8 (written by scripts/s8_run_arms.py)", "", f"**STATUS: {status}**", ""]
    out += [*notes, ""] if notes else []
    out += ["Validation only (Stanford-small); final-step metrics; TCGA-20K sealed (0 test reads). Full run table: "
            "`logs/s8_arms.md`.", "", "|arm|seed|min|F1|acc|ECE|max C|thermal|", "|---|---|---|---|---|---|---|---|"]
    for seed, arm in queue:
        s = results.get((seed, arm))
        if s:
            out.append(f"|{arm}{'*' if s['reused'] else ''}|{seed}|{s['minutes']:.0f}|{s['f1']:.4f}|{s['acc']:.4f}|"
                       f"{s['ece']:.4f}|{fmt(s['max_c'], 0)}|{'yes' if thermal_flag(s) else 'no'}|")
    out += ["", "\\* reused from S3 (best step = final step).", "",
            "|arm|F1 mean +/- SD|acc|ECE|F1 per seed|dF1 vs classical per seed|real seen|",
            "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        per = {sd: results[(sd, arm)] for sd in seeds if (sd, arm) in results}
        if not per:
            continue
        d = [f"{per[sd]['f1'] - results[(sd, 'classical')]['f1']:+.4f}" if (sd, "classical") in results else "-"
             for sd in per] if arm != "classical" else ["0"]
        out.append(f"|{arm}|{ms([p['f1'] for p in per.values()])}|{ms([p['acc'] for p in per.values()])}|"
                   f"{ms([p['ece'] for p in per.values()])}|{' / '.join(f'{p['f1']:.4f}' for p in per.values())}|"
                   f"{' / '.join(d)}|{next(iter(per.values()))['real_seen']:,}|")
    new = [s for s in results.values() if not s["reused"]]
    out += ["", f"Total GPU time of S8 runs: {sum(s['minutes'] for s in new) / 60:.2f} h ({len(new)} runs); driver "
            f"started {started}. Ledger: verify_chain PASS, {chain['rows']} rows, head `{chain['head_hash']}`.", "",
            f"Resume: `{resume_cmd}`", "", "**Open questions**",
            "1. Choice of lambda for RQ2 is made in review (decision 39), not by the driver.",
            "2. Gate B: sealed TCGA-20K test of every final.pt (decision 16); S3 classical seed 0 needs the test code to "
            "accept its annotation-registered final.pt (its run row predates final_checkpoint_sha256).",
            "3. Back up final.pt files, pool and ledger again (S7 review F4)."]
    (ROOT / "docs" / "handoff_S8.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=[])
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--accept-first-run", action="store_true",
                    help="continue although the first-run tripwire fired (only after the user decided so)")
    a = ap.parse_args()
    extra = [x for c in a.config for x in ("-c", c)] + [x for o in a.override for x in ("-o", o)]
    resume_cmd = ".venv/Scripts/python.exe scripts/s8_run_arms.py " + " ".join(extra)
    base = arm_config(a.config, a.override, "classical", 0)
    s8, tw = base["s8"], base["s8"]["tripwires"]
    queue = [(int(seed), arm) for seed in s8["seeds"] for arm in s8["order"][seed]]
    reuse = {(0, "classical"): s8["reuse"]["classical_seed0"]}
    queue = [(0, "classical")] * ((0, "classical") not in queue) + queue
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    results, notes = {}, []
    for key, eid in reuse.items():
        row = s3_row(eid)
        if row is None or not reused_ok(eid):
            raise SystemExit(f"{eid}: reused baseline lacks its registered final-step checkpoint (run s8_reuse_baseline.py)")
        results[key] = summary(row, True)
    s3n = s3_row(S3_NONE_SEED0)

    def stop(status, why):
        notes.append(f"Stopped: {why}")
        write_log(queue, results, tw)
        write_handoff(status, queue, results, started, resume_cmd, notes)
        print(f"STOPPED: {why}", flush=True)
        sys.exit(2)

    for seed, arm in queue:
        if (seed, arm) in reuse:
            continue
        cfg = arm_config(a.config, a.override, arm, seed)
        eid = experiment_id(cfg, arm, seed)
        row = completed_run(cfg, eid, ROOT)
        ran = row is None
        if ran:
            print(f"{time.strftime('%H:%M:%S')} start {eid}", flush=True)
            with open(ROOT / "logs" / f"s8_{eid}.log", "a", encoding="utf-8") as log:
                rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "s8_train_arm.py"), "--arm", arm, "--seed",
                                     str(seed), *extra], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            row = completed_run(cfg, eid, ROOT)
            if rc != 0 or row is None:
                stop("STOPPED (run failed)", f"{eid} exited with code {rc}; see logs/s8_{eid}.log")
        s = summary(row, False)
        results[(seed, arm)] = s
        print(f"{time.strftime('%H:%M:%S')} done {eid}: {s['minutes']:.1f} min, val F1 {s['f1']:.4f}", flush=True)
        write_log(queue, results, tw)
        if ran and not finite(row["metrics"]):
            stop("STOPPED (tripwire)", f"{eid}: non-finite metric values")
        if ran and thermal_flag(s):
            stop("STOPPED (tripwire)", f"{eid}: GPU > {tw['max_gpu_temp_c']} C in {s['hot_frac']} of samples or thermal "
                                       f"slowdown in {s['thermal_frac']} (limit {tw['max_thermal_slowdown_frac']})")
        if ran and (seed, arm) == FIRST and not a.accept_first_run:
            if s["minutes"] > tw["first_run_max_minutes"] or s["f1"] < tw["first_run_min_val_macro_f1"]:
                stop("STOPPED (first-run tripwire)", f"{eid}: {s['minutes']:.1f} min (limit {tw['first_run_max_minutes']}), "
                                                     f"val F1 {s['f1']:.4f} (limit {tw['first_run_min_val_macro_f1']})")
        if (seed, arm) == (0, "none") and s3n:
            f3 = s3n["metrics"]["final"]
            notes[:] = [n for n in notes if not n.startswith("Seed-0 none")]
            notes.append(f"Seed-0 none re-run (final step): F1 {s['f1']:.4f} / acc {s['acc']:.4f} / ECE {s['ece']:.4f} "
                         f"vs S3 {f3['macro_f1']:.4f} / {f3['accuracy']:.4f} / {f3['ece']:.4f} (not bitwise reproducible).")
    write_handoff("FINISHED", queue, results, started, resume_cmd, notes)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
