"""S9 queue driver (decision 48): RQ2 fine-tuning, equal-real-exposure controls, then the ImageNet reference.

  python scripts/s9_run_queue.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml

One GPU job at a time (each run is its own process logging to logs/s9_<experiment>.log); resumable (finished runs are
found in the ledger and skipped; an interrupted run resumes from its verified last.pt). Order:
  1. RQ2 scratch / B (starc9_real) / C (starc9_real_synth_lam0.5): first the lr grid at seed 0 for every
     (arm, fraction), then seeds 1-2 at the lr with the best final-step validation macro-F1 (ties: grid order).
     The very first run is scratch 100% lr 1e-4 seed 0; it is timed and the whole queue is projected from it.
  2. The 12 equal-real-exposure controls (decision 44).
  3. The ImageNet reference A (external_reference = true), same grid rule; skipped if the weights cannot be obtained.
Validation only; the test roles (TCGA-20K, CRC test split) are never read. Nothing is selected beyond the lr grid.
Tripwires (catastrophe checks): projected queue > 14 h after the first run; first RQ2 run > 20 min; scratch 100% seed 0
val macro-F1 < 0.40 (first run, and best of its lr grid); any non-finite value; GPU above 86 C in > 10% of a run's
samples or thermal slowdown in > 10%; less than 5 GB free disk. logs/s9_queue.md is rewritten after every run;
docs/handoff_S9.md is overwritten when the queue finishes or stops.
"""
import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from crcdiff import ledger  # noqa: E402
from crcdiff.config import config_hash, load_config  # noqa: E402
from crcdiff.finetune import experiment_id as rq2_id, run_config, schedule  # noqa: E402
from crcdiff.train import completed_run  # noqa: E402
from s9_train_control import control_config, experiment_id as control_id  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
FIRST = ("rq2", "scratch", 1.0, 1.0e-4, 0)
REF = "imagenet_reference"
MIN_FREE_GB = 5
CLASSICAL = {0: "s3_vit_b16_128px_classical_lr0.0001_seed0", 1: "s8_vit_b16_128px_classical_seed1",
             2: "s8_vit_b16_128px_classical_seed2"}


def run_row(eid, chash=None):
    rows = [r for r in ledger.read(LEDGER, kind="run")
            if r["experiment_id"] == eid and r["status"] == "Fully executed" and (chash is None or r["config_hash"] == chash)]
    return rows[-1] if rows else None


def finite(v) -> bool:
    if isinstance(v, dict):
        return all(finite(x) for x in v.values())
    if isinstance(v, list):
        return all(finite(x) for x in v)
    return not isinstance(v, float) or math.isfinite(v)


def tel(row):
    t = row.get("telemetry") or {}
    return {"max_c": t.get("max_temp_c") or (t.get("temp_c") or {}).get("max"), "hot": t.get("hot_frac"),
            "thermal": t.get("thermal_slowdown_frac")}


class Queue:
    def __init__(self, files, overrides):
        self.files, self.overrides = files, overrides
        self.base = load_config(files, overrides)
        self.extra = [x for c in files for x in ("-c", c)] + [x for o in overrides for x in ("-o", o)]
        self.q, self.tw = self.base["rq2"], self.base["s9"]["queue"]["tripwires"]
        self.results, self.notes, self.wall = {}, [], {}
        lf = json.loads((ROOT / self.q["label_fraction_file"]).read_text(encoding="utf-8"))
        self.n_train = {float(k): len(v) for k, v in lf["subsets"].items()}

    # --- jobs: (kind, arm, fraction, lr, seed) for rq2/ref, ("control", steps, seed) for controls
    def cfg_of(self, job):
        if job[0] == "control":
            return control_config(self.files, self.overrides, job[1], job[2])
        return run_config(self.base, job[1], job[2], job[3], job[4])

    def eid_of(self, job):
        if job[0] == "control":
            return control_id(self.cfg_of(job), job[1], job[2])
        return rq2_id(job[1], job[2], job[3], job[4])

    def done_row(self, job):
        cfg = self.cfg_of(job)
        if job[0] == "control":
            return completed_run(cfg, self.eid_of(job), ROOT)
        return run_row(self.eid_of(job), config_hash(cfg))

    def command(self, job):
        py = [sys.executable, "-u"]
        if job[0] == "control":
            return py + [str(ROOT / "scripts" / "s9_train_control.py"), "--steps", str(job[1]), "--seed", str(job[2]), *self.extra]
        script = "s9_imagenet_reference.py" if job[1] == REF else "s9_finetune.py"
        arm = [] if job[1] == REF else ["--arm", job[1]]
        return py + [str(ROOT / "scripts" / script), *arm, "--fraction", f"{job[2]:g}", "--lr", f"{job[3]:g}",
                     "--seed", str(job[4]), *self.extra]

    def steps_of(self, job):
        if job[0] == "control":
            return job[1]
        return schedule(self.cfg_of(job), self.n_train[job[2]])["total_steps"]

    # --- lr selection (validation, final step, seed 0; ties go to grid order)
    def chosen_lr(self, arm, fraction):
        best = None
        for lr in self.q["lrs"]:
            r = self.results.get(("rq2" if arm != REF else "ref", arm, fraction, lr, 0))
            if r is None:
                return None
            f1 = r["metrics"]["final"]["macro_f1"]
            if best is None or f1 > best[1]:
                best = (lr, f1)
        return best[0]

    def record_choice(self, arm, fraction, lr):
        eids = [rq2_id(arm, fraction, x, 0) for x in self.q["lrs"]]
        prior = [a for a in ledger.read(LEDGER, kind="annotation")
                 if a.get("s9_lr_choice") and a["s9_lr_choice"]["arm"] == arm and a["s9_lr_choice"]["fraction"] == fraction]
        if prior:
            if prior[-1]["s9_lr_choice"]["lr"] != lr:
                raise SystemExit(f"lr choice for {arm} {fraction} changed ({prior[-1]['s9_lr_choice']['lr']} -> {lr})")
            return
        f1 = {e: self.results[("rq2" if arm != REF else "ref", arm, fraction, x, 0)]["metrics"]["final"]["macro_f1"]
              for e, x in zip(eids, self.q["lrs"])}
        ledger.append(LEDGER, {"refers_to_experiment_id": rq2_id(arm, fraction, lr, 0),
                               "refers_to_row": {"kind": "run", "experiment_ids": eids},
                               "s9_lr_choice": {"arm": arm, "fraction": fraction, "lr": lr, "seed0_final_val_macro_f1": f1,
                                                "rule": "best final-step validation macro-F1 at seed 0 (decision 45)"},
                               "note": "RQ2 lr chosen on the validation split only; seeds 1-2 use this lr",
                               **ledger.git_state(ROOT)}, kind="annotation")

    def plan(self, kind, arms):
        """The jobs of one phase that are known now (seeds 1-2 appear once the grid of their (arm, fraction) is done)."""
        jobs = [(kind, a, f, lr, 0) for a in arms for f in self.q["fractions"] for lr in self.q["lrs"]]
        if kind == "rq2" and FIRST in jobs:
            jobs.remove(FIRST)
            jobs.insert(0, FIRST)
        for a in arms:
            for f in self.q["fractions"]:
                lr = self.chosen_lr(a, f)
                jobs += [(kind, a, f, lr if lr is not None else None, s) for s in self.q["seeds"] if s != 0]
        return jobs

    def all_jobs(self):
        c = self.base["s9"]["controls"]
        return (self.plan("rq2", self.q["arms"]) + [("control", st, s) for s in c["seeds"] for st in c["steps"]]
                + self.plan("ref", [REF]))

    # --- projection after the first run
    def projection_h(self, first_row, first_wall):
        ft_step = first_row["duration_s"] / first_row["counts"]["optimizer_steps"]
        overhead = max(0.0, first_wall - first_row["duration_s"])
        s8 = run_row(CLASSICAL[1])
        ctl_step = s8["duration_s"] / s8["counts"]["optimizer_steps"]
        total = 0.0
        for job in self.all_jobs():
            if job[0] != "control" and job[3] is None:
                job = (*job[:3], self.q["lrs"][0], job[4])  # unknown lr: same step count
            if self.done_row(job) is not None:
                continue
            total += self.steps_of(job) * (ctl_step if job[0] == "control" else ft_step) + overhead + (60 if job[0] == "control" else 0)
        return total / 3600, ft_step, ctl_step, overhead

    # --- reports
    def write_log(self):
        lines = ["# S9 queue (validation only; final-step metrics; test roles sealed)", "",
                 "|run|minutes|steps|val macro-F1|acc|ECE|per-class F1|max C|hot/thermal|", "|---|---|---|---|---|---|---|---|---|"]
        for job, r in self.results.items():
            f, t = r["metrics"]["final"], tel(r)
            pc = " ".join(f"{v:.3f}" for v in f["per_class_f1"].values())
            lines.append(f"|{r['experiment_id']}|{r['duration_s'] / 60:.1f}|{r['counts']['optimizer_steps']}|{f['macro_f1']:.4f}|"
                         f"{f['accuracy']:.4f}|{f['ece']:.4f}|{pc}|{t['max_c']}|{t['hot']}/{t['thermal']}|")
        lines += ["", *self.notes]
        (ROOT / "logs" / "s9_queue.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_handoff(self, status, started, resume_cmd):
        chain = ledger.verify_chain(LEDGER)
        ms = lambda v: (f"{statistics.mean(v):.4f}+/-{statistics.stdev(v):.4f}" if len(v) > 1  # noqa: E731
                        else (f"{v[0]:.4f} (n=1)" if v else "-"))
        f1 = lambda r: r["metrics"]["final"]["macro_f1"]  # noqa: E731
        out = ["# Handoff S9 (written by scripts/s9_run_queue.py)", "", f"**STATUS: {status}**", ""]
        out += [*self.notes, ""] if self.notes else []
        out += ["Validation only (STARC-9: Stanford-small; RQ2: CRC val split, 20 source images); final-step metrics; "
                "TCGA-20K and the CRC test split sealed (0 test reads). Per-run table incl. per-class F1: `logs/s9_queue.md`.",
                "", "**Equal-real-exposure controls** (real-only + classical; dF1 per seed, points)", "",
                "|steps|real seen|F1 mean +/- SD|F1 per seed|vs classical 720k|vs matching lambda|", "|---|---|---|---|---|---|"]
        c = self.base["s9"]["controls"]
        for st in c["steps"]:
            per = {s: self.results[("control", st, s)] for s in c["seeds"] if ("control", st, s) in self.results}
            if not per:
                continue
            lam = c["matching_lambda"][st]
            base = {s: run_row(CLASSICAL[s]) for s in per}
            lamr = {s: run_row(f"s8_vit_b16_128px_lam{lam:g}_seed{s}") for s in per}
            d = lambda ref: "/".join(f"{100 * (f1(per[s]) - f1(ref[s])):+.2f}" if ref[s] else "-" for s in per)  # noqa: E731
            out.append(f"|{st:,}|{st * 32 // 1000}k|{ms([f1(r) for r in per.values()])}|"
                       f"{'/'.join(f'{f1(r):.4f}' for r in per.values())}|{d(base)}|lam{lam:g}: {d(lamr)}|")
        out += ["", "**RQ2** (CRCHistoPhenotypes 4-class; lr chosen at seed 0 on validation)", "",
                "|arm|fraction|lr|F1 mean +/- SD|F1 per seed|acc mean|ECE mean|", "|---|---|---|---|---|---|---|"]
        for kind, arms in (("rq2", self.q["arms"]), ("ref", [REF])):
            for a in arms:
                for f in self.q["fractions"]:
                    lr = self.chosen_lr(a, f)
                    if lr is None:
                        continue
                    per = [self.results[(kind, a, f, lr, s)] for s in self.q["seeds"] if (kind, a, f, lr, s) in self.results]
                    acc = statistics.mean(r["metrics"]["final"]["accuracy"] for r in per)
                    ece = statistics.mean(r["metrics"]["final"]["ece"] for r in per)
                    out.append(f"|{a}{' (external)' if kind == 'ref' else ''}|{f:g}|{lr:g}|{ms([f1(r) for r in per])}|"
                               f"{'/'.join(f'{f1(r):.4f}' for r in per)}|{acc:.4f}|{ece:.4f}|")
        dc = json.loads((ROOT / "docs" / "s9_data_checks.json").read_text(encoding="utf-8"))
        t, cr = dc["starc9_test"], dc["crc"]
        out += ["", "**Data checks (metadata only)**: TCGA-20K test: "
                f"{t['n_manifest']:,} rows in the manifest, {t['n_cached_files_present']:,} cached files present, per class "
                f"{', '.join(f'{k} {v}' for k, v in t['per_class'].items())}. No patient/slide/case IDs for TCGA-20K or "
                "Stanford-small (names CLASS_NNNN.png, PNG only in the listing). CRC: source-image ID only (no patient "
                f"mapping); split by source image train/val/test {cr['split']['train']['n']:,}/{cr['split']['val']['n']:,}/"
                f"{cr['split']['test']['n']:,} nuclei (60/20/20 images, disjoint), test role exists (sealed); fractions "
                f"{', '.join(f'{k}: {v:,}' for k, v in cr['label_fractions']['sizes'].items())} (nested, train only). "
                "Details: `docs/s9_data_checks.json`.", "",
                f"Total GPU time of S9 runs: {sum(r['duration_s'] for r in self.results.values()) / 3600:.2f} h "
                f"({len(self.results)} runs); driver started {started}. Ledger: verify_chain PASS, {chain['rows']} rows, "
                f"head `{chain['head_hash']}`.", "", f"Resume: `{resume_cmd}`", "", "**Open questions**",
                "1. Interpretation of controls vs lambda arms and of B vs C is for review; the driver selects nothing beyond the lr grid.",
                "2. Gate B: sealed test of every final.pt (TCGA-20K for STARC-9 runs, CRC test split for RQ2).",
                "3. Back up the new final.pt files and the ledger."]
        (ROOT / "docs" / "handoff_S9.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def thermal_bad(row, tw) -> bool:
    t = tel(row)
    return bool((t["hot"] or 0) > tw["max_hot_frac"] or (t["thermal"] or 0) > tw["max_thermal_slowdown_frac"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=[])
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--accept-projection", action="store_true", help="continue although the projection exceeds the limit")
    a = ap.parse_args()
    Q = Queue(a.config, a.override)
    resume_cmd = ".venv/Scripts/python.exe scripts/s9_run_queue.py " + " ".join(Q.extra)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    tw, ref_skipped = Q.tw, False

    def stop(why, status="STOPPED (tripwire)"):
        Q.notes.append(f"Stopped: {why}")
        Q.write_log()
        Q.write_handoff(status, started, resume_cmd)
        print(f"STOPPED: {why}", flush=True)
        sys.exit(2)

    while True:
        pending = [j for j in Q.all_jobs() if j not in Q.results]
        if ref_skipped:
            pending = [j for j in pending if j[0] != "ref"]
        if not pending:
            break
        job = pending[0]
        if job[0] != "control" and job[3] is None:
            raise SystemExit(f"internal: seeds 1-2 of {job[1]} {job[2]} scheduled before their lr grid finished")
        eid = Q.eid_of(job)
        row, ran = Q.done_row(job), False
        if row is None:
            if shutil.disk_usage(ROOT).free < MIN_FREE_GB * 2**30:
                stop(f"less than {MIN_FREE_GB} GB free disk before {eid}")
            print(f"{time.strftime('%H:%M:%S')} start {eid}", flush=True)
            t0 = time.time()
            with open(ROOT / "logs" / f"s9_{eid}.log", "a", encoding="utf-8") as log:
                rc = subprocess.run(Q.command(job), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            Q.wall[job] = time.time() - t0
            if job[0] == "ref" and rc == 3:
                ref_skipped = True
                Q.notes.append("ImageNet reference A skipped: the public weights could not be obtained "
                               f"(see logs/s9_{eid}.log).")
                continue
            row, ran = Q.done_row(job), True
            if rc != 0 or row is None:
                stop(f"{eid} exited with code {rc}; see logs/s9_{eid}.log", "STOPPED (run failed)")
        Q.results[job] = row
        f = row["metrics"]["final"]
        print(f"{time.strftime('%H:%M:%S')} done {eid}: {row['duration_s'] / 60:.1f} min, val F1 {f['macro_f1']:.4f}", flush=True)
        if job[0] != "control" and job[4] == 0 and Q.chosen_lr(job[1], job[2]) is not None:
            Q.record_choice(job[1], job[2], Q.chosen_lr(job[1], job[2]))
        Q.write_log()
        if not finite(row["metrics"]):
            stop(f"{eid}: non-finite metric values")
        if ran and thermal_bad(row, tw):
            t = tel(row)
            stop(f"{eid}: GPU > {tw['max_gpu_temp_c']} C in {t['hot']} of samples or thermal slowdown in {t['thermal']}")
        if job == FIRST and ran:
            minutes = row["duration_s"] / 60
            h, fts, cts, ov = Q.projection_h(row, Q.wall[job])
            Q.notes.append(f"First run {eid}: {minutes:.1f} min ({fts * 1000:.1f} ms/step incl. eval, {ov:.0f} s start-up); "
                           f"control {cts * 1000:.1f} ms/step (S8); projected remaining queue {h:.1f} h.")
            Q.write_log()
            if minutes > tw["first_rq2_run_max_minutes"]:
                stop(f"first RQ2 run took {minutes:.1f} min (limit {tw['first_rq2_run_max_minutes']})")
            if h > tw["max_projected_hours"] and not a.accept_projection:
                stop(f"projected remaining queue {h:.1f} h exceeds {tw['max_projected_hours']} h", "STOPPED (projection)")
        if job[:3] == ("rq2", "scratch", 1.0) and job[4] == 0:
            lim = tw["scratch_full_seed0_min_val_macro_f1"]
            if job == FIRST and f["macro_f1"] < lim:
                stop(f"scratch 100% seed 0 (lr 1e-4) val macro-F1 {f['macro_f1']:.4f} < {lim}")
            grid = [Q.results.get(("rq2", "scratch", 1.0, lr, 0)) for lr in Q.q["lrs"]]
            if all(grid) and max(r["metrics"]["final"]["macro_f1"] for r in grid) < lim:
                stop(f"scratch 100% seed 0: best val macro-F1 of the lr grid < {lim}")
    Q.write_log()
    Q.write_handoff("FINISHED", started, resume_cmd)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
