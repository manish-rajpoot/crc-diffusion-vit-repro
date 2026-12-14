"""S10 queue driver (decisions 48, 54, 55): RQ2 learning-rate edge extension, then the added-data arm.

  python scripts/s10_run_queue.py

One GPU job at a time (each run is its own process logging to logs/s10_<experiment>.log); resumable (finished runs are
found in the ledger and skipped; an interrupted run resumes from its verified last.pt); deterministic mode off.
  Part 1 (decision 54): for each of the six (arm, fraction) combinations in config/s10.yaml whose S9 seed-0 best lr was
    the grid minimum 3e-5, run seed 0 at lr 1e-5 with the unchanged S9 recipe and config files. 1e-5 is adopted only if
    its seed-0 final-step validation macro-F1 is STRICTLY higher than the previous best of that combination; then
    seeds 1-2 run at 1e-5. No further extension. One annotation row per combination records the selected lr, and one
    final annotation row lists the selected lr of all 12 RQ2 combinations.
  Part 2 (decision 55): s10_vit_b16_128px_adddata_lam1_seed{0,1,2}.
Validation only; TCGA-20K and the CRC test split are never read. Tripwires (catastrophe checks only): first added-data
run > 120 min (watchdog) or projected S10 total > 9 h; any non-finite value; added-data validation macro-F1 < 0.70;
added-data peak GPU memory > 7 GB; GPU above 86 C in > 10% of a run's samples or thermal slowdown in > 10%; < 5 GB
free disk. logs/s10_queue.md is rewritten after every run; docs/handoff_S10.md is overwritten when the queue finishes
or stops.
"""
import argparse
import statistics
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from crcdiff import ledger  # noqa: E402
from crcdiff.config import load_config  # noqa: E402
from crcdiff.train import completed_run  # noqa: E402
from s9_run_queue import CLASSICAL, REF, Queue as S9Queue, finite, tel, thermal_bad  # noqa: E402
from s10_train_adddata import adddata_config, experiment_id as add_id  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
RQ2_FILES = [f"config/{n}.yaml" for n in ("amendment1", "baselines_s3", "s8_arms", "s9")]
ADD_FILES = [f"config/{n}.yaml" for n in ("amendment1", "baselines_s3", "s8_arms", "s10")]
MIN_FREE_GB = 5
RESUME_CMD = ".venv/Scripts/python.exe scripts/s10_run_queue.py"


def kind_of(arm):
    return "ref" if arm == REF else "rq2"


class Queue:
    def __init__(self, overrides=()):
        self.s9 = S9Queue(RQ2_FILES, list(overrides))
        self.add_base = load_config(ADD_FILES, list(overrides))
        self.add_extra = [x for c in ADD_FILES for x in ("-c", c)] + [x for o in overrides for x in ("-o", o)]
        self.cfg10 = self.add_base["s10"]
        self.tw = self.cfg10["queue"]["tripwires"]
        self.edge_lr, self.grid_min = float(self.cfg10["lr_edge"]["lr"]), float(self.cfg10["lr_edge"]["grid_min"])
        self.combos = [(a, float(f)) for a, f in self.cfg10["lr_edge"]["combinations"]]
        self.q = self.s9.q
        self.results, self.notes, self.wall = {}, [], {}
        for cfg in (self.s9.base, self.add_base):
            if cfg["train"]["deterministic"]:
                raise SystemExit("S10 runs with deterministic mode OFF (as S8 / S9)")

    # --- jobs: (kind, arm, fraction, lr, seed) for RQ2, ("add", seed) for the added-data arm
    def cfg_of(self, job):
        return adddata_config(ADD_FILES, [], job[1]) if job[0] == "add" else self.s9.cfg_of(job)

    def eid_of(self, job):
        return add_id(self.cfg_of(job), job[1]) if job[0] == "add" else self.s9.eid_of(job)

    def done_row(self, job):
        return completed_run(self.cfg_of(job), self.eid_of(job), ROOT) if job[0] == "add" else self.s9.done_row(job)

    def command(self, job):
        if job[0] == "add":
            return [sys.executable, "-u", str(ROOT / "scripts" / "s10_train_adddata.py"), "--seed", str(job[1]),
                    *self.add_extra]
        return self.s9.command(job)

    def f1(self, job):
        r = self.results.get(job) or self.done_row(job)
        return None if r is None else r["metrics"]["final"]["macro_f1"]

    # --- S9 grid (seed 0, validation, final step) and the edge rule
    def grid(self, arm, fraction):
        out = {}
        for lr in self.q["lrs"]:
            v = self.f1((kind_of(arm), arm, fraction, float(lr), 0))
            if v is None:
                raise SystemExit(f"S9 grid run missing from the ledger: {arm} {fraction} lr {lr} seed 0")
            out[float(lr)] = v
        return out

    def s9_lr(self, arm, fraction):
        """The S9 choice: best seed-0 final-step validation macro-F1 over the grid, ties to grid order (decision 45)."""
        g = self.grid(arm, fraction)
        return max(g, key=lambda lr: (g[lr], -list(g).index(lr)))

    def adopted(self, arm, fraction):
        """True / False once the seed-0 1e-5 run exists, else None (decision 54: strictly higher than the previous best)."""
        v = self.f1((kind_of(arm), arm, fraction, self.edge_lr, 0))
        return None if v is None else v > max(self.grid(arm, fraction).values())

    def selected_lr(self, arm, fraction):
        if (arm, fraction) in self.combos:
            a = self.adopted(arm, fraction)
            if a is None:
                return None
            if a:
                return self.edge_lr
        return self.s9_lr(arm, fraction)

    def check_edges(self):
        """Every listed combination must have had the grid minimum as its S9 choice (else the rule does not apply)."""
        for arm, f in self.combos:
            if self.s9_lr(arm, f) != self.grid_min:
                raise SystemExit(f"{arm} {f}: S9 selected lr {self.s9_lr(arm, f)}, not the grid minimum {self.grid_min}")

    def all_jobs(self):
        jobs = [(kind_of(a), a, f, self.edge_lr, 0) for a, f in self.combos]
        for a, f in self.combos:
            if self.adopted(a, f) is None:
                jobs += [(kind_of(a), a, f, None, s) for s in self.q["seeds"] if s != 0]  # placeholder until decided
            elif self.adopted(a, f):
                jobs += [(kind_of(a), a, f, self.edge_lr, s) for s in self.q["seeds"] if s != 0]
        return jobs + [("add", s) for s in self.cfg10["added_data"]["seeds"]]

    # --- ledger annotations
    def record_edge(self, arm, fraction):
        prior = [a for a in ledger.read(LEDGER, kind="annotation")
                 if a.get("s10_lr_edge") and a["s10_lr_edge"]["arm"] == arm and a["s10_lr_edge"]["fraction"] == fraction]
        g, adopted = self.grid(arm, fraction), self.adopted(arm, fraction)
        sel = self.edge_lr if adopted else self.s9_lr(arm, fraction)
        if prior:
            if prior[-1]["s10_lr_edge"]["selected_lr"] != sel:
                raise SystemExit(f"lr selection for {arm} {fraction} changed on resume")
            return
        k = kind_of(arm)
        f1s = {f"{lr:g}": v for lr, v in g.items()} | {f"{self.edge_lr:g}": self.f1((k, arm, fraction, self.edge_lr, 0))}
        ledger.append(LEDGER, {
            "refers_to_experiment_id": self.eid_of((k, arm, fraction, sel, 0)),
            "refers_to_row": {"kind": "run", "experiment_ids": [self.eid_of((k, arm, fraction, lr, 0))
                                                                 for lr in [*g, self.edge_lr]]},
            "s10_lr_edge": {"arm": arm, "fraction": fraction, "seed0_final_val_macro_f1": f1s,
                            "previous_lr": self.s9_lr(arm, fraction), "previous_best_f1": max(g.values()),
                            "edge_lr": self.edge_lr, "adopted": adopted, "selected_lr": sel,
                            "rule": "1e-5 adopted only if its seed-0 final-step val macro-F1 is strictly higher (decision 54)"},
            "note": "S10 lr-edge extension, validation split only; the earlier runs stay in the ledger",
            **ledger.git_state(ROOT)}, kind="annotation")

    def record_selection(self):
        if any(a.get("s10_rq2_selected_lrs") for a in ledger.read(LEDGER, kind="annotation")):
            return
        sel = []
        for kind, arms in (("rq2", self.q["arms"]), ("ref", [REF])):
            for a in arms:
                for f in self.q["fractions"]:
                    lr = self.selected_lr(a, float(f))
                    sel.append({"arm": a, "fraction": float(f), "selected_lr": lr, "external_reference": kind == "ref",
                                "experiment_ids": [self.eid_of((kind, a, float(f), lr, s)) for s in self.q["seeds"]]})
        ledger.append(LEDGER, {"refers_to_experiment_id": "rq2_lr_selection",
                               "refers_to_row": {"kind": "run", "experiment_ids": [e for x in sel for e in x["experiment_ids"]]},
                               "s10_rq2_selected_lrs": sel,
                               "note": "final selected lr per RQ2 (arm, fraction) after the S10 edge extension "
                                       "(decisions 45, 54); validation only; used for Gate B", **ledger.git_state(ROOT)},
                      kind="annotation")

    # --- reports
    def write_log(self):
        lines = ["# S10 queue (validation only; final-step metrics; test roles sealed)", "",
                 "|run|minutes|steps|val macro-F1|acc|ECE|per-class F1|max C|hot/thermal|peak GB|",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for job, r in self.results.items():
            f, t = r["metrics"]["final"], tel(r)
            pc = " ".join(f"{v:.3f}" for v in f["per_class_f1"].values())
            pk = ((r.get("execution") or {}).get("peak_gpu_mem_gb") or {}).get("reserved_gb", "-")
            lines.append(f"|{r['experiment_id']}|{r['duration_s'] / 60:.1f}|{r['counts']['optimizer_steps']}|"
                         f"{f['macro_f1']:.4f}|{f['accuracy']:.4f}|{f['ece']:.4f}|{pc}|{t['max_c']}|{t['hot']}/{t['thermal']}|{pk}|")
        lines += ["", *self.notes]
        (ROOT / "logs" / "s10_queue.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def handoff_text(self, status, started, chain):
        ms = lambda v: f"{statistics.mean(v):.4f}+/-{statistics.stdev(v):.4f}" if len(v) > 1 else (  # noqa: E731
            f"{v[0]:.4f}(n=1)" if v else "-")
        fin = lambda r: r["metrics"]["final"]  # noqa: E731

        def seeds_of(arm, f, lr):
            return [r for r in (self.done_row((kind_of(arm), arm, f, lr, s)) for s in self.q["seeds"]) if r] if lr else []

        out = ["# Handoff S10 (written by scripts/s10_run_queue.py)", "", f"**STATUS: {status}**", "", *self.notes, "",
               "Validation only (Stanford-small; CRC val, 20 source images); final-step metrics; 0 test reads. "
               "Per-run table: `logs/s10_queue.md`.", "", "**lr edge (decision 54)**: seed-0 F1 at 3e-5/1e-4/3e-4/1e-5", "",
               "|arm|frac|seed-0 F1|adopted|lr|F1 mean+/-SD|", "|---|---|---|---|---|---|"]
        for a, f in self.combos:
            g = self.grid(a, f)
            e = self.f1((kind_of(a), a, f, self.edge_lr, 0))
            ad, lr = self.adopted(a, f), self.selected_lr(a, f)
            out.append(f"|{a}|{f:g}|{'/'.join(f'{v:.4f}' for v in g.values())}/{'-' if e is None else f'{e:.4f}'}|"
                       f"{'-' if ad is None else ('yes' if ad else 'no')}|{'-' if lr is None else f'{lr:g}'}|"
                       f"{ms([fin(r)['macro_f1'] for r in seeds_of(a, f, lr)])}|")
        out += ["", "**RQ2 (selected lr)**", "", "|arm|frac|lr|F1 mean+/-SD|per seed|acc|ECE|", "|---|---|---|---|---|---|---|"]
        for a in [*self.q["arms"], REF]:
            for f in map(float, self.q["fractions"]):
                lr = self.selected_lr(a, f)
                rs, name = seeds_of(a, f, lr), "imagenet(ext)" if a == REF else a
                if not rs:
                    out.append(f"|{name}|{f:g}|{'-' if lr is None else f'{lr:g}'}|pending||||")
                    continue
                out.append(f"|{name}|{f:g}|{lr:g}|{ms([fin(r)['macro_f1'] for r in rs])}|"
                           f"{'/'.join(format(fin(r)['macro_f1'], '.4f') for r in rs)}|"
                           f"{statistics.mean(fin(r)['accuracy'] for r in rs):.4f}|"
                           f"{statistics.mean(fin(r)['ece'] for r in rs):.4f}|")
        out += ["", "**Added data (32 real + 32 synthetic, lambda 1)**; dF1 in points", "",
                "|seed|F1|acc|ECE|vs baseline|vs lambda 1|peak GB|", "|---|---|---|---|---|---|---|"]
        for s in self.cfg10["added_data"]["seeds"]:
            r = self.done_row(("add", s))
            if r is None:
                out.append(f"|{s}|pending||||||")
                continue
            b = run_row_any(CLASSICAL[s])
            l1 = run_row_any(f"s8_vit_b16_128px_lam1_seed{s}")
            d = lambda ref: "-" if ref is None else f"{100 * (fin(r)['macro_f1'] - fin(ref)['macro_f1']):+.2f}"  # noqa: E731
            pk = (r.get("execution") or {}).get("peak_gpu_mem_gb") or {}
            out.append(f"|{s}|{fin(r)['macro_f1']:.4f}|{fin(r)['accuracy']:.4f}|{fin(r)['ece']:.4f}|{d(b)}|{d(l1)}|"
                       f"{pk.get('reserved_gb', '-')}|")
        gpu_h = sum(r["duration_s"] for r in self.results.values()) / 3600
        out += ["", f"Time: {gpu_h:.2f} h GPU ({len(self.results)} runs); driver started {started}. Ledger: verify_chain "
                f"PASS, {chain['rows']} rows, head `{chain['head_hash']}`.", "", f"Resume: `{RESUME_CMD}`", "",
                "**Open questions**", "1. Review of S10 before Gate B (S11); the driver interprets nothing.",
                "2. Commit the ledger and this handoff; back up the new final.pt files."]
        return "\n".join(out) + "\n"

    def write_handoff(self, status, started):
        chain = ledger.verify_chain(LEDGER)
        (ROOT / "docs" / "handoff_S10.md").write_text(self.handoff_text(status, started, chain), encoding="utf-8")


def run_row_any(eid):
    rows = [r for r in ledger.read(LEDGER, kind="run") if r["experiment_id"] == eid and r["status"] == "Fully executed"]
    return rows[-1] if rows else None


def run_job(cmd, log_path, watchdog_s=None):
    """Run one job to completion (or until the watchdog fires). Returns (return code, wall seconds, timed_out)."""
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        while p.poll() is None:
            if watchdog_s and time.time() - t0 > watchdog_s:
                p.terminate()
                p.wait(60)
                return p.returncode, time.time() - t0, True
            time.sleep(10)
    return p.returncode, time.time() - t0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-projection", action="store_true", help="continue although the projection exceeds the limit")
    a = ap.parse_args()
    Q = Queue()
    Q.check_edges()
    started, t_start = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
    (ROOT / "logs").mkdir(exist_ok=True)
    tw = Q.tw
    first_add_seen = False

    def stop(why, status="STOPPED (tripwire)"):
        Q.notes.append(f"Stopped: {why}")
        Q.write_log()
        Q.write_handoff(status, started)
        print(f"STOPPED: {why}", flush=True)
        sys.exit(2)

    part1_recorded = False
    while True:
        pending = [j for j in Q.all_jobs() if j not in Q.results]
        if not pending:
            break
        job = pending[0]
        if job[0] != "add" and job[3] is None:
            raise SystemExit(f"internal: seeds 1-2 of {job[1]} {job[2]} scheduled before the seed-0 edge run")
        if job[0] == "add" and not part1_recorded:
            Q.record_selection()
            part1_recorded = True
        eid, first_add = Q.eid_of(job), job[0] == "add" and not first_add_seen
        if job[0] == "add":
            first_add_seen = True
        row, ran = Q.done_row(job), False
        if row is None:
            if shutil.disk_usage(ROOT).free < MIN_FREE_GB * 2**30:
                stop(f"less than {MIN_FREE_GB} GB free disk before {eid}")
            print(f"{time.strftime('%H:%M:%S')} start {eid}", flush=True)
            wd = tw["first_added_data_max_minutes"] * 60 if first_add else None
            rc, Q.wall[job], timed_out = run_job(Q.command(job), ROOT / "logs" / f"s10_{eid}.log", wd)
            if timed_out:
                stop(f"first added-data run {eid} exceeded {tw['first_added_data_max_minutes']} min (terminated; "
                     "its last.pt is resumable)", "STOPPED (timing)")
            row, ran = Q.done_row(job), True
            if rc != 0 or row is None:
                why = " (ImageNet weights unavailable)" if job[0] == "ref" and rc == 3 else ""
                stop(f"{eid} exited with code {rc}{why}; see logs/s10_{eid}.log", "STOPPED (run failed)")
        Q.results[job] = row
        f = row["metrics"]["final"]
        print(f"{time.strftime('%H:%M:%S')} done {eid}: {row['duration_s'] / 60:.1f} min, val F1 {f['macro_f1']:.4f}",
              flush=True)
        if job[0] != "add" and job[4] == 0 and job[3] == Q.edge_lr:
            Q.record_edge(job[1], job[2])
        Q.write_log()
        if not finite(row["metrics"]):
            stop(f"{eid}: non-finite metric values")
        if ran and thermal_bad(row, {"max_hot_frac": tw["max_hot_frac"],
                                     "max_thermal_slowdown_frac": tw["max_thermal_slowdown_frac"]}):
            t = tel(row)
            stop(f"{eid}: GPU > {tw['max_gpu_temp_c']} C in {t['hot']} of samples or thermal slowdown in {t['thermal']}")
        if job[0] == "add":
            if f["macro_f1"] < tw["added_data_min_val_macro_f1"]:
                stop(f"{eid}: val macro-F1 {f['macro_f1']:.4f} < {tw['added_data_min_val_macro_f1']}")
            pk = ((row.get("execution") or {}).get("peak_gpu_mem_gb") or {}).get("reserved_gb", 0)
            if pk > tw["max_peak_gpu_mem_gb"]:
                stop(f"{eid}: peak GPU memory {pk} GB > {tw['max_peak_gpu_mem_gb']} GB")
            if first_add and ran:
                minutes = row["duration_s"] / 60
                left = sum(1 for j in Q.all_jobs() if j[0] == "add" and Q.done_row(j) is None)
                proj = (time.time() - t_start + left * Q.wall[job]) / 3600
                Q.notes.append(f"First added-data run {eid}: {minutes:.1f} min ({Q.wall[job] / 60:.1f} min wall); "
                               f"projected S10 total {proj:.1f} h.")
                Q.write_log()
                if minutes > tw["first_added_data_max_minutes"]:
                    stop(f"first added-data run took {minutes:.1f} min (limit {tw['first_added_data_max_minutes']})",
                         "STOPPED (timing)")
                if proj > tw["max_projected_total_hours"] and not a.accept_projection:
                    stop(f"projected S10 total {proj:.1f} h exceeds {tw['max_projected_total_hours']} h", "STOPPED (projection)")
    Q.record_selection()
    Q.write_log()
    Q.write_handoff("FINISHED", started)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
