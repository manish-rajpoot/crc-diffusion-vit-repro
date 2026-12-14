"""S11 queue driver (decisions 63-68): compute-matched control, Gate B freeze, sealed tests, statistics, exploratory.

  python scripts/s11_run_queue.py

Steps (each resumable; logs/s11_queue.md is rewritten after every step; docs/handoff_S11.md is overwritten when the
queue finishes or stops):
  1. real64 control s11_vit_b16_128px_real64_seed{0,1,2} (scripts/s11_train_real64.py, one GPU job at a time, its own
     log file; finished runs are found in the ledger and skipped; an interrupted run resumes from its verified last.pt;
     deterministic mode off). Tripwires: non-finite values; validation macro-F1 < 0.70; GPU above 86 C in > 10% of a
     run's samples or thermal slowdown in > 10%; peak GPU memory > 7 GB; first real64 run > 120 min (watchdog);
     < 5 GB free disk.
  2. Gate B freeze (scripts/s11_freeze.py --commit): docs/gateB_checkpoints.csv with 72 rows, every SHA-256 checked
     against the ledger and the file on disk, committed locally. Any missing / mismatched file stops the queue here,
     before any test read. Then the full test suite must pass (logs/s11_pytest_gate.log).
  3. Sealed tests (scripts/s11_test_eval.py --final): every checkpoint of the freeze list exactly once, in list order,
     through train.final_test_evaluation; rows with a completed ledger row are skipped, never re-evaluated. Then
     scripts/s11_test_stats.py (CPU) writes docs/s11_test_tables.md / .csv / docs/s11_test_summary.json.
  4. Exploratory (scripts/s11_exploratory.py, validation data only): robustness and attention rollout.
  5. Handoff.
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
from crcdiff.config import load_config  # noqa: E402
from crcdiff.train import completed_run  # noqa: E402
from s11_train_real64 import experiment_id as r64_id, real64_config  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
FILES = [f"config/{n}.yaml" for n in ("amendment1", "baselines_s3", "s8_arms", "s11")]
MIN_FREE_GB = 5
RESUME_CMD = ".venv/Scripts/python.exe scripts/s11_run_queue.py"
CLASSICAL = {0: "s3_vit_b16_128px_classical_lr0.0001_seed0", 1: "s8_vit_b16_128px_classical_seed1",
             2: "s8_vit_b16_128px_classical_seed2"}
ADD = "s10_vit_b16_128px_adddata_lam1_seed{}"
PY = sys.executable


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


def run_row_any(eid):
    rows = [r for r in ledger.read(LEDGER, kind="run") if r["experiment_id"] == eid and r["status"] == "Fully executed"]
    return rows[-1] if rows else None


def run_job(cmd, log_path, watchdog_s=None):
    """Run one job to completion (or until the watchdog fires). Returns (return code, wall seconds, timed_out)."""
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, cmd))}\n")
        log.flush()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        while p.poll() is None:
            if watchdog_s and time.time() - t0 > watchdog_s:
                p.terminate()
                p.wait(60)
                return p.returncode, time.time() - t0, True
            time.sleep(10)
    return p.returncode, time.time() - t0, False


def read_json(path):
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


class Queue:
    def __init__(self, overrides=()):
        self.overrides = list(overrides)
        self.base = load_config(FILES, self.overrides)
        self.extra = [x for c in FILES for x in ("-c", c)] + [x for o in self.overrides for x in ("-o", o)]
        self.c11 = self.base["s11"]
        self.tw = self.c11["queue"]["tripwires"]
        self.seeds = list(self.c11["real64"]["seeds"])
        self.results, self.notes, self.steps, self.wall = {}, [], [], {}
        if self.base["train"]["deterministic"]:
            raise SystemExit("S11 runs with deterministic mode OFF (as S8-S10)")

    def cfg_of(self, seed):
        return real64_config(FILES, self.overrides, seed)

    def eid_of(self, seed):
        return r64_id(self.cfg_of(seed), seed)

    def done_row(self, seed):
        return completed_run(self.cfg_of(seed), self.eid_of(seed), ROOT)

    def command(self, seed):
        return [PY, "-u", str(ROOT / "scripts" / "s11_train_real64.py"), "--seed", str(seed), *self.extra]

    def step(self, name, status):
        self.steps.append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name}: {status}")
        self.write_log()

    # --- reports
    def control_rows(self):
        out = []
        for s in self.seeds:
            r = self.results.get(s) or self.done_row(s)
            if r is None:
                out.append((s, None, None, None, None))
                continue
            f = r["metrics"]["final"]["macro_f1"]
            b, a = run_row_any(CLASSICAL[s]), run_row_any(ADD.format(s))
            d = lambda ref: None if ref is None else 100 * (f - ref["metrics"]["final"]["macro_f1"])  # noqa: E731
            out.append((s, r, f, d(b), d(a)))
        return out

    def write_log(self):
        lines = ["# S11 queue (driver log; validation metrics for real64; test reads only in step 3)", "",
                 "|run|minutes|val macro-F1|acc|ECE|max C|hot/thermal|peak GB|", "|---|---|---|---|---|---|---|---|"]
        for s, r in self.results.items():
            f, t = r["metrics"]["final"], tel(r)
            pk = ((r.get("execution") or {}).get("peak_gpu_mem_gb") or {}).get("reserved_gb", "-")
            lines.append(f"|{r['experiment_id']}|{r['duration_s'] / 60:.1f}|{f['macro_f1']:.4f}|{f['accuracy']:.4f}|"
                         f"{f['ece']:.4f}|{t['max_c']}|{t['hot']}/{t['thermal']}|{pk}|")
        lines += ["", "## Steps", "", *[f"- {x}" for x in self.steps], "", "## Notes", "", *[f"- {x}" for x in self.notes]]
        (ROOT / "logs" / "s11_queue.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def gate_counts(self):
        rows = [r for r in ledger.read(LEDGER, kind="final_test_eval")]
        done = {r["experiment_id"] for r in rows if r["status"] == "completed"}
        started = {r["experiment_id"] for r in rows if r["status"] == "started"}
        return len(done), sorted(started - done)

    def handoff_text(self, status, started, t_start):
        chain = ledger.verify_chain(LEDGER)
        fmt = lambda v: "-" if v is None else f"{v:+.2f}"  # noqa: E731
        out = ["# Handoff S11 (written by scripts/s11_run_queue.py)", "", f"**STATUS: {status}**", ""]
        out += [f"- {n}" for n in self.notes] + ["", "**Compute-matched control (real64, validation, final step; "
                                                   "dF1 in points)**", "", "|seed|F1|vs baseline|vs added-data|min|",
                                                   "|---|---|---|---|---|"]
        cr = self.control_rows()
        for s, r, f, db, da in cr:
            out.append(f"|{s}|pending||||" if r is None else f"|{s}|{f:.4f}|{fmt(db)}|{fmt(da)}|{r['duration_s'] / 60:.0f}|")
        fs = [x[2] for x in cr if x[2] is not None]
        if len(fs) > 1:
            out.append(f"|mean|{statistics.mean(fs):.4f}+/-{statistics.stdev(fs):.4f}|"
                       f"{fmt(statistics.mean(x[3] for x in cr if x[3] is not None))}|"
                       f"{fmt(statistics.mean(x[4] for x in cr if x[4] is not None))}||")
        n_done, dangling = self.gate_counts()
        out += ["", f"**Gate B**: {n_done} / 72 completed final_test_eval rows; started without completion: "
                    f"{', '.join(dangling) if dangling else 'none'}. Freeze list `docs/gateB_checkpoints.csv`."]
        summ = read_json("docs/s11_test_summary.json")
        if summ:
            out += ["", summ["handoff_md"]]
        expl = read_json("docs/s11_exploratory.json")
        if expl:
            out += ["", expl["handoff_md"]]
        try:
            git = subprocess.run(["git", "log", "--oneline", "-1"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            dirty = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
            git += f"; {len(dirty.splitlines())} uncommitted paths"
        except OSError:
            git = "unavailable"
        out += ["", f"Time: {(time.time() - t_start) / 3600:.2f} h this driver run (started {started}). Ledger: "
                    f"verify_chain PASS, {chain['rows']} rows, head `{chain['head_hash']}`. Git: {git}.", "",
                f"Resume: `{RESUME_CMD}`", "", "**Open questions**",
                "1. Your review of the sealed test results (driver interprets nothing; claim rules = decision 65).",
                "2. Backup to E: of the new final.pt, prediction .npz files and the ledger (decision 69); commit "
                "handoff, tables and ledger."]
        return "\n".join(out) + "\n"

    def write_handoff(self, status, started, t_start):
        (ROOT / "docs" / "handoff_S11.md").write_text(self.handoff_text(status, started, t_start), encoding="utf-8")


def pytest_gate(log_path) -> tuple[bool, str]:
    with open(log_path, "w", encoding="utf-8") as log:
        rc = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    tail = Path(log_path).read_text(encoding="utf-8").strip().splitlines()[-1:] or ["(no output)"]
    return rc == 0, tail[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-part1", action="store_true", help="stop after the real64 runs")
    a = ap.parse_args()
    Q = Queue()
    started, t_start = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
    (ROOT / "logs").mkdir(exist_ok=True)
    tw = Q.tw

    def stop(why, status="STOPPED (tripwire)"):
        Q.notes.append(f"Stopped: {why}")
        Q.step("queue", f"stopped: {why}")
        Q.write_handoff(status, started, t_start)
        print(f"STOPPED: {why}", flush=True)
        sys.exit(2)

    # ---- Part 1: real64 control
    first_seen = False
    for seed in Q.seeds:
        eid, first = Q.eid_of(seed), not first_seen
        first_seen = True
        row, ran = Q.done_row(seed), False
        if row is None:
            if shutil.disk_usage(ROOT).free < MIN_FREE_GB * 2**30:
                stop(f"less than {MIN_FREE_GB} GB free disk before {eid}")
            print(f"{time.strftime('%H:%M:%S')} start {eid}", flush=True)
            Q.step(eid, "started")
            wd = tw["first_real64_max_minutes"] * 60 if first else None
            rc, Q.wall[seed], timed_out = run_job(Q.command(seed), ROOT / "logs" / f"s11_{eid}.log", wd)
            if timed_out:
                stop(f"first real64 run {eid} exceeded {tw['first_real64_max_minutes']} min (terminated; its last.pt "
                     "is resumable)", "STOPPED (timing)")
            row, ran = Q.done_row(seed), True
            if rc != 0 or row is None:
                stop(f"{eid} exited with code {rc}; see logs/s11_{eid}.log", "STOPPED (run failed)")
        Q.results[seed] = row
        f = row["metrics"]["final"]
        Q.step(eid, f"done, {row['duration_s'] / 60:.1f} min, val F1 {f['macro_f1']:.4f}")
        print(f"{time.strftime('%H:%M:%S')} done {eid}: {row['duration_s'] / 60:.1f} min, val F1 {f['macro_f1']:.4f}",
              flush=True)
        if not finite(row["metrics"]):
            stop(f"{eid}: non-finite metric values")
        t = tel(row)
        if ran and ((t["hot"] or 0) > tw["max_hot_frac"] or (t["thermal"] or 0) > tw["max_thermal_slowdown_frac"]):
            stop(f"{eid}: GPU > {tw['max_gpu_temp_c']} C in {t['hot']} of samples or thermal slowdown in {t['thermal']}")
        if f["macro_f1"] < tw["real64_min_val_macro_f1"]:
            stop(f"{eid}: val macro-F1 {f['macro_f1']:.4f} < {tw['real64_min_val_macro_f1']}")
        pk = ((row.get("execution") or {}).get("peak_gpu_mem_gb") or {}).get("reserved_gb", 0)
        if pk > tw["max_peak_gpu_mem_gb"]:
            stop(f"{eid}: peak GPU memory {pk} GB > {tw['max_peak_gpu_mem_gb']} GB")
        if first and ran:
            Q.notes.append(f"First real64 run {eid}: {row['duration_s'] / 60:.1f} min ({Q.wall[seed] / 60:.1f} min wall).")
            if row["duration_s"] / 60 > tw["first_real64_max_minutes"]:
                stop(f"first real64 run took {row['duration_s'] / 60:.1f} min", "STOPPED (timing)")
        Q.write_log()
    if a.only_part1:
        Q.write_handoff("PART 1 FINISHED (--only-part1)", started, t_start)
        return

    # ---- Part 2: freeze list (no test read), then the full test suite
    def script(name, *args, log_name, status_fail):
        path = ROOT / "scripts" / name
        if not path.exists():
            stop(f"{name} is missing", status_fail)
        Q.step(name, "started")
        rc, wall, _ = run_job([PY, "-u", str(path), *args], ROOT / "logs" / log_name)
        if rc != 0:
            stop(f"{name} exited with code {rc}; see logs/{log_name}", status_fail)
        Q.step(name, f"done ({wall / 60:.1f} min)")

    script("s11_freeze.py", "--commit", log_name="s11_freeze.log", status_fail="STOPPED (freeze check failed; 0 test reads)")
    n_done, dangling = Q.gate_counts()
    if n_done == 0 and not dangling:
        ok, tail = pytest_gate(ROOT / "logs" / "s11_pytest_gate.log")
        Q.step("full test suite before the first test read", tail)
        if not ok:
            stop(f"test suite failed before Gate B ({tail}); see logs/s11_pytest_gate.log", "STOPPED (tests failed; 0 test reads)")
    else:
        Q.step("full test suite", f"skipped on resume ({n_done} completed test rows already)")

    # ---- Part 3: sealed tests, once per checkpoint, then statistics (CPU)
    script("s11_test_eval.py", "--final", log_name="s11_test_eval.log", status_fail="STOPPED (sealed test failed)")
    n_done, dangling = Q.gate_counts()
    Q.notes.append(f"Gate B: {n_done} completed test evaluations; dangling started rows: {dangling or 'none'}.")
    if dangling:
        stop(f"test evaluations started but not completed: {dangling} (never re-evaluated; needs your decision)",
             "STOPPED (sealed test incomplete)")
    script("s11_test_stats.py", log_name="s11_test_stats.log", status_fail="STOPPED (statistics failed)")

    # ---- Part 4: exploratory (validation data only)
    script("s11_exploratory.py", log_name="s11_exploratory.log", status_fail="STOPPED (exploratory failed)")

    Q.write_handoff("FINISHED", started, t_start)
    Q.step("queue", "FINISHED")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
