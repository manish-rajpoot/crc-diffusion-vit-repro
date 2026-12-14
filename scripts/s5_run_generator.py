"""S5 driver: train the generator in segments of 10 epochs, evaluate each segment's last.pt, until 100 epochs.

  python scripts/s5_run_generator.py -c config/amendment1.yaml -o generator.deterministic=false

Each step is a subprocess, one GPU job at a time: scripts/s4_train_generator.py --stop-at-epoch E, then
scripts/s5_eval_checkpoint.py --epoch E. Logs go to logs/s5_*.log; stdout carries one line per segment.
Resumable: rerun the same command; finished segments are skipped (state: logs/s5_driver_state.json) and an
interrupted segment resumes from its verified last.pt. Maintains logs/s5_segments.md and, on every exit
(finished / stopped / failed), overwrites docs/handoff_S5.md.

Stops: the epoch-10 tripwire (label fidelity < 0.30 or FID vs train > 300), any non-finite loss or FID, GPU
temperature above 86 C for 5 minutes in a row (training subprocess is terminated; it resumes from the last epoch
checkpoint), or thermal slowdown in more than 10% of a segment's telemetry samples.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff import ledger, segments  # noqa: E402
from crcdiff.config import load_config  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("-c", "--config", action="append", default=[])
ap.add_argument("-o", "--override", action="append", default=[])
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--segment", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--experiment-id", default="s5_ddpm_128px_e100_seed0")
ap.add_argument("--tripwire-epoch", type=int, default=10)
ap.add_argument("--min-label-fidelity", type=float, default=0.30)
ap.add_argument("--max-fid", type=float, default=300.0)
ap.add_argument("--max-temp", type=float, default=86.0)
ap.add_argument("--hot-seconds", type=float, default=300.0, help="sustained time above --max-temp that stops the run")
ap.add_argument("--max-thermal-frac", type=float, default=0.10)
ap.add_argument("--telemetry-interval", type=float, default=15.0)
ap.add_argument("--continue-after-tripwire", action="store_true")
ap.add_argument("--eval-status", default="Fully executed", help="status label of the evaluation rows")
ap.add_argument("--logs", default="logs")
ap.add_argument("--handoff", default="docs/handoff_S5.md")
a = ap.parse_args()
cfg = load_config(a.config, a.override)
logs = ROOT / a.logs
logs.mkdir(parents=True, exist_ok=True)
cfg_args = [x for c in a.config for x in ("-c", c)] + [x for o in a.override for x in ("-o", o)]
run_args = [*cfg_args, "--epochs", str(a.epochs), "--seed", str(a.seed), "--experiment-id", a.experiment_id]
ledger_path = ROOT / cfg["paths"]["ledger"]
resume_cmd = "python scripts/s5_run_generator.py " + " ".join(cfg_args) + (
    f" --experiment-id {a.experiment_id}" if a.experiment_id != "s5_ddpm_128px_e100_seed0" else "")
driver_log = logs / "s5_driver.log"


def note(msg: str) -> None:
    with driver_log.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def is_throttled(s: dict) -> bool:
    return any(str(s.get(k, "")).strip().lower() == "active" for k in ("hw_thermal_slowdown", "sw_thermal_slowdown"))


def run_monitored(cmd: list[str], log_path: Path, expected_s: float | None) -> dict:
    """Run one GPU subprocess (stdout/stderr to its log) under telemetry; terminate it on a thermal rule."""
    note("start: " + " ".join(cmd))
    t0, abort = time.time(), None
    with log_path.open("a", encoding="utf-8") as lf, Sampler(interval=a.telemetry_interval) as tel:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        n_hot = max(1, int(a.hot_seconds / a.telemetry_interval))
        while proc.poll() is None:
            time.sleep(5)
            smp = list(tel.samples)
            temps = [s.get("temp_c") for s in smp[-n_hot:]]
            if len(temps) == n_hot and all(isinstance(t, float) and t > a.max_temp for t in temps):
                abort = f"GPU above {a.max_temp:g} C for {a.hot_seconds:g} s (last {temps[-1]:g} C)"
            throttled = sum(is_throttled(s) for s in smp)
            if expected_s and throttled * a.telemetry_interval > a.max_thermal_frac * expected_s:
                abort = f"thermal slowdown active for {throttled * a.telemetry_interval:.0f} s (> {a.max_thermal_frac:.0%} of a segment)"
            if abort:
                note("ABORT: " + abort)
                proc.terminate()
                proc.wait(timeout=120)
                break
        smp = list(tel.samples)
    temps = [s["temp_c"] for s in smp if isinstance(s.get("temp_c"), float)]
    known = [s for s in smp if "hw_thermal_slowdown" in s or "sw_thermal_slowdown" in s]
    clocks = [s["clock_gr_mhz"] for s in smp if isinstance(s.get("clock_gr_mhz"), float)]
    telemetry = {"n_samples": len(smp), "max_temp_c": max(temps) if temps else None,
                 "mean_temp_c": round(sum(temps) / len(temps), 1) if temps else None,
                 "mean_clock_mhz": round(sum(clocks) / len(clocks)) if clocks else None,
                 "thermal_slowdown_frac": round(sum(map(is_throttled, known)) / len(known), 4) if known else None}
    out = {"rc": proc.returncode, "seconds": round(time.time() - t0, 1), "telemetry": telemetry, "thermal_abort": abort}
    note(f"end rc={proc.returncode} {json.dumps(out)}")
    return out


def last_json(log_path: Path) -> dict:
    for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {}


expected = {"s": None}


def train_segment(epoch: int) -> dict:
    log_path = logs / f"s5_train_e{epoch:03d}.log"
    cmd = [sys.executable, "scripts/s4_train_generator.py", *run_args, "--stop-at-epoch", str(epoch)]
    out = run_monitored(cmd, log_path, expected["s"])
    if out["rc"] == 0:
        js = last_json(log_path)
        seg = js.get("segment") or {}
        out.update(segment=seg, loss_last=js.get("loss_last"), summary_kind=js.get("kind"))
        if seg.get("seconds") and not js.get("already_done"):
            expected["s"] = seg["seconds"]
    return out


def evaluate(epoch: int) -> dict:
    cmd = [sys.executable, "scripts/s5_eval_checkpoint.py", *run_args, "--epoch", str(epoch), "--status", a.eval_status]
    return run_monitored(cmd, logs / f"s5_eval_e{epoch:03d}.log", None)


def read_eval_row(epoch: int):
    rows = [r for r in ledger.read(ledger_path, kind="evaluation")
            if r["experiment_id"] == f"s5_eval_{a.experiment_id}_e{epoch:03d}"]
    return rows[-1] if rows else None


opts = {"experiment_id": a.experiment_id, "epochs": a.epochs, "segment": a.segment, "tripwire_epoch": a.tripwire_epoch,
        "min_label_fidelity": a.min_label_fidelity, "max_fid": a.max_fid, "max_thermal_frac": a.max_thermal_frac,
        "continue_after_tripwire": a.continue_after_tripwire, "state_path": logs / "s5_driver_state.json",
        "table_path": logs / "s5_segments.md", "handoff_path": ROOT / a.handoff, "ledger_path": ledger_path,
        "handoff_extra": [f"**Resume / rerun:** `{resume_cmd}`. Logs: `{a.logs}/s5_*.log`."]}
try:
    with ledger._locked(logs / "s5_driver", timeout=2):  # single instance: a second driver exits at once
        note(f"driver start {json.dumps({k: str(v) for k, v in opts.items() if k != 'handoff_extra'})}")
        status, reason = segments.drive(opts, train_segment, evaluate, read_eval_row)
        note(f"driver end: {status} {reason}")
except TimeoutError:
    print("another s5_run_generator.py is already running (lock logs/s5_driver.lock); not started")
    sys.exit(2)
sys.exit(0 if status == segments.FINISHED else 1)
