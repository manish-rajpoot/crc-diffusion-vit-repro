"""Segmented generator run (S5, decisions 21-22): train a segment -> evaluate it -> next, one GPU job at a time.

The loop itself is here, with the two GPU steps injected (``train_segment(epoch)`` and ``evaluate(epoch)``), so
the bookkeeping is testable on a toy run; ``scripts/s5_run_generator.py`` supplies subprocess implementations.

- Resumable: finished segments are kept in a JSON state file and skipped on a rerun.
- Maintains the segment table (markdown) after every segment.
- Stops on: the tripwire at ``tripwire_epoch`` (label fidelity / FID), any non-finite loss or FID, a thermal
  rule, or an error. On every exit (finished / stopped / failed) it overwrites the handoff file.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from . import ledger

FINISHED, STOPPED, FAILED = "finished", "stopped by tripwire", "failed"


class Stop(Exception):
    """End the run with ``status`` (STOPPED or FAILED) and ``reason``."""

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "segments": {}}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _f(v, nd=2) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def segment_record(epoch: int, train: dict, ev: dict | None) -> dict:
    """One table row from a training result and its evaluation ledger row."""
    tel = train.get("telemetry") or {}
    rec = {"epoch": epoch, "train_seconds": train.get("seconds"), "img_per_s": (train.get("segment") or {}).get("img_per_s"),
           "peak_vram_gib": (train.get("segment") or {}).get("peak_vram_gib"), "max_temp_c": tel.get("max_temp_c"),
           "thermal_slowdown_frac": tel.get("thermal_slowdown_frac"), "loss_last": train.get("loss_last")}
    if ev:
        m = ev["metrics"]
        fid, mem = m["fid"], m["memorisation"]
        rec.update(label_fidelity=m["label_fidelity"]["accuracy"], fid_train=fid["synthetic_vs_real_train"]["fid"],
                   fid_ref_same_n=[v for k, v in fid.items() if k.endswith("_same_n_vs_real_train")][0]["fid"],
                   nn_median_syn=mem["median_nn_dist_synthetic_to_train"], nn_median_real=mem["median_nn_dist_real_heldout_to_train"],
                   frac_below_p01=mem["frac_synthetic_below_real_p01"], eval_seconds=ev.get("_seconds", m.get("seconds")),
                   checkpoint_sha256=ev["generator_checkpoint_sha256"], all_losses_finite=m.get("all_losses_finite", True))
        ev_max = (ev.get("_telemetry") or {}).get("max_temp_c")
        if ev_max is not None and (rec["max_temp_c"] is None or ev_max > rec["max_temp_c"]):
            rec["max_temp_c"] = ev_max
    rec["seconds"] = round(sum(x for x in (rec.get("train_seconds"), rec.get("eval_seconds")) if x), 1)
    return rec


def table(records: list[dict]) -> str:
    head = ("| epoch | label fidelity | FID vs train | real-vs-real FID (same n) | NN median syn / real | syn < real p1 "
            "| max GPU C | thermal slowdown | img/s | seconds |\n|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for r in records:
        ts = r.get("thermal_slowdown_frac")
        flag = "n/a" if ts is None else (f"yes ({ts:.0%})" if ts > 0 else "no")
        nn = "-" if r.get("nn_median_syn") is None else f"{r['nn_median_syn']:.2f} / {r['nn_median_real']:.2f}"
        rows.append(f"| {r['epoch']} | {_f(r.get('label_fidelity'), 3)} | {_f(r.get('fid_train'), 1)} | "
                    f"{_f(r.get('fid_ref_same_n'), 1)} | {nn} | {_f(r.get('frac_below_p01'), 3)} | {_f(r.get('max_temp_c'), 0)} | "
                    f"{flag} | {_f(r.get('img_per_s'), 1)} | {_f(r.get('seconds'), 0)} |")
    return head + "\n".join(rows) + "\n"


def write_table(path: Path, records: list[dict], experiment_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# S5 generator segments: {experiment_id}\n\nWritten by scripts/s5_run_generator.py after every "
                    f"segment. Quality numbers are periodic checks (1,000 images), not results.\n\n" + table(records),
                    encoding="utf-8")


def tripwire(rec: dict, opts: dict) -> str | None:
    """Reason to stop after this segment, or None."""
    vals = [rec.get(k) for k in ("loss_last", "fid_train", "fid_ref_same_n", "label_fidelity")]
    if not rec.get("all_losses_finite", True) or any(isinstance(v, float) and not math.isfinite(v) for v in vals):
        return f"non-finite loss or metric at epoch {rec['epoch']}"
    if rec["epoch"] == opts["tripwire_epoch"]:
        if rec["label_fidelity"] < opts["min_label_fidelity"]:
            return f"label fidelity {rec['label_fidelity']:.3f} < {opts['min_label_fidelity']} at epoch {rec['epoch']}"
        if rec["fid_train"] > opts["max_fid"]:
            return f"FID vs train {rec['fid_train']:.1f} > {opts['max_fid']} at epoch {rec['epoch']}"
    return None


def thermal_reason(rec: dict, opts: dict) -> str | None:
    ts = rec.get("thermal_slowdown_frac")
    if ts is not None and ts > opts["max_thermal_frac"]:
        return f"thermal slowdown active in {ts:.0%} of segment {rec['epoch']} (limit {opts['max_thermal_frac']:.0%})"
    return None


def write_handoff(path: Path, status: str, reason: str, records: list[dict], opts: dict, state: dict, ledger_path: Path,
                  extra_lines: list[str] | None = None) -> None:
    try:
        v = ledger.verify_chain(ledger_path)
        chain = f"verify_chain PASS, {v['rows']} rows, head `{v['head_hash']}`"
    except Exception as e:  # report, never hide
        chain = f"verify_chain FAILED: {e}"
    total = sum(r.get("seconds") or 0 for r in records)
    sha = [f"e{r['epoch']} `{r['checkpoint_sha256'][:16]}`" for r in records if r.get("checkpoint_sha256")]
    final = [r for r in ledger.read(ledger_path, kind="generator") if r["experiment_id"] == opts["experiment_id"]]
    lines = [
        "# Handoff S5 (final; written by scripts/s5_run_generator.py)", "",
        f"**STATUS: {status}**" + (f" - {reason}" if reason else ""), "",
        f"Run `{opts['experiment_id']}` ({opts['epochs']} epochs, segments of {opts['segment']}); started "
        f"{state.get('started')}, ended {time.strftime('%Y-%m-%d %H:%M:%S')}.", "",
        table(records),
        f"**Total GPU time (train + eval):** {total / 3600:.2f} h.", "",
        f"**Ledger:** {chain}.", "",
        "**last.pt SHA-256 per epoch (16 hex):** " + (", ".join(sha) or "none") + ".",
        f"**final.pt:** `{final[-1]['final_checkpoint_sha256']}`." if final else "**final.pt:** not written (run not finished).",
        "", *(extra_lines or []), "",
        "**Open questions**",
        "1. Review table and grids (`runs/s5_eval/`) before the pool and guidance comparison (decision 23).",
        "2. Extend beyond 100 epochs? `last.pt` is kept; a new `generator.epochs` changes the config hash (needs a decision).",
        "3. Commit this handoff and the table (logs/ is git-ignored)?",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def drive(opts: dict, train_segment, evaluate, read_eval_row, out=print) -> tuple[str, str]:
    """Run (or resume) the segment loop. ``opts`` keys: experiment_id, epochs, segment, tripwire_epoch,
    min_label_fidelity, max_fid, max_thermal_frac, state_path, table_path, handoff_path, ledger_path.

    ``train_segment(epoch)`` -> dict(rc, seconds, telemetry, segment, loss_last, thermal_abort);
    ``evaluate(epoch)`` -> dict(rc, seconds, telemetry); ``read_eval_row(epoch)`` -> ledger row or None.
    Returns (status, reason); the handoff is written in every case.
    """
    state_path, ledger_path = Path(opts["state_path"]), Path(opts["ledger_path"])
    state = _load_state(state_path)
    status, reason = FINISHED, ""
    try:
        if state.get("blocked") and not opts.get("continue_after_tripwire"):
            raise Stop(STOPPED, f"{state['blocked']} (earlier tripwire; rerun with --continue-after-tripwire to go on)")
        for epoch in range(opts["segment"], opts["epochs"] + 1, opts["segment"]):
            key = str(epoch)
            if state["segments"].get(key, {}).get("done"):
                continue
            seg = state["segments"].get(key, {})
            if not seg.get("train"):  # (a rerun of the training script for a reached epoch is a no-op anyway)
                tr = train_segment(epoch)
                if tr.get("thermal_abort"):
                    raise Stop(STOPPED, f"thermal: {tr['thermal_abort']} (segment ending at epoch {epoch} interrupted)")
                if tr["rc"] == 3:
                    raise Stop(STOPPED, f"non-finite training loss in the segment ending at epoch {epoch}")
                if tr["rc"] != 0:
                    raise Stop(FAILED, f"training segment ending at epoch {epoch} exited with code {tr['rc']}")
                seg["train"] = tr
                state["segments"][key] = seg
                _save_state(state_path, state)
                th = thermal_reason(segment_record(epoch, tr, None), opts)
                if th:  # not marked done: a rerun evaluates this checkpoint, then continues
                    seg["record"] = segment_record(epoch, tr, None)
                    _save_state(state_path, state)
                    raise Stop(STOPPED, f"thermal: {th}")
            row = read_eval_row(epoch)
            if row is None:
                ev = evaluate(epoch)
                if ev["rc"] != 0:
                    raise Stop(FAILED, f"evaluation of epoch {epoch} exited with code {ev['rc']}")
                row = read_eval_row(epoch)
                if row is None:
                    raise Stop(FAILED, f"evaluation of epoch {epoch} wrote no ledger row")
                row = {**row, "_seconds": ev.get("seconds"), "_telemetry": ev.get("telemetry")}
            rec = segment_record(epoch, seg["train"], row)
            seg["record"], seg["done"] = rec, True
            _save_state(state_path, state)
            write_table(Path(opts["table_path"]), _records(state), opts["experiment_id"])
            trip = tripwire(rec, opts)
            out(f"epoch {epoch}/{opts['epochs']}: label fidelity {_f(rec.get('label_fidelity'), 3)}, FID {_f(rec.get('fid_train'), 1)} "
                f"(ref {_f(rec.get('fid_ref_same_n'), 1)}), max {_f(rec.get('max_temp_c'), 0)} C, {_f(rec.get('seconds'), 0)} s"
                + (f" -> STOP: {trip}" if trip else ""))
            if trip:
                state["blocked"] = trip
                _save_state(state_path, state)
                raise Stop(STOPPED, trip)
    except Stop as s:
        status, reason = s.status, s.reason
    except Exception as e:  # anything unexpected: report as failed, with the reason
        status, reason = FAILED, f"{type(e).__name__}: {e}"
    state["ended"], state["status"], state["reason"] = time.strftime("%Y-%m-%d %H:%M:%S"), status, reason
    _save_state(state_path, state)
    records = _records(state)
    write_table(Path(opts["table_path"]), records, opts["experiment_id"])
    write_handoff(Path(opts["handoff_path"]), status, reason, records, opts, state, ledger_path, opts.get("handoff_extra"))
    if status != FINISHED:
        out(f"{status}: {reason}")
    return status, reason


def _records(state: dict) -> list[dict]:
    return [s["record"] for _, s in sorted(state["segments"].items(), key=lambda kv: int(kv[0])) if s.get("record")]
