"""S6 sampler/guidance sweep bookkeeping (decision 25): configuration grid, resume, table and handoff.

The GPU work for one configuration is injected (``evaluate(steps, guidance)``), so the loop is testable on a toy;
``scripts/s6_sweep.py`` supplies the real implementation. No selection rule is applied here: the table is a
report, and decision 25 is applied in review.

- Resumable: a configuration whose ``evaluation`` ledger row exists (``read_row``) is skipped.
- After every configuration the markdown table is rewritten; on every exit (finished / stopped / failed) the
  handoff file is overwritten.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from . import ledger

FINISHED, STOPPED, FAILED = "finished", "stopped", "failed"


class Stop(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


def grid(steps_list, guidance_list) -> list[tuple[int, float]]:
    """All (DDIM steps, guidance) pairs, steps-major, in the given order."""
    return [(int(s), float(w)) for s in steps_list for w in guidance_list]


def config_id(generator_id: str, steps: int, guidance: float) -> str:
    return f"s6_sweep_{generator_id}_ddim{int(steps)}_w{float(guidance):.2f}"


def _same_n(fid: dict, suffix: str):
    v = [x for k, x in fid.items() if k.endswith(suffix)]
    return v[0]["fid"] if v else None


def record(row: dict) -> dict:
    """One table row from an ``evaluation`` ledger row written by the sweep."""
    m = row["metrics"]
    fid, mem, smp, lf = m["fid"], m["memorisation"], m["sampling"], m["label_fidelity"]
    ref = row["reference_set"]  # the validation role of the config (named in the row, not here)
    tel = m.get("telemetry") or {}
    return {"steps": smp["steps"], "guidance": smp["guidance"], "label_fidelity": lf["accuracy"], "ref": ref, "n": smp["n"],
            "per_class": lf["per_class_accuracy"], "fid_train": fid["synthetic_vs_real_train"]["fid"],
            "fid_ref": fid[f"synthetic_vs_real_{ref}"]["fid"], "floor_train": _same_n(fid, "_same_n_vs_real_train"),
            "floor_ref": _same_n(fid, f"_same_n_vs_real_{ref}"),
            "nn_syn": mem["median_nn_dist_synthetic_to_train"], "nn_real": mem["median_nn_dist_real_heldout_to_train"],
            "below_p01": mem["frac_synthetic_below_real_p01"], "sample_s": smp["seconds"],
            "img_per_s": round(smp["n"] / smp["seconds"], 2) if smp.get("seconds") else None,
            "seconds": m.get("seconds"), "max_temp_c": tel.get("max_temp_c"),
            "thermal_frac": tel.get("thermal_slowdown_frac"), "peak_vram_gib": m.get("peak_vram_gib"),
            "experiment_id": row["experiment_id"]}


def _f(v, nd=2) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _thermal(r) -> str:
    ts = r.get("thermal_frac")
    return "n/a" if ts is None else (f"yes ({ts:.0%})" if ts > 0 else "no")


def table(records: list[dict], classes=None) -> str:
    head = ("| DDIM steps | guidance | label fidelity | FID vs train | FID vs val | floor train / val (same n) "
            "| NN median syn / real | syn < real p1 | sampling s | img/s | max GPU C | thermal slowdown | peak VRAM GiB "
            "| per-class label fidelity |\n" + "|---" * 14 + "|\n")
    rows = []
    for r in records:
        pc = " ".join(f"{c} {v:.2f}" for c, v in (r.get("per_class") or {}).items() if v is not None)
        rows.append(f"| {r['steps']} | {r['guidance']:.1f} | {_f(r['label_fidelity'], 3)} | {_f(r['fid_train'], 1)} | "
                    f"{_f(r['fid_ref'], 1)} | {_f(r['floor_train'], 1)} / {_f(r['floor_ref'], 1)} | "
                    f"{_f(r['nn_syn'])} / {_f(r['nn_real'])} | {_f(r['below_p01'], 3)} | {_f(r['sample_s'], 0)} | "
                    f"{_f(r['img_per_s'], 1)} | {_f(r['max_temp_c'], 0)} | {_thermal(r)} | {_f(r['peak_vram_gib'], 2)} | {pc} |")
    return head + "\n".join(rows) + "\n"


def write_table(path: Path, records: list[dict], generator_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# S6 sampler/guidance sweep: {generator_id} (final.pt, EMA)\n\nWritten by scripts/s6_sweep.py "
                    "after every configuration (n images per configuration in each row); checks, not results. val = the validation role "
                    f"({records[0]['ref'] if records else '-'}). No selection rule "
                    "is applied here (decision 25 is applied in review).\n\n" + table(records), encoding="utf-8")


def compact_table(records: list[dict]) -> str:
    head = "|steps|w|label fid.|FID train|FID val|NN syn/real|<p1|sample s|max C|\n|---|---|---|---|---|---|---|---|---|\n"
    return head + "\n".join(
        f"|{r['steps']}|{r['guidance']:.1f}|{_f(r['label_fidelity'], 3)}|{_f(r['fid_train'], 1)}|{_f(r['fid_ref'], 1)}|"
        f"{_f(r['nn_syn'])}/{_f(r['nn_real'])}|{_f(r['below_p01'], 3)}|{_f(r['sample_s'], 0)}|{_f(r['max_temp_c'], 0)}|"
        for r in records) + "\n"


def write_handoff(path: Path, status: str, reason: str, records: list[dict], opts: dict, started: str,
                  total_s: float) -> None:
    try:
        v = ledger.verify_chain(opts["ledger_path"])
        chain = f"verify_chain PASS, {v['rows']} rows, head `{v['head_hash']}`"
    except Exception as e:  # report, never hide
        chain = f"verify_chain FAILED: {e}"
    floors = sorted({(_f(r["floor_train"], 1), _f(r["floor_ref"], 1)) for r in records})
    n_cfg = len(opts["configs"])
    lines = [
        "# Handoff S6 (final; written by scripts/s6_sweep.py)", "",
        f"**STATUS: {status}**" + (f" - {reason}" if reason else ""), "",
        f"Sweep of `{opts['generator_id']}` final.pt (EMA), {len(records)}/{n_cfg} configurations, n = {sorted({r['n'] for r in records}) or '-'} images each; "
        f"started {started}, ended {time.strftime('%Y-%m-%d %H:%M:%S')}. Not results; no selection rule applied.", "",
        compact_table(records),
        "Real-vs-real floor at the same n (train / val): " + (", ".join(f"{a} / {b}" for a, b in floors) or "-") + ".",
        f"Per-class fidelity and confusion matrices: `{opts['table_name']}` and the ledger rows.", "",
        f"**Total time:** {total_s / 3600:.2f} h. **Ledger:** {chain}.", "",
        f"**Resume:** `{opts['resume_cmd']}`", "",
        "**Open questions**",
        "1. Apply decision 25 to this table in review (FID vs the validation set, label fidelity >= 0.60, <p1 <= 0.02).",
        "2. If no configuration passes: extend training, filtered pool (amendment) or pool as is (decision 25).",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def thermal_reason(rec: dict, max_frac: float) -> str | None:
    ts = rec.get("thermal_frac")
    if ts is not None and ts > max_frac:
        return (f"thermal slowdown active in {ts:.0%} of configuration ddim{rec['steps']} w{rec['guidance']:.1f} "
                f"(limit {max_frac:.0%})")
    return None


def drive(opts: dict, evaluate, read_row, out=print) -> tuple[str, str]:
    """Run (or resume) the sweep. ``opts``: generator_id, configs [(steps, guidance)], table_path, handoff_path,
    table_name, ledger_path, resume_cmd, max_thermal_frac.

    ``read_row(steps, guidance)`` -> the configuration's ledger row or None (then it is evaluated);
    ``evaluate(steps, guidance)`` writes that row (it may raise ``Stop``). Returns (status, reason).
    """
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    records, status, reason = [], FINISHED, ""
    try:
        for steps, guidance in opts["configs"]:
            row = read_row(steps, guidance)
            fresh = row is None
            if fresh:
                evaluate(steps, guidance)
                row = read_row(steps, guidance)
                if row is None:
                    raise Stop(FAILED, f"ddim{steps} w{guidance:.1f} wrote no ledger row")
            rec = record(row)
            records.append(rec)
            write_table(Path(opts["table_path"]), records, opts["generator_id"])
            vals = [rec[k] for k in ("label_fidelity", "fid_train", "fid_ref")]
            bad = any(not (isinstance(v, (int, float)) and math.isfinite(v)) for v in vals)
            out(f"ddim {steps} w {guidance:.1f}: " + ("already done (ledger), " if not fresh else "")
                + f"label fidelity {_f(rec['label_fidelity'], 3)}, FID train {_f(rec['fid_train'], 1)}, "
                f"FID val {_f(rec['fid_ref'], 1)}, <p1 {_f(rec['below_p01'], 3)}, "
                f"sampling {_f(rec['sample_s'], 0)} s, max {_f(rec['max_temp_c'], 0)} C")
            if bad:
                raise Stop(FAILED, f"non-finite metric at ddim{steps} w{guidance:.1f}")
            th = thermal_reason(rec, opts["max_thermal_frac"]) if fresh else None
            if th:
                raise Stop(STOPPED, f"thermal: {th}")
    except Stop as s:
        status, reason = s.status, s.reason
    except Exception as e:  # report as failed, with the reason
        status, reason = FAILED, f"{type(e).__name__}: {e}"
    if records:
        write_table(Path(opts["table_path"]), records, opts["generator_id"])
    total = sum(r.get("seconds") or 0 for r in records)  # summed over configurations, including resumed ones
    write_handoff(Path(opts["handoff_path"]), status, reason, records, opts, started, max(total, 0.0))
    if status != FINISHED:
        out(f"{status}: {reason}")
    return status, reason
