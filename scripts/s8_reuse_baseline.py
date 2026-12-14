"""S8 Part 1: register an S3 seed-0 baseline as an RQ1 arm when its best step is the final step (decision 16).

  python scripts/s8_reuse_baseline.py --experiment s3_vit_b16_128px_classical_lr0.0001_seed0

Checks (refuses otherwise): the completed S3 run row exists; best_step == total steps == last history step; best.pt's
SHA-256 equals the row's checkpoint_sha256 and is ledger-registered under the run's experiment/config. Then copies
best.pt to final.pt (same bytes, so the same registered hash) and appends an ``annotation`` row recording that final.pt
is the final-step checkpoint. Idempotent. Reads no data at all (the test set stays sealed).
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff import ledger  # noqa: E402
from crcdiff.manifest import sha256_file  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"


def reuse(eid: str, total_steps: int = 22500) -> dict:
    runs = [r for r in ledger.read(LEDGER, kind="run") if r["experiment_id"] == eid and r["status"] == "Fully executed"]
    if len(runs) != 1:
        raise SystemExit(f"{eid}: expected exactly one completed run row, found {len(runs)}")
    run = runs[0]
    m = run["metrics"]
    if not (m["best_step"] == total_steps == m["history"][-1]["step"] == run["counts"]["optimizer_steps"]):
        raise SystemExit(f"{eid}: best step {m['best_step']} is not the final step {total_steps}; re-run instead")
    d = ROOT / "runs" / "checkpoints" / eid
    best, final = d / "best.pt", d / "final.pt"
    sha = sha256_file(best)
    if sha != run["checkpoint_sha256"]:
        raise SystemExit(f"{eid}: best.pt hash {sha} != run row {run['checkpoint_sha256']}")
    cks = [c for c in ledger.read(LEDGER, kind="checkpoint") if c["checkpoint_sha256"] == sha]
    if not any(c["experiment_id"] == eid and c["config_hash"] == run["config_hash"] and c["step"] == total_steps
               for c in cks):
        raise SystemExit(f"{eid}: best.pt is not registered at step {total_steps} under the run's config hash")
    if not final.exists():
        tmp = final.with_name("final.pt.tmp")
        shutil.copyfile(best, tmp)
        tmp.replace(final)
    if sha256_file(final) != sha:
        raise SystemExit(f"{eid}: final.pt does not equal best.pt")
    prior = [a for a in ledger.read(LEDGER, kind="annotation")
             if a["refers_to_experiment_id"] == eid and a.get("final_checkpoint_sha256") == sha]
    if prior:
        return prior[-1]
    return ledger.append(LEDGER, {
        "refers_to_experiment_id": eid, "refers_to_row": {"kind": "run", "time": run["time"]},
        "final_checkpoint_sha256": sha, "final_checkpoint_path": final.relative_to(ROOT).as_posix(),
        "s8_role": "seed-0 RQ1 arm reused from S3 (decision 36)",
        "note": (f"S8 Part 1: best step = final step = {total_steps}, so best.pt is the final-step checkpoint required by "
                 "decision 16. final.pt is a byte copy of best.pt (same SHA-256, registered in the ledger under this run's "
                 "experiment ID and config hash). The run row predates the final_checkpoint_sha256 field (pre-S4). The "
                 "recipe equals the S8 recipe; today's config hash differs only by keys added later (generator section, "
                 "train.deterministic=false, which is how S3 ran)."),
        **ledger.git_state(ROOT)}, kind="annotation")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    a = ap.parse_args()
    row = reuse(a.experiment)
    print(f"{a.experiment}: final.pt registered as the final-step checkpoint {row['final_checkpoint_sha256'][:16]}")
