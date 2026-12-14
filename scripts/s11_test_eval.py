"""Gate B sealed tests (S11 Part 3, decisions 56, 64-68): every frozen checkpoint opened on its test set exactly once.

  python scripts/s11_test_eval.py --final

Order = docs/gateB_checkpoints.csv. Before the first test read: the CSV must be committed, equal the list rebuilt from
the ledger, and every file hash must match (scripts/s11_freeze.py logic). Each row goes through
train.final_test_evaluation (started / completed ledger rows; second evaluations refused; checkpoint loaded only through
checkpoint.py and checked against the frozen SHA-256). Resume: rows with a completed row are skipped; a row with a
started but no completed row stops the script (exit 4): it is never evaluated again.
  starc9 -> TCGA-20K (STARC-9 test role), cached 128 px tiles through the validation loader, the checkpoint's own
            normalisation (training-tile statistics), 9 classes.
  crc    -> CRC test split (20 source images) through the CRC validation loader (32 -> 128 bicubic), 4 classes. The
            ImageNet reference A is rebuilt WITHOUT weights (reference_arms.build_reference_architecture) and only its
            ledger-verified project checkpoint is restored.
Per-tile probabilities: float16 .npz in runs/s11_test_predictions (outside Git), path and SHA-256 in the ledger row.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from crcdiff import gate_b, ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.finetune import crc_manifest  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.reference_arms import build_reference_architecture  # noqa: E402
from crcdiff.train import final_test_evaluation, starc9_test_loader  # noqa: E402
from s11_freeze import committed  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
CSV = ROOT / "docs" / "gateB_checkpoints.csv"
STARC9_FILES = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s11.yaml")]
CRC_FILES = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s9.yaml")]
ROLE_NAME = {"starc9": "starc9_test_tcga20k", "crc": "crc_test"}
DANGLING = 4


def freeze_ok() -> list[dict]:
    if not CSV.exists() or not committed():
        raise SystemExit("docs/gateB_checkpoints.csv is missing or not committed: no test read")
    rows = gate_b.read_csv(CSV)
    if rows != gate_b.build_rows(LEDGER, ROOT):
        raise SystemExit("freeze list differs from the ledger: no test read")
    problems = gate_b.check_rows(rows, LEDGER, ROOT)
    if problems:
        raise SystemExit("freeze check failed: " + "; ".join(problems))
    return rows


def status_of(eid: str) -> str | None:
    st = [r["status"] for r in ledger.read(LEDGER, kind="final_test_eval") if r["experiment_id"] == eid]
    return "completed" if "completed" in st else ("started" if st else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="required: opens the sealed test sets")
    ap.add_argument("--cpu-threads", type=int, default=2)
    a = ap.parse_args()
    if not a.final:
        raise SystemExit("the test sets are sealed: pass --final")
    require_cuda()
    torch.set_num_threads(a.cpu_threads)
    rows = freeze_ok()
    s_cfg, c_cfg = load_config(STARC9_FILES), load_config(CRC_FILES)
    pred_dir = s_cfg["s11"]["gate_b"]["predictions_dir"]
    for c in (s_cfg, c_cfg):
        if (c["train"]["eval_batch_size"], c["train"]["amp_dtype"]) != (512, "bfloat16"):
            raise SystemExit("evaluation settings differ from the validation evaluations")
    mpath = manifest_path(s_cfg, ["train", "val", "test"], ROOT)
    s_rows, s_hash = read_manifest(mpath), {"starc9": sha256_file(mpath)}
    c_rows, c_sha = crc_manifest(c_cfg, ROOT)
    loaders = {"starc9": gate_b.cached(starc9_test_loader(s_rows, ROOT)),
               "crc": gate_b.cached(gate_b.crc_test_loader(c_cfg, ROOT, c_rows))}
    hashes = {"starc9": s_hash, "crc": {"crc_histo": c_sha}}
    n_s, n_c = len(s_cfg["starc9"]["classes"]), len(c_cfg["crc_histo"]["classes"])
    res = c_cfg["rq2"]["input_resize"]["to"]
    done = skipped = 0
    for i, r in enumerate(rows, 1):
        eid, role = r["experiment_id"], r["role"]
        st = status_of(eid)
        if st == "completed":
            skipped += 1
            continue
        if st == "started":
            print(f"STOP: {eid} has a started test row without completion; it is never evaluated again", flush=True)
            sys.exit(DANGLING)
        if role == "starc9":
            cfg, classes = s_cfg, s_cfg["starc9"]["classes"]
            build = lambda: build_vit(s_cfg["model"]["vit"], n_s, s_cfg["image"]["resolution"], 0)  # noqa: E731
        else:
            cfg, classes = c_cfg, c_cfg["crc_histo"]["classes"]
            if r["arm"] == "imagenet_reference":
                build = lambda: build_reference_architecture(c_cfg["rq2"]["reference"], n_c, res)  # noqa: E731
            else:
                build = lambda: build_vit(c_cfg["model"]["vit"], n_c, res, 0)  # noqa: E731
        t0 = time.time()
        out = final_test_evaluation(
            cfg, eid, s_rows if role == "starc9" else c_rows, hashes[role], ROOT, final=True,
            expected_sha256=r["sha256"], test_role=ROLE_NAME[role], build_model=build, load_test=loaders[role],
            class_names=classes, predictions_dir=pred_dir,
            extra_row={"gate_b": {"freeze_row": i, "role": role, "arm": r["arm"], "lambda_or_fraction": r["lambda_or_fraction"],
                                  "lr": r["lr"], "seed": int(r["seed"]), "final_step": int(r["final_step"]),
                                  "external_reference": r["arm"] == "imagenet_reference"}})
        done += 1
        m = out["metrics"]
        print(f"{time.strftime('%H:%M:%S')} [{i}/72] {eid} ({ROLE_NAME[role]}, n={out['counts'][ROLE_NAME[role]]}): "
              f"macro-F1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    print(f"Gate B: {done} evaluated now, {skipped} already completed", flush=True)


if __name__ == "__main__":
    main()
