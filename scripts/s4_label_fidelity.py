"""Label fidelity: classify synthetic images with the real-data classical-augmentation baseline from S3.

  python scripts/s4_label_fidelity.py -c config/amendment1.yaml -c config/baselines_s3.yaml --pool runs/synthetic/<pool_id>/manifest.csv

The classifier (default: S3 classical augmentation, lr 1e-4, seed 0, whose best-validation step is its final
step, 22,500) is loaded through checkpoint.py and verified against its ledger row. Per-class accuracy on the
synthetic pool is reported next to the same classifier's per-class accuracy on the real validation tiles
(Stanford-small). The test role is never read.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff import checkpoint, ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.train import _normaliser, experiment_paths, predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True, help="synthetic pool manifest (from s4_sample.py)")
ap.add_argument("--classifier-id", default="s3_vit_b16_128px_classical_lr0.0001_seed0")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
dev = require_cuda()
torch.set_num_threads(2)
classes = cfg["starc9"]["classes"]
paths = experiment_paths(cfg, a.classifier_id, ROOT)
runs = [r for r in ledger.read(paths["ledger"], kind="run") if r["experiment_id"] == a.classifier_id]
if not runs:
    sys.exit(f"{a.classifier_id}: no run row in the ledger")
run = runs[-1]
ck = checkpoint.load_checkpoint(paths["best"], experiment_id=a.classifier_id, config_hash=run["config_hash"],
                                ledger_path=paths["ledger"])
if ck["sha256"] != run["checkpoint_sha256"]:
    sys.exit("best.pt is not the checkpoint recorded by the classifier's run row")
model = build_vit(cfg["model"]["vit"], len(classes), cfg["image"]["resolution"], cfg["seed"])
checkpoint.restore(model, ck["state"]["model"])
model.to(dev).eval()
norm = _normaliser(ck["state"]["mean"], ck["state"]["std"], dev)
tcfg = cfg["train"]


def per_class_accuracy(x, y):
    pred = predict(model, x, norm, tcfg["eval_batch_size"], tcfg["amp_dtype"]).argmax(1)
    y = y.to(dev)
    acc = {classes[c]: round(float((pred[y == c] == c).float().mean()), 4) for c in range(len(classes)) if (y == c).any()}
    return {"accuracy": round(float((pred == y).float().mean()), 4), "per_class_accuracy": acc, "n": len(y),
            "n_per_class": {classes[c]: int((y == c).sum()) for c in range(len(classes))},
            "confusion": torch.bincount(y * len(classes) + pred, minlength=len(classes) ** 2).view(len(classes), -1).tolist()}


pool_path = Path(a.pool)
pool_rows = read_manifest(pool_path)
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
val_rows = rows_for_role(read_manifest(mpath), cfg["train"]["eval_role"])
syn = per_class_accuracy(*load_tiles(pool_rows, ROOT))
real = per_class_accuracy(*load_tiles(val_rows, ROOT))
gen_sha = {r["generator_checkpoint_sha256"] for r in pool_rows}
metrics = {"synthetic": syn, "real_val": real, "classifier_best_step": run["metrics"]["best_step"],
           "classifier_total_steps": run["counts"]["optimizer_steps"]}
ledger.append(paths["ledger"], {
    "experiment_id": f"label_fidelity_{pool_rows[0]['generator_experiment_id']}_{pool_path.parent.name}",
    "status": "Smoke-tested", "config_hash": run["config_hash"],
    "manifest_hashes": {"starc9": sha256_file(mpath), "synthetic_pool": sha256_file(pool_path)}, "metrics": metrics,
    "classifier_experiment_id": a.classifier_id, "classifier_checkpoint_sha256": ck["sha256"],
    "generator_checkpoint_sha256": sorted(gen_sha), "external_evaluation_tool": False, "test_evaluated": False,
    **ledger.git_state(ROOT)}, kind="evaluation")
print(json.dumps({"classifier": a.classifier_id, "classifier_best_step": metrics["classifier_best_step"],
                  "synthetic_accuracy": syn["accuracy"], "real_val_accuracy": real["accuracy"],
                  "per_class": {c: [syn["per_class_accuracy"].get(c), real["per_class_accuracy"].get(c)] for c in classes},
                  "n_synthetic": syn["n"], "n_real_val": real["n"]}))
