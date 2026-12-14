"""Train one ViT-B/16 classifier from random init on the cached STARC-9 tiles (validation only),
or run the sealed final test evaluation of an already trained model.

  python scripts/s3_train_classifier.py -c config/amendment1.yaml -c config/baselines_s3.yaml --arm classical --lr 1e-4 --seed 0

Test-set seal: the test role is read only with an explicit --final, which evaluates the
FINAL-step checkpoint of the completed run (decision 16) once and logs it in the ledger. Without
--final nothing in this script can touch the test tiles.
Resume: run the same command again; the run continues from its own verified checkpoint.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import final_test_evaluation, train_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=["none", "classical"])
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cpu-threads", type=int, default=2, help="torch CPU threads (laptop: CPU heat throttles the GPU)")
ap.add_argument("--final", action="store_true", help="evaluate the final-step checkpoint on the sealed test set (once)")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
cfg["train"]["augmentation"]["kind"], cfg["train"]["lr"], cfg["seed"] = a.arm, a.lr, a.seed
require_cuda()
torch.set_num_threads(a.cpu_threads)  # execution only; recorded in the ledger row, not in the config hash

experiment_id = f"s3_vit_b16_{cfg['image']['resolution']}px_{a.arm}_lr{a.lr:g}_seed{a.seed}"
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
rows = read_manifest(mpath)  # verified against its .sha256 sidecar
hashes = {"starc9": sha256_file(mpath)}

if a.final:
    row = final_test_evaluation(cfg, experiment_id, rows, hashes, ROOT, final=True)
    print(json.dumps({"experiment_id": experiment_id, "final_test": row["metrics"]}))
    sys.exit(0)

train = load_tiles(rows_for_role(rows, "train"), ROOT)
val = load_tiles(rows_for_role(rows, cfg["train"]["eval_role"]), ROOT)
print(f"{experiment_id}: train {tuple(train[0].shape)} val {tuple(val[0].shape)} manifest {hashes['starc9'][:12]}", flush=True)
with Sampler(interval=30.0) as tel:
    row = train_run(cfg, experiment_id, train, val, hashes, ROOT, log=lambda s: print(s, flush=True), telemetry=tel)
best = row["metrics"]["best"]
print(json.dumps({"experiment_id": experiment_id, "best_step": row["metrics"]["best_step"],
                  "val_macro_f1": best["macro_f1"], "val_accuracy": best["accuracy"], "duration_s": row["duration_s"]}))
