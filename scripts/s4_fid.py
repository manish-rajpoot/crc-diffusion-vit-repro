"""FID of a synthetic pool against (a) the real training subset and (b) real Stanford-small tiles.

  python scripts/s4_fid.py -c config/amendment1.yaml --pool runs/synthetic/<pool_id>/manifest.csv

Uses the EXTERNAL evaluation tool (pretrained FID Inception, crcdiff.evaluation_tools): every ledger row
written here has external_evaluation_tool=true. The sealed test tiles (TCGA) are never read; the real
sides are the manifest roles train and val only. Real-vs-real references (train vs all Stanford-small, and
a Stanford-small sample of the synthetic n vs train, review F4) and the nearest-neighbour memorisation check
(review F5) are reported alongside. n per side is recorded with every value.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff import evaluation_tools as et  # noqa: E402
from crcdiff import ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True, help="synthetic pool manifest (from s4_sample.py)")
ap.add_argument("--batch-size", type=int, default=200)
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
torch.set_num_threads(2)
model, weights = et.inception()
pool_path = Path(a.pool)
pool_rows = read_manifest(pool_path)
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
rows = read_manifest(mpath)
sides = {"synthetic": pool_rows, "real_train": rows_for_role(rows, "train"),
         "real_stanford_small": rows_for_role(rows, cfg["train"]["eval_role"])}
assert cfg["starc9"]["roles"][cfg["train"]["eval_role"]] == "stanford_small"
feats = {k: et.features(model, load_tiles(v, ROOT)[0], a.batch_size) for k, v in sides.items()}
out = et.fid_report(feats["synthetic"], feats["real_train"], feats["real_stanford_small"], "stanford_small", seed=0)  # incl. same-n reference (F4)
ref = feats["real_stanford_small"][et.same_n_subsample(len(feats["real_stanford_small"]), len(feats["synthetic"]), 0,
                                                       feats["synthetic"].device)]
memorisation = et.memorisation_check(feats["synthetic"], ref, feats["real_train"])  # review F5
ledger.append(ROOT / cfg["paths"]["ledger"], {
    "experiment_id": f"fid_{pool_path.parent.name}", "status": "Smoke-tested", "config_hash": config_hash(cfg),
    "manifest_hashes": {"starc9": sha256_file(mpath), "synthetic_pool": sha256_file(pool_path)}, "metrics": {**out, "memorisation": memorisation},
    "evaluation_network": weights, "generator_checkpoint_sha256": sorted({r["generator_checkpoint_sha256"] for r in pool_rows}),
    "external_evaluation_tool": True, "test_evaluated": False, **ledger.git_state(ROOT)}, kind="evaluation")
print(json.dumps({"pool": pool_path.parent.name, **{k: {"fid": round(v["fid"], 2), "n": [v["n_a"], v["n_b"]]}
                                                     for k, v in out.items()}, "memorisation": memorisation}))
