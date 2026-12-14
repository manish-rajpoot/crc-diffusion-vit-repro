"""Tiny GPU smoke test: randomly initialised ViT, N synthetic images, config-driven epochs. No real data.

Usage: python scripts/s2_smoke_train.py -c config/smoke.yaml [--n 64]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff import ledger  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config, require  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.models import build_vit, init_fingerprint  # noqa: E402
from crcdiff.train import train_classifier  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
require_cuda()
res, epochs, seed = require(cfg, "image.resolution"), require(cfg, "train.epochs"), cfg["seed"]
ncls = len(cfg["starc9"]["classes"])
g = torch.Generator().manual_seed(seed)
ds = torch.utils.data.TensorDataset(torch.randn(a.n, 3, res, res, generator=g), torch.randint(0, ncls, (a.n,), generator=g))
loader = torch.utils.data.DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, generator=g)
model = build_vit(cfg["model"]["vit"], ncls, res, seed)
fp = init_fingerprint(model)
m = train_classifier(model, loader, cfg["train"], epochs)
row = ledger.append(ROOT / cfg["paths"]["ledger"], {
    "experiment_id": "s2_smoke_vit_synthetic", "status": "Smoke-tested", "config_hash": config_hash(cfg), "seed": seed,
    "split_hash": None, "counts": {"train_synthetic_random_tensors": a.n}, "duration_s": m["duration_s"],
    "metrics": m, "init_fingerprint": fp, "pretrained": False, "resolution": res, **ledger.git_state(ROOT),
    "manifest_hashes": {}, "external_reference": False, "test_evaluated": False})
print(json.dumps({k: row[k] for k in ("experiment_id", "counts", "metrics", "init_fingerprint")}))
