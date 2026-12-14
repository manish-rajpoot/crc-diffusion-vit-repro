"""Train one RQ1 arm (decisions 36-38): ViT-B/16 from random init, validation only. The test set is never read.

  python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam1 --seed 0

Arms: none (no augmentation), classical (primary baseline), lam<x> (classical augmentation + lambda x N_real synthetic
tiles, the nested pool prefix; labels = requested class). Real tiles live on the GPU; the synthetic prefix stays in host
RAM as uint8 (every shard and the pool manifest are hash-checked on load). Resume: run the same command again.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config, require  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.pool import load_lambda_prefix, telemetry_summary  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import train_run  # noqa: E402


def arm_settings(arm: str) -> tuple[str, float]:
    """(augmentation kind, lambda) of an arm name."""
    if arm in ("none", "classical"):
        return arm, 0.0
    if arm.startswith("lam"):
        return "classical", float(arm[3:])
    raise ValueError(f"unknown arm '{arm}'")


def experiment_id(cfg: dict, arm: str, seed: int) -> str:
    return f"s8_vit_b16_{cfg['image']['resolution']}px_{arm}_seed{seed}"


def arm_config(files, overrides, arm: str, seed: int) -> dict:
    cfg = load_config(files, overrides)
    kind, lam = arm_settings(arm)
    cfg["train"]["augmentation"]["kind"], cfg["seed"] = kind, seed
    cfg["train"]["synthetic"]["lambda"] = lam
    return cfg


class Telemetry:
    """Sampler plus the pool-style thermal summary and the share of samples above the temperature limit."""

    def __init__(self, sampler: Sampler, hot_c: float):
        self.s, self.hot_c = sampler, hot_c

    def summary(self) -> dict:
        temps = [x["temp_c"] for x in self.s.samples if isinstance(x.get("temp_c"), float)]
        return {**self.s.summary(), **telemetry_summary(self.s.samples),
                "hot_c": self.hot_c, "hot_frac": round(sum(t > self.hot_c for t in temps) / len(temps), 4) if temps else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cpu-threads", type=int, default=2, help="torch CPU threads (laptop: CPU heat throttles the GPU)")
    add_cli(ap)
    a = ap.parse_args()
    cfg = arm_config(a.config, a.override, a.arm, a.seed)
    dev = require_cuda()
    torch.set_num_threads(a.cpu_threads)  # execution only; recorded in the ledger row, not in the config hash
    eid = experiment_id(cfg, a.arm, a.seed)
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    rows = read_manifest(mpath)  # verified against its .sha256 sidecar
    hashes = {"starc9": sha256_file(mpath)}
    # Real tiles go to the GPU at once and the host copies are dropped before the synthetic prefix is loaded (host RAM).
    x_tr, y_tr = load_tiles(rows_for_role(rows, "train"), ROOT)
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = load_tiles(rows_for_role(rows, cfg["train"]["eval_role"]), ROOT)
    x_va = x_va.to(dev)
    syn = None
    scfg = cfg["train"]["synthetic"]
    if scfg["lambda"]:
        x_s, y_s, _, info = load_lambda_prefix(ROOT, ROOT / scfg["pool_manifest"], scfg["pool_manifest_sha256"], scfg["lambda"],
                                               require(cfg, "train.synthetic.n_real_per_class"),
                                               len(cfg["starc9"]["classes"]), cfg["image"]["resolution"])
        syn = (x_s, y_s, info)
        hashes["synthetic_pool"] = info["pool_manifest_sha256"]
    print(f"{eid}: train {tuple(x_tr.shape)} val {tuple(x_va.shape)} synthetic {0 if syn is None else len(syn[0])} "
          f"manifest {hashes['starc9'][:12]}", flush=True)
    with Sampler(interval=30.0) as tel:
        row = train_run(cfg, eid, (x_tr, y_tr), (x_va, y_va), hashes, ROOT, log=lambda s: print(s, flush=True),
                        telemetry=Telemetry(tel, cfg["s8"]["tripwires"]["max_gpu_temp_c"]), synthetic=syn)
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "final_val_macro_f1": f["macro_f1"], "final_val_accuracy": f["accuracy"],
                      "best_step": row["metrics"]["best_step"], "duration_s": row["duration_s"]}))
