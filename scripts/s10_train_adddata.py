"""Train one added-data run (decision 55): ViT-B/16 from random init, 32 real + 32 synthetic tiles per step. Validation only.

  python scripts/s10_train_adddata.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml \
      -c config/s10.yaml --seed 0

The real half of each batch is the classical baseline's real-only stream of the same seed; the synthetic half is the
lambda 1 prefix of the nested pool (every shard and the pool manifest hash-checked on load, held in host RAM as uint8).
Recipe as the baseline (lr 1e-4, wd 0.05, warm-up 2,812, cosine to 0, 22,500 steps, dropout 0.1, clip 1.0, bf16).
The test role is never read. Resume: run the same command again.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.added_data import added_data_run, settings  # noqa: E402
from crcdiff.config import add_cli, load_config, require  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.pool import load_lambda_prefix  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from s8_train_arm import Telemetry  # noqa: E402


def experiment_id(cfg: dict, seed: int) -> str:
    return f"s10_vit_b16_{cfg['image']['resolution']}px_adddata_lam{settings(cfg)['lambda']:g}_seed{seed}"


def adddata_config(files, overrides, seed: int) -> dict:
    cfg = load_config(files, overrides)
    cfg["train"]["augmentation"]["kind"], cfg["seed"] = "classical", int(seed)
    settings(cfg)  # validates the added-data section
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--id-suffix", default="", help="smoke tests only (with a separate ledger / checkpoint dir)")
    ap.add_argument("--cpu-threads", type=int, default=2, help="torch CPU threads (laptop: CPU heat throttles the GPU)")
    add_cli(ap)
    a = ap.parse_args()
    cfg = adddata_config(a.config, a.override, a.seed)
    dev = require_cuda()
    torch.set_num_threads(a.cpu_threads)
    eid = experiment_id(cfg, a.seed) + a.id_suffix
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    rows = read_manifest(mpath)
    hashes = {"starc9": sha256_file(mpath)}
    x_tr, y_tr = load_tiles(rows_for_role(rows, "train"), ROOT)
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = load_tiles(rows_for_role(rows, cfg["train"]["eval_role"]), ROOT)
    x_va = x_va.to(dev)
    scfg = cfg["train"]["synthetic"]
    x_s, y_s, _, info = load_lambda_prefix(ROOT, ROOT / scfg["pool_manifest"], scfg["pool_manifest_sha256"],
                                           settings(cfg)["lambda"], require(cfg, "train.synthetic.n_real_per_class"),
                                           len(cfg["starc9"]["classes"]), cfg["image"]["resolution"])
    hashes["synthetic_pool"] = info["pool_manifest_sha256"]
    print(f"{eid}: train {tuple(x_tr.shape)} val {tuple(x_va.shape)} synthetic {tuple(x_s.shape)} "
          f"({info['n_shards']} shards verified) manifest {hashes['starc9'][:12]} pool {info['pool_manifest_sha256'][:12]}",
          flush=True)
    with Sampler(interval=30.0) as tel:
        row = added_data_run(cfg, eid, (x_tr, y_tr), (x_va, y_va), (x_s, y_s, info), hashes, ROOT,
                             log=lambda s: print(s, flush=True),
                             telemetry=Telemetry(tel, cfg["s10"]["queue"]["tripwires"]["max_gpu_temp_c"]))
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "final_val_macro_f1": f["macro_f1"], "final_val_accuracy": f["accuracy"],
                      "duration_s": row["duration_s"], "peak_gpu_mem_gb": row["execution"]["peak_gpu_mem_gb"],
                      "real_samples_seen": row["counts"]["real_samples_seen"],
                      "synthetic_samples_seen": row["counts"]["synthetic_samples_seen"]}))


if __name__ == "__main__":
    main()
