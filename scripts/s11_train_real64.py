"""Train one compute-matched control run (decision 63): ViT-B/16 from random init, 32 + 32 REAL tiles per step. Validation only.

  python scripts/s11_train_real64.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml \
      -c config/s11.yaml --seed 0

Part A of each batch is the classical baseline's real-only stream of the same seed (= the real half of the added-data
arm); part B is 32 further real training tiles from a separate seeded stream (seed + 1000) with the same sampling law
as the added-data synthetic stream (uniform over the 18,000 real training tiles). Recipe as the added-data arm (batch
64, lr 1e-4, wd 0.05, warm-up 2,812, cosine to 0, 22,500 steps, dropout 0.1, clip 1.0, bf16, classical augmentation).
No synthetic tile and no test role is read. Resume: run the same command again.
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
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from s8_train_arm import Telemetry  # noqa: E402


def experiment_id(cfg: dict, seed: int) -> str:
    return f"s11_vit_b16_{cfg['image']['resolution']}px_real64_seed{seed}"


def real64_config(files, overrides, seed: int) -> dict:
    cfg = load_config(files, overrides)
    cfg["train"]["augmentation"]["kind"], cfg["seed"] = "classical", int(seed)
    if settings(cfg)["second_part"] != "real":
        raise ValueError("the real64 control needs train.added_data.second_part: real (config/s11.yaml)")
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--id-suffix", default="", help="smoke tests only (with a separate ledger / checkpoint dir)")
    ap.add_argument("--cpu-threads", type=int, default=2, help="torch CPU threads (laptop: CPU heat throttles the GPU)")
    add_cli(ap)
    a = ap.parse_args()
    cfg = real64_config(a.config, a.override, a.seed)
    dev = require_cuda()
    torch.set_num_threads(a.cpu_threads)
    eid = experiment_id(cfg, a.seed) + a.id_suffix
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    rows = read_manifest(mpath)
    hashes = {"starc9": sha256_file(mpath)}
    x_tr, y_tr = load_tiles(rows_for_role(rows, "train"), ROOT)
    x_va, y_va = load_tiles(rows_for_role(rows, cfg["train"]["eval_role"]), ROOT)
    x_va = x_va.to(dev)
    print(f"{eid}: train {tuple(x_tr.shape)} val {tuple(x_va.shape)} manifest {hashes['starc9'][:12]} (no synthetic tiles)",
          flush=True)
    with Sampler(interval=30.0) as tel:
        row = added_data_run(cfg, eid, (x_tr, y_tr), (x_va, y_va), None, hashes, ROOT,
                             log=lambda s: print(s, flush=True),
                             telemetry=Telemetry(tel, cfg["s11"]["queue"]["tripwires"]["max_gpu_temp_c"]))
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "final_val_macro_f1": f["macro_f1"], "final_val_accuracy": f["accuracy"],
                      "duration_s": row["duration_s"], "peak_gpu_mem_gb": row["execution"]["peak_gpu_mem_gb"],
                      "real_samples_seen": row["counts"]["real_samples_seen"],
                      "synthetic_samples_seen": row["counts"]["synthetic_samples_seen"]}))


if __name__ == "__main__":
    main()
