"""Train one equal-real-exposure control (decision 44): real-only + classical augmentation, shortened schedule.

  python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml \
      -c config/s9.yaml --steps 15000 --seed 0

Same recipe as the 22,500-step baseline (lr 1e-4, batch 32, dropout 0.1, wd 0.05, grad clip 1.0, bf16, classical
augmentation, cosine to 0) but ``--steps`` optimiser steps, so the real samples seen equal one lambda arm:
15,000 (480k, lambda 0.5), 11,250 (360k, lambda 1), 5,625 (180k, lambda 3), 3,750 (120k, lambda 5). Warm-up is
floor(12.5% of the steps); validation every 1,125 steps or more often so there are at least 5 evaluations.
Validation (Stanford-small) only; the TCGA-20K test role is never read. final.pt is kept. Resume: run the same command.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import train_run  # noqa: E402
from s8_train_arm import Telemetry, arm_config  # noqa: E402


def control_schedule(c: dict, steps: int) -> dict:
    """Warm-up and evaluation interval of a control with ``steps`` optimiser steps (decision 44)."""
    if steps not in c["steps"]:
        raise ValueError(f"{steps} is not one of the approved control lengths {c['steps']}")
    return {"total_steps": steps, "warmup_steps": int(steps * c["warmup_frac"]),
            "eval_every": min(c["eval_every_max"], math.floor(steps / c["min_evals"]))}


def experiment_id(cfg: dict, steps: int, seed: int) -> str:
    real = steps * cfg["train"]["batch_size"]
    return f"s9_vit_b16_{cfg['image']['resolution']}px_classical_realexp{real // 1000}k_seed{seed}"


def control_config(files, overrides, steps: int, seed: int) -> dict:
    cfg = arm_config(files, overrides, "classical", seed)  # real only (lambda 0), classical augmentation
    cfg["train"].update(control_schedule(cfg["s9"]["controls"], steps))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("-c", "--config", action="append", default=[])
    ap.add_argument("-o", "--override", action="append", default=[])
    a = ap.parse_args()
    cfg = control_config(a.config, a.override, a.steps, a.seed)
    dev = require_cuda()
    torch.set_num_threads(a.cpu_threads)
    eid = experiment_id(cfg, a.steps, a.seed)
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    rows = read_manifest(mpath)
    hashes = {"starc9": sha256_file(mpath)}
    x_tr, y_tr = load_tiles(rows_for_role(rows, "train"), ROOT)
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = load_tiles(rows_for_role(rows, cfg["train"]["eval_role"]), ROOT)
    x_va = x_va.to(dev)
    lam = cfg["s9"]["controls"]["matching_lambda"][a.steps]
    extra = {"control": "equal_real_exposure", "matching_lambda": lam, "real_samples_target": a.steps * cfg["train"]["batch_size"],
             "schedule": {k: cfg["train"][k] for k in ("total_steps", "warmup_steps", "eval_every")}}
    print(f"{eid}: steps {a.steps} warmup {cfg['train']['warmup_steps']} eval_every {cfg['train']['eval_every']} "
          f"(matches lambda {lam})", flush=True)
    with Sampler(interval=30.0) as tel:
        row = train_run(cfg, eid, (x_tr, y_tr), (x_va, y_va), hashes, ROOT, log=lambda s: print(s, flush=True),
                        telemetry=Telemetry(tel, cfg["s9"]["queue"]["tripwires"]["max_gpu_temp_c"]), extra_row=extra)
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "final_val_macro_f1": f["macro_f1"], "final_val_accuracy": f["accuracy"],
                      "real_samples_seen": row["counts"]["real_samples_seen"], "duration_s": row["duration_s"]}))


if __name__ == "__main__":
    main()
