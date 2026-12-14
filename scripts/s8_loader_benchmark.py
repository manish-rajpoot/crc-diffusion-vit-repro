"""S8 Part 2: throughput of the mixed real + synthetic loader at lambda = 5 vs the real-only (S3) loader.

  python scripts/s8_loader_benchmark.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml

Times full ViT-B/16 training steps (gather, augmentation, forward, backward, AdamW; bf16) on the same model for
``--steps`` steps per mode, after ``--warmup`` steps, plus the batch assembly alone. Throwaway model, no checkpoint.
Writes a ``benchmark`` ledger row and logs/s8_loader_benchmark.md. Validation and test tiles are not read.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from crcdiff import ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.data import augment, batch_indices, channel_stats, gather_mixed, load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.pool import load_lambda_prefix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=5.0)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--warmup", type=int, default=30)
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
dev = require_cuda()
torch.set_num_threads(2)
t, seed, bs = cfg["train"], 0, cfg["train"]["batch_size"]
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
rows = read_manifest(mpath)
x_tr, y_tr = load_tiles(rows_for_role(rows, "train"), ROOT)
mean, std = channel_stats(x_tr)
x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
t_load = time.time()
s = cfg["train"]["synthetic"]
x_s, y_s, _, info = load_lambda_prefix(ROOT, ROOT / s["pool_manifest"], s["pool_manifest_sha256"], a.lam,
                                       s["n_real_per_class"], len(cfg["starc9"]["classes"]), cfg["image"]["resolution"])
t_load = time.time() - t_load
y_s_dev, n_real = y_s.to(dev), len(x_tr)
m_ = torch.tensor(mean, device=dev)[None, :, None, None]
s_ = torch.tensor(std, device=dev)[None, :, None, None]


def batch(step, n_union):  # the trainer's own gather (train_run uses the same function)
    idx = batch_indices(n_union, bs, seed, step)
    xu, y = gather_mixed(idx, n_real, x_tr, y_tr, *((x_s, y_s_dev) if n_union > n_real else ()))
    return xu.float().div(255), y


model = build_vit(cfg["model"]["vit"], len(cfg["starc9"]["classes"]), cfg["image"]["resolution"], 0).to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)


def run(n_union, train_step=True):
    for k in range(a.warmup + a.steps):
        if k == a.warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        x, y = batch(k, n_union)
        x = augment(x, t["augmentation"], seed, k)
        if train_step:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model((x - m_) / s_), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            loss.item()
    torch.cuda.synchronize()
    return round(a.steps * bs / (time.time() - t0), 1)


n_mix = n_real + len(x_s)
res = {"loader_only_real_img_s": run(n_real, False), "loader_only_mixed_img_s": run(n_mix, False),
       "train_real_img_s": run(n_real), "train_mixed_img_s": run(n_mix), "train_real_again_img_s": run(n_real)}
ref = (res["train_real_img_s"] + res["train_real_again_img_s"]) / 2
res["mixed_over_real"] = round(res["train_mixed_img_s"] / ref, 3)
res["pool_load_s"] = round(t_load, 1)
res["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
res["host_pool_gib"] = round(x_s.numel() / 2**30, 2)
ok = res["mixed_over_real"] >= 0.60
ledger.append(ROOT / cfg["paths"]["ledger"], {
    "experiment_id": f"s8_loader_benchmark_lam{a.lam:g}", "status": "Smoke-tested", "config_hash": config_hash(cfg),
    "manifest_hashes": {"starc9": sha256_file(mpath), "synthetic_pool": info["pool_manifest_sha256"]},
    "metrics": {**res, "steps": a.steps, "warmup": a.warmup, "batch_size": bs, "threshold": 0.60, "pass": ok},
    "synthetic": info, **ledger.git_state(ROOT)}, kind="benchmark")
lines = ["# S8 loader benchmark (lambda = %g, %d timed steps per mode, batch %d)" % (a.lam, a.steps, bs), "",
         "|measure|value|", "|---|---|", *[f"|{k}|{v}|" for k, v in res.items()], "",
         f"Rule: mixed training throughput >= 60% of real-only. Result: {'PASS' if ok else 'FAIL'}."]
(ROOT / "logs").mkdir(exist_ok=True)
(ROOT / "logs" / "s8_loader_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sys.exit(0 if ok else 3)
