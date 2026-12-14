"""Loader benchmark on the real cached tiles (training role only; no evaluation tiles are read).

Measures: (1) reading the cache from disk into RAM with hash verification, (2) the in-RAM batch
pipeline alone (index, copy to GPU, augmentation, normalisation), (3) the same pipeline feeding a
randomly initialised ViT-B/16 (bf16) for a fixed time. The model is discarded; nothing is saved.
GPU temperature/clock/power and CPU load are sampled throughout and written to the ledger.

  python scripts/s3_loader_benchmark.py -c config/amendment1.yaml [--seconds 60]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from crcdiff import ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config, require  # noqa: E402
from crcdiff.data import augment, batch_indices, channel_stats, load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.telemetry import Sampler, gpu_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=60.0, help="duration of each model-in-the-loop phase")
ap.add_argument("--pipeline-steps", type=int, default=2000)
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
dev = require_cuda()
res, bs, seed, acfg = require(cfg, "image.resolution"), cfg["train"]["batch_size"], cfg["seed"], cfg["train"]["augmentation"]
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
rows = rows_for_role(read_manifest(mpath), "train")
out = {"tiles": len(rows), "resolution": res, "batch_size": bs, "gpu_before": gpu_sample()}

with Sampler(interval=5.0) as tel:
    sub = rows[:2000]
    t0 = time.time()
    load_tiles(sub, ROOT, workers=1)
    out["disk_to_ram_1_thread_img_per_s"] = round(len(sub) / (time.time() - t0), 1)
    t0 = time.time()
    x_u8, y = load_tiles(rows, ROOT, workers=8)
    out["disk_to_ram_8_threads_img_per_s"] = round(len(rows) / (time.time() - t0), 1)
    out["disk_to_ram_8_threads_s"] = round(time.time() - t0, 1)
    out["ram_mib"] = round(x_u8.numel() / 2 ** 20, 1)
    mean, std = channel_stats(x_u8)
    m = torch.tensor(mean, device=dev)[None, :, None, None]
    s = torch.tensor(std, device=dev)[None, :, None, None]

    def batch(step, kind):
        idx = batch_indices(len(x_u8), bs, seed, step)
        x = x_u8[idx].to(dev, non_blocking=True).float().div(255)
        if kind == "classical":
            x = augment(x, acfg, seed, step)
        return (x - m) / s, y[idx].to(dev, non_blocking=True)

    for kind in ("none", "classical"):  # pipeline alone
        torch.cuda.synchronize()
        t0 = time.time()
        for step in range(a.pipeline_steps):
            batch(step, kind)
        torch.cuda.synchronize()
        out[f"pipeline_only_{kind}_img_per_s"] = round(a.pipeline_steps * bs / (time.time() - t0), 1)

    model = build_vit(cfg["model"]["vit"], len(cfg["starc9"]["classes"]), res, seed).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    for kind in ("none", "classical"):  # pipeline + ViT-B/16 training step, per-step finite check as in training
        for step in range(20):  # warm-up, not timed
            xb, yb = batch(step, kind)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                F.cross_entropy(model(xb), yb).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0, step = time.time(), 20
        while time.time() - t0 < a.seconds:
            xb, yb = batch(step, kind)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), yb)
            if not math.isfinite(loss.item()):
                raise RuntimeError("non-finite loss in benchmark")
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        torch.cuda.synchronize()
        out[f"vit_b16_train_{kind}_img_per_s"] = round((step - 20) * bs / (time.time() - t0), 1)
    del model, opt

out["gpu_after"] = gpu_sample()
row = ledger.append(ROOT / cfg["paths"]["ledger"], {
    "experiment_id": "s3_loader_benchmark", "status": "Fully executed", "config_hash": config_hash(cfg),
    "manifest_hashes": {"starc9": sha256_file(mpath)}, "metrics": out, "telemetry": tel.summary(),
    "counts": {"train": len(rows)}, "note": "real cached training tiles; model random init, discarded",
    **ledger.git_state(ROOT)}, kind="benchmark")
print(json.dumps({"metrics": out, "telemetry": row["telemetry"]}))
