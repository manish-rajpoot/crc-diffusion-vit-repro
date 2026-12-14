"""Sample a nested synthetic pool (fixed images per class) from a finished generator run, with DDIM.

  python scripts/s4_sample.py -c config/amendment1.yaml --epochs 1 --per-class 9 --grid      # 9 x 9 grid
  python scripts/s4_sample.py -c config/amendment1.yaml --epochs 1 --per-class 100
  python scripts/s4_sample.py -c config/amendment1.yaml --epochs 1 --time-only 256 --steps 50

Image i of class c always starts from the noise seeded by (pool seed, c, i), so a smaller pool is a prefix
of a larger one. Output (never committed): runs/synthetic/<pool_id>/<class>/*.png and a manifest with its
.sha256 sidecar recording seed, generator checkpoint hash, sampler, steps and guidance per image.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from crcdiff import ledger  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import load_generator  # noqa: E402
from crcdiff.manifest import sha256_bytes, write_manifest  # noqa: E402
from crcdiff.sampling import image_seed, pool_plan, sample_items  # noqa: E402
from crcdiff.train import experiment_paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, required=True, help="identifies the generator run (as in s4_train_generator)")
ap.add_argument("--seed", type=int, default=0, help="generator training seed")
ap.add_argument("--experiment-id", default=None, help="generator experiment ID (default as in s4_train_generator)")
ap.add_argument("--weights", default="ema", choices=["ema", "model"])
ap.add_argument("--per-class", type=int, default=None, help="images per class (nested pool)")
ap.add_argument("--steps", type=int, default=None)
ap.add_argument("--guidance", type=float, default=None)
ap.add_argument("--pool-seed", type=int, default=None)
ap.add_argument("--grid", action="store_true", help="also write a per-class grid PNG (one row per class)")
ap.add_argument("--time-only", type=int, default=0, help="only time sampling N images (no files), balanced over classes")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
cfg["generator"]["epochs"], cfg["seed"] = a.epochs, a.seed
require_cuda()
torch.set_num_threads(2)
s = cfg["generator"]["sample"]
steps, guidance = a.steps or s["steps"], s["guidance_scale"] if a.guidance is None else a.guidance
pool_seed = s["seed"] if a.pool_seed is None else a.pool_seed
res, classes = cfg["image"]["resolution"], cfg["starc9"]["classes"]
gen_id = a.experiment_id or f"s4_ddpm_{res}px_e{a.epochs:g}_seed{a.seed}"
model, gen_sha, gen_row = load_generator(cfg, gen_id, ROOT, a.weights)
kw = dict(gcfg=cfg["generator"], steps=steps, guidance=guidance, pool_seed=pool_seed, image_size=res,
          batch_size=s["batch_size"], eta=s["eta"], amp_dtype=cfg["generator"]["amp_dtype"])
led = experiment_paths(cfg, gen_id, ROOT)["ledger"]
mhash = gen_row["manifest_hashes"]

if a.time_only:
    n = a.time_only
    items = [(k % len(classes), 10**6 + k) for k in range(n)]  # balanced, outside any pool's indices
    sample_items(model, items[:8], **{**kw, "steps": 2})  # warm-up (kernels, allocator)
    torch.cuda.synchronize()
    t0 = time.time()
    sample_items(model, items, **kw, on_batch=lambda it, im: None)
    torch.cuda.synchronize()
    dt = time.time() - t0
    out = {"images": n, "steps": steps, "guidance": guidance, "batch_size": s["batch_size"], "seconds": round(dt, 2),
           "img_per_s": round(n / dt, 2), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    ledger.append(led, {"experiment_id": f"sampling_time_{gen_id}_ddim{steps}_w{guidance:g}", "status": "Smoke-tested",
                        "config_hash": config_hash(cfg), "manifest_hashes": mhash, "metrics": out,
                        "generator_checkpoint_sha256": gen_sha, **ledger.git_state(ROOT)}, kind="benchmark")
    print(json.dumps(out))
    sys.exit(0)

per_class = a.per_class
if not per_class:
    sys.exit("--per-class is required unless --time-only is given")
pool_id = f"{gen_id}_{a.weights}_ddim{steps}_w{guidance:g}_seed{pool_seed}"
out_dir = ROOT / "runs" / "synthetic" / pool_id
rows = []


def save(chunk, imgs):
    arr = imgs.permute(0, 2, 3, 1).contiguous().cpu().numpy()  # host copy for PNG encoding
    for (c, i), im in zip(chunk, arr):
        rel = Path("runs") / "synthetic" / pool_id / classes[c] / f"{classes[c]}_{i:05d}.png"
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(im).save(ROOT / rel, format="PNG")
        data = (ROOT / rel).read_bytes()
        rows.append({"role": "synthetic", "class": classes[c], "label": str(c), "index": i,
                     "image_seed": image_seed(pool_seed, c, i), "cache_path": rel.as_posix(), "cache_res": str(res),
                     "cache_sha256": sha256_bytes(data), "generator_experiment_id": gen_id,
                     "generator_checkpoint_sha256": gen_sha, "weights": a.weights, "sampler": "ddim", "steps": steps,
                     "eta": s["eta"], "guidance": guidance, "pool_seed": pool_seed})


t0 = time.time()
sample_items(model, pool_plan({c: per_class for c in range(len(classes))}), **kw, on_batch=save)
dt = time.time() - t0
mpath = out_dir / "manifest.csv"
msha = write_manifest(rows, mpath, sort_keys=["label", "index"])
if a.grid:
    tiles = {(int(r["label"]), int(r["index"])): np.asarray(Image.open(ROOT / r["cache_path"])) for r in rows}
    grid = np.concatenate([np.concatenate([tiles[(c, i)] for i in range(per_class)], 1) for c in range(len(classes))], 0)
    Image.fromarray(grid).save(out_dir / "grid.png")
ledger.append(led, {"experiment_id": f"pool_{pool_id}", "status": "Smoke-tested", "config_hash": config_hash(cfg),
                    "manifest_hashes": {**mhash, "synthetic_pool": msha},
                    "metrics": {"images": len(rows), "per_class": per_class, "seconds": round(dt, 1),
                                "img_per_s": round(len(rows) / dt, 2)},
                    "generator_checkpoint_sha256": gen_sha, "pool_manifest": mpath.relative_to(ROOT).as_posix(),
                    **ledger.git_state(ROOT)}, kind="benchmark")
print(json.dumps({"pool_id": pool_id, "images": len(rows), "manifest": mpath.relative_to(ROOT).as_posix(),
                  "manifest_sha256": msha, "seconds": round(dt, 1), "grid": a.grid}))
