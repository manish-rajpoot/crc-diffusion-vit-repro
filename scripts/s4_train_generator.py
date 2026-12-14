"""Train the class-conditional DDPM from random init on the classifier's training subset (role train only).

  python scripts/s4_train_generator.py -c config/amendment1.yaml --epochs 1            # S4 pilot
  python scripts/s4_train_generator.py -c config/amendment1.yaml --epochs 100          # full run (Gate C)

Resume: run the same command again; training continues from the run's own verified last.pt.

Segments (S5, review F1): add ``--stop-at-epoch N`` to stop cleanly after epoch N of the configured total
(epoch-aligned last.pt, no generator row; the config hash is unchanged). Exit code 3 = non-finite loss.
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
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import train_generator, training_tiles  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import NonFiniteLossError  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--experiment-id", default=None)
ap.add_argument("--stop-at-epoch", type=int, default=None, help="end this segment after epoch N (not hashed)")
ap.add_argument("--cpu-threads", type=int, default=2, help="torch CPU threads (laptop: CPU heat throttles the GPU)")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
cfg["generator"]["epochs"], cfg["seed"] = a.epochs, a.seed
require_cuda()
torch.set_num_threads(a.cpu_threads)

experiment_id = a.experiment_id or f"s4_ddpm_{cfg['image']['resolution']}px_e{a.epochs:g}_seed{a.seed}"
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
rows = read_manifest(mpath)  # verified against its .sha256 sidecar; only role=train rows are used below
hashes = {"starc9": sha256_file(mpath)}
x, y, subset, n = training_tiles(rows, ROOT)
print(f"{experiment_id}: train tiles {tuple(x.shape)} manifest {hashes['starc9'][:12]} subset {subset[:12]}", flush=True)
try:
    with Sampler(interval=15.0) as tel:
        row = train_generator(cfg, experiment_id, x, y, hashes, subset, ROOT, log=lambda s: print(s, flush=True),
                              telemetry=tel, stop_at_epoch=a.stop_at_epoch)
except NonFiniteLossError as e:
    print(f"NON-FINITE LOSS: {e}", flush=True)
    sys.exit(3)
if row.get("kind") == "segment":
    print(json.dumps({**row, "telemetry": tel.summary()}))
    sys.exit(0)
m = row["metrics"]
print(json.dumps({"kind": "generator", "segment": (row.get("segments") or [None])[-1], "experiment_id": experiment_id, "steps": row["counts"]["optimizer_steps"], "duration_s": row["duration_s"],
                  "img_per_s_mean": m["img_per_s_mean"], "peak_vram_gib": m["peak_vram_gib"], "loss_first": m["loss_first"],
                  "loss_last": m["loss_last"], "telemetry": row["telemetry"],
                  "final_checkpoint_sha256": row["final_checkpoint_sha256"]}))
