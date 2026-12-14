"""Fetch a seeded random sample of STARC-9 tiles by HTTP range requests and write a hashed manifest.

What is fetched is decided entirely by the config (roles, tiles_per_class, resolution,
starc9.download.max_total_tiles). Use --dry-run to see the plan without downloading tiles.
Resumable: run it again after an interruption; verified originals on disk are reused.
The run fails (and writes no manifest) if counts are wrong or a tile occurs under two roles.

Smoke test (36 tiles):  python scripts/s2_acquire.py -c config/smoke.yaml --roles train,val,test
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.acquire import plan, run_acquisition  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--roles", default="train,val,test")
ap.add_argument("--dry-run", action="store_true")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
roles = a.roles.split(",")

if a.dry_run:
    todo, reports = plan(cfg, roles, root=ROOT)
    print(json.dumps({"tiles": len(todo), "bytes": sum(t["member"]["compress_size"] for t in todo),
                      "per_role": dict(Counter(t["role"] for t in todo)), "reports": reports}))
    sys.exit(0)

t0 = time.time()
summary = run_acquisition(cfg, roles, root=ROOT,
                          progress=lambda done, total: print(f"{done}/{total} tiles, {time.time() - t0:.0f} s", flush=True))
print(json.dumps({**summary, "duration_s": round(time.time() - t0, 1)}))
