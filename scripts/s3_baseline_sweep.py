"""Run the baseline sweep (arms x learning rates x seeds from the config's ``sweep`` section), one run
after another, each in its own process with its own log file. Validation only: --final is never passed.

  python scripts/s3_baseline_sweep.py -c config/amendment1.yaml -c config/baselines_s3.yaml

Resumable: finished runs are skipped (ledger), an interrupted run continues from its checkpoint.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.config import add_cli, load_config, require  # noqa: E402

ap = argparse.ArgumentParser()
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
sweep = require(cfg, "sweep")
extra = [x for c in a.config for x in ("-c", c)] + [x for o in a.override for x in ("-o", o)]
(ROOT / "logs").mkdir(exist_ok=True)
failed = 0
for seed in sweep["seeds"]:
    for arm in sweep["arms"]:
        for lr in sweep["lrs"]:
            name = f"s3_train_{arm}_lr{lr:g}_seed{seed}"
            cmd = [sys.executable, str(ROOT / "scripts" / "s3_train_classifier.py"), "--arm", arm, "--lr", str(lr),
                   "--seed", str(seed), *extra]
            with open(ROOT / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            print(f"{name}: exit {rc}", flush=True)
            failed += rc != 0
sys.exit(1 if failed else 0)
