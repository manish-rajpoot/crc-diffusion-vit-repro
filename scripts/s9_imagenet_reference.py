"""RQ2 external reference A (decision 47): fine-tune the public ImageNet-pretrained ViT-B/16 (timm), validation only.

  python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml \
      -c config/s9.yaml --fraction 0.1 --lr 1e-4 --seed 0

Same fine-tuning recipe, data and lr grid as the core arms (src/crcdiff/finetune.py); the model comes from
src/crcdiff/reference_arms.py, the only module allowed to obtain pretrained weights. Ledger rows carry
external_reference = true. Exit code 3 = the weights could not be obtained (the queue then skips arm A).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.finetune import experiment_id, finetune_run, load_rq2_data, run_config  # noqa: E402
from crcdiff.reference_arms import ARM, build_imagenet_reference  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from s8_train_arm import Telemetry  # noqa: E402

WEIGHTS_UNAVAILABLE = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--check-weights", action="store_true", help="only obtain the weights and report (no training)")
    add_cli(ap)
    a = ap.parse_args()
    require_cuda()
    torch.set_num_threads(a.cpu_threads)
    cfg = run_config(load_config(a.config, a.override), ARM, a.fraction, a.lr, a.seed)
    n_classes, res = len(cfg["crc_histo"]["classes"]), cfg["rq2"]["input_resize"]["to"]

    def build():
        return build_imagenet_reference(cfg["rq2"]["reference"], n_classes, res)

    try:
        _, info = build()
    except Exception as e:  # network / hub failure: decision 47 says skip arm A
        print(f"WEIGHTS UNAVAILABLE: {type(e).__name__}: {e}", flush=True)
        sys.exit(WEIGHTS_UNAVAILABLE)
    print(f"external reference weights: {info['weights_source']} sha256 {info['init_checkpoint_sha256']}", flush=True)
    if a.check_weights:
        return
    eid = experiment_id(ARM, a.fraction, a.lr, a.seed)
    train, val, hashes = load_rq2_data(cfg, ROOT, a.fraction)
    with Sampler(interval=30.0) as tel:
        row = finetune_run(cfg, eid, train, val, hashes, ROOT, build, log=lambda s: print(s, flush=True),
                           telemetry=Telemetry(tel, cfg["s9"]["queue"]["tripwires"]["max_gpu_temp_c"]))
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "external_reference": True, "final_val_macro_f1": f["macro_f1"],
                      "final_val_accuracy": f["accuracy"], "duration_s": row["duration_s"]}))


if __name__ == "__main__":
    main()
