"""Fine-tune one RQ2 run (decisions 45-46): CRCHistoPhenotypes 4-class, validation only. The test split is never read.

  python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml \
      -c config/s9.yaml --arm starc9_real --fraction 0.1 --lr 1e-4 --seed 0

Arms: scratch (random init), starc9_real (B: STARC-9 real + classical final.pt of pretraining seed = --seed),
starc9_real_synth_lam0.5 (C: STARC-9 real + synthetic lambda 0.5 final.pt of the same seed). B and C are loaded through
checkpoint.py (ledger-verified final-step checkpoint); the 9-class head is dropped and a new 4-class head initialised.
The external ImageNet reference has its own script (scripts/s9_imagenet_reference.py). Resume: run the same command.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from crcdiff import checkpoint  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.finetune import experiment_id, finetune_run, load_rq2_data, run_config  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from s8_train_arm import Telemetry  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"  # pretraining runs are always read from the project ledger
PRETRAIN_CHECKPOINTS = ROOT / "runs" / "checkpoints"
CORE_ARMS = ("scratch", "starc9_real", "starc9_real_synth_lam0.5")
PRETRAIN_ARM = {"starc9_real": "classical", "starc9_real_synth_lam0.5": "lambda0.5"}


def pretrain_checkpoint(cfg: dict, arm: str, seed: int) -> tuple[str, Path]:
    eid = cfg["rq2"]["init_checkpoints"][arm][seed]
    return eid, PRETRAIN_CHECKPOINTS / eid / "final.pt"


def builder(cfg: dict, arm: str, seed: int):
    """Model builder for the core arms: random init, or a verified project checkpoint with a new 4-class head."""
    n_classes, res = len(cfg["crc_histo"]["classes"]), cfg["rq2"]["input_resize"]["to"]

    def build():
        model = build_vit(cfg["model"]["vit"], n_classes, res, seed)  # random init; the head stays random for B / C
        if arm == "scratch":
            return model, {"init": "scratch", "init_checkpoint_sha256": None, "external_reference": False}
        eid, path = pretrain_checkpoint(cfg, arm, seed)
        ck = checkpoint.load_final_checkpoint(path, experiment_id=eid, ledger_path=LEDGER)
        src = ck["run_row"]
        if src["seed"] != seed or src["resolution"] != res or src["arm"] != PRETRAIN_ARM[arm] or src["test_evaluated"]:
            raise ValueError(f"{eid}: pretraining run does not match arm {arm} / seed {seed} / {res} px")
        info = checkpoint.restore_backbone(model, ck["state"]["model"])
        return model, {"init": arm, "init_checkpoint_sha256": ck["sha256"], "external_reference": False,
                       "init_experiment_id": eid, "init_final_source": ck["final_source"],
                       "init_step": ck["step"], "backbone_tensors_loaded": info["loaded"],
                       "head_dropped": info["dropped"], "head_new": info["new_head"]}

    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=CORE_ARMS)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cpu-threads", type=int, default=2)
    add_cli(ap)
    a = ap.parse_args()
    require_cuda()
    torch.set_num_threads(a.cpu_threads)
    cfg = run_config(load_config(a.config, a.override), a.arm, a.fraction, a.lr, a.seed)
    eid = experiment_id(a.arm, a.fraction, a.lr, a.seed)
    train, val, hashes = load_rq2_data(cfg, ROOT, a.fraction)
    print(f"{eid}: train {tuple(train[0].shape)} val {tuple(val[0].shape)} manifest {hashes['crc_histo'][:12]}", flush=True)
    with Sampler(interval=30.0) as tel:
        row = finetune_run(cfg, eid, train, val, hashes, ROOT, builder(cfg, a.arm, a.seed),
                           log=lambda s: print(s, flush=True),
                           telemetry=Telemetry(tel, cfg["s9"]["queue"]["tripwires"]["max_gpu_temp_c"]))
    f = row["metrics"]["final"]
    print(json.dumps({"experiment_id": eid, "final_val_macro_f1": f["macro_f1"], "final_val_accuracy": f["accuracy"],
                      "duration_s": row["duration_s"]}))


if __name__ == "__main__":
    main()
