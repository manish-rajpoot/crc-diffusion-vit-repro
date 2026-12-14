"""Periodic evaluation of the generator's EMA weights in last.pt at the end of a training segment (S5, decision 22).

  python scripts/s5_eval_checkpoint.py -c config/amendment1.yaml -o generator.deterministic=false \
      --epochs 100 --experiment-id s5_ddpm_128px_e100_seed0 --epoch 10

Run only between training segments (one GPU job at a time). Steps:
1. Load last.pt through checkpoint.py (ledger-verified for this experiment and config hash) and check that it is
   the epoch-aligned checkpoint of ``--epoch``; take its EMA weights.
2. Sample 1,000 images, balanced (111 or 112 per class), DDIM 25 steps, guidance 1.0, fixed pool seed; kept in
   memory (a small per-class grid PNG is written under runs/, never committed).
3. Label fidelity with the S3 real-data classifier (loaded and verified through checkpoint.py).
4. FID (EXTERNAL evaluation tool, flagged) vs the real training tiles and Stanford-small, with the same-n
   real-vs-real reference (review F4), and the nearest-neighbour memorisation check (review F5).
5. One ``evaluation`` ledger row labelled with the epoch. Re-running for an evaluated epoch does nothing.

The sealed test role (TCGA) is never read: only manifest roles train and the validation role are loaded.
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

from crcdiff import checkpoint, ledger  # noqa: E402
from crcdiff import evaluation_tools as et  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.data import TEST_ROLE, load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import build_generator, total_steps  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.metrics import label_fidelity_report  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.sampling import pool_plan, sample_items  # noqa: E402
from crcdiff.train import _normaliser, experiment_paths, predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, required=True, help="configured total epochs of the generator run")
ap.add_argument("--seed", type=int, default=0, help="generator training seed")
ap.add_argument("--experiment-id", required=True, help="generator experiment ID")
ap.add_argument("--epoch", type=int, required=True, help="the segment end being evaluated (last.pt must be at it)")
ap.add_argument("--n-images", type=int, default=1000)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--guidance", type=float, default=1.0)
ap.add_argument("--pool-seed", type=int, default=None, help="default: generator.sample.seed")
ap.add_argument("--classifier-id", default="s3_vit_b16_128px_classical_lr0.0001_seed0")
ap.add_argument("--classifier-config", action="append", default=None,
                help="config files of the classifier (default: amendment1 + baselines_s3)")
ap.add_argument("--fid-batch-size", type=int, default=200)
ap.add_argument("--status", default="Fully executed", help="ledger status label (Smoke-tested for smoke runs)")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
cfg["generator"]["epochs"], cfg["seed"] = a.epochs, a.seed
dev = require_cuda()
torch.set_num_threads(2)
t_start = time.time()
g, classes, res = cfg["generator"], cfg["starc9"]["classes"], cfg["image"]["resolution"]
gen_id, chash = a.experiment_id, config_hash(cfg)
paths = experiment_paths(cfg, gen_id, ROOT)
eval_id = f"s5_eval_{gen_id}_e{a.epoch:03d}"
done = [r for r in ledger.read(paths["ledger"], kind="evaluation") if r["experiment_id"] == eval_id]
if done:
    print(json.dumps({"experiment_id": eval_id, "already_evaluated": True, "time": done[-1]["time"]}))
    sys.exit(0)

# ---- data roles: train and the validation role only (the test role is sealed) ----------------------------------
eval_role = cfg["train"]["eval_role"]
assert eval_role != TEST_ROLE and cfg["starc9"]["roles"][eval_role] == "stanford_small"
mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
mrows = read_manifest(mpath)
train_rows, val_rows = rows_for_role(mrows, "train"), rows_for_role(mrows, eval_role)
assert {r["role"] for r in train_rows} == {"train"} and {r["role"] for r in val_rows} == {eval_role}

# ---- 1. the epoch-aligned last.pt (EMA) ----------------------------------------------------------------------------
want_step = total_steps(g, len(train_rows), a.epoch)
ck = checkpoint.load_checkpoint(paths["last"], experiment_id=gen_id, config_hash=chash, ledger_path=paths["ledger"])
if ck["step"] != want_step:
    sys.exit(f"last.pt is at step {ck['step']}, not at the end of epoch {a.epoch} (step {want_step})")
gen_sha = ck["sha256"]
losses = [h["loss"] for h in ck["state"]["progress"]["history"]]
model = build_generator(cfg)
checkpoint.restore(model, ck["state"]["ema"])
model = model.to(dev).eval()
del ck

# ---- 2. balanced sample ----------------------------------------------------------------------------------------
pool_seed = g["sample"]["seed"] if a.pool_seed is None else a.pool_seed
k = len(classes)
per_class = {c: a.n_images // k + (1 if c < a.n_images % k else 0) for c in range(k)}
items = pool_plan(per_class)
t0 = time.time()
syn = sample_items(model, items, g, a.steps, a.guidance, pool_seed, res, g["sample"]["batch_size"],
                   eta=g["sample"]["eta"], amp_dtype=g["amp_dtype"])
torch.cuda.synchronize()
sample_s = time.time() - t0
y_syn = torch.tensor([c for c, _ in items], device=dev)
del model
torch.cuda.empty_cache()
grid_dir = ROOT / "runs" / "s5_eval" / gen_id
grid_dir.mkdir(parents=True, exist_ok=True)
starts = np.cumsum([0] + [per_class[c] for c in range(k)])
arr = syn.permute(0, 2, 3, 1).contiguous().cpu().numpy()  # host copy for the PNG grid only
grid = np.concatenate([np.concatenate(list(arr[starts[c]:starts[c] + 8]), 1) for c in range(k)], 0)
grid_path = grid_dir / f"e{a.epoch:03d}_grid.png"
Image.fromarray(grid).save(grid_path)

# ---- 3. label fidelity -----------------------------------------------------------------------------------------
ccfg = load_config(a.classifier_config or [ROOT / "config" / "amendment1.yaml", ROOT / "config" / "baselines_s3.yaml"])
cpaths = experiment_paths(ccfg, a.classifier_id, ROOT)
runs = [r for r in ledger.read(cpaths["ledger"], kind="run") if r["experiment_id"] == a.classifier_id]
if not runs:
    sys.exit(f"{a.classifier_id}: no run row in the ledger")
run = runs[-1]
cck = checkpoint.load_checkpoint(cpaths["best"], experiment_id=a.classifier_id, config_hash=run["config_hash"],
                                 ledger_path=cpaths["ledger"])
if cck["sha256"] != run["checkpoint_sha256"]:
    sys.exit("best.pt is not the checkpoint recorded by the classifier's run row")
clf = build_vit(ccfg["model"]["vit"], k, ccfg["image"]["resolution"], ccfg["seed"])
checkpoint.restore(clf, cck["state"]["model"])
clf.to(dev).eval()
norm = _normaliser(cck["state"]["mean"], cck["state"]["std"], dev)
pred = predict(clf, syn, norm, ccfg["train"]["eval_batch_size"], ccfg["train"]["amp_dtype"]).argmax(1)
label_fidelity = {**label_fidelity_report(y_syn.tolist(), pred.tolist(), classes),  # includes the 9x9 confusion
                  "classifier_experiment_id": a.classifier_id, "classifier_checkpoint_sha256": cck["sha256"],
                  "classifier_best_step": run["metrics"]["best_step"]}
del clf, cck
torch.cuda.empty_cache()

# ---- 4. FID (external evaluation tool) and memorisation ----------------------------------------------------------
inc, weights = et.inception()
f_syn = et.features(inc, syn, a.fid_batch_size)
f_train = et.features(inc, load_tiles(train_rows, ROOT)[0], a.fid_batch_size)
f_val = et.features(inc, load_tiles(val_rows, ROOT)[0], a.fid_batch_size)
fid = et.fid_report(f_syn, f_train, f_val, cfg["starc9"]["roles"][eval_role], seed=0)
ref = f_val[et.same_n_subsample(len(f_val), len(f_syn), 0, f_val.device)]
mem = et.memorisation_check(f_syn, ref, f_train)
finite = all(np.isfinite(v["fid"]) for v in fid.values()) and all(np.isfinite(x) for x in losses)

metrics = {"label_fidelity": label_fidelity, "fid": fid, "memorisation": mem,
           "sampling": {"n": len(items), "per_class": per_class, "sampler": "ddim", "steps": a.steps, "eta": g["sample"]["eta"],
                        "guidance": a.guidance, "pool_seed": pool_seed, "weights": "ema", "seconds": round(sample_s, 1)},
           "train_loss_last": losses[-1] if losses else None, "all_losses_finite": finite,
           "seconds": round(time.time() - t_start, 1)}
ledger.append(paths["ledger"], {
    "experiment_id": eval_id, "status": a.status, "config_hash": chash, "epoch": a.epoch, "step": want_step,
    "manifest_hashes": {"starc9": sha256_file(mpath)}, "metrics": metrics, "generator_experiment_id": gen_id,
    "generator_checkpoint_sha256": gen_sha, "generator_checkpoint": "last.pt (EMA)", "evaluation_network": weights,
    "grid_png": grid_path.relative_to(ROOT).as_posix(), "external_evaluation_tool": True, "test_evaluated": False,
    **ledger.git_state(ROOT)}, kind="evaluation")
print(json.dumps({"experiment_id": eval_id, "epoch": a.epoch, "label_fidelity": label_fidelity["accuracy"],
                  "fid_train": round(fid["synthetic_vs_real_train"]["fid"], 2),
                  "fid_ref_same_n": round(fid[et.same_n_key(fid)]["fid"], 2),
                  "nn_median_syn": round(mem["median_nn_dist_synthetic_to_train"], 3),
                  "nn_median_real": round(mem["median_nn_dist_real_heldout_to_train"], 3),
                  "frac_below_p01": mem["frac_synthetic_below_real_p01"], "finite": finite,
                  "seconds": metrics["seconds"]}))
