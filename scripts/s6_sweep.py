"""S6 sampler/guidance sweep on the final EMA weights of the generator (decisions 24-25). No training, no pool.

  python scripts/s6_sweep.py -c config/amendment1.yaml -o generator.deterministic=false

For every DDIM steps x guidance configuration (default {25, 50} x {1.0, 1.5, 2.0, 3.0}):
1. Sample 1,000 images, balanced (111 or 112 per class), with the S5 pool seed (generator.sample.seed), so the
   initial noise of image (class, index) is the one used by the S5 periodic evaluations.
2. Label fidelity with the S3 real-data classifier, including the 9x9 requested-vs-predicted confusion matrix.
3. FID (EXTERNAL evaluation tool, flagged) vs the real training tiles (n=1000 vs 18,000) and vs Stanford-small,
   with real-vs-real floors at the same n for both, and the nearest-neighbour memorisation check.
4. Sampling time, telemetry, a grid PNG (9 rows by class, under runs/, never committed), and one ``evaluation``
   ledger row per configuration.

The generator is loaded from final.pt through ``generator.load_generator`` (checkpoint.py, verified against the
ledger's completed generator row). One process, one GPU job. Resumable: configurations that already have a row
are skipped. Writes logs/s6_sweep.md after every configuration and overwrites docs/handoff_S6.md when finished,
stopped or failed. Stops if the GPU stays above --max-temp for --hot-seconds (aborts the configuration) or thermal
slowdown is active in more than --max-thermal-frac of a configuration (stops after it). No selection rule is
applied (decision 25 is applied in review). The sealed test role (TCGA) is never read.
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

from crcdiff import checkpoint, ledger, sweep  # noqa: E402
from crcdiff import evaluation_tools as et  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.data import TEST_ROLE, load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import completed_generator, load_generator  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.metrics import label_fidelity_report  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.sampling import pool_plan, sample_items  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import _normaliser, experiment_paths, predict  # noqa: E402


def balanced_plan(n_images: int, k: int):
    """111 or 112 per class for 1,000 images over 9 classes (the S5 evaluation plan)."""
    per_class = {c: n_images // k + (1 if c < n_images % k else 0) for c in range(k)}
    return per_class, pool_plan(per_class)


def sample_images(model, g: dict, items, steps: int, guidance: float, pool_seed: int, res: int, check=None):
    """Images for ``items`` [(class, index)] (uint8, on the GPU); ``check()`` runs after every batch."""
    outs = []

    def on_batch(_chunk, imgs):
        outs.append(imgs)
        if check:
            check()

    sample_items(model, items, g, steps, guidance, pool_seed, res, g["sample"]["batch_size"], eta=g["sample"]["eta"],
                 amp_dtype=g["amp_dtype"], on_batch=on_batch)
    return torch.cat(outs)


def class_grid(syn, per_class: dict, per_row: int = 8):
    """One row per class (class order), the first ``per_row`` images of each class (uint8 H x W x 3)."""
    k, per_row = len(per_class), min(per_row, min(per_class.values()))
    starts = np.cumsum([0] + [per_class[c] for c in range(k)])
    arr = syn.permute(0, 2, 3, 1).contiguous().cpu().numpy()  # host copy for the PNG only
    return np.concatenate([np.concatenate(list(arr[starts[c]:starts[c] + per_row]), 1) for c in range(k)], 0)


def is_throttled(s: dict) -> bool:
    return any(str(s.get(k, "")).strip().lower() == "active" for k in ("hw_thermal_slowdown", "sw_thermal_slowdown"))


def telemetry_summary(smp: list) -> dict:
    temps = [s["temp_c"] for s in smp if isinstance(s.get("temp_c"), float)]
    known = [s for s in smp if "hw_thermal_slowdown" in s or "sw_thermal_slowdown" in s]
    clocks = [s["clock_gr_mhz"] for s in smp if isinstance(s.get("clock_gr_mhz"), float)]
    return {"n_samples": len(smp), "max_temp_c": max(temps) if temps else None,
            "mean_temp_c": round(sum(temps) / len(temps), 1) if temps else None,
            "mean_clock_mhz": round(sum(clocks) / len(clocks)) if clocks else None,
            "thermal_slowdown_frac": round(sum(map(is_throttled, known)) / len(known), 4) if known else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=100.0, help="configured total epochs of the generator run")
    ap.add_argument("--seed", type=int, default=0, help="generator training seed")
    ap.add_argument("--experiment-id", default="s5_ddpm_128px_e100_seed0", help="generator experiment ID")
    ap.add_argument("--steps", default="25,50", help="comma-separated DDIM step counts")
    ap.add_argument("--guidance", default="1.0,1.5,2.0,3.0", help="comma-separated guidance scales")
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--pool-seed", type=int, default=None, help="default: generator.sample.seed (as in S5)")
    ap.add_argument("--classifier-id", default="s3_vit_b16_128px_classical_lr0.0001_seed0")
    ap.add_argument("--classifier-config", action="append", default=None,
                    help="config files of the classifier (default: amendment1 + baselines_s3)")
    ap.add_argument("--fid-batch-size", type=int, default=200)
    ap.add_argument("--status", default="Fully executed", help="ledger status label (Smoke-tested for smoke runs)")
    ap.add_argument("--tag", default="", help="suffix of the evaluation IDs (smoke runs)")
    ap.add_argument("--ledger", default=None, help="ledger for the evaluation rows (default: paths.ledger)")
    ap.add_argument("--max-temp", type=float, default=86.0)
    ap.add_argument("--hot-seconds", type=float, default=300.0)
    ap.add_argument("--max-thermal-frac", type=float, default=0.10)
    ap.add_argument("--telemetry-interval", type=float, default=15.0)
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--handoff", default="docs/handoff_S6.md")
    add_cli(ap)
    a = ap.parse_args()
    cfg = load_config(a.config, a.override)
    cfg["generator"]["epochs"], cfg["seed"] = a.epochs, a.seed
    g, classes, res = cfg["generator"], cfg["starc9"]["classes"], cfg["image"]["resolution"]
    gen_id, chash, k = a.experiment_id, config_hash(cfg), len(classes)
    gen_ledger = experiment_paths(cfg, gen_id, ROOT)["ledger"]
    out_ledger = Path(a.ledger) if a.ledger else gen_ledger
    logs = ROOT / a.logs
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "s6_sweep.log"
    pool_seed = g["sample"]["seed"] if a.pool_seed is None else a.pool_seed
    configs = sweep.grid([int(s) for s in a.steps.split(",")], [float(w) for w in a.guidance.split(",")])
    run = completed_generator(cfg, gen_id, ROOT)
    if run is None:
        sys.exit(f"{gen_id}: no completed generator run with this config hash ({chash}) in the ledger")
    gen_sha = run["final_checkpoint_sha256"]
    per_class, items = balanced_plan(a.n_images, k)

    def note(msg: str) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    def eval_id(steps, guidance):
        return sweep.config_id(gen_id, steps, guidance) + (f"_{a.tag}" if a.tag else "")

    def read_row(steps, guidance):
        rows = [r for r in ledger.read(out_ledger, kind="evaluation") if r["experiment_id"] == eval_id(steps, guidance)
                and r.get("generator_checkpoint_sha256") == gen_sha and r["metrics"]["sampling"]["n"] == a.n_images
                and r["metrics"]["sampling"]["pool_seed"] == pool_seed]
        return rows[-1] if rows else None

    ctx = {}

    def setup():
        """Load generator, classifier, Inception and the real features once (only if a configuration is pending)."""
        dev = require_cuda()
        torch.set_num_threads(2)
        t0 = time.time()
        eval_role = cfg["train"]["eval_role"]
        assert eval_role != TEST_ROLE and cfg["starc9"]["roles"][eval_role] == "stanford_small"
        mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
        mrows = read_manifest(mpath)
        train_rows, val_rows = rows_for_role(mrows, "train"), rows_for_role(mrows, eval_role)
        assert {r["role"] for r in train_rows} == {"train"} and {r["role"] for r in val_rows} == {eval_role}
        model, sha, _ = load_generator(cfg, gen_id, ROOT, "ema")  # final.pt, ledger-verified
        assert sha == gen_sha
        ccfg = load_config(a.classifier_config or [ROOT / "config" / "amendment1.yaml", ROOT / "config" / "baselines_s3.yaml"])
        cpaths = experiment_paths(ccfg, a.classifier_id, ROOT)
        cruns = [r for r in ledger.read(cpaths["ledger"], kind="run") if r["experiment_id"] == a.classifier_id]
        if not cruns:
            raise sweep.Stop(sweep.FAILED, f"{a.classifier_id}: no run row in the ledger")
        crun = cruns[-1]
        cck = checkpoint.load_checkpoint(cpaths["best"], experiment_id=a.classifier_id, config_hash=crun["config_hash"],
                                         ledger_path=cpaths["ledger"])
        if cck["sha256"] != crun["checkpoint_sha256"]:
            raise sweep.Stop(sweep.FAILED, "best.pt is not the checkpoint recorded by the classifier's run row")
        clf = build_vit(ccfg["model"]["vit"], k, ccfg["image"]["resolution"], ccfg["seed"])
        checkpoint.restore(clf, cck["state"]["model"])
        clf.to(dev).eval()
        inc, fid_net = et.inception()
        f_train = et.features(inc, load_tiles(train_rows, ROOT)[0], a.fid_batch_size)
        f_val = et.features(inc, load_tiles(val_rows, ROOT)[0], a.fid_batch_size)
        torch.cuda.empty_cache()
        ctx.update(dev=dev, model=model, clf=clf, norm=_normaliser(cck["state"]["mean"], cck["state"]["std"], dev),
                   ccfg=ccfg, clf_sha=cck["sha256"], clf_best_step=crun["metrics"]["best_step"], inc=inc, fid_net=fid_net,
                   f_train=f_train, f_val=f_val, ref=cfg["starc9"]["roles"][eval_role], mpath=mpath,
                   manifest_sha=sha256_file(mpath))
        del cck
        note(f"setup done in {time.time() - t0:.0f} s (generator final.pt {gen_sha[:16]}, classifier {ctx['clf_sha'][:16]})")

    def evaluate(steps, guidance):
        if not ctx:
            setup()
        dev, eid = ctx["dev"], eval_id(steps, guidance)
        note(f"start {eid}")
        t_start = time.time()
        torch.cuda.reset_peak_memory_stats(dev)
        n_hot = max(1, int(a.hot_seconds / a.telemetry_interval))
        with Sampler(interval=a.telemetry_interval) as tel:
            def check():
                temps = [s.get("temp_c") for s in list(tel.samples)[-n_hot:]]
                if len(temps) == n_hot and all(isinstance(t, float) and t > a.max_temp for t in temps):
                    raise sweep.Stop(sweep.STOPPED, f"thermal: GPU above {a.max_temp:g} C for {a.hot_seconds:g} s "
                                                    f"during {eid} (last {temps[-1]:g} C); configuration aborted")

            t0 = time.time()
            syn = sample_images(ctx["model"], g, items, steps, guidance, pool_seed, res, check)
            torch.cuda.synchronize()
            sample_s = time.time() - t0
            y_syn = torch.tensor([c for c, _ in items], device=dev)
            pred = predict(ctx["clf"], syn, ctx["norm"], ctx["ccfg"]["train"]["eval_batch_size"],
                           ctx["ccfg"]["train"]["amp_dtype"]).argmax(1)
            lf = {**label_fidelity_report(y_syn.tolist(), pred.tolist(), classes),
                  "classifier_experiment_id": a.classifier_id, "classifier_checkpoint_sha256": ctx["clf_sha"],
                  "classifier_best_step": ctx["clf_best_step"]}
            f_syn = et.features(ctx["inc"], syn, a.fid_batch_size)
            f_train, f_val, ref = ctx["f_train"], ctx["f_val"], ctx["ref"]
            fid = et.fid_report(f_syn, f_train, f_val, ref, seed=0)
            idx_t = et.same_n_subsample(len(f_train), len(f_syn), 0, f_train.device)
            fid[f"reference_real_train_same_n_vs_real_{ref}"] = {**et.fid_from_features(f_train[idx_t], f_val),
                                                                 "subsample_seed": 0}
            mem = et.memorisation_check(f_syn, f_val[et.same_n_subsample(len(f_val), len(f_syn), 0, f_val.device)], f_train)
            peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
            smp = list(tel.samples)
        grid_dir = ROOT / "runs" / "s6_sweep" / gen_id
        grid_dir.mkdir(parents=True, exist_ok=True)
        grid_path = grid_dir / f"{eid}_grid.png"
        Image.fromarray(class_grid(syn, per_class)).save(grid_path)
        finite = all(np.isfinite(v["fid"]) for v in fid.values())
        metrics = {"label_fidelity": lf, "fid": fid, "memorisation": mem,
                   "sampling": {"n": len(items), "per_class": per_class, "sampler": "ddim", "steps": steps,
                                "eta": g["sample"]["eta"], "guidance": guidance, "pool_seed": pool_seed, "weights": "ema",
                                "batch_size": g["sample"]["batch_size"], "amp_dtype": g["amp_dtype"],
                                "seconds": round(sample_s, 1)},
                   "telemetry": telemetry_summary(smp), "peak_vram_gib": round(peak, 2), "all_finite": finite,
                   "seconds": round(time.time() - t_start, 1)}
        ledger.append(out_ledger, {
            "experiment_id": eid, "status": a.status, "config_hash": chash, "epoch": a.epochs,
            "manifest_hashes": {"starc9": ctx["manifest_sha"]}, "metrics": metrics, "generator_experiment_id": gen_id,
            "generator_checkpoint_sha256": gen_sha, "generator_checkpoint": "final.pt (EMA)", "sweep": "s6_sampler_guidance",
            "reference_set": ref, "evaluation_network": ctx["fid_net"], "grid_png": grid_path.relative_to(ROOT).as_posix(),
            "external_evaluation_tool": True, "test_evaluated": False, **ledger.git_state(ROOT)}, kind="evaluation")
        note(f"end {eid} {json.dumps({'label_fidelity': lf['accuracy'], 'fid_train': fid['synthetic_vs_real_train']['fid'], 'sample_s': round(sample_s, 1), 'seconds': metrics['seconds'], 'peak_vram_gib': round(peak, 2), 'telemetry': metrics['telemetry']})}")

    cfg_args = " ".join([f"-c {c}" for c in a.config] + [f"-o {o}" for o in a.override])
    resume_cmd = f"python scripts/s6_sweep.py {cfg_args}" + (
        "" if a.experiment_id == "s5_ddpm_128px_e100_seed0" else f" --experiment-id {a.experiment_id}")
    opts = {"generator_id": gen_id, "configs": configs, "table_path": logs / "s6_sweep.md",
            "table_name": f"{a.logs}/s6_sweep.md", "handoff_path": ROOT / a.handoff, "ledger_path": out_ledger,
            "resume_cmd": resume_cmd, "max_thermal_frac": a.max_thermal_frac}
    try:
        with ledger._locked(logs / "s6_sweep", timeout=2):  # single instance: a second sweep exits at once
            note(f"sweep start: {len(configs)} configurations, n={a.n_images}, pool seed {pool_seed}, config {chash}")
            status, reason = sweep.drive(opts, evaluate, read_row, out=lambda s: (print(s, flush=True), note(s)))
            note(f"sweep end: {status} {reason}")
    except TimeoutError:
        print("another s6_sweep.py is already running (lock logs/s6_sweep.lock); not started")
        sys.exit(2)
    sys.exit(0 if status == sweep.FINISHED else 1)


if __name__ == "__main__":
    main()
