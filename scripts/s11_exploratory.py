"""EXPLORATORY (S11 Part 4, decision 67): robustness and attention rollout on Stanford-small VALIDATION tiles only.

  python scripts/s11_exploratory.py [--skip-robustness] [--skip-attention]

Labelled exploratory; never used for claims of benefit. Models: classical baseline, lambda 0.5, added-data lambda 1 and
real64 (3 seeds each, final-step checkpoints, loaded only through checkpoint.py and checked against the Gate B freeze
list). No test role is read.
(a) Robustness: the seven fixed perturbations of src/crcdiff/exploratory.py (protocol section 7; blur at sigma 1 and 2),
    each computed once with fixed seeds and used for every model. Macro-F1 and accuracy drops (clean - perturbed,
    points) per model; 95 % tile-level bootstrap interval (2,000 resamples, same indices for all models and conditions)
    of the seed-averaged drop, plus the SD of the per-seed drops.
(b) Attention rollout on 100 validation tiles per class (900, seeded), float32, eval mode. The hook is validated first
    (per-head attention equals softmax(QK^T/sqrt(d)) computed by hand on a small ViT; rollout rows sum to 1); if the
    check fails, (b) is dropped and the output says so. Entropy and top-10 % patch mass per arm (seed-averaged per
    image) with 95 % bootstrap intervals over images, plus the seed SD.
Outputs: docs/s11_exploratory.md, docs/s11_exploratory.json, runs/s11_exploratory/*.npz (outside Git, hashes in the
ledger "evaluation" rows with test_evaluated = false).
"""
import argparse
import io
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from crcdiff import checkpoint, exploratory as ex, gate_b, ledger  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import config_hash, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_bytes, sha256_file  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.train import _normaliser, predict  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
FILES = [ROOT / "config" / f for f in ("amendment1.yaml", "baselines_s3.yaml", "s8_arms.yaml", "s11.yaml")]
ARMS = ("classical", "lambda0.5", "adddata_lam1", "real64")
OUT = ROOT / "runs" / "s11_exploratory"
LABEL = "EXPLORATORY (validation data only; not used for claims of benefit)"


def models_from_freeze():
    rows = [r for r in gate_b.read_csv(ROOT / "docs" / "gateB_checkpoints.csv") if r["role"] == "starc9" and r["arm"] in ARMS]
    if len(rows) != 3 * len(ARMS):
        raise SystemExit(f"expected {3 * len(ARMS)} exploratory models in the freeze list, found {len(rows)}")
    return sorted(rows, key=lambda r: (ARMS.index(r["arm"]), int(r["seed"])))


def open_model(cfg, r, dev):
    ck = checkpoint.load_final_checkpoint(ROOT / r["checkpoint_path"], experiment_id=r["experiment_id"], ledger_path=LEDGER)
    if ck["sha256"] != r["sha256"]:
        raise SystemExit(f"{r['experiment_id']}: checkpoint differs from the freeze list")
    m = build_vit(cfg["model"]["vit"], len(cfg["starc9"]["classes"]), cfg["image"]["resolution"], 0)
    checkpoint.restore(m, ck["state"]["model"])
    return m.to(dev).eval(), _normaliser(ck["state"]["mean"], ck["state"]["std"], dev)


def f1_acc(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(np.float64)
    d = cm.sum(1) + cm.sum(0)
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean()), float(tp.sum() / len(y))


def npz_bytes(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def register(name, data, cfg, hashes, metrics):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.npz"
    path.write_bytes(data)
    ledger.append(LEDGER, {"experiment_id": f"s11_exploratory_{name}", "status": "completed",
                           "config_hash": config_hash({"s11_exploratory": cfg["s11"]["exploratory"]}),
                           "manifest_hashes": hashes, "metrics": metrics, "external_evaluation_tool": False,
                           "test_evaluated": False, "eval_role": "val", "label": LABEL,
                           "outputs": {"path": (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(),
                                       "sha256": sha256_bytes(data)},
                           **ledger.git_state(ROOT)}, kind="evaluation")


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def robustness(cfg, models, x, y, hashes, dev, log):
    e = cfg["s11"]["exploratory"]
    k, nb = len(cfg["starc9"]["classes"]), int(e["bootstrap_resamples"])
    conds = ("clean", *ex.PERTURBATIONS)
    preds = np.empty((len(models), len(conds), len(y)), dtype=np.uint8)
    tile_sha = {}
    for ci_, c in enumerate(conds):
        t0 = time.time()
        xc = x if c == "clean" else ex.perturb(x, c, int(e["perturbation_seed"]), dev)
        tile_sha[c] = sha256_bytes(xc.numpy().tobytes())
        for mi, r in enumerate(models):
            m, norm = open_model(cfg, r, dev)
            preds[mi, ci_] = predict(m, xc, norm, cfg["train"]["eval_batch_size"], cfg["train"]["amp_dtype"]).argmax(1).cpu().numpy()
            del m
            torch.cuda.empty_cache()
        log(f"robustness {c}: {time.time() - t0:.0f}s")
    rng = np.random.default_rng(int(e["bootstrap_seed"]))
    boots = [rng.integers(0, len(y), len(y)) for _ in range(nb)]
    full = np.array([[f1_acc(y, preds[mi, c].astype(np.int64), k) for c in range(len(conds))] for mi in range(len(models))])
    B = np.empty((len(models), len(conds), nb, 2))
    for b, idx in enumerate(boots):
        yb = y[idx]
        for mi in range(len(models)):
            for c in range(len(conds)):
                B[mi, c, b] = f1_acc(yb, preds[mi, c, idx].astype(np.int64), k)
    rows = []
    for arm in ARMS:
        mis = [i for i, r in enumerate(models) if r["arm"] == arm]
        for c in range(1, len(conds)):
            rec = {"arm": arm, "perturbation": conds[c]}
            for j, met in enumerate(("macro_f1", "accuracy")):
                per = [100 * (full[i, 0, j] - full[i, c, j]) for i in mis]
                boot = 100 * (B[mis, 0, :, j] - B[mis, c, :, j]).mean(0)
                rec.update({f"{met}_clean_mean": float(np.mean(full[mis, 0, j])), f"{met}_pert_mean": float(np.mean(full[mis, c, j])),
                            f"{met}_drop_points_mean": statistics.mean(per), f"{met}_drop_points_seed_sd": statistics.stdev(per),
                            f"{met}_drop_points_ci95": ci(boot), f"{met}_drop_points_per_seed": per})
            rows.append(rec)
    data = npz_bytes(preds=preds, y=y.astype(np.int16), models=np.array([r["experiment_id"] for r in models]),
                     conditions=np.array(conds))
    register("robustness", data, cfg, hashes, {"label": LABEL, "rows": rows, "perturbed_tile_sha256": tile_sha,
                                                "ci": "tile-level bootstrap, 2,000 resamples, same indices for all"})
    return rows


@torch.no_grad()
def hook_self_check(dev) -> tuple[bool, str]:
    """Validate the recorder against a hand computation on a small ViT (same check as the test suite)."""
    torch.manual_seed(0)
    m = build_vit({"patch_size": 4, "num_layers": 2, "num_heads": 2, "hidden_dim": 16, "mlp_dim": 32, "dropout": 0.0},
                  3, 16, 0).to(dev).eval()
    x = torch.rand(3, 3, 16, 16, device=dev)
    ln_in = {}
    blk = m.encoder.layers[0]
    h = blk.ln_1.register_forward_hook(lambda mod, i, o: ln_in.__setitem__("x", o.detach()))
    with torch.no_grad():
        ref_out = m(x)
        with ex.AttentionRecorder(m) as rec:
            out = m(x)
    h.remove()
    att = rec.maps[0]
    a = blk.self_attention
    d = a.embed_dim // a.num_heads
    qkv = ln_in["x"] @ a.in_proj_weight.T + a.in_proj_bias
    q, kk, _ = qkv.chunk(3, -1)
    q = q.view(3, -1, a.num_heads, d).transpose(1, 2)
    kk = kk.view(3, -1, a.num_heads, d).transpose(1, 2)
    manual = torch.softmax(q @ kk.transpose(-1, -2) / d ** 0.5, -1)
    err = float((manual - att).abs().max())
    r = ex.rollout(rec.maps)
    rows_err = float((r.sum(-1) - 1).abs().max())
    same = bool(torch.allclose(out, ref_out, atol=1e-5))
    ok = err < 1e-5 and rows_err < 1e-5 and same and len(rec.maps) == 2
    return ok, f"max |hook - manual| {err:.2e}, max |row sum - 1| {rows_err:.2e}, output unchanged {same}"


def attention(cfg, models, x, y, hashes, dev, log):
    e = cfg["s11"]["exploratory"]
    ok, msg = hook_self_check(dev)
    log(f"attention hook check: {'PASS' if ok else 'FAIL'} ({msg})")
    if not ok:
        return {"status": "dropped", "reason": f"hook could not be validated: {msg}"}
    per_class, g = int(e["attention_tiles_per_class"]), np.random.default_rng(int(e["attention_seed"]))
    idx = np.sort(np.concatenate([g.choice(np.flatnonzero(y == c), per_class, replace=False)
                                  for c in range(len(cfg["starc9"]["classes"]))]))
    xs = x[idx]
    ent, top = np.empty((len(models), len(idx))), np.empty((len(models), len(idx)))
    for mi, r in enumerate(models):
        m, norm = open_model(cfg, r, dev)
        m.float()
        with torch.no_grad(), ex.AttentionRecorder(m) as rec:
            for i in range(0, len(xs), 100):
                rec.reset()
                m(norm(xs[i:i + 100].to(dev).float().div(255)))
                p = ex.cls_patch_distribution(ex.rollout(rec.maps))
                ee, tt = ex.concentration(p, float(e["top_mass_frac"]))
                ent[mi, i:i + len(p)], top[mi, i:i + len(p)] = ee.cpu().numpy(), tt.cpu().numpy()
        del m
        torch.cuda.empty_cache()
    rng = np.random.default_rng(int(e["bootstrap_seed"]) + 1)
    boots = [rng.integers(0, len(idx), len(idx)) for _ in range(int(e["bootstrap_resamples"]))]
    rows = []
    for arm in ARMS:
        mis = [i for i, r in enumerate(models) if r["arm"] == arm]
        rec_ = {"arm": arm}
        for name, v in (("entropy_nats", ent), ("top10_mass", top)):
            img = v[mis].mean(0)  # seed-averaged per image
            rec_.update({f"{name}_mean": float(img.mean()), f"{name}_ci95": ci(np.array([img[b].mean() for b in boots])),
                         f"{name}_seed_sd": statistics.stdev(float(v[i].mean()) for i in mis)})
        rows.append(rec_)
    data = npz_bytes(entropy=ent.astype(np.float32), top_mass=top.astype(np.float32), tile_index=idx.astype(np.int32),
                     models=np.array([r["experiment_id"] for r in models]))
    out = {"status": "ok", "hook_check": msg, "n_images": int(len(idx)), "n_patches": 64,
           "top_k": int(np.ceil(float(e["top_mass_frac"]) * 64)), "rows": rows}
    register("attention", data, cfg, hashes, {"label": LABEL, **out})
    return out


def handoff_md(rob, att):
    out = [f"**Exploratory ({LABEL})**", ""]
    if rob:
        out.append("Robustness, macro-F1 drop in points (mean over 7 perturbations; worst):")
        for arm in ARMS:
            rs = [r for r in rob if r["arm"] == arm]
            w = max(rs, key=lambda r: r["macro_f1_drop_points_mean"])
            out.append(f"- {arm}: {statistics.mean(r['macro_f1_drop_points_mean'] for r in rs):.2f}; worst {w['perturbation']} "
                       f"{w['macro_f1_drop_points_mean']:.2f} (CI {w['macro_f1_drop_points_ci95'][0]:.2f}.."
                       f"{w['macro_f1_drop_points_ci95'][1]:.2f}, seed SD {w['macro_f1_drop_points_seed_sd']:.2f})")
    if att:
        if att["status"] != "ok":
            out.append(f"Attention: DROPPED ({att['reason']}).")
        else:
            out.append(f"Attention rollout ({att['n_images']} val tiles; hook check {att['hook_check']}): "
                       + "; ".join(f"{r['arm']} entropy {r['entropy_nats_mean']:.3f} "
                                   f"({r['entropy_nats_ci95'][0]:.3f}-{r['entropy_nats_ci95'][1]:.3f}), top-"
                                   f"{att['top_k']} mass {r['top10_mass_mean']:.3f}" for r in att["rows"]) + ".")
    return "\n".join(out)


def markdown(rob, att):
    out = [f"# S11 exploratory analyses: {LABEL}", "", "Generated by scripts/s11_exploratory.py. Stanford-small "
           "validation tiles; final-step checkpoints; drops = clean - perturbed in points; intervals are 95 % "
           "tile-level (robustness) or image-level (attention) bootstrap intervals of the seed-averaged value.", ""]
    if rob:
        out += ["## Robustness", "", "|arm|perturbation|clean F1|perturbed F1|F1 drop|95% CI|seed SD|acc drop|95% CI|",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rob:
            out.append(f"|{r['arm']}|{r['perturbation']}|{r['macro_f1_clean_mean']:.4f}|{r['macro_f1_pert_mean']:.4f}|"
                       f"{r['macro_f1_drop_points_mean']:.2f}|{r['macro_f1_drop_points_ci95'][0]:.2f} to "
                       f"{r['macro_f1_drop_points_ci95'][1]:.2f}|{r['macro_f1_drop_points_seed_sd']:.2f}|"
                       f"{r['accuracy_drop_points_mean']:.2f}|{r['accuracy_drop_points_ci95'][0]:.2f} to "
                       f"{r['accuracy_drop_points_ci95'][1]:.2f}|")
        out.append("")
    if att:
        out += ["## Attention rollout", ""]
        if att["status"] != "ok":
            out.append(f"Dropped: {att['reason']}")
        else:
            out += [f"{att['n_images']} validation tiles (100 per class); hook check: {att['hook_check']}; top-k = "
                    f"{att['top_k']} of 64 patches.", "", "|arm|entropy (nats)|95% CI|seed SD|top-k mass|95% CI|seed SD|",
                    "|---|---|---|---|---|---|---|"]
            for r in att["rows"]:
                out.append(f"|{r['arm']}|{r['entropy_nats_mean']:.4f}|{r['entropy_nats_ci95'][0]:.4f}-"
                           f"{r['entropy_nats_ci95'][1]:.4f}|{r['entropy_nats_seed_sd']:.4f}|{r['top10_mass_mean']:.4f}|"
                           f"{r['top10_mass_ci95'][0]:.4f}-{r['top10_mass_ci95'][1]:.4f}|{r['top10_mass_seed_sd']:.4f}|")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--skip-attention", action="store_true")
    a = ap.parse_args()
    dev = require_cuda()
    torch.set_num_threads(2)
    cfg = load_config(FILES)
    log = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)  # noqa: E731
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    hashes = {"starc9": sha256_file(mpath)}
    x, y = load_tiles(rows_for_role(read_manifest(mpath), "val"), ROOT)
    y = y.numpy().astype(np.int64)
    models = models_from_freeze()
    old = json.loads((ROOT / "docs" / "s11_exploratory.json").read_text()) if (ROOT / "docs" / "s11_exploratory.json").exists() else {}
    rob = old.get("robustness") if a.skip_robustness else robustness(cfg, models, x, y, hashes, dev, log)
    att = old.get("attention") if a.skip_attention else attention(cfg, models, x, y, hashes, dev, log)
    res = {"label": LABEL, "robustness": rob, "attention": att, "handoff_md": handoff_md(rob, att)}
    (ROOT / "docs" / "s11_exploratory.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    (ROOT / "docs" / "s11_exploratory.md").write_text(markdown(rob, att), encoding="utf-8")
    print(res["handoff_md"], flush=True)


if __name__ == "__main__":
    main()
