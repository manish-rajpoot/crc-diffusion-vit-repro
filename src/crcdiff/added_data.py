"""Added-data arm (decision 55): every optimiser step = the baseline's real batch PLUS a synthetic batch.

Step ``s`` of seed ``k`` uses
  * real:      ``batch_indices(N_real, real_per_step, k, s)`` -- exactly the real-only (lambda = 0) index stream of the
               classical baseline of seed ``k``, augmented with the baseline's own augmentation seed (``augment(.., k, s)``),
               so the real half of every batch is identical to the baseline batch of that step;
  * synthetic: ``batch_indices(N_syn, synthetic_per_step, k + synthetic_stream_seed_offset, s)`` over the lambda prefix
               of the nested pool (per-class pool indices [0, lambda x N_real_per_class), requested-class labels),
               augmented with seed ``k + offset``.
The two halves are concatenated (real first) into one batch and the loss is the mean over all of it. Real samples
seen = total_steps x real_per_step (720,000 = the baseline), synthetic samples seen = total_steps x synthetic_per_step.
Schedule, optimiser, normalisation (real training tiles only), evaluation (real validation tiles only), checkpoints and
resume are those of :func:`crcdiff.train.train_run`. The test role is never read here.

Compute-matched control (decision 63, S11): with ``train.added_data.second_part: real`` the second half of every batch is
32 further REAL training tiles, ``batch_indices(N_real, extra_real_per_step, k + extra_real_stream_seed_offset, s)``
(the same sampling law as the synthetic stream: seeded per-epoch permutations, uniform over the 18,000 real training
tiles), augmented with seed ``k + offset``. Part A is unchanged (the baseline stream), lambda must be 0 and no synthetic
tile is read. Real samples seen = total_steps x 64. Internally the second part keeps the ``synthetic_*`` setting names.
"""
from __future__ import annotations

import math
import time

from . import checkpoint, ledger
from .config import config_hash, require
from .data import TEST_ROLE, TestSealError, augment, batch_indices, channel_stats
from .device import require_cuda, set_determinism
from .models import build_vit, init_fingerprint
from .train import AMP_DTYPES, DONE, NonFiniteLossError, _amp, _normaliser, completed_run, evaluate, experiment_paths, \
    lr_at, note_start


SECOND_PARTS = ("synthetic", "real")


def settings(cfg: dict) -> dict:
    a = require(cfg, "train.added_data")
    mode = a.get("second_part", "synthetic")
    if mode not in SECOND_PARTS:
        raise ValueError(f"train.added_data.second_part must be one of {SECOND_PARTS}")
    if mode == "real":  # compute-matched control (decision 63)
        out = {"second_part": "real", "real_per_step": int(a["real_per_step"]),
               "synthetic_per_step": int(a["extra_real_per_step"]),
               "lambda": float((cfg["train"].get("synthetic") or {}).get("lambda", 0) or 0),
               "synthetic_stream_seed_offset": int(a["extra_real_stream_seed_offset"])}
        if out["lambda"] != 0:
            raise ValueError("the real64 control reads no synthetic tiles: train.synthetic.lambda must be 0")
    else:
        out = {"second_part": "synthetic", "real_per_step": int(a["real_per_step"]),
               "synthetic_per_step": int(a["synthetic_per_step"]),
               "lambda": float(require(cfg, "train.synthetic.lambda")),
               "synthetic_stream_seed_offset": int(a["synthetic_stream_seed_offset"])}
        if out["lambda"] <= 0:
            raise ValueError("the added-data arm needs train.synthetic.lambda > 0")
    if out["real_per_step"] != int(cfg["train"]["batch_size"]):
        raise ValueError("added_data.real_per_step must equal train.batch_size (the baseline's real batch)")
    if out["synthetic_stream_seed_offset"] <= 0:
        raise ValueError("the synthetic stream needs its own seed (offset > 0)")
    return out


def batch_parts(n_real: int, n_syn: int, s: dict, seed: int, step: int):
    """(real indices, synthetic indices) of optimiser step ``step`` (CPU int64; pure functions of their arguments)."""
    return (batch_indices(n_real, s["real_per_step"], seed, step),
            batch_indices(n_syn, s["synthetic_per_step"], seed + s["synthetic_stream_seed_offset"], step))


def build_batch(x_real, y_real, x_syn, y_syn, ridx, sidx, aug: dict, seed: int, offset: int, step: int):
    """Float [0, 1] batch (real first, then synthetic) on the device of ``x_real``, labels, and the real-part count."""
    import torch

    dev = x_real.device
    xr = x_real[ridx.to(dev)].float().div(255)
    xs = x_syn[sidx].to(dev, non_blocking=True).float().div(255)  # synthetic tiles stay in host RAM
    if aug["kind"] == "classical":
        xr, xs = augment(xr, aug, seed, step), augment(xs, aug, seed + offset, step)
    return torch.cat([xr, xs]), torch.cat([y_real[ridx.to(dev)], y_syn[sidx].to(dev)]), len(ridx)


def stream_counts(n_real: int, n_syn: int, s: dict, seed: int, total_steps: int, y_real=None, y_syn=None) -> dict:
    """Samples seen over [0, total_steps): real / synthetic totals and, with labels, per-class counts of each part.

    For the real64 control (``second_part == "real"``) both parts are real: ``y_syn`` is the real label vector, the
    per-class counts are reported as part A / part B and every sample is a real sample."""
    import torch

    real_b = s.get("second_part") == "real"
    out = {"real_samples_seen": total_steps * (s["real_per_step"] + (s["synthetic_per_step"] if real_b else 0)),
           "synthetic_samples_seen": 0 if real_b else total_steps * s["synthetic_per_step"]}
    if y_real is not None:
        k = int(max(y_real.max(), y_syn.max())) + 1
        pr, ps = torch.zeros(k, dtype=torch.long), torch.zeros(k, dtype=torch.long)
        yr, ys = y_real.cpu(), y_syn.cpu()
        for step in range(total_steps):
            ri, si = batch_parts(n_real, n_syn, s, seed, step)
            pr += torch.bincount(yr[ri], minlength=k)
            ps += torch.bincount(ys[si], minlength=k)
        if real_b:
            out["per_class_real_part_a_samples_seen"], out["per_class_real_part_b_samples_seen"] = pr.tolist(), ps.tolist()
            out["per_class_real_samples_seen"] = (pr + ps).tolist()
        else:
            out["per_class_real_samples_seen"], out["per_class_synthetic_samples_seen"] = pr.tolist(), ps.tolist()
    return out


def check_synthetic(cfg: dict, synthetic, s: dict, n_classes: int):
    x_syn, y_syn, info = synthetic
    scfg = cfg["train"]["synthetic"]
    if info["lambda"] != s["lambda"] or info["pool_manifest_sha256"] != scfg["pool_manifest_sha256"]:
        raise ValueError("synthetic tiles do not belong to this run's lambda / pool manifest")
    want = round(s["lambda"] * int(scfg["n_real_per_class"]) * n_classes)
    if len(x_syn) != want or len(y_syn) != want or info["n_synthetic"] != want:
        raise ValueError(f"expected {want} synthetic tiles, got {len(x_syn)}")
    if x_syn.is_cuda:
        raise ValueError("the synthetic pool must stay in host RAM")
    if int(y_syn.min()) < 0 or int(y_syn.max()) >= n_classes:
        raise ValueError("synthetic labels out of range")


def added_data_run(cfg: dict, experiment_id: str, train, val, synthetic, manifest_hashes: dict, root, log=print,
                   telemetry=None, extra_row: dict | None = None) -> dict:
    """Train one ViT from random init with real + synthetic batches; validation only; ledger row; final.pt kept."""
    import torch
    import torch.nn.functional as F

    dev = require_cuda()
    t, seed, chash = cfg["train"], cfg["seed"], config_hash(cfg)
    s = settings(cfg)
    determinism = set_determinism(t["deterministic"])
    total, warmup = require(cfg, "train.total_steps"), require(cfg, "train.warmup_steps")
    eval_every, aug = require(cfg, "train.eval_every"), t["augmentation"]
    if aug["kind"] != "classical":
        raise ValueError("the added-data arm uses classical augmentation on both parts (decision 55)")
    if t["eval_role"] == TEST_ROLE:
        raise TestSealError("train.eval_role is the test role: model selection on the test set is not allowed")
    if t["amp_dtype"] not in AMP_DTYPES:
        raise ValueError(f"amp_dtype must be one of {AMP_DTYPES}")
    done = completed_run(cfg, experiment_id, root)
    if done:
        log(f"{experiment_id}: already complete in the ledger, not repeated")
        return done
    paths, classes = experiment_paths(cfg, experiment_id, root), cfg["starc9"]["classes"]
    (x_tr, y_tr), (x_va, y_va) = train, val
    real_b = s["second_part"] == "real"
    if real_b:
        if synthetic is not None:
            raise ValueError("the real64 control reads no synthetic tiles")
    else:
        check_synthetic(cfg, synthetic, s, len(classes))
    mean, std = channel_stats(x_tr)  # real training tiles only, as in every other arm
    norm = _normaliser(mean, std, dev)
    x_tr, y_tr, x_va = x_tr.to(dev), y_tr.to(dev), x_va.to(dev)
    if real_b:  # part B gathers further real tiles from the same GPU tensor
        x_syn, y_syn = x_tr, y_tr
        syn_info = {"lambda": 0.0, "n_synthetic": 0, "second_part": "real", "pool_manifest_sha256": None}
    else:
        x_syn, y_syn, syn_info = synthetic
    n_real, n_syn = len(x_tr), len(x_syn)
    if not real_b and not x_syn.is_pinned():
        try:
            x_syn = x_syn.pin_memory()  # faster host-to-GPU copies; execution only
        except RuntimeError:
            pass

    model = build_vit(cfg["model"]["vit"], len(classes), require(cfg, "image.resolution"), seed)
    fingerprint = init_fingerprint(model)
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    state = {"step": 0, "best": {"macro_f1": -1.0, "step": -1, "checkpoint_sha256": ""}, "history": [], "elapsed_s": 0.0,
             "resumes": 0}
    ident = {"experiment_id": experiment_id, "config_hash": chash, "ledger_path": paths["ledger"]}
    if paths["last"].exists():
        ck = checkpoint.load_checkpoint(paths["last"], **ident)
        checkpoint.restore(model, ck["state"]["model"])
        checkpoint.restore(opt, ck["state"]["optimizer"])
        state, fingerprint = ck["state"]["progress"], ck["state"]["init_fingerprint"]
        state["resumes"] += 1
    note_start(state, root, log, experiment_id)
    torch.manual_seed(seed * 1_000_003 + state["step"])
    torch.cuda.reset_peak_memory_stats(dev)

    def save(path, payload, step):
        return checkpoint.save_checkpoint(path, payload, experiment_id=experiment_id, config_hash=chash, step=step,
                                          ledger_path=paths["ledger"], root=root)

    t0, loss_sum, loss_n = time.time(), 0.0, 0
    for step in range(state["step"], total):
        lr = lr_at(step, t["lr"], warmup, total)
        for g in opt.param_groups:
            g["lr"] = lr
        ridx, sidx = batch_parts(n_real, n_syn, s, seed, step)
        x, y, _ = build_batch(x_tr, y_tr, x_syn, y_syn, ridx, sidx, aug, seed, s["synthetic_stream_seed_offset"], step)
        with torch.autocast("cuda", dtype=_amp(t["amp_dtype"])):
            loss = F.cross_entropy(model(norm(x)), y, label_smoothing=t["label_smoothing"])  # mean over all 64
        value = loss.detach().float().item()
        if not math.isfinite(value):
            raise NonFiniteLossError(f"{experiment_id}: non-finite loss ({value}) at step {step}")
        loss.backward()
        if t["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss_sum, loss_n = loss_sum + value, loss_n + 1

        if (step + 1) % eval_every == 0 or step + 1 == total:
            m = evaluate(model, x_va, y_va, norm, t["eval_batch_size"], t["amp_dtype"], classes)
            now = time.time()
            state["elapsed_s"] += now - t0
            t0 = now
            peak = {"allocated_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                    "reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3)}
            state["peak_gpu_mem"] = {k: max(v, (state.get("peak_gpu_mem") or {}).get(k, 0)) for k, v in peak.items()}
            rec = {"step": step + 1, "lr": lr, "train_loss": loss_sum / loss_n, "elapsed_s": round(state["elapsed_s"], 1),
                   **{k: m[k] for k in ("macro_f1", "accuracy", "balanced_accuracy", "auroc_macro_ovr", "ece", "nll",
                                        "per_class_f1")}}
            loss_sum, loss_n = 0.0, 0
            state["history"].append(rec)
            state["step"] = step + 1
            if m["macro_f1"] > state["best"]["macro_f1"]:
                sha = save(paths["best"], {"model": model.state_dict(), "metrics": m, "mean": mean, "std": std,
                                           "init_fingerprint": fingerprint}, step + 1)
                state["best"] = {"macro_f1": m["macro_f1"], "step": step + 1, "checkpoint_sha256": sha, "metrics": m}
            save(paths["last"], {"model": model.state_dict(), "optimizer": opt.state_dict(), "progress": state,
                                 "init_fingerprint": fingerprint}, step + 1)
            log(f"{experiment_id} step {step + 1}/{total} lr {lr:.2e} loss {rec['train_loss']:.4f} "
                f"val_macro_f1 {m['macro_f1']:.4f} best {state['best']['macro_f1']:.4f}@{state['best']['step']} "
                f"{state['elapsed_s']:.0f}s peak_gpu_mem {state['peak_gpu_mem']['reserved_gb']:.2f} GB reserved")

    best = state["best"]
    final_sha = save(paths["final"], {"model": model.state_dict(), "metrics": state["history"][-1], "mean": mean,
                                      "std": std, "init_fingerprint": fingerprint}, total)
    seen = stream_counts(n_real, n_syn, s, seed, total, y_tr, y_syn)
    bsz = s["real_per_step"] + s["synthetic_per_step"]
    row = ledger.append(paths["ledger"], {
        "experiment_id": experiment_id, "status": DONE, "config_hash": chash, "seed": seed,
        "split_hash": manifest_hashes["starc9"], "manifest_hashes": manifest_hashes,
        "counts": {"train": n_real, t["eval_role"]: len(x_va), "optimizer_steps": total, "batch_size": bsz,
                   "samples_seen": total * bsz, "n_synthetic": 0 if real_b else n_syn, **seen},
        "batch_composition": {"second_part": "real (part B, decision 63)", "part_a": "baseline stream",
                              "part_b_stream": f"batch_indices(N_real, {s['synthetic_per_step']}, seed + "
                                               f"{s['synthetic_stream_seed_offset']}, step), uniform over the real "
                                               "training tiles", "real_per_step": s["real_per_step"],
                              "extra_real_per_step": s["synthetic_per_step"], "order": "part A then part B",
                              "loss": "mean over the whole batch",
                              "augmentation_seeds": {"part_a": seed, "part_b": seed + s["synthetic_stream_seed_offset"]}}
        if real_b else {"real_per_step": s["real_per_step"], "synthetic_per_step": s["synthetic_per_step"],
                              "order": "real then synthetic, concatenated", "loss": "mean over the whole batch",
                              "real_stream": f"batch_indices(N_real, {s['real_per_step']}, seed, step) = baseline lambda 0 stream",
                              "synthetic_stream_seed": seed + s["synthetic_stream_seed_offset"],
                              "augmentation_seeds": {"real": seed, "synthetic": seed + s["synthetic_stream_seed_offset"]}},
        "synthetic": syn_info, "lambda": s["lambda"], "pool_manifest_sha256": syn_info["pool_manifest_sha256"],
        "duration_s": round(state["elapsed_s"], 1),
        "metrics": {"selection": f"best {t['eval_role']} macro_f1", "best_step": best["step"],
                    "best": best.get("metrics"), "final": state["history"][-1], "history": state["history"],
                    "img_per_s_incl_eval": round(total * bsz / max(state["elapsed_s"], 1e-9), 1)},
        "arm": "real64" if real_b else f"adddata_lam{s['lambda']:g}", "augmentation": aug["kind"], "lr": t["lr"],
        "resolution": cfg["image"]["resolution"], "eval_role": t["eval_role"],
        "init_fingerprint": fingerprint, "pretrained": False, "external_reference": False, "test_evaluated": False,
        "checkpoint_sha256": best["checkpoint_sha256"], "final_checkpoint_sha256": final_sha,
        "test_checkpoint": "final", "normalisation": {"mean": mean, "std": std},
        "resumes": state["resumes"], "resumed_from_step": (state["resume_steps"] or [None])[0],
        "resume_steps": state["resume_steps"], "commits_touched": state["commits_touched"], "determinism": determinism,
        "telemetry": telemetry.summary() if telemetry else None,
        "execution": {"tiles_on_gpu": True, "synthetic_in_host_ram": not real_b, "torch_cpu_threads": torch.get_num_threads(),
                      "peak_gpu_mem_gb": state.get("peak_gpu_mem")},
        **(extra_row or {}), **ledger.git_state(root)})
    paths["last"].unlink(missing_ok=True)
    return row
