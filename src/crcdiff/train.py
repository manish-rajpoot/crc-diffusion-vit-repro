"""Classifier training: equal-step budget, seeded data order, per-step non-finite check,
verified checkpoint/resume, ledger rows, and the sealed final test evaluation.

Every arm gets exactly ``train.total_steps`` optimiser steps at ``train.batch_size``. Model
selection uses the validation role only; the test role is touched only by
:func:`final_test_evaluation`, which requires ``final=True`` and logs every use in the ledger.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from . import checkpoint, ledger
from .config import config_hash, require
from .data import (TEST_ROLE, TestSealError, augment, batch_indices, channel_stats, gather_mixed, load_tiles,
                   mixed_stream_counts, rows_for_role)
from .device import require_cuda, set_determinism
from .metrics import classification_metrics
from .models import build_vit, init_fingerprint

AMP_DTYPES = ("bfloat16", "float16")
DONE = "Fully executed"


class NonFiniteLossError(RuntimeError):
    pass


def _amp(name: str):
    import torch

    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def lr_at(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up, then cosine decay to zero at ``total_steps``."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def train_classifier(model, loader, tcfg: dict, epochs: int) -> dict:
    """Minimal loop used by the tiny smoke tests only (synthetic tensors)."""
    import torch
    import torch.nn.functional as F

    dev = require_cuda()
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    losses, n, t0 = [], 0, time.time()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=_amp(tcfg["amp_dtype"])):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise NonFiniteLossError(f"non-finite loss at step {len(losses)}")
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.detach().item())
            n += len(y)
    return {"samples_seen": n, "steps": len(losses), "loss_first": losses[0], "loss_last": losses[-1],
            "duration_s": round(time.time() - t0, 2)}


def _normaliser(mean, std, dev):
    import torch

    m = torch.tensor(mean, device=dev, dtype=torch.float32)[None, :, None, None]
    s = torch.tensor(std, device=dev, dtype=torch.float32)[None, :, None, None]
    return lambda x: (x - m) / s


def predict(model, x_u8, norm, batch_size: int, amp_dtype: str):
    """Float32 logits of ``model`` on a uint8 tile tensor (no augmentation), on the GPU."""
    import torch

    dev = require_cuda()
    was_training = model.training
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_u8), batch_size):
            xb = norm(x_u8[i:i + batch_size].to(dev, non_blocking=True).float().div(255))
            with torch.autocast("cuda", dtype=_amp(amp_dtype)):
                outs.append(model(xb).float())
    model.train(was_training)
    logits = torch.cat(outs)
    if not torch.isfinite(logits).all():
        raise NonFiniteLossError("non-finite logits during evaluation")
    return logits


def evaluate(model, x_u8, y, norm, batch_size: int, amp_dtype: str, class_names=None) -> dict:
    """Metrics of ``model`` on an in-RAM uint8 tile tensor (no augmentation)."""
    logits = predict(model, x_u8, norm, batch_size, amp_dtype)
    return classification_metrics(logits.cpu().numpy(), y.cpu().numpy(), class_names)


def experiment_paths(cfg: dict, experiment_id: str, root) -> dict:
    d = Path(root) / cfg["paths"]["checkpoints"] / experiment_id
    return {"dir": d, "last": d / "last.pt", "best": d / "best.pt", "final": d / "final.pt",
            "ledger": Path(root) / cfg["paths"]["ledger"]}


def note_start(state: dict, root, log=print, name: str = "") -> None:
    """Record the commit running now and, on a resume, the step it resumed from (both go into the run row)."""
    commit = ledger.git_state(root)["git_commit"]
    state.setdefault("commits_touched", [])
    state.setdefault("resume_steps", [])
    if commit not in state["commits_touched"]:
        state["commits_touched"].append(commit)
    if state["step"] > 0:
        state["resume_steps"].append(state["step"])
        log(f"{name}: resumed from verified checkpoint at step {state['step']}")


def completed_run(cfg: dict, experiment_id: str, root):
    """The ledger row of a finished run with this experiment ID and config hash, or None."""
    rows = [r for r in ledger.read(experiment_paths(cfg, experiment_id, root)["ledger"], kind="run")
            if r["experiment_id"] == experiment_id and r["config_hash"] == config_hash(cfg) and r["status"] == DONE]
    return rows[-1] if rows else None


def synthetic_lambda(cfg: dict) -> float:
    """lambda of the run (0 = real only). Configs without a ``train.synthetic`` section are real-only (S3 hashes kept)."""
    return float((cfg["train"].get("synthetic") or {}).get("lambda", 0) or 0)


def _check_synthetic(cfg: dict, synthetic, n_real: int, n_classes: int):
    lam = synthetic_lambda(cfg)
    if lam == 0:
        if synthetic is not None:
            raise ValueError("synthetic tiles were passed to a lambda = 0 run")
        return None
    if synthetic is None:
        raise ValueError(f"lambda = {lam} but no synthetic tiles were passed")
    x_syn, y_syn, info = synthetic
    scfg = cfg["train"]["synthetic"]
    if info["lambda"] != lam or info["pool_manifest_sha256"] != scfg["pool_manifest_sha256"]:
        raise ValueError("synthetic tiles do not belong to this run's lambda / pool manifest")
    want = round(lam * n_real)
    if len(x_syn) != want or len(y_syn) != want or info["n_synthetic"] != want:
        raise ValueError(f"lambda {lam}: expected {want} synthetic tiles (lambda x N_real), got {len(x_syn)}")
    if x_syn.is_cuda:
        raise ValueError("the synthetic pool must stay in host RAM (the ViT run peaks near the 8 GB GPU limit)")
    if int(y_syn.min()) < 0 or int(y_syn.max()) >= n_classes:
        raise ValueError("synthetic labels out of range")
    return x_syn, y_syn, info


def train_run(cfg: dict, experiment_id: str, train, val, manifest_hashes: dict, root, log=print, telemetry=None,
              synthetic=None, extra_row: dict | None = None) -> dict:
    """Train one ViT from random init for exactly ``train.total_steps`` steps; evaluate on validation only.

    ``train`` and ``val`` are (uint8 tiles, labels). Resumes from this experiment's own ``last.pt``
    (verified by ``checkpoint.py``). Returns the ledger row; a finished run is not repeated.

    ``synthetic`` (lambda > 0 only, decisions 36-37) is ``(uint8 tiles in host RAM, requested-class labels, info)`` from
    ``pool.load_lambda_prefix``. Batches are drawn uniformly from the union real + synthetic with
    ``batch_indices(n_real + n_synthetic, ...)`` (index < n_real = real tile), so lambda = 0 is the real-only stream.
    Synthetic tiles are used for training only; evaluation is on the real validation tiles only.
    """
    import torch
    import torch.nn.functional as F

    dev = require_cuda()  # runtime CUDA assertion before anything else
    t, seed, chash = cfg["train"], cfg["seed"], config_hash(cfg)
    determinism = set_determinism(t["deterministic"])
    total, warmup, bs = require(cfg, "train.total_steps"), require(cfg, "train.warmup_steps"), t["batch_size"]
    eval_every = require(cfg, "train.eval_every")
    aug = t["augmentation"]
    if aug["kind"] not in ("none", "classical"):
        raise ValueError(f"unknown augmentation kind '{aug['kind']}'")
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
    syn = _check_synthetic(cfg, synthetic, len(x_tr), len(classes))
    n_real = len(x_tr)
    n_union = n_real + (len(syn[0]) if syn else 0)
    if syn:
        x_syn, y_syn_dev = syn[0], syn[1].to(dev)
    mean, std = channel_stats(x_tr)  # real training tiles only, so every arm uses the same normalisation
    norm = _normaliser(mean, std, dev)
    # Tiles live on the GPU (0.84 GB per 18k-tile role at 128 px): batches are gathered there with the same
    # seeded indices, so results do not change, and no CPU gather threads heat the laptop (whose CPU and GPU
    # share cooling). Execution-only, so deliberately not part of the config hash. Validation labels stay on the CPU.
    x_tr, y_tr, x_va = x_tr.to(dev), y_tr.to(dev), x_va.to(dev)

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
    torch.manual_seed(seed * 1_000_003 + state["step"])  # dropout stream; data order and augmentation are step-seeded

    def save(path, payload, step):
        return checkpoint.save_checkpoint(path, payload, experiment_id=experiment_id, config_hash=chash, step=step,
                                          ledger_path=paths["ledger"], root=root)

    t0, loss_sum, loss_n = time.time(), 0.0, 0
    for step in range(state["step"], total):
        lr = lr_at(step, t["lr"], warmup, total)
        for g in opt.param_groups:
            g["lr"] = lr
        # union stream (decision 37): real rows gathered on the GPU, synthetic rows in host RAM, batch order kept
        idx = batch_indices(n_union, bs, seed, step)
        xu, y = gather_mixed(idx, n_real, x_tr, y_tr, *((x_syn, y_syn_dev) if syn else ()))
        x = xu.float().div(255)
        if aug["kind"] == "classical":
            x = augment(x, aug, seed, step)
        with torch.autocast("cuda", dtype=_amp(t["amp_dtype"])):
            loss = F.cross_entropy(model(norm(x)), y, label_smoothing=t["label_smoothing"])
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
                f"{state['elapsed_s']:.0f}s")

    best = state["best"]
    # Decision 16: the sealed test set is evaluated on the FINAL-step checkpoint of every arm.
    final_sha = save(paths["final"], {"model": model.state_dict(), "metrics": state["history"][-1], "mean": mean,
                                      "std": std, "init_fingerprint": fingerprint}, total)
    seen = mixed_stream_counts(n_real, n_union - n_real, bs, seed, total)
    lam = synthetic_lambda(cfg)
    row = ledger.append(paths["ledger"], {
        "experiment_id": experiment_id, "status": DONE, "config_hash": chash, "seed": seed,
        "split_hash": manifest_hashes["starc9"], "manifest_hashes": manifest_hashes,
        "counts": {"train": len(x_tr), t["eval_role"]: len(x_va), "optimizer_steps": total, "batch_size": bs,
                   "samples_seen": total * bs, "n_synthetic": n_union - n_real, **seen},
        "synthetic": syn[2] if syn else {"lambda": 0.0, "n_synthetic": 0},
        "lambda": lam,
        "duration_s": round(state["elapsed_s"], 1),
        "metrics": {"selection": f"best {t['eval_role']} macro_f1", "best_step": best["step"],
                    "best": best.get("metrics"), "final": state["history"][-1], "history": state["history"],
                    "img_per_s_incl_eval": round(total * bs / max(state["elapsed_s"], 1e-9), 1)},
        "arm": f"lambda{lam:g}" if lam else aug["kind"], "augmentation": aug["kind"], "lr": t["lr"], "resolution": cfg["image"]["resolution"], "eval_role": t["eval_role"],
        "init_fingerprint": fingerprint, "pretrained": False, "external_reference": False, "test_evaluated": False,
        "checkpoint_sha256": best["checkpoint_sha256"], "final_checkpoint_sha256": final_sha,
        "test_checkpoint": "final", "normalisation": {"mean": mean, "std": std},
        "resumes": state["resumes"], "resumed_from_step": (state["resume_steps"] or [None])[0],
        "resume_steps": state["resume_steps"], "commits_touched": state["commits_touched"], "determinism": determinism,
        "telemetry": telemetry.summary() if telemetry else None,
        "execution": {"tiles_on_gpu": True, "synthetic_in_host_ram": bool(syn), "torch_cpu_threads": torch.get_num_threads()},
        **(extra_row or {}), **ledger.git_state(root)})
    paths["last"].unlink(missing_ok=True)  # only needed for resume; best.pt and final.pt are kept
    return row


def resolve_test_checkpoint(cfg: dict, experiment_id: str, root) -> dict:
    """The verified final-step checkpoint that the sealed test would use (reads no data; decision 16, S8 review F2).

    A run completed under this config hash must have ``final_checkpoint_sha256`` in its row. A run whose row predates
    that field (the S3 classical seed-0 baseline reused in S8) is accepted only through the ``annotation`` row that
    registered its final-step checkpoint; its own row's config hash is then used for the ledger verification.
    """
    lpath, fpath = experiment_paths(cfg, experiment_id, root)["ledger"], experiment_paths(cfg, experiment_id, root)["final"]
    run = completed_run(cfg, experiment_id, root)
    if run is not None and not run.get("final_checkpoint_sha256"):
        run = None  # pre-S4 row: only an annotation-registered final checkpoint can stand in
    if run is None:
        info = checkpoint.completed_final(lpath, experiment_id)  # raises if no row / no registered final checkpoint
        if info["source"] != "annotation" and info["config_hash"] != config_hash(cfg):
            raise RuntimeError(f"{experiment_id}: no completed training run with this config in the ledger")
    return checkpoint.load_final_checkpoint(fpath, experiment_id=experiment_id, ledger_path=lpath)


def _save_predictions(path: Path, prob, y, keys, groups) -> str:
    """float16 per-tile probabilities + labels (+ tile keys, + cluster ids) as .npz; returns the file SHA-256."""
    import io as _io

    import numpy as np

    from .manifest import sha256_bytes

    buf = _io.BytesIO()
    arrays = {"prob": np.asarray(prob, dtype=np.float16), "y": np.asarray(y, dtype=np.int16),
              "keys": np.asarray(keys, dtype=np.str_)}
    if groups is not None:
        arrays["groups"] = np.asarray(groups, dtype=np.str_)
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    import os

    os.replace(tmp, path)
    return sha256_bytes(data)


def starc9_test_loader(manifest_rows: list[dict], root):
    """Sealed STARC-9 test role (the external-site test source of the config): the cached tiles through the SAME loader as the validation role."""
    def load():
        rows = rows_for_role(manifest_rows, TEST_ROLE, final=True)
        x, y = load_tiles(rows, root)
        return x, y, {"keys": [r["cache_path"] for r in rows], "groups": None}
    return load


def final_test_evaluation(cfg: dict, experiment_id: str, manifest_rows: list[dict], manifest_hashes: dict, root,
                          final: bool = False, *, expected_sha256: str | None = None, test_role: str = TEST_ROLE,
                          build_model=None, load_test=None, class_names=None, predictions_dir=None,
                          extra_row: dict | None = None) -> dict:
    """Evaluate the FINAL-step checkpoint (decision 16) on the sealed test role. Once per final model.

    Refuses without ``final=True``. A ``final_test_eval`` ledger row is written before the test data
    is read (status ``started``) and after (``completed``), so every use of the test set is on record.
    A second evaluation of the same experiment ID or of the same checkpoint file (SHA-256) is refused, also after a
    ``started`` row without completion (a crashed evaluation is never repeated).

    Gate B (S11): with ``expected_sha256`` (the freeze-list hash) the checkpoint is resolved through
    :func:`checkpoint.load_final_checkpoint` (registered under its run's own experiment ID and config hash, equal to the
    run's final-step hash) and must equal ``expected_sha256``. ``build_model()`` returns the architecture to restore
    the verified state into (default: the STARC-9 ViT of ``cfg``); ``load_test()`` returns ``(uint8 tiles, labels,
    {"keys", "groups"})`` of the sealed role and is called only after the ``started`` row (default: the STARC-9 test
    role through the validation loader). With ``predictions_dir`` the per-tile probabilities are stored as float16
    .npz and its path and SHA-256 go into the ``completed`` row.
    """
    import numpy as np

    from .metrics import confusion_matrix

    if not final:
        raise TestSealError("the test set is sealed: pass --final explicitly to run the final evaluation")
    paths = experiment_paths(cfg, experiment_id, root)
    if expected_sha256 is None:
        ck = resolve_test_checkpoint(cfg, experiment_id, root)
    else:
        ck = checkpoint.load_final_checkpoint(paths["final"], experiment_id=experiment_id, ledger_path=paths["ledger"])
        if ck["sha256"] != expected_sha256:
            raise checkpoint.UntrustedCheckpointError(
                f"{experiment_id}: final.pt SHA-256 {ck['sha256'][:12]} differs from the frozen {expected_sha256[:12]}")
    chash = ck["run_row"]["config_hash"]
    prior = [r for r in ledger.read(paths["ledger"], kind="final_test_eval")
             if r["experiment_id"] == experiment_id or r["checkpoint_sha256"] == ck["sha256"]]
    if prior:
        raise TestSealError(f"{experiment_id}: the test set was already used for this model ({prior[-1]['time']}); "
                            "it is evaluated once per final model")
    base = {"experiment_id": experiment_id, "config_hash": chash, "checkpoint_sha256": ck["sha256"],
            "manifest_hashes": manifest_hashes, "test_role": test_role, "checkpoint_step": ck["step"],
            "final_source": ck["final_source"], **(extra_row or {}), **ledger.git_state(root)}
    ledger.append(paths["ledger"], {**base, "status": "started", "metrics": {}}, kind="final_test_eval")
    dev = require_cuda()
    classes = list(class_names or cfg["starc9"]["classes"])
    x, y, meta = (load_test or starc9_test_loader(manifest_rows, root))()
    if build_model is None:
        model = build_vit(cfg["model"]["vit"], len(classes), require(cfg, "image.resolution"), cfg["seed"])
    else:
        model = build_model()
    checkpoint.restore(model, ck["state"]["model"])
    model.to(dev)
    norm = _normaliser(ck["state"]["mean"], ck["state"]["std"], dev)
    logits = predict(model, x, norm, cfg["train"]["eval_batch_size"], cfg["train"]["amp_dtype"]).cpu().numpy()
    yn = y.cpu().numpy()
    m = classification_metrics(logits, yn, classes)
    z = logits.astype(np.float64) - logits.max(1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    m["confusion_matrix"] = {"rows": "true", "columns": "predicted", "classes": classes,
                             "matrix": confusion_matrix(yn, prob.argmax(1), len(classes)).tolist()}
    extra = {}
    if predictions_dir is not None:
        ppath = Path(root) / predictions_dir / f"{experiment_id}.npz"
        extra = {"predictions_path": Path(predictions_dir, f"{experiment_id}.npz").as_posix(),
                 "predictions_sha256": _save_predictions(ppath, prob, yn, meta["keys"], meta.get("groups")),
                 "predictions_format": "npz: prob float16 N x K, y int16, keys str (tile order), groups str (CRC)"}
    return ledger.append(paths["ledger"], {**base, "status": "completed", "metrics": m, "counts": {test_role: len(x)},
                                           "normalisation": {"mean": ck["state"]["mean"], "std": ck["state"]["std"]},
                                           **extra}, kind="final_test_eval")
