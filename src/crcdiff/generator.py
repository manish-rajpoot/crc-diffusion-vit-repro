"""Class-conditional pixel-space DDPM generator (S4).

- UNet from :func:`models.build_unet`, random init, with a null class (index ``n_classes``) and label
  dropout so classifier-free guidance is available at sampling time.
- Epsilon prediction, ``generator.num_train_timesteps``-step linear beta schedule, MSE loss.
- EMA of the weights (used for sampling), flips as the only augmentation, bf16 autocast.
- Trained ONLY on the classifier's training subset (manifest role ``train``; Amendment 1, A6):
  :func:`training_tiles` is the single entry point for its data and refuses every other role.
- Resumable through ``checkpoint.py``; one ledger row of kind ``generator`` per finished run.
- Segmented training (S5, review F1): ``stop_at_epoch=N`` trains to the end of epoch N of the configured
  total, saves the epoch-aligned ``last.pt`` and returns without a ``generator`` row; the config hash is
  unchanged, so the next call resumes. ``last.pt`` is kept after the final epoch (a later extension and the
  periodic evaluation both read it).

Every random draw of step ``s`` (batch, flips, noise, timesteps, label dropout) is a function of
(seed, s), so a resumed run continues with the same stream.
"""
from __future__ import annotations

import copy
import math
import time

from . import checkpoint, ledger
from .config import config_hash, require
from .data import augment, batch_indices, load_tiles, rows_for_role
from .device import require_cuda, set_determinism
from .manifest import sha256_bytes
from .models import build_unet, init_fingerprint
from .train import AMP_DTYPES, DONE, NonFiniteLossError, _amp, experiment_paths, note_start

TRAIN_ROLE = "train"


def training_rows(manifest_rows: list[dict]) -> list[dict]:
    """The generator's data: the manifest rows of role ``train`` and nothing else."""
    rows = rows_for_role(manifest_rows, TRAIN_ROLE)
    assert all(r["role"] == TRAIN_ROLE for r in rows)
    return rows


def subset_hash(rows: list[dict]) -> str:
    """SHA-256 identifying a tile subset: sorted tile hashes, one per line."""
    return sha256_bytes("".join(h + "\n" for h in sorted(r["cache_sha256"] for r in rows)).encode())


def training_tiles(manifest_rows: list[dict], root):
    """Load (verified) the training-role tiles. Returns (uint8 tiles, labels, subset SHA-256, n per class)."""
    rows = training_rows(manifest_rows)
    x, y = load_tiles(rows, root)
    return x, y, subset_hash(rows), len(rows)


def noise_schedule(gcfg: dict):
    """The training forward process (diffusers DDPMScheduler; a formula, no weights)."""
    from diffusers import DDPMScheduler

    if gcfg["prediction_type"] != "epsilon":
        raise ValueError("only epsilon prediction is implemented")
    return DDPMScheduler(num_train_timesteps=gcfg["num_train_timesteps"], beta_schedule=gcfg["beta_schedule"],
                         beta_start=gcfg["beta_start"], beta_end=gcfg["beta_end"], prediction_type="epsilon",
                         clip_sample=False)


def drop_labels(y, p: float, null_index: int, gen):
    """Replace each label by the null class with probability ``p`` (classifier-free guidance training)."""
    import torch

    if p <= 0:
        return y
    keep = torch.rand(y.shape, generator=gen, device=y.device) >= p
    return torch.where(keep, y, torch.full_like(y, null_index))


def ema_decay(base: float, n: int) -> float:
    """Decay used at EMA update ``n`` (0-based): warms up as (1 + n) / (10 + n), capped at ``base``."""
    return min(base, (1 + n) / (10 + n))


def ema_update(ema, model, decay: float) -> None:
    import torch

    with torch.no_grad():
        e = [p for p in ema.parameters()]
        m = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(e, m, 1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def total_steps(gcfg: dict, n_train: int, epochs) -> int:
    return math.ceil(float(epochs) * n_train / gcfg["batch_size"])


def build_generator(cfg: dict):
    g = cfg["generator"]
    return build_unet(cfg["model"]["unet"], len(cfg["starc9"]["classes"]), require(cfg, "image.resolution"), cfg["seed"],
                      null_class=g["null_class"])


def completed_generator(cfg: dict, experiment_id: str, root):
    rows = [r for r in ledger.read(experiment_paths(cfg, experiment_id, root)["ledger"], kind="generator")
            if r["experiment_id"] == experiment_id and r["config_hash"] == config_hash(cfg) and r["status"] == DONE]
    return rows[-1] if rows else None


def train_generator(cfg: dict, experiment_id: str, x_u8, y, manifest_hashes: dict, train_subset_sha256: str, root,
                    log=print, telemetry=None, stop_after: int | None = None,
                    stop_at_epoch: int | None = None) -> dict | None:
    """Train the DDPM from random init for ``generator.epochs`` epochs of the training subset.

    Resumes from this experiment's own verified ``last.pt``. ``stop_after`` (tests only) stops after that
    many optimiser steps as if interrupted, leaving ``last.pt`` and no ledger run row; returns None then.
    ``stop_at_epoch`` ends a training segment at the end of that epoch: the epoch-aligned ``last.pt`` is
    saved (its checkpoint row carries ``segment_end`` and ``epoch``) and a dict of kind ``segment`` is
    returned instead of a ledger row. A value at or beyond the configured total trains to the end as usual.
    """
    import torch
    import torch.nn.functional as F

    dev = require_cuda()  # runtime CUDA assertion before anything else
    g, seed, chash = cfg["generator"], cfg["seed"], config_hash(cfg)
    determinism = set_determinism(g["deterministic"])
    if g["amp_dtype"] not in AMP_DTYPES:
        raise ValueError(f"amp_dtype must be one of {AMP_DTYPES}")
    done = completed_generator(cfg, experiment_id, root)
    if done:
        log(f"{experiment_id}: already complete in the ledger, not repeated")
        return done
    n_cls, bs, n = len(cfg["starc9"]["classes"]), g["batch_size"], len(x_u8)
    epochs = require(cfg, "generator.epochs")
    total = total_steps(g, n, epochs)
    every = g["checkpoint_every"]
    seg_stop = None
    if stop_at_epoch is not None:
        if int(stop_at_epoch) != stop_at_epoch or stop_at_epoch < 1:
            raise ValueError("stop_at_epoch must be a positive whole epoch")
        seg_stop = total_steps(g, n, stop_at_epoch)
        if seg_stop >= total:
            seg_stop = None  # the final segment: train to the end and write the generator row
    paths = experiment_paths(cfg, experiment_id, root)
    x_u8, y = x_u8.to(dev), y.to(dev)  # 0.84 GB at 18,000 x 128 px; batches are gathered on the GPU

    model = build_generator(cfg)
    fingerprint = init_fingerprint(model)
    model.to(dev).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=g["lr"], weight_decay=g["weight_decay"])
    alphas = noise_schedule(g).alphas_cumprod.to(dev, torch.float32)
    state = {"step": 0, "history": [], "elapsed_s": 0.0, "resumes": 0}
    ident = {"experiment_id": experiment_id, "config_hash": chash, "ledger_path": paths["ledger"]}
    if paths["last"].exists():
        ck = checkpoint.load_checkpoint(paths["last"], **ident)
        checkpoint.restore(model, ck["state"]["model"])
        checkpoint.restore(ema, ck["state"]["ema"])
        checkpoint.restore(opt, ck["state"]["optimizer"])
        state, fingerprint = ck["state"]["progress"], ck["state"]["init_fingerprint"]
        state["resumes"] += 1
    if seg_stop is not None and state["step"] >= seg_stop:
        log(f"{experiment_id}: already at step {state['step']} >= segment end {seg_stop}, nothing to train")
        return {"kind": "segment", "experiment_id": experiment_id, "epoch": int(stop_at_epoch), "step": state["step"],
                "already_done": True}
    note_start(state, root, log, experiment_id)
    state.setdefault("segments", [])
    seg_start, seg_t0 = state["step"], time.time()
    torch.cuda.reset_peak_memory_stats()
    flips = {"hflip": g["hflip"], "vflip": g["vflip"]}

    def save(path, payload, step, extra=None):
        return checkpoint.save_checkpoint(path, payload, experiment_id=experiment_id, config_hash=chash, step=step,
                                          ledger_path=paths["ledger"], root=root, extra=extra)

    def close_segment(end_step):
        seg = {"from_step": seg_start, "to_step": end_step, "epoch_end": round(end_step * bs / n, 4),
               "seconds": round(time.time() - seg_t0, 1),
               "img_per_s": round((end_step - seg_start) * bs / max(time.time() - seg_t0, 1e-9), 1),
               "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        state["segments"].append(seg)
        return seg

    t0 = t_log = time.time()
    loss_sum, loss_n, imgs = 0.0, 0, 0
    for step in range(state["step"], total):
        lr = g["lr"] * min(1.0, (step + 1) / g["warmup_steps"]) if g["warmup_steps"] else g["lr"]
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = batch_indices(n, bs, seed, step).to(dev)
        x0 = augment(x_u8[idx].float().div(255), flips, seed, step) * 2 - 1
        gen = torch.Generator(device=dev).manual_seed(seed * 1_000_003 + step)
        noise = torch.randn(x0.shape, generator=gen, device=dev)
        t = torch.randint(0, g["num_train_timesteps"], (len(idx),), generator=gen, device=dev)
        labels = drop_labels(y[idx], g["label_dropout"], n_cls, gen) if g["null_class"] else y[idx]
        a = alphas[t][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        with torch.autocast("cuda", dtype=_amp(g["amp_dtype"])):
            pred = model(xt, t, class_labels=labels).sample
        loss = F.mse_loss(pred.float(), noise)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise NonFiniteLossError(f"{experiment_id}: non-finite loss ({value}) at step {step}")
        loss.backward()
        if g["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), g["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema_update(ema, model, ema_decay(g["ema_decay"], step))
        loss_sum, loss_n, imgs = loss_sum + value, loss_n + 1, imgs + len(idx)

        last_step = step + 1 == total
        if (step + 1) % g["log_every"] == 0 or last_step:
            now = time.time()
            rec = {"step": step + 1, "lr": lr, "loss": loss_sum / loss_n, "img_per_s": round(imgs / (now - t_log), 1),
                   "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
            state["history"].append(rec)
            log(f"{experiment_id} step {step + 1}/{total} loss {rec['loss']:.4f} {rec['img_per_s']} img/s "
                f"peak {rec['peak_vram_gib']} GiB")
            loss_sum, loss_n, imgs, t_log = 0.0, 0, 0, now
        seg_end = seg_stop is not None and step + 1 == seg_stop
        if (step + 1) % every == 0 or last_step or seg_end or (stop_after is not None and step + 1 == stop_after):
            now = time.time()
            state["elapsed_s"] += now - t0
            t0 = now
            state["step"] = step + 1
            if seg_end or last_step:
                seg = close_segment(step + 1)
            extra = {"segment_end": True, "epoch": int(stop_at_epoch)} if seg_end else None
            save(paths["last"], {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                                 "progress": state, "init_fingerprint": fingerprint}, step + 1, extra)
            t_log += time.time() - now  # checkpoint writing is excluded from the throughput figure
        if seg_end:
            log(f"{experiment_id}: segment ended at epoch {stop_at_epoch} (step {step + 1}/{total})")
            return {"kind": "segment", "experiment_id": experiment_id, "epoch": int(stop_at_epoch), "step": step + 1,
                    "already_done": False, "segment": seg, "loss_last": state["history"][-1]["loss"] if state["history"] else None}
        if stop_after is not None and step + 1 == stop_after and not last_step:
            log(f"{experiment_id}: stopped after step {step + 1} (stop_after)")
            return None

    final_sha = save(paths["final"], {"model": model.state_dict(), "ema": ema.state_dict(),
                                      "init_fingerprint": fingerprint}, total)
    hist = state["history"]
    row = ledger.append(paths["ledger"], {
        "experiment_id": experiment_id, "status": DONE, "config_hash": chash, "seed": seed,
        "manifest_hashes": manifest_hashes, "train_subset_sha256": train_subset_sha256,
        "counts": {"train": n, "optimizer_steps": total, "batch_size": bs, "epochs": epochs, "samples_seen": total * bs},
        "duration_s": round(state["elapsed_s"], 1),
        "metrics": {"loss_first": hist[0]["loss"], "loss_last": hist[-1]["loss"], "history": hist,
                    "img_per_s_mean": round(total * bs / max(state["elapsed_s"], 1e-9), 1),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)},
        "final_checkpoint_sha256": final_sha, "sampling_weights": "ema", "ema_decay": g["ema_decay"],
        "num_class_embeds": n_cls + (1 if g["null_class"] else 0), "label_dropout": g["label_dropout"],
        "resolution": cfg["image"]["resolution"], "init_fingerprint": fingerprint, "pretrained": False,
        "external_reference": False, "test_evaluated": False, "resumes": state["resumes"],
        "resumed_from_step": (state["resume_steps"] or [None])[0], "resume_steps": state["resume_steps"],
        "commits_touched": state["commits_touched"], "determinism": determinism,
        "telemetry": telemetry.summary() if telemetry else None, "execution": {"tiles_on_gpu": True},
        "segments": state["segments"], "last_checkpoint_kept": True,
        **ledger.git_state(root)}, kind="generator")
    return row  # last.pt is kept (review F1): periodic evaluation and a possible extension read it


def load_generator(cfg: dict, experiment_id: str, root, weights: str = "ema"):
    """Rebuild the generator of a finished run and load its verified final checkpoint (EMA weights by default)."""
    run = completed_generator(cfg, experiment_id, root)
    if run is None:
        raise RuntimeError(f"{experiment_id}: no completed generator run with this config in the ledger")
    paths = experiment_paths(cfg, experiment_id, root)
    ck = checkpoint.load_checkpoint(paths["final"], experiment_id=experiment_id, config_hash=config_hash(cfg),
                                    ledger_path=paths["ledger"])
    if ck["sha256"] != run["final_checkpoint_sha256"]:
        raise RuntimeError("final.pt is not the checkpoint recorded by the completed generator run")
    if weights not in ("ema", "model"):
        raise ValueError("weights must be 'ema' or 'model'")
    model = build_generator(cfg)
    checkpoint.restore(model, ck["state"][weights])
    return model.to(require_cuda()).eval(), ck["sha256"], run
