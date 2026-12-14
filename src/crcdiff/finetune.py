"""RQ2 fine-tuning on CRCHistoPhenotypes (decisions 45-47): 4-class nuclei, split by source image, nested label fractions.

Inputs are the 32x32 nucleus patches resized bicubically to 128x128 (the pretraining patch grid). Every run gets
``max(min_steps, ceil(epochs x n_train / batch_size))`` optimiser steps, linear warm-up over ``warmup_frac`` of them,
then cosine decay to 0. The reported metric is the FINAL-step validation metric; nothing is selected here.

The CRCHistoPhenotypes test split is sealed exactly like the STARC-9 test role: :func:`crc_rows_for_split` refuses it
without ``final=True`` and nothing in S9 passes that. The model comes from a ``build_model`` callable so that this core
module never touches external weights: the scratch / STARC-9 builders live in ``scripts/s9_finetune.py`` (random init
or ledger-verified project checkpoints through ``checkpoint.py``); the external ImageNet reference is built only in
``reference_arms.py`` and flagged ``external_reference = true``.
"""
from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

from . import checkpoint, ledger
from .config import config_hash, require
from .data import TEST_ROLE, TestSealError, augment, batch_indices, channel_stats
from .device import require_cuda, set_determinism
from .manifest import read_manifest, sha256_bytes, sha256_file
from .models import init_fingerprint
from .train import DONE, NonFiniteLossError, _amp, _normaliser, evaluate, experiment_paths, lr_at, note_start

INITS = ("scratch", "starc9_real", "starc9_real_synth_lam0.5", "imagenet_reference")


def crc_manifest(cfg: dict, root) -> tuple[list[dict], str]:
    """Rows of the CRCHistoPhenotypes split manifest (verified against its .sha256 sidecar) and its SHA-256."""
    path = Path(root) / require(cfg, "rq2.split_manifest")
    return read_manifest(path), sha256_file(path)


def crc_rows_for_split(rows: list[dict], split: str, *, final: bool = False) -> list[dict]:
    """Manifest rows of one split. The test split is sealed: released only with ``final=True`` (never in S9)."""
    if split == TEST_ROLE and not final:
        raise TestSealError("the CRCHistoPhenotypes test split is sealed: it may be read only for a final evaluation")
    out = [r for r in rows if r["split"] == split]
    if not out:
        raise ValueError(f"CRC manifest has no rows for split '{split}'")
    return out


def fraction_rows(cfg: dict, root, rows: list[dict], manifest_sha: str, fraction: float) -> list[dict]:
    """Training rows of one label fraction from the label-fraction file (nested, stratified, train split only)."""
    lf = json.loads((Path(root) / require(cfg, "rq2.label_fraction_file")).read_text(encoding="utf-8"))
    if lf["split_manifest_sha256"] != manifest_sha:
        raise ValueError("label-fraction file belongs to another split manifest")
    key = {float(k): k for k in lf["subsets"]}.get(float(fraction))
    if key is None:
        raise ValueError(f"label fraction {fraction} is not in the label-fraction file")
    keep = set(lf["subsets"][key])
    train = crc_rows_for_split(rows, "train")
    out = [r for r in train if r["path"] in keep]
    if len(out) != len(keep):
        raise ValueError(f"label fraction {fraction}: {len(keep) - len(out)} paths are not training rows")
    return out


def load_crc_tiles(rows: list[dict], image_root, size: int = 128, src_size: int = 32, method: str = "bicubic"):
    """Hash-verified patches resized to ``size`` (uint8 N x 3 x size x size) and int64 labels, in row order."""
    import numpy as np
    import torch
    from PIL import Image

    resample = {"bicubic": Image.BICUBIC}[method]
    root = Path(image_root)
    out = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        data = (root / r["path"]).read_bytes()
        if sha256_bytes(data) != r["sha256"]:
            raise ValueError(f"CRC patch does not match the manifest hash: {r['path']}")
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.size != (src_size, src_size):
            raise ValueError(f"unexpected CRC patch size {im.size}: {r['path']}")
        out[i] = np.asarray(im.resize((size, size), resample))
    return (torch.from_numpy(out).permute(0, 3, 1, 2).contiguous(),
            torch.tensor([int(r["label"]) for r in rows], dtype=torch.long))


def load_rq2_data(cfg: dict, root, fraction: float):
    """(train tiles, labels) of the label fraction, (val tiles, labels) and the manifest hashes. Never the test split."""
    rows, sha = crc_manifest(cfg, root)
    rz = cfg["rq2"]["input_resize"]
    image_root = Path(root) / cfg["crc_histo"]["root"]
    tr = load_crc_tiles(fraction_rows(cfg, root, rows, sha, fraction), image_root, rz["to"], rz["from"], rz["method"])
    va = load_crc_tiles(crc_rows_for_split(rows, cfg["train"]["eval_role"]), image_root, rz["to"], rz["from"], rz["method"])
    lf = sha256_file(Path(root) / cfg["rq2"]["label_fraction_file"])
    return tr, va, {"crc_histo": sha, "crc_label_fractions": lf}


def schedule(cfg: dict, n_train: int) -> dict:
    """Steps, warm-up and evaluation interval of a fine-tuning run (decision 45)."""
    q, bs = cfg["rq2"], cfg["train"]["batch_size"]
    steps = max(int(q["min_steps"]), math.ceil(q["epochs"] * n_train / bs))
    return {"total_steps": steps, "warmup_steps": int(steps * q["warmup_frac"]),
            "eval_every": math.ceil(steps / q["n_evals"]), "batch_size": bs}


def experiment_id(arm: str, fraction: float, lr: float, seed: int) -> str:
    return f"s9_rq2_{arm}_f{fraction:g}_lr{lr:g}_seed{seed}"


def run_config(cfg: dict, arm: str, fraction: float, lr: float, seed: int) -> dict:
    """Per-run copy of ``cfg``: the run keys are part of the config hash."""
    import copy

    if arm not in INITS:
        raise ValueError(f"unknown RQ2 arm '{arm}'")
    c = copy.deepcopy(cfg)
    c["rq2"]["run"] = {"arm": arm, "fraction": float(fraction), "lr": float(lr)}
    c["train"]["lr"], c["seed"] = float(lr), int(seed)
    c["train"]["augmentation"]["kind"] = "classical"  # decision 45: flips, rot90, brightness/contrast/saturation 0.2
    return c


def finetune_run(cfg: dict, experiment_id: str, train, val, manifest_hashes: dict, root, build_model, log=print,
                 telemetry=None) -> dict:
    """Fine-tune one model on (train, val) uint8 tiles; final-step validation metrics; ledger row; final.pt kept.

    ``build_model()`` returns ``(model, init_info)``; ``init_info`` has ``init`` (one of :data:`INITS`),
    ``init_checkpoint_sha256`` (None for scratch), ``external_reference`` and optional descriptive fields. A resumed run
    rebuilds the model and then restores its own verified ``last.pt``, so the batch stream continues unchanged.
    """
    import torch
    import torch.nn.functional as F

    dev = require_cuda()
    t, seed, chash, run = cfg["train"], cfg["seed"], config_hash(cfg), cfg["rq2"]["run"]
    if t["eval_role"] == TEST_ROLE:
        raise TestSealError("train.eval_role is the test role")
    aug = t["augmentation"]
    if aug["kind"] != "classical":
        raise ValueError("RQ2 fine-tuning uses classical augmentation (decision 45)")
    determinism = set_determinism(t["deterministic"])
    paths, classes = experiment_paths(cfg, experiment_id, root), cfg["crc_histo"]["classes"]
    done = [r for r in ledger.read(paths["ledger"], kind="run")
            if r["experiment_id"] == experiment_id and r["config_hash"] == chash and r["status"] == DONE]
    if done:
        log(f"{experiment_id}: already complete in the ledger, not repeated")
        return done[-1]
    (x_tr, y_tr), (x_va, y_va) = train, val
    sch = schedule(cfg, len(x_tr))
    total, warmup, bs, eval_every = sch["total_steps"], sch["warmup_steps"], sch["batch_size"], sch["eval_every"]
    mean, std = channel_stats(x_tr)  # CRC training-fraction tiles, the same rule for every arm
    norm = _normaliser(mean, std, dev)
    x_tr, y_tr, x_va = x_tr.to(dev), y_tr.to(dev), x_va.to(dev)
    torch.manual_seed(seed)
    model, init = build_model()
    if init["init"] != run["arm"]:
        raise ValueError(f"model builder made '{init['init']}' for arm '{run['arm']}'")
    if bool(init["external_reference"]) != (run["arm"] == "imagenet_reference"):
        raise ValueError("external_reference must be true exactly for the ImageNet reference arm")
    fingerprint = init_fingerprint(model)
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    state = {"step": 0, "history": [], "elapsed_s": 0.0, "resumes": 0}
    if paths["last"].exists():
        ck = checkpoint.load_checkpoint(paths["last"], experiment_id=experiment_id, config_hash=chash,
                                        ledger_path=paths["ledger"])
        checkpoint.restore(model, ck["state"]["model"])
        checkpoint.restore(opt, ck["state"]["optimizer"])
        state, fingerprint = ck["state"]["progress"], ck["state"]["init_fingerprint"]
        state["resumes"] += 1
    note_start(state, root, log, experiment_id)
    torch.manual_seed(seed * 1_000_003 + state["step"])

    def save(path, payload, step):
        return checkpoint.save_checkpoint(path, payload, experiment_id=experiment_id, config_hash=chash, step=step,
                                          ledger_path=paths["ledger"], root=root)

    t0, loss_sum, loss_n = time.time(), 0.0, 0
    for step in range(state["step"], total):
        lr = lr_at(step, t["lr"], warmup, total)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = batch_indices(len(x_tr), bs, seed, step).to(dev)
        x = augment(x_tr[idx].float().div(255), aug, seed, step)
        with torch.autocast("cuda", dtype=_amp(t["amp_dtype"])):
            loss = F.cross_entropy(model(norm(x)), y_tr[idx], label_smoothing=t["label_smoothing"])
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
            state["history"].append({"step": step + 1, "lr": lr, "train_loss": loss_sum / loss_n,
                                     "elapsed_s": round(state["elapsed_s"], 1),
                                     **{k: m[k] for k in ("macro_f1", "accuracy", "balanced_accuracy", "auroc_macro_ovr",
                                                          "ece", "nll", "per_class_f1")}})
            loss_sum, loss_n = 0.0, 0
            state["step"] = step + 1
            if step + 1 < total:
                save(paths["last"], {"model": model.state_dict(), "optimizer": opt.state_dict(), "progress": state,
                                     "init_fingerprint": fingerprint}, step + 1)
            log(f"{experiment_id} step {step + 1}/{total} lr {lr:.2e} loss {state['history'][-1]['train_loss']:.4f} "
                f"val_macro_f1 {m['macro_f1']:.4f} {state['elapsed_s']:.0f}s")

    final_sha = save(paths["final"], {"model": model.state_dict(), "metrics": state["history"][-1], "mean": mean,
                                      "std": std, "init_fingerprint": fingerprint, "init": init["init"]}, total)
    row = ledger.append(paths["ledger"], {
        "experiment_id": experiment_id, "status": DONE, "config_hash": chash, "seed": seed,
        "split_hash": manifest_hashes["crc_histo"], "manifest_hashes": manifest_hashes,
        "counts": {"train": len(x_tr), t["eval_role"]: len(x_va), "optimizer_steps": total, "batch_size": bs,
                   "samples_seen": total * bs, "warmup_steps": warmup, "eval_every": eval_every},
        "duration_s": round(state["elapsed_s"], 1),
        "metrics": {"selection": "none (final step reported)", "final": state["history"][-1], "history": state["history"],
                    "img_per_s_incl_eval": round(total * bs / max(state["elapsed_s"], 1e-9), 1)},
        "task": "rq2_crc_histophenotypes_4class", "arm": run["arm"], "init": init["init"],
        "init_checkpoint_sha256": init.get("init_checkpoint_sha256"),
        "init_details": {k: v for k, v in init.items() if k not in ("init", "init_checkpoint_sha256", "external_reference")},
        "fraction": run["fraction"], "lr": t["lr"], "eval_role": t["eval_role"], "resolution": cfg["rq2"]["input_resize"],
        "init_fingerprint": fingerprint, "pretrained": init["init"] != "scratch",
        "external_reference": bool(init["external_reference"]), "test_evaluated": False,
        "final_checkpoint_sha256": final_sha, "test_checkpoint": "final", "normalisation": {"mean": mean, "std": std},
        "resumes": state["resumes"], "resumed_from_step": (state["resume_steps"] or [None])[0],
        "resume_steps": state["resume_steps"], "commits_touched": state["commits_touched"], "determinism": determinism,
        "telemetry": telemetry.summary() if telemetry else None, **ledger.git_state(root)})
    paths["last"].unlink(missing_ok=True)
    return row
