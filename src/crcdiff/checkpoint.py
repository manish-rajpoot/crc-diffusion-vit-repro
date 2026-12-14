"""The ONLY module that may load model or optimiser state.

A checkpoint is accepted only if this project created it: its file SHA-256 must be
registered in the ledger (a ``checkpoint`` row written by :func:`save_checkpoint`)
under the same experiment ID and config hash. Anything else - a downloaded file, a
pretrained model, a checkpoint from another experiment - is refused before it is
deserialised. Loading is local-file, ``weights_only`` and GPU-only (no CPU fallback).
"""
from __future__ import annotations

import io
import os
from pathlib import Path

from . import ledger
from .manifest import sha256_bytes

FORMAT = "crcdiff-checkpoint-v1"


class UntrustedCheckpointError(RuntimeError):
    pass


def _local_file(path) -> Path:
    if "://" in str(path):
        raise UntrustedCheckpointError(f"checkpoints are local files only, got '{path}'")
    return Path(path)


def save_checkpoint(path, state: dict, *, experiment_id: str, config_hash: str, step: int, ledger_path, root,
                    extra: dict | None = None) -> str:
    """Write atomically (temp then rename), register the file hash in the ledger, return the SHA-256.

    ``extra`` adds descriptive fields to the checkpoint row (e.g. ``segment_end``/``epoch``).
    """
    import torch

    path = _local_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save({"format": FORMAT, "experiment_id": experiment_id, "config_hash": config_hash, "step": int(step),
                "state": state}, buf)
    data = buf.getvalue()
    digest = sha256_bytes(data)
    # Register first, then write: a file on disk is therefore always registered (a crash in between
    # leaves only a harmless ledger row for a file that was never written).
    ledger.append(ledger_path, {"experiment_id": experiment_id, "config_hash": config_hash, "step": int(step),
                                "checkpoint_path": path.as_posix(), "checkpoint_sha256": digest,
                                **(extra or {}), **ledger.git_state(root)}, kind="checkpoint")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return digest


def verify_bytes(data: bytes, *, experiment_id: str, config_hash: str, ledger_path) -> str:
    digest = sha256_bytes(data)
    rows = [r for r in ledger.read(ledger_path, kind="checkpoint") if r["checkpoint_sha256"] == digest]
    if not rows:
        raise UntrustedCheckpointError("checkpoint SHA-256 is not in the ledger: not created by this project")
    if not any(r["experiment_id"] == experiment_id and r["config_hash"] == config_hash for r in rows):
        raise UntrustedCheckpointError(
            f"checkpoint belongs to another experiment/config (wanted {experiment_id} / {config_hash})")
    return digest


def load_checkpoint(path, *, experiment_id: str, config_hash: str, ledger_path) -> dict:
    """Verify against the ledger, then deserialise. Returns the payload plus its ``sha256``."""
    import torch

    data = _local_file(path).read_bytes()  # hash and load the same bytes
    digest = verify_bytes(data, experiment_id=experiment_id, config_hash=config_hash, ledger_path=ledger_path)
    payload = torch.load(io.BytesIO(data), map_location="cuda", weights_only=True)
    if (payload.get("format"), payload.get("experiment_id"), payload.get("config_hash")) != (FORMAT, experiment_id, config_hash):
        raise UntrustedCheckpointError("checkpoint metadata does not match the requested experiment/config")
    return {**payload, "sha256": digest}


def restore(target, state) -> None:
    """Put verified state (from :func:`load_checkpoint`) into a model, optimiser or scheduler."""
    target.load_state_dict(state)


def completed_final(ledger_path, experiment_id: str) -> dict:
    """The completed run row of ``experiment_id`` and the SHA-256 of its registered final-step checkpoint.

    The hash comes from the run row (``final_checkpoint_sha256``, S4 and later) or, for a run whose row predates that
    field, from an ``annotation`` row that registers the final-step checkpoint (S8 Part 1, scripts/s8_reuse_baseline.py).
    Exactly one completed run row is required. Returns ``{"run", "final_sha256", "config_hash", "source"}``.
    """
    runs = [r for r in ledger.read(ledger_path, kind="run")
            if r["experiment_id"] == experiment_id and r["status"] == "Fully executed"]
    if not runs:
        raise UntrustedCheckpointError(f"{experiment_id}: no completed training run in the ledger")
    if len(runs) != 1:
        raise UntrustedCheckpointError(f"{experiment_id}: expected exactly one completed run row, found {len(runs)}")
    run = runs[0]
    if run.get("final_checkpoint_sha256"):
        return {"run": run, "final_sha256": run["final_checkpoint_sha256"], "config_hash": run["config_hash"],
                "source": "run_row"}
    notes = {a["final_checkpoint_sha256"] for a in ledger.read(ledger_path, kind="annotation")
             if a["refers_to_experiment_id"] == experiment_id and a.get("final_checkpoint_sha256")}
    if len(notes) != 1:
        raise UntrustedCheckpointError(f"{experiment_id}: no (or ambiguous) registered final-step checkpoint")
    return {"run": run, "final_sha256": notes.pop(), "config_hash": run["config_hash"], "source": "annotation"}


def load_final_checkpoint(path, *, experiment_id: str, ledger_path) -> dict:
    """Load the final-step checkpoint of a completed run, verified against the ledger.

    The file must be registered under the run's own experiment ID and config hash (:func:`load_checkpoint`) and its
    SHA-256 must equal the final-step hash of :func:`completed_final`. Adds ``final_source`` and ``run_row``.
    """
    info = completed_final(ledger_path, experiment_id)
    ck = load_checkpoint(path, experiment_id=experiment_id, config_hash=info["config_hash"], ledger_path=ledger_path)
    if ck["sha256"] != info["final_sha256"]:
        raise UntrustedCheckpointError(f"{experiment_id}: {path} is not the registered final-step checkpoint")
    return {**ck, "final_source": info["source"], "run_row": info["run"]}


def restore_backbone(model, state: dict, head_prefix: str = "heads.") -> dict:
    """Load verified pretraining weights into ``model`` except its classification head (a new head is kept).

    Every non-head key must match the model exactly (names and shapes); the only keys left unloaded are the head's.
    Returns ``{"loaded", "dropped", "new_head"}`` key counts/names for the ledger.
    """
    body = {k: v for k, v in state.items() if not k.startswith(head_prefix)}
    dropped = sorted(k for k in state if k.startswith(head_prefix))
    own = model.state_dict()
    bad = sorted(k for k, v in body.items() if k not in own or tuple(own[k].shape) != tuple(v.shape))
    if bad:
        raise UntrustedCheckpointError(f"pretraining state does not match the model: {bad[:5]}")
    missing, unexpected = model.load_state_dict(body, strict=False)
    if unexpected or any(not k.startswith(head_prefix) for k in missing):
        raise UntrustedCheckpointError(f"backbone load incomplete: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return {"loaded": len(body), "dropped": dropped, "new_head": sorted(missing)}
