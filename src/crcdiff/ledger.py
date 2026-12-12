"""Append-only JSONL run ledger. Tables and figures must be generated from this file only.

Every row has a ``kind``:

- ``run``: one training/evaluation run (full audit fields).
- ``checkpoint``: a checkpoint written by this project (the trust anchor used by ``checkpoint.py``).
- ``final_test_eval``: every use of the sealed test set (written before and after the evaluation).
- ``benchmark``: throughput/thermal measurements.
- ``generator``: one diffusion-generator training run (same audit fields as ``run``).
- ``evaluation``: a synthetic-data evaluation (label fidelity, FID); flags ``external_evaluation_tool``.
- ``annotation``: a later, append-only note about an earlier row (rows are never edited).
- ``chain_anchor``: start of the hash chain; records the SHA-256 of the legacy rows written before it.

Hash chain (tamper evidence): every row after the anchor carries ``prev_hash``, the SHA-256 of the
previous row's canonical JSON (:func:`row_hash`). :func:`verify_chain` checks the whole file.

Concurrency (S5, review F2): :func:`append` holds an exclusive OS lock on ``<ledger>.lock`` while it reads the
last row, hashes it and writes the new row, so two processes cannot both link to the same predecessor. The
lock is released by the OS if the holder dies.
"""
from __future__ import annotations

import hashlib
import contextlib
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

_GIT = ("git_commit", "git_dirty")
REQUIRED = {
    "run": ("experiment_id", "status", "config_hash", "seed", "split_hash", "counts", "duration_s", "metrics",
            *_GIT, "manifest_hashes", "init_fingerprint", "external_reference", "test_evaluated",
            "resumed_from_step", "commits_touched"),
    "checkpoint": ("experiment_id", "config_hash", "checkpoint_path", "checkpoint_sha256", "step", *_GIT),
    "final_test_eval": ("experiment_id", "status", "config_hash", "checkpoint_sha256", "manifest_hashes", "metrics", *_GIT),
    "benchmark": ("experiment_id", "status", "config_hash", "manifest_hashes", "metrics", *_GIT),
    "generator": ("experiment_id", "status", "config_hash", "seed", "counts", "duration_s", "metrics", *_GIT,
                  "manifest_hashes", "init_fingerprint", "external_reference", "test_evaluated",
                  "resumed_from_step", "commits_touched", "determinism"),
    "evaluation": ("experiment_id", "status", "config_hash", "manifest_hashes", "metrics", *_GIT,
                   "external_evaluation_tool", "test_evaluated"),
    "annotation": ("refers_to_experiment_id", "refers_to_row", "note", *_GIT),
    "chain_anchor": ("legacy_rows", "legacy_sha256", *_GIT),
}
GENESIS = "0" * 64
# Paths whose uncommitted changes can alter results. Docs, the notebook and the PDF do not count.
CODE_PATHS = ("src/", "scripts/", "config/", "tests/", "pyproject.toml")


def git_state(root) -> dict:
    """Commit hash and dirty flag of the code that is running.

    ``git_dirty`` is true if any tracked or untracked file under ``CODE_PATHS`` differs from the commit.
    """
    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
        return r.stdout

    commit = git("rev-parse", "HEAD").strip()
    changed = [line[3:].strip().strip('"') for line in git("status", "--porcelain").splitlines()]
    dirty = any(p.split(" -> ")[-1].startswith(CODE_PATHS) for p in changed)
    return {"git_commit": commit, "git_dirty": dirty}


def environment() -> dict:
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def _validate(kind: str, row: dict) -> None:
    if kind not in REQUIRED:
        raise ValueError(f"unknown ledger row kind '{kind}'")
    missing = [k for k in REQUIRED[kind] if k not in row]
    if missing:
        raise ValueError(f"ledger row ({kind}) is missing {missing}")
    if not isinstance(row["git_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", row["git_commit"]):
        raise ValueError("git_commit must be a full 40-character commit hash")
    if not isinstance(row["git_dirty"], bool):
        raise ValueError("git_dirty must be a bool")
    if "manifest_hashes" in REQUIRED[kind]:
        mh = row["manifest_hashes"]
        if not isinstance(mh, dict) or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in mh.values()):
            raise ValueError("manifest_hashes must map dataset name -> manifest SHA-256")
    if kind in ("run", "generator"):  # run-like rows say whether, where and across which commits they were resumed
        rs = row["resumed_from_step"]
        if rs is not None and (not isinstance(rs, int) or isinstance(rs, bool) or rs < 0):
            raise ValueError("resumed_from_step must be null or a non-negative int")
        ct = row["commits_touched"]
        if not isinstance(ct, list) or not ct or not all(isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c) for c in ct):
            raise ValueError("commits_touched must be a non-empty list of full commit hashes")
    if kind == "evaluation":
        for k in ("external_evaluation_tool", "test_evaluated"):
            if not isinstance(row[k], bool):
                raise ValueError(f"{k} must be a bool")
        if row["test_evaluated"]:
            raise ValueError("evaluation rows must never use the sealed test set")
    if kind in ("run", "generator"):
        for k in ("external_reference", "test_evaluated"):
            if not isinstance(row[k], bool):
                raise ValueError(f"{k} must be a bool")
        if not isinstance(row["init_fingerprint"], str) or not row["init_fingerprint"]:
            raise ValueError("init_fingerprint must be a non-empty string")


def canonical(row: dict) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def row_hash(row: dict) -> str:
    """SHA-256 of a row's canonical JSON (sorted keys, no spaces, ASCII)."""
    return hashlib.sha256(canonical(row)).hexdigest()


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _legacy_sha256(lines: list[str]) -> str:
    """SHA-256 of the legacy rows exactly as stored (each line plus a newline)."""
    return hashlib.sha256("".join(line + "\n" for line in lines).encode("utf-8")).hexdigest()


def head_hash(path) -> str:
    """Hash of the last row (the value the next row must carry as ``prev_hash``); GENESIS if empty."""
    lines = _lines(Path(path))
    return row_hash(json.loads(lines[-1])) if lines else GENESIS


def anchor_legacy(path, root) -> dict:
    """Start the hash chain on a ledger whose existing rows predate it (written once)."""
    lines = _lines(Path(path))
    if any("prev_hash" in json.loads(line) for line in lines):
        raise ValueError("ledger already has a hash chain")
    return append(path, {"legacy_rows": len(lines), "legacy_sha256": _legacy_sha256(lines), **git_state(root)},
                  kind="chain_anchor")


LOCK_TIMEOUT_S = 120.0


@contextlib.contextmanager
def _locked(path: Path, timeout: float = LOCK_TIMEOUT_S):
    """Exclusive inter-process lock on ``<path>.lock`` (msvcrt on Windows, fcntl elsewhere)."""
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    deadline = time.monotonic() + timeout
    try:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"ledger lock {lock} not acquired within {timeout} s")
                    time.sleep(0.01)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def append(path, row: dict, kind: str = "run") -> dict:
    """Validate and append one row, linked to the previous row by ``prev_hash`` (under the ledger lock)."""
    _validate(kind, row)
    path = Path(path)
    env = environment()  # outside the lock (imports torch on first use)
    with _locked(path):
        return _append_locked(path, row, kind, env)


def _append_locked(path: Path, row: dict, kind: str, env: dict) -> dict:
    lines = _lines(path)
    if lines and kind != "chain_anchor" and "prev_hash" not in json.loads(lines[-1]):
        raise ValueError(f"{path}: the last row has no prev_hash; run ledger.anchor_legacy() first")
    prev = row_hash(json.loads(lines[-1])) if lines else GENESIS
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **row, "env": env, "prev_hash": prev}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


class ChainError(ValueError):
    pass


def verify_chain(path) -> dict:
    """Check the whole ledger: legacy rows match the anchor's hash, and every later row links to its predecessor.

    Returns ``{"rows", "legacy_rows", "head_hash"}``; raises :class:`ChainError` on any break.
    """
    lines = _lines(Path(path))
    rows = [json.loads(line) for line in lines]
    anchors = [i for i, r in enumerate(rows) if r.get("kind") == "chain_anchor"]
    if len(anchors) > 1:
        raise ChainError(f"more than one chain_anchor row (rows {anchors})")
    start = anchors[0] if anchors else 0
    if any("prev_hash" in r for r in rows[:start]):
        raise ChainError("a row before the chain anchor carries prev_hash")
    if anchors:
        a = rows[start]
        if a["legacy_rows"] != start or a["legacy_sha256"] != _legacy_sha256(lines[:start]):
            raise ChainError("legacy rows do not match the chain anchor (edited, added or removed)")
    for i in range(start, len(rows)):
        want = row_hash(rows[i - 1]) if i else GENESIS
        if rows[i].get("prev_hash") != want:
            raise ChainError(f"hash chain broken at row {i} (kind {rows[i].get('kind')})")
    return {"rows": len(rows), "legacy_rows": start, "head_hash": row_hash(rows[-1]) if rows else GENESIS}


def read(path, kind: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if kind is None or r.get("kind", "run") == kind]
