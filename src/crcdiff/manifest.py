"""CSV manifests with content hashes. A manifest's own SHA-256 is the 'split hash' logged in the ledger."""
from __future__ import annotations

import csv
import hashlib
import io
import os
import threading
import time
from pathlib import Path


def atomic_write_bytes(path, data: bytes, attempts: int = 8, wait_s: float = 0.25) -> None:
    """Write to a temp file in the same folder, then rename: a crash never leaves a half-written file.

    On Windows a just-written file can be held open for a moment by antivirus or the search indexer,
    so a rename refused with PermissionError is retried (``attempts`` times, linearly growing wait).
    If it still fails, the temp file is removed and the error is raised.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(wait_s * (i + 1))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(rows: list[dict], path, sort_keys=None) -> str:
    """Write rows (fixed columns, LF line ends) plus a ``.sha256`` sidecar; return the file's SHA-256.

    Rows are sorted only when ``sort_keys`` is given (by those columns, compared as strings);
    otherwise they are written in the order received. Pass ``sort_keys`` for a deterministic file.
    """
    if not rows:
        raise ValueError("refusing to write an empty manifest")
    cols = list(rows[0].keys())
    for r in rows:
        if list(r.keys()) != cols:
            raise ValueError("manifest rows have inconsistent columns")
    if sort_keys:
        rows = sorted(rows, key=lambda r: tuple(str(r[k]) for k in sort_keys))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    digest = sha256_bytes(data)
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def read_manifest(path, verify: bool = True) -> list[dict]:
    """Read a manifest. The ``.sha256`` sidecar must exist and match unless ``verify=False`` is passed explicitly."""
    path = Path(path)
    data = path.read_bytes()
    side = path.with_suffix(path.suffix + ".sha256")
    if verify:
        if not side.exists():
            raise FileNotFoundError(f"manifest {path} has no .sha256 sidecar; refusing to read it unverified")
        if side.read_text().strip() != sha256_bytes(data):
            raise ValueError(f"manifest {path} does not match its recorded SHA-256")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def assert_disjoint(rows: list[dict], group_key: str, split_key: str = "split") -> None:
    """Every value of ``group_key`` (source image, file hash, ...) may occur in one split only."""
    seen: dict = {}
    for r in rows:
        g, s = r[group_key], r[split_key]
        if seen.setdefault(g, s) != s:
            raise AssertionError(f"leakage: {group_key}={g} occurs in both '{seen[g]}' and '{s}'")
