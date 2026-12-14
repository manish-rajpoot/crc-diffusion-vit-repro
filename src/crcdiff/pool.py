"""Nested synthetic pool generated in rounds (decision 30): bookkeeping only (no GPU work here).

Round ``r`` holds, for every class, the per-class indices [per_round * r, per_round * (r + 1)), so any prefix of rounds
is class-balanced and nested. With N_real = 2,000 per class and 1,000 per class per round, lambda 0.5 = round 1,
lambda 1 = rounds 1-2, lambda 3 = rounds 1-6, lambda 5 = rounds 1-10 (``rounds_for_lambda``).

Storage: one uint8 ``.npy`` shard (N x 3 x H x W, written with ``allow_pickle`` off and read back the same way) per
(round, class), and a JSON manifest that records the pool settings once and, per shard, path, SHA-256, class, index
range and image count. The image seed of (class, index) is ``sampling.image_seed(pool_seed, class, index)``.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

from .manifest import atomic_write_bytes, sha256_bytes

MANIFEST_NAME = "manifest.json"


def round_items(r: int, per_round: int, cls: int) -> list[tuple[int, int]]:
    """(class, index) of the images of class ``cls`` in round ``r`` (0-based)."""
    return [(cls, i) for i in range(per_round * r, per_round * (r + 1))]


def rounds_for_lambda(lam: float, n_real_per_class: int, per_round: int) -> int:
    """Number of leading rounds that make N_synth = lambda x N_real (per class); must be a whole number of rounds."""
    n = lam * n_real_per_class / per_round
    if abs(n - round(n)) > 1e-9 or round(n) < 1:
        raise ValueError(f"lambda {lam} is not a whole number of rounds of {per_round} per class")
    return int(round(n))


def shard_relpath(pool_dir: str, r: int, cls: int, cls_name: str) -> str:
    return f"{pool_dir}/round{r + 1:02d}/{cls}_{cls_name}.npy"


def encode_shard(imgs) -> bytes:
    """uint8 array (N x 3 x H x W) -> .npy bytes (no pickle)."""
    import numpy as np

    arr = np.ascontiguousarray(imgs)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(f"shard must be uint8 N x 3 x H x W, got {arr.dtype} {arr.shape}")
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def save_shard(root, rel: str, imgs) -> str:
    """Write a shard atomically; returns its SHA-256."""
    data = encode_shard(imgs)
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def load_shard(root, entry: dict):
    """Read a shard and check it against its manifest entry (SHA-256, count, class)."""
    import numpy as np

    data = (Path(root) / entry["path"]).read_bytes()
    if sha256_bytes(data) != entry["sha256"]:
        raise ValueError(f"shard does not match its manifest hash: {entry['path']}")
    arr = np.load(io.BytesIO(data), allow_pickle=False)
    if arr.dtype != np.uint8 or len(arr) != entry["n"]:
        raise ValueError(f"shard has unexpected content: {entry['path']}")
    return arr


def read_manifest(path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_manifest(path, settings: dict, shards: list[dict]) -> str:
    """Write the pool manifest (shards sorted by round, class) atomically; returns the file's SHA-256."""
    body = {"settings": settings, "shards": sorted(shards, key=lambda s: (s["round"], s["class"]))}
    data = (json.dumps(body, indent=1, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(Path(path), data)
    return sha256_bytes(data)


def verified_shards(manifest: dict | None, root, settings: dict, verify: bool = True) -> dict:
    """{(round, class): entry} of the shards already in the manifest whose files exist (and match, with ``verify``).

    The manifest's settings must equal ``settings``: a pool is never resumed with a different sampler or generator.
    """
    if manifest is None:
        return {}
    if manifest["settings"] != settings:
        diff = sorted(k for k in set(settings) | set(manifest["settings"]) if settings.get(k) != manifest["settings"].get(k))
        raise ValueError(f"existing pool manifest has different settings ({diff}); refusing to resume")
    out = {}
    for e in manifest["shards"]:
        p = Path(root) / e["path"]
        if not p.exists():
            continue
        if verify and sha256_bytes(p.read_bytes()) != e["sha256"]:
            raise ValueError(f"shard does not match its manifest hash: {e['path']}")
        out[(e["round"], e["class"])] = e
    return out


def load_lambda_prefix(root, manifest_path, expected_sha256: str, lam: float, n_real_per_class: int,
                       n_classes: int, resolution: int):
    """Synthetic tiles of one lambda arm (decisions 30, 36-37): the nested-pool prefix, held in host RAM as uint8.

    Refuses unless the manifest file's SHA-256 equals ``expected_sha256``; every needed shard must be listed, present and
    match its manifest hash (:func:`load_shard`). Class ``c`` contributes per-class pool indices [0, lambda x N_real),
    rounds 1..R, in order. Labels are the REQUESTED class of the shard (never a classifier prediction).

    Returns ``(x uint8 N x 3 x H x W (CPU), y int64 (CPU), items [(class, pool index)], info)``.
    """
    import numpy as np
    import torch

    data = Path(manifest_path).read_bytes()
    sha = sha256_bytes(data)
    if sha != expected_sha256:
        raise ValueError(f"pool manifest hash {sha} != expected {expected_sha256}")
    man = json.loads(data.decode("utf-8"))
    per_round = int(man["settings"]["per_class_per_round"])
    r_need = rounds_for_lambda(lam, n_real_per_class, per_round)
    if r_need > int(man["settings"]["rounds"]):
        raise ValueError(f"lambda {lam} needs {r_need} rounds; the pool has {man['settings']['rounds']}")
    if int(man["settings"]["resolution"]) != resolution:
        raise ValueError(f"pool resolution {man['settings']['resolution']} != classifier resolution {resolution}")
    by_key = {(int(e["round"]), int(e["class"])): e for e in man["shards"]}
    k = r_need * per_round
    x = np.empty((n_classes * k, 3, resolution, resolution), dtype=np.uint8)
    y, items, shard_hashes = [], [], []
    for c in range(n_classes):
        for r in range(1, r_need + 1):
            e = by_key.get((r, c))
            if e is None:
                raise ValueError(f"pool manifest has no shard for round {r}, class {c}")
            if not (Path(root) / e["path"]).is_file():
                raise FileNotFoundError(f"pool shard missing: {e['path']}")
            if (int(e["index_start"]), int(e["index_end"])) != ((r - 1) * per_round, r * per_round):
                raise ValueError(f"shard {e['path']} has an unexpected index range")
            arr = load_shard(root, e)
            if arr.shape != (per_round, 3, resolution, resolution):
                raise ValueError(f"shard {e['path']} has shape {arr.shape}")
            start = c * k + (r - 1) * per_round
            x[start:start + per_round] = arr
            items += [(c, i) for i in range(e["index_start"], e["index_end"])]
            shard_hashes.append(e["sha256"])
        y += [c] * k
    info = {"pool_id": man["settings"].get("pool_id"), "pool_manifest_sha256": sha, "lambda": lam,
            "rounds": r_need, "n_synthetic": len(items), "n_synthetic_per_class": k, "n_shards": len(shard_hashes),
            "labels": "requested class"}
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.long), items, info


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


def all_finite(values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
