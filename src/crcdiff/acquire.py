"""STARC-9 acquisition: cached zip listings, seeded random member sampling, tile download,
resized cache copies and a hashed manifest. Nothing here decides *what* to fetch: sources,
roles, tiles per class, resolution and the total cap all come from the config.

The download is resumable: an original that is already on disk is reused only if its size
and CRC32 match the zip listing; every file is written atomically (temp then rename).
"""
from __future__ import annotations

import io
import json
import os
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import config_hash, require
from .labels import UnknownClassError, class_of_member, class_to_index
from .manifest import atomic_write_bytes, sha256_bytes, write_manifest
from .remote_zip import HttpRangeReader, coalesce, fetch_span, list_members, matches_listing

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
RESAMPLE = ("lanczos", "bicubic", "box")
TRAIN_ROLE = "train"  # every other role is an evaluation role


class DownloadCapError(RuntimeError):
    pass


class CountMismatchError(RuntimeError):
    pass


class LeakageError(RuntimeError):
    pass


def source_zips(cfg: dict, source: str) -> list[tuple[str | None, str]]:
    """[(class_hint or None, repo path)] for a configured source."""
    s = cfg["starc9"]["sources"][source]
    if s["kind"] == "per_class_zips":
        return [(c, s["path"].format(cls=c)) for c in cfg["starc9"]["classes"]]
    if s["kind"] == "single_zip":
        return [(None, s["path"])]
    raise ValueError(f"unknown source kind '{s['kind']}'")


def zip_url(cfg: dict, path: str) -> str:
    s = cfg["starc9"]
    return s["base_url"].format(repo_id=s["repo_id"], revision=s["revision"], path=path)


def default_reader_factory(cfg: dict):
    """HTTP readers from the config. An access token is optional and read from the environment
    variable named by ``starc9.download.token_env``; it is never logged, stored or committed."""
    d = cfg["starc9"]["download"]
    token = os.environ.get(d["token_env"]) if d.get("token_env") else None
    return lambda path: HttpRangeReader(zip_url(cfg, path), timeout=d["timeout_s"], retries=d["retries"], token=token,
                                        backoff_s=d["backoff_s"], max_backoff_s=d["max_backoff_s"])


def get_listing(cfg: dict, path: str, reader=None, reader_factory=None, root=".") -> list[dict]:
    """Central-directory listing of one zip, cached on disk per pinned revision."""
    s = cfg["starc9"]
    cache = Path(root) / cfg["paths"]["cache_root"] / "listings" / f"{s['revision'][:12]}__{path.replace('/', '__')}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    reader = reader or (reader_factory or default_reader_factory(cfg))(path)
    members = list_members(reader)
    atomic_write_bytes(cache, json.dumps(members).encode("utf-8"))
    return members


def members_by_class(cfg: dict, source: str, reader_factory=None, root=".", strict: bool = False) -> tuple[dict, dict]:
    """Return ({class: [(zip_path, member)]}, report).

    Unlabelled files are reported, never guessed. With ``strict`` (evaluation sources) an image in
    an unknown class folder is fatal. If the source has ``expected_total`` in the config, the
    number of labelled images must equal it.
    """
    s = cfg["starc9"]
    out, skipped = defaultdict(list), Counter()
    for hint, path in source_zips(cfg, source):
        for m in get_listing(cfg, path, reader_factory=reader_factory, root=root):
            if not m["name"].lower().endswith(IMAGE_EXT) or "__MACOSX" in m["name"]:
                skipped["non_image:" + m["name"].rsplit(".", 1)[-1][:8]] += 1
                continue
            try:
                cls = class_of_member(m["name"], s["classes"], s.get("class_aliases"), hint)
            except UnknownClassError:
                skipped["unknown_class:" + (m["name"].split("/")[-2] if "/" in m["name"] else "<root>")] += 1
                continue
            out[cls].append((path, m))
    total = sum(len(v) for v in out.values())
    report = {"source": source, "total": total, "per_class": {c: len(out.get(c, [])) for c in s["classes"]},
              "skipped": dict(skipped)}
    unknown = {k: v for k, v in skipped.items() if k.startswith("unknown_class:")}
    if strict and unknown:
        raise UnknownClassError(f"evaluation source '{source}' has images in unknown class folders: {unknown}")
    expected = s["sources"][source].get("expected_total")
    if expected is not None and total != expected:
        raise CountMismatchError(f"source '{source}' lists {total} labelled images, expected {expected}")
    return out, report


def sample_members(by_class: dict, n_per_class, seed: int, source: str) -> dict:
    """Seeded uniform sample without replacement per class (independent of archive order)."""
    picked = {}
    for cls in sorted(by_class):
        items = sorted(by_class[cls], key=lambda pm: (pm[0], pm[1]["name"]))
        if n_per_class == "all":
            picked[cls] = items
            continue
        if not isinstance(n_per_class, int) or n_per_class < 1:
            raise ValueError(f"tiles_per_class must be a positive integer or 'all', got {n_per_class!r}")
        if n_per_class > len(items):
            raise ValueError(f"{source}/{cls}: asked for {n_per_class} tiles, only {len(items)} exist")
        rng = random.Random(f"{seed}|{source}|{cls}")
        picked[cls] = sorted(rng.sample(items, n_per_class), key=lambda pm: pm[1]["name"])
    return picked


def plan(cfg: dict, roles: list[str], reader_factory=None, root=".") -> tuple[list[dict], list[dict]]:
    """Resolve roles -> sources -> sampled members. Enforces the explicit total cap before any download."""
    s = cfg["starc9"]
    cap = require(cfg, "starc9.download.max_total_tiles")
    seed = s["download"]["sample_seed"]
    todo, reports = [], []
    used_sources = {}
    for role in roles:
        source = require(cfg, f"starc9.roles.{role}")
        if source in used_sources:
            raise ValueError(f"source '{source}' is assigned to both '{used_sources[source]}' and '{role}'")
        used_sources[source] = role
        n = require(cfg, f"starc9.tiles_per_class.{role}")
        by_class, rep = members_by_class(cfg, source, reader_factory, root, strict=role != TRAIN_ROLE)
        missing = [c for c in s["classes"] if not by_class.get(c)]
        if missing:
            raise UnknownClassError(f"source '{source}' has no tiles for classes {missing}: {rep}")
        reports.append({"role": role, **rep})
        for cls, items in sample_members(by_class, n, seed, source).items():
            for path, m in items:
                todo.append({"role": role, "source": source, "cls": cls, "zip_path": path, "member": m})
    if len(todo) > cap:
        raise DownloadCapError(f"plan needs {len(todo)} tiles but starc9.download.max_total_tiles={cap}")
    return todo, reports


def resize_to_cache(data: bytes, resolution: int, method: str) -> tuple[bytes, tuple[int, int]]:
    """Antialiased resize (PIL reducing filter) to a square RGB PNG; returns (png bytes, original size)."""
    from PIL import Image

    filters = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC, "box": Image.Resampling.BOX}
    im = Image.open(io.BytesIO(data)).convert("RGB")
    orig = im.size
    if orig[0] != orig[1]:
        raise ValueError(f"non-square tile {orig}")
    if orig[0] != resolution:
        im = im.resize((resolution, resolution), filters[method])
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue(), orig


def _assert_unique(paths, what: str) -> None:
    dup = [p for p, n in Counter(str(p).lower() for p in paths).items() if n > 1]
    if dup:
        raise ValueError(f"{len(dup)} {what} paths are not unique (e.g. {dup[0]}); tiles would overwrite each other")


def acquire(cfg: dict, roles: list[str], reader_factory=None, root=".", progress=None) -> tuple[list[dict], dict]:
    """Download the planned tiles, write originals (optional) and resized cache copies; return manifest rows.

    ``progress(done, total)`` is called from worker threads every 500 tiles if given.
    """
    s = cfg["starc9"]
    res = require(cfg, "image.resolution")
    method = cfg["image"]["resize_method"]
    todo, reports = plan(cfg, roles, reader_factory, root)
    reader_factory = reader_factory or default_reader_factory(cfg)
    idx = class_to_index(s["classes"])
    data_root = Path(root) / cfg["paths"]["data_root"] / "starc9"
    cache_root = Path(root) / cfg["paths"]["cache_root"] / f"starc9_{res}px_{method}"
    todo = sorted(todo, key=lambda t: (t["zip_path"], t["member"]["header_offset"]))
    for t in todo:
        name = Path(t["member"]["name"]).name
        t["orig_path"] = data_root / t["source"] / t["cls"] / name
        t["cache_path"] = cache_root / t["source"] / t["cls"] / (Path(name).stem + ".png")
    _assert_unique([t["cache_path"] for t in todo], "cache")
    _assert_unique([t["orig_path"] for t in todo], "original")

    readers, lock = {}, threading.Lock()
    counts = Counter()

    def reader_for(zip_path):
        with lock:
            if zip_path not in readers:
                readers[zip_path] = reader_factory(zip_path)
            return readers[zip_path]

    def reusable(t):
        """Bytes of a verified original on disk, else None (missing, truncated or corrupt)."""
        if not t["orig_path"].exists():
            return None
        on_disk = t["orig_path"].read_bytes()
        if matches_listing(on_disk, t["member"]):
            return on_disk
        with lock:
            counts["stale_originals_refetched"] += 1
        return None

    def finish(t, data):
        m = t["member"]
        png, orig_size = resize_to_cache(data, res, method)
        atomic_write_bytes(t["cache_path"], png)
        with lock:
            counts["done"] += 1
            done = counts["done"]
        if progress and done % 500 == 0:
            progress(done, len(todo))
        return {
            "dataset": "starc9", "revision": s["revision"], "role": t["role"], "source": t["source"],
            "class": t["cls"], "label": idx[t["cls"]], "zip_path": t["zip_path"], "member": m["name"],
            "orig_bytes": len(data), "orig_sha256": sha256_bytes(data), "orig_w": orig_size[0], "orig_h": orig_size[1],
            "cache_path": t["cache_path"].relative_to(Path(root)).as_posix(),
            "cache_res": res, "resize_method": method, "cache_sha256": sha256_bytes(png),
            "sample_seed": s["download"]["sample_seed"],
        }

    def reuse_or_none(t):
        data = reusable(t)
        return None if data is None else finish(t, data)

    def fetch_unit(unit):
        """One range request for a span of neighbouring tiles of one zip."""
        datas = fetch_span(reader_for(unit[0]["zip_path"]), [t["member"] for t in unit])
        out = []
        for t, data in zip(unit, datas):  # fetch_span returns members in offset order, as `unit` is
            if s["download"]["keep_original"]:
                atomic_write_bytes(t["orig_path"], data)
            out.append(finish(t, data))
        return out

    d = s["download"]
    with ThreadPoolExecutor(max_workers=max(1, int(d["workers"]))) as ex:
        rows = list(ex.map(reuse_or_none, todo))  # pass 1: verified originals already on disk
        missing = defaultdict(list)
        for i, row in enumerate(rows):
            if row is None:
                todo[i]["index"] = i
                missing[todo[i]["zip_path"]].append(todo[i])
        counts["fetched"] = sum(len(v) for v in missing.values())
        counts["reused"] = len(todo) - counts["fetched"]
        units = []
        for zip_path in sorted(missing):
            by_offset = {t["member"]["header_offset"]: t for t in missing[zip_path]}
            for span in coalesce([t["member"] for t in missing[zip_path]], d["coalesce_gap_bytes"], d["max_span_bytes"]):
                units.append([by_offset[m["header_offset"]] for m in span])
        counts["spans"] = len(units)
        for unit, out in zip(units, ex.map(fetch_unit, units)):  # pass 2: one request per span
            for t, row in zip(unit, out):
                rows[t["index"]] = row
    stats = {"tiles": len(rows), "reports": reports, "reused": counts["reused"], "fetched": counts["fetched"],
             "spans": counts["spans"],
             "stale_originals_refetched": counts["stale_originals_refetched"],
             "bytes_fetched": sum(r.bytes_fetched for r in readers.values()),
             "requests": sum(r.n_requests for r in readers.values()),
             "retries": sum(r.n_retries for r in readers.values())}
    return rows, stats


def cross_role_duplicates(rows: list[dict]) -> list[str]:
    """Original-content hashes that appear under more than one role (exact-duplicate leakage check)."""
    roles = defaultdict(set)
    for r in rows:
        roles[r["orig_sha256"]].add(r["role"])
    return sorted(h for h, rs in roles.items() if len(rs) > 1)


def verify_counts(cfg: dict, rows: list[dict], stats: dict, root=".") -> dict:
    """Rows per role and class must equal the plan, and every cache file must exist. Returns per-role counts."""
    per = defaultdict(Counter)
    for r in rows:
        per[r["role"]][r["class"]] += 1
        if not (Path(root) / r["cache_path"]).is_file():
            raise CountMismatchError(f"cache file missing: {r['cache_path']}")
    for rep in stats["reports"]:
        n = cfg["starc9"]["tiles_per_class"][rep["role"]]
        for cls in cfg["starc9"]["classes"]:
            want = rep["per_class"][cls] if n == "all" else n
            if per[rep["role"]][cls] != want:
                raise CountMismatchError(f"{rep['role']}/{cls}: {per[rep['role']][cls]} tiles, expected {want}")
    return {role: dict(sorted(c.items())) for role, c in per.items()}


def data_hash(cfg: dict) -> str:
    """Hash of the settings that define *which* tiles and pixels are in the manifest (not how they are fetched)."""
    s = cfg["starc9"]
    return config_hash({"repo_id": s["repo_id"], "revision": s["revision"], "classes": s["classes"],
                        "class_aliases": s.get("class_aliases"), "sources": s["sources"], "roles": s["roles"],
                        "tiles_per_class": s["tiles_per_class"], "sample_seed": s["download"]["sample_seed"],
                        "image": cfg["image"]})


def manifest_path(cfg: dict, roles: list[str], root=".") -> Path:
    name = f"starc9_{'-'.join(roles)}_{require(cfg, 'image.resolution')}px_{data_hash(cfg)}.csv"
    return Path(root) / cfg["paths"]["manifests"] / name


def run_acquisition(cfg: dict, roles: list[str], reader_factory=None, root=".", progress=None) -> dict:
    """Acquire, verify counts, refuse cross-role duplicates, then (only then) write the hashed manifest."""
    rows, stats = acquire(cfg, roles, reader_factory, root, progress)
    per_role = verify_counts(cfg, rows, stats, root)
    dups = cross_role_duplicates(rows)
    if dups:
        raise LeakageError(f"{len(dups)} exact-duplicate tiles appear under more than one role, e.g. {dups[:3]}; "
                           "no manifest written")
    path = manifest_path(cfg, roles, root)
    digest = write_manifest(rows, path, sort_keys=["role", "class", "member"])
    return {"manifest": path.relative_to(Path(root)).as_posix(), "manifest_sha256": digest, "tiles": stats["tiles"],
            "per_role": per_role, "reused": stats["reused"], "fetched": stats["fetched"],
            "stale_originals_refetched": stats["stale_originals_refetched"], "bytes_fetched": stats["bytes_fetched"],
            "requests": stats["requests"], "retries": stats["retries"], "cross_role_exact_duplicates": 0,
            "orig_sizes": dict(Counter(f"{r['orig_w']}x{r['orig_h']}" for r in rows))}
