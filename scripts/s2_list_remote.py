"""List STARC-9 zip contents from central directories only (metadata, no tiles) and check labels.

Usage: python scripts/s2_list_remote.py --sources tcga20k,stanford_small [--out docs/s2_remote_listing.json]
Prints per-source: files per class folder, unknown folders, extensions, mean file size.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.acquire import get_listing, members_by_class, source_zips  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sources", required=True)
ap.add_argument("--out", default="docs/s2_remote_listing.json")
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
result = {"repo_id": cfg["starc9"]["repo_id"], "revision": cfg["starc9"]["revision"], "sources": {}}
for source in a.sources.split(","):
    folders, exts, nbytes, n, examples = Counter(), Counter(), 0, 0, []
    for _, path in source_zips(cfg, source):
        for m in get_listing(cfg, path, root=ROOT):
            parts = m["name"].split("/")
            folders["/".join(parts[:-1]) or "<root>"] += 1
            exts[parts[-1].rsplit(".", 1)[-1].lower()] += 1
            nbytes += m["file_size"]; n += 1
            if len(examples) < 3:
                examples.append(m["name"])
    _, rep = members_by_class(cfg, source, root=ROOT)
    result["sources"][source] = {"files": n, "folders": dict(folders), "extensions": dict(exts),
                                 "mean_bytes": round(nbytes / max(n, 1)), "examples": examples,
                                 "per_class_after_mapping": rep["per_class"], "skipped": rep["skipped"]}
    print(source, json.dumps(result["sources"][source])[:1500])
out = ROOT / a.out
prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"sources": {}}
prev.update({k: v for k, v in result.items() if k != "sources"})
prev["sources"].update(result["sources"])
out.write_text(json.dumps(prev, indent=1), encoding="utf-8")
