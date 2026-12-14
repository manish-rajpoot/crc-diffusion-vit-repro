"""Re-split CRCHistoPhenotypes by source image (class-balanced) and write a hashed split manifest + label-fraction lists.

Ratios, seed, minimum class share, root and label fractions come from the config (crc_histo.*).
Reads local files only. Fails hard if a class is missing from a split or below the minimum share.
Example: python scripts/s2_make_crc_splits.py -c config/smoke.yaml
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.config import add_cli, config_hash, load_config, require  # noqa: E402
from crcdiff.manifest import assert_disjoint, write_manifest  # noqa: E402
from crcdiff.splits import drop_exact_duplicates, label_fraction_subsets, scan_crc, split_by_group, split_report  # noqa: E402

ap = argparse.ArgumentParser()
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
c = cfg["crc_histo"]
ratios, fractions = require(cfg, "crc_histo.split.ratios"), require(cfg, "crc_histo.label_fractions")
min_share = require(cfg, "crc_histo.split.min_class_share")

rows = scan_crc(ROOT / c["root"], c["classes"], c["filename_regex"])
dedup = {"n_in": len(rows), "n_kept": len(rows)}
if c["split"]["drop_exact_duplicates"]:
    rows, dedup = drop_exact_duplicates(rows)
rows = split_by_group(rows, ratios, c["split"]["seed"], classes=c["classes"], min_class_share=min_share,
                      n_trials=c["split"]["balance_trials"])
assert_disjoint(rows, "src_image")
assert_disjoint(rows, "sha256")
out = ROOT / cfg["paths"]["manifests"]
tag = f"{Path(c['root']).name}_{config_hash(c)}"
digest = write_manifest(rows, out / f"crc_histo_split_{tag}.csv", sort_keys=["path"])
subsets = label_fraction_subsets(rows, fractions, c["label_fraction_seed"])
(out / f"crc_histo_label_fractions_{tag}.json").write_text(
    json.dumps({"split_manifest_sha256": digest, "seed": c["label_fraction_seed"],
                "subsets": {str(f): v for f, v in subsets.items()}}, indent=0), encoding="utf-8")
print(json.dumps({"manifest": f"crc_histo_split_{tag}.csv", "manifest_sha256": digest,
                  "dedup": {k: (len(v) if isinstance(v, list) else v) for k, v in dedup.items()},
                  "splits": split_report(rows), "label_fraction_sizes": {str(f): len(v) for f, v in subsets.items()}}))
