"""S9 Part 1 data checks: METADATA ONLY. No model is evaluated and no test image is opened (files are only stat-ed).

  python scripts/s9_data_checks.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml

Writes docs/s9_data_checks.json: (a) TCGA-20K test rows in the STARC-9 manifest, local presence, count and class
balance; (b) identifier fields available for TCGA-20K / Stanford-small (member names and the remote listing) and for
CRCHistoPhenotypes; (c) the CRCHistoPhenotypes split by source image and the label-fraction file.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402


def name_patterns(rows):
    return dict(Counter(re.sub(r"\d+", "#", r["member"].rsplit("/", 1)[-1]) for r in rows).most_common())


def main():
    ap = argparse.ArgumentParser()
    add_cli(ap)
    cfg = load_config(*(lambda a: (a.config, a.override))(ap.parse_args()))
    mpath = manifest_path(cfg, ["train", "val", "test"], ROOT)
    rows = read_manifest(mpath)  # metadata (CSV) only
    out = {"starc9_manifest": mpath.name, "starc9_manifest_sha256": sha256_file(mpath)}
    for role in ("test", "val"):
        sub = [r for r in rows if r["role"] == role]
        out[f"starc9_{role}"] = {
            "source": sorted({r["source"] for r in sub}), "n_manifest": len(sub),
            "n_cached_files_present": sum((ROOT / r["cache_path"]).is_file() for r in sub),
            "per_class": dict(sorted(Counter(r["class"] for r in sub).items())),
            "manifest_columns": list(sub[0]), "member_name_patterns": name_patterns(sub)}
    listing = json.loads((ROOT / "docs" / "s2_remote_listing.json").read_text(encoding="utf-8"))["sources"]
    out["remote_listing"] = {k: {"files": v["files"], "extensions": v["extensions"], "examples": v["examples"]}
                             for k, v in listing.items()}
    crc_path = ROOT / cfg["rq2"]["split_manifest"]
    crc = read_manifest(crc_path)
    split = {}
    for s in ("train", "val", "test"):
        sub = [r for r in crc if r["split"] == s]
        split[s] = {"n": len(sub), "source_images": len({r["src_image"] for r in sub}),
                    "per_class": dict(sorted(Counter(r["class"] for r in sub).items()))}
    srcs = [{r["src_image"] for r in crc if r["split"] == s} for s in ("train", "val", "test")]
    lf = json.loads((ROOT / cfg["rq2"]["label_fraction_file"]).read_text(encoding="utf-8"))
    by = {r["path"]: r for r in crc}
    subsets = {k: set(v) for k, v in lf["subsets"].items()}
    out["crc"] = {"manifest": crc_path.name, "manifest_sha256": sha256_file(crc_path), "columns": list(crc[0]),
                  "split": split, "test_role_exists": split["test"]["n"] > 0,
                  "source_images_disjoint": not (srcs[0] & srcs[1] or srcs[0] & srcs[2] or srcs[1] & srcs[2]),
                  "label_fractions": {"file": Path(cfg["rq2"]["label_fraction_file"]).name,
                                      "split_manifest_sha256_matches": lf["split_manifest_sha256"] == sha256_file(crc_path),
                                      "seed": lf["seed"],
                                      "sizes": {k: len(v) for k, v in subsets.items()},
                                      "per_class": {k: dict(sorted(Counter(by[p]["class"] for p in v).items()))
                                                    for k, v in subsets.items()},
                                      "train_only": all(by[p]["split"] == "train" for v in subsets.values() for p in v),
                                      "nested": subsets["0.1"] <= subsets["0.2"] <= subsets["1.0"]}}
    (ROOT / "docs" / "s9_data_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"tcga_test": out["starc9_test"]["n_manifest"], "present": out["starc9_test"]["n_cached_files_present"],
                      "crc_split": {k: v["n"] for k, v in split.items()}, "fractions": out["crc"]["label_fractions"]["sizes"]}))


if __name__ == "__main__":
    main()
