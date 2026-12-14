"""Is STARC-9 'Training_data_normalized' already stain-normalised? (Amendment 1, A4)

Macenko normalisation rebuilds every pixel as OD = C x HE_ref with two FIXED reference stain vectors.
So, in optical density (OD) space, the tissue pixels of a normalised tile lie (up to uint8 rounding
and clipping) in one 2-D plane, and that plane is the SAME for every tile. Raw H&E from many slides
does not have this: the out-of-plane share is larger and the plane orientation varies with the slide.

Per tile (tissue pixels, OD > threshold in all channels):
  - residual: share of OD variance outside the best 2-D plane through the origin (3rd singular value^2 / total)
  - normal:   unit normal of that plane; the angle between each tile's normal and the median normal
  - stain vectors: Macenko estimates (H, E), angle to the median H / E vector
Reads the original 256 px PNGs of the train and validation roles only (the sealed test role is not read).

  python scripts/s3_stain_check.py -c config/amendment1.yaml [--per-class 100]
"""
import argparse
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.data import rows_for_role  # noqa: E402
from crcdiff.manifest import read_manifest  # noqa: E402

OD_THRESHOLD = 0.15
ALPHA = 1.0  # Macenko angle percentiles (alpha, 100 - alpha)


def od(rgb):
    return -np.log((rgb.astype(np.float64) + 1.0) / 256.0)


def tile_stats(path):
    rgb = np.asarray(Image.open(io.BytesIO(Path(path).read_bytes())).convert("RGB")).reshape(-1, 3)
    x = od(rgb)
    x = x[(x > OD_THRESHOLD).all(1)]
    if len(x) < 500:
        return None
    _, s, vt = np.linalg.svd(x, full_matrices=False)  # plane through the origin (OD = C x HE has no offset)
    residual = s[2] ** 2 / (s ** 2).sum()
    normal = vt[2] * np.sign(vt[2][np.argmax(np.abs(vt[2]))])
    # Macenko stain vectors from the top-2 eigenvectors of the OD covariance
    _, v = np.linalg.eigh(np.cov(x.T))
    plane = v[:, [2, 1]]
    plane[:, 0] *= np.sign(plane[:, 0].sum())
    plane[:, 1] *= np.sign(plane[:, 1].sum())
    proj = x @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, ALPHA), np.percentile(phi, 100 - ALPHA)
    a = plane @ np.array([np.cos(lo), np.sin(lo)])
    b = plane @ np.array([np.cos(hi), np.sin(hi)])
    h, e = (a, b) if a[0] > b[0] else (b, a)  # haematoxylin absorbs more red light
    return {"residual": residual, "normal": normal, "h": h / np.linalg.norm(h), "e": e / np.linalg.norm(e),
            "tissue_px": len(x)}


def angle_deg(u, ref):
    return np.degrees(np.arccos(np.clip(np.abs(u @ ref), -1, 1)))


def summarise(stats):
    n = np.array([s["normal"] for s in stats])
    med_n = np.median(n, 0)
    med_n /= np.linalg.norm(med_n)
    out = {"tiles": len(stats)}
    res = np.array([s["residual"] for s in stats]) * 100
    out["residual_pct"] = {"median": round(float(np.median(res)), 3), "p95": round(float(np.percentile(res, 95)), 3)}
    for key, vecs in (("plane_normal", n), ("h_vector", np.array([s["h"] for s in stats])),
                      ("e_vector", np.array([s["e"] for s in stats]))):
        med = np.median(vecs, 0)
        med /= np.linalg.norm(med)
        ang = angle_deg(vecs, med)
        out[key] = {"median_vector": [round(float(v), 3) for v in med],
                    "angle_to_median_deg": {"median": round(float(np.median(ang)), 2),
                                            "p95": round(float(np.percentile(ang, 95)), 2)}}
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--per-class", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
add_cli(ap)
a = ap.parse_args()
cfg = load_config(a.config, a.override)
rows = read_manifest(manifest_path(cfg, ["train", "val", "test"], ROOT))
data_root = ROOT / cfg["paths"]["data_root"] / "starc9"
report = {"method": __doc__.split("\n\n")[1].replace("\n", " "), "od_threshold": OD_THRESHOLD, "per_class": a.per_class}
for role in ("train", "val"):
    by_class = defaultdict(list)
    for r in rows_for_role(rows, role):
        by_class[r["class"]].append(data_root / r["source"] / r["class"] / Path(r["member"]).name)
    stats, per_class, skipped = [], {}, 0
    for cls in sorted(by_class):
        pick = random.Random(f"{a.seed}|stain|{role}|{cls}").sample(sorted(by_class[cls]), min(a.per_class, len(by_class[cls])))
        cs = [s for s in (tile_stats(p) for p in pick) if s is not None]
        skipped += len(pick) - len(cs)
        per_class[cls] = summarise(cs)
        stats += cs
    report[role] = {"all": summarise(stats), "skipped_low_tissue": skipped,
                    "per_class_residual_median_pct": {c: v["residual_pct"]["median"] for c, v in per_class.items()},
                    "per_class_normal_angle_median_deg": {c: v["plane_normal"]["angle_to_median_deg"]["median"]
                                                          for c, v in per_class.items()}}
out = ROOT / "docs" / "s3_stain_check.json"
out.write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps({k: report[k]["all"] for k in ("train", "val")}))
