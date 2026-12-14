"""Trainable parameter counts from the model definitions (S14 Part 2). CPU only, read-only: no
weights are loaded or trained, nothing is written to the ledger. Writes results/tables/t8_parameter_counts.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from crcdiff.models import build_unet, build_vit  # noqa: E402


def trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--vit-classes", type=int, nargs="+", default=[9, 4])
    ap.add_argument("--gen-classes", type=int, default=9, help="real classes; the null class adds one embedding")
    ap.add_argument("--out", default=str(ROOT / "results" / "tables" / "t8_parameter_counts.csv"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    rows = []
    for k in a.vit_classes:
        m = build_vit(cfg["model"]["vit"], num_classes=k, image_size=a.image_size, seed=0)
        rows.append({"model": f"ViT-B/16 classifier ({a.image_size} px input)", "head_classes": k,
                     "parameters": trainable(m)})
    null = bool(cfg["generator"]["null_class"])
    u = build_unet(cfg["model"]["unet"], num_classes=a.gen_classes, image_size=a.image_size, seed=0, null_class=null)
    n_emb = u.class_embedding.num_embeddings
    rows.append({"model": f"Generator UNet2DModel ({a.image_size} px, {n_emb} class embeddings incl. null)",
                 "head_classes": n_emb, "parameters": trainable(u)})
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "head_classes", "parameters"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']}, classes {r['head_classes']}: {r['parameters']:,}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
