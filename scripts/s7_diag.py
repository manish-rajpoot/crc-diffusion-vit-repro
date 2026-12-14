"""S7 Part 1b: class diagnostic montage for review (not a result). No training.

  python scripts/s7_diag.py -c config/amendment1.yaml -o generator.deterministic=false

For each class in --classes, one PNG (runs/s7_diag/<CLASS>.png, never committed) with two rows of 16 tiles:
row 1 = synthetic images (class, index 0..15) of the pool (sampler settings from --pool-config, i.e. the same
initial noise and sampler as the S7 pool), row 2 = 16 real role-train tiles of the class drawn with --real-seed.
The generator is final.pt (EMA), loaded and ledger-verified through generator.load_generator. Only the train role
of the manifest is read.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.data import load_tiles, rows_for_role  # noqa: E402
from crcdiff.generator import load_generator  # noqa: E402
from crcdiff.manifest import read_manifest  # noqa: E402
from crcdiff.sampling import sample_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experiment-id", default="s5_ddpm_128px_e100_seed0")
    ap.add_argument("--pool-config", default="config/s7_pool.yaml")
    ap.add_argument("--classes", default="ADI,FCT,NCS")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--real-seed", type=int, default=0)
    ap.add_argument("--out", default="runs/s7_diag")
    add_cli(ap)
    a = ap.parse_args()
    gcfg = load_config(a.config, a.override)
    gcfg["generator"]["epochs"], gcfg["seed"] = a.epochs, a.seed
    pcfg = load_config(a.config + [str(ROOT / a.pool_config)], a.override)
    s, classes, res = pcfg["generator"]["sample"], pcfg["starc9"]["classes"], pcfg["image"]["resolution"]
    model, gen_sha, _ = load_generator(gcfg, a.experiment_id, ROOT, "ema")
    train_rows = rows_for_role(read_manifest(manifest_path(pcfg, ["train", "val", "test"], ROOT)), "train")
    assert {r["role"] for r in train_rows} == {"train"}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    info = {"generator_checkpoint_sha256": gen_sha, "steps": s["steps"], "guidance": s["guidance_scale"], "eta": s["eta"],
            "pool_seed": s["seed"], "batch_size": s["batch_size"], "guided_mode": s["guided_mode"],
            "real_seed": a.real_seed, "classes": {}}
    for name in a.classes.split(","):
        c = classes.index(name)
        syn = sample_items(model, [(c, i) for i in range(a.n)], pcfg["generator"], s["steps"], s["guidance_scale"],
                           s["seed"], res, s["batch_size"], eta=s["eta"], amp_dtype=pcfg["generator"]["amp_dtype"],
                           guided_mode=s["guided_mode"])
        rows_c = sorted((r for r in train_rows if r["class"] == name), key=lambda r: r["cache_path"])
        pick = np.random.default_rng(a.real_seed).choice(len(rows_c), a.n, replace=False)
        chosen = [rows_c[i] for i in sorted(pick)]
        real = load_tiles(chosen, ROOT)[0]
        syn_h = syn.permute(0, 2, 3, 1).contiguous().cpu().numpy()  # host copies for the PNG only
        real_h = real.permute(0, 2, 3, 1).contiguous().numpy()
        img = np.concatenate([np.concatenate(list(syn_h), 1), np.concatenate(list(real_h), 1)], 0)
        Image.fromarray(img).save(out / f"{name}.png")
        info["classes"][name] = {"synthetic_indices": list(range(a.n)), "real_tiles": [r["cache_path"] for r in chosen]}
        torch.cuda.empty_cache()
    (out / "montage_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "classes"}))


if __name__ == "__main__":
    main()
