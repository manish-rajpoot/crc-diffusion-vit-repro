import io
import random
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff.config import load_config  # noqa: E402
from crcdiff.remote_zip import LocalRangeReader  # noqa: E402

HELD_OUT = {"tcga20k": "TCGA-FOLDER", "stanford_small": "SMALL-FOLDER", "stanford_large": "LARGE-FOLDER"}


def png_bytes(seed: int, size: int = 32) -> bytes:
    from PIL import Image

    rnd = random.Random(seed)
    im = Image.frombytes("RGB", (size, size), bytes(rnd.getrandbits(8) for _ in range(size * size * 3)))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def smoke_cfg():
    return load_config([ROOT / "config" / "smoke.yaml"])


@pytest.fixture
def fake_repo(tmp_path, smoke_cfg):
    """Local stand-in for the STARC-9 repo: per-class train zips and held-out single zips.

    Returns (cfg, reader_factory, work_root). 12 tiles per class in train, 6 per class per held-out set.
    """
    cfg, repo, seed = smoke_cfg, tmp_path / "repo", 0
    for name, n in {"train": 108, **{k: 54 for k in HELD_OUT}}.items():  # totals of this fake repo, not the real ones
        cfg["starc9"]["sources"][name]["expected_total"] = n
    cfg["starc9"]["download"]["workers"] = 3
    for cls in cfg["starc9"]["classes"]:
        p = repo / cfg["starc9"]["sources"]["train"]["path"].format(cls=cls)
        p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            for i in range(1, 13):
                seed += 1
                z.writestr(f"{cls}/{cls}_{i:04d}.png", png_bytes(seed))
    for source, folder in HELD_OUT.items():
        p = repo / cfg["starc9"]["sources"][source]["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:
            z.writestr(f"{folder}/", b"")
            z.writestr(f"{folder}/readme.txt", b"not an image")
            for cls in cfg["starc9"]["classes"]:
                for i in range(1, 7):
                    seed += 1
                    z.writestr(f"{folder}/{cls}/{cls}_{i:04d}.png", png_bytes(seed))
    readers = []

    def factory(path):
        readers.append(LocalRangeReader(repo / path))
        return readers[-1]

    factory.readers = readers
    return cfg, factory, tmp_path / "work"


@pytest.fixture
def crc_tree(tmp_path):
    """Synthetic CRCHistoPhenotypes-like tree: 20 source images, 4 classes, leaky shipped split, duplicates."""
    classes = ["epithelial", "fibroblast", "inflammatory", "others"]
    root, n = tmp_path / "crc", 0
    for src in range(1, 21):
        for ci, cls in enumerate(classes):
            for k in range(1, 5 + ci):
                n += 1
                d = root / ("test" if k == 1 else "train") / cls
                d.mkdir(parents=True, exist_ok=True)
                (d / f"img{src}_{n}.jpeg").write_bytes(f"nucleus-{n}".encode())
    (root / "train" / "others" / "img3_9001.jpeg").write_bytes(b"same-label-dup")
    (root / "train" / "others" / "img17_9002.jpeg").write_bytes(b"same-label-dup")
    (root / "train" / "epithelial" / "img5_9003.jpeg").write_bytes(b"conflict-dup")
    (root / "test" / "fibroblast" / "img9_9004.jpeg").write_bytes(b"conflict-dup")
    return root, classes, r"^img(?P<src>\d+)_(?P<nucleus>\d+)\.jpe?g$"
