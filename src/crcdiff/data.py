"""Tile data for the classifier: the test-set seal, verified in-RAM loading of the cached tiles,
seeded batch order and (GPU) classical augmentation.

The cached tiles are small (N x 3 x res x res uint8), so a role is held in RAM as one tensor;
there are no worker processes and the data order depends only on (seed, step).
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from .manifest import sha256_bytes

TEST_ROLE = "test"


class TestSealError(RuntimeError):
    __test__ = False  # not a pytest class


def rows_for_role(rows: list[dict], role: str, *, final: bool = False) -> list[dict]:
    """Manifest rows of one role. The test role is sealed: it is released only with ``final=True``."""
    if role == TEST_ROLE and not final:
        raise TestSealError("the test set is sealed: it may be read only for a final evaluation (explicit --final)")
    out = [r for r in rows if r["role"] == role]
    if not out:
        raise ValueError(f"manifest has no rows for role '{role}'")
    return out


def load_tiles(rows: list[dict], root, verify: bool = True, workers: int = 8):
    """Read cached tiles into RAM. Returns (uint8 tensor N x 3 x H x W, int64 labels).

    With ``verify`` every file's SHA-256 must equal the manifest's ``cache_sha256``.
    """
    import numpy as np
    import torch
    from PIL import Image

    root, res = Path(root), int(rows[0]["cache_res"])
    out = np.empty((len(rows), res, res, 3), dtype=np.uint8)

    def one(i):
        r = rows[i]
        data = (root / r["cache_path"]).read_bytes()
        if verify and sha256_bytes(data) != r["cache_sha256"]:
            raise ValueError(f"cached tile does not match the manifest hash: {r['cache_path']}")
        im = Image.open(io.BytesIO(data))
        if im.mode != "RGB" or im.size != (res, res):
            raise ValueError(f"unexpected tile format {im.mode} {im.size}: {r['cache_path']}")
        out[i] = np.asarray(im)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, range(len(rows))))
    x = torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
    return x, y


def channel_stats(x_u8, chunk: int = 2048) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of a uint8 tile tensor, on the [0, 1] scale.

    Chunks are summed in host memory, so the value is the same whether the tiles are already on the GPU or not.
    """
    import torch

    n, s, s2 = 0, torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(x_u8), chunk):
        b = x_u8[i:i + chunk].cpu().double().div(255)
        n += b.shape[0] * b.shape[2] * b.shape[3]
        s += b.sum((0, 2, 3))
        s2 += (b * b).sum((0, 2, 3))
    mean = s / n
    return mean.tolist(), (s2 / n - mean * mean).sqrt().tolist()


@lru_cache(maxsize=4)
def epoch_permutation(n: int, seed: int, epoch: int):
    import torch

    return torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1_000_003 + epoch))


def batch_indices(n: int, batch_size: int, seed: int, step: int):
    """Indices of optimiser step ``step``: a pure function of (n, batch_size, seed, step).

    The stream is the concatenation of seeded per-epoch permutations, so every image is seen
    once per epoch and a resumed run continues with exactly the same batches.
    """
    import torch

    epoch, off = divmod(step * batch_size, n)
    idx = epoch_permutation(n, seed, epoch)[off:off + batch_size]
    if len(idx) < batch_size:
        idx = torch.cat([idx, epoch_permutation(n, seed, epoch + 1)[:batch_size - len(idx)]])
    return idx


def gather_mixed(idx, n_real: int, x_real, y_real, x_syn=None, y_syn=None):
    """uint8 batch and labels for union indices ``idx`` (CPU), in index order, on the device of ``x_real``.

    Indices < n_real select real tiles (gathered where ``x_real`` lives, the GPU in training); the others select
    synthetic tiles ``idx - n_real`` from ``x_syn`` (host RAM), which are copied to the device. Without synthetic
    indices in the batch this is exactly the real-only gather ``x_real[idx]``.
    """
    import torch

    dev = x_real.device
    is_syn = idx >= n_real
    if x_syn is None or not bool(is_syn.any()):
        if bool(is_syn.any()):
            raise IndexError("union index beyond the real tiles but no synthetic tiles were given")
        i = idx.to(dev)
        return x_real[i], y_real[i]
    rpos, spos = (~is_syn).nonzero().squeeze(1), is_syn.nonzero().squeeze(1)
    x = torch.empty((len(idx), *x_real.shape[1:]), dtype=torch.uint8, device=dev)
    y = torch.empty(len(idx), dtype=torch.long, device=dev)
    ri, si = idx[rpos].to(dev), idx[spos] - n_real
    rpos, spos = rpos.to(dev), spos.to(dev)
    x[rpos], y[rpos] = x_real[ri], y_real[ri]
    x[spos], y[spos] = x_syn[si].to(dev), y_syn[si.to(y_syn.device)].to(dev)
    return x, y


def mixed_stream_counts(n_real: int, n_synthetic: int, batch_size: int, seed: int, total_steps: int,
                        labels_real=None, labels_syn=None) -> dict:
    """Real and synthetic samples seen over steps [0, total_steps) of the union stream (decision 37).

    The union stream is ``batch_indices(n_real + n_synthetic, ...)``; indices < n_real are real tiles. With labels,
    also returns the per-class sample counts.
    """
    import torch

    n, syn, per_class = n_real + n_synthetic, 0, None
    if labels_real is not None:
        labels = torch.cat([labels_real.cpu(), labels_syn.cpu() if labels_syn is not None else labels_real[:0].cpu()])
        per_class = torch.zeros(int(labels.max()) + 1, dtype=torch.long)
    for step in range(total_steps):
        idx = batch_indices(n, batch_size, seed, step)
        syn += int((idx >= n_real).sum())
        if per_class is not None:
            per_class += torch.bincount(labels[idx], minlength=len(per_class))
    out = {"real_samples_seen": total_steps * batch_size - syn, "synthetic_samples_seen": syn}
    if per_class is not None:
        out["per_class_samples_seen"] = per_class.tolist()
    return out


def augment(x, acfg: dict, seed: int, step: int):
    """Classical augmentation on a float batch in [0, 1] (B x 3 x H x W, square). Seeded by (seed, step).

    Flips, 90-degree rotations, then brightness, contrast and saturation jitter (uniform in 1 +/- amount).
    """
    import torch

    g = torch.Generator().manual_seed(seed * 7_919 + step + 1)
    b, dev = x.shape[0], x.device

    def mask():
        return (torch.rand(b, generator=g) < 0.5).to(dev)[:, None, None, None]

    def factor(amount):
        return (1 + (torch.rand(b, generator=g) * 2 - 1) * amount).to(dev, x.dtype)[:, None, None, None]

    if acfg.get("hflip"):
        x = torch.where(mask(), x.flip(3), x)
    if acfg.get("vflip"):
        x = torch.where(mask(), x.flip(2), x)
    if acfg.get("rot90"):
        k = torch.randint(0, 4, (b,), generator=g).to(dev)
        x = x.clone()
        for q in (1, 2, 3):
            sel = k == q
            if sel.any():
                x[sel] = torch.rot90(x[sel], q, (2, 3))
    if acfg.get("brightness"):
        x = x * factor(acfg["brightness"])
    if acfg.get("contrast"):
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * factor(acfg["contrast"]) + mean
    if acfg.get("saturation"):
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - gray) * factor(acfg["saturation"]) + gray
    return x.clamp(0, 1)
