"""EXTERNAL EVALUATION TOOL - contains a PRETRAINED network (decision 12).

FLAG: ``EXTERNAL_EVALUATION_TOOL = True``. Every ledger row that uses this module must carry
``external_evaluation_tool=true``.

This is the only module in the project allowed to load external weights: the standard FID Inception-v3
(pytorch-fid's port of the TensorFlow FID network, weights ``pt_inception-2015-12-05-6726825d.pth``,
fetched once by pytorch-fid into the torch hub cache, outside the repository). It is a measuring
instrument only. It is never used in training, never part of any proposed model, and must never be
imported by training or model code: the AST guard allows only ``scripts/s4_fid.py`` to import it, and
the import itself fails if it comes from a training/model module.

FID is computed on un-augmented uint8 tiles: Inception pool3 features (2048-d, inputs resized to 299 px
inside the network), Gaussian statistics in float64, Frechet distance via a symmetric eigen-decomposition.

S5 additions (review F3-F5): the ``evaluation_network`` record carries the pytorch-fid, scipy and torch
versions; :func:`fid_report` adds a real-vs-real reference at the SAME n as the synthetic side (a seeded
subsample of the held-out validation tiles vs the real training tiles); :func:`memorisation_check` compares nearest-neighbour
distances to the training tiles in the same Inception feature space.
"""
from __future__ import annotations

import inspect
from pathlib import Path

EXTERNAL_EVALUATION_TOOL = True
FID_FEATURE_DIM = 2048
FID_WEIGHTS_SHA256_PREFIX = "6726825d"  # torch hub convention: the file name carries a SHA-256 prefix
_TRAINING_MODULES = ("crcdiff.train", "crcdiff.generator", "crcdiff.models", "crcdiff.sampling", "crcdiff.data",
                     "crcdiff.checkpoint")


def _refuse_training_importers() -> None:
    for frame in inspect.stack()[2:]:
        name = frame.frame.f_globals.get("__name__", "")
        if name in _TRAINING_MODULES:
            raise ImportError(f"{name} must not import the external evaluation tool (pretrained Inception)")


_refuse_training_importers()


def package_versions() -> dict:
    """Versions of the packages that define the measurement (recorded in every evaluation row)."""
    import pytorch_fid
    import scipy
    import torch

    return {"pytorch_fid": pytorch_fid.__version__, "scipy": scipy.__version__, "torch": torch.__version__}


def inception():
    """The FID Inception-v3 (pool3, 2048-d) on the GPU, eval mode, plus a record of its weights file."""
    import torch
    from pytorch_fid.inception import FID_WEIGHTS_URL, InceptionV3

    from .device import require_cuda
    from .manifest import sha256_file

    dev = require_cuda()
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[FID_FEATURE_DIM]], resize_input=True, normalize_input=True)
    model = model.to(dev).eval().requires_grad_(False)
    path = Path(torch.hub.get_dir()) / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    sha = sha256_file(path)
    if not sha.startswith(FID_WEIGHTS_SHA256_PREFIX):
        raise RuntimeError(f"FID Inception weights {path.name} do not match their published hash prefix")
    return model, {"name": "pytorch-fid InceptionV3 (FID weights)", "url": FID_WEIGHTS_URL, "sha256": sha,
                   "feature_dim": FID_FEATURE_DIM, "external_evaluation_tool": True, "packages": package_versions()}


def features(model, x_u8, batch_size: int = 200):
    """Pool3 features (float64, on the GPU) of uint8 tiles N x 3 x H x W."""
    import torch

    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(x_u8), batch_size):
            xb = x_u8[i:i + batch_size].to(dev).float().div(255)
            out.append(model(xb)[0].flatten(1).double())
    return torch.cat(out)


def gaussian_stats(f):
    mu = f.mean(0)
    fc = f - mu
    return mu, fc.T @ fc / (len(f) - 1)


def frechet_distance(mu1, s1, mu2, s2) -> float:
    """||mu1 - mu2||^2 + tr(S1) + tr(S2) - 2 tr((S1 S2)^1/2), with tr((S1 S2)^1/2) = sum sqrt(eig(S1^1/2 S2 S1^1/2))."""
    import torch

    w, v = torch.linalg.eigh(s1)
    r1 = (v * w.clamp(min=0).sqrt()) @ v.T
    m = r1 @ s2 @ r1
    ev = torch.linalg.eigvalsh((m + m.T) / 2).clamp(min=0)
    diff = mu1 - mu2
    return float(diff @ diff + torch.trace(s1) + torch.trace(s2) - 2 * ev.sqrt().sum())


def fid_from_features(fa, fb) -> dict:
    return {"fid": frechet_distance(*gaussian_stats(fa), *gaussian_stats(fb)), "n_a": len(fa), "n_b": len(fb)}


def same_n_subsample(n_total: int, n: int, seed: int, device):
    """Seeded indices of ``n`` of ``n_total`` items (the same-n real reference sample)."""
    import torch

    if n > n_total:
        raise ValueError(f"cannot draw {n} of {n_total} reference tiles")
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randperm(n_total, generator=g, device=device)[:n].sort().values


def fid_report(f_syn, f_train, f_ref, ref_name: str, seed: int = 0) -> dict:
    """FID of the synthetic features against train and the held-out reference set ``ref_name`` (named by the
    caller from the config), plus two real-vs-real references: the full-size one (train vs all reference tiles)
    and one at the synthetic n (review F4)."""
    idx = same_n_subsample(len(f_ref), len(f_syn), seed, f_ref.device)
    return {"synthetic_vs_real_train": fid_from_features(f_syn, f_train),
            f"synthetic_vs_real_{ref_name}": fid_from_features(f_syn, f_ref),
            f"reference_real_train_vs_real_{ref_name}": fid_from_features(f_train, f_ref),
            f"reference_real_{ref_name}_same_n_vs_real_train": {**fid_from_features(f_ref[idx], f_train),
                                                                 "subsample_seed": seed}}


def same_n_key(report: dict) -> str:
    """Key of the same-n real-vs-real reference in a :func:`fid_report` result."""
    (k,) = [k for k in report if k.endswith("_same_n_vs_real_train")]
    return k


def nearest_distances(fa, fb, chunk: int = 250):
    """Euclidean distance from every row of ``fa`` to its nearest row of ``fb`` (float64)."""
    import torch

    fa, fb = fa.double(), fb.double()
    nb = (fb * fb).sum(1)
    out = []
    for i in range(0, len(fa), chunk):
        a = fa[i:i + chunk]
        d2 = (a * a).sum(1, keepdim=True) + nb[None] - 2 * a @ fb.T
        out.append(d2.clamp(min=0).min(1).values.sqrt())
    return torch.cat(out)


def memorisation_check(f_syn, f_real_heldout, f_train) -> dict:
    """Review F5: for each synthetic image the distance to its nearest real training tile, against the same
    distance for the same number of held-out real (validation) tiles. Reports both medians and the fraction
    of synthetic images closer to the training set than the 1st percentile of the real-to-train distances."""
    import torch

    if len(f_syn) != len(f_real_heldout):
        raise ValueError("the held-out real sample must have the same n as the synthetic sample")
    ds, dr = nearest_distances(f_syn, f_train), nearest_distances(f_real_heldout, f_train)
    p1 = float(torch.quantile(dr, 0.01))
    return {"median_nn_dist_synthetic_to_train": float(ds.median()), "median_nn_dist_real_heldout_to_train": float(dr.median()),
            "real_heldout_to_train_p01": p1, "frac_synthetic_below_real_p01": float((ds < p1).double().mean()),
            "min_nn_dist_synthetic_to_train": float(ds.min()), "n_synthetic": len(ds), "n_real_heldout": len(dr),
            "n_train": len(f_train), "feature_space": "FID Inception pool3 (2048-d), Euclidean"}
