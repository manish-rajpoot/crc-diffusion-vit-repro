"""EXPLORATORY analyses (decision 67; protocol section 7), validation data only, never used for claims of benefit.

Robustness: the fixed perturbations of protocol section 7, applied once with fixed seeds to uint8 tiles (the SAME
perturbed tiles for every model), re-quantised to uint8 and evaluated through the normal prediction path:
  colour_jitter   brightness, contrast and saturation factors uniform in 1 +/- 0.2 per tile;
  blur_s1/blur_s2 Gaussian blur sigma 1 / 2 (kernel 2*ceil(3 sigma)+1, reflect padding);
  noise_0.1       additive Gaussian noise sigma 0.1 on the [0, 1] scale, clipped;
  rotate_15       rotation by an angle uniform in [-15, 15] degrees per tile (bilinear, reflection padding);
  jpeg_50_80      JPEG re-encoding with quality uniform in {50..80} per tile (PIL);
  hed             HED stain perturbation (Ruifrok-Johnston colour deconvolution, per tile and channel
                  h' = alpha h + beta, alpha ~ U(0.95, 1.05), beta ~ U(-0.05, 0.05); Tellez et al. 2018 style).

Attention: :class:`AttentionRecorder` makes every ``nn.MultiheadAttention`` of a torchvision ViT return its per-head
attention probabilities (``need_weights=True, average_attn_weights=False``) and records them; the result is checked
against softmax(Q K^T / sqrt(d)) computed by hand in the tests. Rollout (Abnar & Zuidema 2020): per layer the
head-mean attention plus the identity, rows renormalised, multiplied from the first to the last layer; the CLS row over
the patch tokens (renormalised) is the per-image attention map. Entropy (nats) and the mass on the top
ceil(10 %) patches summarise its concentration.
"""
from __future__ import annotations

import io
import math

PERTURBATIONS = ("colour_jitter", "blur_s1", "blur_s2", "noise_0.1", "rotate_15", "jpeg_50_80", "hed")
RGB_FROM_HED = ((0.65, 0.70, 0.29), (0.07, 0.99, 0.11), (0.27, 0.57, 0.78))  # skimage's rgb_from_hed


def _gen(seed: int, name: str):
    import torch

    return torch.Generator().manual_seed(seed * 1_000_003 + PERTURBATIONS.index(name) + 1)


def gaussian_blur(x, sigma: float):
    import torch
    import torch.nn.functional as F

    r = math.ceil(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def rotate(x, degrees):
    import torch
    import torch.nn.functional as F

    a = degrees * math.pi / 180
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(a)], 1),
                         torch.stack([sin, cos, torch.zeros_like(a)], 1)], 1).to(x.device, x.dtype)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def hed_perturb(x, alpha, beta):
    """x: float [0, 1] B x 3 x H x W; alpha, beta: B x 3. alpha = 1, beta = 0 is the identity (up to float error)."""
    import torch

    m = torch.tensor(RGB_FROM_HED, dtype=torch.float32, device=x.device)
    od = -torch.log(x.float().clamp_min(1e-6)).permute(0, 2, 3, 1)          # B H W 3 optical density
    hed = od @ torch.linalg.inv(m)
    hed = hed * alpha.to(x.device)[:, None, None, :] + beta.to(x.device)[:, None, None, :]
    return torch.exp(-(hed @ m)).permute(0, 3, 1, 2).clamp(0, 1).to(x.dtype)


def _jpeg(x_u8, quality):
    import numpy as np
    import torch
    from PIL import Image

    out = np.empty((len(x_u8), *x_u8.shape[2:], 3), dtype=np.uint8)
    arr = x_u8.permute(0, 2, 3, 1).contiguous().numpy()
    for i in range(len(arr)):
        buf = io.BytesIO()
        Image.fromarray(arr[i]).save(buf, format="JPEG", quality=int(quality[i]))
        out[i] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def perturb(x_u8, name: str, seed: int, device, chunk: int = 1024):
    """Perturbed copy of uint8 tiles (host RAM, N x 3 x H x W) -> uint8 (host RAM). Deterministic random draws per
    tile from a CPU generator seeded by (seed, perturbation); the GPU only does the arithmetic."""
    import torch

    if name not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {name}")
    n, g = len(x_u8), _gen(seed, name)
    if name == "jpeg_50_80":
        return _jpeg(x_u8, torch.randint(50, 81, (n,), generator=g))
    draws = {"colour_jitter": lambda: (torch.rand(n, 3, generator=g) * 2 - 1) * 0.2 + 1,
             "noise_0.1": lambda: None, "rotate_15": lambda: (torch.rand(n, generator=g) * 2 - 1) * 15,
             "hed": lambda: (1 + (torch.rand(n, 3, generator=g) * 2 - 1) * 0.05, (torch.rand(n, 3, generator=g) * 2 - 1) * 0.05),
             "blur_s1": lambda: None, "blur_s2": lambda: None}[name]()
    out = torch.empty_like(x_u8)
    for i in range(0, n, chunk):
        x = x_u8[i:i + chunk].to(device).float().div(255)
        j = slice(i, i + len(x))
        if name == "colour_jitter":
            f = draws[j].to(device)[:, :, None, None, None]
            x = x * f[:, 0]
            mean = x.mean((1, 2, 3), keepdim=True)
            x = (x - mean) * f[:, 1] + mean
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = (x - gray) * f[:, 2] + gray
        elif name in ("blur_s1", "blur_s2"):
            x = gaussian_blur(x, 1.0 if name == "blur_s1" else 2.0)
        elif name == "noise_0.1":
            x = x + (torch.randn(x.shape, generator=g) * 0.1).to(device)
        elif name == "rotate_15":
            x = rotate(x, draws[j])
        elif name == "hed":
            x = hed_perturb(x, draws[0][j], draws[1][j])
        out[i:i + len(x)] = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    return out


class AttentionRecorder:
    """Context manager: every nn.MultiheadAttention in ``model`` returns and records per-head attention probabilities.

    ``self.maps`` is the list (layer order) of B x heads x T x T tensors of the last forward pass. The forward output
    of the model is unchanged (the same MultiheadAttention computation with weights requested).
    """

    def __init__(self, model):
        import torch.nn as nn

        self.mods = [m for m in model.modules() if isinstance(m, nn.MultiheadAttention)]
        if not self.mods:
            raise ValueError("model has no nn.MultiheadAttention layers")
        self.maps, self._orig = [], []

    def __enter__(self):
        for m in self.mods:
            orig = m.forward

            def fwd(*args, _orig=orig, **kw):
                kw["need_weights"], kw["average_attn_weights"] = True, False
                out, w = _orig(*args, **kw)
                self.maps.append(w.detach())
                return out, w

            self._orig.append(orig)
            m.forward = fwd
        return self

    def __exit__(self, *exc):
        for m in self.mods:
            del m.forward  # back to the class method
        self._orig.clear()
        return False

    def reset(self):
        self.maps.clear()


def rollout(maps):
    """Attention rollout from per-layer B x heads x T x T maps -> B x T x T (each row sums to 1)."""
    import torch

    r = None
    for a in maps:
        a = a.float().mean(1)
        a = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
        a = a / a.sum(-1, keepdim=True)
        r = a if r is None else a @ r
    return r


def cls_patch_distribution(r):
    """CLS row of the rollout over the patch tokens, renormalised to sum 1 (B x n_patches)."""
    p = r[:, 0, 1:]
    return p / p.sum(-1, keepdim=True)


def concentration(p, top_frac: float):
    """(entropy in nats, mass on the top ceil(top_frac x n) patches) per image."""
    import torch

    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    k = math.ceil(top_frac * p.shape[-1])
    return ent, p.topk(k, -1).values.sum(-1)
