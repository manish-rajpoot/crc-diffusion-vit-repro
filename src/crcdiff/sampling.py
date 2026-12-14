"""DDIM sampling with optional classifier-free guidance, and the nested synthetic pool.

Nested pool: image ``i`` of class ``c`` starts from its own initial noise, seeded by (pool seed, c, i).
DDIM with eta = 0 is deterministic given that noise, so a pool with fewer images per class is a prefix of
a larger one (the lambda arms of Amendment 1, A6, all draw from one pool).
"""
from __future__ import annotations

import hashlib

from .device import require_cuda
from .train import _amp


def ddim_scheduler(gcfg: dict):
    """DDIM over the generator's training schedule (diffusers DDIMScheduler; a formula, no weights)."""
    from diffusers import DDIMScheduler

    return DDIMScheduler(num_train_timesteps=gcfg["num_train_timesteps"], beta_schedule=gcfg["beta_schedule"],
                         beta_start=gcfg["beta_start"], beta_end=gcfg["beta_end"], prediction_type="epsilon",
                         clip_sample=True)


def image_seed(pool_seed: int, cls: int, index: int) -> int:
    """Seed of the initial noise of image ``index`` of class ``cls`` (independent of batch composition)."""
    return int.from_bytes(hashlib.sha256(f"crcdiff-pool:{pool_seed}:{cls}:{index}".encode()).digest()[:7], "big")


def pool_plan(per_class: dict[int, int]) -> list[tuple[int, int]]:
    """(class, index) of every image of a pool with ``per_class[c]`` images of class ``c``, class-major order."""
    return [(c, i) for c in sorted(per_class) for i in range(per_class[c])]


def initial_noise(items: list[tuple[int, int]], pool_seed: int, shape: tuple[int, int, int]):
    import torch

    dev = require_cuda()
    return torch.stack([torch.randn(shape, generator=torch.Generator(device=dev).manual_seed(image_seed(pool_seed, c, i)),
                                    device=dev) for c, i in items])


GUIDED_MODES = ("concat", "separate")


def ddim_sample(model, labels, noise, gcfg: dict, steps: int, guidance: float, eta: float = 0.0, amp_dtype: str = "bfloat16",
                guided_mode: str = "concat"):
    """Denoise ``noise`` (B x 3 x H x W) into uint8 images conditioned on ``labels``.

    Guidance w: eps = eps(null) + w * (eps(label) - eps(null)); w = 1 is plain conditional sampling (one pass).
    ``guided_mode`` (w != 1 only): "concat" runs the conditional and null passes as one batch of 2B, "separate" as
    two batches of B (conditional, then null). Same formula; results agree up to bf16 rounding.
    """
    import torch

    dev = require_cuda()
    if guidance != 1.0 and not gcfg["null_class"]:
        raise ValueError("classifier-free guidance needs a generator trained with a null class")
    if guided_mode not in GUIDED_MODES:
        raise ValueError(f"guided_mode must be one of {GUIDED_MODES}")
    null = torch.full_like(labels, model.config.num_class_embeds - 1)
    sch = ddim_scheduler(gcfg)
    sch.set_timesteps(steps, device=dev)
    x = noise.to(dev, torch.float32)
    with torch.no_grad():
        for t in sch.timesteps:
            tt = t.expand(len(x)).to(dev)
            with torch.autocast("cuda", dtype=_amp(amp_dtype)):
                if guidance == 1.0:
                    eps = model(x, tt, class_labels=labels).sample.float()
                elif guided_mode == "separate":
                    cond = model(x, tt, class_labels=labels).sample.float()
                    uncond = model(x, tt, class_labels=null).sample.float()
                    eps = uncond + guidance * (cond - uncond)
                else:
                    out = model(torch.cat([x, x]), torch.cat([tt, tt]), class_labels=torch.cat([labels, null])).sample.float()
                    cond, uncond = out.chunk(2)
                    eps = uncond + guidance * (cond - uncond)
            x = sch.step(eps, t, x, eta=eta).prev_sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def sample_items(model, items, gcfg: dict, steps: int, guidance: float, pool_seed: int, image_size: int,
                 batch_size: int, eta: float = 0.0, amp_dtype: str = "bfloat16", on_batch=None, guided_mode: str = "concat"):
    """Sample the images ``items`` [(class, index)] in batches; ``on_batch(items, uint8 images)`` receives each batch."""
    import torch

    dev = require_cuda()
    outs = []
    for k in range(0, len(items), batch_size):
        chunk = items[k:k + batch_size]
        noise = initial_noise(chunk, pool_seed, (3, image_size, image_size))
        labels = torch.tensor([c for c, _ in chunk], device=dev)
        imgs = ddim_sample(model, labels, noise, gcfg, steps, guidance, eta, amp_dtype, guided_mode)
        if on_batch:
            on_batch(chunk, imgs)
        else:
            outs.append(imgs)
    return torch.cat(outs) if outs else None
