"""Model builders. Proposed models are always randomly initialised.

No code path here loads weights (resume goes through ``checkpoint.py`` only). A pretrained
external reference model (ImageNet ViT) is a separate, flagged thing and is intentionally
not implemented at this stage.
"""
from __future__ import annotations

import hashlib


class PretrainedWeightsError(RuntimeError):
    pass


# Any truthy config key containing one of these words is refused (not just a few exact names).
_FORBIDDEN_WORDS = ("pretrain", "weight", "checkpoint", "ckpt", "init_from", "resume", "state_dict", "hub", "url", "repo")
_ALLOWED = {
    "vit": {"patch_size", "num_layers", "num_heads", "hidden_dim", "mlp_dim", "dropout", "pretrained", "external_reference"},
    "unet": {"block_out_channels", "layers_per_block", "attention_levels", "pretrained", "external_reference"},
}


def assert_random_init(mcfg: dict, kind: str | None = None) -> None:
    """Refuse any model config that could introduce weights; with ``kind``, also refuse unknown keys."""
    for k, v in mcfg.items():
        if v and any(w in str(k).lower() for w in _FORBIDDEN_WORDS):
            raise PretrainedWeightsError(
                f"model config sets '{k}={v}': proposed models must be trained from random init."
            )
    if kind is not None:
        unknown = sorted(set(mcfg) - _ALLOWED[kind])
        if unknown:
            raise PretrainedWeightsError(f"unknown {kind} config keys {unknown}: only {sorted(_ALLOWED[kind])} are accepted")
    if mcfg.get("external_reference"):
        raise NotImplementedError(
            "external_reference models (pretrained, reported as reference only) are not built by this code path."
        )


def init_fingerprint(model) -> str:
    """Short hash of the initial parameters; logged so the random init is traceable."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def build_vit(mcfg: dict, num_classes: int, image_size: int, seed: int):
    import torch
    from torchvision.models import VisionTransformer

    assert_random_init(mcfg, "vit")
    if image_size % mcfg["patch_size"]:
        raise ValueError(f"image_size {image_size} not divisible by patch_size {mcfg['patch_size']}")
    torch.manual_seed(seed)
    return VisionTransformer(
        image_size=image_size,
        patch_size=mcfg["patch_size"],
        num_layers=mcfg["num_layers"],
        num_heads=mcfg["num_heads"],
        hidden_dim=mcfg["hidden_dim"],
        mlp_dim=mcfg["mlp_dim"],
        dropout=mcfg.get("dropout", 0.0),
        num_classes=num_classes,
    )


def build_unet(ucfg: dict, num_classes: int, image_size: int, seed: int, null_class: bool = False):
    """Class-conditional pixel-space UNet (diffusers UNet2DModel), random init.

    With ``null_class`` the class embedding gets one extra row (index ``num_classes``): the "no label"
    condition used for classifier-free guidance.
    """
    import torch
    from diffusers import UNet2DModel

    assert_random_init(ucfg, "unet")
    chans = tuple(ucfg["block_out_channels"])
    n, n_attn = len(chans), ucfg.get("attention_levels", 1)
    down = tuple("AttnDownBlock2D" if i >= n - n_attn else "DownBlock2D" for i in range(n))
    up = tuple("AttnUpBlock2D" if i < n_attn else "UpBlock2D" for i in range(n))
    torch.manual_seed(seed)
    return UNet2DModel(
        sample_size=image_size,
        in_channels=3,
        out_channels=3,
        layers_per_block=ucfg["layers_per_block"],
        block_out_channels=chans,
        down_block_types=down,
        up_block_types=up,
        num_class_embeds=num_classes + (1 if null_class else 0),
    )
