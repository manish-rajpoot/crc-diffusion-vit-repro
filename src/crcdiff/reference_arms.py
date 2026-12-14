"""EXTERNAL REFERENCE ONLY (decisions 1 and 47): the ImageNet-pretrained ViT-B/16 arm A of RQ2.

This is the only project module allowed to obtain pretrained weights (public timm weights from the Hugging Face hub).
The AST guard (tests/ast_guard.py) permits ``timm`` / ``huggingface_hub`` and ``pretrained=True`` here and nowhere
else, and allows only ``scripts/s9_imagenet_reference.py`` to import this module. Every ledger row of this arm carries
``external_reference = true``; it is never used for any selection and is run last in the S9 queue.

Position embeddings are interpolated by timm from the 14x14 (224 px) grid to the 8x8 grid of 128 px inputs; the
1000-class head is replaced by a new randomly initialised 4-class head (``num_classes``).
"""
from __future__ import annotations

from pathlib import Path

import huggingface_hub
import timm

from .manifest import sha256_file

ARM = "imagenet_reference"


def weights_file(model) -> Path | None:
    """Local cached file of the pretrained weights timm used (for the SHA-256 in the ledger), or None."""
    pc = model.pretrained_cfg
    repo = pc.get("hf_hub_id")
    if not repo:
        return None
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = huggingface_hub.try_to_load_from_cache(repo, name)
        if isinstance(p, str):
            return Path(p)
    return None


def build_imagenet_reference(rcfg: dict, num_classes: int, image_size: int):
    """(model, init_info) of the external reference. Raises if the public weights cannot be obtained."""
    model = timm.create_model(rcfg["timm_model"], pretrained=True, num_classes=num_classes, img_size=image_size,
                              drop_rate=rcfg["drop_rate"])
    wf = weights_file(model)
    pos = tuple(model.pos_embed.shape)
    want = (1, (image_size // 16) ** 2 + 1, model.embed_dim)
    if pos != want:
        raise ValueError(f"position embeddings {pos} were not interpolated to the {image_size} px grid {want}")
    return model, {"init": ARM, "external_reference": True,
                   "init_checkpoint_sha256": sha256_file(wf) if wf else None,
                   "weights_source": f"timm {timm.__version__}: {rcfg['timm_model']} "
                                     f"(hf hub {model.pretrained_cfg.get('hf_hub_id')})",
                   "pos_embed_shape": list(pos), "drop_rate": rcfg["drop_rate"],
                   "note": "ImageNet-pretrained external reference (decision 47); not a proposed model"}


def build_reference_architecture(rcfg: dict, num_classes: int, image_size: int):
    """The arm-A architecture WITHOUT any weights (pretrained=False), for restoring a ledger-verified project
    checkpoint (Gate B sealed test, S11). The state is put in only through ``checkpoint.restore``."""
    model = timm.create_model(rcfg["timm_model"], pretrained=False, num_classes=num_classes, img_size=image_size,
                              drop_rate=rcfg["drop_rate"])
    want = (1, (image_size // 16) ** 2 + 1, model.embed_dim)
    if tuple(model.pos_embed.shape) != want:
        raise ValueError(f"position embeddings {tuple(model.pos_embed.shape)} do not match the {image_size} px grid")
    return model
