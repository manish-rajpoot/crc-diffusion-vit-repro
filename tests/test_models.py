from pathlib import Path

import pytest

from crcdiff.config import load_config
from crcdiff.device import NoGpuError, require_cuda
from crcdiff.models import PretrainedWeightsError, build_unet, build_vit, init_fingerprint

ROOT = Path(__file__).resolve().parents[1]
TINY_VIT = {"patch_size": 16, "num_layers": 1, "num_heads": 2, "hidden_dim": 32, "mlp_dim": 64, "pretrained": False,
            "external_reference": False}
TINY_UNET = {"block_out_channels": [32, 64], "layers_per_block": 1, "attention_levels": 1, "pretrained": False,
             "external_reference": False}


@pytest.mark.parametrize("key,value", [("pretrained", True), ("weights", "IMAGENET1K_V1"), ("checkpoint", "x.pth"),
                                       ("init_from", "hf://some/model")])
@pytest.mark.parametrize("builder,base", [(build_vit, TINY_VIT), (build_unet, TINY_UNET)])
def test_any_pretrained_setting_is_refused(builder, base, key, value):
    with pytest.raises(PretrainedWeightsError):
        builder({**base, key: value}, 9, 32, seed=0)


def test_external_reference_model_is_not_built_here():
    with pytest.raises(NotImplementedError):
        build_vit({**TINY_VIT, "external_reference": True}, 9, 32, seed=0)


def test_builders_never_touch_weight_loading(monkeypatch):
    import torch

    def boom(*a, **k):
        raise AssertionError("attempted to load weights")

    monkeypatch.setattr(torch, "load", boom)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", boom)
    monkeypatch.setattr(torch.hub, "download_url_to_file", boom)
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", boom)
    build_vit(TINY_VIT, 9, 32, seed=0)
    build_unet(TINY_UNET, 9, 32, seed=0)


def test_init_is_random_seeded_and_fingerprinted():
    a, b, c = (init_fingerprint(build_vit(TINY_VIT, 9, 32, seed=s)) for s in (0, 0, 1))
    assert a == b and a != c


def test_configured_vit_is_vit_b16_shape_and_resolution_is_free():
    cfg = load_config()["model"]["vit"]
    assert (cfg["patch_size"], cfg["num_layers"], cfg["num_heads"], cfg["hidden_dim"], cfg["mlp_dim"]) == (16, 12, 12, 768, 3072)
    for res, n_patches in ((32, 4), (64, 16)):
        m = build_vit(TINY_VIT, 9, res, seed=0)
        assert m.encoder.pos_embedding.shape[1] == n_patches + 1 and m.heads.head.out_features == 9
    with pytest.raises(ValueError, match="divisible"):
        build_vit(TINY_VIT, 9, 100, seed=0)


def test_no_cpu_fallback(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(NoGpuError):
        require_cuda()


@pytest.mark.parametrize("key,value", [("pretrained_cfg", "in21k"), ("weights_path", "w.bin"), ("ckpt", "a.pt"),
                                       ("resume_from", "x"), ("hub_id", "google/vit"), ("model_url", "https://x"),
                                       ("some_new_option", 1)])
@pytest.mark.parametrize("builder,base", [(build_vit, TINY_VIT), (build_unet, TINY_UNET)])
def test_weight_like_and_unknown_config_keys_are_refused(builder, base, key, value):
    """M2: the guard is not limited to four exact key names; unknown keys are refused too."""
    with pytest.raises(PretrainedWeightsError):
        builder({**base, key: value}, 9, 32, seed=0)


# The source scan that used to live here (a regex) is replaced by the AST guard in test_guard.py.
