"""Tiny GPU tests on synthetic tensors (seconds). No real data, no generator training."""
import pytest
import torch

from crcdiff.models import build_unet, build_vit
from crcdiff.train import train_classifier

pytestmark = pytest.mark.gpu
TINY_VIT = {"patch_size": 16, "num_layers": 2, "num_heads": 2, "hidden_dim": 64, "mlp_dim": 128}
TINY_UNET = {"block_out_channels": [32, 64], "layers_per_block": 1, "attention_levels": 1}
TRAIN = {"lr": 1e-4, "weight_decay": 0.05, "amp_dtype": "bfloat16"}


@pytest.fixture(autouse=True)
def _need_gpu():
    assert torch.cuda.is_available(), "GPU tests must run on the local GPU (no CPU fallback, no skip)"


def test_unet_output_depends_on_class_label():
    m = build_unet(TINY_UNET, 9, 32, seed=0).cuda().eval()
    x = torch.randn(4, 3, 32, 32, device="cuda")
    t = torch.full((4,), 500, device="cuda")
    with torch.no_grad():
        a = m(x, t, class_labels=torch.zeros(4, dtype=torch.long, device="cuda")).sample
        a2 = m(x, t, class_labels=torch.zeros(4, dtype=torch.long, device="cuda")).sample
        b = m(x, t, class_labels=torch.full((4,), 5, device="cuda")).sample
    assert torch.equal(a, a2)
    assert (a - b).abs().mean() > 1e-4


@pytest.mark.parametrize("res", [32, 64])
def test_classifier_one_epoch_on_synthetic_images(res):
    g = torch.Generator().manual_seed(0)
    ds = torch.utils.data.TensorDataset(torch.randn(64, 3, res, res, generator=g), torch.randint(0, 9, (64,), generator=g))
    loader = torch.utils.data.DataLoader(ds, batch_size=16)
    m = build_vit(TINY_VIT, 9, res, seed=0)
    out = train_classifier(m, loader, TRAIN, epochs=1)
    assert out["samples_seen"] == 64 and out["steps"] == 4
    assert next(m.parameters()).is_cuda
