"""M2: AST guard. These tests fail if a pretrained or external weight path is introduced anywhere in src/ or scripts/."""
from pathlib import Path

import pytest

from ast_guard import EVAL_TOOL_MODULE, LOADER_MODULE, violations

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "src" / "crcdiff").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))

BAD = {
    "timm_pretrained": "import timm\nm = timm.create_model('vit_base_patch16_224', pretrained=True)",
    "pretrained_kw_only": "m = create_model('vit', pretrained=True)",
    "pretrained_variable": "m = create_model('vit', pretrained=flag)",
    "from_pretrained": "from diffusers import UNet2DModel\nm = UNet2DModel.from_pretrained('google/ddpm-cat-256')",
    "hf_hub_download": "from huggingface_hub import hf_hub_download\np = hf_hub_download('a/b', 'model.bin')",
    "hf_hub_download_attr": "import huggingface_hub as h\np = h.hf_hub_download('a/b', 'model.bin')",
    "snapshot_download": "from huggingface_hub import snapshot_download\nsnapshot_download('a/b')",
    "torch_jit_load": "import torch\nm = torch.jit.load('m.pt')",
    "torch_hub_load": "import torch\nm = torch.hub.load('pytorch/vision', 'vit_b_16')",
    "torch_load": "import torch\nsd = torch.load('x.pth')",
    "torch_load_alias": "import torch as th\nsd = th.load('x.pth')",
    "torch_load_from_import": "from torch import load\nsd = load('x.pth')",
    "load_state_dict": "model.load_state_dict(sd)",
    "load_state_dict_from_url": "from torch.hub import load_state_dict_from_url\nsd = load_state_dict_from_url(u)",
    "pickle_load": "import pickle\nobj = pickle.load(open('m.pkl', 'rb'))",
    "pickle_loads": "import pickle as p\nobj = p.loads(b)",
    "safetensors_load": "from safetensors.torch import load_file\nsd = load_file('m.safetensors')",
    "safetensors_attr": "import safetensors.torch\nsd = safetensors.torch.load_file('m.safetensors')",
    "weights_enum": "from torchvision.models import vit_b_16, ViT_B_16_Weights\nm = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)",
    "weights_enum_attr": "import torchvision\nm = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)",
    "weights_string": "m = vit_b_16(weights='IMAGENET1K_V1')",
    "weights_variable": "m = vit_b_16(weights=w)",
    "dynamic_getattr": "import torch\nf = getattr(torch, name)",
    "constant_getattr_load": "import torch\nf = getattr(torch, 'load')",
    "dunder_import": "t = __import__('timm')",
    "import_module": "import importlib\nt = importlib.import_module('timm')",
    "builtin_eval": "eval('torch.load(p)')",
    "numpy_pickle": "import numpy as np\na = np.load('x.npy', allow_pickle=True)",
    "cpu_device": "import torch\nd = torch.device('cpu')",
    "cpu_to": "m = m.to('cpu')",
    "cpu_map_location": "x = f(map_location='cpu')",
    # S3 review F3 (a): network downloads outside acquire.py / remote_zip.py / evaluation_tools.py
    "urlretrieve": "import urllib.request\nurllib.request.urlretrieve(u, 'w.pth')",
    "urlretrieve_from": "from urllib.request import urlretrieve\nurlretrieve(u, 'w.pth')",
    "urlopen_via_urllib": "import urllib\nd = urllib.request.urlopen(u).read()",
    "requests_get": "import requests\nr = requests.get(u)",
    "requests_from": "from requests import get\nr = get(u)",
    "httpx_get": "import httpx\nr = httpx.get(u)",
    # F3 (c): load_state_dict reached through an alias
    "load_state_dict_alias": "f = model.load_state_dict\nf(sd)",
    "load_state_dict_vars": "f = vars(type(model))['load_state_dict']\nf(model, sd)",
    "load_state_dict_unbound": "from torch.nn import Module\nModule.load_state_dict(model, sd)",
    "load_state_dict_imported": "from torch.nn.Module import load_state_dict\nload_state_dict(model, sd)",
    # S4: external evaluation networks only in evaluation_tools.py, which training/model code never imports
    "pytorch_fid": "from pytorch_fid.inception import InceptionV3\nm = InceptionV3([3])",
    "torchmetrics_fid": "from torchmetrics.image.fid import FrechetInceptionDistance",
    "evaluation_tools_import": "from crcdiff import evaluation_tools",
    "evaluation_tools_relative": "from .evaluation_tools import fid",
    "evaluation_tools_module": "import crcdiff.evaluation_tools as et",
}

# F3 (b): any 'cpu' string in model and training code, however it is reached.
BAD_TRAINING = {
    "cpu_conditional": "import torch\ndev = 'cuda' if torch.cuda.is_available() else 'cpu'",
    "cpu_variable": "fallback = 'cpu'\nx = x.to(fallback)",
    "cpu_in_dict": "devices = {'gpu': 'cuda', 'other': 'cpu'}",
    "cpu_index": "d = torch.device('cpu:0')",
    "cpu_upper": "d = 'CPU'",
}
TRAINING_FILES = ["src/crcdiff/train.py", "src/crcdiff/models.py", "src/crcdiff/generator.py", "scripts/s4_train_generator.py"]
LOADER_OK = {"load_state_dict", "load_state_dict_alias", "load_state_dict_vars", "load_state_dict_unbound",
             "load_state_dict_imported"}

GOOD = {
    "weights_none": "from torchvision.models import vit_b_16\nm = vit_b_16(weights=None)",
    "pretrained_false": "m = create_model('vit', pretrained=False)",
    "weights_only_kw": "x = f(weights_only=True)",
    "json_and_yaml": "import json, yaml\na = json.load(f)\nb = yaml.safe_load(t)\nc = json.loads(s)",
    "model_eval_and_cpu_copy": "m.eval()\nb = p.detach().float().cpu().numpy().tobytes()",
    "random_init_builders": "from torchvision.models import VisionTransformer\nfrom diffusers import UNet2DModel\nm = VisionTransformer(image_size=32, patch_size=16, num_layers=1, num_heads=1, hidden_dim=8, mlp_dim=8)",
    "constant_getattr": "n = getattr(obj, 'name', 0)",
    "cuda": "import torch\nd = torch.device('cuda')\nm = m.to('cuda')",
    "cpu_word_in_docstring": '"""No CPU fallback: the cpu is never used."""\nx = 1',
    "cpu_method_on_tensor": "a = t.detach().cpu().numpy()",
}


@pytest.mark.parametrize("name", sorted(BAD_TRAINING))
@pytest.mark.parametrize("filename", TRAINING_FILES)
def test_guard_catches_cpu_fallback_in_training_code(name, filename):
    assert violations(BAD_TRAINING[name], filename), f"guard missed: {name} in {filename}"


def test_network_allowed_only_in_network_modules():
    src = "import urllib.request\nd = urllib.request.urlopen(u).read()"
    for ok in ("src/crcdiff/acquire.py", "src/crcdiff/remote_zip.py", f"src/crcdiff/{EVAL_TOOL_MODULE}"):
        assert violations(src, ok) == []
    for bad in ("src/crcdiff/train.py", "src/crcdiff/generator.py", "scripts/s4_sample.py", "scripts/s1_zip_listing.py"):
        assert violations(src, bad)


def test_external_evaluation_network_only_in_evaluation_tools():
    src = "from pytorch_fid.inception import InceptionV3\nm = InceptionV3([3], resize_input=True)"
    assert violations(src, f"src/crcdiff/{EVAL_TOOL_MODULE}") == []
    for bad in ("src/crcdiff/models.py", "src/crcdiff/train.py", "src/crcdiff/generator.py", "scripts/s4_fid.py"):
        assert violations(src, bad)


def test_evaluation_tools_importable_only_by_the_fid_script():
    src = "from crcdiff.evaluation_tools import fid_against"
    assert violations(src, "scripts/s4_fid.py") == []
    for bad in ("src/crcdiff/train.py", "src/crcdiff/models.py", "src/crcdiff/generator.py", "src/crcdiff/sampling.py",
                "scripts/s4_train_generator.py", "scripts/s4_label_fidelity.py"):
        assert violations(src, bad)


def test_no_project_module_imports_the_evaluation_tool():
    importers = [p for p in SOURCES if p.name != EVAL_TOOL_MODULE and p.parent.name == "crcdiff"
                 and "evaluation_tools" in p.read_text(encoding="utf-8")]
    assert importers == [], f"training/model code mentions evaluation_tools: {importers}"


@pytest.mark.parametrize("name", sorted(BAD))
def test_guard_catches_pretrained_or_external_paths(name):
    assert violations(BAD[name], "anything.py"), f"guard missed: {name}"


@pytest.mark.parametrize("name", sorted(BAD))
def test_guard_catches_them_in_the_loader_module_too(name):
    """checkpoint.py gets exactly two extra permissions; everything else stays forbidden there."""
    if name in ("torch_load", "torch_load_alias", "torch_load_from_import"):
        assert violations(BAD[name], LOADER_MODULE), "torch.load without weights_only=True must be refused"
    elif name in LOADER_OK:
        assert violations(BAD[name], LOADER_MODULE) == []
    else:
        assert violations(BAD[name], LOADER_MODULE), f"guard missed in loader: {name}"


@pytest.mark.parametrize("name", sorted(GOOD))
def test_guard_does_not_flag_harmless_code(name):
    assert violations(GOOD[name], "anything.py") == []


def test_loader_module_may_load_only_with_weights_only():
    ok = "import torch\nsd = torch.load(buf, map_location='cuda', weights_only=True)\nm.load_state_dict(sd)"
    assert violations(ok, f"src/crcdiff/{LOADER_MODULE}") == []
    assert violations(ok, "src/crcdiff/train.py")
    assert violations("import torch\nsd = torch.load(buf, weights_only=False)", LOADER_MODULE)


def test_project_source_is_clean():
    assert len(SOURCES) > 10 and any(p.name == LOADER_MODULE for p in SOURCES)
    found = [v for p in SOURCES for v in violations(p.read_text(encoding="utf-8"), p.relative_to(ROOT).as_posix())]
    assert found == [], "\n".join(found)


def test_guard_fails_when_a_pretrained_path_is_added_to_a_project_file():
    """Take a real project file, append a pretrained call, and require the guard to fire."""
    p = ROOT / "src" / "crcdiff" / "models.py"
    poisoned = p.read_text(encoding="utf-8") + "\n\ndef sneaky():\n    import timm\n    return timm.create_model('vit_base_patch16_224', pretrained=True)\n"
    assert violations(p.read_text(encoding="utf-8"), "models.py") == []
    assert len(violations(poisoned, "models.py")) >= 2
