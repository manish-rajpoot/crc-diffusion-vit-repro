"""S4 Part 2: the external evaluation tool (FID) is flagged, correct, and unreachable from training/model code."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ast_guard import violations

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "src" / "crcdiff" / "evaluation_tools.py"


def _fresh_import(as_module: str):
    sys.modules.pop("crcdiff.evaluation_tools", None)
    try:
        exec("import crcdiff.evaluation_tools", {"__name__": as_module})
    finally:
        sys.modules.pop("crcdiff.evaluation_tools", None)


@pytest.mark.parametrize("importer", ["crcdiff.train", "crcdiff.generator", "crcdiff.models", "crcdiff.sampling"])
def test_training_and_model_code_cannot_import_the_evaluation_tool(importer):
    with pytest.raises(ImportError, match="must not import the external evaluation tool"):
        _fresh_import(importer)


def test_the_fid_script_can_import_it_and_it_is_flagged():
    _fresh_import("__main__")
    from crcdiff import evaluation_tools as et

    assert et.EXTERNAL_EVALUATION_TOOL is True
    head = EVAL.read_text(encoding="utf-8").split('"""')[1]
    assert "EXTERNAL EVALUATION TOOL" in head and "PRETRAINED" in head and "external_evaluation_tool=true" in head


def test_fid_script_flags_every_ledger_row_and_never_reads_the_test_role():
    src = (ROOT / "scripts" / "s4_fid.py").read_text(encoding="utf-8")
    assert '"external_evaluation_tool": True' in src and '"test_evaluated": False' in src
    assert "final=True" not in src and '"test"' not in src.replace('["train", "val", "test"]', "")
    assert violations(src, "scripts/s4_fid.py") == []


def test_only_evaluation_tools_may_load_the_external_network():
    src = EVAL.read_text(encoding="utf-8")
    assert violations(src, "src/crcdiff/evaluation_tools.py") == []
    assert violations(src, "src/crcdiff/train.py")  # the same code anywhere else is refused


@pytest.mark.gpu
def test_frechet_distance_matches_scipy_reference():
    from scipy import linalg

    _fresh_import("__main__")
    from crcdiff import evaluation_tools as et

    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 32))
    b = rng.normal(loc=0.3, scale=1.2, size=(400, 32)) @ rng.normal(size=(32, 32)) * 0.3
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2).real
    want = float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
    got = et.fid_from_features(torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda"))
    assert got["fid"] == pytest.approx(want, rel=1e-6) and (got["n_a"], got["n_b"]) == (500, 400)
    same = et.fid_from_features(torch.tensor(a, device="cuda"), torch.tensor(a, device="cuda"))
    assert abs(same["fid"]) < 1e-6
