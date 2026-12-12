"""S12: scripts/make_paper_numbers.py is deterministic (byte-identical re-runs) and fails on a broken ledger chain."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
LEDGER = ROOT / "runs" / "ledger.jsonl"
PRED = ROOT / "runs" / "s11_test_predictions"

needs_data = pytest.mark.skipif(not (LEDGER.exists() and PRED.exists()),
                                reason="needs the local ledger and stored test predictions")


def _run(out):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_paper_numbers.py"), "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file()}


@needs_data
def test_rerun_is_byte_identical_and_carries_ids_and_head(tmp_path):
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
    assert a == b and len(a) == 14
    doc = json.loads((tmp_path / "a" / "paper_numbers.json").read_text(encoding="utf-8"))
    head = doc["ledger"]["head_hash"]
    assert doc["ledger"]["verify_chain"] == "PASS"
    assert doc["verification"]["s11_csv_max_abs_diff"] <= 1e-9
    for name, t in doc["tables"].items():
        assert all(r["experiment_ids"] for r in t["rows"]), name
        first = (tmp_path / "a" / "tables" / f"{name}.csv").read_text(encoding="utf-8").splitlines()
        assert first[0].endswith("ledger_head") and all(line.endswith(head) for line in first[1:]), name


def test_broken_chain_stops_the_script(tmp_path, monkeypatch):
    import make_paper_numbers as m

    rows = [{"kind": "chain_anchor", "legacy_rows": 0, "legacy_sha256": hashlib.sha256(b"").hexdigest(),
             "prev_hash": "0" * 64}, {"kind": "run", "prev_hash": "f" * 64}]
    p = tmp_path / "ledger.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="verify_chain FAILED"):
        m.Ledger(p)


def test_per_class_f1_from_confusion_matrix():
    import make_paper_numbers as m

    cm = [[8, 2, 0], [1, 9, 0], [0, 0, 0]]
    f1 = m.f1_from_cm(cm)
    assert np.allclose(f1, [2 * 8 / (10 + 9), 2 * 9 / (10 + 11), 0.0])
