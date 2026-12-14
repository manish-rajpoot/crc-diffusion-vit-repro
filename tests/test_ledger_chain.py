"""S3 review F1/F2: resume fields in run rows, and the ledger hash chain (prev_hash + verify_chain)."""
import json

import pytest

from crcdiff import ledger
from crcdiff.ledger import GENESIS, ChainError

COMMIT = "a" * 40
GIT = {"git_commit": COMMIT, "git_dirty": False}
RUN = {"experiment_id": "e1", "status": "Tested", "config_hash": "c1", "seed": 0, "split_hash": None, "counts": {},
       "duration_s": 1.0, "metrics": {}, **GIT, "manifest_hashes": {"starc9": "b" * 64}, "init_fingerprint": "f" * 16,
       "external_reference": False, "test_evaluated": False, "resumed_from_step": None, "commits_touched": [COMMIT]}
CK = {"experiment_id": "e1", "config_hash": "c1", "checkpoint_path": "x.pt", "checkpoint_sha256": "d" * 64, "step": 1, **GIT}


def _legacy(path, n=3):
    """Rows written before the chain existed (no prev_hash), exactly as the old append wrote them."""
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"time": "t", "kind": "checkpoint", **CK, "step": i, "env": {}}, sort_keys=True) + "\n")


@pytest.mark.parametrize("field", ["resumed_from_step", "commits_touched"])
def test_run_rows_require_resume_fields(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        ledger.append(tmp_path / "l.jsonl", {k: v for k, v in RUN.items() if k != field})


@pytest.mark.parametrize("field,bad", [("resumed_from_step", -1), ("resumed_from_step", "13500"), ("resumed_from_step", True),
                                       ("commits_touched", []), ("commits_touched", ["abc"]), ("commits_touched", COMMIT)])
def test_run_rows_reject_malformed_resume_fields(tmp_path, field, bad):
    with pytest.raises(ValueError, match=field):
        ledger.append(tmp_path / "l.jsonl", {**RUN, field: bad})


def test_new_ledger_starts_at_genesis_and_every_row_links_to_the_previous(tmp_path):
    p = tmp_path / "l.jsonl"
    r1 = ledger.append(p, RUN)
    r2 = ledger.append(p, CK, kind="checkpoint")
    r3 = ledger.append(p, {**RUN, "resumed_from_step": 13500, "commits_touched": [COMMIT, "b" * 40]})
    assert r1["prev_hash"] == GENESIS
    assert r2["prev_hash"] == ledger.row_hash(r1) and r3["prev_hash"] == ledger.row_hash(r2)
    out = ledger.verify_chain(p)
    assert out == {"rows": 3, "legacy_rows": 0, "head_hash": ledger.row_hash(r3)} and ledger.head_hash(p) == out["head_hash"]


def test_row_hash_is_canonical_and_matches_the_stored_line(tmp_path):
    p = tmp_path / "l.jsonl"
    row = ledger.append(p, RUN)
    stored = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert ledger.row_hash(stored) == ledger.row_hash(row) == ledger.row_hash(dict(reversed(list(row.items()))))


def test_legacy_rows_are_anchored_and_then_protected(tmp_path):
    p = tmp_path / "l.jsonl"
    _legacy(p)
    with pytest.raises(ChainError):
        ledger.verify_chain(p)  # unanchored legacy rows: the first row has no prev_hash
    with pytest.raises(ValueError, match="anchor_legacy"):
        ledger.append(p, RUN)  # no new rows until the chain is anchored
    ledger.append(p, {"legacy_rows": 3, "legacy_sha256": ledger._legacy_sha256(p.read_text(encoding="utf-8").splitlines()),
                      **GIT}, kind="chain_anchor")
    ledger.append(p, RUN)
    out = ledger.verify_chain(p)
    assert out["rows"] == 5 and out["legacy_rows"] == 3
    rows = ledger.read(p)
    assert rows[3]["kind"] == "chain_anchor" and rows[3]["prev_hash"] == ledger.row_hash(rows[2])
    with pytest.raises(ValueError, match="already"):
        ledger.anchor_legacy(p, tmp_path)


@pytest.mark.parametrize("tamper", ["edit_legacy", "drop_legacy", "edit_chained", "drop_chained", "reorder", "insert",
                                    "second_anchor"])
def test_verify_chain_detects_tampering(tmp_path, tamper):
    p = tmp_path / "l.jsonl"
    _legacy(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    ledger.append(p, {"legacy_rows": 3, "legacy_sha256": ledger._legacy_sha256(lines), **GIT}, kind="chain_anchor")
    for i in range(3):
        ledger.append(p, {**RUN, "seed": i})
    ledger.verify_chain(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    if tamper == "edit_legacy":
        lines[1] = lines[1].replace('"step": 1', '"step": 99')
    elif tamper == "drop_legacy":
        del lines[0]
    elif tamper == "edit_chained":
        lines[5] = lines[5].replace('"seed": 1', '"seed": 7')
    elif tamper == "drop_chained":
        del lines[5]
    elif tamper == "reorder":
        lines[5], lines[6] = lines[6], lines[5]
    elif tamper == "insert":
        lines.insert(5, lines[4])
    elif tamper == "second_anchor":
        lines.append(lines[3])
    p.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    with pytest.raises(ChainError):
        ledger.verify_chain(p)


def test_evaluation_rows_flag_the_external_tool_and_never_the_test_set(tmp_path):
    p = tmp_path / "l.jsonl"
    ev = {"experiment_id": "fid", "status": "Tested", "config_hash": "c1", "manifest_hashes": {"starc9": "b" * 64},
          "metrics": {}, **GIT, "external_evaluation_tool": True, "test_evaluated": False}
    assert ledger.append(p, ev, kind="evaluation")["external_evaluation_tool"] is True
    with pytest.raises(ValueError, match="external_evaluation_tool"):
        ledger.append(p, {k: v for k, v in ev.items() if k != "external_evaluation_tool"}, kind="evaluation")
    with pytest.raises(ValueError, match="sealed test"):
        ledger.append(p, {**ev, "test_evaluated": True}, kind="evaluation")


WORKER = r'''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from crcdiff import ledger
path, go, name, n = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
ledger.environment()
while not go.exists():
    time.sleep(0.005)
for i in range(n):
    ledger.append(path, {"refers_to_experiment_id": name, "refers_to_row": i, "note": "concurrent append",
                         "git_commit": "a" * 40, "git_dirty": False}, kind="annotation")
'''


def test_two_processes_appending_at_once_keep_one_chain(tmp_path):
    """S5 F2: the lock around read-last-row / hash / write keeps the chain linear under concurrency."""
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[1] / "src")
    worker, p, go, n = tmp_path / "worker.py", tmp_path / "l.jsonl", tmp_path / "go", 150
    worker.write_text(WORKER, encoding="utf-8")
    ledger.append(p, RUN)
    procs = [subprocess.Popen([sys.executable, str(worker), src, str(p), str(go), name, str(n)]) for name in ("A", "B")]
    import time
    time.sleep(8)  # both workers imported and waiting at the barrier
    go.write_text("go")
    assert [q.wait(timeout=300) for q in procs] == [0, 0]
    rows = ledger.read(p)
    assert len(rows) == 1 + 2 * n
    assert {r["refers_to_experiment_id"] for r in rows[1:]} == {"A", "B"}
    assert len({r["prev_hash"] for r in rows}) == len(rows)  # no two rows share a predecessor (no fork)
    assert ledger.verify_chain(p)["rows"] == 1 + 2 * n
    names = [r["refers_to_experiment_id"] for r in rows[1:]]
    assert any(a != b for a, b in zip(names, names[1:]))  # the appends really interleaved
