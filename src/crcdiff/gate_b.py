"""Gate B (decisions 56, 63-68): the frozen checkpoint list and the sealed-test data loaders.

The freeze list has one row per checkpoint to be opened on its sealed test set exactly once:
  * role ``starc9`` (36, the STARC-9 sealed test role): none, classical, lambda 0.5 / 1 / 3 / 5 (18; the S3 classical seed-0 final.pt is
    registered by annotation), the 12 equal-real-exposure controls, the 3 added-data runs and the 3 real64 runs;
  * role ``crc`` (36, CRC test split): scratch, B, C and the external ImageNet reference A at label fractions 10 / 20 /
    100 % and seeds 0-2, at the selected learning rate of the ledger annotation ``rq2_lr_selection``.
Every SHA-256 comes from the ledger (the run's final-step hash) and is checked against the registered checkpoint row
and the file on disk. Nothing here reads test data: the loaders below are only called by
:func:`crcdiff.train.final_test_evaluation` after its ``started`` row.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from . import ledger
from .manifest import sha256_file

FREEZE_COLUMNS = ("experiment_id", "role", "arm", "lambda_or_fraction", "lr", "seed", "checkpoint_path", "final_step",
                  "sha256")
SEEDS = (0, 1, 2)
STARC9_CLASSICAL = {0: "s3_vit_b16_128px_classical_lr0.0001_seed0", 1: "s8_vit_b16_128px_classical_seed1",
                    2: "s8_vit_b16_128px_classical_seed2"}
LAMBDAS = (0.5, 1, 3, 5)
REALEXP = {"realexp480k": 0.5, "realexp360k": 1, "realexp180k": 3, "realexp120k": 5}  # control -> matching lambda
CRC_ARMS = ("scratch", "starc9_real", "starc9_real_synth_lam0.5", "imagenet_reference")
FRACTIONS = (0.1, 0.2, 1.0)
EXPECTED_ROWS = {"starc9": 36, "crc": 36}


def starc9_plan() -> list[tuple[str, str, float]]:
    """(experiment_id, arm, lambda) of the 36 STARC-9 checkpoints in freeze order."""
    out = [(f"s8_vit_b16_128px_none_seed{s}", "none", 0.0) for s in SEEDS]
    out += [(STARC9_CLASSICAL[s], "classical", 0.0) for s in SEEDS]
    out += [(f"s8_vit_b16_128px_lam{lam:g}_seed{s}", f"lambda{lam:g}", float(lam)) for lam in LAMBDAS for s in SEEDS]
    out += [(f"s9_vit_b16_128px_classical_{k}_seed{s}", f"control_{k}", 0.0) for k in REALEXP for s in SEEDS]
    out += [(f"s10_vit_b16_128px_adddata_lam1_seed{s}", "adddata_lam1", 1.0) for s in SEEDS]
    out += [(f"s11_vit_b16_128px_real64_seed{s}", "real64", 0.0) for s in SEEDS]
    return out


def crc_plan(ledger_path) -> list[tuple[str, str, float, float]]:
    """(experiment_id, arm, fraction, lr) of the 36 CRC checkpoints, from the single ``rq2_lr_selection`` annotation."""
    notes = [a for a in ledger.read(ledger_path, kind="annotation") if a.get("s10_rq2_selected_lrs")]
    if len(notes) != 1:
        raise ValueError(f"expected exactly one rq2_lr_selection annotation, found {len(notes)}")
    sel = {(x["arm"], float(x["fraction"])): x for x in notes[0]["s10_rq2_selected_lrs"]}
    out = []
    for arm in CRC_ARMS:
        for f in FRACTIONS:
            x = sel[(arm, f)]
            if len(x["experiment_ids"]) != len(SEEDS):
                raise ValueError(f"{arm} {f}: expected {len(SEEDS)} experiment ids")
            out += [(eid, arm, f, float(x["selected_lr"])) for eid in x["experiment_ids"]]
    return out


def _seed_of(eid: str) -> int:
    m = re.search(r"_seed(\d+)$", eid)
    if not m:
        raise ValueError(f"no seed in experiment id {eid}")
    return int(m.group(1))


def _lr_of(run: dict, eid: str) -> float:
    if run.get("lr") is not None:
        return float(run["lr"])
    m = re.search(r"_lr([0-9.e-]+)_seed", eid)
    if not m:
        raise ValueError(f"{eid}: no learning rate in the run row or the experiment id")
    return float(m.group(1))


def resolve(ledger_path, eid: str) -> tuple[dict, dict, str]:
    """(completed run row, registered checkpoint row of its final-step hash, hash source); raises on any ambiguity."""
    from .checkpoint import completed_final

    info = completed_final(ledger_path, eid)  # exactly one completed run row; final hash from the row or annotation
    ck = [c for c in ledger.read(ledger_path, kind="checkpoint")
          if c["checkpoint_sha256"] == info["final_sha256"] and c["experiment_id"] == eid
          and c["config_hash"] == info["config_hash"]]
    if len(ck) != 1:
        raise ValueError(f"{eid}: final-step hash registered {len(ck)} times under its own experiment / config")
    return info["run"], ck[0], info["source"]


def final_path(eid: str) -> str:
    """Where every final-step checkpoint lives (train.experiment_paths with paths.checkpoints = runs/checkpoints)."""
    return f"runs/checkpoints/{eid}/final.pt"


def _rel(path: str, root) -> str:
    p, r = Path(path), Path(root).resolve()
    try:
        return p.resolve().relative_to(r).as_posix() if p.is_absolute() else p.as_posix()
    except ValueError:
        return p.as_posix()


def _file_of(ledger_path, eid: str, ck: dict, source: str, root) -> str:
    """The final.pt path: the annotation's file for an annotation-registered final step (S3 classical seed 0, a byte
    copy of its best.pt), else the registered checkpoint row's path."""
    if source == "annotation":
        notes = {a["final_checkpoint_path"] for a in ledger.read(ledger_path, kind="annotation")
                 if a["refers_to_experiment_id"] == eid and a.get("final_checkpoint_sha256") == ck["checkpoint_sha256"]}
        if len(notes) != 1:
            raise ValueError(f"{eid}: ambiguous annotation final-step path")
        return _rel(notes.pop(), root)
    return _rel(ck["checkpoint_path"], root)


def build_rows(ledger_path, root) -> list[dict]:
    """The 72 freeze rows (strings, CSV order). Reads the ledger only."""
    rows = []
    for eid, arm, lam in starc9_plan():
        run, ck, src = resolve(ledger_path, eid)
        rows.append({"experiment_id": eid, "role": "starc9", "arm": arm, "lambda_or_fraction": f"{lam:g}",
                     "lr": f"{_lr_of(run, eid):g}", "seed": str(_seed_of(eid)),
                     "checkpoint_path": _file_of(ledger_path, eid, ck, src, root),
                     "final_step": str(ck["step"]), "sha256": ck["checkpoint_sha256"]})
    for eid, arm, f, lr in crc_plan(ledger_path):
        run, ck, src = resolve(ledger_path, eid)
        if float(run["lr"]) != lr or float(run["fraction"]) != f or run["arm"] != arm:
            raise ValueError(f"{eid}: run row does not match the lr selection ({arm} {f} {lr})")
        rows.append({"experiment_id": eid, "role": "crc", "arm": arm, "lambda_or_fraction": f"{f:g}", "lr": f"{lr:g}",
                     "seed": str(_seed_of(eid)), "checkpoint_path": _file_of(ledger_path, eid, ck, src, root),
                     "final_step": str(ck["step"]), "sha256": ck["checkpoint_sha256"]})
    return rows


def check_rows(rows: list[dict], ledger_path, root) -> list[str]:
    """Problems with a freeze list (empty = pass): counts, duplicates, ledger hashes, files on disk, run flags."""
    from .checkpoint import completed_final

    root, problems = Path(root), []
    for role, n in EXPECTED_ROWS.items():
        got = sum(1 for r in rows if r["role"] == role)
        if got != n:
            problems.append(f"role {role}: {got} rows, expected {n}")
    for key in ("experiment_id", "sha256"):
        vals = [r[key] for r in rows]
        if len(set(vals)) != len(vals):
            problems.append(f"duplicate {key} in the freeze list")
    for r in rows:
        eid = r["experiment_id"]
        try:
            info = completed_final(ledger_path, eid)
            if info["final_sha256"] != r["sha256"]:
                problems.append(f"{eid}: list hash {r['sha256'][:12]} != ledger final-step hash {info['final_sha256'][:12]}")
            if info["run"]["test_evaluated"]:
                problems.append(f"{eid}: run row says test_evaluated")
            if r["role"] == "crc" and bool(info["run"]["external_reference"]) != (r["arm"] == "imagenet_reference"):
                problems.append(f"{eid}: external_reference flag does not match the arm")
            if r["role"] == "starc9" and info["run"]["external_reference"]:
                problems.append(f"{eid}: STARC-9 checkpoints are never external references")
            path = root / r["checkpoint_path"]
            if not path.is_file():
                problems.append(f"{eid}: checkpoint file missing ({r['checkpoint_path']})")
            elif sha256_file(path) != r["sha256"]:
                problems.append(f"{eid}: file SHA-256 differs from the ledger ({r['checkpoint_path']})")
            if r["checkpoint_path"] != final_path(eid):
                problems.append(f"{eid}: checkpoint path {r['checkpoint_path']} is not {final_path(eid)}")
        except Exception as e:  # noqa: BLE001 - every problem is reported, none stops the scan
            problems.append(f"{eid}: {type(e).__name__}: {e}")
    return problems


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FREEZE_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def read_csv(path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    return list(csv.DictReader(io.StringIO(text)))


# ---- sealed-test loaders (called only inside final_test_evaluation, after its "started" row) -------------------------

def crc_test_loader(cfg: dict, root, crc_rows: list[dict]):
    """The sealed CRC test split through the SAME loader and resize as the CRC validation split (load_rq2_data)."""
    from .finetune import crc_rows_for_split, load_crc_tiles
    from .data import TEST_ROLE

    def load():
        rows = crc_rows_for_split(crc_rows, TEST_ROLE, final=True)
        rz = cfg["rq2"]["input_resize"]
        x, y = load_crc_tiles(rows, Path(root) / cfg["crc_histo"]["root"], rz["to"], rz["from"], rz["method"])
        return x, y, {"keys": [r["path"] for r in rows], "groups": [r["src_image"] for r in rows]}
    return load


def cached(load):
    """Memoise a loader across evaluations (each evaluation still writes its own started row before using it)."""
    box = {}

    def get():
        if "v" not in box:
            box["v"] = load()
        return box["v"]
    return get
