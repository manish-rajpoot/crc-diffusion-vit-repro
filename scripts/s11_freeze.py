"""Gate B freeze list (S11 Part 2a, decision 64): write and verify docs/gateB_checkpoints.csv. Reads no test data.

  python scripts/s11_freeze.py            # build + verify, write the CSV, report
  python scripts/s11_freeze.py --commit   # also commit the CSV (local commit of that file only)

72 rows (36 STARC-9 for TCGA-20K, 36 CRC for the CRC test split); every SHA-256 from the ledger, checked against the
registered checkpoint row and the file on disk. Exit 1 (and no CSV change) on any missing or mismatched file. If the
CSV is already committed it must equal the freshly built list exactly (the freeze cannot change after the commit).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crcdiff import gate_b  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
CSV = ROOT / "docs" / "gateB_checkpoints.csv"
REL = "docs/gateB_checkpoints.csv"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def committed() -> bool:
    """True if the CSV is tracked and identical to HEAD."""
    return git("ls-files", "--error-unmatch", REL).returncode == 0 and git("diff", "--quiet", "HEAD", "--", REL).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true")
    a = ap.parse_args()
    try:
        rows = gate_b.build_rows(LEDGER, ROOT)
    except Exception as e:  # noqa: BLE001
        print(f"FREEZE FAILED (list could not be built): {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
    problems = gate_b.check_rows(rows, LEDGER, ROOT)
    if problems:
        print("FREEZE FAILED; no test read may happen:", *problems, sep="\n  ", flush=True)
        sys.exit(1)
    text = gate_b.to_csv(rows)
    if CSV.exists() and committed():
        if gate_b.read_csv(CSV) != rows:
            print("FREEZE FAILED: the committed docs/gateB_checkpoints.csv differs from the ledger", flush=True)
            sys.exit(1)
        print(f"freeze list already committed and verified: {len(rows)} rows (72 files hash-checked)", flush=True)
        return
    CSV.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {REL}: {len(rows)} rows, all SHA-256 match ledger and disk", flush=True)
    if a.commit:
        r = git("add", REL)
        if r.returncode:
            print(r.stderr, flush=True)
            sys.exit(1)
        msg = ("S11 Part 2a: Gate B freeze list (72 final-step checkpoints, SHA-256 verified against the ledger), "
               "committed before any test read\n")
        r = git("commit", "-q", "-m", msg, "--", REL)
        if r.returncode or not committed():
            print(f"commit failed: {r.stdout}{r.stderr}", flush=True)
            sys.exit(1)
        print(f"committed {git('rev-parse', '--short', 'HEAD').stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
