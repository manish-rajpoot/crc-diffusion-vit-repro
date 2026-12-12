"""One-command reproduction of every table and figure in the paper (CPU only, no GPU, no datasets).

    python reproduce.py                      # creates .venv-repro, installs pinned packages, runs everything
    python reproduce.py --data PATH.zip      # use a data bundle you downloaded yourself
    python reproduce.py --no-venv            # use the current interpreter (packages already installed)

Steps: (1) environment from requirements-repro.txt; (2) data bundle: SHA-256 checked, extracted into runs/, every
file checked against data/DATA_MANIFEST.sha256 and every prediction file against its hash in the ledger;
(3) ledger hash chain verified; (4) tables and figures regenerated into repro_output/ (the committed results/ are not
touched); (5) every output compared with results/MANIFEST.sha256; (6) determinism test (tests/test_s12_numbers.py).
Exit code 0 only if every strict check passes.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv-repro"
REQ = ROOT / "requirements-repro.txt"
OUT = ROOT / "repro_output"
BUNDLE = json.loads((ROOT / "data" / "bundle.json").read_text(encoding="utf-8"))
DATA_MANIFEST = ROOT / "data" / "DATA_MANIFEST.sha256"
MANIFEST = ROOT / "results" / "MANIFEST.sha256"
TESTED_PY = (3, 12)


def say(msg=""):
    print(msg, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest(p):
    out = {}
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.lstrip("*")] = h
    return out


def run(cmd, **kw):
    say("  $ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, **kw)
    if r.returncode:
        sys.exit(f"FAILED (exit {r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r


# ------------------------------------------------------------------------------------------------ step 1: environment
def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_env():
    if sys.version_info[:2] != TESTED_PY:
        say(f"WARNING: tested with Python {TESTED_PY[0]}.{TESTED_PY[1]}; this is {sys.version.split()[0]}. "
            "The pinned wheels may not exist for this version.")
    py = venv_python()
    stamp = VENV / "requirements.sha256"
    if py.exists() and stamp.exists() and stamp.read_text().strip() == sha(REQ):
        say(f"[1/6] environment: {VENV.name} is up to date")
        return py
    say(f"[1/6] environment: creating {VENV.name} and installing {REQ.name}")
    if VENV.exists():
        shutil.rmtree(VENV)
    run([sys.executable, "-m", "venv", VENV])
    run([py, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", REQ])
    stamp.write_text(sha(REQ) + "\n")
    return py


# ------------------------------------------------------------------------------------------------ step 2: data
def data_present(want):
    return all((ROOT / f).is_file() and sha(ROOT / f) == h for f, h in want.items())


def get_data(arg):
    want = read_manifest(DATA_MANIFEST)
    if data_present(want):
        say(f"[2/6] data: all {len(want)} files already in runs/ and match data/DATA_MANIFEST.sha256")
        return want
    zp = Path(arg) if arg else ROOT / "data" / BUNDLE["file"]
    rel = BUNDLE.get("github_release") or {}
    gh_cmd = (f"gh release download {rel.get('tag')} -R {rel.get('repo')} -p \"{BUNDLE['file']}\" -D data"
              if rel else None)
    if not zp.is_file() and not arg and rel and shutil.which("gh"):
        say(f"[2/6] downloading {BUNDLE['file']} from the restricted GitHub release {rel['repo']}@{rel['tag']}")
        r = subprocess.run(["gh", "release", "download", rel["tag"], "-R", rel["repo"], "-p", BUNDLE["file"],
                            "-D", str(ROOT / "data"), "--clobber"], cwd=ROOT)
        if r.returncode:
            say("      download failed (not signed in to the GitHub CLI, or no access to the data repository)")
    if not zp.is_file():
        if not BUNDLE.get("url"):
            sys.exit(f"[2/6] data bundle not found: {zp}\n"
                     f"Obtain {BUNDLE['file']} (SHA-256 {BUNDLE['sha256']}); it is available to editors and "
                     f"reviewers on request (see the paper's data availability statement)."
                     + (f" With access to the data repository: {gh_cmd}" if gh_cmd else "")
                     + "\nPut it in data/ and run again, or pass --data PATH.")
        say(f"[2/6] downloading {BUNDLE['url']}")
        urllib.request.urlretrieve(BUNDLE["url"], zp)
    say(f"[2/6] data: checking {zp.name}")
    if sha(zp) != BUNDLE["sha256"]:
        sys.exit(f"data bundle SHA-256 mismatch: {zp} (expected {BUNDLE['sha256']})")
    with zipfile.ZipFile(zp) as z:
        names = set(z.namelist())
        if names != set(want):
            sys.exit("data bundle contents differ from data/DATA_MANIFEST.sha256")
        for n in sorted(names):
            dest = (ROOT / n).resolve()
            if ROOT not in dest.parents:
                sys.exit(f"unsafe path in bundle: {n}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(n))
    bad = [f for f, h in want.items() if sha(ROOT / f) != h]
    if bad:
        sys.exit(f"{len(bad)} extracted files fail their SHA-256: {bad[:3]}")
    say(f"      {len(want)} files extracted to runs/, all match data/DATA_MANIFEST.sha256")
    return want


# ------------------------------------------------------------------------------------------------ steps 3-6 (inside the env)
def inner(args):
    results = []  # (check, verdict, detail); verdict in PASS / FAIL / INFO

    def add(check, ok, detail="", strict=True):
        results.append((check, "PASS" if ok else ("FAIL" if strict else "INFO"), detail))

    want = get_data(args.data)

    # independent check: every prediction file against the ledger's own hash
    rows = [json.loads(l) for l in (ROOT / "runs" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if l]
    pred = {r["predictions_path"]: r["predictions_sha256"] for r in rows if r.get("predictions_sha256")}
    ok = sum((ROOT / p).is_file() and sha(ROOT / p) == h for p, h in pred.items())
    add("prediction files match ledger hashes", ok == len(pred) == 72, f"{ok}/{len(pred)}")

    say("[3/6] ledger: verify_chain")
    sys.path.insert(0, str(ROOT / "src"))
    from crcdiff import ledger
    chain = ledger.verify_chain(ROOT / "runs" / "ledger.jsonl")
    head_file = (ROOT / "results" / "LEDGER_HEAD.txt").read_text(encoding="utf-8").split()
    add("ledger hash chain (verify_chain)", chain["head_hash"] in head_file,
        f"{chain['rows']} rows, head {chain['head_hash'][:12]}...")

    man = read_manifest(MANIFEST)
    for f in ("runs/ledger.jsonl", "results/LEDGER_HEAD.txt"):
        add(f"input {f} matches MANIFEST", sha(ROOT / f) == man[f])

    say("[4/6] regenerating tables and figures into repro_output/ (results/ is not modified)")
    if OUT.exists():
        shutil.rmtree(OUT)
    py = sys.executable
    run([py, "scripts/make_paper_numbers.py", "--out", OUT / "results"])
    run([py, "scripts/make_figures.py", "--numbers", OUT / "results" / "paper_numbers.json",
         "--out", OUT / "results" / "figures"])

    say("[5/6] comparing outputs with results/MANIFEST.sha256")
    import numpy as np
    from PIL import Image
    n_fig_same = n_fig = 0
    for name, h in sorted(man.items()):
        if not name.startswith("results/"):
            continue
        new = OUT / name
        if not new.exists():
            committed = ROOT / name
            if committed.exists():
                add(f"{name} (not regenerated; committed copy)", sha(committed) == h,
                    "needs torch to regenerate" if "t8_" in name else "static file", strict=True)
            continue
        committed = ROOT / name
        if committed.exists() and sha(committed) != h:
            add(f"{name} (committed copy)", False, "committed file differs from MANIFEST.sha256")
        same = sha(new) == h
        if name.endswith("figure_inputs.json"):
            same_content = json.loads(new.read_text(encoding="utf-8")) == \
                json.loads((ROOT / name).read_text(encoding="utf-8"))
            add(f"{name} (content)", same_content and sha(ROOT / name) == h,
                "identical bytes" if same else "same content; line endings follow the OS")
        elif name.endswith((".png", ".pdf")):
            n_fig += 1
            n_fig_same += same
            if same:
                add(name, True, "byte-identical")
            elif name.endswith(".png") and (ROOT / name).exists():
                a = np.asarray(Image.open(new).convert("RGB"), dtype=np.int16)
                b = np.asarray(Image.open(ROOT / name).convert("RGB"), dtype=np.int16)
                if a.shape != b.shape:
                    add(name, False, f"size {a.shape} vs {b.shape}")
                else:
                    d = np.abs(a - b)
                    add(name, False, f"rendering differs: {100 * (d.sum(2) > 0).mean():.2f}% pixels, "
                        f"mean abs diff {d.mean():.3f}/255", strict=False)
            else:
                add(name, False, "rendering differs (PDF)", strict=False)
        else:
            add(name, same, "byte-identical" if same else "DIFFERENT")

    say("[6/6] determinism test: tests/test_s12_numbers.py")
    r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_s12_numbers.py"],
                       cwd=ROOT, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    add("tests/test_s12_numbers.py", r.returncode == 0, last)

    width = max(len(c) for c, _, _ in results)
    lines = [f"{v:<5} {c:<{width}}  {d}" for c, v, d in results]
    fails = sum(v == "FAIL" for _, v, _ in results)
    info = sum(v == "INFO" for _, v, _ in results)
    lines += ["", f"Figures byte-identical: {n_fig_same}/{n_fig}. "
                  "INFO = figure rendered with small pixel differences (fonts/anti-aliasing differ across platforms); "
                  "the plotted numbers come from paper_numbers.json, which is checked byte-for-byte.",
              f"RESULT: {'REPRODUCED' if not fails else 'NOT REPRODUCED'} "
              f"({len(results) - fails - info} pass, {fails} fail, {info} info)"]
    report = "\n".join(lines)
    (OUT / "report.txt").write_text(report + "\n", encoding="utf-8")
    say("\n" + report + f"\n\nReport: {OUT / 'report.txt'}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="path to the downloaded data bundle zip")
    ap.add_argument("--no-venv", action="store_true", help="use the current interpreter")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inner or a.no_venv:
        if a.no_venv:
            say("[1/6] environment: current interpreter (--no-venv)")
        sys.exit(inner(a))
    py = ensure_env()
    cmd = [py, Path(__file__).resolve(), "--inner"] + (["--data", a.data] if a.data else [])
    sys.exit(subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
