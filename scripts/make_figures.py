"""Paper figures F1-F8 (S12 Part 2). CPU only; no generation, no training, no test-set access.

  python scripts/make_figures.py [--numbers results/paper_numbers.json] [--out results/figures]

Every plotted number is read from results/paper_numbers.json (written by scripts/make_paper_numbers.py from the
ledger); the script stops if that file's ledger head differs from the current ledger head or verify_chain fails.
Images in F1 are files that already exist: the S6 sweep grid at the pool's sampler settings (DDIM 25, guidance 3)
and the first tiles of each class of the stored synthetic pool (shard SHA-256 checked against the pool manifest, whose
SHA-256 is checked against the ledger). Only synthetic images are shown (no dataset tiles).
Output: <out>/F*.pdf (vector) and <out>/F*.png (300 dpi), and <out>/figure_inputs.json (SHA-256 of image inputs).
Colours: Okabe-Ito (colour-blind safe); every series also differs by marker shape / fill so figures read in
grayscale. Colour encodes the arm only, never significance.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from crcdiff import ledger  # noqa: E402

LEDGER = ROOT / "runs" / "ledger.jsonl"
SWEEP_EVAL = "s6_sweep_s5_ddpm_128px_e100_seed0_ddim25_w3.00"
POOL_EVAL = "s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0_eval_rounds01-10"
POOL_MANIFEST = "runs/s7_pool/s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0/manifest.json"
POOL_PER_CLASS = 6
POOL_ROUND = 10  # round 1 reuses the S6 sweep image seeds, so its first tiles equal panel (a)

# Okabe-Ito
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILION, PURPLE, GREY = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999")
STYLE = {  # arm -> (colour, marker, label)
    "none": (GREY, "v", "no augmentation"),
    "classical": (BLACK, "o", "classical (baseline)"),
    "real64": (GREEN, "s", "real64 (compute-matched)"),
    "adddata_lam1": (ORANGE, "D", "added data (32 real + 32 synth.)"),
    "lambda0.5": (BLUE, "^", "mixing λ=0.5"), "lambda1": (BLUE, "^", "mixing λ=1"),
    "lambda3": (BLUE, "^", "mixing λ=3"), "lambda5": (BLUE, "^", "mixing λ=5"),
    "control_realexp480k": (SKY, "^", "equal real exposure 480k"),
    "control_realexp360k": (SKY, "^", "equal real exposure 360k"),
    "control_realexp180k": (SKY, "^", "equal real exposure 180k"),
    "control_realexp120k": (SKY, "^", "equal real exposure 120k"),
}
CRC_STYLE = {"scratch": (GREY, "o", "scratch"), "B": (BLUE, "s", "B: STARC-9 real"),
             "C": (ORANGE, "D", "C: STARC-9 real + synthetic"),
             "A (ImageNet, external)": (BLACK, "o", "A: ImageNet (external reference)")}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "crcdiff",
    "savefig.dpi": 300, "figure.dpi": 100,
})


def fail(msg):
    raise SystemExit(f"make_figures: {msg}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                                "Creator": None})
    fig.savefig(out / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)


def rows(N, table):
    return N["tables"][table]["rows"]


def seeds(r, prefix):
    return [r[f"{prefix}{s}"] for s in (0, 1, 2)]


# ------------------------------------------------------------------------------------------------ F1
def f1(N, out, inputs):
    L = ledger.read(LEDGER, kind="evaluation")
    sw = [r for r in L if r.get("experiment_id") == SWEEP_EVAL]
    if len(sw) != 1:
        fail("sweep evaluation row missing")
    grid_path = ROOT / sw[0]["grid_png"]
    man_path = ROOT / POOL_MANIFEST
    runs = ledger.read(LEDGER, kind="run")
    man_sha = sha(man_path)
    if man_sha not in {r.get("pool_manifest_sha256") for r in runs}:
        fail("pool manifest SHA-256 is not the one recorded in the ledger")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    classes = man["settings"]["classes"]
    tiles = []
    for c, name in enumerate(classes):
        sh = [s for s in man["shards"] if s["round"] == POOL_ROUND and s["class"] == c]
        if len(sh) != 1 or sha(ROOT / sh[0]["path"]) != sh[0]["sha256"]:
            fail(f"pool shard {name}: missing or hash mismatch")
        arr = np.load(ROOT / sh[0]["path"], mmap_mode="r", allow_pickle=False)[:POOL_PER_CLASS]
        tiles.append(np.concatenate([np.transpose(t, (1, 2, 0)) for t in arr], 1))
        inputs[sh[0]["path"]] = sh[0]["sha256"]
    inputs[grid_path.relative_to(ROOT).as_posix()] = sha(grid_path)
    inputs[POOL_MANIFEST] = man_sha
    grid = np.asarray(Image.open(grid_path).convert("RGB"))
    pool = np.concatenate(tiles, 0)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [8, 6]})
    for a, img, title, n in ((ax[0], grid, "(a) Generator samples, S6 sweep (8 per class)", 8),
                             (ax[1], pool, f"(b) Synthetic pool, round {POOL_ROUND}, first {POOL_PER_CLASS}/class", POOL_PER_CLASS)):
        a.imshow(img, interpolation="nearest")
        a.set_title(title, loc="left")
        a.set_yticks([(i + 0.5) * img.shape[0] / 9 for i in range(9)], classes)
        a.set_xticks([])
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(0.01, 0.01, "Conditional DDPM (128 px, EMA, 100 epochs), DDIM 25 steps, guidance 3. "
             "Each tile is 128 x 128 px.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "F1_generator_samples")


# ------------------------------------------------------------------------------------------------ F2
def f2(N, out):
    t = rows(N, "t1_generator_pool_quality")
    lf = [r for r in t if r["section"] == "label_fidelity" and r["quantity"] == "per_class_accuracy"]
    overall = [r for r in t if r["quantity"] == "accuracy_overall"][0]
    fid = {r["quantity"]: r for r in t if r["section"] == "fid"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    y = np.arange(len(lf))[::-1]
    a.barh(y, [100 * r["value"] for r in lf], height=0.6, color=BLUE, edgecolor="white", linewidth=1)
    for yy, r in zip(y, lf):
        a.text(100 * r["value"] + 1, yy, f"{100 * r['value']:.1f}", va="center", fontsize=7)
    a.axvline(100 * overall["value"], color=BLACK, ls="--", lw=0.8)
    a.text(100 * overall["value"] + 1, len(lf) - 0.35, f"overall {100 * overall['value']:.1f}%", fontsize=7)
    a.set_yticks(y, [r["class"] for r in lf])
    a.set_xlim(0, 105)
    a.set_xlabel("Label fidelity (% of synthetic tiles classified as\nthe requested class by the real-trained ViT)")
    a.set_title(f"(a) Label fidelity per class (n = {overall['n_synthetic']:,})", loc="left")
    a.grid(axis="y", visible=False)
    b = ax[1]
    items = [("synthetic_vs_real_train", "synthetic (90k) vs real train", ORANGE, None),
             ("synthetic_subsample_18000_vs_real_train", "synthetic (18k) vs real train", ORANGE, "///"),
             ("synthetic_vs_real_stanford_small", "synthetic (90k) vs Stanford-small", ORANGE, None),
             ("synthetic_subsample_18000_vs_real_stanford_small", "synthetic (18k) vs Stanford-small", ORANGE, "///"),
             ("reference_real_train_vs_real_stanford_small", "real train vs Stanford-small (reference)", GREY, None)]
    y = np.arange(len(items))[::-1]
    for yy, (k, lab, col, hatch) in zip(y, items):
        v = fid[k]["value"]
        b.barh(yy, v, height=0.6, color="white" if hatch else col, edgecolor=col, hatch=hatch, linewidth=1)
        b.text(v + 0.8, yy, f"{v:.1f}", va="center", fontsize=7)
    b.set_yticks(y, [x[1] for x in items])
    b.set_xlim(0, 55)
    b.set_xlabel("FID (Inception pool3, 2048-d; lower = closer)")
    b.set_title("(b) FID of the synthetic pool", loc="left")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "F2_label_fidelity_fid")


# ------------------------------------------------------------------------------------------------ F3
F3_ORDER = [["none"], ["classical"], ["real64", "adddata_lam1"], ["lambda0.5", "control_realexp480k"],
            ["lambda1", "control_realexp360k"], ["lambda3", "control_realexp180k"], ["lambda5", "control_realexp120k"]]
SHORT = {"none": "none", "classical": "classical", "real64": "real64", "adddata_lam1": "added\ndata",
         "lambda0.5": "λ 0.5", "control_realexp480k": "ctrl\n480k", "lambda1": "λ 1", "control_realexp360k": "ctrl\n360k",
         "lambda3": "λ 3", "control_realexp180k": "ctrl\n180k", "lambda5": "λ 5", "control_realexp120k": "ctrl\n120k"}


def f3(N, out):
    test = {r["arm"]: r for r in rows(N, "t3_rq1_test_tcga20k")}
    val = {r["arm"]: r for r in rows(N, "t2_rq1_validation")}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x, ticks, labels, gx = 0.0, [], [], []
    rng = [-0.1, 0.0, 0.1]
    for grp in F3_ORDER:
        start = x
        for arm in grp:
            col, mk, _ = STYLE[arm]
            t, v = test[arm], val[arm]
            ax.plot([x, x], [t["macro_f1_ci95_lo"], t["macro_f1_ci95_hi"]], color=col, lw=1.2, solid_capstyle="butt")
            ax.scatter([x + d for d in rng], seeds(t, "macro_f1_seed"), s=9, color=col, marker=mk, alpha=0.55, lw=0)
            ax.scatter([x], [t["macro_f1_mean"]], s=34, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
            xv = x + 0.32
            ax.scatter([xv + d for d in rng], seeds(v, "macro_f1_seed"), s=9, facecolor="none", edgecolor=col,
                       marker=mk, lw=0.6)
            ax.scatter([xv], [v["macro_f1_mean"]], s=34, facecolor="white", edgecolor=col, marker=mk, lw=1.0, zorder=3)
            ticks.append(x + 0.16)
            labels.append(SHORT[arm])
            x += 1.0
        gx.append((start - 0.4, x - 0.4))
        x += 0.45
    for i, (a, b) in enumerate(gx):
        if i % 2 == 1:
            ax.axvspan(a, b, color="#F2F2F2", zorder=0, lw=0)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.6, x - 0.6)
    ax.set_ylabel("Macro-F1 (fraction, final-step checkpoint)")
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLACK, marker="o", ls="-", lw=1.2, ms=5, label="TCGA-20K sealed test: mean, 95% CI"),
         Line2D([], [], color=BLACK, marker="o", ls="", ms=5, mfc="white", label="Stanford-small validation: mean"),
         Line2D([], [], color=BLACK, marker="o", ls="", ms=3, alpha=0.55, label="individual seeds (n = 3)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.suptitle("RQ1 macro-F1 by arm. Shaded groups pair an arm with its matching control\n"
                 "(real64 = compute-matched control for added data; ctrl = equal-real-exposure control for each λ)", x=0.01, ha="left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "F3_rq1_macro_f1_by_arm")


# ------------------------------------------------------------------------------------------------ F4
F4_CONTRASTS = [("adddata_lam1 - real64", "added data − real64\n(primary, rule 65a)", ORANGE, "D"),
                ("adddata_lam1 - classical", "added data − classical", ORANGE, "D"),
                ("real64 - classical", "real64 − classical", GREEN, "s"),
                ("lambda0.5 - classical", "λ 0.5 − classical", BLUE, "^")]


def f4(N, out):
    con = {r["contrast"]: r for r in rows(N, "t3b_rq1_test_contrasts")}
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    y = np.arange(len(F4_CONTRASTS))[::-1]
    for yy, (k, lab, col, mk) in zip(y, F4_CONTRASTS):
        c = con[k]
        ax.plot([c["ci95_lo_points"], c["ci95_hi_points"]], [yy, yy], color=col, lw=1.4)
        for s, d in zip(seeds(c, "points_seed"), (-0.18, 0.0, 0.18)):
            ax.scatter([s], [yy + d], s=12, color=col, marker=mk, alpha=0.6, lw=0)
        ax.scatter([c["mean_points"]], [yy], s=40, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
        ax.text(c["ci95_hi_points"] + 0.12, yy, f"{c['mean_points']:+.2f}", va="center", fontsize=7)
    ax.axvline(0, color=BLACK, lw=0.8)
    ax.axvline(1.0, color=GREY, lw=0.8, ls=":")
    ax.text(1.0, len(y) - 0.45, "pre-registered\n1.0-point margin", fontsize=6.5, color="#555555", ha="center",
            va="bottom")
    ax.set_yticks(y, [x[1] for x in F4_CONTRASTS])
    ax.set_ylim(-0.6, len(y) - 0.1)
    ax.set_xlabel("Paired difference in TCGA-20K macro-F1 (points)")
    ax.grid(axis="y", visible=False)
    ax.set_title("RQ1 paired differences: seeds (small), mean (large), 95% tile-level CI", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "F4_rq1_paired_differences")


# ------------------------------------------------------------------------------------------------ F5
def f5(N, out):
    t = rows(N, "t4b_rq2_test_crc")
    fracs = ["0.1", "0.2", "1"]
    arms = list(CRC_STYLE)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    off = dict(zip(arms, (-0.27, -0.09, 0.09, 0.30)))
    for arm in arms:
        col, mk, lab = CRC_STYLE[arm]
        ext = arm.startswith("A")
        for i, f in enumerate(fracs):
            r = [x for x in t if x["arm"] == arm and x["fraction"] == f][0]
            xx = i + off[arm]
            ax.plot([xx, xx], [r["macro_f1_ci95_lo"], r["macro_f1_ci95_hi"]], color=col, lw=1.2,
                    ls=(0, (2, 1)) if ext else "-")
            ax.scatter([xx - 0.03, xx, xx + 0.03], seeds(r, "macro_f1_seed"), s=8, marker=mk, alpha=0.6, lw=0.6,
                       facecolor="none" if ext else col, edgecolor=col)
            ax.scatter([xx], [r["macro_f1_mean"]], s=36, marker=mk, zorder=3, lw=1.0,
                       facecolor="white" if ext else col, edgecolor=col, label=lab if i == 0 else None)
    ax.axvline(1.5 + 0.5, color="white", lw=0)
    ax.set_xticks(range(3), ["10%", "20%", "100%"])
    ax.set_xlabel("Fraction of CRC training labels used for fine-tuning")
    ax.set_ylabel("CRC test macro-F1 (fraction)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.set_ylim(0.40, 0.80)
    ax.set_title("RQ2: CRC test macro-F1; ImageNet (open marker, dashed CI) is an external reference only",
                 loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "F5_rq2_crc_by_fraction")


# ------------------------------------------------------------------------------------------------ F6
F6_CONTRASTS = [("adddata_lam1 - real64", ORANGE, "D"), ("real64 - classical", GREEN, "s"),
                ("adddata_lam1 - classical", ORANGE, "D"), ("lambda0.5 - classical", BLUE, "^")]


def f6(N, out):
    t = rows(N, "t5b_per_class_f1_diff_tcga20k")
    classes = list(dict.fromkeys(r["class"] for r in t))
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True, sharex=True)
    y = np.arange(len(classes))[::-1]
    for a, (k, col, mk) in zip(axs, F6_CONTRASTS):
        rr = {r["class"]: r for r in t if r["contrast"] == k}
        for yy, c in zip(y, classes):
            r = rr[c]
            v = seeds(r, "points_seed")
            a.plot([min(v), max(v)], [yy, yy], color=col, lw=0.8, alpha=0.7)
            a.scatter(v, [yy] * 3, s=8, color=col, marker=mk, alpha=0.55, lw=0)
            a.scatter([r["mean_points"]], [yy], s=28, color=col, marker=mk, edgecolor="white", lw=0.5, zorder=3)
        a.axvline(0, color=BLACK, lw=0.7)
        a.set_title(k.replace("adddata_lam1", "added data").replace("lambda0.5", "λ 0.5").replace(" - ", " − "),
                    fontsize=7.5)
        a.grid(axis="y", visible=False)
    axs[0].set_yticks(y, classes)
    fig.supxlabel("Per-class F1 difference on TCGA-20K (points; mean and per-seed range, n = 3 seeds)", fontsize=8)
    fig.suptitle("Per-class F1 differences (post hoc analysis)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, out, "F6_per_class_f1_differences")


# ------------------------------------------------------------------------------------------------ F7
ROB_ARMS = ["classical", "lambda0.5", "adddata_lam1", "real64"]
PERT = {"colour_jitter": "colour jitter ±20%", "hed": "HED stain", "rotate_15": "rotation ±15°",
        "jpeg_50_80": "JPEG q 50-80", "blur_s1": "blur σ=1", "noise_0.1": "noise σ=0.1", "blur_s2": "blur σ=2"}


def f7(N, out):
    t = rows(N, "t6_robustness_exploratory")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [3, 1]}, sharey=True)
    perts = list(PERT)
    y = np.arange(len(perts))[::-1]
    off = dict(zip(ROB_ARMS, (0.24, 0.08, -0.08, -0.24)))
    for arm in ROB_ARMS:
        col, mk, lab = STYLE[arm]
        for yy, p in zip(y, perts):
            r = [x for x in t if x["arm"] == arm and x["perturbation"] == p][0]
            a = axs[1] if p == "blur_s2" else axs[0]
            a.plot([r["macro_f1_drop_ci95_lo"], r["macro_f1_drop_ci95_hi"]], [yy + off[arm]] * 2, color=col, lw=1.0)
            a.scatter([r["macro_f1_drop_points_mean"]], [yy + off[arm]], s=18, color=col, marker=mk, zorder=3,
                      lw=0, label=lab if p == "colour_jitter" else None)
    axs[0].set_yticks(y, [PERT[p] for p in perts])
    lo = min(x["macro_f1_drop_ci95_lo"] for x in t if x["perturbation"] != "blur_s2")
    axs[0].set_xlim(min(0.0, lo) - 0.3, None)
    axs[0].axvline(0, color=BLACK, lw=0.7)
    axs[1].set_xlim(19, 27)
    for a in axs:
        a.grid(axis="y", visible=False)
    fig.supxlabel("Macro-F1 drop vs clean validation tiles (points; mean over 3 seeds, 95% tile-level CI)", fontsize=8)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, frameon=False)
    axs[1].set_xlabel("(blur σ=2, separate scale)", fontsize=7)
    fig.suptitle("Robustness on Stanford-small validation tiles (EXPLORATORY; not used for claims)", x=0.01,
                 ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, out, "F7_robustness_exploratory")


# ------------------------------------------------------------------------------------------------ F8
def f8(N, out):
    t = rows(N, "t5c_confusion_tcga20k_seedsum")
    classes = [r["true_class"] for r in t if r["arm"] == "classical"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for a, arm, title in ((axs[0], "classical", "(a) classical baseline"), (axs[1], "adddata_lam1", "(b) added data")):
        cm = np.array([[r[c] for c in classes] for r in t if r["arm"] == arm], dtype=float)
        pct = 100 * cm / cm.sum(1, keepdims=True)
        im = a.imshow(pct, cmap="Greys", vmin=0, vmax=100)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if pct[i, j] >= 0.5:
                    a.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=6,
                           color="white" if pct[i, j] > 55 else "black")
        a.set_xticks(range(len(classes)), classes, rotation=90)
        a.set_yticks(range(len(classes)), classes)
        a.set_xlabel("Predicted class")
        a.set_ylabel("True class")
        a.set_title(f"{title}\nn = {int(cm.sum()):,} (3 seeds x 20,000 tiles)", loc="left", fontsize=8)
        a.grid(False)
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
    cb.set_label("Row-normalised share (% of true class)")
    save(fig, out, "F8_confusion_tcga20k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", default=str(ROOT / "results" / "paper_numbers.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    N = json.loads(Path(a.numbers).read_text(encoding="utf-8"))
    try:
        chain = ledger.verify_chain(LEDGER)
    except ledger.ChainError as e:
        fail(f"verify_chain FAILED: {e}")
    if chain["head_hash"] != N["ledger"]["head_hash"]:
        fail("paper_numbers.json was generated from a different ledger head; re-run make_paper_numbers.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    f1(N, out, inputs)
    f2(N, out)
    f3(N, out)
    f4(N, out)
    f5(N, out)
    f6(N, out)
    f7(N, out)
    f8(N, out)
    doc = {"ledger_head": chain["head_hash"], "paper_numbers_sha256": sha(a.numbers), "image_inputs_sha256": inputs}
    (out / "figure_inputs.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote 8 figures (PDF + PNG) to {out}; ledger head {chain['head_hash'][:12]}")


if __name__ == "__main__":
    main()
