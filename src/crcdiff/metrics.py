"""Classification metrics from logits (numpy only; no external metric library)."""
from __future__ import annotations

import numpy as np

ECE_BINS = 15


def confusion_matrix(y, pred, k: int):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(pred)), 1)
    return cm


def label_fidelity_report(requested, predicted, class_names) -> dict:
    """Label fidelity of synthetic images: classifier prediction vs the requested (conditioning) class.

    ``confusion[i][j]`` counts images requested as class i and predicted as class j (rows: requested,
    columns: predicted, both in ``class_names`` order); it sums to the number of images.
    """
    y, p = np.asarray(requested, dtype=np.int64), np.asarray(predicted, dtype=np.int64)
    names = list(class_names)
    k = len(names)
    cm = confusion_matrix(y, p, k)
    n_req = cm.sum(1)
    return {"accuracy": round(float(np.diag(cm).sum() / max(len(y), 1)), 4),
            "per_class_accuracy": {names[c]: (round(float(cm[c, c] / n_req[c]), 4) if n_req[c] else None) for c in range(k)},
            "predicted_share": {names[c]: round(float(cm[:, c].sum() / max(len(y), 1)), 4) for c in range(k)},
            "n": int(len(y)),
            "confusion": {"rows": "requested", "columns": "predicted", "classes": names, "matrix": cm.tolist()}}


def _average_ranks(a):
    """Ranks starting at 1; tied values get the mean of their ranks."""
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return (end - (counts - 1) / 2.0)[inv]


def auroc_binary(score, positive) -> float:
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(np.asarray(score, dtype=np.float64))
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(prob, y, bins: int = ECE_BINS) -> float:
    conf, pred = prob.max(1), prob.argmax(1)
    correct = (pred == y).astype(np.float64)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        sel = which == b
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def classification_metrics(logits, y, class_names=None) -> dict:
    """Macro-F1 (primary), accuracy, balanced accuracy, per-class F1, macro one-vs-rest AUROC, ECE and NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, k = logits.shape
    z = logits - logits.max(1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(1, keepdims=True)
    cm = confusion_matrix(y, prob.argmax(1), k)
    tp = np.diag(cm).astype(np.float64)
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    recall = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
    aucs = [auroc_binary(prob[:, c], y == c) for c in range(k)]
    names = list(class_names) if class_names is not None else [str(c) for c in range(k)]
    return {
        "n": int(n),
        "macro_f1": float(f1.mean()),
        "accuracy": float(tp.sum() / n),
        "balanced_accuracy": float(np.nanmean(recall)),
        "auroc_macro_ovr": float(np.nanmean(aucs)),
        "ece": expected_calibration_error(prob, y),
        "ece_bins": ECE_BINS,
        "nll": float(-np.log(np.maximum(prob[np.arange(n), y], 1e-12)).mean()),
        "per_class_f1": {names[c]: float(f1[c]) for c in range(k)},
    }
