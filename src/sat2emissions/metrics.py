"""Evaluation metrics, pooled the right way, and the batch-averaged way the seed logged them.

A metric of a test set is a function of *all* its predictions. The seed's training loop
computed each metric per batch of 32 and let Lightning average the batch values over the
epoch. For RMSE that averages square roots (Jensen: the mean of sqrt(MSE_b) is at most
sqrt(MSE)); for R^2 each batch uses its own mean as the reference, and batches with a few
labelled US images have a tiny total sum of squares, so the average is dragged far below
the pooled value. ``batch_averaged`` reproduces that logging.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else 0.0


def regression(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": int(len(y)),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "r2": r2(y, p),
        "bias": float(np.mean(p - y)),
        "sd_y": float(np.std(y)),
    }


def classification(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    yhat = (p > threshold).astype(int)
    tp, fp = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 1) & (y == 0)).sum())
    fn, tn = int(((yhat == 0) & (y == 1)).sum()), int(((yhat == 0) & (y == 0)).sum())
    return {
        "n": int(len(y)),
        "share_on": float(y.mean()),
        "ap": float(average_precision_score(y, p)),
        "ap_off": float(average_precision_score(1 - y, 1 - p)),
        "auc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
        "accuracy": float((yhat == y).mean()),
        "tpr": tp / max(tp + fn, 1),
        "tnr": tn / max(tn + fp, 1),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def batch_averaged(
    y_cls, p_on, y_reg, p_cf, batch_size: int = 32, n_shuffles: int = 200, seed: int = 0
) -> dict:
    """Mean and spread of the seed's epoch metrics over random batch orders.

    Per batch: AP and balanced accuracy on all rows; RMSE, MAE and R^2 on rows with a
    regression label (y_reg >= 0), skipped when a batch has none. Epoch value: the mean of
    batch values weighted by batch size (Lightning's default reduction).
    """
    import warnings

    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    rng = np.random.default_rng(seed)
    y_cls, p_on, y_reg, p_cf = (np.asarray(a, float) for a in (y_cls, p_on, y_reg, p_cf))
    n = len(y_cls)
    keys = ("ap", "balanced_accuracy", "rmse", "mae", "r2")
    runs = {k: [] for k in keys}
    for _ in range(n_shuffles):
        order = rng.permutation(n)
        acc = {k: [] for k in keys}
        for s in range(0, n, batch_size):
            b = order[s : s + batch_size]
            w = len(b)
            yc, pc = y_cls[b].astype(int), p_on[b]
            if 0 < yc.sum() < w:
                acc["ap"].append((average_precision_score(yc, pc), w))
            acc["balanced_accuracy"].append((balanced_accuracy_score(yc, (pc > 0.5).astype(int)), w))
            m = y_reg[b] >= 0
            if m.any():
                yr, pr = y_reg[b][m], np.clip(p_cf[b][m], 0, 1)
                acc["rmse"].append((rmse(yr, pr), w))
                acc["mae"].append((mae(yr, pr), w))
                acc["r2"].append((r2(yr, pr), w))
        for k in keys:
            v, ww = np.array([a for a, _ in acc[k]]), np.array([b for _, b in acc[k]])
            runs[k].append(float(np.sum(v * ww) / np.sum(ww)))
    return {
        k: {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5)),
        }
        for k, v in runs.items()
    }


def cluster_bootstrap(groups, fn, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% interval of ``fn(index_array)`` resampling whole groups (plants) with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        try:
            vals.append(fn(idx))
        except ValueError:  # a resample with one class only
            continue
    v = np.asarray(vals, float)
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": int(len(v))}
