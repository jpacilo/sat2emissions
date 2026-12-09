"""Pooled against batch-averaged scores, and the plant bootstrap."""

import numpy as np

from sat2emissions.metrics import batch_averaged, classification, cluster_bootstrap, regression, rmse


def data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y_cls = (rng.uniform(size=n) < 0.8).astype(int)
    p_on = np.clip(y_cls * 0.7 + rng.normal(0.15, 0.2, n), 0, 1)
    y_reg = np.where(rng.uniform(size=n) < 0.3, rng.uniform(size=n), -1.0)
    p_cf = np.clip(np.where(y_reg >= 0, y_reg, 0.5) + rng.normal(0, 0.2, n), 0, 1)
    return y_cls, p_on, y_reg, p_cf


def test_batch_rmse_never_exceeds_pooled_rmse():
    y_cls, p_on, y_reg, p_cf = data()
    m = y_reg >= 0
    pooled = rmse(y_reg[m], p_cf[m])
    b = batch_averaged(y_cls, p_on, y_reg, p_cf, batch_size=32, n_shuffles=20)
    # Jensen: a weighted mean of square roots is at most the root of the weighted mean.
    # (Weights here are batch sizes, not labelled counts, so allow a little slack.)
    assert b["rmse"]["mean"] < pooled + 0.01


def test_one_batch_is_the_pooled_score():
    y_cls, p_on, y_reg, p_cf = data()
    m = y_reg >= 0
    b = batch_averaged(y_cls, p_on, y_reg, p_cf, batch_size=len(y_cls), n_shuffles=3)
    assert abs(b["rmse"]["mean"] - rmse(y_reg[m], p_cf[m])) < 1e-12
    assert abs(b["balanced_accuracy"]["mean"] - classification(y_cls, p_on)["balanced_accuracy"]) < 1e-12


def test_small_batches_drag_r2_down():
    y_cls, p_on, y_reg, p_cf = data()
    m = y_reg >= 0
    pooled = regression(y_reg[m], p_cf[m])["r2"]
    assert batch_averaged(y_cls, p_on, y_reg, p_cf, batch_size=8, n_shuffles=20)["r2"]["median"] < pooled


def test_cluster_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(16), 20)
    x = rng.normal(size=len(groups)) + np.repeat(rng.normal(size=16), 20)
    ci = cluster_bootstrap(groups, lambda idx: x[idx].mean(), n_boot=500)
    assert ci["lo"] < x.mean() < ci["hi"]
