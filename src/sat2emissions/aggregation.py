"""Stage 2: from sparse per-image predictions to a plant's 30-day capacity factor.

For a plant observed at time t, the window W(t) = {soundings of that plant in [t - 29 d, t]}
is summarised by ten features (the seed's), and a regularised linear model maps them to the
plant's mean capacity factor over the same 30 days. Evaluation leaves one plant out at a
time (plant-level LOOCV); the regularisation strength is chosen inside each training fold
(nested), not on the plants being scored.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from sat2emissions.config import WINDOW_DAYS
from sat2emissions.metrics import regression

FEATURES = (
    "mean_p_on_30d",
    "mean_p_cf_30d",
    "weighted_mean_p_cf_30d",
    "std_p_cf_30d",
    "mean_cloud_30d",
    "count_obs_30d",
    "mean_n_towers_30d",
    "intensity_when_on",
    "month_sin",
    "month_cos",
)
ALPHAS = (1e-3, 5e-3, 1e-2, 5e-2)


def plant_soundings(images: pd.DataFrame, p_on: str, p_cf: str) -> pd.DataFrame:
    """One row per plant and overpass: tower predictions averaged over towers (and tiles)."""
    tower = (
        images.groupby(["plant", "t", "facility_id"])
        .agg(p_on=(p_on, "mean"), p_cf=(p_cf, "mean"), cloud=("cloud_cover", "mean"))
        .reset_index()
    )
    snd = tower.groupby(["plant", "t"]).agg(
        p_on_mean=("p_on", "mean"),
        p_cf_mean=("p_cf", "mean"),
        cloud_cover_mean=("cloud", "mean"),
        n_towers=("facility_id", "nunique"),
    )
    snd = snd.reset_index()
    snd["date"] = snd["t"].dt.normalize()
    return snd


def window_features(snd: pd.DataFrame, plant_col: str = "plant") -> pd.DataFrame:
    """The seed's ten features for every sounding's trailing 30-day window."""
    rows = []
    for plant, g in snd.sort_values("date").groupby(plant_col):
        dates = g["date"].to_numpy()
        for d in dates:
            w = g[(g["date"] >= d - np.timedelta64(WINDOW_DAYS - 1, "D")) & (g["date"] <= d)]
            conf = np.abs(w["p_on_mean"] - 0.5) * 2.0
            wmean = np.average(w["p_cf_mean"], weights=conf) if conf.sum() > 0 else w["p_cf_mean"].mean()
            rows.append(
                {
                    plant_col: plant,
                    "date": pd.Timestamp(d),
                    "mean_p_on_30d": w["p_on_mean"].mean(),
                    "mean_p_cf_30d": w["p_cf_mean"].mean(),
                    "weighted_mean_p_cf_30d": wmean,
                    "std_p_cf_30d": w["p_cf_mean"].std(ddof=0),
                    "mean_cloud_30d": w["cloud_cover_mean"].mean(),
                    "count_obs_30d": len(w),
                    "mean_n_towers_30d": w["n_towers"].mean(),
                }
            )
    f = pd.DataFrame(rows).drop_duplicates([plant_col, "date"], keep="last")
    f["intensity_when_on"] = f["mean_p_cf_30d"] / f["mean_p_on_30d"].clip(lower=0.01)
    m = f["date"].dt.month
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    return f.reset_index(drop=True)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, target: str, alpha: float) -> np.ndarray:
    sc = StandardScaler().fit(train[list(FEATURES)])
    m = Lasso(alpha=alpha, max_iter=20000).fit(sc.transform(train[list(FEATURES)]), train[target])
    return m.predict(sc.transform(test[list(FEATURES)]))


def loocv(
    df: pd.DataFrame, target: str, alpha: float | None = None, plant_col: str = "plant"
) -> pd.DataFrame:
    """Leave-one-plant-out predictions. ``alpha=None``: chosen by an inner leave-one-plant-out
    loop on the training plants (nested). Also returns the two reference predictions:
    the training plants' mean target, and the window's own mean predicted CF."""
    out = []
    for held in sorted(df[plant_col].unique()):
        tr, te = df[df[plant_col] != held], df[df[plant_col] == held]
        a = alpha
        if a is None:
            scores = []
            for cand in ALPHAS:
                err = []
                for inner in tr[plant_col].unique():
                    itr, ite = tr[tr[plant_col] != inner], tr[tr[plant_col] == inner]
                    err.append((_fit_predict(itr, ite, target, cand) - ite[target].to_numpy()) ** 2)
                scores.append(np.mean(np.concatenate(err)))
            a = ALPHAS[int(np.argmin(scores))]
        out.append(
            pd.DataFrame(
                {
                    plant_col: held,
                    "date": te["date"].to_numpy(),
                    "y": te[target].to_numpy(),
                    "pred": _fit_predict(tr, te, target, a),
                    "pred_mean": tr[target].mean(),
                    "pred_raw": te["mean_p_cf_30d"].to_numpy(),
                    "alpha": a,
                    "count_obs_30d": te["count_obs_30d"].to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def summarise(pred: pd.DataFrame) -> dict:
    return {
        "lasso": regression(pred["y"], pred["pred"]),
        "train_mean": regression(pred["y"], pred["pred_mean"]),
        "window_mean_p_cf": regression(pred["y"], pred["pred_raw"].clip(0, 1)),
        "n_plants": int(pred.iloc[:, 0].nunique()),
        "alphas": pred.groupby(pred.columns[0])["alpha"].first().value_counts().to_dict(),
    }


# Model families compared in the stage-2 experiments, each with a small grid
# chosen by inner leave-one-plant-out (nested), so no family is tuned on the plant it predicts.
FAMILIES = {
    "Lasso (L1)": (lambda a: Lasso(alpha=a, max_iter=20000), ALPHAS),
    "Ridge (L2)": (lambda a: Ridge(alpha=a), (0.1, 1.0, 10.0, 100.0)),
    "ElasticNet (L1+L2)": (lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000), ALPHAS),
    "KernelRidge (RBF)": (
        lambda a: KernelRidge(kernel="rbf", alpha=a[0], gamma=a[1]),
        tuple(itertools.product((0.1, 1.0, 10.0), (0.01, 0.1))),
    ),
    "SVR (RBF)": (lambda a: SVR(C=a, epsilon=0.05), (0.1, 1.0, 10.0)),
}


def _fit_family(make, param, train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    sc = StandardScaler().fit(train[list(FEATURES)])
    m = make(param).fit(sc.transform(train[list(FEATURES)]), train[target])
    return m.predict(sc.transform(test[list(FEATURES)]))


def loocv_family(df: pd.DataFrame, target: str, make, grid, plant_col: str = "plant") -> np.ndarray:
    """Nested leave-one-plant-out predictions for one model family, in ``df``'s row order."""
    pred = np.empty(len(df))
    pos = {k: i for i, k in enumerate(df.index)}
    for held in sorted(df[plant_col].unique()):
        tr, te = df[df[plant_col] != held], df[df[plant_col] == held]
        scores = []
        for cand in grid:
            err = []
            for inner in tr[plant_col].unique():
                itr, ite = tr[tr[plant_col] != inner], tr[tr[plant_col] == inner]
                err.append((_fit_family(make, cand, itr, ite, target) - ite[target].to_numpy()) ** 2)
            scores.append(np.mean(np.concatenate(err)))
        best = grid[int(np.argmin(scores))]
        pred[[pos[k] for k in te.index]] = _fit_family(make, best, tr, te, target)
    return pred
