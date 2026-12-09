"""Stage 2: window features and leave-one-plant-out evaluation."""

import numpy as np
import pandas as pd
import pytest

from sat2emissions.aggregation import FAMILIES, FEATURES, loocv, loocv_family, window_features


def soundings(n_plants=5, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_plants):
        days = np.sort(rng.choice(365, n, replace=False))
        for d in days:
            rows.append(
                {
                    "plant": f"P{p}",
                    "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(d)),
                    "p_on_mean": rng.uniform(),
                    "p_cf_mean": rng.uniform(),
                    "cloud_cover_mean": rng.uniform(0, 50),
                    "n_towers": 2,
                }
            )
    return pd.DataFrame(rows)


def test_window_counts_only_the_last_thirty_days():
    s = pd.DataFrame(
        {
            "plant": "A",
            "date": pd.to_datetime(["2020-01-01", "2020-01-20", "2020-01-30", "2020-02-15"]),
            "p_on_mean": 1.0,
            "p_cf_mean": [0.2, 0.4, 0.6, 0.8],
            "cloud_cover_mean": 0.0,
            "n_towers": 1,
        }
    )
    f = window_features(s).set_index("date")
    assert f["count_obs_30d"].tolist() == [
        1,
        2,
        3,
        3,
    ]  # 30 Jan reaches back to 1 Jan; 15 Feb to 17 Jan, dropping 1 Jan
    assert f.loc["2020-01-30", "mean_p_cf_30d"] == pytest.approx(0.4)
    assert set(FEATURES) <= set(f.columns)


def test_loocv_never_trains_on_the_held_out_plant():
    f = window_features(soundings())
    f["y"] = 0.0
    f.loc[f["plant"] == "P0", "y"] = 1.0  # only P0 has target 1: unpredictable from the others
    out = loocv(f, "y", alpha=0.005)
    held = out[out["plant"] == "P0"]
    assert np.allclose(held["pred_mean"], 0.0)
    assert held["pred"].max() < 0.5


@pytest.mark.parametrize("name", list(FAMILIES))
def test_every_family_ignores_the_held_out_plants_targets(name):
    f = window_features(soundings()).reset_index(drop=True)
    rng = np.random.default_rng(1)
    f["y"] = rng.uniform(size=len(f))
    make, grid = FAMILIES[name]
    a = loocv_family(f, "y", make, grid)
    g = f.copy()
    g.loc[g["plant"] == "P0", "y"] = 5.0  # changing P0's targets must not change P0's predictions
    b = loocv_family(g, "y", make, grid)
    p0 = (f["plant"] == "P0").to_numpy()
    assert np.allclose(a[p0], b[p0])
