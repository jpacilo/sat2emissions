"""06 - Stage 2 (30-day plant capacity factor), as published and without leakage.

* **as published**: the seed's 535 plant soundings (champion predictions on 2017-2020, most
  of them on the champion's own training images) and its 30-day targets; Lasso, alpha
  0.005, leave-one-plant-out. Reproduces the reported RMSE.
* **out of sample, 2020**: only the 2020 soundings, which the champion never trained on;
  windows never reach back into 2019. Targets as published and corrected (CAMPD daily totals,
  nameplate capacity, calendar 30-day windows).
* **cross-fitted** (after scripts/05 --mode crossfit): every year, every prediction from a
  model that never saw the plant, corrected targets.

Each is scored against two references: the mean target of the training plants, and the
window's own mean predicted CF with no model at all.

in : data/interim/images.parquet, plant_daily.parquet, plants.parquet, preds_crossfit.parquet;
     data/raw (the seed's sounding table, towers, daily targets)
out: data/interim/stage2_<variant>.parquet, results/stage2.json
"""

import numpy as np
import pandas as pd

from sat2emissions.aggregation import (
    FAMILIES,
    loocv,
    loocv_family,
    plant_soundings,
    summarise,
    window_features,
)
from sat2emissions.config import TEST_YEAR
from sat2emissions.metrics import cluster_bootstrap, regression, rmse
from sat2emissions.utils import get_logger, script_args, write_json

log = get_logger("06_aggregate")


def targets(paths) -> pd.DataFrame:
    """Per US plant and day: published 30-day target and the corrected one."""
    d = pd.read_parquet(paths.daily)
    d["plant"] = "US-" + d["epa_id"].astype(str)
    d["cf30_corrected"] = d["cf30_campd"].fillna(d["cf30"])
    d["cf30_source"] = np.where(d["cf30_campd"].notna(), "campd_daily", "rescaled_seed")
    return d[["plant", "date", "cf30_published", "cf30_corrected", "cf30_source"]]


def as_published(paths) -> tuple[pd.DataFrame, dict]:
    snd = pd.read_parquet(paths.raw / "processed" / "plant_timestamp_soundings.parquet")
    towers = pd.read_parquet(paths.towers_matched, columns=["cooling_tower_id", "power_plant_id"])
    fac = pd.read_csv(paths.towers_usa)
    xwalk = towers.merge(fac, left_on="cooling_tower_id", right_on="facility_id")[
        ["power_plant_id", "plant_id"]
    ].drop_duplicates()
    snd = snd.merge(xwalk, left_on="plant_id", right_on="power_plant_id", how="left", suffixes=("_ct", ""))
    snd["plant"] = "US-" + snd["plant_id"].astype(int).astype(str)
    snd["date"] = pd.to_datetime(snd["date"])
    feats = window_features(snd)
    tgt = targets(paths)
    df = feats.merge(tgt, on=["plant", "date"], how="inner").dropna(subset=["cf30_published"])
    fixed = loocv(df, "cf30_published", alpha=0.005)
    nested = loocv(df, "cf30_published", alpha=None)
    yr = fixed["date"].dt.year
    res = {
        "n": int(len(df)),
        "fixed_alpha_0_005": summarise(fixed),
        "nested": summarise(nested),
        "by_year_fixed": {int(y): regression(g["y"], g["pred"]) for y, g in fixed.groupby(yr)},
        "count_obs": {"mean": float(df["count_obs_30d"].mean()), "max": int(df["count_obs_30d"].max())},
        "target": {"mean": float(df["cf30_published"].mean()), "sd": float(df["cf30_published"].std(ddof=0))},
    }
    return fixed.assign(variant="published"), res, df.reset_index(drop=True)


def from_predictions(img: pd.DataFrame, p_on: str, p_cf: str, tgt: pd.DataFrame, years=None) -> pd.DataFrame:
    us = img[img["epa_id"].notna() & img["kept"] & img[p_on].notna()]
    if years is not None:
        us = us[us["year"].isin(years)]
    feats = window_features(plant_soundings(us, p_on, p_cf))
    return feats.merge(tgt, on=["plant", "date"], how="inner")


def main():
    paths, args = script_args(__doc__)
    img = pd.read_parquet(paths.images)
    tgt = targets(paths)
    res, frames = {}, []

    pub_pred, res["published"], pub_df = as_published(paths)
    frames.append(pub_pred)

    oos = from_predictions(img, "p_on", "p_cf", tgt, years=[TEST_YEAR])
    res["oos_2020"] = {"n": int(len(oos)), "count_obs_mean": float(oos["count_obs_30d"].mean())}
    for tag in ("published", "corrected"):
        d = oos.dropna(subset=[f"cf30_{tag}"])
        pr = loocv(d, f"cf30_{tag}", alpha=None)
        res["oos_2020"][tag] = summarise(pr)
        res["oos_2020"][tag]["target_sd"] = float(d[f"cf30_{tag}"].std(ddof=0))
        frames.append(pr.assign(variant=f"oos_2020_{tag}"))

    # Model families (the first comparison's six, minus the GRU), nested LOOCV, plant-bootstrap intervals.
    res["families"] = {}
    oos_cor = oos.dropna(subset=["cf30_corrected"]).reset_index(drop=True)
    for tag, d, target in (
        ("published", pub_df, "cf30_published"),
        ("oos_2020_corrected", oos_cor, "cf30_corrected"),
    ):
        y, groups, out = d[target].to_numpy(), d["plant"].to_numpy(), {}
        for name, (make, grid) in FAMILIES.items():
            p = loocv_family(d, target, make, grid)
            ci = cluster_bootstrap(groups, lambda idx, p=p, y=y: rmse(y[idx], p[idx]), n_boot=1000)
            out[name] = {"rmse": rmse(y, p), "lo": ci["lo"], "hi": ci["hi"]}
        res["families"][tag] = out
        log.info("families %s: %s", tag, {k: round(v["rmse"], 4) for k, v in out.items()})

    cf = paths.preds("crossfit")
    if cf.exists():
        p = pd.read_parquet(cf)[["img", "p_on", "p_cf"]].rename(
            columns={"p_on": "p_on_cf", "p_cf": "p_cf_cf"}
        )
        d = from_predictions(img.merge(p, on="img", how="left"), "p_on_cf", "p_cf_cf", tgt).dropna(
            subset=["cf30_corrected"]
        )
        pr = loocv(d, "cf30_corrected", alpha=None)
        res["crossfit"] = summarise(pr)
        res["crossfit"]["n"] = int(len(d))
        res["crossfit"]["target_source"] = d["cf30_source"].value_counts().to_dict()
        res["crossfit"]["by_year"] = {
            int(y): regression(g["y"], g["pred"]) for y, g in pr.groupby(pr["date"].dt.year)
        }
        frames.append(pr.assign(variant="crossfit"))

    pd.concat(frames, ignore_index=True).to_parquet(paths.interim / "stage2_predictions.parquet", index=False)
    write_json(res, paths.result("stage2"))
    p = res["published"]
    log.info(
        "published: n %d lasso %.4f (train-mean %.4f, raw %.4f) nested %.4f",
        p["n"],
        p["fixed_alpha_0_005"]["lasso"]["rmse"],
        p["fixed_alpha_0_005"]["train_mean"]["rmse"],
        p["fixed_alpha_0_005"]["window_mean_p_cf"]["rmse"],
        p["nested"]["lasso"]["rmse"],
    )
    log.info("published by year %s", {y: round(v["rmse"], 3) for y, v in p["by_year_fixed"].items()})
    for tag in ("published", "corrected"):
        o = res["oos_2020"][tag]
        log.info(
            "oos 2020 %s: n %d lasso %.4f r2 %.3f | train-mean %.4f | raw %.4f",
            tag,
            o["lasso"]["n"],
            o["lasso"]["rmse"],
            o["lasso"]["r2"],
            o["train_mean"]["rmse"],
            o["window_mean_p_cf"]["rmse"],
        )


if __name__ == "__main__":
    main()
