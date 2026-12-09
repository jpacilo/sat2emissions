"""07 - From capacity factor to CO2, checked against the CO2 the plants report.

Emissions over a window of H hours are generation times carbon intensity,

    E = CF * C * H * I,   I = CO2 mass / gross generation  (t per MWh),

with C the nameplate capacity. The intensity of each plant is measured from its CAMPD
record in the year before (2019), so the only satellite-derived term is CF. Each
out-of-sample 2020 window estimate is compared with the CO2 CAMPD reports for the same 30
days, and each plant's 2020 total with its mean estimated emission rate.

in : data/interim/stage2_predictions.parquet, plant_daily.parquet, plants.parquet
out: results/emissions.json
"""

import pandas as pd

from sat2emissions.config import WINDOW_DAYS
from sat2emissions.utils import get_logger, script_args, write_json

log = get_logger("07_emissions")


def estimate(s2: pd.DataFrame, variant: str, daily: pd.DataFrame, plants: pd.DataFrame) -> dict:
    """CO2 from one variant's 2020 stage-2 estimates, against what each plant reported."""
    pr = s2[(s2["variant"] == variant) & (s2["date"].dt.year == 2020)].copy()

    us = plants[plants["epa_id"].notna()].copy()
    us["epa_id"] = us["epa_id"].astype(int)
    camp = daily.dropna(subset=["mwh"]).copy()
    y19 = camp[camp["date"].dt.year == 2019].groupby("epa_id")[["co2_t", "mwh"]].sum()
    intensity = (y19["co2_t"] / y19["mwh"]).rename("t_per_mwh")
    us = us.join(intensity, on="epa_id")
    cap = us.set_index("plant")["cap_epa"]
    inten = us.set_index("plant")["t_per_mwh"]

    camp["plant"] = "US-" + camp["epa_id"].astype(str)
    camp = camp.sort_values(["plant", "date"])
    camp["co2_30d"] = camp.groupby("plant")["co2_t"].transform(
        lambda s: s.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).sum()
    )
    pr = pr.merge(camp[["plant", "date", "co2_30d"]], on=["plant", "date"], how="left").dropna(
        subset=["co2_30d"]
    )
    hours = 24 * WINDOW_DAYS
    pr["e_hat"] = pr["pred"].clip(0, 1) * pr["plant"].map(cap) * hours * pr["plant"].map(inten)
    pr["e_cf_true"] = pr["y"] * pr["plant"].map(cap) * hours * pr["plant"].map(inten)
    pr["err_pct"] = 100 * (pr["e_hat"] - pr["co2_30d"]) / pr["co2_30d"]
    pr["err_pct_intensity_only"] = 100 * (pr["e_cf_true"] - pr["co2_30d"]) / pr["co2_30d"]
    pr = pr[pr["co2_30d"] > 0]

    y20 = camp[camp["date"].dt.year == 2020].groupby("plant")["co2_t"].sum()
    per_plant = []
    for plant, g in pr.groupby("plant"):
        est = g["pred"].clip(0, 1).mean() * cap[plant] * 24 * 366 * inten[plant]
        per_plant.append(
            {
                "plant": plant,
                "name": us.set_index("plant").loc[plant, "name"],
                "windows": int(len(g)),
                "t_per_mwh": float(inten[plant]),
                "cap_mw": float(cap[plant]),
                "est_mt": est / 1e6,
                "reported_mt": float(y20[plant]) / 1e6,
                "err_pct": 100 * (est - y20[plant]) / y20[plant],
            }
        )
    pp = pd.DataFrame(per_plant)
    res = {
        "variant": variant,
        "n_windows": int(len(pr)),
        "intensity": {"min": float(inten.min()), "max": float(inten.max()), "median": float(inten.median())},
        "window_abs_err_pct": {
            "median": float(pr["err_pct"].abs().median()),
            "p75": float(pr["err_pct"].abs().quantile(0.75)),
        },
        "window_abs_err_pct_intensity_only": {"median": float(pr["err_pct_intensity_only"].abs().median())},
        "fleet_2020": {
            "est_mt": float(pp["est_mt"].sum()),
            "reported_mt": float(pp["reported_mt"].sum()),
            "err_pct": float(100 * (pp["est_mt"].sum() - pp["reported_mt"].sum()) / pp["reported_mt"].sum()),
        },
        "plant_abs_err_pct": {
            "median": float(pp["err_pct"].abs().median()),
            "max": float(pp["err_pct"].abs().max()),
        },
        "per_plant": per_plant,
    }
    return res


def summarise(res: dict) -> None:
    log.info(
        "%s: %d windows, median |err| %.1f%% (intensity alone %.1f%%); fleet 2020 est %.1f vs reported %.1f Mt (%.1f%%)",
        res["variant"],
        res["n_windows"],
        res["window_abs_err_pct"]["median"],
        res["window_abs_err_pct_intensity_only"]["median"],
        res["fleet_2020"]["est_mt"],
        res["fleet_2020"]["reported_mt"],
        res["fleet_2020"]["err_pct"],
    )
    log.info(
        "per plant median |err| %.1f%% max %.1f%%",
        res["plant_abs_err_pct"]["median"],
        res["plant_abs_err_pct"]["max"],
    )


def main():
    paths, args = script_args(__doc__)
    daily = pd.read_parquet(paths.daily)
    plants = pd.read_parquet(paths.plants)
    s2 = pd.read_parquet(paths.interim / "stage2_predictions.parquet")
    # Main estimate: out of sample 2020 on known plants (the published pipeline, rebuilt).
    res = estimate(s2, "oos_2020_corrected", daily, plants)
    summarise(res)
    # Unseen plants: stage 2 built on cross-fitted stage-1 predictions (after scripts/05).
    if (s2["variant"] == "crossfit").any():
        cf = estimate(s2, "crossfit", daily, plants)
        summarise(cf)
        res["crossfit"] = {k: v for k, v in cf.items() if k != "intensity"}
    write_json(res, paths.result("emissions"))


if __name__ == "__main__":
    main()
