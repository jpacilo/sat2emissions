"""01 - One table of every image, with its labels as published and as corrected.

An *image* is one chip: a tower, a Sentinel-2 overpass time, and the MGRS tile it was cut
from. Where tiles overlap, the same overpass appears twice (a *sounding* with two images).
For the 16 US plants the metered gross load at the overpass is joined from CAMPD twice:

* as the seed did: the overpass hour in UTC, capacity = Climate TRACE ``capacity_sum_distinct``;
* corrected: the overpass hour in the plant's local standard time (CAMPD's convention), and
  capacity = the facility's CAMPD nameplate.

The champion model's saved predictions are attached by (tower, time, cloud cover), the
only key they carry, and averaged where two tiles share it.

in : data/raw (classification / regression tables, towers, CAMPD, Climate TRACE, chips, predictions)
out: data/interim/images.parquet, plants.parquet, plant_daily.parquet, chips.npz, results/labels.json
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from sat2emissions.config import MAX_CLOUD_COVER, TEST_YEAR
from sat2emissions.imagery import chip_files, too_bright, too_dark
from sat2emissions.labels import (
    UTC_OFFSET_STANDARD,
    capacity_factor,
    capacity_sum_distinct,
    local_standard_hour,
    nameplate_from_attributes,
)
from sat2emissions.utils import get_logger, script_args, should_skip, write_json

log = get_logger("01_build_soundings")
EARTH_R_M = 6_371_008.8


def ts_key(s: pd.Series) -> pd.Series:
    """Timestamps from either table -> naive UTC rounded to the millisecond."""
    t = pd.to_datetime(s, format="ISO8601", utc=True)
    return t.dt.tz_localize(None).dt.round("ms")


def load_images(paths) -> pd.DataFrame:
    df = pd.read_csv(paths.classification_csv)
    df["tile"] = df["cog_url"].str.split("/").str[-2]
    df["sensor"] = df["tile"].str[:3]
    df["t"] = ts_key(df["ts"])
    df["ts_utc"] = pd.to_datetime(df["ts"], format="ISO8601", utc=True)
    df = df.rename(columns={"target": "label_on", "latitude": "lat", "longitude": "lon"})
    df = df.sort_values(["facility_id", "t", "tile"]).reset_index(drop=True)
    assert not df.duplicated(["facility_id", "t", "tile"]).any(), "an image appears twice"
    return df


def attach_plants(df: pd.DataFrame, paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    us = pd.read_csv(paths.towers_usa)  # tower -> EPA facility
    ct = pd.read_parquet(paths.towers_matched)  # tower -> Climate TRACE plant
    ct = ct.drop_duplicates("cooling_tower_id")
    df = df.merge(us[["facility_id", "plant_id", "plant_name", "state"]], on="facility_id", how="left")
    df = df.merge(
        ct[["cooling_tower_id", "power_plant_id", "facility_name"]].rename(
            columns={"cooling_tower_id": "facility_id"}
        ),
        on="facility_id",
        how="left",
    )
    is_us = df["plant_id"].notna()
    df["epa_id"] = df["plant_id"].astype("Int64")
    df["plant"] = np.where(
        is_us,
        "US-" + df["epa_id"].astype(str),
        np.where(
            df["power_plant_id"].notna(),
            "CT-" + df["power_plant_id"].astype("Int64").astype(str),
            "T-" + df["facility_id"].astype(str),
        ),
    )
    df["plant_name"] = np.where(is_us, df["plant_name"], df["facility_name"]).astype(object)
    df["plant_name"] = df["plant_name"].fillna("Unmatched tower " + df["facility_id"].astype(str))
    df = df.drop(columns=["plant_id", "facility_name"])

    towers = (
        df.groupby("facility_id")
        .agg(lon=("lon", "first"), lat=("lat", "first"), plant=("plant", "first"))
        .reset_index()
    )
    plants = (
        df.groupby("plant")
        .agg(
            name=("plant_name", "first"),
            country=("country", "first"),
            epa_id=("epa_id", "first"),
            ct_id=("power_plant_id", "first"),
            state=("state", "first"),
        )
        .join(
            towers.groupby("plant").agg(
                lon=("lon", "mean"), lat=("lat", "mean"), n_towers=("facility_id", "count")
            )
        )
        .reset_index()
    )
    return df, plants


def attach_predictions(df: pd.DataFrame, paths) -> tuple[pd.DataFrame, dict]:
    p = pd.read_parquet(paths.champion_predictions)
    p["t"] = ts_key(p["ts"])
    n_rows = len(p)
    n_exact_dups = int(p.duplicated(["facility_id", "t", "cloud_cover", "p_on", "p_cf"]).sum())
    g = p.groupby(["facility_id", "t", "cloud_cover"]).agg(
        p_on=("p_on", "mean"),
        p_cf=("p_cf", "mean"),
        split=("data_set", "first"),
        n_pred_rows=("p_on", "size"),
    )
    df = df.merge(g.reset_index(), on=["facility_id", "t", "cloud_cover"], how="left")
    # images the champion never scored still get the split the seed's rule gives them
    fac_split = p[p["data_set"] != "test"].groupby("facility_id")["data_set"].first()
    year = df["t"].dt.year
    rule = np.where(year == TEST_YEAR, "test", df["facility_id"].map(fac_split))
    df["split"] = df["split"].fillna(pd.Series(rule, index=df.index))
    df["scored"] = df["p_on"].notna()
    audit = {
        "prediction_rows": n_rows,
        "prediction_rows_exact_duplicates": n_exact_dups,
        "images_scored": int(df["scored"].sum()),
        "split_rule_agrees": bool(
            (df.loc[df["scored"], "split"] == pd.Series(rule, index=df.index)[df["scored"]]).all()
        ),
    }
    return df, audit


def nearest_capacity(plants: pd.DataFrame, paths, max_m: float = 3000.0) -> pd.DataFrame:
    """The seed's join: nearest Climate TRACE plant within 3 km of the plant -> capacity_sum_distinct."""
    ct = pd.read_parquet(paths.climatetrace_plants)
    tree = BallTree(np.radians(ct[["lat", "lon"]].to_numpy()), metric="haversine")
    us = plants[plants["epa_id"].notna()].copy()
    d, i = tree.query(np.radians(us[["lat", "lon"]].to_numpy()), k=1)
    d_m = d[:, 0] * EARTH_R_M
    hit = ct.iloc[i[:, 0]].reset_index(drop=True)
    us["ct_name"] = hit["source_name"].to_numpy()
    us["ct_capacity_values"] = [list(map(float, v)) for v in hit["capacity_values"]]
    us["cap_published"] = [capacity_sum_distinct(v) for v in hit["capacity_values"]]
    us["ct_distance_m"] = d_m
    us.loc[d_m > max_m, "cap_published"] = np.nan
    return us[["plant", "ct_name", "ct_capacity_values", "cap_published", "ct_distance_m"]]


def attach_campd(df: pd.DataFrame, plants: pd.DataFrame, paths) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    nameplate = nameplate_from_attributes(pd.read_csv(paths.campd_attributes))
    plants = plants.merge(nearest_capacity(plants, paths), on="plant", how="left")
    plants["cap_epa"] = plants["epa_id"].map(nameplate)
    plants["utc_offset"] = plants["epa_id"].map(UTC_OFFSET_STANDARD)

    hourly = pd.read_csv(paths.campd_hourly)
    hourly = hourly.drop_duplicates(["facilityId", "date", "hour"])
    hourly = hourly.rename(
        columns={"facilityId": "epa_id", "grossLoad": "load_mw", "co2Mass": "co2_short_tons"}
    )
    hourly = hourly[["epa_id", "date", "hour", "load_mw", "co2_short_tons"]]

    us = df["epa_id"].notna()
    d = df.loc[us, ["epa_id", "ts_utc"]].copy()
    d["epa_id"] = d["epa_id"].astype(int)
    d["date_utc"], d["hour_utc"] = d["ts_utc"].dt.strftime("%Y-%m-%d"), d["ts_utc"].dt.hour
    d["date_lst"], d["hour_lst"] = local_standard_hour(d["ts_utc"], d["epa_id"].map(UTC_OFFSET_STANDARD))
    key = hourly.set_index(["epa_id", "date", "hour"])
    for tag in ("utc", "lst"):
        idx = pd.MultiIndex.from_arrays([d["epa_id"], d[f"date_{tag}"], d[f"hour_{tag}"]])
        hit = key.reindex(idx)
        d[f"load_{tag}"] = hit["load_mw"].to_numpy()
        d[f"co2_{tag}"] = hit["co2_short_tons"].to_numpy()
    cap = (
        plants[plants["epa_id"].notna()].assign(epa_id=lambda x: x["epa_id"].astype(int)).set_index("epa_id")
    )
    d["cap_published"] = d["epa_id"].map(cap["cap_published"])
    d["cap_epa"] = d["epa_id"].map(cap["cap_epa"])
    d["cf_seed_rebuilt"] = capacity_factor(d["load_utc"], d["cap_published"])
    d["cf_hour_fixed"] = capacity_factor(d["load_lst"], d["cap_published"])
    d["cf_cap_fixed"] = capacity_factor(d["load_utc"], d["cap_epa"])
    d["cf_corrected"] = capacity_factor(d["load_lst"], d["cap_epa"])
    for c in (
        "load_utc",
        "load_lst",
        "co2_lst",
        "cap_published",
        "cap_epa",
        "cf_seed_rebuilt",
        "cf_hour_fixed",
        "cf_cap_fixed",
        "cf_corrected",
        "hour_lst",
    ):
        df.loc[us, c] = d[c].to_numpy()
    nan_load = d["load_lst"].isna()
    for c in ("cf_seed_rebuilt", "cf_hour_fixed", "cf_cap_fixed", "cf_corrected"):
        df.loc[d.index[nan_load | d["load_utc"].isna()] if c != "cf_corrected" else d.index[nan_load], c] = (
            np.nan
        )

    # the published regression labels, matched image by image
    reg = pd.read_csv(paths.regression_csv)
    reg["tile"] = reg["cog_url"].str.split("/").str[-2]
    reg["t"] = ts_key(reg["ts"])
    reg = reg[["facility_id", "t", "tile", "target"]].rename(columns={"target": "cf_published"})
    df = df.merge(reg, on=["facility_id", "t", "tile"], how="left")

    m = df["cf_published"].notna() & df["cf_seed_rebuilt"].notna()
    lab = df[df["cf_corrected"].notna()]
    audit = {
        "published_labels": int(df["cf_published"].notna().sum()),
        "published_rebuilt_max_abs_diff": float(
            (df.loc[m, "cf_published"] - df.loc[m, "cf_seed_rebuilt"]).abs().max()
        ),
        "corrected_labels": int(lab.shape[0]),
        "corrected_labels_unpublished": int((df["cf_corrected"].notna() & df["cf_published"].isna()).sum()),
        "hour_shift_mean_abs_cf": float((lab["cf_cap_fixed"] - lab["cf_corrected"]).abs().mean()),
        "hour_shift_share_over_0_1": float(((lab["cf_cap_fixed"] - lab["cf_corrected"]).abs() > 0.1).mean()),
        "label_mean_published": float(df["cf_published"].mean()),
        "label_mean_corrected": float(lab["cf_corrected"].mean()),
    }
    return df, plants, audit


def build_daily(plants: pd.DataFrame, paths) -> tuple[pd.DataFrame, dict]:
    """Daily and 30-day CF per US plant, as published and corrected.

    The seed's daily table used the inflated capacity; CF is linear in 1 / capacity, so it is
    rescaled by cap_published / cap_epa. From 2019 CAMPD's daily totals give the same series
    independently, which checks the rescaling.
    """
    us = plants[plants["epa_id"].notna()].assign(epa_id=lambda x: x["epa_id"].astype(int)).set_index("epa_id")
    t = pd.read_parquet(paths.daily_targets)
    t["epa_id"] = t["plant_id_epa"].astype(int)
    ratio = t["epa_id"].map(us["cap_published"] / us["cap_epa"])
    t["cf_daily_published"] = t["cf_daily_mean"]
    t["cf30_published"] = t["cf_30d_target"]
    t["cf_daily"] = (t["cf_daily_mean"] * ratio).clip(0, 1)
    t["cf30"] = (t["cf_30d_target"] * ratio).clip(0, 1)
    t["date"] = pd.to_datetime(t["ts_date"])

    dd = pd.read_csv(paths.campd_daily)
    dd = dd[dd["Facility ID"].isin(us.index)].rename(columns={"Facility ID": "epa_id"})
    dd["date"] = pd.to_datetime(dd["Date"])
    dd = dd[dd["date"] <= "2020-12-31"]
    dd["cf_daily_campd"] = dd["Gross Load (MWh)"] / (24.0 * dd["epa_id"].map(us["cap_epa"]))
    dd["co2_t"] = dd["CO2 Mass (short tons)"] * 0.90718474
    dd["mwh"] = dd["Gross Load (MWh)"]
    dd = dd.sort_values(["epa_id", "date"])
    dd["cf30_campd"] = dd.groupby("epa_id")["cf_daily_campd"].transform(
        lambda s: s.rolling(30, min_periods=30).mean()
    )

    daily = t[["epa_id", "date", "cf_daily_published", "cf30_published", "cf_daily", "cf30"]].merge(
        dd[["epa_id", "date", "cf_daily_campd", "cf30_campd", "mwh", "co2_t"]],
        on=["epa_id", "date"],
        how="outer",
    )
    both = daily.dropna(subset=["cf_daily", "cf_daily_campd"])
    both30 = daily.dropna(subset=["cf30", "cf30_campd"])
    audit = {
        "daily_overlap_days": int(len(both)),
        "daily_rescaled_vs_campd_mae": float((both["cf_daily"] - both["cf_daily_campd"]).abs().mean()),
        "daily_rescaled_vs_campd_r": float(np.corrcoef(both["cf_daily"], both["cf_daily_campd"])[0, 1]),
        "cf30_rescaled_vs_campd_mae": float((both30["cf30"] - both30["cf30_campd"]).abs().mean()),
        "cf30_overlap": int(len(both30)),
    }
    num = [c for c in daily.columns if c not in ("epa_id", "date")]
    daily[num] = daily[num].astype("float64")
    return daily.sort_values(["epa_id", "date"]).reset_index(drop=True), audit


def load_chips(df: pd.DataFrame, paths) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(df)
    chips = np.zeros((n, 6, 64, 64), dtype=np.uint8)
    has_rgb = np.zeros(n, bool)
    has_nir = np.zeros(n, bool)
    square = np.zeros(n, bool)
    dark = np.zeros(n, bool)
    bright = np.zeros(n, bool)
    for i, (tile, geom) in enumerate(zip(df["tile"], df["geometry"], strict=True)):
        f_rgb, f_nir = chip_files(tile, geom, paths.chips_rgb, paths.chips_nir)
        if f_rgb.exists():
            rgb = np.load(f_rgb, allow_pickle=False)
            has_rgb[i] = True
            square[i] = rgb.shape == (3, 64, 64)
            if square[i]:
                chips[i, :3] = rgb
                dark[i], bright[i] = too_dark(rgb), too_bright(rgb)
        if f_nir.exists():
            nir = np.load(f_nir, allow_pickle=False)
            if nir.shape == (3, 64, 64):
                chips[i, 3:] = nir
                has_nir[i] = True
    flags = pd.DataFrame(
        {"has_rgb": has_rgb, "has_nir": has_nir, "square": square, "too_dark": dark, "too_bright": bright}
    )
    return chips, flags


def main():
    paths, args = script_args(__doc__)
    outs = [paths.images, paths.plants, paths.daily, paths.chips, paths.result("labels")]
    if should_skip(outs, args.force, log):
        return

    df = load_images(paths)
    df, plants = attach_plants(df, paths)
    df, pred_audit = attach_predictions(df, paths)
    df, plants, campd_audit = attach_campd(df, plants, paths)
    daily, daily_audit = build_daily(plants, paths)
    chips, flags = load_chips(df, paths)
    df = pd.concat([df.reset_index(drop=True), flags], axis=1)

    # the seed's filters, in its order: cloud cover, chip on disk, square, then dark / bright
    df["kept"] = (
        (df["cloud_cover"] <= MAX_CLOUD_COVER)
        & df["has_rgb"]
        & df["square"]
        & ~df["too_dark"]
        & ~df["too_bright"]
    )
    df["sounding"] = df.groupby(["facility_id", "t"]).ngroup()
    df["n_tiles"] = df.groupby("sounding")["tile"].transform("size")
    df["year"] = df["t"].dt.year
    df["img"] = np.arange(len(df))

    keep_cols = [
        "img", "sounding", "facility_id", "plant", "plant_name", "country", "epa_id", "lon", "lat", "t", "year", "tile",
        "sensor", "n_tiles", "cloud_cover", "label_on", "split", "scored", "p_on", "p_cf", "n_pred_rows",
        "cf_published", "cf_seed_rebuilt", "cf_hour_fixed", "cf_cap_fixed", "cf_corrected", "load_utc", "load_lst",
        "co2_lst", "hour_lst", "cap_published", "cap_epa", "has_rgb", "has_nir", "square", "too_dark", "too_bright",
        "kept", "geometry",
    ]  # fmt: skip
    df = df[keep_cols]
    df.to_parquet(paths.images, index=False)
    plants.drop(columns=["ct_capacity_values"]).to_parquet(paths.plants, index=False)
    daily.to_parquet(paths.daily, index=False)
    np.savez(paths.chips, chips=chips)

    us_plants = plants[plants["epa_id"].notna()].sort_values("epa_id")
    audit = {
        "n_images": len(df),
        "n_soundings": int(df["sounding"].nunique()),
        "n_towers": int(df["facility_id"].nunique()),
        "n_plants": int(df["plant"].nunique()),
        "n_countries": int(df["country"].nunique()),
        "images_by_country": df["country"].value_counts().to_dict(),
        "images_by_year": df["year"].value_counts().sort_index().to_dict(),
        "share_on": float(df["label_on"].mean()),
        "soundings_with_two_tiles": int((df.groupby("sounding")["n_tiles"].first() > 1).sum()),
        "filters": {
            "cloud_over_50": int((df["cloud_cover"] > MAX_CLOUD_COVER).sum()),
            "no_rgb_chip": int((~df["has_rgb"]).sum()),
            "not_square": int((df["has_rgb"] & ~df["square"]).sum()),
            "too_dark": int(df["too_dark"].sum()),
            "too_bright": int(df["too_bright"].sum()),
            "kept": int(df["kept"].sum()),
            "kept_with_nir": int((df["kept"] & df["has_nir"]).sum()),
        },
        "split_kept": df[df["kept"]].groupby("split").size().to_dict(),
        "predictions": pred_audit,
        "campd": campd_audit,
        "daily": daily_audit,
        "capacity": [
            {
                "epa_id": int(r.epa_id),
                "name": r.name,
                "ct_name": r.ct_name,
                "ct_capacity_values": r.ct_capacity_values,
                "cap_published": r.cap_published,
                "cap_epa": r.cap_epa,
                "ratio": r.cap_published / r.cap_epa,
                "utc_offset": int(r.utc_offset),
                "n_towers": int(r.n_towers),
            }
            for r in us_plants.itertuples()
        ],
    }
    write_json(audit, paths.result("labels"))
    log.info(
        "%d images, %d soundings, %d towers, %d plants; kept %d",
        len(df),
        audit["n_soundings"],
        audit["n_towers"],
        audit["n_plants"],
        audit["filters"]["kept"],
    )
    log.info("predictions %s", pred_audit)
    log.info("campd %s", campd_audit)
    log.info("daily %s", daily_audit)


if __name__ == "__main__":
    main()
