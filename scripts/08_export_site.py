"""08 - Export the data behind the static site (site/data/).

The page only draws: every number it shows comes from these files, and every number quoted
in its prose is filled in and checked by ``scripts/site_claims.py``. Geometry is points
(towers, plants) plus one 640 m box per gallery chip, all as plain columnar JSON; chips travel
as two lossless WebP atlases of the stored 8-bit codes (R, G, B and NIR, SWIR-1, SWIR-2), which
the browser decodes to reflectance itself.

in : results/*.json, data/interim/*.parquet, chips.npz
out: site/data/{summary,plants,eval,timeline,gallery}.json, site/data/gallery_{rgb,nss}.webp
"""

import numpy as np
import pandas as pd
from PIL import Image
from shapely import wkt

from sat2emissions.config import (
    AOI_M,
    BANDS,
    CHIP_PX,
    CROP_PX,
    SOLAR_IRRADIANCE,
    TCI_SAT_REFLECTANCE,
    TEST_YEAR,
)
from sat2emissions.utils import get_logger, read_json, script_args, write_json

log = get_logger("08_export_site")
EPOCH = pd.Timestamp("2016-01-01")
ATLAS_COLS = 12
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def r(v, d=3):
    return None if v is None or pd.isna(v) or not np.isfinite(float(v)) else round(float(v), d)


def col(values, d=3):
    return [r(v, d) for v in values]


def days(t: pd.Series) -> list[int]:
    return ((pd.to_datetime(t).dt.tz_localize(None) - EPOCH).dt.days).astype(int).tolist()


def box5(v: pd.Series) -> list[float] | None:
    v = v.dropna()
    return col(np.percentile(v, [5, 25, 50, 75, 95]), 3) if len(v) else None


def pick_gallery(img: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Up to one plume-on and one plume-off chip per plant: six bands, low cloud, scored."""
    rng = np.random.default_rng(seed)
    ok = img[img["kept"] & img["has_nir"] & img["scored"] & (img["cloud_cover"] <= 10)]
    rows = []
    for _, g in ok.groupby("plant"):
        for on in (1, 0):
            h = g[g["label_on"] == on]
            if len(h):
                rows.append(h.iloc[int(rng.integers(len(h)))])
        if len(rows) and (g["label_on"] == 0).sum() == 0 and (g["label_on"] == 1).sum() > 1:
            h = g[(g["label_on"] == 1) & ~g["img"].isin([x["img"] for x in rows])]
            rows.append(h.iloc[int(rng.integers(len(h)))])
    return pd.DataFrame(rows).reset_index(drop=True)


def atlas(chips: np.ndarray, half: slice) -> Image.Image:
    n = len(chips)
    rows = int(np.ceil(n / ATLAS_COLS))
    a = np.zeros((rows * CHIP_PX, ATLAS_COLS * CHIP_PX, 3), np.uint8)
    for i, c in enumerate(chips):
        y, x = divmod(i, ATLAS_COLS)
        a[y * CHIP_PX : (y + 1) * CHIP_PX, x * CHIP_PX : (x + 1) * CHIP_PX] = c[half].transpose(1, 2, 0)
    return Image.fromarray(a)


def box(geom_wkt: str) -> list[list[float]]:
    g = wkt.loads(geom_wkt)
    return [[round(x, 6), round(y, 6)] for x, y in list(g.exterior.coords)[:4]]


def main():
    paths, args = script_args(__doc__)
    out = paths.site_data
    img = pd.read_parquet(paths.images)
    plants = pd.read_parquet(paths.plants)
    chips = np.load(paths.chips)["chips"]
    res = {
        k: read_json(paths.result(k))
        for k in ("labels", "imagery", "spectral", "stage1", "stage2", "emissions")
    }
    for k in ("train_retrained", "train_retrained_rgb", "train_crossfit"):
        if paths.result(k).exists():
            res[k] = read_json(paths.result(k))

    # -- plants and towers -------------------------------------------------------------------
    kept = img[img["kept"]]
    stats = kept.groupby("plant").agg(
        n_images=("img", "size"), on_rate=("label_on", "mean"), n_labelled=("cf_corrected", "count")
    )
    plants = plants.join(stats, on="plant").sort_values(["country", "name"]).reset_index(drop=True)
    pidx = {p: i for i, p in enumerate(plants["plant"])}
    towers = (
        img.groupby("facility_id")
        .agg(lon=("lon", "first"), lat=("lat", "first"), plant=("plant", "first"), n=("kept", "sum"))
        .reset_index()
    )
    write_json(
        {
            "n": len(plants),
            "key": plants["plant"].tolist(),
            "name": plants["name"].tolist(),
            "country": plants["country"].tolist(),
            "lon": col(plants["lon"], 5),
            "lat": col(plants["lat"], 5),
            "n_towers": plants["n_towers"].astype(int).tolist(),
            "n_images": plants["n_images"].fillna(0).astype(int).tolist(),
            "on_rate": col(plants["on_rate"], 3),
            "n_labelled": plants["n_labelled"].fillna(0).astype(int).tolist(),
            "cap_epa": col(plants["cap_epa"], 1),
            "cap_published": col(plants["cap_published"], 1),
            "towers": {
                "id": towers["facility_id"].tolist(),
                "plant": [pidx[p] for p in towers["plant"]],
                "lon": col(towers["lon"], 5),
                "lat": col(towers["lat"], 5),
                "n": towers["n"].astype(int).tolist(),
            },
        },
        out / "plants.json",
        compact=True,
    )

    # -- stage-1 test soundings and the logged rows -----------------------------------------------
    t = pd.read_parquet(paths.interim / "stage1_test_soundings.parquet")
    pred = pd.read_parquet(paths.champion_predictions)
    logged = pred[pred["data_set"] == "test"]
    ev = {
        "n": len(t),
        "plant": [pidx[p] for p in t["plant"]],
        "on": t["label_on"].astype(int).tolist(),
        "cf_pub": col(t["cf_published"]),
        "cf_cor": col(t["cf_corrected"]),
        "p_on": col(t["p_on_champion"]),
        "p_cf": col(t["p_cf_champion"]),
        "p_on_hist": col(t["p_on_history"]),
        "p_cf_hist": col(t["p_cf_history_published"]),
        "p_on_spec": col(t["p_on_spec"]),
        "p_cf_spec": col(t["p_cf_spec_published"]),
        "logged": {
            "y": logged["target"].astype(int).tolist(),
            "p": col(logged["p_on"]),
            "yr": col(logged["regression_target"]),
            "pr": col(logged["p_cf"].clip(0, 1)),
        },
    }
    if "p_on_retrained" in t:
        ev["p_on_re"], ev["p_cf_re"] = col(t["p_on_retrained"]), col(t["p_cf_retrained"])
    write_json(ev, out / "eval.json", compact=True)

    # -- plant timelines (US) ------------------------------------------------------------------------
    daily = pd.read_parquet(paths.daily)
    s2 = pd.read_parquet(paths.interim / "stage2_predictions.parquet")
    s2_var = "oos_2020_corrected"  # known plants; the cross-fitted estimates go in c_* when present
    tl = []
    for p in plants[plants["epa_id"].notna()].itertuples():
        d = daily[daily["epa_id"] == int(p.epa_id)].copy()
        d["cf_best"] = d["cf_daily_campd"].fillna(d["cf_daily"])
        d["cf30_best"] = d["cf30_campd"].fillna(d["cf30"])
        d = d[(d["date"] >= "2017-01-01") & (d["date"] <= "2020-12-31")].dropna(subset=["cf_best"])
        snd = (
            kept[kept["plant"] == p.plant]
            .groupby("t")
            .agg(
                p_cf=("p_cf", "mean"),
                p_on=("p_on", "mean"),
                cf=("cf_corrected", "first"),
                cf_pub=("cf_published", "first"),
                on=("label_on", "first"),
                split=("split", "first"),
            )
            .reset_index()
        )
        q = s2[(s2["variant"] == s2_var) & (s2["plant"] == p.plant)]
        qc = s2[(s2["variant"] == "crossfit") & (s2["plant"] == p.plant)]
        tl.append(
            {
                "plant": pidx[p.plant],
                "day": days(d["date"]),
                "cf": [None if pd.isna(v) else int(round(100 * v)) for v in d["cf_best"]],
                "cf30": [None if pd.isna(v) else int(round(100 * v)) for v in d["cf30_best"]],
                "s_day": days(snd["t"]),
                "s_pcf": col(snd["p_cf"], 2),
                "s_pon": col(snd["p_on"], 2),
                "s_cf": col(snd["cf"], 2),
                "s_cfpub": col(snd["cf_pub"], 2),
                "s_on": snd["on"].astype(int).tolist(),
                "s_split": [SPLIT_CODE[s] for s in snd["split"]],
                "a_day": days(q["date"]),
                "a_pred": col(q["pred"], 3),
                "a_y": col(q["y"], 3),
                "c_day": days(qc["date"]),
                "c_pred": col(qc["pred"], 3),
                "c_y": col(qc["y"], 3),
                # label distribution of the plant's images (5th, 25th, 50th, 75th, 95th percentile)
                "box_pub": box5(kept.loc[kept["plant"] == p.plant, "cf_published"]),
                "box_cor": box5(kept.loc[kept["plant"] == p.plant, "cf_corrected"]),
            }
        )
    write_json(
        {"epoch": str(EPOCH.date()), "stage2_variant": s2_var, "plants": tl},
        out / "timeline.json",
        compact=True,
    )

    # -- chip gallery ----------------------------------------------------------------------------------
    gal = pick_gallery(img)
    sel = chips[gal["img"].to_numpy()]
    atlas(sel, slice(0, 3)).save(out / "gallery_rgb.webp", "WEBP", lossless=True, quality=100, method=6)
    atlas(sel, slice(3, 6)).save(out / "gallery_nss.webp", "WEBP", lossless=True, quality=100, method=6)
    write_json(
        {
            "n": len(gal),
            "cols": ATLAS_COLS,
            "px": CHIP_PX,
            "crop": CROP_PX,
            "plant": [pidx[p] for p in gal["plant"]],
            "tower": gal["facility_id"].astype(int).tolist(),
            "day": days(gal["t"]),
            "time": [ts.strftime("%Y-%m-%d %H:%M UTC") for ts in gal["t"]],
            "tile": gal["tile"].tolist(),
            "cloud": col(gal["cloud_cover"], 1),
            "on": gal["label_on"].astype(int).tolist(),
            "split": gal["split"].tolist(),
            "p_on": col(gal["p_on"]),
            "p_cf": col(gal["p_cf"]),
            "cf": col(gal["cf_corrected"]),
            "box": [box(g) for g in gal["geometry"]],
        },
        out / "gallery.json",
        compact=True,
    )

    # -- summary: everything else the page quotes ------------------------------------------------------------
    summary = {
        "config": {
            "test_year": TEST_YEAR,
            "chip_px": CHIP_PX,
            "crop_px": CROP_PX,
            "aoi_m": AOI_M,
            "tci_sat": TCI_SAT_REFLECTANCE,
            "bands": list(BANDS),
            "solar_irradiance": SOLAR_IRRADIANCE,
        },
        **res,
    }
    summary["stage1"].pop("per_plant_retrained", None)
    write_json(summary, out / "summary.json", compact=True)
    sizes = {f.name: f.stat().st_size for f in sorted(out.iterdir()) if f.is_file()}
    log.info(
        "site/data: %s (total %.0f KB)",
        {k: f"{v / 1024:.0f} KB" for k, v in sizes.items()},
        sum(sizes.values()) / 1024,
    )


if __name__ == "__main__":
    main()
