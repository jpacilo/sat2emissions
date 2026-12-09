"""02 - What is in the chips: saturation, spectra, registration, features, radiometry.

* How often the 8-bit true-colour image clips (it saturates at a reflectance of 0.25, below
  the brightness of a plume), and what the unclipped NIR band says those pixels really were.
* Mean reflectance spectra of plume-like and other pixels, for on and off soundings.
* Registration between the RGB half (native TCI grid, cropped) and the NIR/SWIR half
  (bilinear resample of the same box), by phase correlation of gradient magnitudes.
* The chip features of the spectral baseline (scripts/03).
* The Planck crossover temperatures behind the "SWIR sees heat" claim.

in : data/interim/images.parquet, chips.npz
out: data/interim/chip_features.parquet, results/imagery.json
"""

import numpy as np
import pandas as pd

from sat2emissions.config import BANDS, SOLAR_IRRADIANCE
from sat2emissions.features import FEATURES, chip_features
from sat2emissions.imagery import centre_crop, chip_reflectance, phase_shift, plume_mask
from sat2emissions.physics import crossover_temperature, planck, reflected
from sat2emissions.utils import get_logger, script_args, should_skip, write_json

log = get_logger("02_imagery")


def grad_mag(x: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(x.astype(float))
    return np.hypot(gx, gy)


def summarise(v) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
    }


def main():
    paths, args = script_args(__doc__)
    out_feat = paths.interim / "chip_features.parquet"
    if should_skip([out_feat, paths.result("imagery")], args.force, log):
        return
    img = pd.read_parquet(paths.images)
    chips = np.load(paths.chips)["chips"]
    kept = img[img["kept"]].copy()
    idx = kept["img"].to_numpy()

    # -- features --------------------------------------------------------------------------
    feats = np.stack([chip_features(chips[i], bool(h)) for i, h in zip(idx, kept["has_nir"], strict=True)])
    fdf = pd.DataFrame(feats, columns=FEATURES)
    fdf.insert(0, "img", idx)
    fdf.to_parquet(out_feat, index=False)

    # -- saturation and spectra (chips with all six bands) ---------------------------------
    six = kept[kept["has_nir"]]
    sat_px, sat_nir, sig = [], [], {k: [] for k in ("plume_on", "plume_off", "other_on", "other_off")}
    plume_sat_share = []
    for i, on in zip(six["img"], six["label_on"], strict=True):
        c = centre_crop(chips[i])
        rho = chip_reflectance(c)
        sat = (c[:3] == 255).any(axis=0)
        sat_px.append(sat.mean())
        if sat.any():
            sat_nir.append(np.median(rho[3][sat]))
        m = plume_mask(rho)
        tag = "on" if on else "off"
        if m.any():
            sig[f"plume_{tag}"].append(np.nanmean(rho[:, m], axis=1))
            plume_sat_share.append(sat[m].mean())
        if (~m).any():
            sig[f"other_{tag}"].append(np.nanmean(rho[:, ~m], axis=1))
    sat_px = np.asarray(sat_px)
    on = six["label_on"].to_numpy().astype(bool)
    spectra = {k: (np.mean(v, axis=0).tolist() if v else None) for k, v in sig.items()}
    spectra_n = {k: len(v) for k, v in sig.items()}

    # -- registration -------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    sample = rng.choice(six["img"].to_numpy(), size=min(1500, len(six)), replace=False)
    shifts = {"red_nir": [], "nir_swir1": [], "swir1_swir2": []}
    for i in sample:
        rho = chip_reflectance(chips[i])
        shifts["red_nir"].append(phase_shift(grad_mag(rho[0]), grad_mag(rho[3])))
        shifts["nir_swir1"].append(phase_shift(grad_mag(rho[3]), grad_mag(rho[4])))
        shifts["swir1_swir2"].append(phase_shift(grad_mag(rho[4]), grad_mag(rho[5])))
    reg = {}
    for k, v in shifts.items():
        v = np.asarray(v)
        mag = np.hypot(v[:, 0], v[:, 1])
        reg[k] = {
            "dy_median": float(np.median(v[:, 0])),
            "dx_median": float(np.median(v[:, 1])),
            "mag_median": float(np.median(mag)),
            "share_over_half_px": float((mag > 0.5).mean()),
            "share_over_1px": float((mag > 1.0).mean()),
            "n": int(len(v)),
        }

    # -- radiometry ----------------------------------------------------------------------------
    zen = 40.0
    bands = {b["band"]: b for b in BANDS}
    rad = {}
    for b in ("B11", "B12"):
        lam = bands[b]["nm"] / 1000
        e = SOLAR_IRRADIANCE[b]
        rad[b] = {
            "wavelength_um": lam,
            "e_sun": e,
            "reflected_rho_0_2": reflected(0.2, e, zen),
            "emitted_320K": float(planck(lam, 320.0)),
            "emitted_420K": float(planck(lam, 420.0)),
            "ratio_320K": float(planck(lam, 320.0) / reflected(0.2, e, zen)),
            "crossover_K_rho_0_2": crossover_temperature(lam, 0.2, e, zen),
            "crossover_K_rho_0_05": crossover_temperature(lam, 0.05, e, zen),
        }

    by_country_nir = img[img["kept"]].groupby("country")["has_nir"].mean().to_dict()
    res = {
        "n_kept": int(len(kept)),
        "n_six_band": int(len(six)),
        "share_six_band": float(len(six) / len(kept)),
        "six_band_by_country": by_country_nir,
        "tci_sat_reflectance": 0.25,
        "saturation": {
            "pixel_share_on": float(sat_px[on].mean()),
            "pixel_share_off": float(sat_px[~on].mean()),
            "chips_with_1pct_on": float((sat_px[on] > 0.01).mean()),
            "chips_with_1pct_off": float((sat_px[~on] > 0.01).mean()),
            "nir_at_saturated": summarise(sat_nir),
            "plume_pixels_saturated": float(np.mean(plume_sat_share)) if plume_sat_share else None,
            "nir_max_code_share": float(np.mean([(chips[i, 3] >= 254).mean() for i in six["img"]])),
        },
        "spectra": {
            "bands": [b["band"] for b in BANDS],
            "nm": [b["nm"] for b in BANDS],
            "mean": spectra,
            "n_chips": spectra_n,
        },
        "registration": reg,
        "radiometry": {"sun_zenith_deg": zen, "bands": rad},
        "features_by_label": fdf.assign(on=kept["label_on"].to_numpy())
        .groupby("on")[list(FEATURES)]
        .mean()
        .to_dict(),
    }
    write_json(res, paths.result("imagery"))
    log.info(
        "saturation on %.3f off %.3f; plume pixels saturated %.2f; NIR at saturated %s",
        res["saturation"]["pixel_share_on"],
        res["saturation"]["pixel_share_off"],
        res["saturation"]["plume_pixels_saturated"] or -1,
        res["saturation"]["nir_at_saturated"],
    )
    log.info("registration %s", reg)
    log.info("crossover K %s", {b: round(v["crossover_K_rho_0_2"]) for b, v in rad.items()})


if __name__ == "__main__":
    main()
