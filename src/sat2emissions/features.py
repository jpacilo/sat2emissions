"""Hand-made spectral features of a chip, for a transparent baseline.

Each feature summarises the 52 x 52 centre crop the CNN sees, in surface reflectance, and
each has a physical reading: how much of the crop is bright, white, spectrally flat from
visible to NIR (no vegetation) and darker in SWIR than NIR (liquid water), which is what a
condensed plume looks like.
"""

from __future__ import annotations

import numpy as np

from sat2emissions.imagery import centre_crop, chip_reflectance, nd, plume_mask

FEATURES = (
    "plume_frac",  # share of crop pixels passing the plume rule
    "sat_frac",  # share of crop pixels with a saturated TCI channel (rho >= 0.25)
    "vis_mean",  # mean visible reflectance
    "vis_p90",  # 90th percentile of visible reflectance
    "vis_std",  # spatial standard deviation of visible reflectance
    "ndvi_mean",
    "nir_minus_swir1",  # mean NIR - SWIR-1 (positive for water droplets and vegetation)
    "swir1_over_vis",  # mean SWIR-1 / visible (low for clouds and plumes, high for bare ground)
    "centre_vis",  # mean visible reflectance in the central 16 x 16 (the tower)
)


def chip_features(chip: np.ndarray, has_nir: bool = True) -> np.ndarray:
    """Feature vector for one (6, 64, 64) uint8 chip; NIR/SWIR features are NaN without NIR."""
    rho = centre_crop(chip_reflectance(chip))
    q = centre_crop(chip[:3])
    vis = rho[:3].mean(axis=0)
    out = {
        "sat_frac": float((q == 255).any(axis=0).mean()),
        "vis_mean": float(np.nanmean(vis)),
        "vis_p90": float(np.nanpercentile(vis, 90)),
        "vis_std": float(np.nanstd(vis)),
        "centre_vis": float(np.nanmean(centre_crop(vis, 16))),
    }
    if has_nir:
        out["plume_frac"] = float(plume_mask(rho).mean())
        out["ndvi_mean"] = float(np.nanmean(nd(rho[3], rho[0])))
        out["nir_minus_swir1"] = float(np.mean(rho[3] - rho[4]))
        out["swir1_over_vis"] = float(np.mean(rho[4]) / max(np.nanmean(vis), 1e-6))
    else:
        out.update(plume_frac=np.nan, ndvi_mean=np.nan, nir_minus_swir1=np.nan, swir1_over_vis=np.nan)
    return np.array([out[f] for f in FEATURES], dtype=np.float64)
