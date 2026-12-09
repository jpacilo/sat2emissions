"""Stage-1 inputs: decoded chips in memory, labels, splits and cross-fitting folds.

The whole kept dataset (about 6,000 chips of 6 x 52 x 52 reflectances) is about 400 MB as
float32, so it is decoded once and held in memory; no data loader workers are needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sat2emissions.config import BANDS, CROP_PX, SEED
from sat2emissions.imagery import centre_crop, chip_reflectance

BAND_INDEX = {b["band"]: i for i, b in enumerate(BANDS)}


def to_inputs(chips: np.ndarray, has_nir: np.ndarray, bands: tuple[str, ...]) -> np.ndarray:
    """uint8 (N, 6, 64, 64) -> float32 reflectance (N, len(bands), 52, 52).

    Chips without the NIR/SWIR half get zeros there, as in the seed (1.4% of kept images).
    TCI no-data (code 0) becomes 0.
    """
    out = np.empty((len(chips), len(bands), CROP_PX, CROP_PX), dtype=np.float32)
    sel = [BAND_INDEX[b] for b in bands]
    for i, c in enumerate(chips):
        rho = np.nan_to_num(centre_crop(chip_reflectance(c)))
        if not has_nir[i]:
            rho[3:] = 0.0
        out[i] = rho[sel]
    return out


def crossfit_folds(images: pd.DataFrame, k: int = 4, seed: int = SEED) -> pd.Series:
    """Plant-grouped folds: the 16 labelled US plants are dealt evenly over k folds, every
    other plant is assigned at random. Returns the fold of each row."""
    rng = np.random.default_rng(seed)
    us = sorted(images.loc[images["epa_id"].notna(), "plant"].unique())
    rest = sorted(set(images["plant"]) - set(us))
    fold = {}
    for i, p in enumerate(rng.permutation(us)):
        fold[p] = i % k
    for p in rest:
        fold[p] = int(rng.integers(k))
    return images["plant"].map(fold)


def val_facilities(images: pd.DataFrame, frac: float = 0.2, seed: int = SEED) -> set:
    """A random fifth of the towers, for early stopping inside a cross-fitting fold."""
    rng = np.random.default_rng(seed)
    fac = np.array(sorted(images["facility_id"].unique()))
    return set(rng.choice(fac, size=max(1, int(round(frac * len(fac)))), replace=False).tolist())
