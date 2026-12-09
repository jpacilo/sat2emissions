"""Sentinel-2 chips: file names, decoding to reflectance, quality filters, indices.

Every chip is a 640 m box around one cooling tower. RGB comes from the L2A true-colour
image (TCI.tif, 8-bit, saturating); NIR and SWIR were read by the seed from the 16-bit band
files and stored as 8-bit after a linear scale. The two halves are therefore coded
differently, and decoding both to surface reflectance puts them on one scale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from shapely import wkt

from sat2emissions.config import (
    CHIP_PX,
    CROP_PX,
    MAX_BRIGHT_MEAN,
    MAX_DARK_FRAC,
    NIR_SWIR_SCALE,
    TCI_SAT_REFLECTANCE,
)

# -- files -----------------------------------------------------------------------------------


def chip_stem(tile: str, geometry_wkt: str) -> tuple[str, str]:
    """Return the (lon, lat) strings the seed used in chip file names: the polygon centroid's repr."""
    c = wkt.loads(geometry_wkt).centroid
    return f"{c.x}", f"{c.y}"


def chip_files(tile: str, geometry_wkt: str, rgb_dir: Path, nir_dir: Path) -> tuple[Path, Path]:
    lon, lat = chip_stem(tile, geometry_wkt)
    return (
        rgb_dir / f"{tile}_TCI_{lon}_{lat}_{CHIP_PX}.npy",
        nir_dir / f"{tile}_nir_swir_{lon}_{lat}_{CHIP_PX}.npy",
    )


# -- decoding ----------------------------------------------------------------------------------


def tci_to_reflectance(q: np.ndarray, sat: float = TCI_SAT_REFLECTANCE) -> np.ndarray:
    """Invert the TCI coding q = 1 + 254 * min(rho / sat, 1); q = 0 is no data (NaN).

    A saturated value (255) only says rho >= sat: the decoded value is a lower bound.
    """
    q = np.asarray(q, dtype=np.float32)
    rho = sat * (q - 1.0) / 254.0
    return np.where(q == 0, np.nan, np.clip(rho, 0.0, None))


def nir_swir_to_reflectance(q: np.ndarray) -> np.ndarray:
    """Invert q = floor(255 * min(rho, 1)): the midpoint of the bin, (q + 1/2) / 255."""
    return (np.asarray(q, dtype=np.float32) + 0.5) / NIR_SWIR_SCALE


def chip_reflectance(chip: np.ndarray) -> np.ndarray:
    """(6, H, W) uint8 chip in model order (R, G, B, NIR, SWIR1, SWIR2) -> float reflectance."""
    out = np.empty(chip.shape, dtype=np.float32)
    out[:3] = tci_to_reflectance(chip[:3])
    out[3:] = nir_swir_to_reflectance(chip[3:])
    return out


# -- quality filters (as in the seed's dataset class) -----------------------------------------


def too_dark(rgb: np.ndarray, max_frac: float = MAX_DARK_FRAC) -> bool:
    """More than ``max_frac`` of RGB values are <= 1 (TCI no-data is 0)."""
    return float((rgb <= 1).mean()) > max_frac


def too_bright(rgb: np.ndarray, max_mean: float = MAX_BRIGHT_MEAN) -> bool:
    """Mean RGB value above ``max_mean`` (mostly cloud or snow)."""
    return float(rgb.mean()) > max_mean


def centre_crop(x: np.ndarray, size: int = CROP_PX) -> np.ndarray:
    h, w = x.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return x[..., top : top + size, left : left + size]


# -- spectral indices --------------------------------------------------------------------------


def nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised difference (a - b) / (a + b), NaN where both are zero."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (a - b) / s, np.nan)


def plume_mask(
    rho: np.ndarray, bright: float = 0.2, chroma: float = 0.25, swir_drop: float = 0.03
) -> np.ndarray:
    """Pixels that look like condensed water: bright and white in the visible, and darker in
    SWIR-1 than in NIR (liquid water absorbs near 1.6 um; bare ground and roofs do the opposite).

    ``rho`` is (6, H, W) reflectance. ``chroma`` bounds (max - min) / mean over R, G, B. There is
    no NIR-vs-red test: the TCI clips plumes at 0.25, so their red is a lower bound and an
    NDVI computed from it is biased upwards exactly where it matters. Defaults are the page's
    starting values.
    """
    rgb = np.nan_to_num(rho[:3])
    vis = rgb.mean(axis=0)
    white = (rgb.max(axis=0) - rgb.min(axis=0)) < chroma * np.maximum(vis, 1e-6)
    return (vis >= bright) & white & ((rho[3] - rho[4]) >= swir_drop)


# -- registration between the two halves --------------------------------------------------------


def phase_shift(a: np.ndarray, b: np.ndarray, upsample: int = 10) -> tuple[float, float]:
    """Sub-pixel translation (dy, dx) that best aligns ``b`` to ``a`` (phase correlation).

    The peak of the normalised cross-power spectrum's inverse transform gives the integer
    shift; a parabola through the peak and its neighbours refines it.
    """
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    a = (a - a.mean()) * np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    b = (b - b.mean()) * np.hanning(b.shape[0])[:, None] * np.hanning(b.shape[1])[None, :]
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-12
    c = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape

    def refine(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if d == 0 else 0.5 * (cm - cp) / d

    dy = iy + refine(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    dx = ix + refine(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    return float(dy), float(dx)
