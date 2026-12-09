"""Radiometry: what Sentinel-2's SWIR bands can and cannot see at a cooling tower.

At-sensor radiance in a reflective band is mostly reflected sunlight,

    L_refl = rho * E_sun * cos(theta_s) / pi,

and any warm surface adds its own thermal emission, eps * B_lambda(T), with Planck's law

    B_lambda(T) = 2 h c^2 / lambda^5 / (exp(h c / (lambda k T)) - 1).

At 1.6 and 2.2 um the emitted term only rivals the reflected one above several hundred
kelvin (flares, furnaces, lava), far hotter than a plume (~300-330 K) or a stack's flue gas.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

H = 6.62607015e-34  # J s
C = 2.99792458e8  # m / s
K = 1.380649e-23  # J / K


def planck(wavelength_um: float | np.ndarray, temp_k: float | np.ndarray) -> np.ndarray:
    """Spectral radiance B_lambda(T) in W m^-2 sr^-1 um^-1."""
    lam = np.asarray(wavelength_um, float) * 1e-6
    t = np.asarray(temp_k, float)
    with np.errstate(over="ignore"):
        b = 2 * H * C**2 / lam**5 / np.expm1(H * C / (lam * K * t))
    return b * 1e-6  # per metre -> per micrometre


def reflected(rho: float, e_sun: float, sun_zenith_deg: float) -> float:
    """Reflected-sunlight radiance (W m^-2 sr^-1 um^-1), ignoring the atmosphere."""
    return rho * e_sun * np.cos(np.radians(sun_zenith_deg)) / np.pi


def crossover_temperature(
    wavelength_um: float, rho: float, e_sun: float, sun_zenith_deg: float, emissivity: float = 1.0
) -> float:
    """Temperature at which emission equals reflected sunlight in a band."""
    target = reflected(rho, e_sun, sun_zenith_deg)
    return float(brentq(lambda t: emissivity * planck(wavelength_um, t) - target, 200.0, 5000.0))
