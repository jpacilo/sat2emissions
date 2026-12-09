"""Planck emission against reflected sunlight in Sentinel-2's SWIR bands."""

import pytest

from sat2emissions.config import SOLAR_IRRADIANCE
from sat2emissions.physics import crossover_temperature, planck, reflected


def test_planck_matches_a_known_value():
    # Blackbody at 1000 K, 2.2 um: about 1.86e3 W m^-2 sr^-1 um^-1... checked against 2hc^2/l^5 / (e^x - 1).
    import math

    h, c, k, lam = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 2.2e-6
    expect = 2 * h * c**2 / lam**5 / math.expm1(h * c / (lam * k * 1000)) * 1e-6
    assert planck(2.2, 1000) == pytest.approx(expect, rel=1e-9)


def test_crossover_temperatures_quoted_on_the_page():
    t11 = crossover_temperature(1.61, 0.2, SOLAR_IRRADIANCE["B11"], 40)
    t12 = crossover_temperature(2.19, 0.2, SOLAR_IRRADIANCE["B12"], 40)
    assert t11 == pytest.approx(651, abs=1) and t12 == pytest.approx(496, abs=1)
    assert planck(2.19, t12) == pytest.approx(reflected(0.2, SOLAR_IRRADIANCE["B12"], 40), rel=1e-6)


def test_a_plume_is_invisible_in_emission():
    assert planck(2.19, 320) / reflected(0.2, SOLAR_IRRADIANCE["B12"], 40) < 1e-3
