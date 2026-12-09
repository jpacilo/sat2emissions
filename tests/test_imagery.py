"""Chip decoding, the plume rule, cropping and registration."""

import numpy as np
import pytest

from sat2emissions.imagery import (
    centre_crop,
    chip_reflectance,
    nir_swir_to_reflectance,
    phase_shift,
    plume_mask,
    tci_to_reflectance,
)


def tci_encode(rho):
    return np.where(np.isnan(rho), 0, np.rint(1 + 254 * np.minimum(rho / 0.25, 1))).astype(np.uint8)


def test_tci_round_trip_below_saturation_and_lower_bound_above():
    rho = np.linspace(0, 0.25, 200)
    back = tci_to_reflectance(tci_encode(rho))
    assert np.max(np.abs(back - rho)) <= 0.25 / 254 / 2 + 1e-9
    assert tci_to_reflectance(tci_encode(np.array([0.6])))[0] == pytest.approx(0.25)  # clipped: a lower bound
    assert np.isnan(tci_to_reflectance(np.array([0]))[0])  # no data


def test_nir_swir_decodes_to_bin_midpoint():
    rho = np.random.default_rng(0).uniform(0, 1, 1000)
    q = np.floor(255 * rho).astype(np.uint8)
    err = nir_swir_to_reflectance(q) - rho
    assert np.max(np.abs(err)) <= 0.5 / 255 + 1e-9
    assert abs(err.mean()) < 1e-3  # unbiased, unlike q / 255


def test_plume_rule_on_synthetic_pixels():
    # columns: plume (bright, white, darker in SWIR), white roof (bright in SWIR), vegetation
    rgb = [[0.25, 0.25, 0.04], [0.25, 0.25, 0.06], [0.24, 0.24, 0.03]]
    ir = [[0.45, 0.30, 0.35], [0.30, 0.36, 0.18], [0.25, 0.30, 0.09]]
    rho = np.array(rgb + ir, float)[:, None, :]
    assert plume_mask(rho)[0].tolist() == [True, False, False]


def test_chip_reflectance_bands():
    chip = np.zeros((6, 4, 4), np.uint8)
    chip[:3] = 255
    chip[3:] = 127
    r = chip_reflectance(chip)
    np.testing.assert_allclose(r[:3], 0.25)
    np.testing.assert_allclose(r[3:], 127.5 / 255)


def test_centre_crop_is_centred():
    x = np.arange(64 * 64).reshape(64, 64)
    c = centre_crop(x, 52)
    assert c.shape == (52, 52) and c[0, 0] == x[6, 6]


@pytest.mark.parametrize("dy,dx", [(2, 3), (-1, 4), (0, -5)])
def test_phase_shift_recovers_integer_translation(dy, dx):
    rng = np.random.default_rng(1)
    a = np.cumsum(np.cumsum(rng.normal(size=(64, 64)), 0), 1)  # smooth, texture at all scales
    b = np.roll(a, (dy, dx), axis=(0, 1))
    sy, sx = phase_shift(a, b)
    assert (round(sy), round(sx)) == (-dy, -dx)
