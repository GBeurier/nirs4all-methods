# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Size and position of the changes made by the augmenters."""

import numpy as np
import pytest

from n4m import roles

AXIS = np.arange(900.0, 2401.0)


def band(center, sd):
    return np.exp(-0.5 * ((AXIS - center) / sd) ** 2)[None]


def position_and_width(row):
    weight = row.ravel() / row.sum()
    center = weight @ AXIS
    return center, np.sqrt(weight @ (AXIS - center) ** 2)


def test_temperature_widens_a_band_by_the_declared_factor():
    # The CH region 1650-1780 nm overlaps no other: a band of 130 / 4 nm widens by
    # 0.08 % per degree, and a narrower one receives the same variance.
    row = band(1715, 5)
    role = roles.Temperature(temperature_delta=20, enable_shift=False, enable_intensity=False)
    _, before = position_and_width(row)
    _, after = position_and_width(role.augment(row, axis=AXIS))
    added = (130 / 4) ** 2 * ((1 + 20 * 0.0008) ** 2 - 1)
    assert after**2 - before**2 == pytest.approx(added, rel=1e-3)


def test_overlapping_temperature_regions_share_their_shift():
    role = roles.Temperature(temperature_delta=10, enable_intensity=False)
    center, _ = position_and_width(role.augment(band(1470, 5), axis=AXIS))
    assert center - 1470 == pytest.approx(-10 * (0.30 + 0.35) / 2, abs=0.1)


def test_moisture_moves_the_water_bands_with_the_water_activity():
    row = band(1435, 10)
    moved = [
        position_and_width(roles.Moisture(water_activity_delta=d).augment(row, axis=AXIS))[0]
        for d in (-0.5, 0.0, 0.5)
    ]
    assert moved[1] == pytest.approx(1435, abs=1e-9)
    assert moved[0] > 1435 > moved[2]


@pytest.mark.parametrize("unit", [2.0**-7, 2.0**7])
def test_rotate_translate_follows_the_unit_and_the_origin(unit):
    x = 1 + 0.3 * np.sin(np.linspace(0, 6, 200))[None] * np.linspace(0.8, 1.2, 5)[:, None]
    role = roles.RotateTranslate(seed=1)
    change = role.augment(x) - x
    np.testing.assert_allclose(role.augment(unit * x) - unit * x, unit * change, rtol=1e-9)
    np.testing.assert_allclose(role.augment(x - 4) - (x - 4), change, rtol=1e-9)


@pytest.mark.parametrize("width", [1, 5, 6, 7])
def test_band_mask_has_the_requested_width(width):
    role = roles.BandMask(n_bands_lo=1, n_bands_hi=1, bw_lo=width, bw_hi=width + 1, seed=3)
    assert (role.augment(np.ones((1, 200))) == 0).sum() == width


def test_dead_bands_reach_both_ends_alike():
    x = np.zeros((20000, 60))
    hit = (roles.DeadBand(probability=1.0, seed=1).augment(x) != 0).mean(axis=0)
    np.testing.assert_allclose(hit[:3], hit[:-4:-1], atol=0.01)


@pytest.mark.parametrize("low", [0.9, 1.1])
def test_emsc_offsets_are_centred_for_any_range_of_gains(low):
    role = roles.EMSCDistort(
        mult_low=low, mult_high=low + 0.2, polynomial_strength=0.0, seed=1
    )
    offsets = role.augment(np.zeros((20000, 5)), axis=np.linspace(1100, 2500, 5))[:, 0]
    assert abs(offsets.mean()) < 1e-3


def test_broadening_does_not_depend_on_the_direction_of_the_axis():
    row, role = band(1700, 30), roles.InstrumentBroaden(fwhm=60.0)
    np.testing.assert_allclose(
        role.augment(row[:, ::-1], axis=AXIS[::-1])[:, ::-1],
        role.augment(row, axis=AXIS),
        rtol=1e-12,
    )


def test_no_stray_light_changes_nothing():
    x = np.array([[-0.2, -0.05, 0.1, 1.0, 12.0]])
    role = roles.StrayLight(stray_light_fraction=0.0, include_peak_truncation=False)
    np.testing.assert_array_equal(role.augment(x), x)


def test_spline_smoothing_meets_its_limit_on_noise():
    rng = np.random.default_rng(0)
    x = np.sin(np.linspace(0, 6, 175)) + rng.standard_normal((400, 175))
    change = roles.SplineSmoothing().augment(x) - x
    assert (change**2).sum(axis=1).max() <= 1.01 / 175
