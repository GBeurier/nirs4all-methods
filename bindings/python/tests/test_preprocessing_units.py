# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Preprocessing does not depend on the unit or the origin of the spectra."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError

RNG = np.random.default_rng(5)
X = 1 + RNG.random((12, 65))
Y = X[:, 0] + 0.1 * X[:, 1]


@pytest.mark.parametrize("unit", [1e-8, 1e8])
@pytest.mark.parametrize(
    "method, scales",
    [
        (roles.PiecewiseSNV(), False),
        (roles.WeightedSNV(), False),
        (roles.CorrelationWeightedSNV(), False),
        (roles.PiecewiseMSC(), True),
        (roles.LocalizedMSC(), True),
        (roles.AreaNormalization(), False),
        (roles.OSC(scale=False), True),
        (roles.OSC(), True),
    ],
)
def test_change_of_unit(method, scales, unit):
    expected = method.fit(X, Y).transform(X) * (unit if scales else 1.0)
    got = method.fit(unit * X, Y).transform(unit * X)
    np.testing.assert_allclose(
        got, expected, rtol=1e-7, atol=1e-9 * np.abs(expected).max()
    )


@pytest.mark.parametrize("method", [roles.PiecewiseMSC(), roles.LocalizedMSC()])
def test_msc_window_without_slope_returns_the_reference_mean(method):
    train = X[:, :64].copy()
    train[:, 32:] = 1.5
    row = X[:1, :64]
    got = method.fit(train).transform(row)
    np.testing.assert_allclose(got[0, 50:], 1.5, rtol=1e-12)
    assert np.abs(got).max() < 100


def test_piecewise_msc_last_band_of_one_channel():
    got = roles.PiecewiseMSC(window_size=32).fit(X).transform(X)
    np.testing.assert_allclose(got[:, 64], X[:, 64].mean())


def test_constant_spectra_stay_finite():
    flat = np.vstack([np.zeros(65), np.full(65, 0.1)])
    for method in (roles.PiecewiseSNV(), roles.WeightedSNV()):
        np.testing.assert_allclose(method.fit(X).transform(flat), 0.0, atol=1e-2)


@pytest.mark.parametrize("method", [roles.Detrend, roles.IAsLS])
@pytest.mark.parametrize("channels", [300, 2000])
def test_high_polynomial_orders(method, channels):
    rows = RNG.random((2, channels)).cumsum(axis=1)
    got = method(polyorder=8).fit(rows).transform(rows)
    if method is roles.Detrend:
        t = np.linspace(-1, 1, channels)
        fit = np.polynomial.legendre.legfit(t, rows.T, 8)
        expected = rows - np.polynomial.legendre.legval(t, fit)
        np.testing.assert_allclose(got, expected, atol=1e-9)
    assert np.isfinite(got).all()


@pytest.mark.parametrize(
    "method",
    [
        roles.DirectStandardization,
        roles.PiecewiseDirectStandardization,
        roles.RobustDirectStandardization,
        roles.ScoreAugmentedProjectionStandardization,
    ],
)
@pytest.mark.parametrize("ridge", [0.0, 1.0])
def test_standardization_follows_a_shift_of_the_target(method, ridge):
    source, target = X[:, :20], 1.1 * X[:, :20] + 0.2
    new = RNG.random((3, 20))
    plain = method(ridge=ridge).fit(source, X_target=target).transform(new)
    shifted = method(ridge=ridge).fit(source, X_target=target + 50).transform(new)
    np.testing.assert_allclose(shifted - 50, plain, atol=1e-9)
    moved = method(ridge=ridge).fit(source + 7, X_target=target).transform(new + 7)
    np.testing.assert_allclose(moved, plain, atol=1e-8)


@pytest.mark.parametrize("bounds", [(2.0, 1.0), (1.0, 1.0)])
def test_normalize_refuses_a_range_without_width(bounds):
    method = roles.Normalize(feature_min=bounds[0], feature_max=bounds[1])
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        method.fit(X)


def test_alignment_finds_the_shift_of_broad_bands_on_a_slope():
    x = np.arange(300.0)
    spectrum = 1 + 0.5 * np.exp(-0.5 * ((x - 90) / 40) ** 2) + 0.002 * x
    spectrum += 0.4 * np.exp(-0.5 * ((x - 220) / 30) ** 2)
    reference, shifted = spectrum[10:-10], spectrum[7:-13]
    got = (
        roles.CrossCorrelationAlignment(reference=reference)
        .fit(shifted[None])
        .transform(shifted[None])
    )
    np.testing.assert_allclose(got[0, :-3], reference[:-3])


def test_ecr_keeps_fewer_components_when_the_spectra_are_exhausted():
    scores = RNG.normal(size=(20, 1))
    x = scores @ RNG.normal(size=(1, 6))
    y = scores[:, 0] * 2
    model = roles.ECR(n_components=3).fit(x, y)
    np.testing.assert_allclose(np.ravel(model.predict(x)), y, atol=1e-10)
