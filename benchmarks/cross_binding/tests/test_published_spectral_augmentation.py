# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import numpy as np
import pytest
from n4m.roles._base import method_class

from benchmarks.cross_binding import published_spectral_augmentation as published
from benchmarks.cross_binding.model_references.common import compare


def spectra(seed, columns):
    return np.random.default_rng(seed).normal(size=(6, columns))


def checked(method, scenario, expected, actual, *, equivalent=True):
    comparison = compare(expected, actual)
    print(json.dumps({"method": method, "scenario": scenario, **comparison}))
    if equivalent:
        assert comparison["within_budget"], comparison
    return comparison


@pytest.mark.parametrize(("fwhm", "spacing"), [(1.7, 1.0), (4.2, 1.0), (6.2, 1.5)])
def test_instrument_broaden(fwhm, spacing):
    pytest.importorskip("scipy")
    published.require_pin("scipy", "1.17.1")
    method = "augmentation.scattering.instrument_broaden"
    x = spectra(7, 39)
    axis = 900 + np.arange(x.shape[1]) * spacing
    expected = published.gaussian_broadening(x, fwhm, spacing)
    actual = method_class(method)(fwhm=fwhm, use_fwhm_range=False).augment(x, axis=axis)
    checked(method, [fwhm, spacing], expected, actual)


@pytest.mark.parametrize(("sigma", "amount"), [(1.0, 0.75), (1.5, 1.3), (2.0, 0.4)])
def test_unsharp_mask(sigma, amount):
    pytest.importorskip("skimage")
    published.require_pin("scikit-image", "0.25.2")
    method = "augmentation.spectral.unsharp_mask"
    x = spectra(11, 37)
    expected = published.fixed_unsharp(x, sigma, amount)
    actual = method_class(method)(
        amount_lo=amount,
        amount_hi=amount,
        sigma=sigma,
        kernel_width=2 * round(4 * sigma) + 1,
    ).augment(x)
    checked(method, [sigma, amount], expected, actual)


@pytest.mark.parametrize(("seed", "columns"), [(13, 23), (25, 16)])
@pytest.mark.parametrize(
    ("name", "order", "gain"),
    [
        ("drift.linear_drift", 1, 0.0),
        ("drift.poly_drift", 3, 0.0),
        ("scattering.scatter_sim_msc", 0, 0.2),
    ],
)
def test_scatter_shift(seed, columns, name, order, gain):
    pytest.importorskip("chemotools")
    published.require_pin("chemotools", "0.0.0+c7a53094c3")
    x = spectra(seed, columns)
    expected, gains, coefficients = published.scatter_shift(x, order, 0.2, gain, seed)
    method = f"augmentation.{name}"
    role = method_class(method)
    actual = []
    for row, row_gain, coefficients_row in zip(x, gains, coefficients, strict=True):
        if order == 0:
            [offset] = coefficients_row
            operation = role(
                a_low=offset, a_high=offset, b_low=row_gain, b_high=row_gain
            )
        elif order == 1:
            offset, slope = coefficients_row
            slope *= 2 / (columns - 1)
            operation = role(
                offset_min=offset, offset_max=offset, slope_min=slope, slope_max=slope
            )
        else:
            operation = role(coeff_min=coefficients_row, coeff_max=coefficients_row)
        actual.append(operation.augment(row[None, :])[0])
    checked(method, [seed, columns, order], expected, np.stack(actual))


@pytest.mark.parametrize(
    ("seed", "width", "bounds"), [(19, 5, (0.8, 1.7)), (42, 9, (0.6, 2.3))]
)
def test_gauss_jitter(seed, width, bounds):
    pytest.importorskip("torchvision")
    published.require_pin("torchvision", "0.25.0+cpu")
    method = "augmentation.spectral.gauss_jitter"
    x = spectra(seed, 31)
    expected, sigmas = published.gaussian_jitter(x, bounds, width, seed)
    role = method_class(method)
    actual = np.vstack(
        [
            role(sigma_lo=sigma, sigma_hi=sigma, kernel_width=width).augment(
                row[None, :]
            )
            for row, sigma in zip(x, sigmas, strict=True)
        ]
    )
    checked(method, [seed, width, bounds], expected, actual)


@pytest.mark.parametrize(("probability", "seed"), [(0.01, 11), (0.3, 17), (0.85, 29)])
def test_channel_dropout(probability, seed):
    pytest.importorskip("albumentations")
    published.require_pin("albumentations", "2.0.8")
    method = "augmentation.spectral.channel_dropout"
    x = np.random.default_rng(seed + 1).integers(1, 256, size=(5, 42), dtype=np.uint8)
    expected = published.zero_dropout(x, probability, seed)
    actual = method_class(method)(
        dropout_prob=probability, mode="zero", seed=seed
    ).augment(x.astype(np.float64))
    checked(method, [probability, seed], expected, actual)


@pytest.mark.parametrize(("seed", "bounds"), [(19, (-0.5, 0.5)), (42, (0.2, 1.3))])
def test_random_x_op(seed, bounds):
    pytest.importorskip("imgaug")
    published.require_pin("imgaug", "0.4.0")
    method = "augmentation.random.random_x_op"
    x = spectra(seed, 19).astype(np.float32)
    expected, draws = published.random_addition(x, bounds, seed)
    role = method_class(method)
    actual = np.array(
        [
            role(
                op_kind="add", operator_range_min=draw, operator_range_max=draw
            ).augment(np.array([[value]], dtype=np.float64))[0, 0]
            for value, draw in zip(x.ravel(), draws.ravel(), strict=True)
        ]
    ).reshape(x.shape)
    result = checked(method, [seed, bounds], expected, actual, equivalent=False)
    assert not result["within_budget"]
    np.testing.assert_array_equal(expected, actual.astype(np.float32))
