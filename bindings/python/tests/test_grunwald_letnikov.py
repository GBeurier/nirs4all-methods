# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Grünwald-Letnikov weights of the fractional filter bank.

The reference is the published definition, (-1)^k binomial(alpha, k) / h^alpha,
evaluated with exact fractions, and ``GLcoeffs`` of differint 1.0.0. ``GL`` of
that package convolves without padding, so the end of the signal enters its
first values: only the preset ``differint`` gives them.
"""

import pickle
from fractions import Fraction
from math import gamma

import numpy as np
import pytest
from n4m import N4MError, roles


def exact(order, step, count):
    """The binomial series with exact fractions, rounded once at the end."""
    weights, value = [], Fraction(1)
    for k in range(count):
        if k:
            value *= (Fraction(k - 1) - Fraction(order)) / k
        weights.append(float(value))
    return np.array(weights) / step**order


def bank(**params):
    settings = {"alphas": [0.5], "sigmas": [1.0], "kernel": "grunwald_letnikov"}
    return roles.FCKStaticTransformer(**(settings | params))


def weights_of(width, **params):
    """Response to one impulse: the weights, from the channel of the impulse on."""
    impulse = np.zeros((1, 3 * width))
    impulse[0, width] = 1.0
    response = bank(kernel_size=width, mode="constant", **params).fit_transform(impulse)[0]
    assert not response[:width].any() and not response[2 * width :].any()
    return response[width : 2 * width]


@pytest.mark.parametrize("step", [1.0, 0.25, 2.0])
@pytest.mark.parametrize("order", [-0.5, 0.0, 0.3, 0.5, 1.0, 1.5, 2.0, 2.7])
def test_weights_are_the_binomial_series(order, step):
    np.testing.assert_allclose(
        weights_of(101, alphas=[order], sigmas=[step]), exact(order, step, 101), rtol=2e-14, atol=0
    )


def test_signs_of_the_half_orders():
    """After the first weights, 0.5 keeps the sign minus and 1.5 the sign plus."""
    np.testing.assert_array_equal(weights_of(5, alphas=[0.5]), [1, -1 / 2, -1 / 8, -1 / 16, -5 / 128])
    np.testing.assert_array_equal(weights_of(5, alphas=[1.5]), [1, -3 / 2, 3 / 8, 1 / 16, 3 / 128])


@pytest.mark.parametrize("order", [0.3, 0.5, 1.0, 1.5, 2.7])
def test_weights_of_differint(order):
    differint = pytest.importorskip("differint.differint")
    np.testing.assert_allclose(
        weights_of(101, alphas=[order]), differint.GLcoeffs(order, 100), rtol=2e-14, atol=0
    )


@pytest.mark.parametrize("order", [0.5, 1.5])
def test_function_gl_of_differint(order):
    differint = pytest.importorskip("differint.differint")
    x, step = np.random.default_rng(60).normal(size=(4, 40)), 0.25
    model = roles.FCKStaticTransformer(kernel_size=40, alphas=[order], sigmas=[step], preset="differint")
    expected = [differint.GL(order, row, 0.0, 39 * step, 40) for row in x]
    np.testing.assert_allclose(model.fit_transform(x), expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("mode", ["nearest", "reflect", "mirror", "constant", "wrap"])
def test_bank_reads_the_channel_and_those_before(mode):
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(61).normal(size=(5, 17))
    widths, orders, steps = [3, 9, 15], [0.5, 1.5], [0.5, 2.0]
    model = bank(
        kernel_size=3, additional_kernel_sizes=widths[1:], alphas=orders, sigmas=steps, mode=mode
    )
    expected = [
        ndimage.convolve1d(x, exact(order, step, width), axis=1, mode=mode, origin=-(width // 2))
        for order in orders
        for step in steps
        for width in widths
    ]
    np.testing.assert_allclose(model.fit_transform(x), np.hstack(expected), rtol=0, atol=2e-14)


@pytest.mark.parametrize("order", [0.5, 1.5])
def test_derivative_of_a_power(order):
    """D^alpha t^2 = 2 t^(2 - alpha) / gamma(3 - alpha); the error halves with the step."""
    errors = []
    for count in (201, 401):
        t = np.linspace(0.0, 1.0, count)
        model = bank(kernel_size=count, alphas=[order], sigmas=[t[1]], mode="constant")
        values = model.fit_transform(t[None] ** 2)[0]
        errors.append(abs(values - 2 * t ** (2 - order) / gamma(3 - order))[count // 2 :].max())
    assert errors[0] < 0.01
    assert errors[0] / errors[1] == pytest.approx(2.0, abs=0.05)


def test_saved_state_gives_the_same_bytes():
    x = np.random.default_rng(62).normal(size=(4, 40))
    model = bank(kernel_size=21, alphas=[0.5, 1.5], sigmas=[0.5]).fit(x)
    again = pickle.loads(pickle.dumps(model))
    assert again.transform(x).tobytes() == model.transform(x).tobytes()


@pytest.mark.parametrize(
    "params, text",
    [
        ({"kernel_size": 4, "kernel": "gaussian"}, "must be odd with kernel='gaussian'"),
        ({"kernel_size": 5, "additional_kernel_sizes": [2]}, "at least 3"),
        ({"kernel_size": 5, "sigmas": [0.0]}, "sigmas must be positive"),
        ({"kernel_size": 5, "alphas": [400.0], "sigmas": [0.1]}, "too large"),
        ({"kernel_size": 5, "sigma": 2.0}, "inactive when kernel='grunwald_letnikov'"),
    ],
)
def test_refusals(params, text):
    with pytest.raises((ValueError, N4MError), match=text):
        bank(**params).fit(np.ones((2, 30)))
