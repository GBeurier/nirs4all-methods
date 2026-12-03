# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent qualification of the scaled scalar-response SimplePLS profile."""

import ctypes as ct

import numpy as np
import pytest
import sklearn
from _reference_measurements import absolute_error, record_reference
from n4m._ffi import lib
from n4m._types import Status
from n4m.estimators.regression.latent import pls
from n4m.roles import SimplePLS
from sklearn.cross_decomposition import PLSRegression


@pytest.mark.parametrize(
    ("seed", "rows", "features", "components"),
    [
        (2381, 63, 12, 1),
        (1042, 42, 57, 4),
    ],
)
def test_simple_pls_matches_scaled_sklearn_on_held_out_rows(
    seed, rows, features, components, record_property
):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(0.1, 30, features)
    offset = np.linspace(-12, 19, features)
    x = rng.standard_t(7, (rows, features)) * scales + offset
    held = rng.standard_t(7, (17, features)) * scales + offset
    y = (17 + x[:, 2] - 3 * x[:, 4] + rng.normal(size=rows)).reshape(-1, 1)

    reference = PLSRegression(n_components=components, scale=True).fit(x, y)
    expected = reference.predict(held).reshape(-1)

    coef = np.empty(features)
    x_mean = np.empty(features)
    y_mean = np.empty(1)

    def pointer(array):
        return array.ctypes.data_as(ct.POINTER(ct.c_double))

    status = lib.n4m_estimators_pls_fit(
        pointer(x),
        pointer(y),
        rows,
        features,
        1,
        components,
        pointer(coef),
        pointer(x_mean),
        pointer(y_mean),
        None,
    )
    assert status == Status.OK
    abi_prediction = (held - x_mean) @ coef + y_mean
    np.testing.assert_allclose(abi_prediction, expected, rtol=2e-10, atol=2e-10)

    public = SimplePLS(n_components=components).fit(x, y.ravel())
    role_prediction = public.predict(held)
    np.testing.assert_allclose(role_prediction, expected, rtol=2e-10, atol=2e-10)
    moment = pls(
        x,
        y,
        n_components=components,
        cv=3,
        center_x=True,
        scale_x=True,
        center_y=True,
        scale_y=True,
    )
    assert moment["n_components"] == components
    predicted = held @ moment["coefficients"] + moment["intercept"]
    np.testing.assert_allclose(predicted.ravel(), expected, rtol=2e-10, atol=2e-10)

    tolerance = 2e-10 + 2e-10 * np.abs(expected)
    record_reference(
        record_property,
        f"Scaled SimplePLS with {components} components and 17 held-out rows",
        x,
        "scikit-learn PLSRegression(scale=True)",
        sklearn.__version__,
        [
            *absolute_error(
                "C ABI coefficient replay absolute error",
                abi_prediction,
                expected,
                tolerance,
            ),
            *absolute_error(
                "Python SimplePLS prediction absolute error",
                role_prediction,
                expected,
                tolerance,
            ),
            *absolute_error(
                "Python moment facade prediction absolute error",
                predicted.ravel(),
                expected,
                tolerance,
            ),
        ],
        seed=seed,
    )
