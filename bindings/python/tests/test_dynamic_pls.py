# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Lagged score regression against a direct univariate SVD solution."""

import os

import numpy as np
import pytest
from n4m import roles


def lag_scores(t, s):
    return np.column_stack([t[s - j : len(t) - j] for j in range(s + 1)])


@pytest.mark.parametrize("lags", [0, 1, 3])
@pytest.mark.parametrize("scale", [False, True])
def test_dynamic_pls(lags, scale):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(62, 5))
    z = rng.normal(size=(17, 5))
    y = (
        0.6 * x[:, 1]
        + np.roll(x[:, 1], 1)
        + 0.1 * x[:, 2]
        + rng.normal(size=62, scale=0.12)
    )
    result = roles.DynamicPLS(lags=lags, scale=scale).run(x, y, X_target=z)
    xc, zc, yc = x - x.mean(0), z - x.mean(0), y - y.mean()
    if scale:
        xc /= x.std(0, ddof=1)
        zc /= x.std(0, ddof=1)
        yc /= y.std(ddof=1)
    pred = np.zeros(len(z) - lags)
    for _ in range(2):
        cross = np.column_stack(
            [xc[lags - j : len(x) - j].T @ yc[lags:] for j in range(lags + 1)]
        )
        w = np.linalg.svd(cross, full_matrices=False)[0][:, 0]
        t, tz = xc @ w, zc @ w
        design = lag_scores(t, lags)
        alpha = np.linalg.lstsq(design, yc[lags:], rcond=None)[0]
        pred += lag_scores(tz, lags) @ alpha
        loading = t @ xc / (t @ t)
        xc -= np.outer(t, loading)
        zc -= np.outer(tz, loading)
        yc[lags:] -= design @ alpha
    expected = y.mean() + pred * (y.std(ddof=1) if scale else 1)
    np.testing.assert_array_equal(result["row_indices"], np.arange(lags, len(z)))
    np.testing.assert_allclose(
        result["predictions"].ravel(), expected, atol=1e-12, rtol=1e-10
    )


def test_lag_boundaries():
    rng = np.random.default_rng(432)
    x, y, z = (
        rng.normal(size=(35, 6)),
        rng.normal(size=(35, 2)),
        rng.normal(size=(8, 6)),
    )
    with pytest.raises(RuntimeError):
        roles.DynamicPLS(lags=8).run(x, y, X_target=z)
    with pytest.raises(RuntimeError, match="converge"):
        roles.DynamicPLS(lags=2, max_iter=1).run(x, y, X_target=z)
    model = roles.DynamicPLS(lags=2)
    original = model.run(x, y, X_target=z)
    z[-1] += 10
    modified = model.run(x, y, X_target=z)
    np.testing.assert_array_equal(
        original["predictions"][:-1], modified["predictions"][:-1]
    )
    np.testing.assert_array_equal(original["coefficients"], modified["coefficients"])


def test_trendfitter_no_autoregression():
    """On a resolved exact FIR signal, the extra AR coefficient is zero."""
    trend = pytest.importorskip("trendfitter.models")
    rng = np.random.default_rng(128)
    x = rng.normal(size=(51, 1))
    z = rng.normal(size=(16, 1))
    y = 0.8 * x + 0.4 * np.roll(x, 1, axis=0)
    model = trend.DiPLS(tol=1e-12)
    model.fit(x - x.mean(0), y - y.mean(0), latent_variables=1, s=1)
    np.testing.assert_allclose(model.inner_alpha, 0, atol=1e-12)
    reference = model.predict(z - x.mean(0)) + y.mean(0)
    result = roles.DynamicPLS(n_components=1, lags=1, scale=False).run(x, y, X_target=z)
    np.testing.assert_allclose(result["predictions"], reference, atol=1e-12, rtol=1e-10)
    if os.getenv("N4M_FAMILY_INPUTS"):
        from benchmarks.cross_binding.family_primaries import record

        record("models.pls.dynamic_pls", reference)
