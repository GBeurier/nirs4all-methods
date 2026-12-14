"""Generic sample-filter binding for FAST-MCD."""

import numpy as np
import pytest
from n4m import N4MError
from n4m.roles import XOutlierFilter


def test_paper_reweights_from_recorded_support():
    scipy_stats = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(42).normal(size=(60, 2))
    x[-8:] += [9, -8]
    support = np.arange(31)
    model = XOutlierFilter(method="robust_mahalanobis", mcd_input="raw_support")
    fit = model.fit(x, draws=[support])
    result = fit.fit_result_

    def squared_distances(center, scatter):
        delta = x - center
        return np.sum(delta * np.linalg.solve(scatter, delta.T).T, axis=1)

    raw = np.cov(x[support], rowvar=False, ddof=0)
    raw_d2 = squared_distances(x[support].mean(axis=0), raw)
    factor = np.median(raw_d2) / scipy_stats.chi2.ppf(0.5, 2)
    cutoff = scipy_stats.chi2.isf(0.025, 2)
    weights = raw_d2 / factor <= cutoff
    scatter = np.cov(x[weights], rowvar=False, ddof=1)
    final_d2 = squared_distances(x[weights].mean(axis=0), scatter)
    np.testing.assert_array_equal(result["raw_support"], support)
    np.testing.assert_allclose(result["raw_scatter"], raw, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(
        result["correction_factors"].ravel(), [factor, 1, 1, 1], atol=1e-12, rtol=1e-10
    )
    np.testing.assert_array_equal(result["reweight_support"], np.flatnonzero(weights))
    np.testing.assert_allclose(result["scatter"], scatter, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(
        result["distances"].ravel(), np.sqrt(final_d2), atol=1e-12, rtol=1e-10
    )
    np.testing.assert_array_equal(fit.get_mask(x), final_d2 <= cutoff)
    with pytest.raises(N4MError, match="mcd.raw_support"):
        model.fit(x, draws=[np.zeros_like(support)])
    with pytest.raises(N4MError, match="unconsumed|1 of 2"):
        model.fit(x, draws=[support, support])


def test_recorded_starts_and_estimates_concentrate():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(24, 2))
    support = np.arange(13)
    estimate = np.r_[x[support].mean(axis=0), np.cov(x[support], rowvar=False).ravel()]
    fits = []
    for mode, record in (
        ("initial_supports", support),
        ("initial_estimates", estimate),
    ):
        model = XOutlierFilter(method="robust_mahalanobis", mcd_input=mode)
        fits.append(model.fit(x, draws=[record]).fit_result_)
    np.testing.assert_array_equal(fits[0]["raw_support"], fits[1]["raw_support"])
    np.testing.assert_allclose(
        fits[0]["scatter"], fits[1]["scatter"], atol=1e-12, rtol=1e-10
    )


def test_full_support_with_one_more_row_than_columns():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    model = XOutlierFilter(
        method="robust_mahalanobis", preset="robustbase_0_99", mcd_input="raw_support"
    )
    result = model.fit(x, draws=[[0, 1, 2]]).fit_result_
    np.testing.assert_allclose(result["raw_scatter"], np.cov(x, rowvar=False))
    np.testing.assert_allclose(result["scatter"], np.cov(x, rowvar=False))
