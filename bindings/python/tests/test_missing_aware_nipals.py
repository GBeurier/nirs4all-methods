# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""NIPALS PLS on spectra with missing cells."""

import numpy as np
import pytest

from n4m.roles import MissingAwareNIPALS


def reference(x, y, k):
    """NIPALS with every sum over the observed cells. Returns coefficients and means."""
    seen = ~np.isnan(x)
    x_mean, y_mean = np.nanmean(x, axis=0), y.mean(axis=0)
    e, f = np.where(seen, x - x_mean, 0.0), y - y_mean
    weights, loads_x, loads_y = [], [], []
    for _ in range(k):
        u = f[:, 0]
        for _ in range(100000):
            w = e.T @ u
            w /= np.linalg.norm(w)
            t = e @ w / (seen @ w**2)
            c = f.T @ t
            c /= np.linalg.norm(c)
            last, u = u, f @ c
            if np.linalg.norm(u - last) <= 1e-15 * np.linalg.norm(u):
                break
        load = e.T @ t / (seen.T @ t**2)
        q = f.T @ t / (t @ t)
        e, f = np.where(seen, e - np.outer(t, load), 0.0), f - np.outer(t, q)
        weights.append(w), loads_x.append(load), loads_y.append(q)
    w, p, q = (np.array(v).T for v in (weights, loads_x, loads_y))
    return w @ np.linalg.solve(p.T @ w, q.T), x_mean, y_mean


@pytest.mark.parametrize("fraction", [0.05, 0.3, 0.5])
def test_one_exact_component_keeps_its_slope(fraction):
    rng = np.random.default_rng(0)
    c = rng.normal(size=(200, 1))
    x = c @ rng.normal(size=(1, 40))
    holes = np.where(rng.random(x.shape) < fraction, np.nan, x)
    found = np.ravel(MissingAwareNIPALS(n_components=1).fit(holes, 2 * c).predict(x))
    assert np.polyfit(2 * c[:, 0], found, 1)[0] == pytest.approx(1.0, abs=0.01)
    filled = MissingAwareNIPALS(n_components=1, preset="mixomics").fit(holes, 2 * c)
    assert np.polyfit(2 * c[:, 0], np.ravel(filled.predict(x)), 1)[0] > 1 + fraction / 2


@pytest.mark.parametrize("targets", [1, 2])
def test_matches_nipals_over_the_observed_cells(targets):
    rng = np.random.default_rng(4)
    scores = rng.normal(size=(80, 3))
    x = scores @ rng.normal(size=(3, 25)) + 0.1 * rng.normal(size=(80, 25))
    y = scores @ rng.normal(size=(3, targets)) + 0.1 * rng.normal(size=(80, targets))
    holes = np.where(rng.random(x.shape) < 0.2, np.nan, x)
    beta, x_mean, y_mean = reference(holes, y, 3)
    found = MissingAwareNIPALS(n_components=3).fit(holes, y).predict(x)
    np.testing.assert_allclose(np.reshape(found, y.shape), (x - x_mean) @ beta + y_mean, atol=1e-7)
