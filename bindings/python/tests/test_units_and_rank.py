"""Results must not depend on the unit or the rank of the data; expected values come from NumPy or scikit-learn."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


def _spectra(rows, columns, seed=0, rank=3, noise=0.02, mean=0.5):
    rng = np.random.default_rng(seed)
    shapes = np.cumsum(rng.normal(size=(rank, columns)), axis=1) * 0.1
    x = np.abs(rng.normal(size=(rows, rank))) @ shapes
    return mean + x + noise * rng.normal(size=x.shape), rng


def _minimum_norm(source, target, new):
    centre, offset = source.mean(0), target.mean(0)
    # Singular values at the rounding of the spectra are zero.
    size = np.linalg.norm(source - centre, 2)
    cut = max(source.shape) * np.finfo(float).eps * np.linalg.norm(source) / size
    inverse = np.linalg.pinv(source - centre, rcond=cut)
    return offset + (new - centre) @ (inverse @ (target - offset))


@pytest.mark.parametrize("mean", [0.5, 50.0])
def test_robust_direct_standardization_with_few_transfer_rows(mean):
    x, rng = _spectra(30, 60, mean=mean)
    target, new = 1.1 * x + 0.1, x + 0.005 * rng.normal(size=x.shape)
    got = roles.RobustDirectStandardization().fit(x, X_target=target).transform(new)
    np.testing.assert_allclose(got, _minimum_norm(x, target, new), rtol=1e-9)


def test_robust_direct_standardization_still_drops_a_wrong_pair():
    x, _ = _spectra(60, 12)
    target = 1.1 * x + 0.1
    target[7] += np.linspace(0.5, 1.0, 12)
    got = roles.RobustDirectStandardization().fit(x, X_target=target).transform(x)
    np.testing.assert_allclose(got, 1.1 * x + 0.1, atol=1e-10)


@pytest.mark.parametrize(
    ("rows", "rank", "noise", "mean"),
    [(4, 3, 0.02, 0.5), (4, 3, 0.02, 50.0), (30, 2, 0.0, 0.5)],
)
def test_piecewise_direct_standardization_without_full_rank(rows, rank, noise, mean):
    x, rng = _spectra(rows, 30, rank=rank, noise=noise, mean=mean)
    target, new = 1.1 * x + 0.1, x + 0.005 * rng.normal(size=x.shape)
    got = roles.PiecewiseDirectStandardization().fit(x, X_target=target).transform(new)
    for j in range(30):
        window = slice(max(0, j - 2), j + 3)
        expected = _minimum_norm(x[:, window], target[:, [j]], new[:, window])
        np.testing.assert_allclose(got[:, [j]], expected, rtol=1e-9)
