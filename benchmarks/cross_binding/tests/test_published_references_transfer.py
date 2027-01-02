"""The native direct and piecewise direct standardization against pycaltransfer."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import runtime, transfer

pytest.importorskip("n4m")
pytestmark = pytest.mark.skipif(
    not transfer.available(),
    reason="the pycaltransfer environment (scikit-learn < 1.3) is absent",
)


def _pairs(width, seed=20261203, rows=32, noise=0.0):
    rng = np.random.default_rng(seed + width)
    source = rng.normal(size=(rows, width))
    mapping, bias = rng.normal(size=(width, width)), rng.normal(size=width)
    return (
        source,
        source @ mapping + bias + noise * rng.normal(size=(rows, width)),
        rng.laplace(size=(5, width)),
        mapping,
        bias,
    )


@pytest.mark.parametrize("width", [8, 12, 30, 31, 40, 50, 100])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_direct_standardization_matches_pycaltransfer(width, noise):
    """32 pairs: full-rank least squares up to 31 channels, the minimum-norm solution beyond."""
    source, target, evaluate, *_ = _pairs(width, noise=noise)
    native = transfer.native_transfer(
        "DirectStandardization", source, target, evaluate, fit_intercept=True
    )
    assert runtime.compare(
        native, transfer.ds_pycaltransfer(source, target, evaluate).outputs["corrected"]
    ).within_budget


@pytest.mark.parametrize("window_size", [1, 3, 5, 7])
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_piecewise_matches_pycaltransfer(window_size, noise):
    rng = np.random.default_rng(100 + window_size)
    source, evaluate = rng.normal(size=(32, 20)), rng.laplace(size=(5, 20))
    target = (
        source * rng.normal(size=20)
        + rng.normal(size=20)
        + noise * rng.normal(size=source.shape)
    )
    native = transfer.native_transfer(
        "PiecewiseDirectStandardization",
        source,
        target,
        evaluate,
        window_size=window_size,
        fit_intercept=True,
    )
    reference = transfer.pds_pycaltransfer(
        source, target, evaluate, window_size=window_size
    ).outputs["corrected"]
    assert runtime.compare(native, reference).within_budget


@pytest.mark.parametrize("width", [32, 33])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_direct_standardization_at_the_rank_boundary_is_the_pseudo_inverse_solution(
    width, noise
):
    """With 32 pairs and 32 or 33 channels pycaltransfer, which inverts the eigenvalues of Xc'Xc, loses digits.

    There the native agrees with numpy.linalg.pinv and scikit-learn LinearRegression (gelsd) within the budget, and
    pycaltransfer differs from both by the same 2 to 5 budget units as from the native.
    """
    from scipy.linalg import helmert
    from sklearn.linear_model import LinearRegression

    source, target, evaluate, *_ = _pairs(width, noise=noise)
    native = transfer.native_transfer(
        "DirectStandardization", source, target, evaluate, fit_intercept=True
    )
    # The intercept removes exactly one direction. Use orthonormal contrasts
    # so a rounded column mean cannot appear as a 32nd singular direction.
    contrasts = helmert(len(source))
    mapping = np.linalg.pinv(contrasts @ source) @ (contrasts @ target)
    offset = target.mean(axis=0) - source.mean(axis=0) @ mapping
    assert runtime.compare(native, evaluate @ mapping + offset).within_budget
    model = LinearRegression().fit(source, target)
    assert model.rank_ == len(source) - 1
    assert runtime.compare(native, model.predict(evaluate)).within_budget


def test_direct_standardization_without_intercept_is_the_pseudo_inverse_solution():
    rng = np.random.default_rng(3)
    for rows, width in ((32, 8), (32, 50), (10, 40)):
        source, evaluate = rng.normal(size=(rows, width)), rng.normal(size=(5, width))
        target = source @ rng.normal(size=(width, width)) + 0.1 * rng.normal(
            size=(rows, width)
        )
        native = transfer.native_transfer(
            "DirectStandardization", source, target, evaluate, fit_intercept=False
        )
        assert runtime.compare(
            native, evaluate @ (np.linalg.pinv(source) @ target)
        ).within_budget
