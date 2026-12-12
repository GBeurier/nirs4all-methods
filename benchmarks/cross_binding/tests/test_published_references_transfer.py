"""The native direct and piecewise direct standardization against pycaltransfer."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import runtime, transfer

pytest.importorskip("n4m")
pytestmark = pytest.mark.skipif(
    not transfer.available(),
    reason="N4M_PYCALTRANSFER_PYTHON (pycaltransfer, scikit-learn < 1.3) is not set",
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


@pytest.mark.parametrize("width", [8, 12, 30])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_direct_standardization_matches_pycaltransfer(width, noise):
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


def test_direct_standardization_with_fewer_pairs_than_channels_is_not_the_minimum_norm_solution():
    """Both published implementations return the minimum-norm solution; the native normal equations do not."""
    source, target, evaluate, *_ = _pairs(50)
    native = transfer.native_transfer(
        "DirectStandardization", source, target, evaluate, fit_intercept=True
    )
    reference = transfer.ds_pycaltransfer(source, target, evaluate).outputs["corrected"]
    assert runtime.compare(native, reference).max_abs > 1.0
