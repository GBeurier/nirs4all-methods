"""The native alignment methods against R dtw and the authors' COW and icoshift MATLAB code."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import alignment, runtime, sources

pytest.importorskip("n4m")


@pytest.mark.skipif(
    not runtime.r_package_available("dtw", "jsonlite"), reason="R package dtw is absent"
)
@pytest.mark.parametrize("width", [5, 6, 30])
def test_dtw_matches_r_dtw_with_unit_steps(width):
    rng = np.random.default_rng(20261203 + width)
    reference, evaluate = rng.normal(size=width), rng.normal(size=(4, width))
    native = alignment.native_alignment(
        "DynamicTimeWarpingAlignment", reference, evaluate
    )
    assert runtime.compare(
        native, alignment.dtw_r(reference, evaluate).outputs["corrected"]
    ).within_budget


def _campaign_icoshift(features):
    rng = np.random.default_rng(20261203 + features)
    width = features // 2 + 5
    return rng.normal(size=width), rng.laplace(size=(4, width))


def _gaussian_peaks(points, shifts):
    x = np.linspace(0, 1, points)

    def spectrum(shift):
        return sum(
            a * np.exp(-0.5 * ((x - c - shift) / w) ** 2)
            for a, c, w in (
                (1, 0.2, 0.03),
                (0.7, 0.45, 0.04),
                (1.2, 0.7, 0.03),
                (0.5, 0.9, 0.02),
            )
        )

    return spectrum(0.0), np.stack([spectrum(s) for s in shifts])


_requires_icoshift = (
    pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent"),
    pytest.mark.skipif(
        not sources.available("icoshift/icoshift3.zip"),
        reason="N4M_PUBLISHED_SOURCES does not hold icoshift 3.0",
    ),
)


@_requires_icoshift[0]
@_requires_icoshift[1]
@pytest.mark.parametrize(
    "case",
    [
        "campaign-220",
        "campaign-24",
        "peaks-64-interval-16-shift-3",
        "random-walk-96-interval-12-shift-4",
    ],
)
def test_icoshift_matches_the_authors_code(case):
    """Explicit equal intervals (remainder last), n = max_shift, previous-point filling."""
    if case.startswith("campaign"):
        reference, evaluate = _campaign_icoshift(int(case.split("-")[1]))
        interval, max_shift = 7, 2
    elif case.startswith("peaks"):
        reference, evaluate = _gaussian_peaks(64, (0.013, -0.02, 0.031, 0.007))
        interval, max_shift = 16, 3
    else:
        rng = np.random.default_rng(9)
        reference = np.cumsum(rng.normal(size=96))
        evaluate = np.cumsum(rng.normal(size=(3, 96)), axis=1)
        interval, max_shift = 12, 4
    native = alignment.native_alignment(
        "IcoshiftAlignment",
        reference,
        evaluate,
        interval_size=interval,
        max_shift=max_shift,
    )
    run = alignment.icoshift_authors(
        reference, evaluate, interval=interval, max_shift=max_shift
    )
    assert runtime.compare(native, run.outputs["corrected"]).within_budget


def test_icoshift_refuses_an_interval_not_longer_than_the_shift():
    """As the authors' code, an interval of max_shift points or fewer (here the 2-point remainder) is refused."""
    rng = np.random.default_rng(1)
    reference, evaluate = rng.normal(size=23), rng.normal(size=(2, 23))
    from n4m._errors import N4MError

    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        alignment.native_alignment(
            "IcoshiftAlignment", reference, evaluate, interval_size=7, max_shift=2
        )


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("warping/WarpingTB.zip"),
    reason="WarpingTB is not in the published sources directory",
)
@pytest.mark.xfail(
    strict=True,
    reason="cow.m shares boundary points between segments (Seg points, N = floor((n-1)/(Seg-1)) segments); the native "
    "partitions the axis into disjoint half-open segments. Closest mapping (n = 65, native width 16 = Seg 17, slack 3): "
    "max abs difference 0.26.",
)
def test_cow_matches_the_authors_code():
    x = np.linspace(0, 1, 65)

    def spectrum(shift):
        return sum(
            a * np.exp(-0.5 * ((x - c - shift) / w) ** 2)
            for a, c, w in (
                (1, 0.2, 0.03),
                (0.7, 0.45, 0.04),
                (1.2, 0.7, 0.03),
                (0.5, 0.9, 0.02),
            )
        )

    rng = np.random.default_rng(5)
    reference = spectrum(0.0)
    evaluate = np.stack(
        [spectrum(s) + rng.normal(0, 0.005, 65) for s in (0.03, -0.04, 0.02)]
    )
    native = alignment.native_alignment(
        "CorrelationOptimizedWarping",
        reference,
        evaluate,
        interval_size=16,
        max_shift=3,
    )
    run = alignment.cow_authors(reference, evaluate, segment=17, slack=3)
    assert runtime.compare(native, run.outputs["corrected"]).within_budget
