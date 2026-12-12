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


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("icoshift/icoshift3.zip"),
    reason="icoshift 3.0 is not in the published sources directory",
)
@pytest.mark.xfail(
    strict=True,
    reason="The authors' icoshift 3.0 and the native pick different shifts on the campaign case "
    "(reference N(0,1), rows Laplace, interval 7, max shift 2, 220 features): max abs difference 7.06.",
)
def test_icoshift_matches_the_authors_code():
    reference, evaluate = _campaign_icoshift(220)
    native = alignment.native_alignment(
        "IcoshiftAlignment", reference, evaluate, interval_size=7, max_shift=2
    )
    run = alignment.icoshift_authors(reference, evaluate, interval=7, max_shift=2)
    assert runtime.compare(native, run.outputs["corrected"]).within_budget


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
