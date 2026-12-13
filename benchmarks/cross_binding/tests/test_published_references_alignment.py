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

STOCK_OCTAVE_DIVERGENCE = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="under GNU Octave, icoshift 3.0 orders its complex inverse-FFT correlation by magnitude",
)


ICOSHIFT_CASES = (
    "campaign-220",
    "campaign-24",
    "peaks-64-interval-16-shift-3",
    "random-walk-96-interval-12-shift-4",
)


def _icoshift_data(case):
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
    return reference, evaluate, interval, max_shift


@_requires_icoshift[0]
@_requires_icoshift[1]
@pytest.mark.parametrize("case", [
    pytest.param(case, marks=STOCK_OCTAVE_DIVERGENCE) if not case.startswith("peaks") else case
    for case in ICOSHIFT_CASES
])
def test_icoshift_matches_the_authors_code(case):
    """Fixed intervals and previous-point filling on the stock Octave reference domain."""
    reference, evaluate, interval, max_shift = _icoshift_data(case)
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
    agreement = runtime.compare(native, run.outputs["corrected"])
    print(agreement)
    assert agreement.within_budget, agreement


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.parametrize(
    ("case", "flips"),
    [
        ("campaign-220", 35),
        ("campaign-24", 4),
        ("peaks-64-interval-16-shift-3", 0),
        ("random-walk-96-interval-12-shift-4", 16),
    ],
)
def test_octave_orders_the_icoshift_correlation_by_magnitude(case, flips):
    """Diagnostic of the stock divergence, not a verdict: the lines of coshifta.m that score the lags.

    The product fft(x) .* conj(fft(t)) is exactly conjugate-symmetric, so its inverse is real in exact arithmetic
    and MATLAB's ifft returns a real array for such input. GNU Octave returns a complex array with roundoff
    imaginary parts, and max orders complex values by magnitude. The number of row-intervals whose
    magnitude winner is not the signed winner equals the number on which the stock output differs from the native.
    """
    import subprocess

    reference, evaluate, interval, max_shift = _icoshift_data(case)
    def literal(a):
        return "[" + ";".join(" ".join(f"{v:.17g}" for v in row) for row in np.atleast_2d(a)) + "]"

    script = f"""
    ref = {literal(reference)}; X0 = {literal(evaluate)}; w = {interval}; n = {max_shift};
    starts = 1:w:columns(X0); flips = 0; symmetric = true; real_output = true;
    for k = 1:numel(starts)
      idx = starts(k):min(starts(k) + w - 1, columns(X0));
      if numel(idx) <= n, continue; end
      X = X0(:, idx); T = ref(idx); L = numel(idx) + n;
      X = X ./ sqrt(sum(X .^ 2, 2)); T = T ./ sqrt(sum(T .^ 2, 2));
      P = fft(X, L, 2) .* conj(fft(T, L, 2));
      symmetric = symmetric && isequal(P, conj(P(:, [1, L:-1:2])));
      cc = ifft(P, L, 2); cc = cc(:, [L - n + 1:L, 1:n + 1]);
      real_output = real_output && isreal(cc);
      [~, by_value] = max(cc, [], 2); [~, by_sign] = max(real(cc), [], 2);
      flips = flips + sum(by_value != by_sign);
    end
    printf('%d %d %d\\n', symmetric, real_output, flips);
    """
    done = subprocess.run(
        [runtime.octave(), "--no-gui", "--quiet", "--eval", script],
        capture_output=True, text=True, check=True, timeout=120,
    )
    symmetric, real_output, measured = map(int, done.stdout.split()[-3:])
    assert symmetric == 1
    assert measured == flips
    assert real_output == (flips == 0)
    if not sources.available("icoshift/icoshift3.zip"):
        return
    native = alignment.native_alignment(
        "IcoshiftAlignment", reference, evaluate, interval_size=interval, max_shift=max_shift
    )
    stock = alignment.icoshift_authors(reference, evaluate, interval=interval, max_shift=max_shift)
    width = evaluate.shape[1]
    differing = sum(
        not np.array_equal(native[i, lo:lo + interval], stock.outputs["corrected"][i, lo:lo + interval])
        for lo in range(0, width, interval) if min(lo + interval, width) - lo > max_shift
        for i in range(evaluate.shape[0])
    )
    assert differing == flips


@pytest.mark.parametrize("case", ICOSHIFT_CASES)
def test_icoshift_pyicoshift_intervals(case):
    pytest.importorskip("pyicoshift")
    reference, evaluate, interval, max_shift = _icoshift_data(case)
    expected = alignment.icoshift_python(reference, evaluate, interval=interval, max_shift=max_shift)
    native = alignment.native_alignment(
        "IcoshiftAlignment", reference, evaluate,
        interval_size=interval, max_shift=max_shift, tail_mode="keep_last",
    )
    np.testing.assert_array_equal(native, expected)


def test_icoshift_pyicoshift_whole_spectrum():
    pytest.importorskip("pyicoshift")
    reference, evaluate = _campaign_icoshift(24)
    expected = alignment.icoshift_python(
        reference, evaluate, interval=reference.size, max_shift=2, whole=True,
    )
    native = alignment.native_alignment(
        "IcoshiftAlignment", reference, evaluate,
        interval_size=reference.size, lag_bounds="half_interval",
    )
    np.testing.assert_array_equal(native, expected)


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
@pytest.mark.parametrize(
    ("n", "interval_size", "slack", "seed"),
    [(65, 16, 3, 5), (61, 20, 4, 6), (100, 10, 3, 8), (120, 25, 5, 9), (200, 40, 8, 12)],
    ids=lambda value: str(value),
)
def test_cow_matches_the_authors_code(n, interval_size, slack, seed):
    x = np.linspace(0, 1, n)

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

    rng = np.random.default_rng(seed)
    reference = spectrum(0.0)
    evaluate = np.stack(
        [spectrum(s) + rng.normal(0, 0.005, n) for s in (0.03, -0.04, 0.02)]
    )
    native = alignment.native_alignment(
        "CorrelationOptimizedWarping",
        reference,
        evaluate,
        interval_size=interval_size,
        max_shift=slack,
    )
    run = alignment.cow_authors(
        reference, evaluate, segment=interval_size + 1, slack=slack
    )
    assert runtime.compare(native, run.outputs["corrected"]).within_budget


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("warping/WarpingTB.zip"),
    reason="WarpingTB is not in the published sources directory",
)
def test_cow_matches_the_authors_code_on_unstructured_rows():
    rng = np.random.default_rng(4)
    for n, interval_size, slack in ((60, 10, 3), (47, 8, 2), (115, 11, 5)):
        reference = rng.normal(size=n)
        evaluate = rng.laplace(size=(4, n))
        native = alignment.native_alignment(
            "CorrelationOptimizedWarping",
            reference,
            evaluate,
            interval_size=interval_size,
            max_shift=slack,
        )
        run = alignment.cow_authors(
            reference, evaluate, segment=interval_size + 1, slack=slack
        )
        assert runtime.compare(native, run.outputs["corrected"]).within_budget


def test_cow_refuses_the_layouts_the_authors_refuse():
    from n4m._errors import N4MError

    reference = np.linspace(0.0, 1.0, 20) ** 2
    evaluate = reference[None, :] + 0.1
    for interval_size, slack in ((20, 2), (5, 3)):
        with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
            alignment.native_alignment(
                "CorrelationOptimizedWarping",
                reference,
                evaluate,
                interval_size=interval_size,
                max_shift=slack,
            )
