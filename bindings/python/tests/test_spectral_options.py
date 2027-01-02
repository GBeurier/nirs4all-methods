"""Public role tests for spectral acquisition and sample partitioning options."""

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize(
    "kind",
    [
        "GaussianNoise",
        "HeteroNoise",
        "MultiplicativeNoise",
        "SpikeNoise",
        "PathLength",
        "BandPerturb",
    ],
)
def test_shared_draw(kind):
    x = np.arange(128, dtype=float).reshape(4, 32) / 100
    cls = getattr(roles, kind)
    shared = cls(seed=17, variation_scope="batch").augment(x)
    expected = np.vstack([cls(seed=17).augment(row[None]) for row in x])
    np.testing.assert_array_equal(shared, expected)
    np.testing.assert_array_equal(
        cls(seed=17).augment(x), cls(seed=17, variation_scope="sample").augment(x)
    )


def test_noise_fields():
    x = np.arange(30, dtype=float).reshape(3, 10)
    scipy = pytest.importorskip("scipy.ndimage")
    noise = np.random.default_rng(42).standard_normal(10)
    gains = roles.MultiplicativeNoise(
        per_wavelength=True, variation_scope="batch", seed=42, sigma_gain=0.1
    ).augment(x)
    np.testing.assert_allclose(gains, x * (1 + 0.1 * noise))
    correlated = roles.GaussianNoise(
        smoothing_kernel_width=1.5, variation_scope="batch", seed=42, sigma=0.12
    ).augment(x)
    np.testing.assert_allclose(
        correlated,
        x + 0.12 * x.std(axis=1, keepdims=True) * scipy.gaussian_filter1d(noise, 1.5),
        atol=1e-14,
    )


def test_irregular_drift():
    w = np.array([100.0, 110.0, 150.0, 160.0, 170.0])
    x = np.zeros((2, 5))
    result = roles.LinearDrift(
        slope_min=1, slope_max=1, offset_min=0, offset_max=0
    ).augment(x, axis=w)
    np.testing.assert_allclose(result, x + w - w.mean())
    falling = roles.LinearDrift(
        slope_min=1, slope_max=1, offset_min=0, offset_max=0
    ).augment(x, axis=w[::-1])
    np.testing.assert_allclose(falling, result[:, ::-1])
    result = roles.PolyDrift(coeff_min=[0, 1], coeff_max=[0, 1]).augment(x, axis=w)
    np.testing.assert_allclose(result, x + 2 * (w - w.min()) / np.ptp(w) - 1)
    falling = roles.PolyDrift(coeff_min=[0, 1], coeff_max=[0, 1]).augment(
        x, axis=w[::-1]
    )
    np.testing.assert_allclose(falling, result[:, ::-1])
    result = roles.BatchEffect(
        offset_std=0, gain_std=0, slope_std=1, seed=8, variation_scope="batch"
    ).augment(x, axis=w)
    np.testing.assert_allclose(
        result,
        x + np.random.default_rng(8).standard_normal(2)[1] * (w - w.mean()) / np.ptp(w),
    )
    with pytest.raises((ValueError, RuntimeError)):
        roles.LinearDrift().augment(x, axis=w[[1, 0, 2, 3, 4]])


def test_trust_skip():
    x = np.random.default_rng(30).normal(size=(9, 4))
    with pytest.raises((ValueError, RuntimeError)):
        roles.TransferMetrics(k_neighbors=5).run(x, X_target=x[::-1])
    omitted = roles.TransferMetrics(compute_trust=False, k_neighbors=5).run(
        x, X_target=x[::-1]
    )
    full = roles.TransferMetrics(k_neighbors=2).run(x, X_target=x[::-1])
    full.pop("trustworthiness")
    assert full.keys() == omitted.keys()
    for key in full:
        np.testing.assert_array_equal(full[key], omitted[key])


def test_lloyd_strata():
    sk = pytest.importorskip("sklearn.preprocessing")
    y = np.array([0.1, 0.2, 0.3, 0.4, 4.0, 4.1, 4.2, 4.3, 9.0, 9.1, 9.2, 9.3])[:, None]
    query = np.linspace(-1, 11, 101)[:, None]
    fitted = roles.IntegerKBinsDiscretizer(n_bins=3, strategy="kmeans").fit(y)
    reference = sk.KBinsDiscretizer(n_bins=3, strategy="kmeans", encode="ordinal").fit(
        y
    )
    np.testing.assert_array_equal(fitted.transform(query), reference.transform(query))
    labels = reference.transform(y).ravel()
    train, test = next(
        roles.KBinsStratified(n_bins=3, strategy="kmeans", seed=42).split(y, y)
    )
    np.testing.assert_array_equal(np.sort(labels[test]), [0, 1, 2])
    groups = np.repeat([10, -9, 4, 0, 8, 2], 2)
    for train, test in roles.BinnedStratifiedGroupKFold(
        n_bins=3, strategy="kmeans", n_splits=2
    ).split(y, y, groups):
        assert not set(groups[test]) & set(groups[train])
        np.testing.assert_array_equal(np.sort(labels[test]), [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize(
    "kind", ["KennardStone", "SPXY", "SPXYFold", "SPXYGroupFold", "KMeans"]
)
def test_distance_projection(kind):
    x = np.random.default_rng(42).normal(size=(26, 6))
    y = x[:, 2:3] if kind.startswith("SPXY") else None
    groups = np.repeat(np.arange(13), 2) if kind == "SPXYGroupFold" else None
    scores = (x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2][
        :3
    ].T
    kwargs = {"test_size": 0.2} if groups is not None else {}
    if kind == "KMeans":
        kwargs = {"seed": 11, "test_size": 0.85}
    cls = getattr(roles, kind)
    actual = list(
        cls(pca_components=3, metric="manhattan", **kwargs).split(x, y, groups)
    )
    expected = list(cls(metric="manhattan", **kwargs).split(scores, y, groups))
    assert len(actual) == len(expected)
    for (a, b), (c, d) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        if groups is not None:
            assert len(actual) == 1 and len(b) == 6
            assert not set(groups[b]) & set(groups[a])


@pytest.mark.parametrize("decreasing", [True, False])
@pytest.mark.parametrize("radius", [0, 2])
def test_snip_sweep(decreasing, radius):
    pb = pytest.importorskip("pybaselines")
    x = np.random.default_rng(42).normal(size=(3, 39))
    # Exactly flat ends isolate clipping and smoothing from rounding on
    # extrapolated collinear triples where smoothing and clipping differ.
    x[:, :6] = x[:, -6:] = 0
    opts = {
        "max_half_window": 6,
        "decreasing": decreasing,
        "smooth_half_window": radius,
    }
    native = roles.SNIP(**opts).fit_transform(x)
    expected = np.stack([row - pb.Baseline().snip(row, **opts)[0] for row in x])
    np.testing.assert_allclose(native, expected, rtol=0, atol=2e-14)


def test_segment_detrend():
    signal = pytest.importorskip("scipy.signal")
    x = np.random.default_rng(7).normal(size=(8, 21))
    opts = {"bp": [6, 14]}
    np.testing.assert_allclose(
        roles.Detrend(**opts).fit_transform(x), signal.detrend(x, **opts), atol=1e-13
    )
    with pytest.raises((ValueError, RuntimeError)):
        roles.Detrend(bp=[6, 4]).fit_transform(x)


def test_emsc_intercept_only():
    x = np.random.default_rng(3).normal(size=(8, 21))
    np.testing.assert_allclose(
        roles.EMSC(degree=0).fit_transform(x),
        roles.MSC().fit_transform(x),
        rtol=1e-12,
        atol=1e-13,
    )


def test_unfloored_absorbance():
    x = np.array([[1e-14, 0.1, 1.0]])
    np.testing.assert_allclose(
        roles.ToAbsorbance(clip_negative=False).fit_transform(x), [[14, 1, 0]]
    )
    np.testing.assert_allclose(roles.ToAbsorbance().fit_transform(x), [[10, 1, 0]])
    for v in [0.0, -1.0]:
        with pytest.raises((ValueError, RuntimeError)):
            roles.ToAbsorbance(clip_negative=False).fit_transform(np.array([[v]]))


def _exact_smoothed_snip(row):
    """Solve the increasing six-window sweep with rational arithmetic."""
    from fractions import Fraction

    y = [Fraction(value) for value in row]

    def extrapolate(a):
        mean = sum(a[:6]) / 6
        center = Fraction(5, 2)
        slope = sum((j - center) * a[j] for j in range(6)) / Fraction(35, 2)
        return [mean + (j - center) * slope for j in range(-6, 0)]

    base = extrapolate(y) + y + extrapolate(y[::-1])[::-1]
    for width in range(1, 7):
        padded = base[:2][::-1] + base + base[-2:][::-1]
        updated = base.copy()
        for i in range(width, len(base) - width):
            midpoint = (base[i - width] + base[i + width]) / 2
            updated[i] = midpoint if midpoint < base[i] else sum(padded[i : i + 5]) / 5
        base = updated
    return np.array([float(a - b) for a, b in zip(y, base[6:-6], strict=True)])


@pytest.mark.parametrize("sloping_ends", [True, False])
def test_snip_affine_ties_use_moving_average(sloping_ends):
    x = np.random.default_rng(42).normal(size=(3, 39))
    if sloping_ends:
        x[:, :6] = 0.5 * np.arange(6) - 1
        x[:, -6:] = 1 - 0.125 * np.arange(6)
    expected = np.stack([_exact_smoothed_snip(row) for row in x])
    for scale in [1.0, 2.0**-40, 2.0**30]:
        actual = roles.SNIP(max_half_window=6, smooth_half_window=2).fit_transform(
            x * scale
        )
        np.testing.assert_allclose(actual / scale, expected, rtol=0, atol=2e-14)
