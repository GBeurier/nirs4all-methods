"""Training-only nuisance models, randomized projections and packed statistics."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


def test_training_reference():
    train = np.array([[2.0, 4.0, 7.0], [1.0, 5.0, 8.0]])
    test = np.array([[5.0, 3.0, 1.0], [7.0, 2.0, 9.0]])
    reference = roles.GroupMeans().run(train, groups=[0, 0])["means"][0]
    aug = roles.ScatterSimMSC(
        a_low=0.5, a_high=0.5, b_low=1.5, b_high=1.5, reference=reference
    )
    np.testing.assert_array_equal(
        aug.augment(test), test + 0.5 + 0.5 * train.mean(axis=0)
    )
    with pytest.raises(N4MError):
        aug.augment(test[:, :2])


def test_sequence_summary():
    x = np.arange(12.0).reshape(6, 2)
    result = roles.RaggedSummary(
        offsets=[0, 4, 6, 6],
        presence=[1, 1, 0],
        missing_policy="zero_with_indicator",
        statistics=[3, 1, 0],
        min_observations=2,
        channel_bounds=[0, 10, 1, 11],
        include_length=False,
        include_duration=False,
        include_presence=False,
    ).run(x)
    expected = [
        np.stack((a.max(0), a.std(0), a.mean(0)), axis=1).ravel()
        for a in (x[:4], x[4:])
    ]
    np.testing.assert_allclose(result["features"], [*expected, np.zeros(6)])
    np.testing.assert_array_equal(result["presence"], [1, 1, 0])


@pytest.mark.parametrize(
    "kw",
    [
        {"min_observations": 3},
        {"channel_bounds": [0, 2, 0, 3]},
        {"statistics": [1, 1]},
        {"statistics": [-1]},
    ],
)
def test_bad_sequence(kw):
    with pytest.raises(N4MError):
        roles.RaggedSummary(offsets=[0, 2], **kw).run(
            np.array([[0.0, 1.0], [2.0, 4.0]])
        )


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("deficient", [True, False])
def test_joint_epo(scale, deficient):
    rng = np.random.default_rng(42)
    d = rng.normal(size=(38, 3))
    if deficient:
        d[:, 2] = d[:, 0] + d[:, 1]
    x = rng.normal(size=(38, 9)) + 4
    z = rng.normal(size=(5, 9))
    mean = x.mean(axis=0) if scale else 0
    b = np.linalg.lstsq(d - (d.mean(0) if scale else 0), x - mean, rcond=None)[0]
    expected = (z - mean) @ (np.eye(9) - np.linalg.pinv(b) @ b) + mean
    model = roles.EPO(differences="design", scale=scale).fit(x, d)
    np.testing.assert_allclose(model.transform(z), expected, atol=2e-12, rtol=0)


def test_sketch_quality_and_seed():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 40)) * np.geomspace(1, 0.01, 40)

    def scores(seed, iterations):
        return roles.FlexibleSVD(
            n_components=4, algorithm="randomized", n_iter=iterations, random_state=seed
        ).fit_transform(x)

    a = scores(8, 0)
    np.testing.assert_array_equal(a, scores(8, 0))
    assert not np.allclose(a, scores(9, 0))
    improved = scores(8, 10)
    assert np.linalg.norm(improved) > np.linalg.norm(a)
    sklearn = pytest.importorskip("sklearn.decomposition")
    expected = sklearn.TruncatedSVD(
        4, algorithm="randomized", n_iter=10, random_state=8
    ).fit_transform(x)
    full = roles.FlexibleSVD(n_components=4, algorithm="full").fit_transform(x)
    for result in (full, improved):
        np.testing.assert_allclose(
            result @ result.T, expected @ expected.T, atol=1e-6, rtol=1e-6
        )


@pytest.mark.parametrize("strategy", ["quantile", "uniform", "kmeans"])
def test_train_bins(strategy):
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    train = np.array(
        [
            [0, -2],
            [2, -1],
            [4, 0],
            [8, 3],
            [9, 3.5],
            [12, 4],
            [16, 8],
            [17, 9],
            [18, 10],
        ],
        dtype=float,
    )
    test = np.array([[-40, -2], [2, 1], [8, 3.2], [12, 20], [50, 5.0]])
    ref = preprocessing.KBinsDiscretizer(
        n_bins=3,
        encode="onehot-dense",
        strategy=strategy,
        quantile_method="linear",
        subsample=None,
    ).fit(train)
    model = roles.IntegerKBinsDiscretizer(
        n_bins=3, encode="onehot", strategy=strategy, return_centers=True
    ).fit(train)
    restored = model.from_n4me(model.to_n4me())
    for encoder in (model, restored):
        actual = encoder.transform(test)
        np.testing.assert_array_equal(actual, ref.transform(test))
        offsets = encoder.fit_result_["bin_offsets"]
        np.testing.assert_array_equal(offsets, [0, 3, 6])
        codes = actual.reshape(-1, 2, 3).argmax(axis=2)
        centers = encoder.fit_result_["bin_centers"].ravel()
        np.testing.assert_allclose(
            centers[codes + offsets[:-1]], ref.inverse_transform(actual)
        )


@pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
def test_bin_edges_are_the_edges_of_the_transform(strategy):
    from sklearn.preprocessing import KBinsDiscretizer

    x = np.random.default_rng(11).gamma(2.0, 3.0, (50, 3))
    options = dict(n_bins=5, strategy=strategy)
    extra = {"quantile_method": "linear"} if strategy == "quantile" else {}
    ref = KBinsDiscretizer(encode="ordinal", subsample=None, **extra, **options).fit(x)
    model = roles.IntegerKBinsDiscretizer(return_centers=True, **options).fit(x)
    restored = model.from_n4me(model.to_n4me())
    edges, offsets = (model.fit_result_[k].ravel() for k in ("bin_edges", "bin_offsets"))
    np.testing.assert_array_equal(restored.fit_result_["bin_edges"].ravel(), edges)
    for j, codes in enumerate(model.transform(x).T):
        own = edges[offsets[j] + j : offsets[j + 1] + j + 1]
        np.testing.assert_allclose(own, ref.bin_edges_[j], rtol=1e-14)
        np.testing.assert_array_equal(np.searchsorted(own[1:-1], x[:, j], side="right"), codes)
        cut = roles.RangeDiscretizer(edges=own[1:-1]).fit(x[:, [j]])
        np.testing.assert_array_equal(cut.transform(x[:, [j]])[:, 0], codes)


def test_constant_and_tied_bins():
    x = np.array([[1.0, 3.0], [1.0, 3.0], [1.0, 3.0], [4.0, 3.0]])
    m = roles.IntegerKBinsDiscretizer(
        n_bins=2, strategy="quantile", return_centers=True, encode="onehot"
    ).fit(x)
    np.testing.assert_array_equal(m.transform(x), np.ones((4, 2)))
    np.testing.assert_array_equal(m.fit_result_["bin_centers"].ravel(), [2.5, 3.0])
    np.testing.assert_array_equal(m.fit_result_["bin_edges"].ravel(), [1.0, 4.0, 3.0, 3.0])


@pytest.mark.parametrize(
    "kind,whiten,per_level",
    [
        ("pca", False, True),
        ("pca", True, True),
        ("pca", True, False),
        ("svd", False, True),
    ],
)
def test_wavelet_subspaces(kind, whiten, per_level):
    pywt = pytest.importorskip("pywt")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(49, 42))
    z = rng.normal(size=(5, 42))

    def bands(a):
        parts = pywt.wavedec(a, "db2", mode="reflect", level=2)
        return parts if per_level else [np.concatenate(parts, axis=1)]

    blocks = []
    for train, query in zip(bands(x), bands(z), strict=True):
        mean = train.mean(0) if kind == "pca" else 0
        _, s, vt = np.linalg.svd(train - mean, full_matrices=False)
        scores = (query - mean) @ vt[:2].T
        if whiten:
            scores *= np.sqrt(len(x) - 1) / s[:2]
        blocks.append(scores)
    opts = {
        "family": "db2",
        "mode": "reflect",
        "max_level": 2,
        "n_components": 2,
        "per_level": per_level,
    }
    model = (
        roles.WaveletPCA(**opts, whiten=whiten)
        if kind == "pca"
        else roles.WaveletSVD(**opts)
    ).fit(x)
    actual = model.transform(z)
    np.testing.assert_allclose(abs(actual), abs(np.hstack(blocks)), atol=1e-11, rtol=0)
    np.testing.assert_array_equal(actual, model.from_n4me(model.to_n4me()).transform(z))


def test_wavelet_signed_features():
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(350).normal(size=(8, 24))
    bands = pywt.wavedec(x, "haar", mode="periodization", level=2)
    result = roles.WaveletFeatures(max_level=2, n_coeffs_per_level=8).fit_transform(x)
    for i, block in enumerate(bands):
        top = np.take_along_axis(block, np.argsort(-abs(block), axis=1), axis=1)[:, :8]
        expected = np.pad(top, ((0, 0), (0, 8 - top.shape[1])))
        np.testing.assert_allclose(
            result[:, 12 * i + 4 : 12 * i + 12], expected, atol=1e-13
        )
