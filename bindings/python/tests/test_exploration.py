"""Public exploration roles on irregular spectra, tied neighbours and unbalanced repeats."""

from __future__ import annotations

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import (
    UMAP,
    PairedDistances,
    RepetitionSpread,
    SpectralDescriptors,
    SpectralNoiseProxy,
)
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import trapezoid
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
from scipy.stats import linregress
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


def test_paired_distances() -> None:
    rng = np.random.default_rng(375)
    for n, p in [(19, 6), (7, 32)]:
        x = rng.normal(size=(n, p))
        y = x * 0.4 + rng.normal(size=x.shape)
        extra = rng.normal(size=(n + 2, p)) * np.arange(1, p + 1)
        for metric, ref in [
            ("euclidean", "euclidean"),
            ("manhattan", "cityblock"),
            ("cosine", "cosine"),
            ("correlation", "correlation"),
            ("spectral_angle", "cosine"),
        ]:
            expected = cdist(x, y, ref).diagonal()
            if metric == "spectral_angle":
                expected = np.arccos(1 - expected)
            result = PairedDistances(metric=metric, quantiles=[0, 0.2, 0.9, 1]).run(
                np.asfortranarray(x), y
            )
            assert_allclose(result["distances"].ravel(), expected, rtol=0, atol=1e-12)
            assert result["missing_count"] == 0
            assert_allclose(
                [result["mean"], result["std"]],
                [expected.mean(), expected.std()],
                rtol=0,
                atol=1e-12,
            )
            assert_allclose(
                result["quantiles"].ravel(),
                np.quantile(expected, [0, 0.2, 0.9, 1]),
                rtol=0,
                atol=1e-12,
            )
        for source, z in [("both", np.vstack((x, y))), ("first", x), ("user", extra)]:
            kwargs = {"X_target": z} if source == "user" else {}
            cov = LedoitWolf().fit(z)
            expected = cdist(x, y, "mahalanobis", VI=cov.precision_).diagonal()
            result = PairedDistances(metric="mahalanobis", covariance=source).run(
                x, y, **kwargs
            )
            assert_allclose(result["distances"].ravel(), expected, rtol=0, atol=1e-10)
            assert_allclose(result["shrinkage"], cov.shrinkage_, atol=1e-13)
            model = PCA(n_components=3, svd_solver="full").fit(z)
            expected = np.linalg.norm(model.transform(x) - model.transform(y), axis=1)
            result = PairedDistances(
                metric="pca", covariance=source, n_components=3
            ).run(x, y, **kwargs)
            assert_allclose(result["distances"].ravel(), expected, rtol=0, atol=1e-10)


def test_distance_domain() -> None:
    x = np.array([[0.0, 0.0], [1, 0], [1, 1]])
    y = np.array([[1.0, 2.0], [1, 1e-13], [3, 4]])
    for metric in ["spectral_angle", "cosine", "correlation"]:
        r = PairedDistances(metric=metric).run(x, y)
        assert np.isnan(r["distances"][0, 0])
        assert r["missing_count"] == (2 if metric == "correlation" else 1)
        if metric == "spectral_angle":
            assert_allclose(r["distances"][1, 0], 1e-13, rtol=1e-14)
    with pytest.raises(N4MError, match="equal shape"):
        PairedDistances().run(x, y[:, :1])
    with pytest.raises(N4MError, match="covariance"):
        PairedDistances(metric="mahalanobis").run(x[:1], y[:1])
    with pytest.raises(N4MError, match="target_domain"):
        PairedDistances(metric="mahalanobis", covariance="user").run(x, y)
    wide = np.random.default_rng(83).normal(size=(5, 30000))
    role = PairedDistances(metric="mahalanobis")
    out = role.run(wide, wide + 1)["distances"]
    assert_allclose(
        role.run(wide * 1e-80, (wide + 1) * 1e-80)["distances"], out, rtol=1e-12
    )


def test_repetition_spread() -> None:
    rng = np.random.default_rng(376)
    ids = np.array([30, -3, 30, 7, -3, 30, 42, -3, 7, 30])
    x = rng.normal(size=(len(ids), 5))
    ref = rng.normal(size=x.shape)
    levels = np.unique(ids)
    means = np.array([x[ids == i].mean(0) for i in ids])
    repeats = ids != 42
    for center in ["mean", "leave_one_out", "first", "reference"]:
        targets = means.copy()
        for i, key in enumerate(ids):
            if center == "leave_one_out" and repeats[i]:
                targets[i] = np.delete(x, i, axis=0)[np.delete(ids, i) == key].mean(0)
            elif center == "first":
                targets[i] = x[ids == key][0]
            elif center == "reference":
                targets[i] = ref[i]
        for metric in ["euclidean", "mahalanobis", "pca"]:
            kwargs = {}
            if metric == "mahalanobis":
                cov = LedoitWolf(assume_centered=True).fit((x - means)[repeats])
                kwargs["VI"] = cov.precision_
            expected = (
                cdist(x, targets, "euclidean" if metric == "pca" else metric, **kwargs)
                .diagonal()
                .copy()
            )
            expected[~repeats] = np.nan
            r = RepetitionSpread(center=center, metric=metric).run(
                x, ref if center == "reference" else None, groups=ids
            )
            assert_allclose(r["distances"].ravel(), expected, rtol=0, atol=1e-10)
            assert_array_equal(r["group_ids"], levels)
            assert_array_equal(r["sample_count"], [3, 2, 4, 1])
            assert_array_equal(r["sample_valid_count"], [3, 2, 4, 0])
            assert r["missing_count"] == r["singleton_count"] == 1
            for key, fn in [("mean", np.mean), ("std", np.std), ("max", np.max)]:
                assert_allclose(
                    r["sample_" + key].ravel(),
                    [fn(expected[ids == i]) for i in levels],
                    rtol=0,
                    atol=1e-10,
                )
    with pytest.raises(N4MError, match="reference"):
        RepetitionSpread(center="reference").run(x, groups=ids)
    r = RepetitionSpread(metric="mahalanobis").run(x, groups=np.arange(len(x)))
    assert np.isnan(r["distances"]).all() and r["singleton_count"] == len(x)


def test_spectral_descriptors() -> None:
    rng = np.random.default_rng(377)
    x = rng.normal(size=(9, 17))
    x[0, 2:5] = 4
    x[1, 3] = 0
    axis = np.cumsum(rng.uniform(size=x.shape[1])) + 820
    op = SpectralDescriptors().fit(x, axis=axis)
    expected = []
    for y in x:
        line = linregress(axis, y)
        peaks, props = find_peaks(y, prominence=0)
        dif = np.diff(y, n=2)
        sigma = np.median(abs(dif - np.median(dif))) * 1.4826 / np.sqrt(6)
        expected.append(
            [
                y.min(),
                y.max(),
                np.ptp(y),
                y.mean(),
                y.std(),
                np.linalg.norm(y),
                np.sqrt(np.mean(y**2)),
                trapezoid(y, axis),
                trapezoid(abs(y), axis),
                line.slope,
                line.intercept,
                len(peaks),
                props["prominences"].max(initial=0),
                sigma,
                abs(y).mean() / sigma,
                abs(np.diff(y)).mean(),
                0,
                0,
                (y == 0).sum(),
                (abs(y) >= abs(x).max()).sum(),
            ]
        )
    z = op.transform(x)
    assert_allclose(z, expected, rtol=0, atol=1e-10)
    assert_allclose(
        z[:, 13], SpectralNoiseProxy().run(x)["noise_sigma_values"].ravel(), atol=1e-14
    )
    assert_array_equal(op.from_n4me(op.to_n4me()).transform(x), z)
    flipped = SpectralDescriptors(descriptors="area,absolute_area,slope").fit(
        x[:, ::-1], axis=axis[::-1]
    )
    assert_allclose(flipped.transform(x[:, ::-1]), z[:, [7, 8, 9]] * [-1, 1, 1], rtol=1e-11)
    assert op.fit_result_["column_names"][13] == "noise"
    assert op.transform(x[:1])[0, -1] == 3
    with pytest.raises(N4MError, match="unknown spectral descriptor"):
        SpectralDescriptors(descriptors="mean,typo").fit(x)
    with pytest.raises(N4MError, match="monotone"):
        SpectralDescriptors().fit(x, axis=np.ones(x.shape[1]))


def test_descriptor_quality_and_fitted_threshold() -> None:
    x = np.array([[0.0, 2, 3, 4, 5]])
    q = np.array([[0.0, np.inf, np.nan, 6, 7], [0.0, 2, 3, 4, 4]])
    op = SpectralDescriptors().fit(x)
    assert_array_equal(op.transform(q)[:, -4:], [[1, 1, 1, 2], [0, 0, 1, 0]])
    assert np.isnan(op.transform(q)[0, :-4]).all()
    picked = SpectralDescriptors(
        descriptors="saturated_count, area, mean",
        saturation_threshold=4,
        ignore_missing=True,
    ).fit(x)
    assert_allclose(picked.transform(q[:1]), [[2, 15.5, 13 / 3]])
    assert picked.fit_result_["column_names"] == ["saturated_count", "area", "mean"]


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "correlation"])
def test_umap(metric: str) -> None:
    rng = np.random.default_rng(378)
    x = rng.normal(size=(48, 7))
    x[1] = x[0]
    q = rng.normal(size=(5, 7))
    model = UMAP(n_epochs=25, metric=metric, n_neighbors=9, seed=12).fit(x)
    assert model.contains_training_rows_
    with pytest.raises(N4MError):
        model.to_n4me()
    loaded = model.from_n4me(model.to_n4me(allow_training_rows=True))
    assert_array_equal(model.transform(x), model.fit_result_["embedding"])
    partial = x.copy()
    partial[-1] = q[0]
    assert_array_equal(loaded.transform(partial)[:2], model.transform(x[:2]))
    assert_array_equal(loaded.transform(q), model.transform(q))
    assert_array_equal(
        model.transform(q), np.vstack([loaded.transform(row[None, :]) for row in q])
    )
    assert_array_equal(model.fit_result_["neighbors"][:2, :2], [[0, 1], [1, 0]])
    assert np.isfinite(model.transform(x)).all()
    assert_array_equal(
        model.transform(x),
        UMAP(n_epochs=25, metric=metric, n_neighbors=9, seed=12).fit_transform(
            np.asfortranarray(x)
        ),
    )


def test_umap_limits() -> None:
    x = np.arange(20.0)[:, None]
    for k in [20, 21]:
        with pytest.raises(N4MError, match="n_neighbors"):
            UMAP(n_neighbors=k).fit(x)
    with pytest.raises(N4MError, match="min_dist"):
        UMAP(min_dist=1.2).fit(x)
    with pytest.raises(N4MError, match="direction"):
        UMAP(metric="correlation").fit(x)
    assert np.isfinite(
        UMAP(init="random", n_epochs=10).fit_transform(np.ones((24, 3)))
    ).all()
    assert UMAP(init="pca", n_components=3, n_epochs=5).fit_transform(
        np.random.default_rng(35).normal(size=(40, 5))
    ).shape == (40, 3)


@pytest.mark.parametrize("count", [2, 3, 7])
def test_umap_keeps_separate_groups_apart(count: int) -> None:
    """Groups without a common neighbour: each has its own start and its own place."""
    rng = np.random.default_rng(379)
    label = np.repeat(np.arange(count), 24)
    x = rng.normal(size=(len(label), 6)) + 60 * rng.normal(size=(count, 6))[label]
    fit = UMAP().fit(x).fit_result_
    assert not (label[fit["head"].astype(int)] != label[fit["tail"].astype(int)]).any()
    for layout in (fit["initial"], fit["embedding"]):
        assert np.isfinite(layout).all()
    near = np.argsort(cdist(fit["embedding"], fit["embedding"]), axis=1)[:, 1:6]
    assert_array_equal(label[near], np.repeat(label[:, None], 5, axis=1))
    assert_array_equal(UMAP().fit_transform(x * 1024), fit["embedding"])


def test_seeded_projection_matches_other_hosts() -> None:
    x = np.fromfunction(
        lambda i, j: ((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37, (24, 4)
    )
    q = np.array([[1.0, 4, 9, 16], [7, 2, 11, 1]])
    fit = UMAP().fit(x)
    replay = fit.from_n4me(fit.to_n4me(allow_training_rows=True))
    expected = [
        [2.7112391355810948, -3.6971358554013514],
        [2.509964951710539, -3.6994081114833],
    ]
    assert_array_equal(fit.transform(q), expected)
    assert_array_equal(replay.transform(q), expected)


def test_scale_extremes() -> None:
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, 23, 5))
    for metric in ("euclidean", "pca", "mahalanobis"):
        op = PairedDistances(metric=metric)
        base = op.run(x, y)
        for factor in (1e-180, 1e180):
            scaled = op.run(x * factor, y * factor)
            unit = factor if metric != "mahalanobis" else 1
            for key in ("distances", "mean", "std", "quantiles"):
                assert_allclose(scaled[key] / unit, base[key], rtol=1e-11, atol=0)
    with pytest.raises(N4MError, match="finite"):
        PairedDistances().run(x, y * np.nan)
    with pytest.raises(N4MError):
        PairedDistances(metric="mahalanobis", covariance="user").run(
            x, y, X_target=x[:, :-1]
        )
    fit = UMAP(n_epochs=2).fit(x).fit_result_
    for factor in (1e-180, 1e180):
        scaled = UMAP(n_epochs=2).fit(x * factor).fit_result_
        assert_array_equal(scaled["neighbors"], fit["neighbors"])
        assert_allclose(scaled["sigma"] / factor, fit["sigma"], rtol=1e-12)
