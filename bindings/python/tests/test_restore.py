# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical and interface regression tests for restored spectral roles."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from n4m import N4MError, roles
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[3]


def test_defaults_and_zero():
    x = np.random.default_rng(42).uniform(0.05, 1, (40, 128))
    axis = np.linspace(1200, 2100, 128)
    for cls, params, kw in [
        (roles.Temperature, {"temperature_delta": 0}, {"axis": axis}),
        (roles.DeadBand, {"probability": 0}, {}),
        (roles.BatchEffect, {"offset_std": 0, "gain_std": 0, "slope_std": 0}, {}),
    ]:
        out = cls().augment(x, **kw)
        assert np.all(np.any(x != out, axis=1))
        if cls is roles.DeadBand:
            sizes = (x != out).sum(1)
            assert min(sizes) >= 10 and max(sizes) <= 30
        assert cls(**params).augment(x, **kw).tobytes() == x.tobytes()


@pytest.mark.parametrize("index", range(16))
def test_model_comparison(index):
    from parity.model_comparison_reference import cases, reference

    x, params = list(cases())[index]
    if params.get("test") == "wilcoxon":
        # Earlier versions approximate the p-value of small samples with ties.
        pytest.importorskip("scipy", minversion="1.17")
    if params.get("posthoc") == "nemenyi":
        pytest.importorskip("scikit_posthocs")
    if params.get("posthoc") == "holm" or params.get("mcnemar_method") in (
        "corrected",
        "uncorrected",
    ):
        pytest.importorskip("statsmodels")
    got = roles.ModelComparison(**params).run(np.asfortranarray(x))
    for key, value in reference(x, params).items():
        np.testing.assert_allclose(got[key], value, atol=1e-10, rtol=0)


def test_refusals():
    x = np.arange(20.0).reshape(-1, 2)
    for params in [
        {"test": "corrected_t"},
        {"test": "mcnemar"},
        {"test": "friedman"},
    ]:
        with pytest.raises(N4MError):
            roles.ModelComparison(**params).run(x)
    with pytest.raises(N4MError, match="no output"):
        roles.CropTransformer(start=-1, end=-2).fit(x)
    with pytest.raises(ValueError, match="x_only=True"):
        roles.SPXYFold(y_metric=None)
    with pytest.raises(ValueError, match="conflicts"):
        list(roles.SPXYFold(x_only=True, y_metric="hamming").split(x))
    with pytest.raises(N4MError, match="groups"):
        list(roles.SPXYGroupFold().split(x, x[:, 0]))
    with pytest.raises(N4MError):
        list(roles.KennardStone(pca_components=1.5).split(x))


def test_caret_and_r(tmp_path):
    from parity.model_comparison_reference import DEMSAR, cases

    if not shutil.which("Rscript"):
        pytest.skip("R is not available")
    if subprocess.run(
        [
            "Rscript",
            "-e",
            'quit(status=as.integer(!all(c("caret","klaR","pls") %in% rownames(installed.packages()))))',
        ],
        check=False,
    ).returncode:
        pytest.skip("caret, klaR and pls are required for live reference")
    rng = np.random.default_rng(998)
    x = rng.normal(size=(60, 9))
    y = np.arange(60) % 3
    q = rng.normal(size=(14, 9))
    for name, v in [
        ("train", np.column_stack([y, x])),
        ("query", q),
        ("scores", next(cases())[0]),
        ("blocks", DEMSAR),
    ]:
        np.savetxt(tmp_path / name, v)
    subprocess.run(
        ["Rscript", "--vanilla", ROOT / "parity/restore_reference.R"],
        cwd=tmp_path,
        check=True,
    )
    for kind in ("softmax", "Bayes"):
        model = roles.PLSDA(
            n_components=1, scale_x=False, scale_y=False, probability=kind.lower()
        ).fit(x, y)
        np.testing.assert_allclose(
            model.predict_proba(q), np.loadtxt(tmp_path / kind), atol=1e-12, rtol=0
        )
        if kind == "Bayes":
            assert sum(model.predict(q) != model.predict_proba(q).argmax(1)) == 5
    results = [roles.ModelComparison(**params).run(a) for a, params in cases()]
    np.testing.assert_allclose(
        [results[i]["p_value"] for i in [0, 11, 12, 14]]
        + results[14]["adjusted_p_values"].ravel().tolist(),
        np.loadtxt(tmp_path / "tests"),
        atol=1e-12,
    )


@pytest.mark.parametrize("cls", [roles.PLSDA, roles.OPLSDA, roles.PLSLDA])
def test_probability_pipeline(cls):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(45, 7))
    y = np.arange(len(x)) % 3
    default = cls().fit(x, y)
    for params in [{}] if cls is roles.PLSLDA else [{}, {"probability": "bayes"}]:
        model = cls(**params).fit(x, y)
        p = model.predict_proba(x)
        np.testing.assert_allclose(p.sum(1), 1)
        if not params:
            np.testing.assert_allclose(p, softmax(model.decision_function(x), axis=1))
        np.testing.assert_array_equal(default.predict(x), model.predict(x))
        pipe = roles.RolePipeline([(cls._method_id, params)]).fit(x, y)
        for obj in [
            clone(model).fit(x, y),
            cls.from_n4me(model.to_n4me()),
            pipe,
            roles.RolePipeline.from_states(pipe.steps, pipe.export_states()),
        ]:
            np.testing.assert_array_equal(obj.predict_proba(x), p)


def test_filter_banks():
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(44).normal(size=(2, 515))
    assert set(roles.Wavelet._enum_choices["family"]) == set(
        pywt.wavelist(kind="discrete")
    )
    for name in pywt.wavelist(kind="discrete"):
        for mode in ("zero", "symmetric", "reflect", "periodization"):
            for signal in [x, x[:, :13]]:
                w = roles.Wavelet(family=name, mode=mode)
                actual = w.fit_transform(signal)
                expected = np.hstack(pywt.dwt(signal, name, mode=mode))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
        a, d = pywt.dwt(x, name, mode="periodization")
        cutoff = (
            np.median(abs(d), axis=1, keepdims=True)
            / 0.6745
            * np.sqrt(2 * np.log(x.shape[1]))
        )
        ref = pywt.idwt(
            a, np.sign(d) * np.maximum(abs(d) - cutoff, 0), name, mode="periodization"
        )
        got = roles.WaveletDenoise(family=name, level=1).fit_transform(x)
        np.testing.assert_allclose(got, ref[:, : x.shape[1]], rtol=0, atol=1e-13)
    for cls in [roles.WaveletPCA, roles.WaveletSVD, roles.WaveletFeatures]:
        a = np.random.default_rng(3).normal(size=(16, 128))
        w = cls(family="bior2.2").fit(a)
        np.testing.assert_array_equal(
            w.transform(a), cls.from_n4me(w.to_n4me()).transform(a)
        )


def test_negative_crop():
    x = np.arange(54.0).reshape(6, 9)
    for start, end in [(-8, -1), (0, -2), (-3, 100), (-200, 3)]:
        m = roles.CropTransformer(start=start, end=end).fit(x)
        np.testing.assert_array_equal(m.transform(x), x[:, start:end])
        np.testing.assert_array_equal(
            type(m).from_n4me(m.to_n4me()).transform(x), x[:, start:end]
        )


def test_splitters():
    x = np.random.default_rng(4).normal(size=(35, 6))
    y = x[:, 2]
    for cls in [roles.KennardStone, roles.KMeans, roles.SPlitSplitter]:
        assert np.isfinite(cross_val_score(Ridge(), x, y, cv=cls())).all()
        np.testing.assert_array_equal(
            next(cls().split(x, y, ["unused"]))[0], next(cls().split(x))[0]
        )
    x = np.column_stack([x, x[:, 1]])
    v, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    for metric in ("correlation", "chebyshev", "mahalanobis"):
        for fraction in (0, 0.75):
            k = (
                np.searchsorted(np.cumsum(s**2), fraction * sum(s**2)) + 1
                if fraction
                else 6
            )
            z = v[:, :k] if metric == "mahalanobis" else x
            if fraction and metric != "mahalanobis":
                z = v[:, :k] * s[:k]
            if fraction and metric == "correlation":
                continue  # Refused, see test_undefined_distances
            dist = cdist(
                z, z, metric="euclidean" if metric == "mahalanobis" else metric
            )
            selected = list(np.unravel_index(dist.argmax(), dist.shape))
            while len(selected) < 18:
                ds = dist[:, selected].min(1)
                ds[selected] = -1
                selected.append(ds.argmax())
            opts = {"metric": metric, "pca_components": fraction}
            got = next(roles.KennardStone(n_train=18, **opts).split(x))[0]
            np.testing.assert_array_equal(np.sort(got), np.sort(selected))
            for cls in [roles.SPXY, roles.SPXYFold, roles.SPXYGroupFold]:
                groups = np.arange(len(x)) // 2
                assert len(list(cls(**opts).split(x, y, groups))) >= 1
    assert len(list(roles.SPXYFold(x_only=True).split(x))) == 5


def test_undefined_distances():
    x = np.random.default_rng(1).normal(size=(12, 30))
    y = x[:, 0]
    groups = np.arange(12) // 2
    for cls in [roles.KennardStone, roles.SPXY, roles.SPXYFold, roles.SPXYGroupFold]:
        for params, text in [
            ({"metric": "mahalanobis"}, "distances are equal"),
            ({"metric": "mahalanobis", "pca_components": 11}, "distances are equal"),
            ({"metric": "correlation", "pca_components": 3}, "arbitrary signs"),
        ]:
            with pytest.raises(N4MError, match=text):
                list(cls(**params).split(x, y, groups))
        assert list(cls(metric="mahalanobis", pca_components=10).split(x, y, groups))


@pytest.mark.parametrize("pairs", [1, 2, 7, 40])
def test_mid_p_with_equal_counts(pairs):
    from scipy.stats import binom

    x = np.repeat([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], pairs, axis=0)
    test = roles.ModelComparison(test="mcnemar", mcnemar_method="mid_p")
    expected = 1 - binom.pmf(pairs, 2 * pairs, 0.5) / 2
    assert test.run(x)["p_value"] == pytest.approx(expected, abs=1e-12)


def test_legacy_splitter_aliases():
    from n4m.model_selection import splitters

    x = np.random.default_rng(42).normal(size=(30, 7))
    with pytest.raises(ValueError, match="x_only=True"):
        splitters.SPXYFold(y_metric=None)
    folds = splitters.SPXYFold(x_only=True, metric="chebyshev")
    assert len(list(folds.split(x, ["unused"], ["unused"]))) == 5
    np.testing.assert_array_equal(
        splitters.KennardStone(metric="correlation").split(x, x[:, 0], ["unused"])[0],
        next(roles.KennardStone(metric="correlation").split(x))[0],
    )


def test_whitened_kennard_stone_against_prospectr(tmp_path):
    if not shutil.which("Rscript"):
        pytest.skip("R is not available")
    x = np.random.default_rng(411).normal(size=(35, 7))
    np.savetxt(tmp_path / "spectra", x)
    result = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
        if (!requireNamespace("prospectr", quietly=TRUE)) quit(status=2L)
        x <- as.matrix(read.table("spectra"))
        for (pc in c(0.75, 4)) {
            s <- prospectr::kenStone(x, k=18, metric="mahal", pc=pc)
            cat(sort(s$model)-1L, "\n")
        }
        """,
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode == 2:
        pytest.skip("prospectr is not available")
    result.check_returncode()
    expected = np.fromstring(result.stdout, sep=" ", dtype=int).reshape(2, 18)
    for pc, train in zip([0.75, 4], expected):
        sampler = roles.KennardStone(
            metric="mahalanobis", pca_components=pc, n_train=18
        )
        np.testing.assert_array_equal(np.sort(next(sampler.split(x))[0]), train)


def test_paper_cars():
    x = np.random.default_rng(0).normal(size=(12, 4))
    draws = [np.arange(12), [0, 1, 2, 0], np.arange(12), [0] * 4]
    opts = {"n_components": 1, "n_runs": 2, "n_folds": 3, "n_variables_ratio_end": 0.5}
    new = roles.CARS(**opts).fit(x, x[:, 0], draws=draws)
    old = roles.CARS(**opts, preset="libpls_1_95").fit(x, x[:, 0], draws=draws)
    np.testing.assert_array_equal(new.selected_indices_, [0])
    np.testing.assert_array_equal(old.selected_indices_, [0, 1, 2])
    assert new.fit_result_["best_rmsecv"] < 1e-13
    ref = roles.CARS(n_runs=4).fit(x, x[:, 0])
    np.testing.assert_allclose(
        ref.fit_result_["ratio_by_run"].ravel(), np.geomspace(1, 0.5, 4)
    )


def test_paper_uve():
    rng = np.random.default_rng(52)
    x = rng.normal(size=(30, 9))
    y = x[:, 1] + rng.normal(size=30)
    draws = [np.arange(30)] + [rng.permutation(24) for _ in range(10)]
    m = roles.UVE(n_components=1, preset="cai_li_shao_2008", n_runs=10).fit(
        x, y, draws=draws
    )

    def fit(x, y):
        return PLSRegression(n_components=1, scale=False).fit(x, y)

    coefs = np.array([fit(x[r[:12]], y[r[:12]]).coef_.ravel() for r in draws[1:]])
    stability = abs(coefs.mean(0)) / coefs.std(0, ddof=1)
    rank = np.argsort(-stability)
    np.testing.assert_allclose(
        m.fit_result_["real_stability_scores"].ravel(), stability
    )
    path = []
    for i in range(1, 10):
        a = x[:, rank[:i]]
        pred = fit(a[:24], y[:24]).predict(a[24:]).ravel()
        path.append(np.mean((pred - y[24:]) ** 2) ** 0.5)
    np.testing.assert_allclose(m.fit_result_["assessment_rmse"].ravel(), path)
    np.testing.assert_array_equal(m.selected_indices_, rank[: 1 + np.argmin(path)])


@pytest.mark.parametrize(
    "selector",
    [
        roles.IntervalSelect(interval_width=4, scale_x=True),
        roles.IntervalSelect(interval_width=4, scale_x=True, search="forward_stepwise"),
        roles.BiPLS(n_intervals=3, n_components=2, scale_x=True),
        roles.BiPLS(
            n_intervals=3, n_components=2, procedure="simpls_stepwise", scale_x=True
        ),
        roles.SiPLS(interval_width=4, n_components=2, scale_x=True),
    ],
)
def test_intervals(selector):
    x = np.random.default_rng(31).normal(size=(30, 12))
    y = x[:, 0] - x[:, 9] + x[:, 4]
    fitted = clone(selector).fit(x, y)
    z = x * np.geomspace(0.01, 100, x.shape[1])
    other = clone(selector).fit(z, y)
    np.testing.assert_array_equal(fitted.selected_indices_, other.selected_indices_)
    np.testing.assert_allclose(fitted.transform(x), other.transform(z), atol=1e-12)
    np.testing.assert_allclose(fitted.transform(x).std(0, ddof=1), 1)
    replay = type(fitted).from_n4me(fitted.to_n4me())
    np.testing.assert_array_equal(replay.transform(x), fitted.transform(x))


def test_interval_scaling_uses_only_training_rows():
    rng = np.random.default_rng(98)
    x = rng.normal(size=(30, 9))
    folds = np.arange(30) % 3
    x[folds == 0, 2] *= 19
    y = x[:, 3] + 0.1 * x[:, 2] + rng.normal(size=30)
    actual = roles.IntervalSelect(n_components=2, interval_width=4, scale_x=True).fit(
        x, y, fold_ids=folds
    )
    errors = []
    for start in range(6):
        w = x[:, start : start + 4]
        prediction = np.empty_like(y)
        for fold in range(3):
            hold = folds == fold
            sd = w[~hold].std(0, ddof=1)
            ref = PLSRegression(n_components=2, scale=False).fit(
                w[~hold] / sd, y[~hold]
            )
            prediction[hold] = ref.predict(w[hold] / sd).ravel()
        errors.append(np.sqrt(np.mean((prediction - y) ** 2)))
    np.testing.assert_allclose(
        actual.fit_result_["rmse"].ravel(), errors, atol=1e-10, rtol=0
    )
