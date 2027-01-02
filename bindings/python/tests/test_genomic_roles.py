"""Public marker roles, including the common five-language prediction case."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import GBLUP, RKHS, LDPrune, MarkerQC
from sklearn.base import clone

X = np.array(
    [
        [0, 0, 1],
        [0, 1, np.nan],
        [1, 0, 1],
        [1, 1, 0],
        [2, 1, 0],
        [2, 2, 2],
        [1, 0, 1],
        [0, 2, 0],
        [1, 1, 2],
        [2, 2, 2],
    ]
)
Y = np.array([1.0, 2, 5, 1, 4, 6, 3, 0, 2, 5])
QUERY = np.array([[0, 2, np.nan], [2, 0, 1]])


@pytest.mark.parametrize(
    "role,expected",
    [
        (GBLUP(), [1.1275958495028804, 4.672404150497119]),
        (RKHS(), [1.8006643291939177, 3.817084745871445]),
        (GBLUP(relationship="standardized", reml=False), None),
        (GBLUP(relationship="additive_dominance"), None),
        (GBLUP(relationship="additive_epistasis"), None),
        (GBLUP(method="approximate"), None),
        (GBLUP(method="approximate", relationship="standardized"), None),
        (GBLUP(method="approximate", relationship="additive_dominance"), None),
    ],
)
def test_prediction_replay(role, expected) -> None:
    fit = clone(role).fit(X, Y)
    result = fit.fit_result_
    assert result["method"] == [getattr(role, "method", "exact")]
    var = result["variance"].ravel()
    assert result["heritability"] == pytest.approx(sum(var[:-1]) / sum(var))
    assert result["variance_se"].shape == result["variance_mcse"].shape
    np.testing.assert_allclose(
        fit.predict(X), result["intercept"] + result["blup"].sum(axis=0), atol=1e-10
    )
    if getattr(role, "method", None) == "approximate":
        assert result["solver_residuals"].max() <= role.solver_tol
        assert result["likelihood_mcse"] > 0
        assert result["variance_mcse"].max() > 0
    retained = isinstance(role, RKHS) or role.relationship.startswith("additive_")
    assert fit.contains_training_rows_ == retained
    if retained:
        with pytest.raises(N4MError, match="TRAINING_ROWS"):
            fit.to_n4me()
    else:
        mean = np.nanmean(X, axis=0)
        np.testing.assert_allclose(
            fit.predict(QUERY), fit.predict(np.where(np.isnan(QUERY), mean, QUERY))
        )
    pred = fit.predict(QUERY)
    if expected is not None:
        np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-9)
    state = fit.to_n4me(allow_training_rows=retained)
    replay = role.from_n4me(state)
    np.testing.assert_array_equal(replay.predict(QUERY), pred)
    assert replay.to_n4me(allow_training_rows=retained) == state
    with pytest.raises(N4MError):
        role.from_n4me(state[:-2])
    with pytest.raises(N4MError, match="variation"):
        fit.fit(X, Y * 0)
    np.testing.assert_array_equal(fit.predict(QUERY), pred)
    np.testing.assert_array_equal(fit.fit(X, Y).predict(QUERY), pred)
    for wrong in (QUERY[:, 1:], QUERY + 3):
        with pytest.raises((N4MError, ValueError)):
            replay.predict(wrong)


def test_weighted_repeated_plots_and_segments() -> None:
    ids = np.repeat(np.arange(len(X)), [3, 1, 2, 1, 2, 1, 1, 1, 2, 2])
    weights = 1 + ids % 4
    x = X[ids]
    y = Y[ids] + np.arange(len(ids)) % 2
    fit = GBLUP().fit(x, y, groups=ids, sample_weight=weights)
    result = fit.fit_result_
    np.testing.assert_allclose(result["frequency"].ravel(), np.nanmean(X, axis=0) / 2)
    a, e = result["variance"].ravel()
    m = np.nan_to_num(X - np.nanmean(X, axis=0))
    p = result["frequency"].ravel()
    k = m @ m.T / (2 * p @ (1 - p))
    precision = np.linalg.inv(a * k[ids][:, ids] + np.diag(e / weights))
    intercept = (precision @ y).sum() / precision.sum()
    np.testing.assert_allclose(
        fit.predict(X), intercept + a * k[:, ids] @ precision @ (y - intercept)
    )
    x[0, 0] = 2
    with pytest.raises(N4MError, match="genotype"):
        fit.fit(x, y, groups=ids)
    with pytest.raises(N4MError, match="sample_weight"):
        fit.fit(x, y, sample_weight=weights * 0)
    segments = GBLUP(by_segment=True).fit(X, Y, feature_groups=[9, 9, 2])
    np.testing.assert_array_equal(segments.fit_result_["term_segments"], [9, 2])
    assert len(segments.fit_result_["variance"]) == 3
    np.testing.assert_array_equal(
        segments.predict(QUERY), segments.from_n4me(segments.to_n4me()).predict(QUERY)
    )


def test_single_marker_and_refusals() -> None:
    assert GBLUP().fit(X[:, :1], Y).predict([[np.nan]])[0] == pytest.approx(Y.mean())
    with pytest.raises(N4MError, match="confounded"):
        GBLUP(by_segment=True).fit(X[:, [0, 0]], Y, feature_groups=[1, 2])
    with pytest.raises(N4MError, match="zero residual variance"):
        GBLUP().fit(X[:, :1], X[:, 0])
    with pytest.raises(N4MError, match="needs [0-9]+ bytes.*approximate"):
        GBLUP(memory_limit=1).fit(X, Y)
    with pytest.raises(N4MError, match="REML"):
        GBLUP(method="approximate", reml=False).fit(X, Y)
    for model in (GBLUP(), RKHS()):
        with pytest.raises(N4MError, match="variation"):
            model.fit(np.ones_like(X), Y)
        with pytest.raises(N4MError, match="doses"):
            model.fit(X - 1, Y)


def test_training_only_selection() -> None:
    panel = np.column_stack([X, X[:, 0], np.ones(10), np.full(10, np.nan)])
    for role, aux, kept in [
        (MarkerQC(max_missing=0), {}, [0, 1, 3]),
        (LDPrune(), {"feature_groups": [1] * 6}, [0, 1, 2]),
        (
            LDPrune(),
            {"feature_groups": [1] * 3 + [2] * 3, "axis": [0, 1, 2, 0, 1, 2]},
            [0, 1, 2, 3],
        ),
        (LDPrune(threshold=1), {"feature_groups": [1] * 6}, [0, 1, 2, 3]),
    ]:
        model = clone(role).fit(panel, **aux)
        np.testing.assert_array_equal(model.selected_indices_, kept)
        query = 2 - panel[::-1]
        state = model.to_n4me()
        for fitted in (model, model.from_n4me(state)):
            np.testing.assert_array_equal(fitted.transform(query), query[:, kept])
            for bad in (query[:, :3], query + 4):
                with pytest.raises((ValueError, N4MError)):
                    fitted.transform(bad)
        with pytest.raises(N4MError):
            model.fit(panel + 4, **aux)
        assert model.fit(panel, **aux).to_n4me() == state
    with pytest.raises(N4MError, match="feature_groups"):
        LDPrune().fit(X)
    with pytest.raises(N4MError, match="positions"):
        LDPrune().fit(X, feature_groups=[1, 1, 1], axis=[0, 2, 1])
    with pytest.raises(N4MError, match="Hardy"):
        MarkerQC(min_hwe=0.01).fit(X / 2)


def test_inclusive_qc_cutoffs() -> None:
    panel = np.full((10, 3), 2.0)
    panel[0] = 0
    panel[3:, 1] = np.nan
    panel[2:, 2] = np.nan
    model = MarkerQC(max_missing=0.7, min_maf=0.1).fit(panel)
    np.testing.assert_array_equal(model.selected_indices_, [0, 1])


def test_probe_errors_against_exact_reml() -> None:
    exact = GBLUP().fit(X, Y).fit_result_
    for seed in range(375, 381):
        result = GBLUP(method="approximate", seed=seed).fit(X, Y).fit_result_
        for field in ("variance", "likelihood"):
            error = np.abs(result[field] - exact[field])
            assert np.all(error <= 3 * result[field + "_mcse"])


@pytest.mark.parametrize("role", [GBLUP(), RKHS()])
def test_query_isolation_and_marker_order(role) -> None:
    fit = clone(role).fit(X, Y)
    saved = fit.to_n4me(allow_training_rows=True)
    perturbed = QUERY.copy()
    perturbed[1] = 2 - perturbed[1]
    expected = fit.predict(QUERY)
    assert fit.predict(perturbed)[0] == expected[0]
    assert fit.to_n4me(allow_training_rows=True) == saved
    perm = [2, 0, 1]
    reordered = clone(role).fit(X[:, perm], Y)
    np.testing.assert_allclose(
        reordered.predict(QUERY[:, perm]), expected, rtol=0, atol=1e-9
    )


def test_pruning_at_an_observed_correlation():
    rng = np.random.default_rng(9)
    X = rng.binomial(2, 0.4, (40, 60)).astype(float)
    X[:, 30:50] = X[:, :20]
    rows = rng.integers(0, 40, 20)
    X[rows, np.arange(30, 50)] = rng.integers(0, 3, 20)
    R2 = np.corrcoef(X, rowvar=False) ** 2
    for window in (17, 35, 60):
        for threshold in (R2[3, 33] * (1 - 1e-12), R2[3, 33] * (1 + 1e-12), 0.1):
            kept = []
            for j in range(60):
                if all(j - i >= window or R2[i, j] <= threshold for i in kept):
                    kept.append(j)
            m = LDPrune(window_size=window, threshold=threshold)
            m.fit(X, feature_groups=np.zeros(60, dtype=int))
            assert list(m.selected_indices_) == kept
