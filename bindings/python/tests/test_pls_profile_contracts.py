# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""PLS profiles in response units, against scikit-learn, pyopls or their paper."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


def data():
    x = np.random.default_rng(8).normal(size=(60, 12)) * np.arange(1, 13)
    return x, 50 + x[:, 0] - 0.2 * x[:, 3] + 0.5 * x[:, 5]


def two_components(scale):
    def reference(x, y, query):
        return PLSRegression(2, scale=scale).fit(x, y).predict(query)

    return reference


def gram_regression(x, y, query):
    """Direct kernel PLS: the doubly centred Gram matrix takes the place of X."""
    gram, cross = x @ x.T, query @ x.T
    mean = gram.mean(axis=0)
    gram_c = gram - gram.mean(axis=1, keepdims=True) - mean + gram.mean()
    cross_c = cross - cross.mean(axis=1, keepdims=True) - mean + gram.mean()
    return PLSRegression(2, scale=False).fit(gram_c, y).predict(cross_c)


def robust(weighting):
    return roles.RobustPLS(
        weighting=weighting, max_irls_iter=100, scale_x=True, scale_y=True, tol=1e-6
    )


def kernel(variant):
    return roles.PLSRegression(solver="kernel_algorithm", kernel_variant=variant)


# With one response, one orthogonal and one predictive OPLS component span the
# same space as two PLS components (Trygg and Wold 2002). The profiles without a
# reference here have their own reference tests.
@pytest.mark.parametrize(
    "model,reference",
    [
        (roles.PLSRegression(solver="simpls"), two_components(True)),
        (kernel("ikpls1"), two_components(True)),
        (kernel("ikpls2"), two_components(True)),
        (roles.PLSRegression(solver="nipals", sparse_alpha=0.01, tol=1e-12), None),
        (roles.OPLS(n_components=2, pls_components=1), two_components(True)),
        (roles.ExponentialPLS(forgetting_factor=0.99), None),
        (robust("huber"), None),
        (robust("tukey"), None),
        (roles.KernelPLS(kernel="linear", scale_y=True), gram_regression),
        (roles.KOPLS(kernel="linear", scale_y=True), two_components(False)),
        (roles.LWPLS(n_neighbors=40, lambda_in_similarity=1.0), None),
        (roles.MBPLS(standardize=True), None),
    ],
    ids=[
        "simpls", "ikpls1", "ikpls2", "sparse", "opls", "exponential", "huber",
        "tukey", "kernel", "kopls", "lwpls", "mbpls",
    ],
)
def test_profile_keeps_response_units_and_replays(model, reference):
    x, y = data()
    query = x[48:]
    blocks = model.input_requirements()["blocks"] == "required"
    operands = {"blocks": [5, 7]} if blocks else {}
    params = {k: v for k, v in model.get_params().items() if v is not None}
    pipeline = roles.RolePipeline([(model._method_id, params)])
    predictions = pipeline.fit(x[:48], y[:48], **operands).predict(query)
    assert predictions.shape == (12,)
    assert np.isfinite(predictions).all()

    shifted = clone(model).fit(x[:48], y[:48] + 30, **operands).predict(query)
    np.testing.assert_allclose(shifted, predictions + 30, rtol=0, atol=1e-10)
    doubled = clone(model).fit(x[:48], 2 * y[:48], **operands).predict(query)
    np.testing.assert_allclose(doubled, 2 * predictions, rtol=0, atol=1e-10)

    ((_, state, _),) = pipeline.export_states(allow_training_rows=True)
    replay = roles.NativeEstimator.from_n4me(state).predict(query)
    np.testing.assert_array_equal(replay, predictions)
    if reference is not None:
        expected = np.ravel(reference(x[:48], y[:48], query))
        np.testing.assert_allclose(predictions, expected, rtol=0, atol=1e-10)


def test_interval_search_scores_the_inner_folds_before_the_refit():
    x, y = data()
    x_train, y_train, folds = x[:50], y[:50], np.arange(50) % 5
    model = roles.IntervalSelect(
        n_components=2, interval_width=4, interval_step=4, search="forward_stepwise",
        max_steps=1, scoring="r2", cv=5, component_selection="fixed",
    ).fit(x_train, y_train, fold_ids=folds)
    expected = []
    for start in (0, 4, 8):
        window = x_train[:, start : start + 4]
        scores = []
        for fold in range(5):
            held = folds == fold
            fitted = PLSRegression(2, scale=False).fit(window[~held], y_train[~held])
            scores.append(r2_score(y_train[held], fitted.predict(window[held])))
        expected.append(np.mean(scores))
    np.testing.assert_allclose(
        model.fit_result_["first_step_r2"].ravel(), expected, rtol=0, atol=1e-10
    )
    columns = model.get_support(indices=True)
    np.testing.assert_array_equal(columns, 4 * np.argmax(expected) + np.arange(4))
    np.testing.assert_array_equal(model.transform(x[50:]), x[50:, columns])
    refit = roles.PLSRegression(n_components=2, solver="simpls", scale_x=False, scale_y=False)
    refit.fit(model.transform(x_train), y_train)
    reference = PLSRegression(2, scale=False).fit(x_train[:, columns], y_train)
    np.testing.assert_allclose(
        refit.predict(model.transform(x[50:])).ravel(),
        reference.predict(x[50:, columns]).ravel(),
        rtol=0,
        atol=1e-10,
    )


def test_dynamic_pls_uses_only_present_and_past_query_rows():
    x, y = data()
    model = roles.DynamicPLS(n_components=2, lags=2)
    result = model.run(x[:48], y[:48], X_target=x[48:])
    np.testing.assert_array_equal(result["row_indices"], np.arange(2, 12))
    assert np.isfinite(result["predictions"]).all()
    for last in range(3, 12):
        # Rows after `last` are absent. The earlier predictions must not move.
        partial = model.run(x[:48], y[:48], X_target=x[48 : 48 + last])
        np.testing.assert_allclose(
            np.ravel(partial["predictions"]),
            np.ravel(result["predictions"])[: last - 2],
            rtol=0,
            atol=1e-12,
        )


def locally_weighted_pls(x, y, query, components, width):
    """Kim et al. 2011, with the similarity exp(-d / sd(d) / width)."""
    predictions = []
    for row in query:
        distance = np.linalg.norm(x - row, axis=1)
        weight = np.exp(-distance / distance.std(ddof=1) / width)
        centre, prediction = weight @ x / weight.sum(), weight @ y / weight.sum()
        xc, yc, qc = x - centre, y - prediction, row - centre
        for _ in range(components):
            direction = xc.T @ (weight * yc)
            direction /= np.linalg.norm(direction)
            score, target = xc @ direction, qc @ direction
            norm = score @ (weight * score)
            loading, slope = xc.T @ (weight * score) / norm, yc @ (weight * score) / norm
            prediction += target * slope
            xc, yc, qc = xc - np.outer(score, loading), yc - score * slope, qc - target * loading
        predictions.append(prediction)
    return np.array(predictions)


def test_local_weighted_pls_matches_the_published_algorithm():
    rng = np.random.default_rng(42)
    axis = np.linspace(950, 2450, 128)
    x = 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * rng.normal(size=(50, 128))
    y = 3 * x[:, 0] - x[:, 2] + rng.normal(0, 0.01, 50)
    scaler = StandardScaler().fit(x[:40, :12])
    train, query = scaler.transform(x[:40, :12]), scaler.transform(x[40:, :12])
    model = roles.LWPLS(n_components=2, n_neighbors=40, lambda_in_similarity=1.0)
    np.testing.assert_allclose(
        np.ravel(model.fit(train, y[:40]).predict(query)),
        locally_weighted_pls(train, y[:40], query, 2, 1.0),
        rtol=0,
        atol=1e-12,
    )


def test_nearest_rows_mode_is_scikit_learn_pls_on_these_rows():
    x, y = data()
    train, query = x[:48], x[48:]
    wrappers = pytest.importorskip("pls4all.sklearn")

    def expected(target, rows, k):
        mean, deviation = train.mean(0), train.std(0, ddof=1)
        z, q = (train - mean) / deviation, (rows - mean) / deviation
        nearest = np.argsort(((q[:, None] - z) ** 2).sum(2), axis=1)[:, :k]
        return np.array([
            PLSRegression(3, scale=True).fit(train[i], target[i]).predict(r[None]).ravel()
            for i, r in zip(nearest, rows)])

    for k in (12, 20, 48):
        model = roles.LWPLS(n_components=3, n_neighbors=k, mode="knn").fit(train, y[:48])
        np.testing.assert_allclose(
            np.reshape(model.predict(query), (-1, 1)), expected(y[:48], query, k),
            rtol=0, atol=1e-10)
        # The wrapper uses this mode. It predicts its training rows only.
        wrapper = wrappers.LWPLSRegression(n_components=3, n_neighbors=k).fit(train, y[:48])
        np.testing.assert_allclose(
            np.reshape(wrapper.predict(train), (-1, 1)), expected(y[:48], train, k),
            rtol=0, atol=1e-10)


def test_opls_does_not_scale_the_corrected_matrix_twice():
    pyopls = pytest.importorskip("pyopls")
    x, y = data()
    orthogonal = pyopls.OPLS(n_components=1, scale=True).fit(x[:48], y[:48])
    expected = PLSRegression(1, scale=False).fit(orthogonal.transform(x[:48]), y[:48])
    actual = roles.OPLS(n_components=2, pls_components=1).fit(x[:48], y[:48])
    np.testing.assert_allclose(
        np.ravel(actual.predict(x[48:])),
        np.ravel(expected.predict(orthogonal.transform(x[48:]))),
        rtol=0,
        atol=1e-10,
    )
