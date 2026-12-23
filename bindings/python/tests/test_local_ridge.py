"""Fixed local Ridge candidates on independent query rows."""

import os

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


def sample():
    rng = np.random.default_rng(1284)
    return rng.normal(size=(31, 13)), rng.normal(size=(31, 2)), rng.normal(size=(6, 13))


@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("k", [3, 15, 50])
def test_local_gram(k, beta):
    x, y, z = sample()
    f = roles.LocalRidge(k=k, alpha=0.8, local_weight_beta=beta)
    result = f.run(x, y, X_target=z)
    assert result["effective_neighbors"] == min(k, len(x))
    train = x - x.mean(0)
    response = y - y.mean(0)
    kernel = train @ train.T
    expected = []
    for query in z - x.mean(0):
        c = train @ query
        near = np.argsort(np.diag(kernel) - 2 * c, kind="stable")[:k]

        def score(ids, c=c):
            return c[ids] @ np.linalg.solve(
                kernel[np.ix_(ids, ids)] + 0.8 * np.eye(len(ids)), response[ids]
            )

        expected.append(
            y.mean(0) + beta * score(near) + (1 - beta) * score(np.arange(len(y)))
        )
    np.testing.assert_allclose(result["predictions"], expected, atol=2e-10, rtol=0)
    if os.getenv("N4M_FAMILY_INPUTS") and k == 3 and beta == 0.3:
        from benchmarks.cross_binding.family_primaries import record

        record("models.local.local_ridge", expected)
    np.testing.assert_array_equal(
        result["predictions"][::-1], f.run(x, y, X_target=z[::-1].copy())["predictions"]
    )


@pytest.mark.parametrize("beta", [0.35, 1.0])
def test_sklearn_neighbours_and_ridge(beta):
    neighbors = pytest.importorskip("sklearn.neighbors")
    ridge = pytest.importorskip("sklearn.linear_model").Ridge
    x, y, z = sample()
    train, query, response = x - x.mean(0), z - x.mean(0), y - y.mean(0)

    def fit(ids):
        # The centring of the training set holds for every neighbourhood.
        model = ridge(alpha=0.9, fit_intercept=False, solver="svd")
        return model.fit(train[ids], response[ids]).coef_

    near = neighbors.NearestNeighbors(n_neighbors=7).fit(train).kneighbors(query)[1]
    everything = fit(np.arange(len(x)))
    expected = np.array(
        [
            y.mean(0) + (beta * fit(ids) + (1 - beta) * everything) @ row
            for ids, row in zip(near, query, strict=True)
        ]
    )
    native = roles.LocalRidge(k=7, alpha=0.9, local_weight_beta=beta).run(
        x, y, X_target=z
    )
    np.testing.assert_allclose(native["predictions"], expected, atol=2e-10, rtol=0)


def test_neighbours_are_near_rather_than_extreme():
    # The centred inner product with the query 4 is largest for the row 9.
    x = np.array([[0.0], [1.0], [2.0], [9.0]])
    result = roles.LocalRidge(k=1, alpha=1.0).run(
        x, x[:, 0], X_target=np.array([[4.0]])
    )
    np.testing.assert_allclose(np.ravel(result["predictions"]), [3.5], atol=1e-14)


def test_equal_distance_uses_first_training_row():
    f = roles.LocalRidge(k=1, alpha=1.0)
    x = np.array([[1.0], [1.0], [-2.0]])
    y = np.array([1.0, 2.0, -3.0])
    result = f.run(x, y, X_target=x[:1])
    np.testing.assert_allclose(np.ravel(result["predictions"]), [0.5], atol=1e-14)
    with pytest.raises(N4MError):
        f.run(x, y, X_target=np.ones((1, 2)))
