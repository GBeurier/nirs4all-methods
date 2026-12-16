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
    for c in (z - x.mean(0)) @ train.T:

        def score(ids, c=c):
            return c[ids] @ np.linalg.solve(
                kernel[np.ix_(ids, ids)] + 0.8 * np.eye(len(ids)), response[ids]
            )

        expected.append(
            y.mean(0)
            + beta * score(np.argsort(-c)[:k])
            + (1 - beta) * score(np.arange(len(y)))
        )
    np.testing.assert_allclose(result["predictions"], expected, atol=2e-10, rtol=0)
    if os.getenv("N4M_FAMILY_INPUTS") and k == 3 and beta == 0.3:
        from benchmarks.cross_binding.family_primaries import record

        record("models.local.local_ridge", expected)
    np.testing.assert_array_equal(
        result["predictions"][::-1], f.run(x, y, X_target=z[::-1].copy())["predictions"]
    )


@pytest.mark.parametrize("beta", [0.35, 1.0])
def test_stock_local_ridge(beta):
    stock = pytest.importorskip("aom_nirs.ridge.local_ridge")
    x, y, z = sample()
    train = x - x.mean(0)
    matrices = (train @ train.T, (z - x.mean(0)) @ train.T, y - y.mean(0), y.mean(0))
    expected = beta * stock._local_predict(*matrices, k=7, alpha=0.9) + (
        1 - beta
    ) * stock._global_predict(*matrices, alpha=0.9)
    native = roles.LocalRidge(k=7, alpha=0.9, local_weight_beta=beta).run(
        x, y, X_target=z
    )
    np.testing.assert_allclose(native["predictions"], expected, atol=2e-10, rtol=0)


def test_equal_similarity_uses_first_training_row():
    f = roles.LocalRidge(k=1, alpha=1.0)
    x = np.array([[1.0], [1.0], [-2.0]])
    y = np.array([1.0, 2.0, -3.0])
    result = f.run(x, y, X_target=x[:1])
    np.testing.assert_allclose(np.ravel(result["predictions"]), [0.5], atol=1e-14)
    with pytest.raises(N4MError):
        f.run(x, y, X_target=np.ones((1, 2)))
