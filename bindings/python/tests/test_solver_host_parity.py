"""Guard canonical MethodResult solver selection across language bindings."""

import numpy as np
import pls4all
import pytest
from n4m import N4MError, roles
from n4m._impl import native


def test_continuum_direct_and_role_use_the_same_stone_brooks_fit():
    i = np.arange(1, 13)[:, None]
    j = np.arange(1, 9)[None, :]
    X = np.sin(i * j / 7) + i * j / 50
    y = 2 + X[:, 1] - 0.3 * X[:, 4]
    query = X[::2] + 0.031
    role = roles.ContinuumRegression(alpha=0.35, n_components=2).fit(X, y)
    expected = role.predict(query)
    fit = native.continuum_regression(X, y, alpha=0.35, n_components=2)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        cfg.n_components = 2
        with pls4all.continuum_regression_fit(ctx, cfg, X, y, alpha=0.35) as result:
            assert (
                fit["coefficients"].tobytes() == result.matrix("coefficients").tobytes()
            )
            with result.to_affine_model(ctx) as model:
                assert model.predict(ctx, query).tobytes() == expected.tobytes()


def test_pls_solver_canonical_names_and_kernel_alias():
    from pls4all import Solver
    from pls4all.sklearn import PLSRegression
    from pls4all.sklearn._base import _resolve_solver

    for solver in Solver:
        assert _resolve_solver(solver.name.lower()) == solver
    x = np.array(
        [
            [1.0, 3.0, 8.0, 20.0],
            [10.0, 11.0, 13.0, 18.0],
            [-7.0, -3.0, 2.0, 9.0],
            [5.0, 5.0, 5.0, 5.0],
        ]
    )
    y = np.array([1.0, 2.0, 4.0, 3.0])
    expected = (
        PLSRegression(n_components=1, solver=Solver.KERNEL_ALGORITHM)
        .fit(x, y)
        .predict(x)
    )
    for token in ("kernel_algorithm", "kernel-algorithm", "kernel"):
        np.testing.assert_array_equal(
            PLSRegression(n_components=1, solver=token).fit(x, y).predict(x), expected
        )


def test_missing_nipals_exhaustion_reports_one_based_component():
    rng = np.random.default_rng(815)
    x = rng.normal(size=(16, 5))
    x[1, 2] = np.nan
    y = rng.normal(size=(16, 2))
    model = roles.MissingAwareNIPALS(n_components=2, max_iter=1)
    with pytest.raises(
        N4MError, match="missing-aware NIPALS did not converge at component 1$"
    ):
        model.fit(x, y)
