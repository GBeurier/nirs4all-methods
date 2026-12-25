# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical conditioning of the native joint-SVD O2PLS profile."""

import numpy as np
import pytest
from n4m import roles
from pls4all import Config, Context, Pls4allError, Solver, o2pls_fit


def test_o2pls_is_invariant_to_predictor_units():
    rng = np.random.default_rng(2160)
    train = rng.normal(size=(64, 7))
    target = train @ rng.normal(size=(7, 4)) + rng.normal(size=(64, 4))
    query = rng.normal(size=(5, 7))
    scale = 2.0**-27

    with Context() as ctx, Config() as cfg:
        cfg.solver = Solver.SVD
        with o2pls_fit(ctx, cfg, train, target, 2, 1, 1) as model:
            reference = query @ model.matrix("coefficients")
        with o2pls_fit(ctx, cfg, scale * train, target, 2, 1, 1) as model:
            scaled = (scale * query) @ model.matrix("coefficients")

    np.testing.assert_allclose(scaled, reference, rtol=1e-12, atol=1e-12)
    role = roles.O2PLS().fit(scale * train, target)
    np.testing.assert_allclose(role.predict(scale * query), reference, rtol=1e-12, atol=1e-12)


def test_o2pls_refuses_an_orthogonal_count_without_residual_dimensions():
    rng = np.random.default_rng(2161)
    train = rng.normal(size=(32, 7))
    target = rng.normal(size=(32, 3))

    with Context() as ctx, Config() as cfg:
        cfg.solver = Solver.SVD
        with pytest.raises(Pls4allError, match="needs at least 4 targets, the data has 3"):
            o2pls_fit(ctx, cfg, train, target, 2, 1, 1)
        with pytest.raises(Pls4allError, match="needs at least 4 targets, the data has 1"):
            o2pls_fit(ctx, cfg, train, target[:, :1], 2, 1, 1)
        with pytest.raises(Pls4allError, match="needs at least 4 features, the data has 3"):
            o2pls_fit(ctx, cfg, train[:, :3], np.tile(target, 2), 2, 1, 1)


def test_o2pls_refuses_a_rank_deficient_bootstrap_covariance():
    rng = np.random.default_rng(2162)
    train = rng.normal(size=(32, 7))
    target = np.tile(train[:, :1], (1, 4))

    with Context() as ctx, Config() as cfg:
        cfg.solver = Solver.SVD
        with pytest.raises(Pls4allError, match="bootstrap covariance has insufficient rank"):
            o2pls_fit(ctx, cfg, train, target, 2, 1, 1)
