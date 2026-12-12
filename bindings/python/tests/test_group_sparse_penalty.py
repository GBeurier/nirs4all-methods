"""Check the direct gPLS binding against the estimator role."""

import numpy as np
import pls4all
from n4m import roles


def test_group_sparse_pls_direct_and_role_are_bit_identical():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 8))
    Y = X[:, [0, 3]] + 0.3 * X[:, [7, 1]]
    query = rng.normal(size=(7, 8))
    groups = [2, 4, 9, 2, 4, 2, 9, 2]
    params = {"keep_groups": [2, 1], "mode": "canonical", "scale": False}
    role = roles.GroupSparsePLS(n_components=2, **params).fit(
        X, Y, feature_groups=groups
    )
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        cfg.n_components = 2
        with (
            pls4all.group_sparse_pls_fit(ctx, cfg, X, Y, groups, **params) as result,
            result.to_affine_model(ctx) as model,
        ):
            assert model.predict(ctx, query).tobytes() == role.predict(query).tobytes()
