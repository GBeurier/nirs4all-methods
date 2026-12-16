# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Recursive moments compared with independent weighted batch fits."""

import os

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize("factor", [1.0, 0.97, 0.85])
@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("scale", [True, False])
def test_weighted_ikpls(factor, targets, scale):
    reference = pytest.importorskip("ikpls.numpy")
    rng = np.random.default_rng(815)
    x, y, z = (rng.normal(size=s) for s in ((48, 9), (48, targets), (11, 9)))
    y[:, 0] += x[:, 2] * np.linspace(-1, 1, len(x))
    m = roles.ExponentialPLS(
        forgetting_factor=factor, scale_x=scale, scale_y=scale
    ).fit(x, y)
    ref = reference.PLS(algorithm=2, ddof=0, scale_X=scale, scale_Y=scale)
    ref.fit(x, y, A=2, sample_weight=factor ** np.arange(len(x) - 1, -1, -1))
    np.testing.assert_allclose(
        m.predict(z).reshape(-1, targets),
        ref.predict(z, n_components=2).reshape(-1, targets),
        atol=1e-12,
        rtol=1e-10,
    )
    restored = roles.ExponentialPLS.from_n4me(m.to_n4me())
    if os.getenv("N4M_FAMILY_INPUTS") and factor == 0.97 and scale and targets == 2:
        from benchmarks.cross_binding.family_primaries import record

        record("models.specialized.exponential_pls", ref.predict(z, n_components=2))
    np.testing.assert_array_equal(restored.predict(z).ravel(), m.predict(z).ravel())
    np.testing.assert_array_equal(restored.transform(z), m.transform(z))


def test_chronological_line():
    x = np.arange(20.0)
    y = np.sin(x)
    w = 0.9 ** np.arange(19, -1, -1)
    design = np.column_stack((x, np.ones_like(x)))
    expected = design @ np.linalg.solve(
        design.T @ (design * w[:, None]), design.T @ (w * y)
    )
    m = roles.ExponentialPLS(forgetting_factor=0.9, n_components=1).fit(x[:, None], y)
    np.testing.assert_allclose(m.predict(x[:, None]).ravel(), expected, atol=1e-12)
    with pytest.raises(RuntimeError):
        roles.ExponentialPLS(forgetting_factor=0).fit(x[:, None], y)
