"""Rank and coefficient safeguards for the public EMSC transformer."""

import numpy as np
import pytest
from n4m import N4MError, roles


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("width", [10, 16, 30, 40, 64, 100, 128])
def test_constant_reference_is_refused_at_fit(degree, width):
    with pytest.raises(N4MError, match="rank-deficient"):
        roles.EMSC(degree=degree).fit(np.ones((5, width)))


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_linear_reference_requires_degree_zero(degree):
    train = np.tile(np.arange(30.0), (5, 1))
    if degree:
        with pytest.raises(N4MError, match="rank-deficient"):
            roles.EMSC(degree=degree).fit(train)
        return
    model = roles.EMSC(degree=degree).fit(train)
    np.testing.assert_allclose(model.transform(train), train, atol=1e-12)
    query = np.random.default_rng(42).normal(size=train.shape)
    design = np.column_stack((train[0], np.ones(30)))
    scale, offset = np.linalg.lstsq(design, query.T, rcond=None)[0]
    expected = (query - offset[:, None]) / scale[:, None]
    np.testing.assert_allclose(model.transform(query), expected, rtol=1e-11, atol=1e-11)


def test_numerical_rank_and_zero_coefficient():
    t = np.linspace(-1, 1, 64)
    shape = np.cos(8 * t)
    for amplitude in (1e-15, 1e-8):
        ref = t**2 + amplitude * shape
        design = np.column_stack([ref, np.ones_like(t), t, t**2])
        if np.linalg.matrix_rank(design) < 4:
            with pytest.raises(N4MError, match="rank-deficient"):
                roles.EMSC().fit(ref[None])
        else:
            roles.EMSC().fit(ref[None])
    model = roles.EMSC().fit(shape[None])
    for slope in (0.0, np.finfo(float).eps / 2):
        with pytest.raises(N4MError, match="NUMERICAL_FAILURE"):
            model.transform(slope * shape[None])
