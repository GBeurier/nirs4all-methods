# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""EPO (Roger, Chauchard and Bellon-Maurel 2003) against a reference written from the paper.

D holds the differences between spectra of the same sample under several
external conditions (X minus its sample means); P holds the k leading right
singular vectors of D; the filtered spectra are (x - m)(I - P P') + m.
"""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError
from n4m.domain_adaptation.orthogonalization import EPO


def paired_design(seed=2003, samples=12, conditions=(20.0, 25.0, 30.0, 35.0), cols=50):
    rng = np.random.default_rng(seed)
    axis = np.linspace(0, 1, cols)

    def band(centre, width):
        return np.exp(-0.5 * ((axis - centre) / width) ** 2)

    pure = np.vstack([band(0.3, 0.05), band(0.6, 0.07), band(0.85, 0.04)])
    g1 = band(0.35, 0.08) - band(0.42, 0.08)
    g2 = band(0.7, 0.15)
    conc = rng.uniform(0.2, 1.0, size=(samples, 3))
    t = np.tile(np.asarray(conditions) - 27.5, samples)
    x = np.repeat(conc, len(conditions), axis=0) @ pure
    x += np.outer(t, g1) * 0.04 + np.outer(t**2, g2) * 0.002
    x += 0.002 * rng.normal(size=x.shape)
    groups = np.repeat(np.arange(samples) * 7 + 3, len(conditions))
    return (
        x,
        groups,
        np.tile(conditions, samples),
        rng.normal(size=(8, cols)) * 0.1 + x[:8],
    )


def roger(x, groups, k, scale, new):
    means = {g: x[groups == g].mean(axis=0) for g in np.unique(groups)}
    d = x - np.vstack([means[g] for g in groups])
    p = np.linalg.svd(d, full_matrices=False)[2][:k].T
    m = x.mean(axis=0) if scale else 0.0
    return (new - m) - (new - m) @ p @ p.T + m, d


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("scale", [True, False])
def test_groups_projection_matches_the_paper(k, scale):
    x, groups, _, new = paired_design()
    expected, d = roger(x, groups, k, scale, new)
    role = roles.EPO(differences="groups", n_components=k, scale=scale).fit(
        x, groups=groups
    )
    np.testing.assert_allclose(role.transform(new), expected, rtol=1e-10, atol=1e-12)
    handle = EPO(scale=scale, n_components=k)
    np.testing.assert_allclose(
        handle.fit(x, groups=groups).transform(new), expected, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        handle.fit(x, differences=d).transform(new), expected, rtol=1e-10, atol=1e-12
    )
    restored = roles.NativeEstimator.from_n4me(role.to_n4me())
    np.testing.assert_array_equal(restored.transform(new), role.transform(new))


def test_groups_projection_refuses_more_directions_than_the_differences_hold():
    x, groups, _, _ = paired_design()
    with pytest.raises(N4MError, match="n_components"):
        roles.EPO(differences="groups", n_components=37).fit(x, groups=groups)
    with pytest.raises(N4MError, match="groups"):
        roles.EPO(differences="groups").fit(x)
    with pytest.raises(N4MError):
        EPO(n_components=2).fit(x, groups=groups).transform_with_d(x, np.zeros(len(x)))


def test_regression_projection_removes_the_parameter_direction():
    """fit(X, d): P = B / ||B||, the nirs4all SDK EPO projector (SDK 1.4.1 on)."""
    x, _, d, new = paired_design()
    m = x.mean(axis=0)
    dc = d - d.mean()
    b = dc @ (x - m) / (dc @ dc)
    p = b / np.linalg.norm(b)
    expected = (new - m) - np.outer((new - m) @ p, p) + m
    role = roles.EPO().fit(x, d)
    np.testing.assert_allclose(role.transform(new), expected, rtol=1e-10, atol=1e-12)
    handle = EPO().fit(x, d)
    np.testing.assert_allclose(handle.transform(new), expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(
        handle.transform_with_d(new, d[: len(new)]), handle.transform(new)
    )
    with pytest.raises(ValueError, match="n_components"):
        EPO(n_components=2).fit(x, d)


@pytest.mark.parametrize("with_external_parameter", [False, True])
def test_regression_mode_requires_y(with_external_parameter):
    x, _, d, _ = paired_design()
    inputs = {"external_parameter": d} if with_external_parameter else {}
    with pytest.raises(N4MError, match="missing required fit input 'y'"):
        roles.EPO().fit(x, **inputs)
