"""Public preflight bindings checked against analytic and NumPy references."""

import numpy as np
import pytest
from n4m.metrics import preflight as p


def test_pca_resolution_and_projection():
    x = np.array([[-2, 0, 7], [2, 0, 7], [0, -1, 7], [0, 1, 7]], dtype=float)
    result = p.pca(np.asfortranarray(x), 3)
    np.testing.assert_allclose(result.eigenvalues, [8 / 3, 2 / 3, 0], atol=1e-14)
    np.testing.assert_allclose(
        result.scores @ result.loadings, x - x.mean(0), atol=1e-14
    )
    np.testing.assert_array_equal(result.unresolved, [False, False, True])
    assert result.resolution > 0


def test_repeatability_and_summary_with_masks():
    a = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
    x = np.column_stack((a, a))
    mask = np.ones_like(x, dtype=bool)
    mask[-1, 1] = False
    result = p.repeatability(x, np.repeat([8, 2, 4], 2), valid_mask=mask)
    np.testing.assert_allclose(result.pooled_sd, [np.sqrt(2), np.sqrt(2)])
    np.testing.assert_allclose(result.icc, [15 / 17, np.nan])
    np.testing.assert_array_equal(result.status, [0, 2])
    s = p.summary([1, np.nan, 3, 7], valid_mask=[True, False, True, True])
    assert s.count == 3
    np.testing.assert_allclose(
        [s.minimum, s.maximum, s.mean, s.sample_sd, s.q25, s.median, s.q75],
        [1, 7, np.mean([1, 3, 7]), np.std([1, 3, 7], ddof=1), 2, 3, 5],
    )


def test_nearest_neighbors_and_local_contrast():
    result = p.nearest_neighbors(
        [[1], [6]],
        [[0], [2], [4]],
        3,
        query_groups=[9, 8],
        reference_groups=[9, 8, 8],
    )
    np.testing.assert_array_equal(result.indices, [[1, 2, -1], [0, -1, -1]])
    np.testing.assert_allclose(result.distances, [[1, 3, np.nan], [6, np.nan, np.nan]])
    effect = p.local_contrast([0, 1, 3], [[1], [0], [1]])
    assert effect.contrast == pytest.approx(4 / 7)
    assert effect.coverage == 1


def test_noise_proxy_and_snv():
    x = np.array([[3, 5, 7, 9, 11], [10, 9, 8, 7, 6]], dtype=float)
    noise = p.noise_proxy(x, 3, 1)
    np.testing.assert_allclose(noise.band_noise, [np.nan, 0, 0, 0, np.nan])
    np.testing.assert_array_equal(noise.band_counts, [0, 2, 2, 2, 0])
    assert noise.pooled == 0
    values = p.snv(x, groups=[0, 0], n_groups=1)
    expected = (
        (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    ).mean(0)
    np.testing.assert_allclose(values.values[0], expected, atol=1e-15)


def test_pairs_and_factor_association():
    pairs = p.pairs_within_tolerance([[0], [1], [3], [4]], 1, max_pairs=1)
    np.testing.assert_array_equal(pairs.indices, [[0, 1]])
    np.testing.assert_allclose(pairs.distances, [1])
    np.testing.assert_array_equal(pairs.query_flags, [True] * 4)
    assert pairs.total_pairs == 2
    assert pairs.candidate_pairs == 6
    cross = p.pairs_within_tolerance(
        [[1], [6]],
        1,
        reference=[[0], [2], [7]],
        query_groups=[9, 8],
        reference_groups=[9, 4, 8],
        max_pairs=8,
    )
    np.testing.assert_array_equal(cross.indices, [[0, 1]])
    np.testing.assert_array_equal(cross.reference_flags, [False, True, False])
    out = p.factor_association(
        [0, 2, 4, 6], [28, 28, -5, -5], permutations=19, seed=2**64 - 1
    )
    assert out.effect == pytest.approx(0.8)
    assert out.statistic == pytest.approx(8)
    assert out.permutations_executed == 19
    assert out.p_value == (out.exceedances + 1) / 20
