# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Statistics, clustering and assignment procedure roles through the Python host.

Each generated role class runs the native procedure and must give, bit for
bit, the outputs of the dedicated Python wrapper of the same kernel
(``n4m.metrics.diagnostics``), keep the identifiers of its categorical
operands, and refuse unused or missing inputs and kernel-domain violations.
"""

from __future__ import annotations

import numpy as np
import pytest

from n4m import roles
from n4m._errors import N4MError
from n4m.metrics import diagnostics as ref

I64_MIN = np.iinfo(np.int64).min
I64_MAX = np.iinfo(np.int64).max


def grid(rows: int, cols: int, salt: int = 0) -> np.ndarray:
    """Values on a 1/1000 grid in [0.5, 1.5): inside every numerical domain."""
    i = np.arange(rows)[:, None] + salt
    j = np.arange(cols)[None, :] + 3 * salt
    return 0.5 + ((i * 7919 + j * 104729 + 13 + i * j * 31) % 1000) / 1000.0


def same(actual, expected) -> None:
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def column(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


@pytest.mark.parametrize("name,dedicated", [("BhAdjust", ref.bh_adjust), ("HolmAdjust", ref.holm_adjust)])
def test_adjustments_follow_the_dedicated_function(name, dedicated):
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.0, 1.0, 0.5, 0.04])
    out = getattr(roles, name)().run(column(p))
    assert set(out) == {"adjusted"}
    same(out["adjusted"].ravel(), dedicated(p))
    for bad in (1.5, -0.1, np.nan, 1e-310):
        q = p.copy()
        q[2] = bad
        with pytest.raises(N4MError):
            getattr(roles, name)().run(column(q))
    with pytest.raises(N4MError, match="y"):
        getattr(roles, name)().run(column(p), p)
    with pytest.raises(N4MError):
        getattr(roles, name)().run(grid(len(p), 2))


def test_bh_oracle():
    adjusted = roles.BhAdjust().run(column([0.01, 0.04, 0.03, 0.2]))["adjusted"].ravel()
    np.testing.assert_allclose(adjusted, [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=0, atol=1e-15)


def test_regression_scores():
    y = grid(17, 1, 2).ravel()
    pred = grid(17, 1, 5).ravel()
    out = roles.RegressionScores().run(column(pred), y)
    expected = ref.regression_scores(y, pred)
    assert set(out) == {"rmse", "mae", "r2_significand", "r2_exponent"}
    for key in out:
        assert out[key] == getattr(expected, key)
    flat = roles.RegressionScores().run(column(pred), np.full(17, 0.75))
    assert flat["r2_significand"] == 0.0
    historical = roles.RegressionScores(constant_target="undefined").run(
        column(pred), np.full(17, 0.75)
    )
    assert np.isnan(historical["r2_significand"])
    with pytest.raises(N4MError, match="y"):
        roles.RegressionScores().run(column(pred))

@pytest.mark.parametrize("scale", [1e-200, 3.2e-162, 1e200, 16 * float.fromhex("0x0.0000000000001p-1022")])
def test_regression_roles_preserve_extreme_squared_moments(scale):
    actual = np.array([0.0, scale])
    pred = np.zeros(2)
    scores = roles.RegressionScores().run(column(pred), actual)
    assert (scores["r2_significand"], scores["r2_exponent"]) == (-1.0, 0.0)
    assert scores["mae"] == scale / 2
    metrics = roles.RegressionMetrics(conventions="extended").run(column(pred), actual)
    assert metrics["r2"] == -1.0
    assert metrics["rpd"] == 1.0
    assert roles.RegressionMetrics().run(column(actual), pred)["r2"] == 0.0


def test_correlation_test_and_exact_association():
    x, y = grid(14, 1, 1).ravel(), grid(14, 1, 9).ravel()
    out = roles.CorrelationTest(method="spearman", n_permutations=199, seed=11).run(column(x), y)
    expected = ref.correlation_test(x, y, method="spearman", permutations=199, seed=11)
    for key in (
        "coefficient",
        "distinct_x",
        "distinct_y",
        "log10_permutation_bound",
        "p_value",
        "exceedances",
        "permutations_executed",
    ):
        assert out[key] == getattr(expected, key)
    assert out["permutations_executed"] == 199
    with pytest.raises(N4MError):
        roles.CorrelationTest(method="spearman", n_permutations=199, seed=11).run(
            column(x[:1]), y[:1]
        )

    factor = np.array([I64_MIN] * 3 + [5] * 3 + [I64_MAX] * 3)
    targets = np.array([1.0, 2.5, 0.5, 3.0, 2.0, 4.0, 1.5, 3.5, 0.25])
    got = roles.FactorAssociationExact().run(grid(9, 2), targets, labels=factor)
    exact = ref.factor_association_exact(factor, targets, max_arrangements=1_000_000)
    assert got["arrangements"] == exact.arrangements == 1680
    for key in ("p_value", "min_p_value", "max_statistic"):
        assert got[key] == getattr(exact, key)
    with pytest.raises(N4MError, match="arrangements"):
        roles.FactorAssociationExact(max_arrangements=100).run(
            grid(9, 2), targets, labels=factor
        )


def test_partition_comparison_keeps_int64_identifiers():
    a = np.array([I64_MIN, I64_MIN, 9, 9, 4, 4, 9, I64_MIN])
    b = np.array([-1, I64_MAX, -1, I64_MAX, I64_MAX, -1, I64_MAX, -1])
    out = roles.AdjustedRandIndex().run(grid(8, 1), labels=a, groups=b)
    assert out["ari"] == ref.adjusted_rand_index(a, b)
    with pytest.raises(N4MError, match="groups"):
        roles.AdjustedRandIndex().run(grid(8, 1), labels=a)

    la = np.array([0, 0, 1, 1, 2, 2, -1, 0, 1])
    lb = np.array([0, 1, 1, 1, 0, -1, 0, 0, 1])
    got = roles.ClusterJaccardMatrix(n_clusters_a=3, n_clusters_b=2).run(
        grid(9, 1), labels=la, groups=lb
    )
    expected = ref.cluster_jaccard_matrix(la, lb, 3, 2)
    same(got["jaccard"], expected.jaccard)
    same(got["intersections"], expected.intersections)
    same(got["sizes_a"], expected.sizes_a)
    same(got["sizes_b"], expected.sizes_b)
    with pytest.raises(N4MError, match="100 million"):
        roles.ClusterJaccardMatrix(n_clusters_a=100_000, n_clusters_b=100_000).run(
            grid(9, 1), labels=la, groups=lb
        )
    with pytest.raises(N4MError, match="n_clusters"):
        roles.ClusterJaccardMatrix().run(grid(9, 1), labels=la, groups=lb)


def test_linear_sum_assignment():
    cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2], [np.inf, 7, 1]], dtype=np.float64)
    out = roles.LinearSumAssignment().run(cost)
    rows, cols = ref.linear_sum_assignment(cost)
    same(out["row_ind"], rows)
    same(out["col_ind"], cols)
    assert out["n_assigned"] == len(rows)
    bad = cost.copy()
    bad[1, 2] = np.nan
    with pytest.raises(N4MError):
        roles.LinearSumAssignment().run(bad)


def test_hdbscan():
    n = 40
    points = np.empty((n, 2))
    for i in range(n):
        centre = 0.0 if i < n // 2 else 6.0
        points[i] = centre + 0.4 * (grid(1, 2, i)[0] - 1.0)
    out = roles.Hdbscan(min_cluster_size=6, min_samples=4, selection_method="leaf").run(points)
    expected = ref.hdbscan(points, 6, 4, selection="leaf")
    same(out["labels"], expected.labels)
    same(out["membership"].ravel(), expected.membership)
    same(out["outlier_scores"].ravel(), expected.outlier_scores)
    same(out["persistence"].ravel(), expected.persistence)
    same(out["tree_parent"], expected.tree.parent)
    same(out["tree_stability"].ravel(), expected.tree.stability)
    assert out["n_clusters"] == 2
    # min_samples left unset is min_cluster_size.
    unset = roles.Hdbscan(min_cluster_size=7).run(points)
    same(unset["labels"], ref.hdbscan(points, 7, 7).labels)
    with pytest.raises(N4MError):
        roles.Hdbscan(min_samples=n + 1).run(points)


def test_pca_monitor():
    reference = grid(30, 4, 1)
    monitored = grid(10, 4, 8) + 0.35
    out = roles.PCAMonitor(max_components=2, n_folds=5, alpha=0.1).run(
        reference, X_target=monitored
    )
    expected = ref.pca_monitor(reference, monitored, 2, 5, alpha=0.1)
    same(out["eigenvalues"].ravel(), expected.eigenvalues)
    same(out["reference_t2"].ravel(), expected.reference_t2)
    same(out["monitored_q"].ravel(), expected.monitored_q)
    same(out["above_counts"], expected.above_counts)
    same(out["undetermined_counts"], expected.undetermined_counts)
    for key in ("t2_limit", "q_limit", "tolerance", "condition_number", "centroid_t2"):
        assert out[key] == getattr(expected, key)
    assert out["effective_components"] == expected.effective_components
    with pytest.raises(N4MError, match="target_domain"):
        roles.PCAMonitor(max_components=2).run(reference)
    with pytest.raises(N4MError):
        roles.PCAMonitor(max_components=5).run(reference, X_target=monitored)


def design():
    n, k = 24, 3
    x = grid(n, k, 2)
    level = np.arange(n) % 3
    x += 0.3 * level[:, None]
    term = np.where(level == 0, I64_MIN, np.where(level == 1, 7, 1_000_000_007)).astype(np.int64)
    strata = np.array([-5, 40, 41, 1000], dtype=np.int64)[np.arange(n) // 6]
    condition = np.where(np.arange(n) % 2 == 0, 3, 8).astype(np.int64)
    return x, term, strata, condition


def test_permanova_schemes():
    x, term, strata, condition = design()
    unrestricted = roles.Permanova(n_permutations=99, seed=5).run(x, labels=term)
    expected = ref.permanova(x, term, permutations=99, seed=5)
    assert unrestricted["pseudo_f"] == expected.pseudo_f
    assert unrestricted["p_value"] == expected.p_value
    assert unrestricted["ss_term"] == expected.ss_term
    assert unrestricted["ss_exponent"] == expected.ss_exponent
    assert unrestricted["exceedances"] == expected.exceedances
    assert unrestricted["n_term_levels"] == expected.n_term_levels == 3

    stratified = roles.Permanova(scheme="stratified", n_permutations=99, seed=5).run(
        x, labels=term, groups=strata
    )
    expected = ref.permanova(x, term, strata=strata, permutations=99, seed=5)
    assert stratified["pseudo_f"] == expected.pseudo_f
    assert stratified["ss_covariates"] == expected.ss_covariates
    assert stratified["n_strata"] == expected.n_strata == 4
    assert stratified["p_value"] == expected.p_value

    lane = roles.Permanova(scheme="freedman_lane", n_permutations=99, seed=5).run(
        x, labels=term, groups=condition
    )
    expected = ref.permanova(x, term, conditions=condition.reshape(-1, 1), permutations=99, seed=5)
    assert lane["pseudo_f"] == expected.pseudo_f
    assert lane["reduced_rank"] == expected.reduced_rank
    assert lane["p_value"] == expected.p_value
    assert "n_strata" not in lane

    with pytest.raises(N4MError, match="groups"):
        roles.Permanova().run(x, labels=term, groups=strata)
    with pytest.raises(N4MError, match="groups"):
        roles.Permanova(scheme="stratified").run(x, labels=term)
    far = x.copy()
    far[0, 0], far[0, 1] = 1e300, 1e-300
    with pytest.raises(N4MError, match="numerical domain"):
        roles.Permanova().run(far, labels=term)


def test_group_tests_and_means():
    x, term, _, _ = design()
    out = roles.Permdisp(n_permutations=99, seed=3, preset="vegan_2_7_3").run(x, groups=term)
    expected = ref.permdisp(x, term, permutations=99, seed=3)
    same(out["distances"].ravel(), expected.distances)
    same(out["group_mean_distances"].ravel(), expected.group_mean_distances)
    same(out["group_ids"], np.sort(np.unique(term)))
    assert out["f"] == expected.f and out["p_value"] == expected.p_value
    assert out["distance_exponent"] == expected.distance_exponent
    # By default a group of m rows has its distances multiplied by sqrt(m / (m - 1)).
    adjusted = roles.Permdisp(n_permutations=99, seed=3).run(x, groups=term)
    _, codes, sizes = np.unique(term, return_inverse=True, return_counts=True)
    size = sizes[codes]
    np.testing.assert_allclose(
        adjusted["distances"].ravel() * 2.0 ** adjusted["distance_exponent"],
        expected.distances * 2.0**expected.distance_exponent * np.sqrt(size / (size - 1)),
        rtol=1e-14,
    )

    groups = np.array([100, I64_MAX, 5] * 6, dtype=np.int64)
    dense = np.array([1, 2, 0] * 6)
    points = grid(18, 2, 4)
    energy = roles.EnergyDistance(n_permutations=99, seed=2).run(points, groups=groups)
    expected = ref.energy_distance(points, dense, 3, permutations=99, seed=2)
    same(energy["energy"], expected.energy)
    same(energy["mean_distances"], expected.mean_distances)
    same(energy["group_ids"], [5, 100, I64_MAX])
    assert energy["statistic"] == expected.statistic
    assert energy["p_value"] == expected.p_value
    assert energy["undecidable"] == expected.undecidable

    ids = np.array([30, 10, 30, 20, 10, 20, 30, 10, 20, 30, 10, 20], dtype=np.int64)
    table = grid(12, 3, 5)
    means = roles.GroupMeans().run(table, groups=ids)
    expected_means, expected_counts = ref.group_means(
        table, np.searchsorted([10, 20, 30], ids), 3
    )
    same(means["means"], expected_means)
    same(means["counts"], expected_counts)
    same(means["group_ids"], [10, 20, 30])
    with pytest.raises(N4MError, match="groups"):
        roles.GroupMeans().run(table)


def test_variance_components():
    x = grid(12, 3, 7)
    groups = np.array([I64_MIN] * 3 + [2] * 3 + [9] * 3 + [I64_MAX] * 3, dtype=np.int64)
    x += 0.8 * (np.arange(12) // 3 % 2)[:, None]
    out = roles.VarianceComponents().run(x, groups=groups)
    expected = ref.variance_components(x, groups)
    same(out["between"].ravel(), expected.between)
    same(out["within"].ravel(), expected.within)
    same(out["icc"].ravel(), expected.icc)
    same(out["log_likelihood"].ravel(), expected.log_likelihood)
    same(out["status"], expected.status)

    mask = np.ones(x.shape, dtype=np.int64)
    mask[1, 1] = 0
    masked = roles.VarianceComponents(valid_mask=mask.ravel().tolist()).run(x, groups=groups)
    expected = ref.variance_components(x, groups, valid_mask=mask.astype(bool))
    same(masked["between"].ravel(), expected.between)
    same(masked["observations"].ravel(), expected.observations)
    with pytest.raises(N4MError, match="valid_mask"):
        roles.VarianceComponents(valid_mask=[1] * (x.size - 1)).run(x, groups=groups)


def test_roles_declare_their_inputs():
    needs = roles.Permanova.input_requirements()
    assert (needs["labels"], needs["groups"], needs["y"]) == ("required", "optional", "none")
    assert roles.PCAMonitor.input_requirements()["X_target"] == "required"
    assert roles.CorrelationTest.input_requirements()["y"] == "required"
    assert roles.BhAdjust.input_requirements()["y"] == "none"


@pytest.mark.parametrize("n,p", [(12, 8), (9, 14)])
def test_preflight_roles(n, p):
    from n4m.metrics import preflight

    x = grid(n, p)[:, ::-1]
    groups = np.arange(n) // 3
    mask = np.ones_like(x, dtype=bool)
    mask[0, 0] = False
    valid = mask.ravel().astype(int).tolist()
    a = roles.PreflightPCA().run(x)
    b = preflight.pca(x, 2)
    same(a["scores"], b.scores)
    same(a["loadings"], b.loadings.T)
    for field in ("eigenvalues", "full_moments", "resolution", "unresolved"):
        same(np.ravel(a[field]), np.ravel(getattr(b, field)))
    a = roles.PreflightRepeatability(valid_mask=valid).run(x, groups=groups)
    c = preflight.repeatability(x, groups, valid_mask=mask)
    for field in ("pooled_sd", "icc", "status"):
        same(a[field].ravel(), getattr(c, field))
    same(a["n_complete_groups"], c.complete_groups)
    a = roles.PreflightNoiseProxy(window_length=5, polyorder=2, valid_mask=valid).run(x)
    d = preflight.noise_proxy(x, 5, 2, valid_mask=mask)
    same(a["band_noise"].ravel(), d.band_noise)
    same(a["band_counts"], d.band_counts)
    same(a["summary"].ravel(), [d.pooled, d.gain])
    for codes in (groups, None):
        a = roles.PreflightSNV().run(x, groups=codes)
        e = preflight.snv(x, groups=codes, n_groups=n // 3 if codes is not None else None)
        same(a["snv"], e.values)
        same(a["error_bounds"].ravel(), e.error_bounds)
    y = x[:, 0]
    a = roles.PreflightFactorAssociation(n_permutations=17).run(x, y, labels=groups)
    f = preflight.factor_association(y, groups, permutations=17)
    same([a[k] for k in f._fields[:8]], f[:8])
    same(a["counts"], f[8:])
