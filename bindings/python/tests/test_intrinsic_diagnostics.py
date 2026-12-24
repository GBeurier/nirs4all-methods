"""Independent scientific witnesses for the shared native descriptive protocols."""

import json

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m._types import Status
from n4m.roles import method_class
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture
def measure(request, record_property):
    def record(
        shape,
        reference,
        *,
        exact=(),
        numeric=(),
        seed=None,
        sklearn_version=None,
        label=None,
    ):
        metrics = []
        for name, actual, expected in exact:
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape, name
            metrics.append(
                {
                    "name": f"{name} mismatches",
                    "value": int(np.count_nonzero(actual != expected)),
                    "tolerance": 0,
                }
            )
        for name, actual, expected, rtol, atol in numeric:
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape, name
            assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
            delta = np.abs(actual - expected)
            allowed = atol + rtol * np.abs(expected)
            positive = allowed > 0
            metrics.append(
                {
                    "name": f"{name} max. absolute error",
                    "value": float(delta.max()),
                    "tolerance": float(allowed.max()),
                }
            )
            if positive.any():
                metrics.append(
                    {
                        "name": f"{name} max. fraction of elementwise tolerance",
                        "value": float((delta[positive] / allowed[positive]).max()),
                        "tolerance": 1,
                    }
                )
            if not positive.all():
                metrics.append(
                    {
                        "name": f"{name} mismatches requiring exact zero",
                        "value": int(np.count_nonzero(delta[~positive])),
                        "tolerance": 0,
                    }
                )
        versions = f"NumPy {np.__version__}"
        if sklearn_version:
            versions += f", scikit-learn {sklearn_version}"
        name = request.node.name.removeprefix("test_")
        case = {
            "label": f"{name} / {label}" if label else name,
            "shape": list(shape),
            "reference": {"name": reference, "language": "Python", "version": versions},
            "metrics": metrics,
        }
        if seed is not None:
            case["seed"] = seed
        record_property("n4m_case", json.dumps(case, allow_nan=False))
        for name, actual, expected in exact:
            assert_array_equal(actual, expected, err_msg=name)
        for name, actual, expected, rtol, atol in numeric:
            assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)

    return record


def run(name, x, target=None, **params):
    inputs = {} if target is None else {"X_target": target}
    return method_class("diagnostics." + name)(**params).run(
        np.asarray(x, dtype=float), **inputs
    )


def values(result, key):
    return np.asarray(result[key + "_values"]).ravel()


def robust_count(v, threshold=8):
    med = np.median(v)
    scale = 1.4826 * np.median(abs(v - med))
    if scale == 0:
        scale = np.std(v, ddof=1)
    return np.sum(abs(v - med) > threshold * scale) if scale > 0 else 0


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_reference_affine_and_angles_against_independent_ols(layout, measure):
    r = np.array([0.2, 0.8, 1.4, 2.3, 3.7, 5.1])
    x = np.array(
        [r, 2 * r + 3, 0.7 * r - 1, r + np.array([0, 0.1, -0.2, 0.05, 0, 0.01])]
    )
    if layout == "F":
        x = np.asfortranarray(x)
    if layout == "strided":
        padded = np.zeros((len(x), 2 * x.shape[1]))
        padded[:, ::2] = x
        x = padded[:, ::2]
    out = run("spectral_reference_qc", x, r[None, :], reference_mode="supplied")
    coeff = np.linalg.lstsq(np.c_[np.ones(len(r)), r], x.T, rcond=None)[0]
    expected = np.sqrt(np.mean((x - r) ** 2, axis=1))
    residual = x - coeff[0, :, None] - coeff[1, :, None] * r
    angle = np.arccos(
        np.clip((x @ r) / np.linalg.norm(x, axis=1) / np.linalg.norm(r), -1, 1)
    )
    measure(
        x.shape,
        "NumPy least squares, quantiles and spectral angle",
        numeric=[
            ("reference RMS", values(out, "rms"), expected, 1e-7, 1e-14),
            ("affine offset", values(out, "affine_offset"), coeff[0], 1e-7, 1e-14),
            ("affine gain", values(out, "affine_gain"), coeff[1], 1e-7, 1e-14),
            (
                "affine residual RMS",
                values(out, "affine_residual_rms"),
                np.sqrt(np.mean(residual**2, axis=1)),
                1e-7,
                1e-14,
            ),
            ("RMS p95", out["rms_p95"], np.quantile(expected, 0.95), 1e-7, 1e-14),
            (
                "absolute affine offset p95",
                out["affine_abs_offset_p95"],
                np.quantile(abs(coeff[0]), 0.95),
                1e-7,
                1e-14,
            ),
            ("spectral angle", values(out, "sam"), angle, 1e-7, 3e-8),
        ],
    )


def test_reference_masks_and_sparse_availability_are_not_imputation():
    x = np.array([[1, 2, 4], [0, 0, 0], [5, 0, 0]], dtype=float)
    mask = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 0]])
    out = run(
        "spectral_reference_qc",
        x,
        np.array([[1.0, 2, 4]]),
        reference_mode="supplied",
        valid_mask=mask.ravel().tolist(),
    )
    assert_array_equal(out["sam_status"], [0, 2, 1])
    assert_array_equal(out["sam_rows"], [0])
    assert_array_equal(out["common_valid_counts"], [3, 3, 1])
    assert_allclose(values(out, "rms"), [0, np.sqrt(7), 4])
    json.dumps({k: np.asarray(v).tolist() for k, v in out.items()}, allow_nan=False)


def test_dataset_mean_is_native_and_all_missing_remains_unavailable():
    x = np.array([[1.0, 0, 3], [5, 0, 7]])
    out = run("spectral_reference_qc", x, valid_mask=[1, 0, 1, 1, 0, 1])
    assert_allclose(out["reference"], [[3, 0, 5]])
    assert_array_equal(out["reference_counts"], [2, 0, 2])
    assert_array_equal(out["reference_valid_mask"], [1, 0, 1])
    empty = run("spectral_reference_qc", x, valid_mask=[0] * 6)
    assert_array_equal(empty["rms_status"], [1, 1])
    assert "rms_values" not in empty and "rms_median" not in empty


def test_events_complete_legacy_parity_and_native_pooled_denominators(measure):
    rng = np.random.default_rng(29)
    x = rng.normal(0, 0.01, (4, 256))
    x[0, 100] += 8
    x[1, 100:] += 3
    out = run("spectral_events_qc", x)
    jc = np.array([robust_count(v) for v in np.diff(x, axis=1)])
    sc = np.array([robust_count(v) for v in np.diff(x, n=2, axis=1)])
    assert jc.sum() > 0 and sc.sum() > 0
    measure(
        x.shape,
        "NumPy differences and independent robust event counting",
        seed=29,
        exact=[
            ("row jump counts", values(out, "jump_count"), jc),
            ("row spike counts", values(out, "spike_count"), sc),
            ("pooled jump count", out["global_jump_count"], jc.sum()),
            ("pooled spike count", out["global_spike_count"], sc.sum()),
        ],
        numeric=[
            (
                "pooled jump fraction",
                out["global_jump_fraction"],
                jc.sum() / np.diff(x, axis=1).size,
                1e-7,
                0,
            ),
            (
                "pooled spike fraction",
                out["global_spike_fraction"],
                sc.sum() / np.diff(x, n=2, axis=1).size,
                1e-7,
                0,
            ),
        ],
    )
    assert_array_equal(out["declared_clip_count_status"], [5] * 4)
    assert "global_declared_clip_fraction" not in out


@pytest.mark.parametrize("descending", [False, True])
def test_physical_nonuniform_axis_is_not_silently_an_index_axis(descending):
    axis = np.geomspace(350, 2500, 80)
    x = np.array([axis * 3 + 5, axis * 0.7 - 2])
    if descending:
        axis = axis[::-1].copy()
        x = x[:, ::-1].copy()
    out = run("spectral_events_qc", x, axis_basis="physical", axis_values=axis.tolist())
    assert_allclose(values(out, "jump_count"), 0)
    assert_allclose(values(out, "spike_count"), 0)
    with pytest.raises((N4MError, ValueError)):
        run("spectral_events_qc", x, axis_basis="physical", axis_values=[1.0] * 80)


def test_sensor_clipping_is_distinct_from_observed_extrema_and_masks():
    x = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.2, 0.3, 0.4, 0.5, 0.6]])
    out = run("spectral_events_qc", x, clip_lower=0, clip_upper=1)
    assert out["global_declared_clip_count"] == 0
    assert out["observed_extrema_occupancy_count"] == 2
    assert out["observed_extrema_occupancy_n"] == 10
    mask = [1] * 10
    mask[-1] = 0
    out = run("spectral_events_qc", x, clip_upper=0.5, valid_mask=mask)
    assert out["global_declared_clip_count"] == 2
    assert out["global_declared_clip_eligible"] == 9
    assert_allclose(out["global_declared_clip_fraction"], 2 / 9)
    with pytest.raises((N4MError, ValueError)):
        run("spectral_events_qc", x, clip_lower=1, clip_upper=0)


def test_masked_events_do_not_join_nonadjacent_bands():
    x = np.tile(np.arange(8.0), (2, 1))
    mask = np.ones(x.shape, dtype=int)
    mask[0, 3:5] = 0
    out = run("spectral_events_qc", x, valid_mask=mask.ravel().tolist())
    assert_array_equal(out["jump_eligible_counts"], [4, 7])
    assert_array_equal(out["spike_eligible_counts"], [2, 6])
    assert_array_equal(out["spike_count_status"], [1, 0])
    assert out["global_spike_eligible"] == 6


def population_oracle(x, mask, axis, order, threshold=8.0, min_spectra=5):
    """Independent NumPy reading of the population derivative-event protocol."""
    n, p = x.shape
    if axis is None:
        derivative = np.diff(x, n=order, axis=1)
    else:
        slope = np.diff(x, axis=1) / np.diff(axis)
        derivative = (
            slope if order == 1 else 2 * np.diff(slope, axis=1) / (axis[2:] - axis[:-2])
        )
    defined = np.ones((n, p - order), dtype=bool)
    for offset in range(order + 1):
        defined &= mask[:, offset : p - order + offset]
    center = np.zeros(p - order)
    scale = np.full(p - order, np.nan)
    for k in range(p - order):
        column = derivative[defined[:, k], k]
        if column.size >= min_spectra:
            center[k] = np.median(column)
            scale[k] = 1.4826 * np.median(abs(column - center[k]))
    evaluated = ~np.isnan(scale)
    floor = np.median(scale[evaluated])
    assert floor > 0
    events = (
        defined
        & evaluated
        & (
            abs(derivative - center)
            > threshold * np.maximum(np.nan_to_num(scale), floor)
        )
    )
    eligible = (defined & evaluated).sum(axis=1)
    band_counts = np.zeros(p, dtype=int)
    band_evaluated = np.zeros(p, dtype=int)
    band_counts[1 : p - order + 1] = events.sum(axis=0)
    band_evaluated[1 : p - order + 1] = (defined & evaluated).sum(axis=0)
    return events.sum(axis=1), eligible, band_counts, band_evaluated


def smooth_population(n=40, p=200, seed=20261118):
    """Gaussian absorption bands whose intensities vary across samples."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, p)
    bands = [(0.15, 0.02, 0.8), (0.4, 0.04, 0.5), (0.6, 0.03, 1.0), (0.85, 0.05, 0.3)]
    x = rng.uniform(0, 0.2, (n, 1)) + rng.uniform(0, 0.1, (n, 1)) * t
    for center, width, height in bands:
        x = x + rng.uniform(0.5, 1.5, (n, 1)) * height * np.exp(
            -0.5 * ((t - center) / width) ** 2
        )
    return x + rng.normal(0, 1e-4, x.shape)


@pytest.mark.parametrize("physical", [False, True])
def test_population_events_match_independent_oracle_with_masks(physical, measure):
    rng = np.random.default_rng(1118)
    n, p = 30, 60
    axis = np.geomspace(2500, 900, p) if physical else None
    x = np.cumsum(rng.normal(size=(n, p)), axis=1)
    x[[3, 9], [20, 41]] += 40
    x[17, 30:] += 25
    mask = rng.random((n, p)) > 0.05
    mask[: n - 4, 50] = False  # only four spectra at bands 49..51: not evaluated
    x[~mask] = 0.0
    params = {"valid_mask": mask.ravel().astype(int).tolist()}
    if physical:
        params.update(axis_basis="physical", axis_values=axis.tolist())
    out = run("spectral_population_events_qc", x, **params)
    for order, kind in [(1, "jump"), (2, "spike")]:
        counts, eligible, band_counts, band_evaluated = population_oracle(
            x, mask, axis, order
        )
        assert counts.sum() > 0
        measure(
            x.shape,
            "NumPy derivative and masked population MAD oracle",
            seed=1118,
            label=f"{kind.capitalize()} events",
            exact=[
                ("eligible entries per row", out[kind + "_eligible_counts"], eligible),
                ("events per band", out[kind + "_band_counts"], band_counts),
                (
                    "evaluated entries per band",
                    out[kind + "_band_evaluated"],
                    band_evaluated,
                ),
                (
                    "eligible row indices",
                    out[kind + "_count_rows"],
                    np.flatnonzero(eligible),
                ),
                (
                    "counts for eligible rows",
                    values(out, kind + "_count"),
                    counts[eligible > 0],
                ),
                ("pooled event count", out["global_" + kind + "_count"], counts.sum()),
                (
                    "pooled eligible count",
                    out["global_" + kind + "_eligible"],
                    eligible.sum(),
                ),
            ],
            numeric=[
                (
                    "event fractions among eligible rows",
                    values(out, kind + "_fraction"),
                    counts[eligible > 0] / eligible[eligible > 0],
                    1e-15,
                    0,
                ),
                (
                    "pooled event fraction",
                    out["global_" + kind + "_fraction"],
                    counts.sum() / eligible.sum(),
                    1e-7,
                    0,
                ),
            ],
        )
    assert out["jump_band_evaluated"][50] == 0 and out["jump_band_evaluated"][51] == 0
    json.dumps({k: np.asarray(v).tolist() for k, v in out.items()}, allow_nan=False)


def test_population_events_do_not_flag_bands_shared_by_smooth_spectra():
    x = smooth_population()
    local = run("spectral_events_qc", x)
    population = run("spectral_population_events_qc", x)
    flagged = (values(local, "spike_count") > 0) | (values(local, "jump_count") > 0)
    assert flagged.mean() >= 0.75
    assert local["global_spike_count"] > 4 * len(x)
    assert population["global_spike_count"] == 0
    assert population["global_jump_count"] == 0
    assert_array_equal(population["spike_count_status"], [0] * len(x))

    spiked = x.copy()
    spiked[7, 100] += 0.05
    spiked[23, 50:] += 0.05
    out = run("spectral_population_events_qc", spiked)
    assert out["spike_band_counts"][100] == 1
    assert np.flatnonzero(out["spike_band_counts"]).tolist() == [49, 50, 99, 100, 101]
    assert np.flatnonzero(out["jump_band_counts"]).tolist() == [50, 100, 101]
    assert values(out, "spike_count")[7] == 3
    assert values(out, "jump_count")[23] == 1
    assert np.count_nonzero(values(out, "jump_count")) == 2


def test_population_events_need_min_spectra_and_valid_parameters():
    x = smooth_population(n=4, p=30)
    out = run("spectral_population_events_qc", x)
    assert_array_equal(out["spike_count_status"], [1] * 4)
    assert_array_equal(out["global_jump_count_status"], [1])
    assert "global_jump_count" not in out and "spike_count_values" not in out
    assert_array_equal(out["spike_band_evaluated"], [0] * 30)
    assert (
        run("spectral_population_events_qc", x, min_spectra=3)["global_spike_eligible"]
        == 4 * 28
    )
    for params in [
        {"outlier_threshold": 0.0},
        {"min_spectra": 2},
        {"axis_basis": "physical"},
        {"axis_basis": "physical", "axis_values": [1.0, 2.0, 2.0] + list(range(3, 30))},
        {"valid_mask": [1] * 5},
    ]:
        with pytest.raises((N4MError, ValueError)):
            run("spectral_population_events_qc", x, **params)


def test_population_events_with_zero_dispersion():
    ramps = np.tile(np.arange(10.0), (6, 1))
    flat = run("spectral_population_events_qc", ramps)
    for kind, positions in (("jump", 9), ("spike", 8)):
        assert_array_equal(flat[kind + "_count_status"], [0] * len(ramps))
        assert flat[kind + "_scale_floor"] == 0
        assert flat["global_" + kind + "_count"] == 0
        assert flat["global_" + kind + "_eligible"] == len(ramps) * positions

    ramps[-1, 4] += 1
    spiked = run("spectral_population_events_qc", ramps)
    assert_array_equal(values(spiked, "jump_count"), [0, 0, 0, 0, 0, 2])
    assert_array_equal(values(spiked, "spike_count"), [0, 0, 0, 0, 0, 3])


@pytest.mark.parametrize("axis", [None, np.linspace(1100, 2500, 40), np.linspace(1100, 2500, 40)[::-1] ** 1.1])
def test_population_events_do_not_count_rounding(axis):
    offsets = np.linspace(-1000, 1000, 30)[:, None]
    x = np.tile(np.sin(np.linspace(0, 3, 40)), (30, 1)) + offsets
    declared = {} if axis is None else {"axis_basis": "physical", "axis_values": axis.tolist()}
    out = run("spectral_population_events_qc", x, **declared)
    assert out["global_jump_count"] == 0
    assert out["global_spike_count"] == 0
    x[4, 20] += 1e-9
    out = run("spectral_population_events_qc", x, **declared)
    assert values(out, "jump_count")[4] == out["global_jump_count"] == 2
    assert values(out, "spike_count")[4] == out["global_spike_count"] == 3


def test_noise_proxy_exact_mad_normalization_and_db(measure):
    rng = np.random.default_rng(39)
    x = 2 + rng.normal(0, 0.02, (10, 60))
    second = np.diff(x, n=2, axis=1)
    sigma = (
        np.median(abs(second - np.median(second, axis=1)[:, None]), axis=1)
        * 1.4826
        / np.sqrt(6)
    )
    out = run("spectral_noise_proxy", x)
    ratio = np.mean(abs(x)) / np.median(sigma)
    measure(
        x.shape,
        "NumPy second differences and Gaussian MAD normalization",
        seed=39,
        numeric=[
            ("row noise sigma", values(out, "noise_sigma"), sigma, 1e-13, 0),
            (
                "global noise sigma",
                out["global_noise_sigma"],
                np.median(sigma),
                1e-13,
                0,
            ),
            (
                "global signal-to-noise ratio",
                out["global_signal_noise_ratio"],
                ratio,
                1e-13,
                0,
            ),
            (
                "global signal-to-noise dB",
                out["global_signal_noise_db"],
                20 * np.log10(ratio),
                1e-13,
                0,
            ),
        ],
    )
    smooth = run("spectral_noise_proxy", np.tile(np.arange(10.0), (3, 1)))
    assert smooth["global_noise_sigma"] == 0
    assert_array_equal(smooth["global_signal_noise_ratio_status"], [4])
    assert "global_signal_noise_ratio" not in smooth


@pytest.mark.parametrize("novelty", [False, True])
def test_true_lof_reuses_native_kernel_and_matches_independent_sklearn(
    novelty, measure
):
    from sklearn import __version__ as sklearn_version
    from sklearn.neighbors import LocalOutlierFactor

    rng = np.random.default_rng(93)
    train = rng.normal(size=(40, 4))
    query = rng.normal(size=(7, 4)) * 3
    oracle = LocalOutlierFactor(n_neighbors=7, novelty=novelty).fit(train)
    out = run(
        "local_density",
        query if novelty else train,
        train if novelty else None,
        mode="novelty" if novelty else "training",
        n_neighbors=7,
        preset="sklearn",
    )
    expected = (
        -oracle.score_samples(query) if novelty else -oracle.negative_outlier_factor_
    )
    measure(
        (query if novelty else train).shape,
        "sklearn.neighbors.LocalOutlierFactor",
        seed=93,
        sklearn_version=sklearn_version,
        numeric=[("local outlier factors", values(out, "lof"), expected, 1e-9, 1e-9)],
    )
    assert out["effective_neighbors"] == 7
    duplicates = np.ones((5, 3))
    duplicate_reference = LocalOutlierFactor(n_neighbors=4).fit(duplicates)
    repeated = run("local_density", duplicates, preset="sklearn")
    assert_array_equal(values(repeated, "lof"), -duplicate_reference.negative_outlier_factor_)
    assert_array_equal(repeated["lof_status"], [0] * 5)
    for novelty in (True, False):
        unregularized = run(
            "local_density",
            duplicates,
            duplicates if novelty else None,
            mode="novelty" if novelty else "training",
            neighbourhood="exactly_k",
        )
        assert_array_equal(values(unregularized, "lof"), np.ones(5))


def test_default_lof_includes_the_entire_distance_tie():
    grid = np.indices((3, 3)).reshape(2, -1).T.astype(float)
    # Stock dbscan 1.3.0 lof(as.matrix(expand.grid(y=0:2, x=0:2)), minPts=5).
    corner, edge, center = 1.05430167173365152, 1.00132034355964250, 0.90325523878396341
    expected = [corner, edge, corner, edge, center, edge, corner, edge, corner]
    fitted = run("local_density", grid, n_neighbors=4)
    assert fitted["effective_neighbors"] == 4
    assert_allclose(values(fitted, "lof"), expected, atol=1e-12, rtol=1e-10)
    explicit = run("local_density", grid, n_neighbors=4, neighbourhood="k_distance")
    assert_array_equal(values(explicit, "lof"), values(fitted, "lof"))
    identical = run("local_density", np.ones((5, 2)))
    assert_array_equal(values(identical, "lof"), np.ones(5))


def _k_distance_query_lof(train, query, k):
    """Breunig et al. (2000) definitions applied to queries, ties included.

    Written from the paper's equations as a check of the native query rule;
    no published implementation scores new points in this neighbourhood.
    """
    def distances(a, b):
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))

    within = distances(train, train)
    np.fill_diagonal(within, np.inf)
    k_distance = np.sort(within, axis=1)[:, k - 1]
    lrd = np.empty(len(train))
    for i, row in enumerate(within):
        members = row <= k_distance[i]
        lrd[i] = 1 / np.maximum(k_distance[members], row[members]).mean()
    scores = []
    for row in distances(query, train):
        members = row <= np.sort(row)[k - 1]
        density = 1 / np.maximum(k_distance[members], row[members]).mean()
        scores.append(lrd[members].mean() / density)
    return np.array(scores)


def test_default_novelty_lof_uses_the_k_distance_neighbourhood():
    grid = np.indices((3, 3)).reshape(2, -1).T.astype(float)
    # Lattice queries: on a training row, on an edge midpoint, off the lattice.
    query = np.array([[1.0, 1.0], [0.5, 1.0], [0.0, 0.0], [3.0, 3.0], [1.5, 0.5]])
    out = run("local_density", query, grid, mode="novelty", n_neighbors=4)
    assert_allclose(
        values(out, "lof"), _k_distance_query_lof(grid, query, 4), atol=1e-12, rtol=1e-10
    )
    # The centre query has five neighbours: itself and the four edges at the
    # 4-distance 1. A fixed-k neighbourhood keeps four of them.
    fixed = run("local_density", query, grid, mode="novelty", n_neighbors=4, preset="sklearn")
    assert not np.allclose(values(out, "lof")[0], values(fixed, "lof")[0], rtol=1e-6)


def test_default_novelty_lof_differs_from_sklearn_only_by_its_constant():
    from sklearn.neighbors import LocalOutlierFactor

    rng = np.random.default_rng(93)
    train = rng.normal(size=(40, 4))
    query = rng.normal(size=(7, 4)) * 3
    out = values(run("local_density", query, train, mode="novelty", n_neighbors=7), "lof")
    assert_allclose(out, _k_distance_query_lof(train, query, 7), atol=1e-12, rtol=1e-10)
    # Without distance ties the neighbourhoods agree; scikit-learn adds 1e-10 to
    # every mean reachability distance, which moves these scores by < 1e-9.
    reference = -LocalOutlierFactor(n_neighbors=7, novelty=True).fit(train).score_samples(query)
    difference = np.abs(out - reference) / reference
    assert difference.max() < 1e-9
    assert difference.max() > 0


def test_frozen_pca_reference_exports_no_truncated_full_moments(measure):
    rng = np.random.default_rng(12)
    train = rng.normal(size=(20, 8))
    query = rng.normal(size=(5, 8))
    first = run("pca_reference_qc", query, train, n_components=3)
    changed = run("pca_reference_qc", query * 100 + 7, train, n_components=3)
    for key in [
        "reference_mean",
        "loadings",
        "eigenvalues",
        "reference_scores",
        "reference_q_values",
        "reference_t2_values",
    ]:
        assert_array_equal(first[key], changed[key])
    centered = train - train.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    eigen = s[:3] ** 2 / (len(train) - 1)
    scores = (query - train.mean(axis=0)) @ vt[:3].T
    q = np.sum((query - train.mean(axis=0) - scores @ vt[:3]) ** 2, axis=1)
    measure(
        query.shape,
        "NumPy SVD and held-out projection and reconstruction",
        seed=12,
        numeric=[
            ("component eigenvalues", first["eigenvalues"].ravel(), eigen, 1e-10, 0),
            ("held-out Q residuals", values(first, "pca_q"), q, 1e-10, 1e-12),
            (
                "held-out Hotelling T²",
                values(first, "pca_t2"),
                np.sum(scores**2 / eigen, axis=1),
                1e-10,
                0,
            ),
        ],
    )
    assert_array_equal(first["exact_full_moments_status"], [6])
    assert not any("moment" in k and k != "exact_full_moments_status" for k in first)
    json.dumps({k: np.asarray(v).tolist() for k, v in first.items()}, allow_nan=False)


def test_zero_rank_pca_publishes_q_and_explicit_unavailable_t2():
    out = run("pca_reference_qc", np.ones((2, 5)) * 2, np.ones((10, 5)), n_components=3)
    assert out["effective_components"] == 0
    assert_allclose(values(out, "pca_q"), 5)
    assert_array_equal(out["pca_t2_status"], [3, 3])
    assert "pca_t2_values" not in out


@pytest.mark.parametrize(
    "name",
    [
        "spectral_reference_qc",
        "spectral_noise_proxy",
        "spectral_events_qc",
        "spectral_population_events_qc",
        "local_density",
    ],
)
def test_nonfinite_values_are_rejected_without_silent_imputation(name):
    with pytest.raises((N4MError, ValueError)):
        run(name, [[1, 2, 3, 4, 5], [1, np.nan, 3, 4, 5]])


def test_pca_budget_refusal_is_actionable_and_distinct_from_missing_moments():
    with pytest.raises(N4MError, match="whole-computation budget.*reduce") as refused:
        run(
            "pca_reference_qc",
            np.zeros((1, 2000)),
            np.zeros((2000, 2000)),
            n_components=5,
        )
    assert refused.value.status == Status.ERR_UNSUPPORTED


def test_pca_budget_admits_a_reference_refused_by_the_former_limit():
    # 900 x 900 (5.9e9 work equivalents) exceeded the 2.4e9 limit before 1.3.12.
    reference = np.random.default_rng(0).standard_normal((900, 900)).cumsum(axis=1)
    out = run("pca_reference_qc", reference[:3], reference, n_components=5)
    assert np.shape(out["loadings"]) == (5, 900)
    assert_array_equal(out["pca_t2_status"], [0, 0, 0])


def test_pca_rejects_nonfinite_reference_and_implicit_mask_imputation():
    train = np.arange(80.0).reshape(20, 4)
    bad = train.copy()
    bad[0, 1] = np.nan
    with pytest.raises(N4MError, match="reference must be finite"):
        run("pca_reference_qc", train[:2], bad, n_components=2)
    with pytest.raises(N4MError, match="missingness policy"):
        run(
            "pca_reference_qc",
            train[:2],
            train,
            n_components=2,
            valid_mask=[1, 0, 1, 1, 1, 1, 1, 1],
        )


@pytest.mark.parametrize("mask_name", ["valid_mask", "reference_valid_mask"])
@pytest.mark.parametrize("invalid", [-1, 2])
def test_public_mask_contract_rejects_nonbinary_values(mask_name, invalid):
    reference = np.array([[1.0, 2.0, 4.0, 8.0]])
    with pytest.raises(ValueError):
        run(
            "spectral_reference_qc",
            reference,
            reference,
            reference_mode="supplied",
            **{mask_name: [1, invalid, 1, 1]},
        )


def test_noise_proxy_bandwise_matches_independent_masked_reference():
    rng = np.random.default_rng(712)
    x = rng.normal(size=(11, 9)) + 2
    mask = rng.integers(0, 4, size=x.shape) != 0
    expected = []
    for j in range(1, x.shape[1] - 1):
        valid = mask[:, j - 1] & mask[:, j] & mask[:, j + 1]
        second = x[valid, j + 1] - 2 * x[valid, j] + x[valid, j - 1]
        if not second.size or not mask[:, j].any():
            expected.append(np.nan)
            continue
        sigma = np.median(np.abs(second - np.median(second))) * 1.4826 / np.sqrt(6)
        expected.append(abs(np.mean(x[mask[:, j], j])) / sigma if sigma > 0 else np.nan)
    expected = np.array(expected)
    out = run("spectral_noise_proxy", x, valid_mask=mask.ravel().astype(int).tolist())
    assert_allclose(out["bandwise_min"], np.nanmin(expected), rtol=1e-13)
    assert_allclose(out["bandwise_median"], np.nanmedian(expected), rtol=1e-13)
    assert out["worst_band_index"] == np.nanargmin(expected) + 1
    for key in ("bandwise_min", "bandwise_median", "worst_band_index"):
        assert_array_equal(out[key + "_status"], [0])


def test_noise_proxy_bandwise_ties_and_undefined():
    x = np.array([[1, 0, 1, 0, 1], [2, 0, 2, 0, 2], [4, 0, 4, 0, 4]])
    out = run("spectral_noise_proxy", x)
    assert out["bandwise_min"] == 0
    assert out["worst_band_index"] == 1
    for matrix, mask in [(np.ones((4, 5)), np.ones((4, 5))), (x, np.zeros(x.shape))]:
        out = run(
            "spectral_noise_proxy", matrix, valid_mask=mask.ravel().astype(int).tolist()
        )
        for key in ("bandwise_min", "bandwise_median", "worst_band_index"):
            assert_array_equal(out[key + "_status"], [4])
            assert key not in out
