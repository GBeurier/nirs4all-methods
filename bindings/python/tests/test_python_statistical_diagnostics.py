"""Public Python adapters against the independent native diagnostic fixtures."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from n4m import N4MError
from n4m.metrics import diagnostics as d
from scipy.stats import chi2

FIXTURES = Path(__file__).resolve().parents[3] / "parity/fixtures"


def _cases(name):
    return json.loads((FIXTURES / f"{name}_v1.json").read_text())["cases"]


def _number(bits):
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def _array(bits):
    return np.array([_number(value) for value in bits])


def _matrix(case, field="input_hex"):
    return _array(case[field]).reshape(case["rows"], case["cols"])


def test_energy_distance():
    fixture = json.loads((FIXTURES / "diagnostic_statistics_v1.json").read_bytes())[
        "energy_distance"
    ]
    actual = d.energy_distance(
        fixture["x"], fixture["groups"], 2,
        permutations=fixture["draws"], seed=int(fixture["seed"]),
    )
    fields = ("energy", "mean_distances", "statistic", "log10_permutation_bound", "p_value")
    max_error = max(np.max(np.abs(getattr(actual, key) - fixture[key])) for key in fields)
    assert max_error <= 1e-14
    assert actual.conservative_p_value == fixture["p_value"]
    assert np.all(actual.energy_bounds >= 0) and actual.statistic_bound >= 0
    assert [actual.exceedances, actual.permutations_executed, actual.undecidable] == fixture["counts"]
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.energy_distance {max_error:.17g}")
    for case in _cases("domain_shift"):
        if case["kind"] != "energy":
            continue
        result = d.energy_distance(
            _matrix(case),
            case["codes"],
            case["n_groups"],
            permutations=case["n_permutations"],
            seed=int(case["seed"]),
        )
        np.testing.assert_allclose(
            result.energy.ravel(), _array(case["energy_hex"]), atol=1e-12
        )
        np.testing.assert_allclose(
            result.mean_distances.ravel(), _array(case["mean_distances_hex"])
        )
        assert result.statistic == pytest.approx(_number(case["statistic_hex"][0]))
        assert result.p_value == pytest.approx(
            _number(case["p_value_hex"][0]), nan_ok=True
        )
        assert result.exceedances == case["n_at_least_observed"]
    with pytest.raises(N4MError, match="numerical domain"):
        d.energy_distance([[1], [2**33]], [0, 1], 2)


def test_pca_monitor():
    fixture = json.loads((FIXTURES / "diagnostic_statistics_v1.json").read_bytes())[
        "pca_monitor"
    ]
    calibrated = d.pca_monitor(
        fixture["reference"], fixture["monitored"], fixture["max_components"],
        fixture["folds"], alpha=fixture["alpha"],
    )
    fields = ("eigenvalues", "reference_t2", "reference_q", "monitored_t2", "monitored_q")
    errors = [np.max(np.abs(getattr(calibrated, key) - fixture[key])) for key in fields]
    errors.append(np.max(np.abs(np.asarray(calibrated[8:]) - fixture["summary"])))
    assert max(errors) <= 1e-14
    assert calibrated.effective_components == fixture["effective_components"]
    np.testing.assert_array_equal(calibrated.above_counts, fixture["above_counts"])
    np.testing.assert_array_equal(calibrated.undetermined_counts, fixture["undetermined_counts"])
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.pca_monitor {max(errors):.17g}")
    case = next(c for c in _cases("domain_shift") if c["name"] == "wide_low_rank")
    reference = _matrix(case)
    monitored = _array(case["monitored_hex"]).reshape(-1, case["cols"])
    result = d.pca_monitor(
        np.asfortranarray(reference),
        monitored,
        case["k"],
        case["n_folds"],
        alpha=_number(case["alpha_hex"][0]),
    )
    assert result.effective_components == case["effective_k"]
    for field in (
        "eigenvalues",
        "reference_t2",
        "reference_q",
        "monitored_t2",
        "monitored_q",
    ):
        np.testing.assert_allclose(
            getattr(result, field),
            _array(case[f"{field}_hex"]),
            atol=1e-9,
            rtol=1e-9,
        )
    np.testing.assert_array_equal(result.above_counts, case["counts"][:3])


def test_permanova():
    fixture = json.loads((FIXTURES / "diagnostic_statistics_v1.json").read_bytes())[
        "permanova"
    ]
    max_error = 0.0
    for mode, adjustment in (
        ("stratified", {"strata": fixture["strata"]}),
        ("freedman_lane", {"conditions": fixture["conditions"]}),
    ):
        result = d.permanova(
            fixture["x"], fixture["groups"], **adjustment,
            permutations=fixture["draws"], seed=int(fixture["seed"]),
        )
        expected = fixture[mode]
        values = np.r_[result[:7], result.log10_permutation_bound, result.p_value]
        wanted = np.r_[fixture["summary"], expected["log10_bound"], expected["p_value"]]
        assert np.all(np.isfinite(values))
        max_error = max(max_error, np.max(np.abs(values - wanted)))
        assert [result.df_term, result.df_residual] == fixture["df"]
        assert result.exceedances == expected["exceedances"]
        assert result.permutations_executed == fixture["draws"]
        assert result.ss_exponent == 0 and result.numerically_unresolved is False
        assert result.resolution_ratio >= 0
        if mode == "stratified":
            assert (result.n_term_levels, result.n_strata) == (2, 2)
        else:
            assert result.reduced_rank == 2
    assert max_error <= 1e-14
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.permanova {max_error:.17g}")
    case = next(c for c in _cases("permanova") if c["name"] == "two_factor_conditional")
    x = _matrix(case, "X")
    for mode, expected, kwargs in (
        ("stratified", case["permanova"], {"strata": case["strata"]}),
        (
            "residual",
            case["freedman_lane"],
            {
                "conditions": np.asarray(
                    case["freedman_lane"]["conditions"],
                ).T
            },
        ),
    ):
        result = d.permanova(
            x,
            case["term"],
            permutations=case["n_permutations"],
            seed=int(expected.get("seed", case["seed"])),
            **kwargs,
        )
        assert result.pseudo_f == pytest.approx(_number(expected["pseudo_f"]))
        assert result.ss_term * 2.0**result.ss_exponent == pytest.approx(
            _number(expected["ss_term"])
        )
        assert result.df_term == expected["df_term"]
        assert result.df_residual == expected["df_residual"]
        assert result.exceedances == expected["b"], mode


def test_permdisp():
    fixture = json.loads((FIXTURES / "diagnostic_statistics_v1.json").read_bytes())[
        "permdisp"
    ]
    dispersion = d.permdisp(
        fixture["x"], fixture["groups"], permutations=fixture["draws"], seed=int(fixture["seed"]),
    )
    values = np.r_[dispersion.distances, dispersion.group_mean_distances, dispersion.f,
                   dispersion.log10_permutation_bound, dispersion.p_value]
    wanted = np.r_[fixture["distances"], fixture["means"], fixture["f"],
                   fixture["log10_permutation_bound"], fixture["p_value"]]
    max_error = np.max(np.abs(values - wanted))
    assert max_error <= 1e-14
    assert [dispersion.df_between, dispersion.df_within] == fixture["df"]
    assert dispersion.exceedances == fixture["exceedances"]
    assert dispersion.permutations_executed == fixture["draws"]
    assert dispersion.distance_exponent == 0
    assert dispersion.numerically_unresolved is False and dispersion.resolution_ratio >= 0
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.permdisp {max_error:.17g}")
    case = _cases("permanova")[0]
    expected = case["permdisp"]
    result = d.permdisp(
        _matrix(case, "X"),
        case["term"],
        permutations=case["n_permutations"],
        seed=int(expected["seed"]),
    )
    np.testing.assert_allclose(
        result.distances * 2.0**result.distance_exponent,
        _array(expected["distances"]),
    )
    np.testing.assert_allclose(
        result.group_mean_distances, _array(expected["group_mean_distances"])
    )
    assert result.f == pytest.approx(_number(expected["f"]))
    assert result.exceedances == expected["b"]


def test_variance_components():
    groups = np.repeat([8, 2, 4], 2)
    x = np.array([[-5.0], [-3.0], [-1.0], [1.0], [3.0], [5.0]])
    result = d.variance_components(x, groups)
    # Balanced one-way REML has the closed-form ANOVA estimates.
    np.testing.assert_allclose(result.within, [2])
    np.testing.assert_allclose(result.between, [15])
    np.testing.assert_allclose(result.icc, [15 / 17])
    np.testing.assert_array_equal(result.status, [0])
    x = np.column_stack((x, np.full(len(x), np.nan)))
    mask = np.column_stack((np.ones(len(x), dtype=bool), np.zeros(len(x), dtype=bool)))
    intervals = d.variance_component_intervals(
        x,
        groups,
        valid_mask=mask,
        bootstrap=80,
        seed=2**64 - 1,
    )
    np.testing.assert_allclose(
        intervals.within_sd[0],
        np.sqrt(6 / chi2.ppf([0.975, 0.025], 3)),
    )
    assert np.isnan(intervals.within_sd[1]).all()
    np.testing.assert_array_equal(intervals.bootstrap_valid, [80, 0])


def test_hdbscan():
    for case in _cases("hdbscan"):
        params = case["params"]
        result = d.hdbscan(
            _matrix(case),
            params["min_cluster_size"],
            params["min_samples"],
            selection="leaf" if params["selection_method"] else "eom",
            allow_single_cluster=bool(params["allow_single_cluster"]),
        )
        np.testing.assert_array_equal(result.labels, case["labels"])
        for attr in ("membership", "outlier_scores", "persistence"):
            np.testing.assert_allclose(
                getattr(result, attr), _array(case[f"{attr}_hex"]), atol=1e-12
            )
        for attr in ("parent", "size", "label"):
            np.testing.assert_array_equal(
                getattr(result.tree, attr), case[f"tree_{attr}"]
            )
        for attr in ("lambda_birth", "lambda_death", "stability"):
            np.testing.assert_allclose(
                getattr(result.tree, attr),
                _array(case[f"tree_{attr}_hex"]),
                atol=1e-12,
            )
