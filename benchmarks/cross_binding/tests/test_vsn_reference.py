# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import base64
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError

from benchmarks.cross_binding.reference_model import upgrade_scope
from benchmarks.cross_binding.vsn_reference import (
    ATOL,
    CASES,
    CUBIC_CONDITIONING,
    RTOL,
    compare_case,
    nirapi_comparison,
    octave_path,
)

TRAIN = np.array([[0, 1, 2, 3, 4], [1, 3, 5, 7, 30], [2, 5, 8, 42, 61]], dtype=float)
QUERY = np.array([[1, 3, 5, 7, 9], [1, 5, 8, 12, 31]], dtype=float)
DRAWS = [[1, 0], [0, 1], [0, 4], [2, 0], [0, 1], [0, 4]]
PARAMS = {"n_pairs": 2, "n_iterations": 2, "tolerance": 0.125}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_matlab_replay(case):
    if octave_path() is None:
        pytest.skip("GNU Octave is absent")
    result = compare_case(case)
    assert result["pass"], result
    if case == CUBIC_CONDITIONING:
        checks = result["measurements"]
        for field in ("raw_weights", "effective_weights"):
            assert checks[field]["within_budget"]
        for field in ("calibration", "held_out"):
            assert checks[field]["kappa"] == pytest.approx(3.85e9, rel=0.01)
            assert checks[field]["max_abs"] <= checks[field]["tol_cond"]
        assert checks["native_vs_independent_stable"]["within_budget"]


def test_nirapi_recorded_replay():
    if importlib.util.find_spec("nirapi") is None:
        pytest.skip("nirapi 1.0.0 is absent")
    result = nirapi_comparison(CASES[1])
    assert result["secondary_weight_sum"] == pytest.approx(2)
    assert result["raw_weights"]["within_budget"]
    assert result["held_out"]["within_budget"]


def test_paper_consensus():
    fitted = roles.VariableSortingNormalization(**PARAMS).fit(TRAIN, draws=DRAWS)
    np.testing.assert_array_equal(
        fitted.fit_result_["raw_weights"], [[1, 1, 1, 0.5, 0]]
    )
    expected = np.array([-18, -4, 10, 24, 38]) / np.sqrt(146)
    np.testing.assert_allclose(
        fitted.transform(QUERY)[0], expected, atol=ATOL, rtol=RTOL
    )
    actual = fitted.transform(QUERY)
    np.testing.assert_array_equal(
        actual, np.vstack([fitted.transform(row) for row in QUERY])
    )

    restored = roles.NativeEstimator.from_n4me(fitted.to_n4me())
    np.testing.assert_array_equal(restored.transform(QUERY), actual)
    np.testing.assert_array_equal(
        restored.fit_result_["raw_weights"], [[1, 1, 1, 0.5, 0]]
    )

    replay = roles.VariableSortingNormalization(**PARAMS, seed=515).fit(
        TRAIN, draws=DRAWS
    )
    np.testing.assert_array_equal(replay.transform(QUERY), actual)
    with pytest.raises(N4MError, match="draws"):
        fitted.fit(TRAIN, draws=[*DRAWS, [0, 1]])
    np.testing.assert_array_equal(fitted.transform(QUERY), actual)


def test_paper_emsc():
    j = np.arange(1, 12, dtype=float)
    u = np.sin(j)
    x = np.vstack([u, 1.2 * u + 0.1 + 0.002 * j + 0.00001 * j**2])
    x[1, 6:8] += 0.2
    model = roles.VariableSortingNormalization(
        n_parameters=4, n_pairs=1, n_iterations=1, tolerance=0.001
    ).fit(x, draws=[[1, 0], [0, 1, 3, 4]])
    weights = np.ones(j.size)
    weights[6:8] = 0
    np.testing.assert_array_equal(model.fit_result_["raw_weights"], weights[None, :])
    reference = x.mean(axis=0)
    query = 2.3 * u - 0.1 + 0.042 * j - 0.009 * j**2 + (j == 9) * 0.21
    baseline = np.column_stack([np.ones(j.size), j, j**2])
    design = np.column_stack([reference, baseline])
    coeff = np.linalg.lstsq(
        design * np.sqrt(weights[:, None]), query * np.sqrt(weights), rcond=None
    )[0]
    expected = (query - baseline @ coeff[1:]) / coeff[0]
    np.testing.assert_allclose(
        model.transform(query)[0], expected, atol=ATOL, rtol=RTOL
    )
    restored = roles.NativeEstimator.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(restored.transform(query), model.transform(query))


@pytest.mark.parametrize(
    "options, expected", [({}, 0), ({"consensus_threshold": "inclusive"}, 1)]
)
def test_exact_threshold(options, expected):
    train = np.array([[0, 1, 2, 3], [1, 3, 5.125, 7]], dtype=float)
    model = roles.VariableSortingNormalization(
        n_pairs=2, n_iterations=1, tolerance=0.125, **options
    ).fit(train, draws=[[1, 0], [0, 1]] * 2)
    np.testing.assert_array_equal(
        model.fit_result_["raw_weights"], [[1, 1, expected, 1]]
    )


def test_first_winner_and_rank_deficient_attempt():
    train = np.array([[0, 0, 1, 2, 3], [1, 1, 3, 10, 17]], dtype=float)
    model = roles.VariableSortingNormalization(
        n_pairs=1, n_iterations=3, tolerance=0.125
    )
    for subsets, expected in [
        ([[0, 2], [2, 3]], [[1, 1, 1, 0, 0]]),
        ([[2, 3], [0, 2]], [[0, 0, 1, 1, 1]]),
    ]:
        model.fit(train, draws=[[1, 0], [0, 1], *subsets])
        np.testing.assert_array_equal(model.fit_result_["raw_weights"], expected)
    with pytest.raises(N4MError, match="no valid consensus"):
        model.fit(train, draws=[[1, 0], [0, 1], [1, 0], [0, 1]])
    matlab = roles.VariableSortingNormalization(
        n_pairs=2, n_iterations=1, tolerance=0.125, preset="matlab"
    ).fit(train, draws=[[1, 0], [0, 1]] * 2)
    np.testing.assert_array_equal(matlab.fit_result_["raw_weights"], [[1, 1, 1, 1, 1]])


@pytest.mark.parametrize(
    "draws",
    [DRAWS[:-1], [[1, 1], *DRAWS[1:]], [[3, 0], *DRAWS[1:]], [[0.5, 0], *DRAWS[1:]]],
)
def test_draw_refusals(draws):
    with pytest.raises(N4MError, match="vsn."):
        roles.VariableSortingNormalization(**PARAMS).fit(TRAIN, draws=draws)


def test_mixed_automatic_mode_and_explicit_weight_power():
    with pytest.raises(N4MError, match="MBA-GUI"):
        roles.VariableSortingNormalization(preset="matlab", n_parameters=2, tolerance=0.0).fit(TRAIN)
    role = roles.VariableSortingNormalization(
        n_parameters=2, tolerance=0.0, weight_power=1.5
    ).fit(TRAIN)
    state = role.fit_result_
    assert state["tolerance"] > 0
    assert state["weight_power"] == 1.5
    for name in ("consensus_threshold", "empty_consensus", "polynomial_correction"):
        assert state[name] == 0
    restored = roles.NativeEstimator.from_n4me(role.to_n4me())
    np.testing.assert_array_equal(restored.transform(QUERY), role.transform(QUERY))


def test_defaults_and_refusals():
    new = roles.VariableSortingNormalization()
    with pytest.raises((N4MError, RuntimeError, ValueError), match="fit"):
        new.transform(QUERY)
    with pytest.raises(N4MError, match="shape"):
        new.fit(TRAIN[:1])
    with pytest.raises(N4MError, match="NaN or Inf at row 0 col 0"):
        new.fit(np.full_like(TRAIN, np.nan))
    for params in (
        {"n_parameters": 6},
        {"weight_power": -1},
        {"tolerance": -1},
        {"n_parameters": 3, "correction": "weighted_snv"},
    ):
        with pytest.raises((N4MError, ValueError)):
            roles.VariableSortingNormalization(**params).fit(TRAIN)
    fitted = new.fit(TRAIN)
    duplicate = roles.VariableSortingNormalization(seed=0).fit(TRAIN)
    state = fitted.fit_result_
    assert state["n_parameters"] == 2
    assert state["n_pairs"] == round(200 * np.log10(TRAIN.shape[0]))
    assert state["n_iterations"] == round(100 * np.log10(TRAIN.shape[1]))
    assert state["weight_power"] == 1
    assert state["tolerance"] > 0
    np.testing.assert_array_equal(fitted.transform(QUERY), duplicate.transform(QUERY))
    with pytest.raises(N4MError, match="shape"):
        fitted.transform(QUERY[:, :-1])
    with pytest.raises((N4MError, ValueError)):
        fitted.transform(np.full_like(QUERY, np.inf))
    with pytest.raises((N4MError, ValueError)):
        fitted.transform(np.ones_like(QUERY))
    # The historical eps estimator is CorrelationWeightedSNV (see CHANGELOG).
    with pytest.raises(TypeError, match="eps"):
        roles.VariableSortingNormalization(eps=0.25)


def test_legacy_n4me_migrates_to_correlation_weighted_snv():
    fixture = (
        Path(__file__).resolve().parents[3]
        / "parity/fixtures/estimator_roles_n4me.json"
    )
    payload = json.loads(fixture.read_bytes())
    # The fixture keeps the byte-identical historical state under its new method identity.
    case = next(
        row
        for row in payload["cases"]
        if row["method_id"] == "preprocessing.scatter.correlation_weighted_snv"
    )
    model = roles.NativeEstimator.from_n4me(base64.b64decode(case["n4me_base64"]))
    assert type(model) is roles.CorrelationWeightedSNV


def test_historical_correlation_witness_has_no_published_verdict():
    campaign = (
        Path(__file__).resolve().parents[3]
        / "docs/benchmarks/anchored-campaign.json.gz"
    )
    with gzip.open(campaign, "rt") as source:
        scopes = json.load(source)["scopes"]
    scope = next(row for row in scopes if row["method"] == "preprocessing.scatter.vsn")
    migrated = upgrade_scope(scope)
    assert migrated["method"] == "preprocessing.scatter.correlation_weighted_snv"
    assert migrated["references"] == []
    assert not any(
        edge["relation"] in {"primary", "secondary"} for edge in migrated["comparisons"]
    )
    assert any(run["role"] == "native" for run in migrated["runs"])


def test_polynomial_correction_preserves_weighted_orthogonality():
    """A cubic trend must disappear even when unscaled moments nearly cancel."""
    j = np.linspace(-1, 1, 65)
    signal = np.sin(12 * j) + 3 + j - 0.3 * j**3
    x = np.stack([signal, 1.2 * signal + 0.2 * j**2])
    fitted = roles.VariableSortingNormalization(
        preset="matlab", n_parameters=5, n_pairs=2, n_iterations=1, tolerance=0.001
    ).fit(x, draws=[[1, 0], [0, 7, 18, 30, 59]] * 2)
    np.testing.assert_array_equal(fitted.fit_result_["effective_weights"], np.ones((1, 65)))
    basis = np.vander(j, 4)
    residual = x - (basis @ np.linalg.lstsq(basis, x.T, rcond=None)[0]).T
    expected = residual / residual.std(axis=1, ddof=1, keepdims=True)
    actual = fitted.transform(x)
    np.testing.assert_allclose(actual, expected, atol=4e-14, rtol=0)
    restored = roles.NativeEstimator.from_n4me(fitted.to_n4me())
    np.testing.assert_array_equal(restored.transform(x), actual)


def test_matlab_vsn_removes_large_constant_before_weighting():
    """A representable offset must not contaminate the weak spectral variation."""
    j = np.arange(120, dtype=float)
    x = np.stack([j, 2 * j + 1])
    model = roles.VariableSortingNormalization(
        preset="matlab", n_parameters=2, n_pairs=2, n_iterations=1, tolerance=0.001
    ).fit(x, draws=[[1, 0], [1, 11]] * 2)
    query = np.remainder(j**2, 13)[None, :]
    np.testing.assert_allclose(
        model.transform(query + 2**30), model.transform(query), rtol=0, atol=5e-15
    )
