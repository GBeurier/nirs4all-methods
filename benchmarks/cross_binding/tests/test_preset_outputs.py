"""Frozen package results and stock searches with replayed random choices."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError

from benchmarks.cross_binding.mcd_profiles import robustbase_reference
from benchmarks.cross_binding.vsn_reference import SOURCE_HASH

FIXTURE = json.loads((Path(__file__).parent / "fixtures/mf3.json").read_text())


def test_octave_grid_answers():
    case = FIXTURE["prompt"]
    assert case["vsn_sha256"] == SOURCE_HASH
    x = np.asarray(case["X"])
    model = roles.VariableSortingNormalization(
        preset="matlab_prompt", tolerance=0.1, n_parameters=2, n_pairs=4, n_iterations=3
    ).fit(x, draws=case["draws"])
    np.testing.assert_array_equal(model.fit_result_["effective_weights"].ravel(), case["weights"])
    for fitted in (model, type(model).from_n4me(model.to_n4me())):
        np.testing.assert_allclose(fitted.transform(x), case["z"], atol=1e-12, rtol=1e-10)


def test_full_spline_search():
    case = FIXTURE["spline"]
    x = np.array(case["X"])
    y = roles.SplineSmoothing(preset="scipy_1_18_1").augment(x)
    np.testing.assert_allclose(y, case["y"], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("n", [61, 610, 1501])
def test_sklearn_partitioned_search(n):
    from sklearn.covariance import MinCovDet

    draws = []

    class Recorder(np.random.RandomState):
        def permutation(self, x):
            result = super().permutation(x)
            draws.append(result.copy())
            return result

    x = np.random.default_rng(42).normal(size=(n, 2))
    ref = MinCovDet(random_state=Recorder(0)).fit(x)
    fit = roles.XOutlierFilter(method="robust_mahalanobis", preset="sklearn_1_9").fit(
        x, draws=draws
    )
    np.testing.assert_array_equal(fit.fit_result_["raw_support"].ravel(), np.flatnonzero(ref.raw_support_))
    np.testing.assert_allclose(fit.fit_result_["scatter"], ref.covariance_, atol=1e-12, rtol=1e-10)


def test_deterministic_search_from_inithsets():
    if not os.getenv("N4M_RSCRIPT"):
        pytest.skip("requires the robustbase qualification environment")
    x = np.random.default_rng(42).normal(size=(61, 2))
    ref = robustbase_reference(x, 0.5, True, os.environ["N4M_RSCRIPT"])
    rng = np.random.default_rng(42)
    draws = [rng.choice(61, 32, replace=False) for _ in range(40)]
    fitted = roles.XOutlierFilter(method="robust_mahalanobis", preset="robustbase_0_99_det").fit(
        x, draws=draws
    )
    np.testing.assert_array_equal(fitted.fit_result_["raw_support"].ravel(), ref["raw_support"])


@pytest.mark.parametrize("method", ["iqr", "mad", "zscore", "percentile"])
def test_empty_trimming_interval(method):
    x = np.ones((3, 1))
    with pytest.raises(N4MError, match="feature-engine.*low variation"):
        roles.YOutlierFilter(method=method, preset="feature_engine_1_9").fit(x, x[:, 0])
    roles.YOutlierFilter(method=method).fit(x, x[:, 0])


def test_selector_package_failures():
    x = np.random.default_rng(42).normal(size=(40, 12))
    with pytest.raises(N4MError, match="carsAlgo.*object 'p' not found"):
        roles.CARS(preset="carsalgo_0_5_no_plot").fit(x, x[:, 0])
    with pytest.raises(N4MError, match="libPLS.*loop indefinitely"):
        roles.IRIV(n_components=1, preset="libpls_1_95").fit(x[:, :3], x[:, 0])


def test_energy_tied_permutations():
    # energy::eqdist.etest(matrix(0,6,2), sizes=c(3,3), R=9)$p.value
    x = np.zeros((6, 2))
    for preset, expected in (("energy", 0.1), ("none", 1.0)):
        result = roles.EnergyDistance(preset=preset, n_permutations=9, seed=3).run(
            x, groups=[1, 1, 1, 2, 2, 2]
        )
        assert result["p_value"] == expected


def test_jackson_near_zero_power():
    # specProc:::q_limit(2*c(1,rep(t,10))/23, .95, "jackson"), h0=0.0005
    t = 0.06088234227784142
    u = np.diag(np.sqrt([2, 1] + [t] * 10))
    x = np.vstack([u, -u])
    limit = roles.QResiduals(n_components=1, preset="specproc").run(x)["ucl"]
    assert limit == pytest.approx(0.40857567603395162, abs=1e-12, rel=1e-10)


def test_nirapi_single_row_and_integer_storage():
    x = np.array([[1., 2., 4., 8.]])
    # nirapi 1.0.0 VSN(x) and VSN(x.astype(int)) with a single calibration row.
    expected = (x - x.mean()) / x.std()
    for preset, result in (("nirapi_1_0", expected), ("nirapi_1_0_integer", [[-1, 0, 0, 1]])):
        fit = roles.VariableSortingNormalization(preset=preset).fit(x)
        np.testing.assert_array_equal(fit.fit_result_["raw_weights"], np.ones_like(x))
        np.testing.assert_allclose(fit.transform(x), result, atol=1e-12, rtol=1e-10)


def test_randomization_campaign_reference():
    from benchmarks.campaign import composed

    method = "selection.randomization"
    x = np.random.default_rng(42).normal(size=(40, 100))
    data, params, inputs, role, stock = composed.profile(method, x, x[:, :1], 42)
    actual = composed.execute(method, data, params, inputs, role)
    np.testing.assert_array_equal(actual["selected_indices"], stock()["selected_indices"])


def test_matlab_one_pair_and_zero_normalization():
    # Same Octave matrix and initial RNG state as the prompt transcript,
    # explicit tolerance=0.1, order=2, one pair and three iterations.
    x = np.asarray(FIXTURE["prompt"]["X"])
    model = roles.VariableSortingNormalization(
        preset="matlab", tolerance=0.1, n_parameters=2, n_pairs=1, n_iterations=3
    ).fit(x, draws=[[1, 4], [7, 5], [5, 2], [4, 8]])
    assert model.fit_result_["effective_weights"] == 6.0
    z = x - x.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(model.transform(x), z / z.std(axis=1, ddof=1, keepdims=True) / 6)
    assert np.isnan(model.transform(np.zeros((1, 9)))).all()


def test_desctools_robscale_zero_mad():
    # Transposed RobScale(cbind(rep(1,5),c(0,1,1,1,2))), DescTools 0.99.60.
    # CRAN source SHA256 2c20d8579ddc6278e1069ad6d546a760f62d9e8dcc956ce09f58afadb573bcbc
    x = np.array([[1.0] * 5, [0.0, 1.0, 1.0, 1.0, 2.0]])
    expected = [[np.nan] * 5, [-np.inf, np.nan, np.nan, np.nan, np.inf]]
    np.testing.assert_array_equal(roles.RNV(preset="desctools").fit_transform(x), expected)
