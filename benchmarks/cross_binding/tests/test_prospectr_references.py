"""The direct spectral evidence uses the whole-method prospectr functions wherever they express the method's options."""

import shutil
import subprocess

import numpy as np
import pytest

from benchmarks.cross_binding import spectral_live_evidence as spectral


def _prospectr_version():
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    done = subprocess.run([rscript, "--vanilla", "-e", 'cat(as.character(packageVersion("prospectr")))'],
                          capture_output=True, text=True, timeout=60, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


needs_prospectr = pytest.mark.skipif(_prospectr_version() != "0.2.8", reason="needs Rscript with prospectr 0.2.8")
RNG = np.random.default_rng(20261205)
FIT = 1 + 0.2 * RNG.normal(size=(7, 12))
EVALUATE = 1 + 0.3 * RNG.laplace(size=(4, 12))


def _scatter_cases():
    return list(spectral.scatter_cases(FIT, np.random.default_rng(1)))


def _ref(case):
    return case.language, case.symbol


def test_snv_reference_is_the_numpy_row_formula_in_every_option_set_and_prospectr_is_a_third_party_of_one():
    snv = [case for case in _scatter_cases() if case.method == "preprocessing.scatter.snv"]
    # One reference per method, shared by the CLI and the n4a pipelines: the NumPy formula, never prospectr.
    assert {case.variant: _ref(case) for case in snv} == {
        variant: ("Python", "numpy.mean + numpy.std")
        for variant in (
            "center-True-scale-True-ddof-0",
            "center-True-scale-True-ddof-1",
            "center-True-scale-False-ddof-0",
            "center-False-scale-True-ddof-1",
        )
    }
    # prospectr::standardNormalVariate centers and scales with the sample standard deviation (ddof 1): that single
    # option set carries it, as a measured third party. No other option set can claim it.
    third = {case.variant: case.third_party for case in snv}
    assert [variant for variant, party in third.items() if party is not None] == ["center-True-scale-True-ddof-1"]
    party = third["center-True-scale-True-ddof-1"]
    assert (party.key, party.symbol, party.language, party.packages) == (
        "prospectr", "prospectr::standardNormalVariate", "R", ())
    assert all(case.description is None for case in snv if case.third_party is None)
    described = next(case for case in snv if case.third_party is not None).description
    assert "sample standard deviation (ddof 1)" in described and "NaN (0 / 0)" in described


def test_msc_reference_is_the_scipy_gelsd_composition_and_prospectr_is_a_third_party():
    (msc,) = (case for case in _scatter_cases() if case.method == "preprocessing.scatter.msc")
    assert _ref(msc) == ("Python", "scipy.linalg.lstsq (gelsd)") and msc.params == {} and msc.packages == ("scipy",)
    assert (msc.third_party.key, msc.third_party.symbol, msc.third_party.language) == ("prospectr", "prospectr::msc", "R")
    # The measured loss of the stock routine at a large offset is stated beside it, not hidden in a tolerance.
    assert "offset +500" in msc.description and "6.1e-8" in msc.description and "2.3e-13" in msc.description
    # The reference reproduces the regression: this is the NumPy mean and SciPy least squares, not the stock routine.
    reference = FIT.mean(axis=0)
    design = np.column_stack((np.ones(reference.size), reference))
    query = np.asarray(msc.evaluation)
    offset, slope = np.linalg.lstsq(design, query.T, rcond=None)[0]
    assert np.abs(msc.reference() - (query - offset[:, None]) / slope[:, None]).max() < 1e-12


def test_prospectr_snv_claim_is_refused_for_another_option_set_and_for_a_constant_row():
    ok = {"with_mean": True, "with_std": True, "ddof": 1}
    assert spectral.prospectr_snv_refusal(ok, EVALUATE) is None
    assert spectral.prospectr_snv_third_party(ok, EVALUATE) is not None
    for params in (
        {"with_mean": True, "with_std": True, "ddof": 0},
        {"with_mean": True, "with_std": False, "ddof": 0},
        {"with_mean": False, "with_std": True, "ddof": 1},
        {"with_mean": True, "with_std": True},
    ):
        assert "no form" in spectral.prospectr_snv_refusal(params, EVALUATE)
        assert spectral.prospectr_snv_third_party(params, EVALUATE) is None
    constant = np.vstack((np.full(EVALUATE.shape[1], 2.0), EVALUATE))
    assert "rows [0] are exactly constant" in spectral.prospectr_snv_refusal(ok, constant)
    assert spectral.prospectr_snv_third_party(ok, constant) is None
    # The call itself re-checks its rows, so an input changed after the claim was made cannot publish NaN as a result.
    rows = EVALUATE.copy()
    party = spectral.prospectr_snv_third_party(ok, rows)
    rows[1, :] = 0.5
    with pytest.raises(ValueError, match="exactly constant"):
        party.call()


@needs_prospectr
def test_prospectr_snv_is_the_row_formula_with_the_sample_standard_deviation_and_is_undefined_on_a_constant_row():
    values, versions = spectral.r_prospectr("snv", FIT, EVALUATE)
    expected = (EVALUATE - EVALUATE.mean(axis=1, keepdims=True)) / EVALUATE.std(axis=1, ddof=1, keepdims=True)
    assert versions == {"R": versions["R"], "prospectr": "0.2.8"} and versions["R"] == "4.3.3"
    assert np.abs(values - expected).max() < 1e-14
    # ddof 0 is another method: the output differs by sqrt((n - 1) / n), so it can never be mistaken for a match.
    ddof0 = (EVALUATE - EVALUATE.mean(axis=1, keepdims=True)) / EVALUATE.std(axis=1, ddof=0, keepdims=True)
    assert np.abs(values - ddof0).max() > 1e-2
    # A row without spread is 0 / 0 for prospectr. Methods and the SDK define it as an exact zero row.
    constant = np.vstack((np.full(12, 2.0), EVALUATE))
    undefined, _ = spectral.r_prospectr("snv", FIT, constant)
    assert np.isnan(undefined[0]).all() and np.array_equal(undefined[1:], values)


@needs_prospectr
def test_prospectr_msc_regresses_every_row_on_the_calibration_mean_spectrum():
    values, versions = spectral.r_prospectr("msc", FIT, EVALUATE)
    reference = FIT.mean(axis=0)
    design = np.column_stack((np.ones(reference.size), reference))
    offset, slope = np.linalg.lstsq(design, EVALUATE.T, rcond=None)[0]
    assert versions["prospectr"] == "0.2.8"
    assert np.abs(values - (EVALUATE - offset[:, None]) / slope[:, None]).max() < 1e-12


@needs_prospectr
def test_the_third_party_calls_return_the_values_and_the_r_versions_they_ran():
    ok = {"with_mean": True, "with_std": True, "ddof": 1}
    values, versions = spectral.prospectr_snv_third_party(ok, EVALUATE).call()
    assert values.shape == EVALUATE.shape and versions["prospectr"] == "0.2.8" and versions["R"] == "4.3.3"
    (msc,) = (case for case in _scatter_cases() if case.method == "preprocessing.scatter.msc")
    values, versions = msc.third_party.call()
    assert values.shape == np.asarray(msc.evaluation).shape and versions["prospectr"] == "0.2.8"
