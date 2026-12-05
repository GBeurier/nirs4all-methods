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


def test_only_the_option_set_prospectr_expresses_uses_it_for_snv():
    snv = [case for case in _scatter_cases() if case.method == "preprocessing.scatter.snv"]
    external = {case.variant: _ref(case) for case in snv}
    # prospectr::standardNormalVariate always centers and scales with the sample standard deviation (ddof 1).
    assert external["center-True-scale-True-ddof-1"] == ("R", "prospectr::standardNormalVariate")
    assert {variant: ref for variant, ref in external.items() if variant != "center-True-scale-True-ddof-1"} == {
        "center-True-scale-True-ddof-0": ("Python", "numpy.mean + numpy.std"),
        "center-True-scale-False-ddof-0": ("Python", "numpy.mean + numpy.std"),
        "center-False-scale-True-ddof-1": ("Python", "numpy.mean + numpy.std"),
    }


def test_msc_reference_is_the_whole_prospectr_method_on_the_calibration_mean():
    (msc,) = (case for case in _scatter_cases() if case.method == "preprocessing.scatter.msc")
    assert _ref(msc) == ("R", "prospectr::msc") and msc.params == {} and msc.packages == ()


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
