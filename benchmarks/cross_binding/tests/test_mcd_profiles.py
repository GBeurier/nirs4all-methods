"""Parity of the FAST-MCD post-search profiles against the published packages."""

import os
import shutil
import subprocess

import numpy as np
import pytest

from benchmarks.cross_binding.mcd_profiles import (
    cases,
    compare,
    robustbase_reference,
    sklearn_reference,
)


@pytest.mark.parametrize("case", list(cases()), ids=lambda case: case[0])
def test_sklearn_1_9_raw_support(case):
    pytest.importorskip("sklearn")
    _, data, fraction, _ = case
    sk = sklearn_reference(data, fraction)
    compare(data, "sklearn_1_9", sk, mcd_support_fraction=fraction)


def test_sklearn_1_9_assume_centered():
    pytest.importorskip("sklearn")
    _, data, _, _ = next(cases())
    reference = sklearn_reference(data, None, assume_centered=True)
    compare(data, "sklearn_1_9", reference, mcd_assume_centered=True)


@pytest.fixture(scope="module")
def rscript():
    executable = shutil.which(os.environ.get("N4M_REFERENCE_RSCRIPT", "Rscript"))
    if executable is None:
        pytest.skip("Rscript is unavailable")
    probe = subprocess.run(
        [executable, "-e", 'cat(requireNamespace("robustbase", quietly=TRUE))'],
        check=True,
        capture_output=True,
        text=True,
    )
    if probe.stdout == "FALSE":
        pytest.skip("robustbase is unavailable")
    return executable


@pytest.mark.parametrize("case", list(cases()), ids=lambda case: case[0])
@pytest.mark.parametrize("correction", [False, True])
def test_robustbase_0_99_raw_support(case, correction, rscript):
    name, data, _, alpha = case
    rb = robustbase_reference(data, alpha, correction, rscript)
    if name == "all_reweighted":
        np.testing.assert_array_equal(rb["reweight_support"], np.arange(len(data)))
        np.testing.assert_array_equal(rb["correction_factors"][2:], [1, 1])
    compare(
        data,
        "robustbase_0_99",
        rb,
        mcd_alpha=alpha,
        mcd_finite_sample_correction=correction,
    )
