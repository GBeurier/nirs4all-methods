"""The native scatter corrections against their published implementations (R prospectr, pls, EMSC)."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import runtime, scatter
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
)

pytest.importorskip("n4m")


def _requires(*packages):
    return pytest.mark.skipif(
        not runtime.r_package_available(*packages),
        reason=f"R package {packages} is absent",
    )


@_requires("prospectr", "jsonlite")
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_snv_matches_prospectr_standard_normal_variate(scenario):
    fit, evaluate = scenario_data(scenario)
    agreement = runtime.compare(
        scatter.native_snv(fit, evaluate),
        scatter.snv_prospectr(evaluate).outputs["corrected"],
    )
    assert agreement.within_budget, agreement


@_requires("prospectr", "jsonlite")
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_msc_matches_prospectr_msc(scenario):
    fit, evaluate = scenario_data(scenario)
    agreement = runtime.compare(
        scatter.native_msc(fit, evaluate),
        scatter.msc_prospectr(fit, evaluate).outputs["corrected"],
    )
    assert agreement.within_budget, agreement


@_requires("pls", "jsonlite")
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_msc_matches_pls_msc(scenario):
    fit, evaluate = scenario_data(scenario)
    agreement = runtime.compare(
        scatter.native_msc(fit, evaluate),
        scatter.msc_pls(fit, evaluate).outputs["corrected"],
    )
    assert agreement.within_budget, agreement


@_requires("EMSC", "jsonlite")
@pytest.mark.xfail(
    strict=True,
    reason="The native EMSC basis is [reference, lambda..lambda^d] without a constant term; EMSC::EMSC_model always "
    "includes the constant (Martens and Stark 1991). Reproduction: pls-normal-tall-v1, degree 2, max abs difference 39.6.",
)
def test_emsc_matches_the_emsc_package():
    fit, evaluate = scenario_data("pls-normal-tall-v1")
    agreement = runtime.compare(
        scatter.native_emsc(fit, evaluate),
        scatter.emsc_package(fit, evaluate).outputs["corrected"],
    )
    assert agreement.within_budget, agreement


@_requires("EMSC", "jsonlite")
def test_emsc_difference_is_the_constant_term():
    """A least-squares replica with the constant reproduces the package; without it, the native."""
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    reference = fit.mean(axis=0)
    axis = np.arange(fit.shape[1], dtype=np.float64)

    def emsc(extra):
        design = np.column_stack([reference, *extra, axis, axis**2])
        coefficients = np.linalg.lstsq(design, evaluate.T, rcond=None)[0]
        nuisance = design[:, 1:] @ coefficients[1:]
        return ((evaluate.T - nuisance) / coefficients[0]).T

    package = scatter.emsc_package(fit, evaluate).outputs["corrected"]
    assert runtime.compare(emsc([np.ones_like(axis)]), package).max_abs < 1e-8
    assert runtime.compare(emsc([]), scatter.native_emsc(fit, evaluate)).max_abs < 1e-8
