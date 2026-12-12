"""The native scatter corrections against their published implementations (R prospectr, pls, EMSC)."""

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
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_emsc_matches_the_emsc_package(scenario, degree):
    fit, evaluate = scenario_data(scenario)
    agreement = runtime.compare(
        scatter.native_emsc(fit, evaluate, degree=degree),
        scatter.emsc_package(fit, evaluate, degree=degree).outputs["corrected"],
    )
    assert agreement.within_budget, agreement
