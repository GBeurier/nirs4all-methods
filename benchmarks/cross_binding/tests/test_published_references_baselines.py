"""The native baselines against the authors' airPLS and the R baseline package."""

import pytest

from benchmarks.cross_binding.published_references import baselines, runtime, sources
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
)

pytest.importorskip("n4m")

AIRPLS = {"lam": 4000.0, "max_iter": 50, "tol": 1e-3}


def _requires(*packages):
    return pytest.mark.skipif(
        not runtime.r_package_available(*packages),
        reason=f"R package {packages} is absent",
    )


@_requires("baseline", "jsonlite")
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_asls_matches_baseline_als_at_a_well_conditioned_penalty(scenario):
    """Agreement is limited by the conditioning of the penalty system: it holds to lam 100 and degrades with lam."""
    fit, evaluate = scenario_data(scenario)
    native = baselines.native_baseline(
        "AsLS", fit, evaluate, lam=100.0, p=0.02, max_iter=50, tol=1e-3
    )
    reference = baselines.asls_baseline(
        evaluate, lam=100.0, p=0.02, max_iter=50
    ).outputs["corrected"]
    assert runtime.compare(native, reference).within_budget


@_requires("baseline", "jsonlite")
def test_modpoly_departs_from_baseline_modpolyfit_where_the_clip_reference_differs():
    """baseline::modpolyfit clips against the original spectrum, the native against the previous modified spectrum."""
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    native = baselines.native_baseline(
        "ModPoly", fit, evaluate, polyorder=2, max_iter=250, tol=1e-3
    )
    reference = baselines.modpoly_baseline(
        evaluate, degree=2, tol=1e-3, rep=250
    ).outputs["corrected"]
    assert runtime.compare(native, reference).max_abs > 1e-3


@_requires("jsonlite")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.R"),
    reason="N4M_PUBLISHED_SOURCES does not hold the authors' airPLS.R",
)
@pytest.mark.xfail(
    strict=True,
    reason="The authors' R airPLS always sets the end weights w[1] = w[m] = exp(i max(d-)/sum(d-)); Eq. 9 of the paper and "
    "the native have no end rule. Reproduction: pls-reflectance-wide-v1, lam 4000, differences 2, max abs difference 0.0101.",
)
def test_airpls_matches_the_authors_r_code():
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    run = baselines.airpls_authors_r(evaluate, lam=4000.0, itermax=51)
    native = baselines.native_baseline("AirPLS", fit, evaluate, **AIRPLS)
    assert runtime.compare(native, run.outputs["corrected"]).within_budget


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.m"),
    reason="N4M_PUBLISHED_SOURCES does not hold the authors' airPLS.m",
)
@pytest.mark.xfail(
    strict=True,
    reason="With the authors' edge weights off (wep = 0, p = 0: the paper's rule) the native stays 2.4 times outside the "
    "1e-12/1e-10 budget on pls-reflectance-wide-v1 (max abs difference 4.2e-12) and the iteration path flips on noisy rows.",
)
def test_airpls_matches_the_authors_matlab_code_without_edge_weights():
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    run = baselines.airpls_authors_matlab(
        evaluate, lam=4000.0, itermax=51, wep=0.0, p=0.0
    )
    native = baselines.native_baseline("AirPLS", fit, evaluate, **AIRPLS)
    solved = baselines.rows_solved(run)
    assert solved.all()
    assert runtime.compare(
        native[solved], run.outputs["corrected"][solved]
    ).within_budget
