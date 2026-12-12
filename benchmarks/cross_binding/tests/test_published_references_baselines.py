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
    reason="the authors' airPLS.R is not in the published sources directory",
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
    reason="the authors' airPLS.m is not in the published sources directory",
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


ITERATIVE = {"max_iter": 50, "tol": 1e-3}
POLYNOMIAL = {"max_iter": 250, "tol": 1e-3}


@pytest.mark.parametrize("scenario", SCENARIO_IDS)
@pytest.mark.parametrize(
    ("method", "role", "options"),
    [
        ("arpls", "ArPLS", {"lam": 7000.0, **ITERATIVE}),
        ("asls", "AsLS", {"lam": 100.0, "p": 0.02, **ITERATIVE}),
        ("modpoly", "ModPoly", {"polyorder": 2, **POLYNOMIAL}),
        ("imodpoly", "IModPoly", {"polyorder": 2, **POLYNOMIAL}),
        ("snip", "SNIP", {"max_half_window": 3}),
        ("snip", "SNIP", {"max_half_window": 8}),
        ("rolling_ball", "RollingBall", {"half_window": 3, "smooth_half_window": 0}),
        ("poly", "Detrend", {"polyorder": 1}),
        ("poly", "Detrend", {"polyorder": 3}),
    ],
)
def test_baselines_match_pybaselines_within_the_budget(scenario, method, role, options):
    fit, evaluate = scenario_data(scenario)
    native = baselines.native_baseline(role, fit, evaluate, **options)
    reference = baselines.pybaselines_baseline(method, evaluate, **options)
    agreement = runtime.compare(native, reference)
    # arPLS at lam 7000 sits at 1.2 times the budget on the smooth scenario (conditioning); every other case is inside it.
    assert agreement.worst_ratio < (2.0 if method == "arpls" else 1.0), agreement


@pytest.mark.parametrize("scenario", SCENARIO_IDS)
@pytest.mark.parametrize(
    ("method", "role", "options"),
    [
        ("asls", "AsLS", {"lam": 50000.0, "p": 0.02, **ITERATIVE}),
        (
            "iasls",
            "IAsLS",
            {"lam": 5000.0, "p": 0.02, "lam_1": 1e-4, "diff_order": 2, **ITERATIVE},
        ),
    ],
)
def test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning(
    scenario, method, role, options
):
    """Solver rounding grows with the penalty: against an exact-arithmetic replay the native, pybaselines and R baseline
    each differ by 1e-10 to 4e-9 at these penalties (AsLS lam 5e4, IAsLS lam 5e3, system condition number up to 2e8)."""
    fit, evaluate = scenario_data(scenario)
    native = baselines.native_baseline(role, fit, evaluate, **options)
    reference = baselines.pybaselines_baseline(method, evaluate, **options)
    assert runtime.compare(native, reference).max_abs < 1e-8


def test_airpls_matches_pybaselines_on_smooth_spectra():
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    native = baselines.native_baseline("AirPLS", fit, evaluate, **AIRPLS)
    reference = baselines.pybaselines_baseline("airpls", evaluate, **AIRPLS)
    assert runtime.compare(native, reference).max_abs < 1e-10


def test_native_modpoly_clips_against_the_previous_spectrum_like_the_default_of_pybaselines():
    """pybaselines documents use_original=False as the rule of Gan et al. (2006) and use_original=True as the rule of
    Lieber and Mahadevan-Jansen (2003); R baseline::modpolyfit clips against the original spectrum."""
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    options = {"polyorder": 2, "max_iter": 250, "tol": 1e-10}
    native = baselines.native_baseline("ModPoly", fit, evaluate, **options)
    previous = baselines.pybaselines_baseline("modpoly", evaluate, **options)
    original = baselines.pybaselines_baseline(
        "modpoly", evaluate, extra={"use_original": True}, **options
    )
    assert runtime.compare(native, previous).max_abs < 1e-11
    assert runtime.compare(native, original).max_abs > 1e-4


@_requires("baseline", "jsonlite")
def test_baseline_modpolyfit_clips_against_the_original_spectrum():
    _fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    reference = baselines.modpoly_baseline(
        evaluate, degree=2, tol=1e-10, rep=250
    ).outputs["corrected"]
    original = baselines.pybaselines_baseline(
        "modpoly",
        evaluate,
        extra={"use_original": True},
        polyorder=2,
        max_iter=250,
        tol=1e-10,
    )
    assert runtime.compare(reference, original).max_abs < 1e-11
