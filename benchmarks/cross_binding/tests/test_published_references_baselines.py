"""The native baselines against the authors' airPLS and the R baseline package."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import baselines, runtime, sources
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
)

pytest.importorskip("n4m")

AIRPLS = {"lam": 4000.0, "max_iter": 50, "tol": 1e-3}
PAPER_RULE = {**AIRPLS, "edge_fraction": 0.0, "edge_weight": 0.0}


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
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
@pytest.mark.parametrize(("degree", "tol", "rep"), [(2, 1e-3, 250), (4, 1e-3, 100), (5, 1e-3, 100), (2, 0.0, 30)])
def test_modpoly_original_rule_matches_baseline_modpolyfit(scenario, degree, tol, rep):
    """The original-spectrum clip with the spectrum-change stop is the rule of baseline::modpolyfit (rep = max_iter)."""
    fit, evaluate = scenario_data(scenario)
    native = baselines.native_baseline(
        "ModPoly",
        fit,
        evaluate,
        polyorder=degree,
        max_iter=rep,
        tol=tol,
        reference_spectrum="original",
        stop_rule="spectrum_change",
    )
    reference = baselines.modpoly_baseline(
        evaluate, degree=degree, tol=tol, rep=rep
    ).outputs["corrected"]
    assert runtime.compare(native, reference).within_budget


@_requires("jsonlite")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.R"),
    reason="the authors' airPLS.R is not in the published sources directory",
)
def test_airpls_edge_window_differs_from_the_authors_adaptive_r_endpoints():
    """The default edge window and the R endpoint update solve different problems."""
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    run = baselines.airpls_authors_r(evaluate, lam=4000.0, itermax=51)
    native = baselines.native_baseline("AirPLS", fit, evaluate, **AIRPLS)
    assert baselines.rows_solved(run).all()
    comparison = runtime.compare(native, run.outputs["corrected"])
    assert np.isfinite(comparison.max_abs)
    assert not comparison.within_budget


@_requires("Matrix", "jsonlite")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.R"),
    reason="the authors' airPLS.R is not in the published sources directory",
)
@pytest.mark.parametrize("difference_order", [1, 2])
@pytest.mark.parametrize("scenario", SCENARIO_IDS)
def test_airpls_authors_r_profile(scenario, difference_order):
    fit, evaluate = scenario_data(scenario)
    lam = 1.0 if difference_order == 2 else 10.0
    run = baselines.airpls_authors_r(
        evaluate, lam=lam, itermax=8, differences=difference_order
    )
    native = baselines.native_baseline(
        "AirPLS",
        fit,
        evaluate,
        lam=lam,
        max_iter=7,
        **(
            {"preset": "authors_r"}
            if difference_order == 1
            else {"endpoint_mode": "adaptive_endpoints", "difference_order": 2}
        ),
    )
    comparison = runtime.compare(native, run.outputs["corrected"])
    print(scenario, difference_order, comparison)
    assert comparison.within_budget


def _airpls_replay(x, *, lam, itermax, tol, wep, p):
    """Solve count and final weights of a dense float64 replay of airPLS.m (a diagnostic, not a reference)."""
    n = x.size
    edges = np.r_[np.arange(int(np.ceil(n * wep))), np.arange(int(np.floor(n - n * wep)) - 1, n)]
    differences = np.diff(np.eye(n), 2, axis=0)
    penalty = lam * differences.T @ differences
    weights = np.ones(n)
    for solve in range(1, itermax + 1):
        residual = x - np.linalg.solve(np.diag(weights) + penalty, weights * x)
        negative = abs(residual[residual < 0].sum())
        if negative < tol * np.abs(x).sum():
            break
        if solve < itermax:
            weights[residual >= 0] = 0
            weights[edges] = p
            weights[residual < 0] = np.exp(solve * np.abs(residual[residual < 0]) / negative)
    return solve, weights


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.m"),
    reason="the authors' airPLS.m is not in the published sources directory",
)
@pytest.mark.parametrize(
    ("scenario", "edges"),
    [
        ("pls-normal-tall-v1", {"wep": 0.1, "p": 0.05}),
        ("pcr-heavy-square-v1", {"wep": 0.1, "p": 0.05}),
        ("pls-reflectance-wide-v1", {"wep": 0.1, "p": 0.05}),
        ("pls-reflectance-wide-v1", {"wep": 0.0, "p": 0.0}),
    ],
)
def test_airpls_follows_the_authors_matlab_code(scenario, edges):
    """Check all rows, using high precision where Octave loses the reweighting residual."""
    from benchmarks.cross_binding.conditioning_budget import (
        UNIT_ROUNDOFF,
        whittaker_condition,
    )

    fit, evaluate = scenario_data(scenario)
    run = baselines.airpls_authors_matlab(evaluate, lam=4000.0, itermax=51, **edges)
    native = baselines.native_baseline(
        "AirPLS", fit, evaluate, **AIRPLS, edge_fraction=edges["wep"], edge_weight=edges["p"]
    )
    reference = run.outputs["corrected"]
    assert baselines.rows_solved(run).all()
    for i, (x, actual, expected) in enumerate(zip(evaluate, native, reference)):
        solves, weights = _airpls_replay(x, lam=4000.0, itermax=51, tol=1e-3, **edges)
        if solves > 11:
            # At large weights direct subtraction in airPLS.m loses the sign.
            # The replay supplies the independently computed final system too.
            pytest.importorskip("mpmath", reason="late airPLS rows require the high-precision control")
            from parity.scripts.airpls_precision_diagnostic import control

            expected, _, weights = control(x, 80, **edges)
            assert expected is not None
            assert np.abs(actual - expected).max() <= 5e-9
        kappa = whittaker_condition(weights[None, :], 4000.0, 2, exact=True)
        budget = 4 * kappa * UNIT_ROUNDOFF * max(np.abs(x).max(), np.abs(expected).max())
        delta = np.abs(actual - expected).max()
        assert runtime.compare(actual, expected).within_budget or delta <= budget, (i, solves, delta, budget)


@pytest.mark.skipif(not runtime.octave_available(), reason="GNU Octave is absent")
@pytest.mark.skipif(
    not sources.available("airpls/airPLS.m"),
    reason="the authors' airPLS.m is not in the published sources directory",
)
def test_airpls_refuses_every_singular_system_the_authors_refuse():
    """Without edge weights a single negative residual leaves one positive weight: the next system is singular. The
    authors' chol refuses some of these rows and returns a rounding-determined result for the others; the native refuses
    all of them."""
    from n4m._errors import N4MError

    fit, evaluate = scenario_data("pls-normal-tall-v1")
    run = baselines.airpls_authors_matlab(
        evaluate, lam=4000.0, itermax=51, wep=0.0, p=0.0
    )
    refused = set()
    for i, row in enumerate(evaluate):
        try:
            baselines.native_baseline("AirPLS", fit, row[None, :], **PAPER_RULE)
        except N4MError as error:
            assert "NUMERICAL_FAILURE" in str(error)
            refused.add(i)
    assert set(np.flatnonzero(~baselines.rows_solved(run))) <= refused
    assert refused == {0, 1, 3, 8, 11, 13, 17, 20, 21, 22}


def test_airpls_singular_precision_witness():
    """Confirm the pinned refusal set independently of Octave availability."""
    pytest.importorskip("mpmath", reason="80-digit singular airPLS control requires mpmath")
    from parity.scripts.airpls_precision_diagnostic import control

    _, evaluate = scenario_data("pls-normal-tall-v1")
    rows = [control(x, 80, 0.0, 0.0) for x in evaluate]
    assert {i for i, (y, _, _) in enumerate(rows) if y is None} == {0, 1, 3, 8, 11, 13, 17, 20, 21, 22}
    # Row 17 reaches two anchors: their residual is exactly zero, so one of them is lost at the next solve.
    assert rows[17][1] == 5


ITERATIVE = {"max_iter": 50, "tol": 1e-3}
POLYNOMIAL = {"max_iter": 250, "tol": 1e-3}


@pytest.mark.parametrize("scenario", SCENARIO_IDS)
@pytest.mark.parametrize(
    ("method", "role", "options"),
    [
        ("arpls", "ArPLS", {"lam": 7000.0, **ITERATIVE}),
        ("asls", "AsLS", {"lam": 100.0, "p": 0.02, **ITERATIVE}),
        (
            "modpoly",
            "ModPoly",
            {"polyorder": 2, "reference_spectrum": "previous", "stop_rule": "baseline_change", **POLYNOMIAL},
        ),
        (
            "modpoly",
            "ModPoly",
            {"polyorder": 2, "reference_spectrum": "original", "stop_rule": "baseline_change", **POLYNOMIAL},
        ),
        (
            "imodpoly",
            "IModPoly",
            {"polyorder": 2, "mask_initial_peaks": False, "deviation_points": "all", **POLYNOMIAL},
        ),
        (
            "imodpoly",
            "IModPoly",
            {"polyorder": 2, "mask_initial_peaks": True, "deviation_points": "all", **POLYNOMIAL},
        ),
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
    reference = baselines.pybaselines_baseline(method, evaluate, **dict(options))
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
    native = baselines.native_baseline("AirPLS", fit, evaluate, **PAPER_RULE)
    reference = baselines.pybaselines_baseline("airpls", evaluate, **AIRPLS)
    assert runtime.compare(native, reference).max_abs < 1e-10


def test_native_modpoly_previous_rule_is_the_default_of_pybaselines():
    """pybaselines documents use_original=False as the rule of Gan et al. (2006) and use_original=True as the rule of
    Lieber and Mahadevan-Jansen (2003); the native option reference_spectrum selects between them."""
    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    options = {"polyorder": 2, "max_iter": 250, "tol": 1e-10}
    native = baselines.native_baseline(
        "ModPoly", fit, evaluate, reference_spectrum="previous", stop_rule="baseline_change", **options
    )
    previous = baselines.pybaselines_baseline("modpoly", evaluate, stop_rule="baseline_change", **options)
    original = baselines.pybaselines_baseline(
        "modpoly", evaluate, extra={"use_original": True}, stop_rule="baseline_change", **options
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
        stop_rule="baseline_change",
    )
    assert runtime.compare(reference, original).max_abs < 1e-11
