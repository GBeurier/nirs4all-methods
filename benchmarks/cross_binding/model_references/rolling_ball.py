# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Whole-spectrum comparisons with the published fixed-width rolling balls."""

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, py_version, run_r
from benchmarks.cross_binding.published_references.baselines import (
    native_baseline,
    pybaselines_baseline,
)
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
)

METHOD = "preprocessing.baselines.rolling_ball"
R_REFERENCE = "baseline::baseline.rollingBall"
R_REFERENCE_ID = "r-baseline-rolling-ball"


def baseline_rolling_ball(x, *, half_window, smooth_half_window, axis=1):
    """Call the installed R package and return corrected spectra and versions."""
    values = np.asarray(x)
    if axis != 1:
        raise ValueError("baseline::baseline.rollingBall works along rows")
    result = run_r(
        "rolling_ball.R",
        {"X": values},
        {"half_window": half_window, "smooth_half_window": smooth_half_window},
    )
    return result["outputs"]["corrected"], result["versions"]


def liland_case(scenario, x, query, half_window, smoothing):
    params = {"half_window": half_window, "smooth_half_window": smoothing}
    options = {**params, "profile": "liland_2010"}

    def reference():
        corrected, versions = baseline_rolling_ball(query, **params)
        return {"outputs": {"corrected": corrected}, "versions": versions}

    return Case(
        METHOD,
        R_REFERENCE_ID,
        "primary",
        R_REFERENCE,
        f"{scenario}-m{half_window}-s{smoothing}",
        reference,
        lambda: {"corrected": native_baseline("RollingBall", x, query, **options)},
        {"corrected": "corrected"},
        options,
        "Map the native half-windows to wm and ws and use the Liland recurrence.",
    )


def rolling_ball_case(scenario, x, query, half_window, smoothing, compatibility):
    params = {"half_window": half_window, "smooth_half_window": smoothing}
    options = {**params, "edge_mode": "linear_extrapolate"} if compatibility else params

    def reference():
        version = py_version("pybaselines")
        return {
            "outputs": {
                "corrected": pybaselines_baseline("rolling_ball", query, **params)
            },
            "versions": {"pybaselines": version},
        }

    return Case(
        METHOD,
        "python-pybaselines-baseline-rolling-ball",
        "secondary" if compatibility else "variant",
        "pybaselines.Baseline.rolling_ball (linear extrapolation)",
        f"{scenario}-m{half_window}-s{smoothing}-{'extrapolated' if compatibility else 'default'}",
        reference,
        lambda: {"corrected": native_baseline("RollingBall", x, query, **options)},
        {"corrected": "corrected"},
        options,
        "Match the explicit morphological and smoothing half-windows. "
        "The package default pad_edges extrapolates the smoothed envelope; "
        "the adapter subtracts the published baseline from the input.",
    )


def cases():
    for scenario in SCENARIO_IDS:
        x, query = scenario_data(scenario)
        for half_window, smoothing in ((3, 2), (4, 2), (5, 3), (3, 3)):
            yield liland_case(scenario, x, query, half_window, smoothing)
        for half_window, smoothing in ((3, 3), (3, 0), (1, 1), (5, 9)):
            yield rolling_ball_case(scenario, x, query, half_window, smoothing, True)
        yield rolling_ball_case(scenario, x, query, 3, 3, False)
    x = np.array([[1.0, 2.0, 5.0, 8.0, 6.0]])
    yield rolling_ball_case("short", x, x, 1, 9, True)
