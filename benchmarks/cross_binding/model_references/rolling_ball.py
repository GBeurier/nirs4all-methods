# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Whole-spectrum comparison with the published fixed-width rolling ball."""

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, py_version
from benchmarks.cross_binding.published_references.baselines import (
    native_baseline,
    pybaselines_baseline,
)
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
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
        "preprocessing.baselines.rolling_ball",
        "python-pybaselines-baseline-rolling-ball",
        "primary",
        "pybaselines.Baseline.rolling_ball (linear extrapolation)",
        f"{scenario}-m{half_window}-s{smoothing}-{'extrapolated' if compatibility else 'default'}",
        reference,
        lambda: {"corrected": native_baseline("RollingBall", x, query, **options)},
        {"corrected": "corrected"},
        options,
        "Match the explicit morphological and smoothing half-windows. "
        "The package default pad_edges extrapolates the smoothed envelope; "
        "the adapter subtracts the published baseline from the input.",
        domain_note=(
            "The native default truncates the smoothing window at both edges."
            if smoothing and not compatibility
            else ""
        ),
    )


def cases():
    for scenario in SCENARIO_IDS:
        x, query = scenario_data(scenario)
        for half_window, smoothing in ((3, 3), (3, 0), (1, 1), (5, 9)):
            yield rolling_ball_case(scenario, x, query, half_window, smoothing, True)
        yield rolling_ball_case(scenario, x, query, 3, 3, False)
    x = np.array([[1.0, 2.0, 5.0, 8.0, 6.0]])
    yield rolling_ball_case("short", x, x, 1, 9, True)
