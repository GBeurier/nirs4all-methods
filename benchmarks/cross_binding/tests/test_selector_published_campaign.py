# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The stochastic selectors' published-reference evidence as anchored-campaign scopes."""

import json

from benchmarks.cross_binding import selector_published_campaign as lane
from benchmarks.cross_binding.report_anchored_campaign import project_scope

NATIVE = {"n_components": 3, "n_intervals": 6}
TIMING = {
    "repeats": 3,
    "native_ms": [0.4, 0.5, 0.6],
    "reference_ms": [30.0, 35.0, 40.0],
}


def artifact():
    cell = {
        "method": "selection.bipls",
        "data": {"seed": 400, "shape": [30, 20]},
        "parameters": NATIVE,
        "timing": TIMING,
    }
    stability = [0.5, 1.25, 3.0]
    return {
        "source_revision": "0" * 40,
        "native_version": "1.7.0+abi.2.29.0",
        "host": {"os": "test"},
        "tolerance": {"atol": 1e-12, "rtol": 1e-10},
        "time_repeats": 3,
        "cells": [
            {
                **cell,
                "id": "primary",
                "reference": "iToolbox bipls.m",
                "status": "pass",
                "uses_draws": True,
                "outputs": {
                    "reference": {"selected": [1, 4], "rmsecv_by_step": stability},
                    "native": {
                        "selected": [1, 4],
                        "rmsecv_by_step": [v + 1e-15 for v in stability],
                    },
                },
            },
            {
                **cell,
                "id": "secondary",
                "reference": "mdatools::ipls(backward) (secondary)",
                "status": "measured",
                "uses_draws": False,
                "reference_versions": {"mdatools": "0.15.0"},
                "timing": {**TIMING, "reference_ms": [9.0, 10.0, 11.0]},
                "outputs": {"reference": {"selected": [1, 2, 4]}},
            },
        ],
    }


def test_scope_carries_primary_parity_secondary_measurement_and_clocks():
    data = artifact()
    [(key, cells)] = lane.scopes(data).items()
    case = lane.case(key, cells, data)
    assert case["runs"]["sdk"] == []
    clocks = {run["id"]: run["elapsed_ms"] for run in case["runs"]["cli"]}
    assert clocks == {
        "cli-cpp-dev-release": 0.5,
        "cli-reference": 35.0,
        "cli-secondary-r-mdatools-bipls": 10.0,
    }
    scope = project_scope(json.loads(json.dumps(case)), validate_outputs=True)
    rows = {(row["relation"], row["metric"]): row for row in scope["comparisons"]}
    assert rows["primary", "Selected column differences"]["status"] == "pass"
    assert rows["primary", "rmsecv_by_step absolute error"]["status"] == "pass"
    secondary = rows["secondary", "Selected column differences"]
    assert (secondary["status"], secondary["consistency"]) == ("fail", "unchecked")
    assert all(
        row["timing_paired"]
        for row in scope["comparisons"]
        if row["relation"] != "reference-pair"
    )
    roles = {ref["id"]: ref["role"] for ref in scope["references"]}
    assert roles == {
        "matlab-itoolbox-bipls": "primary",
        "r-mdatools-bipls": "secondary",
    }


def test_cells_without_timings_are_refused():
    data = artifact()
    data["cells"][0].pop("timing")
    try:
        lane.scopes(data)
    except ValueError as error:
        assert "--time-repeats" in str(error)
    else:
        raise AssertionError("an untimed artifact must be refused")
