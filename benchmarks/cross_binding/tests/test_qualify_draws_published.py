# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Draw-injection exemplars: published references replayed through the `draws` input.

The live tests run every harness cell of one method with the reference's recorded
draws injected into the native call. A test skips only when its reference package
(nirs4all, R vegan, R pls, scikit-learn) or the native library is absent.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import draws_published_campaign as campaign
from benchmarks.cross_binding import qualify_draws_published as q
from benchmarks.cross_binding.report_anchored_campaign import project_scope

LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", q.REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)


@pytest.fixture()
def native() -> None:
    if not LIBRARY.exists():
        pytest.skip(f"native library {LIBRARY} not built")
    os.environ["N4M_LIB_PATH"] = str(LIBRARY.resolve())
    sys.path.insert(0, str(q.REPO / "bindings" / "python" / "src"))


def test_within_strata_permutations_become_per_stratum_records():
    groups = np.array([1, 0, 1, 0, 0])
    # 1-based rows: stratum 0 = rows {1, 3, 4}, stratum 1 = rows {0, 2} (0-based).
    permutations = np.array([[3, 5, 1, 2, 4]])
    records = q.permanova_records(permutations, groups, "stratified")
    # stratum 0 members [1, 3, 4] take rows [4, 1, 3] -> positions [2, 0, 1];
    # stratum 1 members [0, 2] take rows [2, 0] -> positions [1, 0].
    assert [r.tolist() for r in records] == [[2.0, 0.0, 1.0], [1.0, 0.0]]
    free = q.permanova_records(permutations, groups, "unrestricted")
    assert [r.tolist() for r in free] == [[2.0, 4.0, 0.0, 1.0, 3.0]]


def _cell(reference_id, status, native_value, reference_value, reference_ms):
    return {
        "id": reference_id,
        "method": "models.ensembles.bagging_pls",
        "reference_id": reference_id,
        "reference_versions": {"scikit-learn": "1.9.1", "pls": "2.8.5"},
        "status": status,
        "uses_draws": True,
        "data": {"seed": 7, "shape": [30, 12]},
        "parameters": {"n_components": 2, "n_estimators": 10},
        "timing": {
            "repeats": 3,
            "native_ms": [1.0, 2.0, 3.0],
            "reference_ms": reference_ms,
        },
        "outputs": {
            "reference": {"predictions": reference_value},
            "native": {"predictions": native_value},
        },
    }


def test_campaign_scope_anchors_on_the_primary_and_measures_the_secondary():
    native = [1.0, 2.0]
    artifact = {
        "source_revision": "0" * 40,
        "native_version": "1.7.0+abi.2.29.0",
        "host": {"os": "test"},
        "tolerance": {"atol": 1e-12, "rtol": 1e-10},
        "time_repeats": 3,
        "cells": [
            _cell(
                "python-scikit-learn-baggingregressor",
                "pass",
                native,
                [1.0 + 1e-15, 2.0],
                [40.0, 50.0, 60.0],
            ),
            _cell(
                "r-r-pls-simpls-fit-on-matched-bootstrap-draws",
                "pass",
                native,
                [1.0, 2.0],
                [7.0, 8.0, 9.0],
            ),
        ],
    }
    [(key, cells)] = campaign.scopes(artifact).items()
    case = campaign.case(key, cells, artifact)
    clocks = {run["id"]: run["elapsed_ms"] for run in case["runs"]["cli"]}
    assert clocks == {
        "cli-cpp-dev-release": 2.0,
        "cli-reference": 50.0,
        "cli-secondary-r-r-pls-simpls-fit-on-matched-bootstrap-draws": 8.0,
    }
    scope = project_scope(json.loads(json.dumps(case)), validate_outputs=True)
    rows = {row["relation"]: row for row in scope["comparisons"]}
    assert rows["primary"]["status"] == "pass"
    assert rows["secondary"]["status"] == "pass"


def _run(method: str) -> list[dict]:
    cells = [q.run_case(case) for case in q.all_cases() if case.method == method]
    if all(cell["status"] == "skipped" for cell in cells):
        pytest.skip(cells[0]["reason"])
    return cells


def test_gaussian_noise_replays_nirs4all(native):
    for cell in _run("augmentation.noise.gaussian_noise"):
        assert cell["status"] in ("pass", "skipped"), cell.get(
            "error", cell.get("checks")
        )
        if cell["status"] == "pass":
            assert cell["n_draw_records"] == 1


def test_permanova_replays_vegan_adonis2(native):
    for cell in _run("diagnostics.permanova"):
        assert cell["status"] in ("pass", "skipped"), cell.get(
            "error", cell.get("checks")
        )


@pytest.mark.parametrize("method", ["bagging_pls", "random_subspace_pls"])
def test_pls_ensemble_replays_sklearn(native, method):
    for cell in _run(f"models.ensembles.{method}"):
        assert cell["status"] in ("pass", "skipped"), cell.get(
            "error", cell.get("checks")
        )
        if cell["status"] == "pass":
            assert cell["n_draw_records"] == cell["parameters"]["n_estimators"]


def test_multiresponse_bagging_replays_r_simpls(native):
    from n4m.roles._base import method_class

    x, y = q.band_data(21, 30, 12)
    y = np.column_stack((y, x[:, 4] - x[:, 8]))
    x_test, _ = q.band_data(22, 9, 12)
    params = {"n_components": 3, "n_estimators": 10}
    try:
        # Draw generation is independent of the number of responses.
        records = q.run_bagging_sklearn(x, y[:, 0], x_test, params, 41)["records"]
        reference = q.run_bagging_r_simpls(x, y, x_test, params, records)
    except q.SkipCell as exc:
        pytest.skip(str(exc))
    fit = method_class("models.ensembles.bagging_pls")(**params).fit(
        x, y, draws=records
    )
    check = q.numeric_check(reference["result"]["predictions"], fit.predict(x_test))
    print(json.dumps({"method": "bagging_pls", "responses": 2, "checks": check}))
    assert check["within_tolerance"], check
