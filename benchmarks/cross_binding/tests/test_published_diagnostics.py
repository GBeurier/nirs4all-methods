# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live stock package qualification for the diagnostic campaign fixtures."""

import os
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from benchmarks.cross_binding.published_references.diagnostics_s17b import REFERENCES
from benchmarks.cross_binding.qualify_published_diagnostics import cases, measure


@pytest.fixture(scope="module")
def campaign_cases():
    return list(cases())


@pytest.mark.parametrize("method", REFERENCES)
def test_published_diagnostic(method, campaign_cases):
    from n4m._ffi import lib

    reference = REFERENCES[method]
    rscript = shutil.which(os.getenv("RSCRIPT", "Rscript"))
    if reference.language == "R":
        if rscript is None:
            pytest.skip("Rscript is absent")
        check = subprocess.run(
            [
                rscript,
                "--vanilla",
                "-e",
                "quit(status=if (nzchar(system.file(package=commandArgs(TRUE)[1]))) 0L else 2L)",
                reference.package,
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if check.returncode == 2:
            pytest.skip(f"{reference.package} is absent")
        check.check_returncode()
    else:
        try:
            version(reference.package)
        except PackageNotFoundError:
            pytest.skip(f"{reference.package} is absent")
    results = [
        measure(*case, Path(lib._name).resolve(), rscript)
        for case in campaign_cases
        if case[0] == method
    ]
    if method == "diagnostics.hdbscan":
        # Stock hdbscan orders equal-weight MST edges with NumPy's unstable,
        # CPU-dispatched argsort; Methods keeps Prim insertion order. The tied
        # hierarchies below are documented in the discrepancy register.
        failures = {
            "pure_noise": 1.0,
            "pure_noise_single_cluster": 1.0,
            "continuum": 0.216,
            "duplicates_ties": 0.0,
        }
        assert len(results) == 8
        for row in results:
            if row["fixture"] in failures:
                assert row["status"] == "fail", row
                assert (
                    row["fields"]["membership"]["max_abs"] <= failures[row["fixture"]]
                ), row
            else:
                assert row["status"] == "pass", row
    elif method == "diagnostics.variance_components":
        assert len(results) == 3
        for row in results:
            assert row["status"] == "warning", row
            assert row["fields"]["between_variance"]["pass"] is False
            assert row["convergence"]
            assert all(
                field["pass"]
                or field["warning"].startswith("vca-one-way-reml-optimum-")
                for field in row["fields"].values()
            ), row
    else:
        assert any(row["status"] == "pass" for row in results), results
        assert all(row["status"] in {"pass", "outside-domain"} for row in results), (
            results
        )


def test_anova_balanced_secondary(campaign_cases):
    from n4m._ffi import lib

    rscript = shutil.which(os.getenv("RSCRIPT", "Rscript"))
    if rscript is None:
        pytest.skip("Rscript is absent")
    check = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            "quit(status=if (nzchar(system.file(package='VCA'))) 0L else 2L)",
        ],
        check=False,
        capture_output=True,
        timeout=30,
    )
    if check.returncode == 2:
        pytest.skip("VCA is absent")
    check.check_returncode()
    rows = [
        measure(
            *case,
            Path(lib._name).resolve(),
            rscript,
            reference_options={"anova_secondary": True},
        )
        for case in campaign_cases
        if case[0] == "diagnostics.variance_components"
    ]
    assert len(rows) == 3
    assert all(row["status"] == "pass" for row in rows), rows


@pytest.mark.parametrize(
    "method, pending",
    [
        ("diagnostics.cluster_jaccard_matrix", ["cli"]),
        ("diagnostics.spectral_population_events_qc", None),
    ],
)
def test_composed_runs_leave_the_reference_matrix(method, pending):
    from benchmarks.cross_binding import reference_model

    identity = reference_model.declaration(method)["retired_composed_references"][0]
    native = {"id": "native", "role": "native", "mode": "cli"}
    retired = {
        "id": "old",
        "role": "reference",
        "mode": "cli",
        "implementation": identity,
    }
    binding = {"id": "binding", "role": "binding", "mode": "cli"}
    binding_edge = {
        "left": "binding",
        "right": "native",
        "mode": "cli",
        "status": "pass",
    }
    scope = {
        "method": method,
        "runs": [native, retired, binding],
        "comparisons": [
            {"left": "native", "right": "old", "mode": "cli", "status": "pass"},
            binding_edge,
        ],
    }
    reference_model.qualify_scope_identities(scope)
    assert scope["runs"] == [native, binding]
    assert scope["comparisons"] == [binding_edge]
    assert scope["references"] == []
    assert scope.get("requalification_modes") == pending


def test_population_events_zero_dispersion_campaign_adapter():
    import numpy as np

    from benchmarks.cross_binding.diagnostic_live_cases import binding

    method = "diagnostics.spectral_population_events_qc"
    data = np.tile(np.arange(10.0), (6, 1))
    output = binding(method, data, None, {})
    # The final three fields are the pooled spike count, support and fraction.
    np.testing.assert_array_equal(output[0, -3:], [0, 48, 0])
    data[-1, 4] += 1
    output = binding(method, data, None, {})
    np.testing.assert_array_equal(output[0, -3:], [3, 48, 3 / 48])
