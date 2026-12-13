# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Coverage is independent of scientific outcomes and requires host/build identity."""

from benchmarks.cross_binding.campaign_binding_matrix import audit_fixture


def test_binding_matrix_does_not_count_missing_or_unscored_hosts():
    native = {"id": "native", "mode": "cli", "build": "dev-release", "role": "native"}
    wasm = {
        "id": "wasm",
        "mode": "cli",
        "build": "emscripten",
        "role": "variant",
        "binding_route": "js-wasm",
    }
    r = {
        "id": "r",
        "mode": "cli",
        "build": "dev-release",
        "role": "binding",
        "language": "R",
    }
    scope = {
        "method": "selection.spa",
        "runs": [native, wasm, r],
        "comparisons": [
            {
                "mode": "cli",
                "left": "wasm",
                "relation": "variant",
                "validation": {"rule": "exact", "within_budget": False},
            },
            {
                "mode": "cli",
                "left": "r",
                "relation": "binding",
                "validation": {"rule": "measurement-only"},
            },
        ],
    }
    matrix = audit_fixture(scope, None)
    assert matrix["measured"] == ["cpp/dev-release", "js-wasm/emscripten"]
    assert "r/dev-release" in matrix["missing"]
    assert not matrix["not_applicable"]


def test_optional_build_disablement_is_explicit():
    scope = {"method": "model_selection.fanova", "runs": [], "comparisons": []}
    matrix = audit_fixture(scope, "analysis-fanova")
    assert "r/dev-release" not in matrix["missing"]
    assert "feature is disabled" in matrix["not_applicable"]["r/dev-release"]
    assert "r/analysis-fanova" in matrix["missing"]
    assert "js-wasm/emscripten-analysis" in matrix["missing"]
