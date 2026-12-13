# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Plan and audit CLI host/build requirements for each campaign fixture."""

from __future__ import annotations

NATIVE_BUILDS = (
    "dev-release",
    "blas-on",
    "omp-on",
    "blas-omp",
    "cuda-on",
    "analysis-baseline",
    "analysis-mixed",
    "analysis-fanova",
    "analysis-all",
)
NATIVE_BINDINGS = ("python", "r", "octave", "rust-linked", "rust-dynamic")
WASM_BUILDS = ("emscripten", "emscripten-analysis")
MATRIX_SCHEMA = "nirs4all-methods.cli-host-matrix.v1"

# These public composed Methods routines have no direct owner role on these
# bindings. The composed DAG routes are separate measured SDK operands.
NO_DIRECT_ROLE = {
    "models.ensembles.moment_stack": {
        route: "MomentStack is a composed DAG role; this binding exposes no standalone MomentStack operation."
        for route in ("r", "octave", "rust-linked", "rust-dynamic", "js-wasm")
    },
}


def requirements(
    method: str, feature_build: str | None
) -> tuple[set[str], dict[str, str]]:
    """Return all required cells and the build or binding reason for each inapplicable cell."""
    matrix = {}
    for build in NATIVE_BUILDS:
        for host in ("cpp", *NATIVE_BINDINGS):
            cell = f"{host}/{build}"
            if feature_build and build not in {feature_build, "analysis-all"}:
                matrix[cell] = (
                    f"The optional {feature_build.removeprefix('analysis-')} feature is disabled in this build."
                )
            elif reason := NO_DIRECT_ROLE.get(method, {}).get(host):
                matrix[cell] = reason
            else:
                matrix[cell] = None
    for build in WASM_BUILDS:
        cell = f"js-wasm/{build}"
        if feature_build and build == "emscripten":
            matrix[cell] = (
                f"The optional {feature_build.removeprefix('analysis-')} feature is disabled in this WASM build."
            )
        else:
            matrix[cell] = NO_DIRECT_ROLE.get(method, {}).get("js-wasm")
    return (
        {cell for cell, reason in matrix.items() if reason is None},
        {cell: reason for cell, reason in matrix.items() if reason is not None},
    )


def observed_cells(scope: dict) -> set[str]:
    """Accept an executed portable anchor and comparisons carrying concrete build identities."""
    by_id = {run["id"]: run for run in scope["runs"] if run["mode"] == "cli"}
    measured = {
        f"cpp/{run['build']}"
        for run in by_id.values()
        if run["role"] == "native" and run.get("build")
    }
    for edge in scope["comparisons"]:
        if edge["mode"] != "cli" or edge["relation"] not in {"binding", "variant"}:
            continue
        if edge.get("validation", {}).get("rule") in {
            None,
            "measurement-only",
            "output-contract",
        }:
            continue
        run = by_id[edge["left"]]
        build = run.get("build")
        if not build:
            continue
        route = run.get("binding_route")
        if route:
            host = route.replace("_", "-")
        elif run["role"] == "variant" and run["language"] == "C++":
            host = "cpp"
        elif run["role"] == "binding":
            host = {"gnu octave": "octave"}.get(
                run["language"].casefold(), run["language"].casefold()
            )
        else:
            continue
        measured.add(f"{host}/{build}")
    return measured


def audit_fixture(scope: dict, feature_build: str | None) -> dict:
    required, inapplicable = requirements(scope["method"], feature_build)
    measured = observed_cells(scope)
    return {
        "schema": MATRIX_SCHEMA,
        "measured": sorted(required & measured),
        "missing": sorted(required - measured),
        "not_applicable": {
            cell: reason
            for cell, reason in sorted(inapplicable.items())
            if cell not in measured
        },
    }
