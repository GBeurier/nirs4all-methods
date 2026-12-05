# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The DAG-ML procedure-chart routes of the Octave, R and Core WASM hosts (names only, no imports beyond the standard library)."""

from dataclasses import dataclass

RECEIPT = "dag-procedure-diagnostic-receipt.json"
PROFILE = "dag-procedure-chart-diagnostics-v1"
ENGINE = "dag-ml-procedure-chart"
EXECUTION_API = "dag-ml.terminal-procedure-chart"


@dataclass(frozen=True)
class Route:
    """One host that runs a terminal procedure chart; ``binding`` is the matrix route its archive covers."""

    binding: str
    run_id: str
    language: str
    implementation: str
    kind: str


ROUTES = {
    route.run_id: route
    for route in (
        Route("octave", "octave-dag-binding", "Octave", "Methods Octave binding (n4m)", "octave_dag_chart"),
        Route("r", "r-dag-binding", "R", "Methods R binding (n4m)", "r_dag_chart"),
        Route("js_wasm", "core-wasm-dag-binding", "JavaScript", "Methods WASM binding (@nirs4all/methods)",
              "core_wasm_dag_chart"),
    )
}
BY_BINDING = {route.binding: route for route in ROUTES.values()}
