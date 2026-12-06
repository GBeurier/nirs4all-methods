# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The DAG-ML procedure-chart routes of the Octave, R, Core WASM and Core Rust hosts (names only, no imports beyond the standard library)."""

from dataclasses import dataclass

RECEIPT = "dag-procedure-diagnostic-receipt.json"
PROFILE = "dag-procedure-chart-diagnostics-v1"
PAIRED_PROFILE = "dag-procedure-chart-paired-diagnostics-v1"
HOST_PROFILE = "dag-procedure-chart-host-diagnostics-v1"
ENGINE = "dag-ml-procedure-chart"
EXECUTION_API = "dag-ml.terminal-procedure-chart"
ON_PLS = "models.multiblock.on_pls"
SO_PLS = "models.multiblock.so_pls"
MULTIBLOCK_METHODS = (ON_PLS, SO_PLS)
R_MULTIBLOCK_PROFILE = "r-sdk-multiblock-observations-v1"
R_MULTIBLOCK_ENGINE = "nirs4all-r-sdk"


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
        Route("rust_linked", "core-rust-linked-dag-binding", "Rust", "Core Rust SDK (linked)", "core_rust_linked_dag_chart"),
        Route("rust_dynamic", "core-rust-dynamic-dag-binding", "Rust", "Core Rust SDK (dynamic)",
              "core_rust_dynamic_dag_chart"),
    )
}
R_MULTIBLOCK_ROUTE = Route("r", "r-sdk-multiblock-binding", "R", "Methods R binding (n4m)", "r_sdk_multiblock")
BY_BINDING = {route.binding: route for route in ROUTES.values()}
# The Methods library linkage a Core Rust route runs (`methods_binding_linkage` of the counted run, as the strict matrix reads it).
RUST_LINKAGE = {"rust_linked": "linked", "rust_dynamic": "dynamic"}


def matched_baseline(primary: dict, reference: dict) -> dict:
    """Resolve the Methods build recorded by the sealed Python run."""
    runtime = primary["run"]["runtime"]
    return {
        "binding_archive_sha256": primary["sha256"],
        "reference_archive_sha256": reference["sha256"],
        "methods_revision": runtime.get("methods_revision") or runtime["library_revision"],
        "methods_library_sha256": runtime.get("methods_library_sha256") or runtime["native_library_sha256"],
        "python_sdk_version": runtime["sdk_version"],
    }
