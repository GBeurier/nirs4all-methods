"""Run MB-PLS on held-out data through the public generic roles."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.cross_binding.qualify_predict import (
    digest,
    language_run,
    linked_native_library,
    timing,
)

ROUTES = ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic")


def method_id(scenario) -> str:
    return f"models.multiblock.{scenario.method}"


def block_sizes(width: int, n_blocks: int) -> list[int]:
    """Use the benchmark's contiguous block partition, with the remainder last."""
    size, remainder = divmod(width, n_blocks)
    return [size] * (n_blocks - 1) + [size + remainder]


def python_binding_run(scenario, inputs: dict, params: dict, repeats: int, *, preset="none"):
    from n4m import roles, version
    from n4m._ffi import lib

    cls = roles.method_class(method_id(scenario))
    blocks = block_sizes(inputs["x_train"].shape[1], params["n_blocks"])
    samples = []
    for _ in range(repeats + 1):
        start = perf_counter_ns()
        model = cls(n_components=scenario.components, preset=preset)
        fitted = model.fit(inputs["x_train"], inputs["y_train"], blocks=blocks)
        output = fitted.predict(inputs["x_eval"])
        samples.append((perf_counter_ns() - start) / 1e6)
        del fitted, model
    native_path = Path(lib._name)
    return output, {
        "status": "measured",
        "language": "Python",
        "library": "n4m",
        "native_version": version(),
        "native_library_sha256": digest(native_path.read_bytes()),
        "library_revision": _native_revision(native_path),
        "predict_symbol": "n4m_estimator_predict",
        "timing": timing(samples, "Python generic role fit and held-out prediction"),
    }


def _native_revision(path: Path) -> str:
    library = ctypes.CDLL(str(path.resolve()))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    return library.n4m_get_git_revision().decode()


def binding_runs(
    scenario,
    inputs: dict,
    params: dict,
    *,
    rust: dict[str, Path],
    repeats: int = 3,
    measurement_source: str = "local",
) -> dict[str, tuple[np.ndarray, dict]]:
    """Predict from the same calibration matrices and explicit block partition."""
    blocks = block_sizes(inputs["x_train"].shape[1], params["n_blocks"])
    request = {"method_id": method_id(scenario), "blocks": blocks}
    results = {"python": python_binding_run(scenario, inputs, params, repeats)}
    for route in ROUTES[1:]:
        output, metadata = language_run(
            route, scenario, inputs, repeats, rust, request_extra=request,
        )
        if route == "js_wasm":
            wasm = Path(metadata.pop("wasm_path"))
            metadata["wasm_sha256"] = digest(wasm.read_bytes())
        else:
            endpoint = Path(rust[route]) if route.startswith("rust_") else Path(metadata.pop("endpoint_path"))
            if route == "rust_dynamic":
                library = Path(os.environ["N4M_LIBRARY_PATH"])
            else:
                library = linked_native_library(endpoint)
                if library is None:
                    raise ValueError(f"{route} requires a resolved native library")
            metadata.update(
                endpoint_sha256=digest(endpoint.read_bytes()),
                native_library_sha256=digest(library.read_bytes()),
                library_revision=_native_revision(library),
            )
        metadata["predict_symbol"] = "n4m_estimator_predict"
        results[route] = output, metadata
    for route, (output, metadata) in results.items():
        if output.shape != inputs["y_eval"].shape or not np.isfinite(output).all():
            raise ValueError(f"{route} returned invalid MB-PLS held-out predictions")
        metadata["kind"] = "binding"
        metadata["build_slot"] = "wasm" if route == "js_wasm" else "dev-release"
        metadata["effective_threads"] = 1
        if measurement_source == "ci":
            metadata["timing"] = None
    return results
