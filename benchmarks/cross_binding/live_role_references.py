"""Measure standalone C ABI roles against freshly evaluated scientific references."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.project_standalone_originals import load
from benchmarks.cross_binding.run_standalone_originals import (
    Store,
    mat,
    matrix_of,
    run_role_request,
    sha256,
)

ARTIFACT = "live-role-references-v1.json"
ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "parity/environments/spectral-live-python.lock"
# Case name, catalogue method, operation, external library, absolute and relative tolerances.
# Use the same error bounds as the owner comparisons in parity/ and bindings/python/tests/.
CASES = (
    ("voigt_peak", "preprocessing.signal_conversion.component_mixture", "transform", "scipy", 1e-12, 1e-11),
    ("dirichlet", "utilities.concentration_sampler", "run", "numpy", 1e-12, 1e-11),
    ("uniform_target", "utilities.target_sampler", "run", "scipy", 1e-12, 1e-11),
    ("detector_default", "augmentation.noise.detector_noise", "augment", "numpy", 1e-12, 1e-11),
    ("atr_unpolarized", "preprocessing.signal_conversion.to_atr", "transform", "tmm", 0.0, 1e-8),
    ("rmse", "diagnostics.paired_bootstrap", "run", "scipy", 1e-12, 0.0),
    ("defaults", "utilities.transfer_choice", "run", "PyWavelets", 1e-9, 0.0),
)


def sources() -> dict:
    paths = [Path(__file__).resolve(), LOCK]
    paths.extend(ROOT / f"parity/{name}_reference.py" for name in ("synthesis", "paired_bootstrap", "transfer_choice"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def chains(result):
    steps, offsets = (np.ravel(result[key]).tolist() for key in ("chain_steps", "chain_offsets"))
    return [tuple(steps[a:b]) for a, b in pairwise(offsets)]


def measure(runner, case, method, operation):
    # The release verifier can replay the archived arrays without the collector's optional dependencies.
    from parity import paired_bootstrap_reference as bootstrap
    from parity import synthesis_reference as synthesis
    from parity import transfer_choice_reference as transfer

    def execute(params, inputs):
        request = {"id": case, "method_id": method, "params": params, "inputs": inputs, "op": "procedure"}
        if operation == "transform":
            request.update(op="fit", eval=inputs, roles=["transform"])
            return matrix_of(run_role_request(runner, request)["transform"])
        result = run_role_request(runner, request)["result"]
        return {key: matrix_of(entry["value"]) if entry["kind"] == "double_matrix" else entry["value"]
                for key, entry in result.items()}

    if method == "diagnostics.paired_bootstrap":
        seed, _, params = bootstrap.CASES[case]
        x, y, groups = bootstrap.two_models(seed)
        expected = bootstrap.reference(x, y, groups, params)
        inputs = {"X": mat(x), "Y": mat(y)}
        result = execute(params, inputs)

        def statistics(values):
            return np.concatenate([np.ravel(values[key]) for key in ("difference", "interval", "standard_error")])

        return inputs, params, statistics(result), statistics(expected)
    if method == "utilities.transfer_choice":
        expected = transfer.stored(case)
        params = expected["params"]
        inputs = {"X": mat(expected["source"]), "X_target": mat(expected["target"])}
        result = execute(params, inputs)
        # Allow roundoff ties among orthogonal wavelets while preserving the winning chain.
        found, wanted = chains(result), chains(expected)
        if found[0] != wanted[0] or sorted(found) != sorted(wanted) or np.any(np.diff(np.ravel(result["scores"])) > 0):
            raise ValueError("Standalone transfer candidate ranking differs")
        scores = dict(zip(wanted, expected["scores"], strict=True))
        return inputs, params, np.ravel(result["scores"]), [scores[key] for key in found]

    method_id, params, x, axis = synthesis.cases()[case]
    if method_id != method:
        raise ValueError(f"Unexpected reference method for {case}")
    inputs = {"X": mat(x)}
    if axis is not None:
        inputs["axis"] = axis.tolist()
    expected = synthesis.reference(method, params, x, axis)
    result = execute(params, inputs)
    if operation != "transform":
        result = result["X" if operation == "augment" else synthesis.output(method, params)]
    return inputs, params, result, expected


def comparison(native, reference, library, atol, rtol):
    if native.shape != reference.shape or not native.size:
        raise ValueError("Different or empty reference shapes")
    if not np.isfinite(native).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite reference comparison")
    error = np.abs(native - reference)
    allowed = atol + rtol * np.abs(reference)
    if np.any(error > allowed):
        raise ValueError(f"{library} comparison failed, maximum absolute error {error.max()}")
    return {"left": "native_c_abi", "right": library, "metric": "max_abs", "value": float(error.max()),
            "atol": atol, "rtol": rtol, "tolerance": float(allowed.max()), "status": "pass"}


def collect(out: Path, runner: dict) -> dict:
    store = Store(out)
    digest = sha256(Path(runner["library"]))
    cells = []
    for case, method, op, lib, atol, rtol in CASES:
        inputs, params, actual, expected = measure(runner, case, method, op)
        edge = comparison(np.asarray(actual), np.asarray(expected), lib, atol, rtol)
        matrices = {k: store.array(matrix_of(v) if isinstance(v, dict) else v) for k, v in inputs.items()}
        cells.append({
            "method": method, "operation": op, "source_kind": "independent_reference",
            "canonical_reference": lib, "status": "pass", "comparisons": [edge],
            "scenario": {"id": f"live_role/{case}", "inputs": matrices, "parameters": params},
            "operands": {
                "native_c_abi": {"language": "C++", "kind": "standalone_c_abi", "status": "measured",
                                 "library_revision": runner["revision"], "library_sha256": digest,
                                 "output": store.array(actual)},
                lib: {"language": "Python", "library": lib, "kind": "independent_reference",
                      "status": "measured", "version": version(lib), "output": store.array(expected)},
            },
        })
    return {"schema_version": 1, "release_sha": runner["revision"], "source_dirty": False,
            "source_sha256": sources(), "cells": cells}


def verify(directory: Path, revision: str, portable_sha: str | None, _probe: str | None) -> tuple[dict, list[str]]:
    """Recalculate all comparisons from the archived numerical operands."""
    try:
        raw = (directory / ARTIFACT).read_bytes()
        data = json.loads(raw)
        if (data["schema_version"] != 1 or data["release_sha"] != revision or data["source_dirty"] is not False
                or data["source_sha256"] != sources() or not portable_sha):
            raise ValueError("Live role reference source or revision mismatch")
        pins = dict(line.split("==") for line in LOCK.read_text().splitlines() if line.strip())
        admitted = []
        for (case, method, op, lib, atol, rtol), cell in zip(CASES, data["cells"], strict=True):
            native = cell["operands"]["native_c_abi"]
            reference = cell["operands"][lib]
            scenario = cell["scenario"]
            if (cell["method"] != method or cell["operation"] != op or scenario["id"] != f"live_role/{case}"
                    or cell["canonical_reference"] != lib or cell["status"] != "pass"
                    or native["library_sha256"] != portable_sha or native["library_revision"] != revision
                    or reference["library"] != lib or reference["version"] != pins[lib.lower()]):
                raise ValueError(f"Unexpected live role identity for {case}")
            for matrix in scenario["inputs"].values():
                load(directory, matrix)
            edge = comparison(load(directory, native["output"]), load(directory, reference["output"]), lib, atol, rtol)
            if cell["comparisons"] != [edge]:
                raise ValueError(f"Inconsistent live role measurement for {case}")
            admitted.append(scenario["id"])
        return {"sha256": hashlib.sha256(raw).hexdigest(), "direct_reference_scenario_ids": admitted,
                "status": "checked"}, []
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        return {}, [str(error)]


if __name__ == "__main__":
    executable = os.environ["N4M_STANDALONE_RUNNER"]
    revision = os.environ["GITHUB_SHA"]
    if (subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != revision
            or subprocess.call(["git", "diff", "--quiet", "HEAD", "--", *sources()])):
        raise SystemExit("Live reference sources differ from the requested revision")
    identity = json.loads(subprocess.check_output([executable, "--identity"]))["identity"]
    runtime = {"executable": executable, "revision": revision, "library": Path(os.environ["N4M_LIB_PATH"]).resolve(),
               "version": identity["version"]}
    directory = Path(os.environ["N4M_EVIDENCE_DIR"])
    receipt = collect(directory, runtime)
    (directory / ARTIFACT).write_text(json.dumps(receipt, allow_nan=False, sort_keys=True) + "\n")
