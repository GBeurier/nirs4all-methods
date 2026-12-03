"""Compare the grouped C ABI SHAP session against a live SHAP ExactExplainer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from struct import unpack

import numpy as np

from benchmarks.cross_binding.qualify_binding_roles import (
    artifact,
    capture,
    linked_library,
    run_route,
    verify_artifact,
)
from benchmarks.cross_binding.qualify_dedicated_bindings import EXACT_REPLAYS, exact_rows
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.replay_evidence import read_output

ARTIFACT = "shap-reference-evidence-v1.json"
METHOD = "diagnostics.explain.model_agnostic"
PROFILE = "live_grouped_exact_explainer_v1"
SYMBOLS = (
    "n4m_explain_session_create_v1 + n4m_explain_session_next_batch_v1 + "
    "n4m_explain_session_submit_v1 + n4m_explain_session_result_v1"
)
REFERENCE = "shap.ExactExplainer"
_, _, WITNESS, PREFIX, REVISION_PREFIX, CASE_COUNT = EXACT_REPLAYS[METHOD]
LOCK = REPO / "parity/environments/shap-references.lock"
CASES = ("exact", "permutation", "kernel")
ATTR_END, PREDICTION_END = 8, 16

# Same deterministic inputs as the standalone C ABI witness.
X = np.array([[2.0, 3.0, 4.0], [-1.0, 2.0, -3.0]])
BACKGROUND = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
GROUPS = np.array([0, 0, 1])


def source_digests() -> dict:
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes())
        for path in (Path(__file__).resolve(), WITNESS, LOCK)
    }


def reference_version() -> str:
    return next(line.split("==")[1] for line in LOCK.read_text().splitlines()
                if line.startswith("shap=="))


def predictor(rows: np.ndarray) -> np.ndarray:
    a, b, c = np.moveaxis(rows, -1, 0)
    return np.stack((a * c + 2 * b + 7, 3 * c - 2 * a), axis=-1)


def independent_output() -> dict:
    import shap

    if shap.__version__ != reference_version():
        raise ValueError(f"Expected SHAP {reference_version()}, loaded {shap.__version__}")

    def explain(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def game(indicators: np.ndarray) -> np.ndarray:
            active = indicators[:, GROUPS][:, None, :].astype(bool)
            rows = np.where(active, row[None, None, :], BACKGROUND[None, :, :])
            return predictor(rows).mean(axis=1)

        # Each indicator is a coalition player. The game itself averages the
        # predictor over background rows for the absent feature groups.
        masker = shap.maskers.Independent(np.zeros((1, 2)), max_samples=1)
        result = shap.ExactExplainer(game, masker)(np.ones((1, 2)))
        return result.values[0], result.base_values[0]

    phi, expected = map(np.asarray, zip(*(explain(row) for row in X), strict=True))
    output = np.r_[phi.ravel(), expected.ravel(), predictor(X).ravel()]
    return {"version": shap.__version__, "output": output.tolist()}


def load_runs(native_log: str, reference_log: str, revision: str) -> tuple[dict, np.ndarray]:
    if f"{REVISION_PREFIX}{revision}" not in native_log.splitlines():
        raise ValueError("SHAP native probe loaded a different revision")
    native = {
        row[0]: np.array([unpack(">d", bytes.fromhex(value))[0] for value in row[1:]])
        for row in exact_rows(native_log, PREFIX, CASE_COUNT)
    }
    reference = json.loads(reference_log)
    if reference["version"] != reference_version() or set(native) != set(CASES):
        raise ValueError("Unexpected SHAP reference version or native case inventory")
    expected = np.asarray(reference["output"], dtype=np.float64)
    if expected.shape != (PREDICTION_END,) or not np.isfinite(expected).all():
        raise ValueError("Invalid live SHAP reference result shape or values")
    for case, values in native.items():
        size = PREDICTION_END + (ATTR_END if case == "permutation" else 0)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid native {case} SHAP result shape or values")
    return native, expected


def comparisons(case: str, actual: np.ndarray, expected: np.ndarray) -> list[dict]:
    delta = np.abs(actual[:PREDICTION_END] - expected)
    # Keep the published catalog attribution and expectation tolerances.
    if case == "kernel":
        threshold = 1e-8
    elif case == "permutation":
        threshold = (5 * actual[PREDICTION_END:] + 1e-9)
    else:
        threshold = 1e-10
    attribution = delta[:ATTR_END]
    max_limit = float(np.max(threshold))
    results = [
        ("maximum absolute attribution difference", float(attribution.max()), max_limit,
         bool(np.all(attribution <= threshold))),
        ("maximum absolute expectation and prediction difference",
         float(delta[ATTR_END:].max()), 1e-10, bool(np.all(delta[ATTR_END:] <= 1e-10))),
    ]
    if case == "permutation":
        # For two players every antithetic pair enumerates both orders.
        maximum_error = float(np.abs(actual[PREDICTION_END:]).max())
        results.append(("maximum antithetic standard error", maximum_error, 0.0,
                        maximum_error == 0.0))
    return [
        {"left": "native_c_abi", "right": "shap", "metric": metric, "value": value,
         "tolerance": tolerance, "status": "pass" if passed else "divergence"}
        for metric, value, tolerance, passed in results
    ]


def cell(case: str, inputs: dict, native: dict, reference: dict, edges: list[dict]) -> dict:
    return {
        "method": METHOD,
        "operation": "explain",
        "profile_id": PROFILE,
        "source_kind": "independent_reference",
        "canonical_reference": "shap",
        "scenario": {
            "id": f"{PROFILE}/{case}",
            "inputs": inputs,
            "parameters": {
                "method": f"{case}_shap", "baseline": "background",
                "feature_group": GROUPS.tolist(), "n_outputs": 2, "max_batch_rows": 3,
                "n_permutations": 4, "n_coalitions": 0, "seed": 19,
            },
        },
        "status": "pass" if all(edge["status"] == "pass" for edge in edges) else "divergence",
        "operands": {"native_c_abi": native, "shap": reference},
        "comparisons": edges,
    }


def cell_receipts(
    inputs: dict, native: dict, reference: dict, revision: str, sha: str,
) -> tuple[dict, dict, dict]:
    return (
        inputs,
        {"language": "C++", "kind": "standalone_c_abi", "symbol": SYMBOLS, "status": "measured",
         "library_revision": revision, "library_sha256": sha, "output": native},
        {"language": "Python", "kind": "external", "library": "shap", "symbol": REFERENCE,
         "status": "measured", "versions": {"reference_library": reference_version()},
         "output": reference},
    )


def verify(
    directory: Path, revision: str, portable_sha: str | None, _spectral_probe_sha: str | None,
) -> tuple[dict, list[str]]:
    try:
        raw = (directory / ARTIFACT).read_bytes()
        receipt = json.loads(raw)
        if (receipt["schema_version"] != 1 or receipt["release_sha"] != revision
                or receipt["source_dirty"] is not False
                or receipt["source_sha256"] != source_digests()
                or not portable_sha
                or receipt["native_dependency"]["sha256"] != portable_sha):
            raise ValueError("SHAP source, runtime digest or release revision differs")
        for key in ("native_binary", "native_dependency"):
            verify_artifact(directory, receipt[key])
        logs = []
        for key in ("native_run", "reference_run"):
            run = receipt[key]
            if run["exit"] != 0:
                raise ValueError(f"Required SHAP process failed: {key}")
            verify_artifact(directory, run["stderr"])
            logs.append(verify_artifact(directory, run["log"]).read_text(encoding="utf-8"))
        native, expected = load_runs(*logs, revision)
        admitted = []
        for case, recorded in zip(CASES, receipt["cells"], strict=True):
            actual = native[case]
            recorded_inputs = recorded["scenario"]["inputs"]
            stored_native = recorded["operands"]["native_c_abi"]["output"]
            stored_reference = recorded["operands"]["shap"]["output"]
            inputs, n4m, shap = cell_receipts(
                recorded_inputs, stored_native, stored_reference, revision, portable_sha,
            )
            recovered = cell(case, inputs, n4m, shap, comparisons(case, actual, expected))
            if recorded != recovered or recovered["status"] != "pass":
                raise ValueError(f"Inconsistent or failing SHAP comparison for {case}")
            for ref, values in (
                (inputs["X"], X), (inputs["background"], BACKGROUND),
                (stored_native, actual), (stored_reference, expected),
            ):
                if not np.array_equal(read_output(directory, ref), values):
                    raise ValueError("SHAP saved arrays differ from the evidence sources")
            admitted.append(recovered["scenario"]["id"])
        return {
            "sha256": digest(raw), "direct_reference_scenario_ids": admitted, "status": "checked",
        }, []
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        return {}, [str(error)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--reference-python", type=Path, required=True)
    args = parser.parse_args()
    out, library = args.out.resolve(), args.library.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / ARTIFACT).exists():
        raise FileExistsError(out / ARTIFACT)
    if capture(["git", "rev-parse", "HEAD"]) != args.revision or capture(["git", "status", "--porcelain"]):
        parser.error("Use a clean source checkout at the declared release revision")
    sha = digest(library.read_bytes())
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(library.parent) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    binary = out / "shap-reference-native"
    command = [
        env.get("CXX", "c++"), "-std=c++17", "-I", str(REPO / "cpp/include"),
        "-I", str(library.parents[2] / "generated"), str(WITNESS), str(library),
        "-o", str(binary),
    ]
    capture(command, env)
    dependency = linked_library(out, binary, env)
    if dependency["sha256"] != sha:
        raise ValueError("C++ witness linked a different Methods binary")
    native_run, native_log = run_route(out, "shap-cpp-live", [str(binary)], env)
    reference_run, reference_log = run_route(
        out, "shap-python-live", [str(args.reference_python.absolute()), "-c",
        "import json; from benchmarks.cross_binding.shap_reference_evidence "
        "import independent_output; print(json.dumps(independent_output()))"], env,
    )
    if native_run["exit"] or reference_run["exit"]:
        raise RuntimeError("SHAP process failed; inspect the retained process logs")
    native, expected = load_runs(native_log, reference_log, args.revision)
    inputs = {"X": store_array(out, X), "background": store_array(out, BACKGROUND)}
    reference = store_array(out, expected)
    rows = [
        cell(case, *cell_receipts(inputs, store_array(out, native[case]), reference,
                                 args.revision, sha),
             comparisons(case, native[case], expected))
        for case in CASES
    ]
    receipt = {
        "schema_version": 1, "release_sha": args.revision, "source_dirty": False,
        "source_sha256": source_digests(), "native_run": native_run,
        "reference_run": reference_run, "compile_command": command,
        "native_binary": artifact(out, binary), "native_dependency": dependency, "cells": rows,
    }
    (out / ARTIFACT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return int(any(row["status"] != "pass" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
