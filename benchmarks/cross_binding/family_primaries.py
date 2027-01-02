"""Refit live family witnesses in the standalone portable C ABI process."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

# One direct comparison per method, in addition to the complete owning suite.
# The terminal field specifies the external observable, including its coordinates.
PRIMARY = {
    "models.genomic.gblup": ("rrBLUP", "predict"),
    "models.genomic.rkhs": ("rrBLUP", "predict"),
    "selection.genomic.marker_qc": ("gaston", "selected_indices"),
    "selection.genomic.ld_prune": ("gaston", "selected_indices"),
    "aom_pop.aom_pls_da": ("NumPy, R pls and scikit-learn", "decision_function"),
    "aom_pop.aom_ridge_classifier": ("NumPy and scikit-learn", "decision_function"),
    "diagnostics.classification_metrics": ("sklearn.metrics.roc_auc_score", "roc_auc"),
    "models.classification.pls_da": ("ropls", "decision_function"),
    "models.classification.opls_da": ("ropls", "decision_function"),
    "models.ensembles.bagging_pls": ("sklearn", "predict"),
    "models.ensembles.random_subspace_pls": ("sklearn", "predict"),
    "models.ensembles.componentwise_boosting": ("mboost", "predict"),
    "models.local.local_ridge": ("NumPy local Gram solve", "predictions"),
    "models.pls.dynamic_pls": ("trendfitter", "predictions"),
    "models.pls.kernel_rosipal_trejo": ("rchemo", "predict"),
    "models.pls.kopls": ("ml-pls", "predict"),
    "models.pls.pls_canonical": ("sklearn.cross_decomposition.PLSCanonical", "predict"),
    "models.pls.pls_svd": ("sklearn.cross_decomposition.PLSSVD", "transform"),
    "models.specialized.exponential_pls": ("ikpls", "predict"),
    "models.specialized.koopman_pls": ("scikit-learn and PyDMD", "predict"),
    "models.sparse.sparse_pls_da": ("spls", "predict_labels"),
    "models.transfer.di_pls": ("diPLSlib", "predict"),
    "preprocessing.scatter.vsn": ("Rabatel MATLAB via Octave", "transform"),
    "selection.enpls_fs": ("enpls", "selected_indices"),
    "selection.swpa_pls": ("plsVarSel", "selected_indices"),
    "selection.spa": ("authors' spa.m", "selected_indices"),
    "selection.wvc_threshold": ("plsVarSel", "selected_indices"),
    "utilities.finite_column_quantiles": ("NumPy type-7 quantile", "quantiles"),
}


def reference_language(source):
    if source in {"rrBLUP", "gaston", "ropls", "mboost", "rchemo", "spls", "enpls", "plsVarSel"}:
        return "R"
    if source in {"Rabatel MATLAB via Octave", "authors' spa.m"}:
        return "Octave"
    return "JavaScript" if source == "ml-pls" else "Python"


def pytest_configure(config):
    from n4m._ffi import lib

    from benchmarks.cross_binding import standalone_originals_capture as capture

    config.add_cleanup(capture.install(lib, set(PRIMARY)))


def pytest_runtest_setup(item):
    from benchmarks.cross_binding import standalone_originals_capture as capture

    capture.ESTIMATORS.clear()
    capture.EVENTS.clear()


def record(method, reference, request=None):
    """Record the actual external answer and resolved inputs before teardown."""
    from benchmarks.cross_binding import standalone_originals_capture as capture
    from benchmarks.cross_binding.run_standalone_originals import capture_requests

    _, role = PRIMARY[method]
    path = Path(os.environ["N4M_FAMILY_INPUTS"]) / f"{method}.json"
    if path.exists():
        return
    if request is None:
        if role == "selected_indices":
            (fit,) = (
                fit for fit in capture.ESTIMATORS.values() if fit["method_id"] == method
            )
            request = {**fit, "roles": [role]}
        else:
            event = next(
                e
                for e in reversed(capture.EVENTS)
                if e["method_id"] == method
                and e["status"] == 0
                and (
                    e["kind"] == "procedure"
                    or (e.get("op") == "fit" and e.get("role") == role)
                )
            )
            request = capture_requests([event])[0][0]
    assert request["method_id"] == method
    path.write_text(
        json.dumps(
            {
                "request": request,
                "reference": np.asarray(reference).tolist(),
                "test": os.environ["PYTEST_CURRENT_TEST"].removesuffix(" (call)"),
            },
            allow_nan=False,
        )
    )


def observable(method, outputs):
    role = PRIMARY[method][1]
    if role == "roc_auc":
        return np.asarray([outputs["result"][role]["value"]])
    if role == "predict_labels":
        return np.asarray(outputs[role])
    if role == "selected_indices":
        values = outputs[role]
        if method in {"selection.spa", "selection.wvc_threshold"}:
            from benchmarks.cross_binding import reference_model

            declaration = reference_model.declaration(method)
            if "ordered_ranking" not in declaration.get(
                "selection_outputs", ()
            ) or declaration.get("ranking_field"):
                values = sorted(values)
        return np.asarray(values)
    value = (
        outputs["result"][role]["value"]
        if role in {"predictions", "quantiles"}
        else outputs[role]
    )
    matrix = np.asarray(value["data"]).reshape(value["rows"], value["cols"])
    return matrix[:, 1] if role == "decision_function" else matrix


def comparison(method, native, expected):
    discrete = (
        method.startswith("selection.") or method == "models.sparse.sparse_pls_da"
    )
    tol = 0 if discrete else 1e-12
    # The marker profile compares independently optimized likelihoods.
    atol = 1e-5 if method.startswith("models.genomic.") else tol
    if method.startswith("models.genomic."):
        tol = 0
    if (
        native.shape != expected.shape
        or not native.size
        or not np.isfinite(expected).all()
        or not np.allclose(native, expected, rtol=tol, atol=atol)
    ):
        raise ValueError(
            f"{method}: standalone output differs from {PRIMARY[method][0]}"
        )
    return {
        "left": "native_c_abi",
        "right": "published",
        "status": "pass",
        "metric": "elementwise_allclose",
        "output": PRIMARY[method][1],
        "atol": atol,
        "rtol": tol,
        "max_absolute_delta": float(np.max(np.abs(native - expected))),
    }


def training_matrix(request, key="X"):
    """Recover a row-major input sent to the standalone runner."""
    x = request["inputs"][key]
    return np.asarray(x["data"], dtype=np.float64).reshape(x["rows"], x["cols"])


def measure(inputs, out, revision):
    from n4m import version

    from benchmarks.cross_binding.qualify_predict import digest, store_array
    from benchmarks.cross_binding.run_standalone_originals import (
        mat,
        quantile_invariant,
        run_role_request,
    )

    library = Path(os.environ["N4M_LIB_PATH"]).resolve()
    runner = {
        "library": library,
        "revision": revision,
        "version": version(),
        "executable": os.environ["N4M_STANDALONE_RUNNER"],
    }
    library_sha = digest(library.read_bytes())
    rows = []
    for method, (source, role) in PRIMARY.items():
        if role == "quantiles":
            x = np.random.default_rng(515).normal(size=(37, 6))
            probs = [0.1, 0.5, 0.9]
            request = {
                "op": "procedure",
                "method_id": method,
                "params": {"probabilities": probs},
                "inputs": {"X": mat(x)},
            }
            expected = quantile_invariant(x, probs)["quantiles"]
            test = "run_standalone_originals.quantile_invariant"
        else:
            payload = json.loads((inputs / f"{method}.json").read_bytes())
            request, test = payload["request"], payload["test"]
            expected = np.asarray(payload["reference"])
        request["id"] = f"family/standalone/{method}"
        outputs = run_role_request(runner, request)
        native = observable(method, outputs)
        if expected.ndim == 1 or native.ndim == 1:
            native, expected = native.squeeze(), expected.squeeze()
        native, expected = np.atleast_1d(native), np.atleast_1d(expected)
        edge = comparison(method, native, expected)
        input_keys = ("X", "Y") if role == "roc_auc" else ("X",)
        rows.append(
            {
                "method": method,
                "operation": role,
                "scenario": {
                    "id": request["id"], "description": test,
                    "parameters": request["params"],
                    "inputs": {key: store_array(out, training_matrix(request, key)) for key in input_keys},
                },
                "source_kind": "independent_reference",
                "canonical_reference": "published",
                "test": {"case": test},
                "request": request,
                "comparisons": [edge],
                "status": "pass",
                "operands": {
                    "native_c_abi": {
                        "language": "C++",
                        "kind": "standalone_c_abi",
                        "status": "measured",
                        "library_version": runner["version"],
                        "symbol": "n4m_procedure_run" if request["op"] == "procedure" else f"n4m_estimator_{role}",
                        "library_revision": revision,
                        "library_sha256": library_sha,
                        "output": store_array(out, native),
                    },
                    "published": {
                        "kind": "external",
                        "status": "measured",
                        "library": source,
                        "symbol": source,
                        "language": reference_language(source),
                        "output": store_array(out, expected),
                    },
                },
            }
        )
    return rows


def verify(directory, rows, revision, portable_digest):
    """Replay the release comparison from both content-addressed operands."""
    from collections import Counter

    from benchmarks.cross_binding.replay_evidence import read_output

    cells = [row for row in rows if row.get("canonical_reference") == "published"]
    if Counter(row["method"] for row in cells) != Counter(PRIMARY.keys()):
        raise ValueError("Missing or repeated standalone family comparison")
    checked = []
    for row in cells:
        method = row["method"]
        source, role = PRIMARY[method]
        scenario = f"family/standalone/{method}"
        request = row["request"]
        native, external = (
            row["operands"][side] for side in ("native_c_abi", "published")
        )
        if (
            row["scenario"]["id"] != scenario
            or request["id"] != scenario
            or request["method_id"] != method
            or not request["inputs"]["X"]["data"]
            or row["operation"] != role
            or row["status"] != "pass"
            or row["source_kind"] != "independent_reference"
            or not row["test"]["case"]
            or native["library_revision"] != revision
            or not portable_digest
            or native["library_sha256"] != portable_digest
            or native["language"] != "C++"
            or native["kind"] != "standalone_c_abi"
            or native["status"] != "measured"
            or external["status"] != "measured"
            or external["kind"] != "external"
            or external["library"] != source
        ):
            raise ValueError(f"{scenario}: wrong native or published operand")
        saved = read_output(directory, row["scenario"]["inputs"]["X"])
        if not np.array_equal(saved, training_matrix(request), equal_nan=True):
            raise ValueError(f"{scenario}: training matrix differs from the standalone request")
        if role == "roc_auc":
            truth = read_output(directory, row["scenario"]["inputs"]["Y"])
            if request["params"] != {"prediction_kind": "binary_scores"} or not np.array_equal(
                truth, training_matrix(request, "Y")
            ):
                raise ValueError(f"{scenario}: binary score contract or labels differ")
        if role in {"predictions", "quantiles", "roc_auc"}:
            if request["op"] != "procedure":
                raise ValueError(f"{scenario}: expected a procedure")
        elif request["op"] != "fit" or request["roles"] != [role]:
            raise ValueError(f"{scenario}: wrong estimator role")
        edge = comparison(
            method,
            read_output(directory, native["output"]),
            read_output(directory, external["output"]),
        )
        if row["comparisons"] != [edge]:
            raise ValueError(f"{scenario}: inconsistent comparison")
        checked.append(scenario)
    return checked
