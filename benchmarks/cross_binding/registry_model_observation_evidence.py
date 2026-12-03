"""Verify direct OnPLS, robust regression and missing-data comparison receipts."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_model_observations import (
    ARTIFACT,
    MISSING_VERSIONS,
    ONPLS,
    PRM,
    PROFILE,
    R_VERSIONS,
    SOFTIMPUTE_VERSION,
    Case,
    cases,
    comparison,
    source_hashes,
    vendor_sha256,
)
from benchmarks.cross_binding.registry_release_evidence import binary_digest
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.parity_timing._comparator import reference_parity


def check_counterexample(
    directory: Path, row: dict, case: Case, expected: np.ndarray
) -> None:
    diagnostics = row["diagnostics"]
    if case.method == ONPLS:
        scores = diagnostics["generic_joint_scores"]
        values = read_output(directory, scores["output"])
        if (
            scores["status"] != "different_operation"
            or scores["symbol"] != "n4m_estimator_transform"
            or values.shape != (len(case.inputs["X"]), 3 * case.parameters["n_joint"])
            or values.shape == expected.shape
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "the generic score result does not establish a different output"
            )
        refusal = diagnostics["unique_counts_refusal"]
        if refusal["parameters"] != {**case.parameters, "n_unique_per_block": [1, 1]}:
            raise ValueError("incorrect OnPLS unique-count refusal input")
        symbol = "n4m_estimators_on_pls_fit"
    else:
        refusal = diagnostics["wrong_width_refusal"]
        query = read_output(directory, row["scenario"]["inputs"]["X_eval"])
        if not np.array_equal(
            read_output(directory, refusal["query"]), query[:, :-1], equal_nan=True
        ):
            raise ValueError("incorrect wrong-width refusal input")
        symbol = "n4m_estimator_predict"
        if case.method == PRM:
            related = diagnostics["legacy_huber_calibration"]
            wanted_shape = (len(case.inputs["X"]), 1)
            a = read_output(directory, related["legacy"])
            b = read_output(directory, related["reference"])
            if (
                a.shape != wanted_shape
                or b.shape != wanted_shape
                or related["symbol"]
                != "n4m_config_set_robust_pls_legacy + n4m_estimators_robust_pls_fit"
            ):
                raise ValueError("invalid calibration Huber counterexample")
        else:
            related = diagnostics["rank_two_matrix_completion"]
            a, b = read_output(directory, related["output"]), expected
            if (
                a.shape != b.shape
                or related["rank_max"] != 2
                or related["lambda"] != 0
                or related["maxit"] != 500
                or related["thresh"] != 1e-7
                or related["versions"]
                != {"softImpute": SOFTIMPUTE_VERSION, "pls": MISSING_VERSIONS["pls"]}
            ):
                raise ValueError("invalid rank-two matrix completion counterexample")
        metrics = reference_parity(a, b, case.tolerance)
        if (
            related["status"] != "related_only"
            or not math.isfinite(metrics.rmse_rel)
            or not math.isclose(related["rmse_rel"], metrics.rmse_rel, rel_tol=1e-12)
            or metrics.ok
        ):
            raise ValueError("related implementation divergence does not replay")
    if (
        refusal["status"] != "pass"
        or refusal["returncode"] != 1
        or not refusal["reason"].startswith(f"{symbol} returned status 3:")
    ):
        raise ValueError("missing typed shape refusal")


def replay_case(
    directory: Path, row: dict, case: Case, revision: str, sha: str
) -> None:
    scenario = row["scenario"]
    if (
        row["method"] != case.method
        or row["operation"] != case.operation
        or row["source_kind"] != "independent_reference"
        or row["canonical_reference"] != "reference"
        or scenario["seed"] != case.seed
        or scenario["parameters"] != case.parameters
        or set(scenario["inputs"]) != case.inputs.keys()
    ):
        raise ValueError("row does not match the declared model profile")
    for name, array in case.inputs.items():
        saved = read_output(directory, scenario["inputs"][name])
        if saved.shape != array.shape or not np.allclose(
            saved, array, rtol=2e-15, atol=2e-15, equal_nan=True
        ):
            raise ValueError(f"{name} differs from the declared model input")

    operands = row["operands"]
    native, reference = operands["native_c_abi"], operands["reference"]
    if case.method == ONPLS:
        shape = (len(case.inputs["X"]), case.inputs["block_sizes"][0])
        reference_info = {
            "library": "OnPLS",
            "language": "Python",
            "version": "0.0.1",
            "library_source_sha256": vendor_sha256(),
            "numpy": "1.26.4",
            "scipy": "1.11.4",
        }
    elif case.method == PRM:
        shape = (len(case.inputs["X_eval"]), 1)
        reference_info = {
            "library": "chemometrics::prm",
            "language": "R",
            "versions": R_VERSIONS,
            "fairct": 4.0,
            "max_irls_iter": 30,
            "centering": "median",
        }
    else:
        shape = (len(case.inputs["X_eval"]), 1)
        reference_info = {
            "library": "scikit-learn SimpleImputer + R pls::plsr",
            "language": "Python/R",
            "versions": MISSING_VERSIONS,
            "imputation": "training column means",
            "solver": "centered, unscaled SIMPLS",
        }

    if (
        set(operands) != {"native_c_abi", "reference"}
        or native["language"] != "C++"
        or native["kind"] != "standalone_c_abi"
        or native["status"] != "measured"
        or native["library_revision"] != revision
        or native["library_sha256"] != sha
        or native["symbols"] != case.symbols
        or not math.isfinite(native["elapsed_ms"])
        or native["elapsed_ms"] < 0
        or reference["kind"] != "external"
        or reference["status"] != "measured"
        or any(reference.get(key) != value for key, value in reference_info.items())
    ):
        raise ValueError("invalid native or reference operand")
    a, b = (
        read_output(directory, operand["output"]) for operand in (native, reference)
    )
    if any(array.shape != shape or not np.isfinite(array).all() for array in (a, b)):
        raise ValueError("invalid model output shape or values")
    edge = comparison(case, "pass")
    observed = replay(directory, row, edge)
    if (
        row["status"] != "pass"
        or row["comparisons"] != [edge]
        or observed["status"] != "pass"
        or not math.isclose(
            observed["value"], row["rmse_rel"], rel_tol=1e-10, abs_tol=1e-15
        )
        or float(np.max(np.abs(a - b))) != row["max_abs"]
    ):
        raise ValueError("independent model comparison did not replay")
    check_counterexample(directory, row, case, b)


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    probe_sha: str | None = None,
) -> tuple[dict, list[str]]:
    """Replay the complete scoped comparison set and the related-route witnesses."""
    try:
        raw = (directory / ARTIFACT).read_bytes()
        data = json.loads(raw)
        native = data["native_build"]
        if (
            data["schema_version"] != 1
            or data["profile"] != PROFILE
            or data["release_sha"] != revision
            or data["source_dirty"] is not False
            or data["source_sha256"] != source_hashes()
            or not portable_sha
            or native["library_sha256"] != portable_sha
            or not binary_digest(native["binary_sha256"])
            or (probe_sha is not None and native["binary_sha256"] != probe_sha)
            or native["threads"] != 1
            or native["build_info"]
            != "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"
        ):
            raise ValueError(
                "receipt source or portable build does not match the candidate"
            )
        expected = {case.id: case for case in cases()}
        rows = data["cells"]
        if Counter(row["scenario"]["id"] for row in rows) != Counter(expected.keys()):
            raise ValueError("missing, duplicate or unrecognized model observation")
    except (KeyError, OSError, TypeError, ValueError) as error:
        return {}, [str(error)]
    direct, failed, issues = [], [], []
    for row in rows:
        scenario = row["scenario"]["id"]
        try:
            replay_case(directory, row, expected[scenario], revision, portable_sha)
            direct.append(scenario)
        except (KeyError, OSError, TypeError, ValueError) as error:
            failed.append(scenario)
            issues.append(f"{scenario}: {error}")
    return {
        "status": "checked" if not issues else "incomplete",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "direct_reference_scenario_ids": sorted(direct),
        "failed_scenario_ids": sorted(failed),
        "expected_cell_count": len(expected),
        "observed_cell_count": len(rows),
    }, issues
