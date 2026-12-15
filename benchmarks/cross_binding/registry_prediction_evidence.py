"""Replay the scoped registry estimator comparisons from their exact receipts."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_predict import REFERENCE_VERSIONS, REPO, digest
from benchmarks.cross_binding.qualify_registry_predictions import (
    ARTIFACT,
    EXTENDED_R_PINS,
    PROFILE,
    PROFILE_IDS,
    R_PINS,
    Case,
    case_id,
    case_inputs,
    cases,
    coefficient_budget_ratio,
    comparison,
    native_symbols,
    source_hashes,
)
from benchmarks.cross_binding.registry_release_evidence import binary_digest
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.parity_timing._comparator import reference_parity

REFERENCE_PINS = {
    "scikit-learn": REFERENCE_VERSIONS,
    "scipy": REFERENCE_VERSIONS,
    "numpy": {
        "numpy": REFERENCE_VERSIONS["numpy"],
        "adapter": "stone-brooks-1990-py 1.0",
    },
    "pls": {"pls": R_PINS["pls"]},
    "pls+MASS": {"pls": R_PINS["pls"], "MASS": R_PINS["mass"]},
    "kernlab+pls": {"kernlab": R_PINS["kernlab"], "pls": R_PINS["pls"]},
    "chemometrics": {"chemometrics": R_PINS["chemometrics"]},
    "ropls": {"ropls": R_PINS["ropls"]},
    "r_base": {"R": EXTENDED_R_PINS["base"]},
    "diplslib": {"diPLSlib": "2.5.0", **REFERENCE_VERSIONS},
    "spls": {"spls": EXTENDED_R_PINS["spls"]},
    "mixOmics": {"mixOmics": R_PINS["mixomics"], "R": EXTENDED_R_PINS["base"]},
    "sgPLS": {"sgPLS": R_PINS["sgpls"], "R": EXTENDED_R_PINS["base"]},
    "libpls": {
        "libPLS": "1.95",
        "Octave": "10.3.0",
        "ecr_sha256": digest((REPO / "bindings/octave/libPLS_1.95/ecr.m").read_bytes()),
    },
    "numpy_tensor": {"numpy": REFERENCE_VERSIONS["numpy"]},
    "numpy_rosa": {"numpy": REFERENCE_VERSIONS["numpy"]},
    "numpy_o2pls": {"numpy": REFERENCE_VERSIONS["numpy"]},
    "numpy_splsda": {
        "numpy": REFERENCE_VERSIONS["numpy"],
        "adapter": "chun_keles_splsda 1.0",
    },
    "plsrglm": {"plsRglm": EXTENDED_R_PINS["plsrglm"]},
    "pls_survival": {
        "R": EXTENDED_R_PINS["base"],
        "pls": R_PINS["pls"],
        **{key: EXTENDED_R_PINS[key] for key in ("survival", "quadprog")},
    },
}


def replay_case(
    directory: Path, row: dict, case: Case, revision: str, sha: str
) -> None:
    scenario = row["scenario"]
    if (
        row["method"] != case.method
        or row["operation"] != f"fit_{case.role}"
        or row["source_kind"] != "independent_reference"
        or row["canonical_reference"] != "reference"
        or row["profile_id"] != PROFILE_IDS.get(case.method)
        or scenario["seed"] != case.seed
        or scenario["generator"] != "numpy PCG64"
        or scenario["parameters"] != case.params
        or scenario["fit_scope"] != "training rows only"
        or scenario["evaluation_scope"] != "independent held-out rows"
    ):
        raise ValueError("case metadata differs from the declared estimator profile")
    inputs = case_inputs(case)
    if set(scenario["inputs"]) != inputs.keys():
        raise ValueError("case inputs differ from the declared estimator profile")
    for name, values in inputs.items():
        saved = read_output(directory, scenario["inputs"][name])
        # Permit the final rounding step of platform libm for generated inputs.
        if saved.shape != values.shape or not np.allclose(
            saved, values, rtol=2e-15, atol=2e-15, equal_nan=True
        ):
            raise ValueError(f"{name} differs from the declared generator")
    operands = row["operands"]
    native, reference = operands["native_c_abi"], operands["reference"]
    if (
        set(operands) != {"native_c_abi", "reference"}
        or native["language"] != "C++"
        or native["kind"] != "standalone_c_abi"
        or native["status"] != "measured"
        or native["library_revision"] != revision
        or native["library_sha256"] != sha
        or native["symbols"] != native_symbols(case)
        or not math.isfinite(native["fit_and_role_ms"])
        or native["fit_and_role_ms"] < 0
        or reference["kind"] != "external"
        or reference["status"] != "measured"
        or reference["implementation"] != case.reference_name
        or any(
            reference["versions"].get(name) != value
            for name, value in REFERENCE_PINS[case.package].items()
        )
    ):
        raise ValueError("invalid native or independent-reference operand")
    actual, expected = (
        read_output(directory, operand["output"]) for operand in (native, reference)
    )
    width = 1
    if case.role == "transform":
        width = case.target_domain.shape[1]
    elif case.role in {"predict_proba", "decision_function"}:
        width = len(np.unique(case.labels))
    elif case.role == "predict" and case.target is not None and case.method != "models.heads.pls_cox":
        # Cox takes (duration, event) per row but returns a single risk score.
        width = case.target.shape[1] if case.target.ndim == 2 else 1
    if any(
        array.shape != (len(case.evaluate), width) or not np.isfinite(array).all()
        for array in (actual, expected)
    ):
        raise ValueError("incorrect or nonfinite held-out output")
    edge = {**comparison(case), "status": "pass"}
    if row["comparisons"] != [edge] or replay(directory, row, edge)["status"] != "pass":
        raise ValueError(
            "recorded native comparison did not replay within the declared tolerance"
        )
    if case.compare_coefficients:
        actual_coef, expected_coef = (
            read_output(directory, operand["coefficients"])
            for operand in (native, reference)
        )
        ratio = coefficient_budget_ratio(case, actual_coef, expected_coef)
        recorded = row["coefficients"]
        if (
            ratio > 1
            or recorded["status"] != "pass"
            or not math.isclose(ratio, recorded["worst_budget_ratio"], rel_tol=1e-10)
        ):
            raise ValueError("recorded coefficient comparison did not replay")
    measured = reference_parity(actual, expected, case.tolerance)
    metrics = {
        "rmse_abs": measured.rmse_abs,
        "rmse_rel": measured.rmse_rel,
        "max_abs": float(np.max(np.abs(actual - expected))),
    }
    if set(row["metrics"]) != metrics.keys() or any(
        not math.isclose(value, row["metrics"][key], rel_tol=1e-10, abs_tol=1e-15)
        for key, value in metrics.items()
    ):
        raise ValueError("recorded error metrics do not replay")
    refusal = row["wrong_width_refusal"]
    wrong_width = read_output(directory, refusal["query"])
    if (
        refusal["status"] != "pass"
        or refusal["returncode"] != 1
        or refusal["expected_abi_status"] != "N4M_ERR_SHAPE_MISMATCH (3)"
        or not refusal["reason"].startswith(
            f"n4m_estimator_{case.role} returned status 3:"
        )
        or not np.array_equal(
            wrong_width, read_output(directory, scenario["inputs"]["x_eval"])[:, :-1]
        )
        or row["status"] != "pass"
    ):
        raise ValueError("missing exact wrong-width refusal receipt")

    if case.role == "transform" and case.target_domain is not None:
        pairing = row["unequal_calibration_rows_refusal"]
        saved = read_output(directory, scenario["inputs"]["target_domain"])
        if (
            pairing["status"] != "pass"
            or pairing["returncode"] != 1
            or not pairing["reason"].startswith("n4m_estimator_fit returned status 3:")
            or not np.array_equal(
                read_output(directory, pairing["target_domain"]), saved[:-1]
            )
        ):
            raise ValueError("missing unequal calibration rows refusal")


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    probe_sha: str | None = None,
) -> tuple[dict, list[str]]:
    """Check that the receipt covers the complete declared slice and replays its comparisons."""
    path = directory / ARTIFACT
    try:
        raw = path.read_bytes()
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
        extended = data.get("extended_models", False)
        if not isinstance(extended, bool):
            raise TypeError("invalid extended-model qualification profile")
        expected = {case_id(case): case for case in cases(extended)}
        rows = data["cells"]
        if Counter(row["scenario"]["id"] for row in rows) != Counter(expected.keys()):
            raise ValueError("missing, duplicate or unrecognized estimator scenario ID")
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
