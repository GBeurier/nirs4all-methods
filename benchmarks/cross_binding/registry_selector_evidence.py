"""Replay exact selected-column comparisons against their declared reference policy."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_registry_selectors import (
    ARTIFACT,
    EDGE,
    INTERVAL_SELECTOR_METHOD,
    PLS_PIN,
    PLS_VAR_SEL_PIN,
    PROFILE,
    Case,
    cases,
    native_symbols,
    reference_model,
    source_hashes,
)
from benchmarks.cross_binding.registry_release_evidence import binary_digest
from benchmarks.cross_binding.replay_evidence import read_output, replay


def replay_case(
    directory: Path, row: dict, case: Case, revision: str, sha: str
) -> None:
    scenario = row["scenario"]
    if (
        row["method"] != case.method
        or row["registry_id"] != case.registry_method
        or row["operation"] != "fit_selected_indices"
        or row["source_kind"] != "independent_reference"
        or row["canonical_reference"] != "reference"
        or scenario["seed"] != case.seed
        or scenario["generator"] != "numpy PCG64"
        or scenario["parameters"] != case.parameters
        or scenario["reference_parameters"] != case.reference_parameters
        or scenario["fit_scope"]
        != "calibration rows and recorded internal CV folds when required"
        or scenario["evaluation_scope"] != "fitted column-selection mask"
        or set(scenario["inputs"]) != case.inputs.keys()
    ):
        raise ValueError("case metadata differs from the declared selection profile")
    for name, array in case.inputs.items():
        saved = read_output(directory, scenario["inputs"][name])
        if saved.shape != array.shape or not np.array_equal(saved, array):
            raise ValueError(f"{name} differs from the declared selection input")

    operands = row["operands"]
    native, reference = operands["native_c_abi"], operands["reference"]
    model = reference_model(case)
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
        or reference["language"] != "R"
        or reference["kind"] != "external"
        or reference["status"] != "measured"
        or reference["implementation"] != type(model).__name__
        or reference["library"] != ("plsVarSel" if case.extra_reference else "pls")
        or (case.extra_reference and reference["versions"].get("plsVarSel") != PLS_VAR_SEL_PIN)
        or reference["versions"]["pls"] != PLS_PIN
        or not reference["versions"].get("R")
    ):
        raise ValueError("invalid native or independent-reference operand")
    if (
        case.method != INTERVAL_SELECTOR_METHOD
        and native.get("short_index_buffer_status") != "N4M_ERR_INVALID_ARGUMENT"
    ):
        raise ValueError("missing short index buffer refusal")

    shape = (1, case.inputs["X"].shape[1])
    for operand in (native, reference):
        values = read_output(directory, operand["output"])
        if (
            values.shape != shape
            or not np.isin(values, (0.0, 1.0)).all()
            or not values.any()
        ):
            raise ValueError("invalid selected-column mask")
    edge = {**EDGE, "status": "pass"}
    if (
        row["status"] != "pass"
        or row["different_columns"] != 0
        or row["comparisons"] != [edge]
        or replay(directory, row, edge)["status"] != "pass"
    ):
        raise ValueError("exact selected-column comparison did not replay")


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    probe_sha: str | None = None,
) -> tuple[dict, list[str]]:
    """Check all declared cases, returning only verified exact-match scenario IDs."""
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
            raise ValueError("missing, duplicate or unrecognized selection scenario ID")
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
