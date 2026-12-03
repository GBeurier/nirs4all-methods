"""Replay the scoped independent ordered splitter comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_registry_splitters import (
    ARTIFACT,
    EDGE,
    PROFILE,
    R_PINS,
    REF_VERSIONS,
    REFS,
    REFUSAL_PARAMS,
    SYMBOLS,
    Case,
    cases,
    source_hashes,
    split_output,
)
from benchmarks.cross_binding.registry_release_evidence import binary_digest
from benchmarks.cross_binding.replay_evidence import read_output, replay


def replay_case(
    directory: Path, row: dict, case: Case, revision: str, sha: str
) -> None:
    name, package, profile = REFS[case.method]
    scenario = row["scenario"]
    if (
        row["method"] != f"splitters.{case.method}"
        or row["operation"] != "split"
        or row["profile_id"] != profile
        or row["source_kind"] != "independent_reference"
        or row["canonical_reference"] != "reference"
        or scenario["parameters"] != case.params
        or set(scenario["inputs"]) != case.inputs.keys()
    ):
        raise ValueError("case metadata differs from the declared splitter profile")
    for key, array in case.inputs.items():
        saved = read_output(directory, scenario["inputs"][key])
        if saved.shape != array.shape or not np.allclose(
            saved, array, rtol=2e-15, atol=2e-15
        ):
            raise ValueError(f"{key} differs from the declared input")
    operands = row["operands"]
    native, reference = operands["native_c_abi"], operands["reference"]
    if (
        set(operands) != {"native_c_abi", "reference"}
        or native["language"] != "C++"
        or native["kind"] != "standalone_c_abi"
        or native["status"] != "measured"
        or native["library_revision"] != revision
        or native["library_sha256"] != sha
        or native["symbols"] != SYMBOLS
        or not math.isfinite(native["split_ms"])
        or native["split_ms"] < 0
        or native["out_of_range_fold_status"] != "N4M_ERR_INVALID_ARGUMENT"
        or reference["language"] != ("R" if package in R_PINS else "Python")
        or reference["kind"] != "external"
        or reference["status"] != "measured"
        or reference["implementation"] != name
        or reference["library"] != package
        or reference["versions"] != REF_VERSIONS[package]
    ):
        raise ValueError("invalid native or independent-reference operand")
    for operand in (native, reference):
        split_output(read_output(directory, operand["output"]), len(case.x))
    edge = {**EDGE, "status": "pass"}
    if (
        row["status"] != "pass"
        or row["index_mismatches"] != 0
        or row["comparisons"] != [edge]
        or replay(directory, row, edge)["status"] != "pass"
    ):
        raise ValueError("ordered split comparison did not replay")


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    probe_sha: str | None = None,
) -> tuple[dict, list[str]]:
    """Check all declared cases and input refusals against the exact scoped build."""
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
            raise ValueError("missing, duplicate or unrecognized splitter scenario ID")
        refusals = data["input_refusals"]
        if Counter(row["method"] for row in refusals) != Counter(REFUSAL_PARAMS.keys()):
            raise ValueError("missing or duplicate splitter input refusal")
        for row in refusals:
            if (
                row["parameters"] != REFUSAL_PARAMS[row["method"]]
                or not np.array_equal(
                    read_output(directory, row["input"]), np.arange(12.0).reshape(-1, 1)
                )
                or row["status"] != "pass"
                or row["returncode"] != 1
                or row["expected_abi_status"] != "N4M_ERR_INVALID_ARGUMENT"
                or not row["reason"].startswith("n4m_procedure_run returned status 1:")
            ):
                raise ValueError(f"{row['method']}: invalid input refusal receipt")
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
        "input_refusal_count": len(refusals),
    }, issues
