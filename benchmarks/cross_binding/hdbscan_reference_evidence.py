"""Measure standalone C++ HDBSCAN against live, pinned reference packages."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
from benchmarks.cross_binding.qualify_dedicated_bindings import (
    EXACT_REPLAYS,
    exact_rows,
)
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.cross_binding.spectral_estimator_probe import find_probe

ARTIFACT = "hdbscan-reference-evidence-v1.json"
METHOD = "diagnostics.hdbscan"
PROFILE = "live_hdbscan_stable_tree_v1"
SYMBOL = "n4m_cluster_hdbscan"
REFERENCE = "scikit-learn stable MST and hdbscan condensed tree"
FIXTURE, WITNESS, PREFIX, REVISION_PREFIX, CASE_COUNT = EXACT_REPLAYS[METHOD][1:]
GENERATOR = REPO / "parity/generators/hdbscan_v1.py"
LOCK = REPO / "parity/environments/hdbscan-references.lock"
FLOAT_FIELDS = (
    "membership",
    "outlier_scores",
    "persistence",
    "tree_lambda_birth",
    "tree_lambda_death",
    "tree_stability",
)
TREE_FIELDS = ("tree_parent", "tree_size", "tree_label")
SOURCE_FIELDS = ("name", "params", "rows", "cols", "input_hex")


def source_digests() -> dict:
    paths = (Path(__file__).resolve(), FIXTURE, WITNESS, GENERATOR, LOCK)
    return {
        path.relative_to(REPO).as_posix(): digest(path.read_bytes()) for path in paths
    }


def reference_pins() -> dict:
    return dict(
        line.split("==") for line in LOCK.read_text().splitlines() if "==" in line
    )


def decode(values: list[str]) -> np.ndarray:
    return np.array([unpack(">d", bytes.fromhex(value))[0] for value in values])


def cluster_sizes(labels: np.ndarray, count: int) -> list[int]:
    if not ((labels >= -1) & (labels < count)).all():
        raise ValueError("Invalid sample label")
    sizes = np.bincount(labels[labels >= 0], minlength=count)
    if not np.all(sizes > 0):
        raise ValueError("Empty cluster in reported label domain")
    return sizes.tolist()


def output_labels(row: dict, reference: bool) -> np.ndarray:
    labels = np.asarray(row["labels"], dtype=np.int64)
    count = row["n_clusters"] if reference else len(row["cluster_sizes"])
    sizes = cluster_sizes(labels, count)
    if not reference and sizes != row["cluster_sizes"]:
        raise ValueError("Native cluster counts differ from the actual labels")
    return labels


def pack(row: dict, reference: bool = False) -> np.ndarray:
    """Preserve raw sample, cluster and tree outputs with explicit vector lengths."""
    labels = output_labels(row, reference)
    count = row["n_clusters"] if reference else len(row["cluster_sizes"])
    suffix = "_hex" if reference else ""
    floats = [decode(row[field + suffix]) for field in FLOAT_FIELDS]
    return np.concatenate(
        (
            [len(labels), count, len(row["tree_parent"])],
            labels,
            cluster_sizes(labels, count),
            *(row[field] for field in TREE_FIELDS),
            *floats,
        )
    )


def compare(actual: dict, expected: dict) -> list[dict]:
    labels = output_labels(actual, False)
    want = output_labels(expected, True)
    nodes = len(actual["tree_parent"])
    count = len(actual["cluster_sizes"])
    if (
        len(labels) != expected["rows"]
        or len(want) != len(labels)
        or count != expected["n_clusters"]
        or nodes != len(expected["tree_parent"])
    ):
        raise ValueError("HDBSCAN sample, cluster or tree cardinality differs")
    mapping: dict[int, int] = {}
    mismatches = 0
    for native, reference in zip(labels, want, strict=True):
        if native < 0 or reference < 0:
            mismatches += native != reference
        else:
            mismatches += mapping.setdefault(int(native), int(reference)) != reference
    if len(mapping) != count or len(set(mapping.values())) != count:
        raise ValueError("Cluster labels do not have a one-to-one mapping")

    for field in TREE_FIELDS:
        left, right = actual[field], expected[field]
        if len(left) != nodes or len(right) != nodes:
            raise ValueError(f"{field} length differs from the condensed tree size")
        if field == "tree_label":
            if not all(-1 <= label < count for label in left):
                raise ValueError("Invalid selected tree label")
            left = [-1 if label == -1 else mapping[label] for label in left]
        mismatches += sum(a != b for a, b in zip(left, right, strict=True))

    nonfinite_mismatches = 0
    max_error = 0.0
    lengths = (len(labels), len(labels), count, nodes, nodes, nodes)
    for field, length in zip(FLOAT_FIELDS, lengths, strict=True):
        left, right = decode(actual[field]), decode(expected[field + "_hex"])
        if left.shape != (length,) or right.shape != (length,):
            raise ValueError(f"{field} length differs from its declared domain")
        if field == "persistence":
            left = left[sorted(mapping, key=mapping.get)]
        finite = np.isfinite(left) & np.isfinite(right)
        same = (left == right) | (np.isnan(left) & np.isnan(right))
        nonfinite_mismatches += int(np.count_nonzero(~finite & ~same))
        difference = np.abs(left[finite] - right[finite]) / np.maximum(
            1, np.abs(right[finite])
        )
        max_error = max(max_error, float(difference.max(initial=0)))
    return [
        {
            "left": "native_c_abi",
            "right": "reference",
            "metric": metric,
            "value": value,
            "tolerance": tolerance,
            "status": "pass" if value <= tolerance else "divergence",
        }
        for metric, value, tolerance in (
            ("Partition or condensed tree mismatches", int(mismatches), 0),
            ("Nonfinite output mismatches", nonfinite_mismatches, 0),
            ("Maximum scaled numerical difference", max_error, 1e-12),
        )
    ]


def inputs_and_outputs(
    fixture: dict, native: dict, reference: dict
) -> tuple[np.ndarray, ...]:
    if any(fixture[key] != reference[key] for key in SOURCE_FIELDS):
        raise ValueError(
            "Fresh independent HDBSCAN inputs or policies differ from the C++ fixture inputs"
        )
    x = decode(reference["input_hex"]).reshape(reference["rows"], reference["cols"])
    return x, pack(native), pack(reference, reference=True)


def cases_from_logs(
    stdout: str, reference_path: Path, revision: str
) -> list[tuple[dict, dict, dict]]:
    if f"{REVISION_PREFIX}{revision}" not in stdout.splitlines():
        raise ValueError("C++ witness loaded a different native revision")
    native = {case["id"]: case for case in exact_rows(stdout, PREFIX, CASE_COUNT)}
    fixture = json.loads(FIXTURE.read_bytes())["cases"]
    fresh = {
        case["name"]: case for case in json.loads(reference_path.read_bytes())["cases"]
    }
    if (
        set(native) != set(fresh)
        or set(native) != {case["name"] for case in fixture}
        or len(fixture) != CASE_COUNT
    ):
        raise ValueError("Unexpected HDBSCAN scenario inventory")
    return [(case, native[case["name"]], fresh[case["name"]]) for case in fixture]


def scenario(case: dict, input_receipt: dict) -> dict:
    return {
        "id": f"{METHOD}/{case['name']}",
        "parameters": case["params"],
        "seed": 20261013,
        "inputs": {"X": input_receipt},
    }


def cells(
    out: Path,
    rows: list[tuple[dict, dict, dict]],
    revision: str,
    sha: str,
    native_version: str,
) -> list[dict]:
    result = []
    for case, native, reference in rows:
        x, actual, expected = inputs_and_outputs(case, native, reference)
        edges = compare(native, reference)
        result.append(
            {
                "method": METHOD,
                "operation": "cluster",
                "profile_id": PROFILE,
                "source_kind": "independent_reference",
                "canonical_reference": "reference",
                "scenario": scenario(case, store_array(out, x)),
                "status": "pass"
                if all(edge["status"] == "pass" for edge in edges)
                else "divergence",
                "operands": {
                    "native_c_abi": {
                        "language": "C++",
                        "kind": "standalone_c_abi",
                        "symbol": SYMBOL,
                        "status": "measured",
                        "library_revision": revision,
                        "library_sha256": sha,
                        "library_version": native_version,
                        "output": store_array(out, actual),
                    },
                    "reference": {
                        "language": "Python",
                        "kind": "external",
                        "library": "scikit-learn",
                        "symbol": REFERENCE,
                        "versions": reference_pins(),
                        "status": "measured",
                        "output": store_array(out, expected),
                    },
                },
                "comparisons": edges,
            }
        )
    return result


def verify(
    directory: Path,
    revision: str,
    portable_sha: str | None,
    _spectral_probe_sha: str | None,
) -> tuple[dict, list[str]]:
    """Replay exact raw witness and independent outputs for the locally bound native build."""
    try:
        raw = (directory / ARTIFACT).read_bytes()
        receipt = json.loads(raw)
        if (
            receipt["schema_version"] != 1
            or receipt["release_sha"] != revision
            or receipt["source_dirty"] is not False
            or receipt["source_sha256"] != source_digests()
            or receipt["reference_versions"] != reference_pins()
            or not portable_sha
            or receipt["native_dependency"]["sha256"] != portable_sha
        ):
            raise ValueError(
                "HDBSCAN evidence source, pinned reference or native binary differs"
            )
        for key in ("native_binary", "native_dependency"):
            verify_artifact(directory, receipt[key])
        reference_path = verify_artifact(directory, receipt["reference_result"])
        for run in (receipt["native_run"], receipt["reference_run"]):
            if run["exit"] != 0:
                raise ValueError("A required HDBSCAN process failed")
            verify_artifact(directory, run["log"])
            verify_artifact(directory, run["stderr"])
        stdout = verify_artifact(directory, receipt["native_run"]["log"]).read_text(
            encoding="utf-8"
        )
        rows = cases_from_logs(stdout, reference_path, revision)
        admitted = []
        for (case, native, reference), cell in zip(rows, receipt["cells"], strict=True):
            stored_native, stored_reference = (
                cell["operands"][key] for key in ("native_c_abi", "reference")
            )
            input_receipt = cell["scenario"]["inputs"]["X"]
            edges = compare(native, reference)
            identity = (
                cell["method"],
                cell["operation"],
                cell["profile_id"],
                cell["source_kind"],
                cell["canonical_reference"],
            )
            if (
                identity
                != (METHOD, "cluster", PROFILE, "independent_reference", "reference")
                or cell["scenario"] != scenario(case, input_receipt)
                or cell["status"] != "pass"
                or cell["comparisons"] != edges
                or any(edge["status"] != "pass" for edge in edges)
                or (
                    stored_native["symbol"],
                    stored_native["language"],
                    stored_native["status"],
                    stored_native["library_revision"],
                    stored_native["library_sha256"],
                )
                != (SYMBOL, "C++", "measured", revision, portable_sha)
                or (
                    stored_reference["symbol"],
                    stored_reference["language"],
                    stored_reference["status"],
                    stored_reference["kind"],
                )
                != (REFERENCE, "Python", "measured", "external")
                or stored_reference["versions"] != reference_pins()
            ):
                raise ValueError(
                    f"{case['name']}: unexpected or failing HDBSCAN comparison"
                )
            for array, expected in zip(
                (input_receipt, stored_native["output"], stored_reference["output"]),
                inputs_and_outputs(case, native, reference),
                strict=True,
            ):
                if not np.array_equal(
                    read_output(directory, array), expected, equal_nan=True
                ):
                    raise ValueError(
                        f"{case['name']}: saved HDBSCAN values differ from the raw process outputs"
                    )
            admitted.append(cell["scenario"]["id"])
        return {
            "sha256": digest(raw),
            "direct_reference_scenario_ids": admitted,
            "status": "checked",
        }, []
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        return {}, [str(error)]


REFERENCE_DRIVER = """
import importlib.metadata
import json
import runpy
import sys

pins = json.loads(sys.argv[1])
versions = {name: importlib.metadata.version(name) for name in pins}
if versions != pins:
    raise SystemExit(f"HDBSCAN reference versions do not match the lock: {versions}")
sys.argv = ["parity.generators.hdbscan_v1", sys.argv[2]]
runpy.run_module("parity.generators.hdbscan_v1", run_name="__main__")
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    out, library = args.out.resolve(), args.library.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / ARTIFACT).exists():
        raise FileExistsError(out / ARTIFACT)
    source_dirty = bool(capture(["git", "status", "--porcelain"]))
    loaded, revision, native_version, *_ = subprocess.check_output(
        [find_probe(library), "--identity"], text=True, timeout=30
    ).splitlines()
    if Path(loaded).resolve() != library or revision != args.revision or source_dirty:
        parser.error(
            "Use a clean source checkout and the declared locally built portable native revision"
        )
    sha = digest(library.read_bytes())
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": os.pathsep.join(
            value
            for value in (str(library.parent), os.environ.get("LD_LIBRARY_PATH"))
            if value
        ),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    binary = out / "hdbscan-reference-native"
    command = [
        env.get("CXX", "c++"),
        "-std=c++17",
        "-I",
        str(REPO / "cpp/include"),
        "-I",
        str(library.parents[2] / "generated"),
        "-DN4M_BINDING_WITNESS",
        f'-DN4M_PARITY_FIXTURE_DIR="{FIXTURE.parent}"',
        str(WITNESS),
        str(library),
        "-o",
        str(binary),
    ]
    capture(command, env)
    dependency = linked_library(out, binary, env)
    if dependency["sha256"] != sha:
        raise ValueError("HDBSCAN witness linked a different Methods binary")
    native_run, stdout = run_route(out, "hdbscan-cpp-live", [str(binary)], env)
    reference_path = out / "hdbscan-live-reference.json"
    reference_env = {
        **env,
        "PYTHONPATH": os.pathsep.join((str(args.references.resolve()), str(REPO))),
    }
    reference_run, _ = run_route(
        out,
        "hdbscan-python-live",
        [
            sys.executable,
            "-c",
            REFERENCE_DRIVER,
            json.dumps(reference_pins()),
            str(reference_path),
        ],
        reference_env,
    )
    if native_run["exit"] or reference_run["exit"]:
        raise RuntimeError("HDBSCAN process failed; inspect the retained process logs")
    result = cells(
        out,
        cases_from_logs(stdout, reference_path, revision),
        revision,
        sha,
        native_version,
    )
    evidence = {
        "schema_version": 1,
        "release_sha": revision,
        "source_dirty": source_dirty,
        "source_sha256": source_digests(),
        "reference_versions": reference_pins(),
        "native_binary": artifact(out, binary),
        "native_dependency": dependency,
        "compile_command": command,
        "native_run": native_run,
        "reference_run": reference_run,
        "reference_result": artifact(out, reference_path),
        "native_build": {"version": native_version},
        "cells": result,
    }
    (out / ARTIFACT).write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    return int(any(cell["status"] != "pass" for cell in result))


if __name__ == "__main__":
    raise SystemExit(main())
