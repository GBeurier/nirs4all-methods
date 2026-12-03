"""Export same-input CPU-build parity for every registry operation and allocation."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.orchestrator import LIBP4A_BUILDS, load_existing_records
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.registry_evidence import operand
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.cross_binding.scripts.bench_registry_common import (
    adapted_params,
    benchmark_inputs,
)
from benchmarks.parity_timing._comparator import binding_parity, selection_jaccard
from benchmarks.parity_timing.reference_identity import is_owner_reference
from benchmarks.parity_timing.registry import get_method, method_names

ARTIFACT = "native-variant-registry-diagnostics-v1.json"
PROFILE = "registry-fit-output-cpu-builds-v1"
NATIVE = "registry_pls4all"
BASELINE = "dev-release@1"
CAPABILITIES = {
    "dev-release": (0, 0), "blas-on": (1, 0), "omp-on": (0, 1), "blas-omp": (1, 1),
}
ABS_TOLERANCE = 1e-12
THREADS = (1, 2)


@cache
def read_data(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)


def verify_inputs(source: Path, data_dir: Path, row: dict, out: Path) -> dict:
    """Check every input used by the build sweep against the live registry receipt."""
    method = get_method(row["method"])
    scenario = row["scenario"]
    n, p, seed = (scenario[key] for key in ("rows", "features", "seed"))
    path = data_dir / f"data_{n}x{p}_seed{seed}.csv"
    data = read_data(path)
    if data.shape != (n, p + 1):
        raise ValueError(f"{method.name}: variant input shape does not match the registry receipt")
    params = adapted_params(method, n, p, method.cell_params.get("n_components", 5), registry_cell=True)
    json_params = {name: value.tolist() if isinstance(value, np.ndarray) else value
                   for name, value in params.items()}
    target, extras = benchmark_inputs(method, data[:, :p], data[:, p], params, seed)
    inputs = {"X": data[:, :p], "Y": target, **extras}
    if json_params != scenario.get("parameters") or inputs.keys() != scenario["inputs"].keys():
        raise ValueError(f"{method.name}: variant parameters or sidecars differ from the registry receipt")
    for key, value in inputs.items():
        recorded = read_output(source, scenario["inputs"][key])
        if not np.array_equal(recorded, value, equal_nan=True):
            raise ValueError(f"{method.name}: variant {key} differs from the registry receipt")
    return {**scenario, "inputs": {name: store_array(out, values) for name, values in inputs.items()}}


def verify_provenance(row: dict, revision: str, binaries: dict[str, str]) -> str | None:
    """Require the actual loaded build and source revision for this operation."""
    versions = row.get("versions", {})
    slot = row["libp4a_build"]
    if versions.get("registry_cell") is not True or versions.get("registry_method") != row["algorithm"]:
        return "operation lacks the registry execution receipt"
    if versions.get("native_revision") != revision:
        return "loaded native revision differs from the registry release revision"
    if versions.get("native_library_sha256") != binaries[slot]:
        return "loaded native library differs from the requested build digest"
    blas, openmp = CAPABILITIES[slot]
    flags = f"n4m-build-capabilities-v1;blas={blas};openmp={openmp};cuda=0"
    if not str(versions.get("build", "")).endswith(flags):
        return "loaded native capabilities differ from the requested build"
    return None


def compare_to_portable(out: Path, key: str, operands: dict, mask: bool) -> dict:
    left, right = (operands[name] for name in (key, BASELINE))
    edge = {"left": key, "right": BASELINE}
    if left["status"] != "measured" or right["status"] != "measured":
        return {**edge, "status": "required_operand_missing"}
    actual, expected = (read_output(out, item["output"]) for item in (left, right))
    if mask:
        try:
            value = selection_jaccard(actual, expected)
        except ValueError as error:
            return {**edge, "status": "invalid_output", "reason": str(error)}
        return {**edge, "metric": "jaccard_overlap", "value": value, "tolerance": 1.0,
                "status": "pass" if value == 1.0 else "divergence"}
    result = binding_parity(actual, expected, ABS_TOLERANCE)
    value = result.max_abs_diff
    return {**edge, "metric": "max_absolute_delta", "value": value if np.isfinite(value) else None,
            "tolerance": result.tolerance, "status": "pass" if result.ok else "divergence",
            "reason": result.note or None}


def portable_matches_registry(variant: dict, registry: dict, revision: str,
                              binaries: dict[str, str]) -> bool:
    original = registry["operands"].get(NATIVE, {})
    raw = {"libp4a_build": "dev-release", "algorithm": registry["method"],
           "versions": original.get("versions", {})}
    return (variant["status"] == "measured" and original.get("status") == "measured"
            and original.get("build_slot") == "dev-release" and original.get("requested_threads") == 1
            and verify_provenance(raw, revision, binaries) is None
            and variant["output"] == original.get("output"))


def canonical_policy(row: dict, source: Path, references: dict) -> tuple[str, dict, dict] | None:
    """Recover a qualifying canonical edge and its operand from a live receipt."""
    name = row.get("canonical_reference")
    if not name or row.get("status") != "pass":
        return None
    reference = references.get("ref." + name.removeprefix("ref_"), {})
    if not reference or reference.get("comparison") == "diagnostic" or is_owner_reference(name, reference["library"]):
        return None
    reference_row = row["operands"].get(name, {})
    expected = reference_row.get("output")
    policy = next((edge for edge in row["comparisons"]
                   if edge["left"] == NATIVE and edge["right"] == name and edge["status"] == "pass"), None)
    if not expected or not policy or replay(source, row, policy)["status"] != "pass":
        raise ValueError(f"{row['method']}: canonical reference comparison does not replay")
    return name, policy, reference_row


def canonical_edges(out: Path, operands: dict, name: str, policy: dict, witness: dict) -> list[dict]:
    """Apply the replayed canonical policy to every measured CPU build."""
    edges = [replay(out, {"operands": {name: {"output": witness}, key: item}}, {**policy, "left": key})
             for key, item in operands.items() if item["status"] == "measured"]
    return [{**edge, "tolerance": policy["tolerance"]} for edge in edges]


def export(rows: list[dict], registry: Path, data_dir: Path, out: Path, binaries: dict[str, str],
           threads: set[int]) -> dict:
    """Join CPU build outputs to one complete live registry sweep."""
    reference_data = json.loads(registry.read_bytes())
    revision = reference_data["release_sha"]
    baseline = {cell["method"]: cell for cell in reference_data["cells"]}
    if (reference_data.get("profile") != "registry-fit-output-diagnostic"
            or reference_data.get("source_dirty") is not False
            or len(baseline) != len(reference_data["cells"]) or baseline.keys() != set(method_names())):
        raise ValueError("a complete live registry receipt is required")
    declarations = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
    host = execution_host()
    configurations = {f"{build}@{allocation}": (build, allocation)
                      for build, allocation in product(CAPABILITIES, sorted(threads))}
    measured: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        method = row["algorithm"]
        key = f"{row['libp4a_build']}@{row['threads']}"
        if row["backend"] != NATIVE or method not in baseline or key not in configurations:
            raise ValueError(f"unexpected variant record {method}/{key}/{row['backend']}")
        if key in measured[method]:
            raise ValueError(f"duplicate variant record {method}/{key}")
        scenario = baseline[method]["scenario"]
        if (row["n"], row["p"], row["prediction_seed"]) != (scenario["rows"], scenario["features"], scenario["seed"]):
            raise ValueError(f"{method}/{key}: variant case differs from the registry receipt")
        item = operand(row, out)
        if host["measurement_source"] == "ci":
            item["timing"] = None
        if item.get("output"):
            item["output"].pop("absolute_path")
        issue = verify_provenance(row, revision, binaries)
        if issue and item["status"] == "measured":
            item.update(status="provenance_error", reason=issue)
        measured[method][key] = item

    cells = []
    for method, row in baseline.items():
        scenario = verify_inputs(registry.parent, data_dir, row, out)
        operands = {key: measured[method].get(key, {"status": "missing", "output": None})
                    for key in configurations}
        consistency = [compare_to_portable(out, key, operands, row["operation"] == "mask")
                       for key in configurations if key != BASELINE]
        canonical = canonical_policy(row, registry.parent, declarations.get(method, {}))
        exact_edges, exact_reference = [], None
        if canonical is not None:
            name, policy, reference_row = canonical
            witness = store_array(out, read_output(registry.parent, reference_row["output"]))
            exact_edges = canonical_edges(out, operands, name, policy, witness)
            exact_reference = {**reference_row, "output": witness, "timing": None}
        same_portable = portable_matches_registry(operands[BASELINE], row, revision, binaries)
        ok = (all(item["status"] == "measured" for item in operands.values())
              and same_portable
              and all(edge["status"] == "pass" for edge in consistency + exact_edges))
        cells.append({"method": method, "catalog_id": row.get("catalog_id"),
                      "catalog_ids": row.get("catalog_ids", []), "operation": row["operation"],
                      "scenario": scenario, "status": "pass" if ok else "fail", "operands": operands,
                      "portable_output_matches_registry": same_portable,
                      "same_input_native_build_parity": consistency,
                      "canonical_reference_comparisons": exact_edges,
                      "canonical_reference_operand": exact_reference})
    return {"schema_version": 1, "profile": PROFILE, "release_sha": revision, "source_dirty": False,
            "host": host,
            "builds": binaries, "threads": sorted(threads), "native_baseline": BASELINE,
            "status": "pass" if all(cell["status"] == "pass" for cell in cells) else "fail", "cells": cells}


def matching_edges(recorded: list[dict], expected: list[dict]) -> bool:
    """Check every directed edge and its independently recomputed metric."""
    recorded_by_key = {(edge["left"], edge["right"]): edge for edge in recorded}
    if len(recorded_by_key) != len(recorded) or len(recorded_by_key) != len(expected):
        return False
    for wanted in expected:
        actual = recorded_by_key.get((wanted["left"], wanted["right"]))
        if actual is None or actual.keys() != wanted.keys() or wanted["status"] != "pass":
            return False
        for key, value in wanted.items():
            got = actual[key]
            if key in {"value", "rmse_abs"} and isinstance(value, float):
                if type(got) not in (int, float) or not math.isclose(got, value, rel_tol=1e-13):
                    return False
            elif got != value:
                return False
    return True


def verify(path: Path, registry: Path, revision: str, binaries: dict[str, str],
           threads: tuple[int, ...] = THREADS) -> list[str]:
    """Replay the artifact against an independently verified CPU build digest map."""
    try:
        report = json.loads(path.read_bytes())
        live = json.loads(registry.read_bytes())
        if (report.get("schema_version") != 1 or report.get("profile") != PROFILE
                or report.get("release_sha") != revision or report.get("source_dirty") is not False
                or live.get("profile") != "registry-fit-output-diagnostic"
                or live.get("release_sha") != revision or live.get("source_dirty") is not False):
            raise ValueError("variant and registry receipts must name the same clean release revision")
        if (report.get("builds") != binaries or binaries.keys() != CAPABILITIES.keys()
                or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in binaries.values())):
            raise ValueError("variant build digests differ from the verified compute builds")
        if report.get("threads") != sorted(threads) or report.get("native_baseline") != BASELINE:
            raise ValueError("variant thread allocations or portable baseline differ from the requested profile")
        host = report.get("host", {})
        measurement = host.get("measurement_source")
        if measurement not in {"local", "ci"} or host.get("device") != "CPU":
            raise ValueError("variant receipt lacks CPU measurement host metadata")
        declared = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
        variants = {row["method"]: row for row in report["cells"]}
        baseline = {row["method"]: row for row in live["cells"]}
        if (variants.keys() != set(method_names()) or variants.keys() != baseline.keys()
                or len(variants) != len(report["cells"]) or len(baseline) != len(live["cells"])):
            raise ValueError("incomplete or duplicate registry method IDs")
        slots = {f"{build}@{allocation}": (build, allocation)
                 for build, allocation in product(CAPABILITIES, threads)}
        issues = []
        for method, row in variants.items():
            try:
                compare = baseline[method]
                metadata = ("scenario", "operation", "catalog_id", "catalog_ids")
                if any(row.get(key) != compare.get(key, [] if key == "catalog_ids" else None)
                       for key in metadata):
                    raise ValueError("scenario or catalog mapping differs from the live registry receipt")
                for array in row["scenario"]["inputs"].values():
                    read_output(path.parent, array)
                operands = row["operands"]
                if operands.keys() != slots.keys():
                    raise ValueError("incomplete or extra build/allocation slots")
                mask = row["operation"] == "mask"
                for key, item in operands.items():
                    build, allocation = slots[key]
                    if (item.get("status") != "measured" or item.get("backend") != NATIVE
                            or item.get("kind") != "pls4all_binding" or item.get("build_slot") != build
                            or item.get("requested_threads") != allocation):
                        raise ValueError(f"{key}: missing measured variant build/allocation")
                    if measurement == "ci" and item.get("timing") is not None:
                        raise ValueError(f"{key}: CI timing must be omitted")
                    raw = {"libp4a_build": build, "algorithm": method, "versions": item["versions"]}
                    message = verify_provenance(raw, revision, binaries)
                    if message:
                        raise ValueError(f"{key}: {message}")
                    if mask and math.prod(item["output"]["shape"]) != row["scenario"]["features"]:
                        raise ValueError(f"{key}: mask does not describe the input feature space")
                if (row.get("portable_output_matches_registry") is not True
                        or not portable_matches_registry(operands[BASELINE], compare, revision, binaries)):
                    raise ValueError("portable output or build differs from the live registry receipt")
                expected = [compare_to_portable(path.parent, key, operands, mask)
                            for key in slots if key != BASELINE]
                if not matching_edges(row["same_input_native_build_parity"], expected):
                    raise ValueError("same-input native build comparisons are incomplete or fail replay")
                reference = row.get("canonical_reference_operand")
                canonical = canonical_policy(compare, registry.parent, declared.get(method, {}))
                expected = []
                if canonical is not None:
                    name, policy, source_operand = canonical
                    if reference != {**source_operand, "timing": None}:
                        raise ValueError("canonical reference operand differs from the live registry receipt")
                    expected = canonical_edges(path.parent, operands, name, policy, reference["output"])
                elif reference is not None:
                    raise ValueError("undeclared canonical reference operand")
                if not matching_edges(row["canonical_reference_comparisons"], expected):
                    raise ValueError("canonical reference comparisons are incomplete or fail replay")
                if row.get("status") != "pass":
                    raise ValueError("variant operation did not pass")
            except (OSError, KeyError, TypeError, ValueError) as error:
                issues.append(f"{method}: {error}")
        if report.get("status") != "pass":
            issues.append("variant matrix did not pass")
        return issues
    except (OSError, KeyError, TypeError, ValueError) as error:
        return [str(error)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", nargs="+", type=int, default=list(THREADS))
    parser.add_argument("--binary", action="append", default=[], metavar="BUILD=PATH",
                        help="override a build's shared library path")
    args = parser.parse_args()
    threads = set(args.threads)
    if 1 not in threads or min(threads) < 1:
        parser.error("--threads must include the portable baseline allocation 1")
    paths = {build: Path(LIBP4A_BUILDS[build]) / "libn4m.so" for build in CAPABILITIES}
    for entry in args.binary:
        slot, separator, path = entry.partition("=")
        if not separator or slot not in paths or not path:
            parser.error(f"invalid --binary value: {entry}")
        paths[slot] = Path(path)
    if not args.csv.is_file():
        parser.error("variant CSV does not exist")
    try:
        binaries = {name: digest(path.read_bytes()) for name, path in paths.items()}
        report = export(load_existing_records(args.csv), args.registry, args.data_dir, args.out, binaries, threads)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    (args.out / ARTIFACT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    count = sum(cell["status"] == "pass" for cell in report["cells"])
    print(f"{count}/{len(report['cells'])} operations passed the CPU build matrix")
    return int(report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
