"""Export same-input CPU-build parity for every registry operation and allocation."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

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


def canonical_edges(row: dict, source: Path, out: Path, operands: dict, references: dict
                    ) -> tuple[list[dict], dict | None]:
    """Repeat exact accepted registry comparisons against the same foreign output."""
    name = row.get("canonical_reference")
    if not name or row.get("status") != "pass":
        return [], None
    reference = references.get("ref." + name.removeprefix("ref_"), {})
    if not reference or reference.get("comparison") == "diagnostic" or is_owner_reference(name, reference["library"]):
        return [], None
    reference_row = row["operands"].get(name, {})
    expected = reference_row.get("output")
    policy = next((edge for edge in row["comparisons"]
                   if edge["left"] == NATIVE and edge["right"] == name and edge["status"] == "pass"), None)
    if not expected or not policy or replay(source, row, policy)["status"] != "pass":
        raise ValueError(f"{row['method']}: canonical reference comparison does not replay")
    witness = store_array(out, read_output(source, expected))
    edges = [replay(out, {"operands": {name: {"output": witness}, key: item}}, {**policy, "left": key})
             for key, item in operands.items() if item["status"] == "measured"]
    return [{**edge, "tolerance": policy["tolerance"]} for edge in edges], {**reference_row, "output": witness}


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
        exact_edges, exact_reference = canonical_edges(row, registry.parent, out, operands,
                                                       declarations.get(method, {}))
        ok = (all(item["status"] == "measured" for item in operands.values())
              and all(edge["status"] == "pass" for edge in consistency + exact_edges))
        cells.append({"method": method, "catalog_id": row.get("catalog_id"),
                      "catalog_ids": row.get("catalog_ids", []), "operation": row["operation"],
                      "scenario": scenario, "status": "pass" if ok else "fail", "operands": operands,
                      "same_input_native_build_parity": consistency,
                      "canonical_reference_comparisons": exact_edges,
                      "canonical_reference_operand": exact_reference})
    return {"schema_version": 1, "profile": PROFILE, "release_sha": revision,
            "builds": binaries, "threads": sorted(threads), "native_baseline": BASELINE,
            "status": "pass" if all(cell["status"] == "pass" for cell in cells) else "fail", "cells": cells}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2])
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
