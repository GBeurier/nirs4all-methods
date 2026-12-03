"""Compare MB-PLS profiles on disjoint prediction rows using live R packages."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import (
    R_PACKAGE_VERSIONS,
    get_method,
    iter_reference_factories,
    reference_id,
)

ARTIFACT = "mb-pls-r-heldout-evidence-v1.json"
CATALOG_ID = "models.multiblock.mb_pls"
METHODS = ("mb_pls", "mb_pls_standardized_simpls")
DESIGNS = ((80, 61, 3, 1, "normal", 612), (73, 31, 3, 2, "student_t", 2953),
           (60, 10, 1, 1, "bounded_uniform", 9811))


def timing(started: int, measurement_source: str, scope: str) -> dict | None:
    if measurement_source == "ci":
        return None
    return {"unit": "ms", "value": (perf_counter_ns() - started) / 1e6,
            "scope": scope,
            "statistic": "single", "sample_count": 1, "warmup_included": False}


def scenarios():
    for key in METHODS:
        for n, p, blocks, q, distribution, seed in DESIGNS:
            for k in (1, 3):
                yield Scenario(f"{key}-{distribution}-seed{seed}-components{k}-v1",
                               key, n, p, q, k, distribution, seed), blocks


def paired_data(scenario: Scenario) -> dict[str, np.ndarray]:
    x = generate(scenario)
    width = scenario.features
    scale = np.linspace(0.35, 4.0, width)
    offset = np.linspace(-4.0, 3.5, width)
    x["x_train"] = x["x_train"] * scale + offset
    x["x_eval"] = x["x_eval"] * scale + offset + 2.0
    return x


def qualify(method, scenario: Scenario, n_blocks: int, out: Path, measurement_source: str) -> dict:
    import pls4all
    from pls4all._ffi import lib

    x = paired_data(scenario)
    params = {"n_components": scenario.components, "n_blocks": n_blocks,
              "standardized": method.cell_params["standardized"]}
    operands = {}
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        start = perf_counter_ns()
        with method.pls4all_fn(ctx, cfg, x["x_train"], x["y_train"], **params) as fit:
            predicted = x["x_eval"] @ fit.matrix("coefficients") + fit.matrix("intercept")
        operands["registry_pls4all"] = {
            "status": "measured", "language": "Python", "kind": "pls4all_binding",
            "build_slot": "dev-release", "requested_threads": 1,
            "versions": {"libn4m": lib.n4m_get_version_string().decode()},
            "timing": timing(start, measurement_source, "Fit and held-out prediction in a loaded Methods binding"),
            "output": store_array(out, predicted),
        }
    comparisons = []
    canonical = None
    for index, (role, factory) in enumerate(iter_reference_factories(method)):
        reference = factory(**params)
        backend = "ref_" + reference_id(reference.library_name, reference.language)
        if index == 0:
            canonical = backend
        start = perf_counter_ns()
        reference.fit(x["x_train"], x["y_train"])
        expected = reference.predict(x["x_eval"])
        scope = ("Fit and held-out prediction through Rscript, including process startup and I/O"
                 if reference.language == "R" else "Fit and held-out prediction in a loaded Python driver")
        elapsed = timing(start, measurement_source, scope)
        package_version = reference.library_version
        runtime = None
        if reference.language == "R":
            package_version = R_PACKAGE_VERSIONS[reference.library_name.lower()]
            runtime = "R " + R_PACKAGE_VERSIONS["base"]
        result = reference_parity(predicted, expected, method.rmse_rel_tol)
        operands[backend] = {
            "status": "measured", "kind": "external", "language": reference.language,
            "version": package_version, "timing": elapsed, "output": store_array(out, expected),
            "versions": {"reference_library": reference.library_name, "reference_role": role,
                         "reference_profile": reference.profile_label, "runtime": runtime},
        }
        comparisons.append({
            "left": "registry_pls4all", "right": backend, "metric": "rmse_rel",
            "value": result.rmse_rel, "rmse_abs": result.rmse_abs,
            "direction": "lower_is_better", "tolerance": method.rmse_rel_tol if index == 0 else None,
            "status": ("pass" if result.ok else "divergence") if index == 0 else "related_comparison",
            "reason": reference.notes,
        })
    return {"method": method.name, "catalog_id": CATALOG_ID, "operation": "fit_predict",
            "scenario": {"id": scenario.id, "profile_label": method.profile_label,
                         "rows": scenario.train_rows, "features": scenario.features, "seed": scenario.seed,
                         "parameters": params, "distribution": scenario.distribution,
                         "fit_scope": "disjoint calibration and prediction rows",
                         "inputs": {name: store_array(out, value) for name, value in x.items()}},
            "status": comparisons[0]["status"], "canonical_reference": canonical,
            "operands": operands, "comparisons": comparisons}


def verify(path: Path, revision: str, native_sha: str | None) -> list[str]:
    """Replay both MB-PLS profiles and each measured R/Python comparator."""
    try:
        data = json.loads(path.read_bytes())
        if (data.get("schema_version") != 1 or data.get("profile") != "mb-pls-r-heldout-v1"
                or data.get("release_sha") != revision or data.get("source_dirty") is not False
                or not native_sha or data.get("native_library_sha256") != native_sha):
            raise ValueError("required clean source revision and portable native digest")
        expected = {scenario.id: (scenario, blocks) for scenario, blocks in scenarios()}
        actual = {row["scenario"]["id"]: row for row in data["cells"]}
        if actual.keys() != expected.keys() or len(actual) != len(data["cells"]):
            raise ValueError("missing or duplicate held-out scenarios")
        metadata = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
        for ident, (scenario, n_blocks) in expected.items():
            row = actual[ident]
            method = get_method(scenario.method)
            inputs = paired_data(scenario)
            case = row["scenario"]
            declared = {"ref_" + info["id"]: info for info in metadata[method.name].values()}
            reference = next(backend for backend, info in declared.items()
                             if info.get("comparison") != "diagnostic")
            params = {"n_components": scenario.components, "n_blocks": n_blocks,
                      "standardized": method.cell_params["standardized"]}
            if (row["method"] != method.name or row["catalog_id"] != CATALOG_ID or row["operation"] != "fit_predict"
                    or row["canonical_reference"] != reference or row["status"] != "pass"
                    or case["parameters"] != params or case["inputs"].keys() != inputs.keys()
                    or any(not np.allclose(read_output(path.parent, case["inputs"][key]), value,
                                           rtol=1e-13, atol=1e-12) for key, value in inputs.items())):
                raise ValueError(f"{ident}: held-out input or profile mismatch")
            native_key = "registry_pls4all"
            operands = row["operands"]
            if operands.keys() != (declared.keys() | {native_key}):
                raise ValueError(f"{ident}: missing declared independent operands")
            comparisons = {edge["right"]: edge for edge in row["comparisons"]}
            if comparisons.keys() != declared.keys() or len(comparisons) != len(row["comparisons"]):
                raise ValueError(f"{ident}: missing or duplicate comparator edges")
            native_output = read_output(path.parent, operands[native_key]["output"])
            if operands[native_key]["status"] != "measured" or native_output.shape != inputs["y_eval"].shape:
                raise ValueError(f"{ident}: missing native prediction or wrong held-out shape")
            for backend, info in declared.items():
                operand = operands[backend]
                versions = operand["versions"]
                edge = comparisons[backend]
                strict = backend == reference
                if (operand["status"] != "measured" or versions["reference_library"] != info["library"]
                        or operand["language"].lower() != info["language"].lower()
                        or operand["version"].replace("-", ".") != info["version"].replace("-", ".")
                        or (info["language"].lower() == "r" and versions["runtime"] != "R 4.3.3")
                        or edge["metric"] != "rmse_rel" or edge["left"] != native_key
                        or edge["status"] != ("pass" if strict else "related_comparison")
                        or edge["tolerance"] != (method.rmse_rel_tol if strict else None)):
                    raise ValueError(f"{ident}/{backend}: unqualified library, configuration or comparison")
                result = reference_parity(native_output, read_output(path.parent, operand["output"]), method.rmse_rel_tol)
                if (result.note or (strict and not result.ok)
                        or not math.isclose(edge["value"], result.rmse_rel, rel_tol=1e-13)
                        or not math.isclose(edge["rmse_abs"], result.rmse_abs, rel_tol=1e-13)):
                    raise ValueError(f"{ident}/{backend}: numerical comparison does not replay")
        return []
    except (OSError, KeyError, TypeError, ValueError, StopIteration) as error:
        return [str(error)]


def main() -> int:
    from pls4all._ffi import lib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    host = execution_host()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO))
    if lib.n4m_get_git_revision().decode() != revision:
        raise ValueError("The MB-PLS release profile requires a native build from this checkout")
    rows = [qualify(get_method(case.method), case, blocks, args.out, host["measurement_source"])
            for case, blocks in scenarios()]
    report = {"schema_version": 1, "release_sha": revision, "source_dirty": dirty,
              "profile": "mb-pls-r-heldout-v1", "host": host,
              "native_library_sha256": digest(Path(lib._name).read_bytes()), "cells": rows}
    (args.out / ARTIFACT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    passed = sum(row["status"] == "pass" for row in rows)
    print(f"{passed}/{len(rows)} MB-PLS held-out profiles passed")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
