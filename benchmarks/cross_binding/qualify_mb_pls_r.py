"""Compare MB-PLS profiles on disjoint prediction rows using live R packages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pls4all
from pls4all._ffi import lib

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.cross_binding.qualify_predict import digest, store_array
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


def timing(started: int, measurement_source: str) -> dict | None:
    if measurement_source == "ci":
        return None
    return {"unit": "ms", "value": (perf_counter_ns() - started) / 1e6,
            "scope": "fit and held-out prediction through the driver, including runtime startup",
            "statistic": "single", "sample_count": 1, "warmup_included": False}


def qualify(method, scenario: Scenario, n_blocks: int, out: Path, measurement_source: str) -> dict:
    x = generate(scenario)
    width = scenario.features
    scale = np.linspace(0.35, 4.0, width)
    offset = np.linspace(-4.0, 3.5, width)
    x["x_train"] = x["x_train"] * scale + offset
    x["x_eval"] = x["x_eval"] * scale + offset + 2.0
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
            "timing": timing(start, measurement_source), "output": store_array(out, predicted),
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
        elapsed = timing(start, measurement_source)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    host = execution_host()
    rows = []
    for key in METHODS:
        method = get_method(key)
        for n, p, blocks, q, distribution, seed in DESIGNS:
            for k in (1, 3):
                scenario = Scenario(f"{key}-{distribution}-seed{seed}-components{k}-v1",
                                    key, n, p, q, k, distribution, seed)
                rows.append(qualify(method, scenario, blocks, args.out, host["measurement_source"]))
    report = {"schema_version": 1, "release_sha": lib.n4m_get_git_revision().decode(),
              "profile": "mb-pls-r-heldout-v1", "host": host,
              "native_library_sha256": digest(Path(lib._name).read_bytes()), "cells": rows}
    (args.out / ARTIFACT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    passed = sum(row["status"] == "pass" for row in rows)
    print(f"{passed}/{len(rows)} MB-PLS held-out profiles passed")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
