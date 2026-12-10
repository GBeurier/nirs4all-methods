# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure Python selector alternatives directly and through nirs4all.run."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_reference_typed_fixtures import direct_selection
from benchmarks.cross_binding.run_selector_qualification import (
    alternative_versions,
    sdk_select,
    source_proof,
    true_shape_recipe,
)
from benchmarks.cross_binding.selector_library_evidence import (
    EXPECTED_VERSIONS,
    PYTHON_DEPENDENCIES,
    PYTHON_SOURCES,
    alternatives,
)
from benchmarks.parity_timing import registry


def verified_source(package: str) -> dict:
    proof = source_proof(package)
    if proof["dependencies"] != PYTHON_DEPENDENCIES:
        raise ValueError(f"{package}: dependency versions differ from the pinned profile")
    pin = PYTHON_SOURCES[package]
    if "revision" in pin:
        valid = (
            proof["origin"] == pin["origin"]
            and proof["revision"] == pin["revision"]
            and proof["checkout_clean"]
        )
    else:
        valid = proof["record_verified"]
    if not valid:
        raise ValueError(f"{package}: imported source does not match the declared release")
    return proof


def measure(root: Path, scope: dict, out: Path, proofs: dict) -> list:
    if scope["operation"] != "selection":
        return []
    routes = {route["route"]: route for route in scope["routes"]}
    if "reference" not in routes:
        return []
    native, reference = routes["methods"], routes["reference"]
    recipe = read_record(root, reference["recipe"])
    step = recipe["pipeline"][0]
    method, scenario = scope["method"], scope["scenario"]
    candidates = [
        (key, package, symbol, reason)
        for key, (package, symbol, language, reason) in alternatives(
            method, step["registry_id"]
        ).items()
        if language == "Python"
    ]
    if not candidates:
        return []
    data = read_record(root, native["dataset"])
    shape = (len(data["fit"]["x"]), len(data["fit"]["x"][0]))
    spec = registry.get_method(step["registry_id"])
    rows = []
    for key, package, symbol, reason in candidates:
        if package not in proofs:
            proofs[package] = verified_source(package)
        archived_route = routes.get(f"{package} SDK archive")
        if archived_route:
            if archived_route["dataset"]["sha256"] != native["dataset"]["sha256"]:
                raise ValueError(f"{scenario}: the alternative declares different input bytes")
            operand = read_record(root, archived_route["recipe"])
            params = operand["pipeline"][0]["params"]
        else:
            operand = {
                **recipe,
                "pipeline": [
                    {**step, "operator": symbol, "operand": "third_party", "alternative": key},
                    *recipe["pipeline"][1:],
                ],
            }
            operand, params = true_shape_recipe(
                operand, spec, SimpleNamespace(reference_parameters=step["params"]), shape
            )
        if (params["n_samples"], params["n_features"]) != shape:
            raise ValueError(f"{scenario}: the alternative declares a different fit shape")
        adapter = dict(spec.extra_references)[key](**params)
        versions = alternative_versions(package, "Python", adapter)
        if versions != EXPECTED_VERSIONS[key]:
            raise ValueError(f"{scenario}: {package} runtime differs from the declared profile")
        path = out / method / scenario / key
        path.mkdir(parents=True)
        write_json(path / "operand.json", operand)
        common = {
            "method": method,
            "scenario": scenario,
            "fixture_sha256": native["dataset"]["sha256"],
            "binding_route": "python",
            "build": "dev-release",
            "role": "third_party",
            "implementation": symbol,
            "status": "ok",
            "version": f"{package} {versions[package]} · Python {platform.python_version()}",
            "reference_provenance": proofs[package],
            "difference": reason,
        }
        started = perf_counter()
        direct = direct_selection(data, operand)
        direct_ms = (perf_counter() - started) * 1000
        result, receipt, sdk_ms = sdk_select(scenario, data, operand)
        if any(result[key] != direct[key] for key in ("sample_ids", "selected_columns", "values")):
            raise ValueError(f"{scenario}: {package} selected different values in the SDK")
        execution = receipt["sdk_execution"]
        (path / "pipeline.json").write_text(execution["recipe"], encoding="utf-8")
        rows.extend(
            [
                {
                    **common,
                    "mode": "cli",
                    "elapsed_ms": direct_ms,
                    "timing_scope": "Library fit and held-out projection",
                    "output": direct,
                },
                {
                    **common,
                    "mode": "sdk",
                    "elapsed_ms": sdk_ms,
                    "timing_scope": "Public nirs4all recipe fit and held-out projection",
                    "sdk_execution": execution,
                    "output": result,
                },
            ]
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    observations: list[dict] = []
    proofs: dict[str, dict] = {}
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            observations.extend(measure(root, scope, args.out, proofs))
    write_json(args.out / "summary.json", {"observations": observations})


if __name__ == "__main__":
    main()
