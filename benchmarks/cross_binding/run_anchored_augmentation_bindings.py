# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure independent language executions of the current single-parent augmentation fixtures."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.pipeline_qualification import (
    MIXED_CALIBRATION,
    validate_mixed_calibration,
    write_json,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_archived_selection_hosts import native_manifest
from benchmarks.cross_binding.standalone_diagnostic_bindings import typed_host_outputs


def stage(args, available):
    fixtures, requests, plan = {}, [], []
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            method, scenario = scope["method"], scope["scenario"]
            if scope["operation"] != (
                "mixture" if args.mixture else "spectra"
            ) or not method.startswith("augmentation."):
                continue
            route = next(
                route for route in scope["routes"] if route["route"] == "methods"
            )
            declared_recipe = read_record(root, route["recipe"])
            steps = declared_recipe["pipeline"]
            if args.mixture:
                if steps[-1]["operator"] != "qualification_capture_mixed_calibration":
                    continue
            elif steps[-1]["operator"] != "qualification_capture_augmented_calibration":
                continue
            control, step, _ = steps
            dataset = read_record(root, route["dataset"])
            fit = dataset["fit"]
            label = f"{method}/{scenario}"
            x = np.asarray(fit["x"], dtype=np.dtype(fit["x_dtype"]))
            fit["x"] = x.tolist()
            arrays = {"X": x}
            params = dict(step["params"])
            sdk_params = dict(params)
            if args.mixture:
                sdk_params.pop("return_lineage")
                arrays["y"] = np.asarray(fit["y"], dtype=np.float64).reshape(len(x), 1)
            entry = available[method]
            if entry["inputs"].get("axis", "none") != "none":
                arrays["axis"] = np.asarray(fit["axis"], dtype=np.float64)
            cell = {
                "method": method,
                "scenario": {"id": label, "parameters": params},
            }
            request, _ = hosts.write_array_request(
                args.out / "inputs", cell, entry, arrays
            )
            requests.append(
                {**request, "operation": "procedure" if args.mixture else "augment"}
            )
            directory = args.out / method / scenario
            directory.mkdir(parents=True)
            path, recipe = directory / "dataset.json", directory / "pipeline.json"
            write_json(path, dataset)
            write_json(
                recipe,
                {
                    "pipeline": [hosts.WASM_TERMINAL],
                    "sample_augmentation": [
                        {
                            "class": f"n4m:{method}",
                            "params": sdk_params,
                            **(
                                {
                                    "count": 1,
                                    "selection": "all",
                                    "variation_scope": "batch",
                                }
                                if args.mixture
                                else control["params"]
                            ),
                        }
                    ],
                },
            )
            plan.append({"id": label, "dataset": str(path), "recipe": str(recipe)})
            fixtures[label] = {
                "method": method,
                "scenario": scenario,
                "fixture_sha256": route["dataset"]["sha256"],
                "fit": fit,
                "inputs": dataset,
                "recipe": recipe,
                "dataset": path,
                "params": params,
                "declared_recipe": declared_recipe,
            }
    return fixtures, requests, plan


def output(fit, values, ids):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(ids), len(fit["axis"])):
        raise ValueError("The augmenter returned different calibration dimensions")
    return {
        "name": "spectra",
        "partition": "generated_calibration",
        "sample_ids": [f"{sample}::augmentation:1" for sample in ids],
        "origin_ids": ids,
        "origin_sample_indices": list(range(len(ids))),
        "axis": fit["axis"],
        "axis_unit": fit["axis_unit"],
        "dtype": values.dtype.name,
        "shape": list(values.shape),
        "values": values.tolist(),
        "y": fit["y"],
    }


def mixed_output(fixture, values, y, ids, parents, weights):
    fit = fixture["fit"]
    values = np.asarray(values, dtype=np.float64)
    out = {
        "name": "spectra",
        "partition": MIXED_CALIBRATION,
        "sample_ids": ids,
        "axis": fit["axis"],
        "axis_unit": fit["axis_unit"],
        "dtype": values.dtype.name,
        "shape": list(values.shape),
        "values": values.tolist(),
        "parent_ids": parents,
        "parent_weights": [[a, 1 - a] for a in weights],
        "y": np.asarray(y, dtype=np.float64).reshape(-1).tolist(),
    }
    validate_mixed_calibration(out, fixture["inputs"], fixture["method"])
    return out


def direct_mixture(fixture, measured):
    if measured is None:
        return "The binding produced no result"
    if measured["status"] != "ok":
        return measured["reason"]
    fields = {field["name"]: field["values"] for field in typed_host_outputs(measured)}
    ids = fixture["fit"]["sample_ids"]
    partners = fields["partner_indices"]
    if any(not 0 <= partner < len(ids) for partner in partners):
        raise ValueError(
            "The binding returned a mixture parent outside the calibration rows"
        )
    pairs = [
        [origin, ids[partner]] for origin, partner in zip(ids, partners, strict=True)
    ]
    weights = (
        np.asarray(fields["primary_weights"], dtype=np.float64).reshape(-1).tolist()
    )
    return mixed_output(
        fixture,
        fields["X"],
        fields["Y"],
        [f"{origin}::augmentation:1" for origin in ids],
        pairs,
        weights,
    )


def direct_rows(args, requests, available, fixtures, sdk_family=None):
    settings = vars(args) | {
        "timeout": 300,
        "node": str(args.node),
        "expect_wasm_sha256": args.wasm_sha,
    }
    families = [sdk_family] if sdk_family else args.family
    results = hosts.run_hosts(
        settings,
        args.out / (f"sdk-{sdk_family}" if sdk_family else "work"),
        requests,
        families,
        hosts.terminal_step(available),
    )
    for family, result in results.items():
        raw = {row["id"]: row for row in result["cases"]}
        for request in requests:
            fixture = fixtures[request["id"]]
            fit = fixture["fit"]
            measured = raw.get(request["id"])
            values = (
                direct_mixture(fixture, measured)
                if args.mixture
                else hosts.host_output(measured, hosts.output_path(request, family))
            )
            row = {
                key: fixture[key] for key in ("method", "scenario", "fixture_sha256")
            }
            row.update(
                mode="sdk" if sdk_family else "cli",
                binding_route=family.replace("-", "_"),
                build=args.build,
            )
            if isinstance(values, str):
                yield {**row, "status": "error", "reason": values}
            else:
                row.update(
                    status="ok",
                    output=values
                    if args.mixture
                    else output(fit, values, fit["sample_ids"]),
                    elapsed_ms=measured["elapsed_ms"],
                    timing_scope="Direct binding training augmentation",
                )
                if sdk_family:
                    recipe = hashlib.sha256(
                        Path(request["sdk_recipe"]).read_bytes()
                    ).hexdigest()
                    if recipe != measured["recipe_sha256"]:
                        raise ValueError(
                            f"{request['id']}: the SDK executed a different recipe"
                        )
                    api = (
                        "nirs4all::nirs4all_run"
                        if family == "r"
                        else "nirs4all.runHostPipeline"
                    )
                    row.update(
                        timing_scope="Public language SDK recipe and training augmentation",
                        sdk_execution={
                            "entry_point": api,
                            "recipe_format": "json",
                            "recipe_sha256": recipe,
                        },
                    )
                yield row


def wasm_rows(args, fixtures, plan):
    driver = (
        Path(__file__).with_name("qualification_drivers")
        / "anchored_augmentation_sdk.mjs"
    )
    path = args.out / "wasm-plan.json"
    write_json(path, plan)
    raw = subprocess.check_output(
        (args.node, driver, args.core_sdk, args.wasm_package / "index.js", path),
        timeout=600,
    )
    (args.out / "wasm-results.json").write_bytes(raw)
    report = json.loads(raw)
    if (
        report["runtime"]["methods_revision"] != args.revision
        or report["runtime"]["methodsWasmSha256"] != args.wasm_sha
    ):
        raise ValueError("Core WASM loaded different Methods bytes")
    for measured in report["results"]:
        yield spectral_sdk_row(args, fixtures[measured["id"]], measured, "js_wasm")


def spectral_sdk_row(args, fixture, measured, family):
    row = {key: fixture[key] for key in ("method", "scenario", "fixture_sha256")}
    row.update(
        mode="sdk", binding_route=family, build=args.build, status=measured["status"]
    )
    if measured["status"] != "ok":
        return {**row, "reason": measured["reason"]}
    recipe = hashlib.sha256(fixture["recipe"].read_bytes()).hexdigest()
    fit = fixture["fit"]
    if (
        recipe != measured["recipe_sha256"]
        or measured["axis"] != fit["axis"]
        or measured["axis_unit"] != fit["axis_unit"]
    ):
        raise ValueError(f"{measured['id']}: the SDK used a different recipe or axis")
    if not args.mixture and (
        np.asarray(measured["y"]).reshape(-1).tolist()
        != np.asarray(fit["y"]).reshape(-1).tolist()
    ):
        raise ValueError(f"{measured['id']}: the SDK changed the inherited targets")
    api = (
        "nirs4all.N4mRolePipeline.fitSpectra"
        if family == "js_wasm"
        else "nirs4all::N4mRolePipeline::fit_spectra"
    )
    lineage = measured["lineage"]
    out = (
        mixed_output(
            fixture,
            measured["values"],
            measured["y"],
            lineage["sampleIds"],
            lineage["parentIds"],
            lineage["primaryWeights"],
        )
        if args.mixture
        else output(fit, measured["values"], lineage["originIds"])
    )
    return {
        **row,
        "output": out,
        "elapsed_ms": measured["elapsed_ms"],
        "timing_scope": "Public Core fit and generated training rows",
        "sdk_execution": {
            "entry_point": api,
            "recipe_format": "json",
            "recipe_sha256": recipe,
        },
    }


def rust_rows(args, executable, family, fixtures):
    env = {key: value for key, value in os.environ.items() if key != "N4M_LIBRARY_PATH"}
    for label, fixture in fixtures.items():
        dataset, recipe = fixture["dataset"], fixture["recipe"]
        try:
            raw = subprocess.check_output(
                (
                    executable,
                    "--augmentation-recipe",
                    dataset,
                    recipe,
                    args.library,
                    args.revision,
                ),
                env=env,
                text=True,
                timeout=120,
                stderr=subprocess.PIPE,
            )
            record = json.loads(raw)
            if (
                record["library_sha256"] != args.library_sha
                or record["dataset_sha256"]
                != hashlib.sha256(dataset.read_bytes()).hexdigest()
            ):
                raise ValueError(f"{label}: Rust loaded a different library or dataset")
            recipe.with_name(f"{family}.result.json").write_text(raw)
            measured = {**record, "id": label, "status": "ok"}
        except subprocess.CalledProcessError as error:
            measured = {"id": label, "status": "error", "reason": error.stderr.strip()}
        yield spectral_sdk_row(args, fixture, measured, family)


def python_mixture_rows(args, fixtures):
    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_anchored_domain_fixtures import measure_mixture

    if Path(library_path()).resolve(strict=True) != args.library:
        raise ValueError("The Python mixture used a different native library")
    for fixture in fixtures.values():
        for mode in ("cli", "sdk"):
            measured, elapsed, receipt = measure_mixture(
                mode,
                fixture["scenario"],
                fixture["inputs"],
                fixture["declared_recipe"],
                "binding",
                None,
            )
            yield {
                **{
                    key: fixture[key]
                    for key in ("method", "scenario", "fixture_sha256")
                },
                "mode": mode,
                "binding_route": "python",
                "build": args.build,
                "status": "ok",
                "output": measured,
                "elapsed_ms": elapsed,
                "timing_scope": "Binding calibration mixture"
                if mode == "cli"
                else "Python SDK training augmentation",
                **receipt,
            }


def host_sdk_requests(args, fixtures, available, family):
    for label, fixture in fixtures.items():
        fit = fixture["fit"]
        method, params = fixture["method"], fixture["params"]
        arrays = {
            "X": np.asarray(fit["x"]),
            "y": np.asarray(fit["y"], dtype=np.float64).reshape(len(fit["x"]), -1),
        }
        entry = available[method]
        if entry["inputs"].get("axis", "none") != "none":
            arrays["axis"] = np.asarray(fit["axis"], dtype=np.float64)
        cell = {"method": method, "scenario": {"id": label, "parameters": params}}
        request, _ = hosts.write_array_request(
            args.out / f"inputs-{family}", cell, entry, arrays
        )
        recipe = fixture["recipe"].with_name(f"{family}.pipeline.json")
        if family == "r":
            step = {
                "method_id": method,
                "role": "augmenter",
                # The run always records the parents of a mixed row.
                "params": {k: v for k, v in params.items() if k != "return_lineage"},
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"},
            }
            if "axis" in arrays:
                step["fit_inputs"] = {"axis": {"source": True, "unit": fit["axis_unit"]}}
            write_json(recipe, {"steps": [step], "candidates": [{}]})
        else:
            write_json(recipe, {"pipeline": [{"operator": method, "params": params}]})
        yield {
            **request,
            "operation": "procedure" if args.mixture else "augment",
            "sdk_recipe": str(recipe),
            "axis_unit": fit["axis_unit"],
            **({"sdk_path": str(args.octave_sdk)} if family == "octave" else {}),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, action="append", type=Path)
    for name in (
        "out",
        "library",
        "node",
        "wasm-package",
        "octave-home",
        "octave-package",
        "r-library",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "core-sdk",
        "rust-linked",
        "rust-dynamic",
        "rust-sdk-linked",
        "rust-sdk-dynamic",
        "octave-sdk",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument(
        "--r-sdk", action="store_true", help="Use nirs4all installed in --r-library"
    )
    parser.add_argument(
        "--family", action="append", choices=("python", *hosts.ROUTES.values()), default=[]
    )
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", default="dev-release")
    parser.add_argument(
        "--mixture", action="store_true", help="Measure supervised two-parent mixtures"
    )
    parser.add_argument(
        "--python-mixture",
        action="store_true",
        help="Measure the Python CLI and SDK mixture",
    )
    args = parser.parse_args()
    if args.python_mixture and not args.mixture:
        parser.error("--python-mixture requires --mixture")
    args.library = args.library.resolve(strict=True)
    args.library_sha = hashlib.sha256(args.library.read_bytes()).hexdigest()
    args.wasm_sha = hashlib.sha256(
        (args.wasm_package / "n4m.wasm").read_bytes()
    ).hexdigest()
    args.out.mkdir(parents=True)
    available = native_manifest(args.library)
    fixtures, requests, plan = stage(args, available)
    observations = []
    if args.family:
        observations.extend(direct_rows(args, requests, available, fixtures))
    if args.core_sdk:
        observations.extend(wasm_rows(args, fixtures, plan))
    if args.python_mixture:
        observations.extend(python_mixture_rows(args, fixtures))
    for family, executable in (
        ("rust_linked", args.rust_sdk_linked),
        ("rust_dynamic", args.rust_sdk_dynamic),
    ):
        if executable:
            observations.extend(rust_rows(args, executable, family, fixtures))
    for family, enabled in (("r", args.r_sdk), ("octave", args.octave_sdk)):
        if enabled:
            jobs = list(host_sdk_requests(args, fixtures, available, family))
            observations.extend(
                direct_rows(args, jobs, available, fixtures, sdk_family=family)
            )
    write_json(args.out / "summary.json", {"observations": observations})


if __name__ == "__main__":
    main()
