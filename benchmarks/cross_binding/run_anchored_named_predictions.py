# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure archived predictions that need a named input or missing-value policy."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_anchored_raw_diagnostics import read_anchors
from benchmarks.cross_binding.run_prediction_qualification import (
    WEIGHT_POLICY,
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
    sdk_predictions,
)

DRIVERS = Path(__file__).with_name("qualification_drivers")


def operand(record):
    return np.fromfile(record["path"], dtype="<f8").reshape(
        record["rows"], record["cols"]
    )


def binary(path, data):
    matrix = np.ascontiguousarray(data, dtype="<f8")
    values = matrix.tobytes()
    path.write_bytes(values)
    return {
        "path": str(path),
        "rows": matrix.shape[0],
        "cols": matrix.shape[1],
        "sha256": hashlib.sha256(values).hexdigest(),
    }


def stage(args):
    anchors = read_anchors(args.anchors)
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    jobs = []
    for cell in manifest["scenarios"]:
        method, scenario = cell["method"], cell["scenario"]
        if cell["operation"] not in (None, "prediction"):
            continue
        route = next(route for route in cell["routes"] if route["route"] == "methods")
        dataset = read_record(args.fixtures, route["dataset"])
        recipe = read_record(args.fixtures, route["recipe"])
        influence, domain = recipe.get("fit_influence"), dataset.get("target_domain")
        missing = recipe.get("na_policy") == "ignore"
        if not (influence or domain is not None or missing):
            continue
        fixture = route["dataset"]["sha256"]
        measured = anchors.get((method, scenario, fixture), {})
        if not {"cli", "sdk"} <= measured.keys():
            raise ValueError(f"{scenario}: both portable C++ outputs are required")
        fit, query = dataset["fit"], dataset["evaluate"]
        effective, _ = materialize_prediction_dataset(scenario, dataset, recipe)
        arrays = prediction_fit_arrays(effective)
        named = {}
        if influence:
            if influence != WEIGHT_POLICY:
                raise ValueError(f"{scenario}: unknown sample influence policy")
            groups = fit["physical_sample_ids"]
            occurrences = Counter(groups)
            named["sample_weight"] = np.asarray(
                [1.0 / occurrences[group] for group in groups]
            )[:, None]
        if domain is not None:
            ids = domain["sample_ids"]
            if len(set(ids)) != len(ids) or set(ids) & set(
                fit["sample_ids"] + query["sample_ids"]
            ):
                raise ValueError(
                    f"{scenario}: the target-domain rows overlap calibration or evaluation"
                )
            named["X_target"] = np.asarray(domain["x"], dtype=np.float64)
        folder = args.out / method / scenario
        folder.mkdir(parents=True)
        pipeline = folder / "pipeline.json"
        params = recipe["pipeline"][-1]["params"]
        step = {"params": params}
        if args.family == "octave":
            step["operator"] = method
        else:
            step["class"] = f"n4m:{method}"
        write_json(pipeline, {"pipeline": [step]})
        jobs.append(
            {
                "id": f"{method}/{scenario}",
                "method": method,
                "scenario": scenario,
                "fixture_sha256": fixture,
                "params": params,
                "recipe": str(pipeline),
                "x": binary(folder / "x.f64le", arrays["x_train"]),
                "y": binary(folder / "y.f64le", arrays["y_train"]),
                "query": binary(folder / "query.f64le", arrays["x_eval"]),
                "fit_ids": fit["sample_ids"],
                "query_ids": query["sample_ids"],
                "named": {
                    key: binary(folder / f"{key}.f64le", value)
                    for key, value in named.items()
                },
                **(
                    {
                        "dataset_record": route["dataset"],
                        "recipe_record": route["recipe"],
                    }
                    if args.family == "python"
                    else {}
                ),
            }
        )
    return jobs


def observe(args, job, row, mode):
    result = {key: job[key] for key in ("method", "scenario", "fixture_sha256")}
    result.update(
        mode=mode, binding_route=args.family, build=args.build, status=row["status"]
    )
    if job["id"] != row["id"]:
        raise ValueError(f"{job['id']}: {args.family} returned another fixture")
    if row["status"] != "ok":
        return {**result, "reason": row["reason"]}
    if row["fit_ids"] != job["fit_ids"] or row["query_ids"] != job["query_ids"]:
        raise ValueError(f"{job['id']}: the sample identities differ")
    values = np.asarray(row["values"], dtype=np.float64)
    if job["y"]["cols"] == 1 and values.ndim == 1:
        values = values[:, None]
    if (
        values.shape != (len(job["query_ids"]), job["y"]["cols"])
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{job['id']}: invalid predictions")
    result.update(
        elapsed_ms=row["elapsed_ms"],
        timing_scope=(
            "Public nirs4all recipe including calibration folds, refit and prediction"
            if args.family == "python" and mode == "sdk"
            else "Calibration fit and held-out prediction"
        ),
        output={"values": values.tolist(), "sample_ids": row["query_ids"]},
    )
    if mode == "sdk":
        digest = hashlib.sha256(Path(job["recipe"]).read_bytes()).hexdigest()
        if digest != row["recipe_sha256"]:
            raise ValueError(f"{job['id']}: the SDK read a different recipe")
        result["sdk_execution"] = {
            "entry_point": {
                "r": "nirs4all::nirs4all_fit_role_recipe / nirs4all_predict",
                "octave": "nirs4all.runHostPipeline",
                "js_wasm": "nirs4all.N4mRolePipeline.fit / predict",
                "rust_dynamic": "nirs4all::N4mRolePipeline::fit_recipe_with_inputs / predict",
                "rust_linked": "nirs4all::N4mRolePipeline::fit_recipe_with_inputs / predict",
                "python": "nirs4all.run",
            }[args.family],
            "recipe_format": "json",
            "recipe_sha256": digest,
        }
    return result


def rust_cli(args, jobs, library):
    from benchmarks.cross_binding import run_matched_direct_spectral_hosts as direct
    from benchmarks.cross_binding.run_archived_selection_hosts import native_manifest

    inventory = native_manifest(library)
    requests = []
    for job in jobs:
        arrays = {
            "X": operand(job["x"]),
            "y": operand(job["y"]),
            "X_eval": operand(job["query"]),
            **{name: operand(value) for name, value in job["named"].items()},
        }
        method = job["method"]
        cell = {
            "method": method,
            "scenario": {"id": job["id"], "parameters": job["params"]},
        }
        request, _ = direct.write_array_request(
            args.out / "cli-inputs", cell, inventory[method], arrays
        )
        requests.append({**request, "operation": "predict"})
    settings = {
        "library": library,
        "timeout": 300,
        "revision": args.revision,
        args.family: args.rust_cli,
    }
    family = args.family.replace("_", "-")
    evidence = direct.run_hosts(
        settings,
        args.out / "direct",
        requests,
        [family],
        direct.terminal_step(inventory),
    )
    observations = []
    for job, request, row in zip(
        jobs, requests, evidence[family]["cases"], strict=True
    ):
        if row["status"] != "ok":
            observations.append({**row, "status": "error"})
            continue
        path = direct.output_path(request, family)
        values = np.fromfile(path, dtype="<f8").reshape(row["rows"], row["cols"])
        observations.append(
            {
                **row,
                "fit_ids": job["fit_ids"],
                "query_ids": job["query_ids"],
                "values": values.tolist(),
            }
        )
    return observations


def python_predictions(args, job, mode):
    from n4m.roles import RolePipeline

    x, y, query = (operand(job[key]) for key in ("x", "y", "query"))
    fit = {name: operand(value) for name, value in job["named"].items()}
    if "sample_weight" in fit:
        fit["sample_weight"] = fit["sample_weight"].ravel()
    row = {
        "id": job["id"],
        "status": "ok",
        "fit_ids": job["fit_ids"],
        "query_ids": job["query_ids"],
    }
    if mode == "cli":
        started = perf_counter()
        model = RolePipeline.from_steps(
            [{"class": f"n4m:{job['method']}", "params": job["params"]}]
        )
        values = model.fit(x, y, **fit).predict(query)
        row.update(
            values=np.asarray(values).tolist(),
            elapsed_ms=(perf_counter() - started) * 1000,
        )
    else:
        dataset = read_record(args.fixtures, job["dataset_record"])
        recipe = read_record(args.fixtures, job["recipe_record"])
        result = sdk_predictions(
            job["scenario"],
            dataset,
            recipe,
            record_refit_inputs=True,
            require_recipe_file=True,
        )
        [predicted] = result["outputs"]
        if (
            predicted["sample_ids"] != job["query_ids"]
            or result["effective_input_sha256"]
            != prediction_fit_fingerprints(
                {
                    "x_train": x,
                    "y_train": y,
                    "x_eval": query,
                }
            )
            or (
                "sample_weight" in fit
                and not np.array_equal(
                    result["effective_refit_sample_weight"],
                    fit["sample_weight"],
                )
            )
        ):
            raise ValueError(
                f"{job['id']}: the Python SDK received different named prediction inputs"
            )
        execution = result["sdk_execution"]
        Path(job["recipe"]).write_text(execution["recipe"], encoding="utf-8")
        row.update(
            values=predicted["values"],
            elapsed_ms=result["elapsed_ms"],
            recipe_sha256=execution["recipe_sha256"],
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--anchors", required=True, action="append", type=Path)
    parser.add_argument("--build", required=True)
    parser.add_argument(
        "--family",
        choices=("python", "r", "octave", "js_wasm", "rust_dynamic", "rust_linked"),
        default="r",
    )
    for name in ("rscript", "r-libs", "octave", "octave-package", "octave-sdk"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--node", default="node")
    parser.add_argument("--core-wasm-dir", type=Path)
    parser.add_argument("--rust-cli", type=Path)
    parser.add_argument("--rust-driver", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    if args.family == "r" and not all((args.rscript, args.r_libs)):
        parser.error("--rscript and --r-libs are required for R")
    if args.family == "octave" and not all(
        (args.octave, args.octave_package, args.octave_sdk)
    ):
        parser.error(
            "--octave, --octave-package and --octave-sdk are required for Octave"
        )
    if args.family == "js_wasm" and not args.core_wasm_dir:
        parser.error("--core-wasm-dir is required for JS/WASM")
    if args.family.startswith("rust_") and not all(
        (args.rust_cli, args.rust_driver, args.revision)
    ):
        parser.error("--rust-cli, --rust-driver and --revision are required for Rust")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    jobs = stage(args)
    request = args.out / "request.json"
    write_json(request, jobs)
    library = args.native_library.resolve(strict=True)
    rows = []
    for mode in ("cli", "sdk"):
        response = args.out / f"{mode}.json"
        if args.family == "python":
            from n4m._ffi import library_path

            if Path(library_path()).resolve(strict=True) != library:
                raise ValueError("Python loaded another runtime")
            for job in jobs:
                rows.append(
                    observe(args, job, python_predictions(args, job, mode), mode)
                )
            continue
        if args.family.startswith("rust_"):
            if mode == "cli":
                data = rust_cli(args, jobs, library)
            else:
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if key != "N4M_LIBRARY_PATH"
                }
                report = json.loads(
                    subprocess.check_output(
                        [
                            args.rust_driver,
                            "--named-predictions",
                            request,
                            library,
                            args.revision,
                        ],
                        env=env,
                    )
                )
                if (
                    report["linkage"] != args.family.removeprefix("rust_")
                    or report["library_sha256"]
                    != hashlib.sha256(library.read_bytes()).hexdigest()
                ):
                    raise ValueError(f"{args.family} loaded another runtime")
                data = report["rows"]
            rows.extend(
                observe(args, job, row, mode)
                for job, row in zip(jobs, data, strict=True)
            )
            continue
        if args.family == "r":
            command = [
                args.rscript,
                "--vanilla",
                DRIVERS / "r_named_predictions.R",
                mode,
                request,
                response,
            ]
            env = os.environ | {"LD_PRELOAD": str(library), "R_LIBS": args.r_libs}
        elif args.family == "octave":
            command = [
                args.octave,
                "--quiet",
                "--norc",
                "--eval",
                "octave_named_predictions(getenv('N4M_MODE'), getenv('N4M_REQUEST'), getenv('N4M_RESPONSE'))",
            ]
            env = os.environ | {
                "OCTAVE_PATH": os.pathsep.join(
                    map(str, (DRIVERS, args.octave_package, args.octave_sdk))
                ),
                "N4M_MODE": mode,
                "N4M_REQUEST": str(request),
                "N4M_RESPONSE": str(response),
            }
        else:
            core = args.core_wasm_dir.resolve(strict=True)
            methods = core / "node_modules/@nirs4all/methods/dist"
            command = [
                args.node,
                DRIVERS / "wasm_named_predictions.mjs",
                mode,
                request,
                response,
                methods,
                core / "src/index.js",
            ]
            env = None
        subprocess.run(command, env=env, check=True)
        data = json.loads(response.read_bytes())
        if args.family == "js_wasm":
            digest = hashlib.sha256((methods / "n4m.wasm").read_bytes()).hexdigest()
            if data["wasm_sha256"] != digest:
                raise ValueError(f"{mode} did not load the requested WASM binary")
        elif {Path(path).resolve() for path in data["libraries"]} != {library}:
            raise ValueError(
                f"{args.family} {mode} did not load the requested native library"
            )
        rows.extend(
            observe(args, job, row, mode)
            for job, row in zip(jobs, data["rows"], strict=True)
        )
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
