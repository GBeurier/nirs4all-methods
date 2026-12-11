# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Time matched direct CLI operations after loading packages and fixture records."""

import argparse
import gzip
import json
import os
import subprocess
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_prediction_qualification import (
    materialize_prediction_dataset,
    prediction_fit_arrays,
    sdk_model,
)
from benchmarks.cross_binding.run_reference_r_fixtures import DRIVER
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

SCHEMA = "nirs4all-methods.reference-cli-timings.v1"
SAMPLES = 3
ARCHIVED_AXIS_NOTES = {
    "Portable C++ output axis": "Declared held-out axis",
    "Declared calibration axis": "Recorded calibration axis",
}


def digest(output):
    return sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()


def scope_key(scope):
    return scope["method"], scope["scenario"], scope["fixture_sha256"]


def native_predict(args, method, params, x, y, query, **extra):
    options = dict(params)
    for param, argument in (
        ("blocks", "block_sizes"),
        ("feature_groups", "feature_groups"),
    ):
        if param in options:
            extra[argument] = np.asarray(options.pop(param))
    return probe_transform(
        args.probe,
        args.library,
        args.revision,
        args.version,
        method,
        options,
        x,
        query,
        y,
        None,
        False,
        role="predict",
        threads=1,
        **extra,
    )


def native_r(args, job):
    x, y, query = (np.array(job[key], dtype=np.float64) for key in ("x", "y", "query"))
    parts = [
        (np.array(fold["train"]) - 1, np.array(fold["validation"]) - 1)
        for fold in job["folds"]
    ]
    method = job["method"]
    params = job["method_options"]["parameters"]
    values, elapsed = native_predict(args, method, params, x, y, query)
    folds = []
    for train, validation in parts:
        scores, fold_ms = native_predict(
            args, method, params, x[train], y[train], x[validation]
        )
        elapsed += fold_ms
        folds.append(
            {
                "sample_ids": [job["fit_ids"][i] for i in validation],
                "values": scores.tolist(),
            }
        )
    return {
        "values": values.tolist(),
        "sample_ids": job["query_ids"],
        "folds": folds,
    }, elapsed


def r_references(args, jobs, library_digest):
    with TemporaryDirectory(prefix="n4m-cli-timing-") as directory:
        requests, output = (
            Path(directory) / name for name in ("jobs.json", "output.json")
        )
        requests.write_text(
            json.dumps(
                [
                    {**job, "id": f"{job['id']}/{trial}"}
                    for trial in range(SAMPLES + 1)
                    for job in jobs
                ]
            )
        )
        env = {
            **os.environ,
            "LD_PRELOAD": str(args.library),
            "N4M_ANCHORED_LIBRARY_SHA256": library_digest,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        subprocess.run(
            [
                args.rscript,
                "--vanilla",
                str(DRIVER),
                "cli-timing",
                str(requests),
                str(output),
            ],
            check=True,
            env=env,
        )
        return json.loads(output.read_bytes())


def python_run(args, key, fixture):
    method, scenario, _ = key
    root, case = fixture
    routes = {route["route"]: route for route in case["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    binding = read_record(root, routes["methods"]["recipe"])
    reference = read_record(root, routes["reference"]["recipe"])
    if binding.get("fit_influence") or case["operation"] not in (None, "prediction"):
        raise ValueError("This timing profile requires a standalone prediction refit")
    native_learner, reference_learner = (
        recipe["pipeline"][-1] for recipe in (binding, reference)
    )
    if not native_learner["operator"].startswith("n4m.roles."):
        raise ValueError("This timing profile requires a native prediction role")
    data, _ = materialize_prediction_dataset(scenario, inputs, binding)
    x, y, query = prediction_fit_arrays(data).values()
    target = (
        np.asarray(inputs["target_domain"]["x"], dtype=np.float64)
        if binding.get("target_domain")
        else None
    )
    ids = inputs["evaluate"]["sample_ids"]
    fit = {"X_target": target} if target is not None else {}

    def native():
        return native_predict(
            args, method, native_learner["params"], x, y, query, target_domain=target
        )

    def external():
        start = perf_counter()
        estimator = sdk_model(reference_learner)
        values = np.asarray(estimator.fit(x, y, **fit).predict(query)).reshape(
            len(ids), -1
        )
        return values, (perf_counter() - start) * 1000

    measurements = {"native": [], "reference": []}
    for trial in range(SAMPLES + 1):
        order = (("native", native), ("reference", external))
        for arm, run in order[::-1] if trial % 2 else order:
            values, elapsed = run()
            measurements[arm].append(
                ({"sample_ids": ids, "values": values.tolist()}, elapsed)
            )
    return measurements


def typed_run(fixture, reference):
    from benchmarks.cross_binding.run_reference_typed_fixtures import DIRECT, operands

    root, case = fixture
    inputs, recipes = operands(case, root)
    operation = case["operation"]
    if operation in DIRECT:
        direct = DIRECT[operation]
    elif operation == "spectra":
        from benchmarks.cross_binding.run_domain_cli_pairs import direct as project

        def direct(data, recipe):
            return project(data, recipe)[0]
    elif operation == "multiblock":
        from benchmarks.cross_binding.run_anchored_domain_fixtures import (
            measure_observation,
        )

        recipes["reference"]["pipeline"][0]["operator"] = reference["implementation"]

        def direct(data, recipe):
            return measure_observation(
                "cli", case["scenario"], data, recipe, None, None
            )[0]
    elif operation == "mixture":
        from benchmarks.cross_binding.run_mixture_cli_pairs import direct as mix

        def direct(data, recipe):
            return mix(
                case["scenario"], data, recipe, reference=recipe is recipes["reference"]
            )[0]
    else:
        raise ValueError(f"No direct CLI timing route for {operation}")
    operations = {"native": recipes["methods"], "reference": recipes["reference"]}
    measurements = {arm: [] for arm in operations}
    for trial in range(SAMPLES + 1):
        order = list(operations)
        for arm in order[::-1] if trial % 2 else order:
            started = perf_counter()
            result = direct(inputs, operations[arm])
            measurements[arm].append((result, (perf_counter() - started) * 1000))
    return measurements


def spectral_run(args, fixture):
    from benchmarks.cross_binding.run_anchored_spectral_fixtures import (
        native_augmentation,
        native_transform,
    )
    from benchmarks.cross_binding.run_augmentation_qualification import (
        CAPTURE,
        direct_augmentation,
    )
    from benchmarks.cross_binding.run_reference_transform_fixtures import (
        direct_transform,
        operands,
    )

    root, case = fixture
    inputs, recipes = operands(case, root)
    augmentation = recipes["methods"]["pipeline"][-1]["operator"] == CAPTURE
    native = native_augmentation if augmentation else native_transform
    build = {
        "probe": args.probe,
        "library_path": args.library,
        "env": os.environ.copy(),
        "metadata": {
            "library_revision": args.revision,
            "library_version": args.version,
            "effective_threads": 1,
        },
    }

    def reference():
        if augmentation:
            return direct_augmentation(case["scenario"], inputs, recipes["reference"])
        return direct_transform(inputs, recipes["reference"])

    measurements = {"native": [], "reference": []}
    for trial in range(SAMPLES + 1):
        order = ["native", "reference"]
        for arm in order[::-1] if trial % 2 else order:
            observed = (
                native(case, inputs, recipes["methods"], build, direct_only=True)
                if arm == "native"
                else reference()
            )
            measurements[arm].append(observed)
    return measurements


def timing_pair(scope, measurements, *, binding_language=None, operation=None):
    pair = {
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "samples": SAMPLES,
    }
    runs = {
        run["role"]: run
        for run in scope["runs"]
        if run["mode"] == "cli" and run["role"] in ("native", "reference")
    }
    for arm, trials in measurements.items():
        run = runs[arm]
        expected = run["output_sha256"]
        if len(trials) != SAMPLES + 1:
            raise ValueError(f"{arm} did not complete all timing trials")
        observed = {digest(output) for output, _ in trials}
        if observed != {expected}:
            normalized = {
                digest(
                    {
                        **output,
                        "axis_provenance": ARCHIVED_AXIS_NOTES[
                            output["axis_provenance"]
                        ],
                    }
                )
                for output, _ in trials
                if isinstance(output, dict)
                and output.get("axis_provenance") in ARCHIVED_AXIS_NOTES
            }
            if arm != "native" or len(observed) != 1 or normalized != {expected}:
                raise ValueError(
                    f"{arm} output differs from the archived CLI observation"
                )
            pair["native_observed_output"] = next(iter(observed))
            pair["matched_axis_note"] = ARCHIVED_AXIS_NOTES[
                trials[0][0]["axis_provenance"]
            ]
        pair[arm] = run["id"]
        pair[f"{arm}_output"] = run["output_sha256"]
        pair[f"{arm}_ms"] = median(elapsed for _, elapsed in trials[1:])
    if binding_language:
        pair["scope"] = f"Direct {binding_language} calls and typed output capture"
        pair["native_route"] = (
            f"Portable C++ through the {binding_language} C ABI binding"
        )
    elif operation:
        pair["scope"] = operation
    else:
        pair["scope"] = (
            "Fit and predict for each declared calibration fold and the held-out refit"
            if runs["reference"]["language"] == "R"
            else "Fit and predict for the held-out refit"
        )
    return pair


def r_typed_pairs(args, scopes, library_digest):
    from benchmarks.cross_binding.r_typed_reference import DRIVER as TYPED_DRIVER
    from benchmarks.cross_binding.rerun_reference_sdk_timings import (
        fixture_records,
        r_jobs,
        requests,
    )
    from benchmarks.cross_binding.run_reference_typed_fixtures import class_output

    items = []
    for key, scope in scopes.items():
        if scope["revision"] != args.revision:
            continue
        references = [
            r for r in scope["runs"] if r["mode"] == "sdk" and r["role"] == "reference"
        ]
        if len(references) == 1 and references[0]["language"].casefold() == "r":
            items.append((key, references[0], None, "r"))
    manifests = fixture_records(args.manifest)
    originals = requests(args.r_typed_request, lambda job: job["recipe"])
    with TemporaryDirectory(prefix="n4m-typed-cli-timing-") as directory:
        root = Path(directory)
        planned = list(r_jobs(items, manifests, originals, root))
        request, response = root / "jobs.json", root / "response.json"
        request.write_text(json.dumps([job for _, job in planned]))
        subprocess.run(
            [
                args.rscript,
                "--vanilla",
                str(TYPED_DRIVER),
                "paired-cli",
                str(request),
                str(response),
            ],
            check=True,
            env={
                **os.environ,
                "LD_PRELOAD": str(args.library),
                "N4M_ANCHORED_LIBRARY_SHA256": library_digest,
            },
        )
        observed = json.loads(response.read_bytes())
    for ((key, *_), job), result in zip(planned, observed, strict=True):
        try:
            if "error" in result:
                raise ValueError(result["error"])
            operation = job["operation"]
            ids = result["sample_ids"]
            if ids != job["fit_ids" if operation == "folds" else "query_ids"]:
                raise ValueError("the R command used different sample identities")
            directory, route = manifests[key]
            inputs = read_record(directory, route["dataset"])
            recipe = read_record(directory, route["recipe"])
            trials = {"native": [], "reference": []}
            for pair in result["pairs"]:
                for arm, observation in pair.items():
                    values = observation["values"]
                    if operation == "selection":
                        output = {
                            "name": "selected-spectra",
                            "sample_ids": ids,
                            **values,
                        }
                    elif operation == "folds":
                        output = [
                            {
                                "name": "fold-0",
                                "input_partition": "fit",
                                "sample_ids": ids,
                                "values": values,
                            }
                        ]
                    else:
                        field = recipe["pipeline"][-1]["observation"]
                        matrix = np.asarray(values)
                        output = class_output(
                            inputs, field, matrix, np.argmax(matrix, axis=1)
                        )
                    trials["native" if arm == "binding" else arm].append(
                        (output, observation["elapsed_ms"])
                    )
            yield key[0], timing_pair(scopes[key], trials, binding_language="R")
        except (ValueError, KeyError) as error:
            print(key[:2], "unpaired R timing", error, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "out", "probe", "library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-jobs", type=Path, action="append", default=[])
    parser.add_argument("--r-typed-request", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--python-method", action="append", default=[])
    parser.add_argument(
        "--python-spectra",
        action="store_true",
        help="Time direct Python spectral and augmentation fixtures",
    )
    parser.add_argument(
        "--python-predictions",
        action="store_true",
        help="Time all paired Python prediction fixtures",
    )
    parser.add_argument(
        "--typed", action="store_true", help="Time direct typed Python observations"
    )
    args = parser.parse_args()
    args.library = args.library.resolve()
    raw = args.campaign.read_bytes()
    scopes = {scope_key(s): s for s in json.loads(gzip.decompress(raw))["scopes"]}
    jobs = {
        scope_key(job): job
        for path in args.r_jobs
        for job in json.loads(path.read_bytes())
    }
    jobs = {key: job for key, job in jobs.items() if key in scopes}
    with args.library.open("rb") as stream:
        library_digest = file_digest(stream, "sha256").hexdigest()
    references = r_references(args, list(jobs.values()), library_digest) if jobs else {}
    result = defaultdict(list)
    if args.r_typed_request:
        for method, pair in r_typed_pairs(args, scopes, library_digest):
            result[method].append(pair)
    for key, job in jobs.items():
        try:
            if (
                Path(job["cpp"]["library"]).resolve() != args.library
                or job["cpp"]["revision"] != args.revision
            ):
                raise ValueError("the job names another native build")
            observations = []
            for trial in range(SAMPLES + 1):
                measured = references[f"{job['id']}/{trial}"]
                if "error" in measured:
                    raise ValueError(measured["error"])
                observation = measured["arms"]["reference"]
                [run] = [
                    r
                    for r in scopes[key]["runs"]
                    if r["mode"] == "cli" and r["role"] == "reference"
                ]
                if measured["runtime"]["reference_version"] != run["version"]:
                    raise ValueError("the reference version changed")
                output = {
                    "values": observation["values"],
                    "sample_ids": measured["query_ids"],
                    "folds": observation["folds"],
                }
                observations.append((output, observation["elapsed_ms"]))
            result[key[0]].append(
                timing_pair(
                    scopes[key],
                    {
                        "reference": observations,
                        "native": [native_r(args, job) for _ in range(SAMPLES + 1)],
                    },
                )
            )
        except (
            ValueError,
            KeyError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as error:
            print(key[:2], "unpaired", error, flush=True)
    if args.typed:
        from n4m._ffi import library_path

        if Path(library_path()).resolve() != args.library:
            raise ValueError("the Python binding loaded a different native library")
    for key, fixture in dict(fixtures(args.manifest)).items():
        if key not in scopes:
            continue
        scope = scopes[key]
        references = [
            r for r in scope["runs"] if r["mode"] == "cli" and r["role"] == "reference"
        ]
        if (
            len(references) != 1
            or references[0]["language"].casefold() != "python"
            or scope["revision"] != args.revision
        ):
            continue
        operation = fixture[1]["operation"]
        if key[0] in args.python_method or (
            args.python_predictions and operation in (None, "prediction")
        ):
            try:
                result[key[0]].append(
                    timing_pair(scope, python_run(args, key, fixture))
                )
            except (
                ArithmeticError,
                AttributeError,
                ImportError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                print(key[:2], "unpaired", error, flush=True)
        elif args.python_spectra and any(
            r["mode"] == "cli"
            and r["role"] == "native"
            and r["timing_scope"]
            in {
                "C++ calibration augmentation",
                "C++ estimator construction, fit and held-out transform",
            }
            for r in scope["runs"]
        ):
            try:
                label = (
                    "Calibration augmentation"
                    if key[0].startswith("augmentation.")
                    else "Calibration fit and held-out transform"
                )
                result[key[0]].append(
                    timing_pair(scope, spectral_run(args, fixture), operation=label)
                )
            except (
                ArithmeticError,
                AssertionError,
                AttributeError,
                ImportError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                print(key[:2], "unpaired spectral timing", error, flush=True)
        elif args.typed and operation in {
            "classification",
            "diagnostics",
            "folds",
            "retention",
            "selection",
            "spectra",
            "multiblock",
            "mixture",
        }:
            if operation in {"spectra", "multiblock", "mixture"} and all(
                row["timing_paired"]
                for row in scope["comparisons"]
                if row["mode"] == "cli" and row["right"] == references[0]["id"]
            ):
                continue
            try:
                result[key[0]].append(
                    timing_pair(
                        scope,
                        typed_run(fixture, references[0]),
                        binding_language="Python",
                    )
                )
            except (
                ArithmeticError,
                AttributeError,
                ImportError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                print(key[:2], "unpaired", error, flush=True)
    args.out.write_bytes(
        gzip.compress(
            (
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "campaign_sha256": sha256(raw).hexdigest(),
                        "native_library_sha256": library_digest,
                        "native_revision": args.revision,
                        "methods": {
                            method: pairs for method, pairs in result.items() if pairs
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
            mtime=0,
        )
    )
    print(
        sum(map(len, result.values())), "paired fixtures across", len(result), "methods"
    )


if __name__ == "__main__":
    main()
