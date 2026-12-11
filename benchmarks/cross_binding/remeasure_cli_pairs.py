# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Time matched direct CLI operations after loading packages and fixture records."""

import argparse
import gzip
import json
import os
import subprocess
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import diagnostic_operator_clock as operator_clock
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_prediction_qualification import (
    WEIGHT_POLICY,
    materialize_prediction_dataset,
    prediction_fit_arrays,
    sdk_model,
)
from benchmarks.cross_binding.run_reference_r_fixtures import DRIVER
from benchmarks.cross_binding.sdk_diagnostic_supplements import SIGNAL
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.validation_limits import BEADS_ID

SCHEMA = "nirs4all-methods.reference-cli-timings.v1"
SAMPLES = 3
# The archived Octave binding run that shares the reference driver's boundary.
OCTAVE_REFERENCE_SCOPE = "Declared calibration folds, full refit and prediction"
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
    if case["operation"] not in (None, "prediction") or binding.get(
        "fit_influence", WEIGHT_POLICY
    ) != WEIGHT_POLICY:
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
    weights = None
    if binding.get("fit_influence"):
        # Equal influence per physical sample, as in the archived CLI fixture run.
        groups = inputs["fit"]["physical_sample_ids"]
        occurrences = Counter(groups)
        weights = np.asarray([1.0 / occurrences[group] for group in groups])
        fit["sample_weight"] = weights

    def native():
        return native_predict(
            args,
            method,
            native_learner["params"],
            x,
            y,
            query,
            target_domain=target,
            sample_weights=weights,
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
    if case["method"] == SIGNAL:
        raise ValueError("The reference reads precomputed signal type and confidence values")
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


def diagnostic_operator_run(fixture, samples):
    """Alternate both arms and clock only their declared operator calls."""
    from benchmarks.cross_binding.diagnostic_operator_clock import OperatorClock
    from benchmarks.cross_binding.run_reference_typed_fixtures import (
        direct_diagnostic,
        operands,
    )

    root, case = fixture
    inputs, recipes = operands(case, root)
    operations = {"native": recipes["methods"], "reference": recipes["reference"]}
    measurements = {arm: [] for arm in operations}
    calls = {}
    for trial in range(samples + 1):
        order = list(operations)
        for arm in order[::-1] if trial % 2 else order:
            clock = OperatorClock()
            with clock.patch(case["method"], arm):
                result = direct_diagnostic(inputs, operations[arm])
            if not clock.calls:
                raise ValueError(f"{arm}: no declared operator call was clocked")
            if calls.setdefault(arm, clock.calls) != clock.calls:
                raise ValueError(f"{arm}: the trials made different operator calls")
            measurements[arm].append((result, clock.elapsed_ms))
    return measurements, calls


def diagnostic_profile_clocks(fixture, samples):
    """Measure the same diagnostic callables as the SDK profiler, outside the SDK."""
    from benchmarks.cross_binding.profile_sdk_operator_timing import (
        Clock,
        Unsupported,
        _arm_specs,
        instrumented,
    )
    from benchmarks.cross_binding.run_reference_typed_fixtures import (
        direct_diagnostic,
        operands,
    )

    root, case = fixture
    inputs, recipes = operands(case, root)
    operations = {"binding": recipes["methods"], "reference": recipes["reference"]}
    _, specs = _arm_specs(case["method"], "diagnostics", case["scenario"], inputs, operations)
    measurements = {"native": [], "reference": []}
    calls = {}
    for trial in range(samples + 1):
        order = list(operations)
        for arm in order[::-1] if trial % 2 else order:
            clock = Clock()
            with instrumented(clock, specs[arm]):
                output = direct_diagnostic(inputs, operations[arm])
            if clock.precomputed or clock.spawned:
                raise Unsupported(f"{arm}: no isolated direct operator execution")
            timings = [
                elapsed
                for name, records in clock.calls.items()
                if name.startswith("operator.")
                for elapsed, _ in records
            ]
            role = "native" if arm == "binding" else arm
            if not timings or calls.setdefault(role, len(timings)) != len(timings):
                raise ValueError(f"{arm}: no stable operator call pattern")
            measurements[role].append((output, sum(timings)))
    return measurements, calls


def r_survival_pairs(args, scopes, library_digest):
    """Pair the R binding of PLS-Cox with the stock R reference in one R process."""
    from benchmarks.cross_binding.rerun_reference_sdk_timings import (
        cox_jobs,
        fixture_records,
    )
    from benchmarks.cross_binding.run_reference_typed_fixtures import (
        direct_diagnostic,
        operands,
    )

    items = []
    for key, scope in scopes.items():
        references = [
            run
            for run in scope["runs"]
            if run["mode"] == "sdk" and run["role"] == "reference"
        ]
        if (
            key[0] == "models.heads.pls_cox"
            and scope["revision"] == args.revision
            and len(references) == 1
            and references[0]["language"] == "R"
        ):
            items.append((key, references[0], None, "r"))
    manifests = fixture_records(args.manifest)
    cases = dict(fixtures(args.manifest))
    with TemporaryDirectory(prefix="n4m-survival-cli-timing-") as directory:
        root = Path(directory)
        planned = list(cox_jobs(items, manifests, args.cox_recipe, root))
        request, response = root / "jobs.json", root / "response.json"
        request.write_text(json.dumps([job for _, job in planned]))
        subprocess.run(
            [
                args.rscript,
                "--vanilla",
                str(DRIVER.with_name("r_split_class_reference.R")),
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
            ids = result["sample_ids"]
            if ids != job["query_ids"]:
                raise ValueError("the R command used different sample identities")
            # The archived C++ observation carries the typed diagnostic fields;
            # the R binding values replace the risk values of that envelope.
            root, case = cases[key]
            inputs, recipes = operands(case, root)
            template = direct_diagnostic(inputs, recipes["methods"])
            trials = {"native": [], "reference": []}
            for pair in result["pairs"]:
                for arm, observation in pair.items():
                    values = [float(value) for value in observation["values"]]
                    if arm == "binding":
                        output = {
                            **template,
                            "fields": {
                                "linear_risk": {
                                    **template["fields"]["linear_risk"],
                                    "values": values,
                                }
                            },
                        }
                        trials["native"].append((output, observation["elapsed_ms"]))
                    else:
                        output = {"linear_risk": values, "sample_ids": ids}
                        trials["reference"].append((output, observation["elapsed_ms"]))
            pair = timing_pair(
                scopes[key],
                trials,
                operation="R calibration fit and held-out risk prediction through direct R calls",
            )
            pair["native_route"] = "Portable C++ through the R C ABI binding"
            yield key[0], pair
        except (ValueError, KeyError) as error:
            print(key[:2], "unpaired R survival timing", error, flush=True)


def octave_operands(job):
    """Read the exact binary64 operands the Octave command received."""
    raw = np.fromfile(job["input_path"], dtype="<f8")
    shapes = [job[name] for name in ("x_shape", "y_shape", "query_shape")]
    arrays, cursor = [], 0
    for rows, columns in shapes:
        # Row-major matrices; Octave reads them as transposed column-major blocks.
        arrays.append(raw[cursor : cursor + rows * columns].reshape(rows, columns))
        cursor += rows * columns
    return arrays


def octave_pairs(args, scopes, library_digest):
    """Pair the portable C++ estimator with the authored Octave reference.

    Both arms fit every declared calibration fold and the full refit on the
    same binary64 operands. The C++ arm is clocked inside the pinned estimator
    probe, the Octave arm inside Octave, so process startup, operand transfer
    and output encoding stay outside both clocks. The Octave Methods binding
    runs beside the reference as a witness of the fold predictions.
    """
    jobs = [
        job
        for path in args.octave_request
        for job in json.loads(path.read_bytes())
        if (job["method"], job["scenario"], job["fixture_sha256"]) in scopes
        and job.get("operation") == "prediction"
    ]
    if not jobs:
        return
    for job in jobs:
        with open(job["input_path"], "rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != job["input_sha256"]:
                raise ValueError(f"{job['scenario']}: the Octave operands changed")
    with TemporaryDirectory(prefix="n4m-octave-cli-timing-") as directory:
        request, response = (
            Path(directory) / name for name in ("jobs.json", "response.json")
        )
        request.write_text(json.dumps(jobs))
        subprocess.run(
            [
                args.octave,
                "--quiet",
                "--norc",
                "--no-history",
                "--eval",
                'octave_reference("paired-cli", getenv("N4M_REQUEST"), getenv("N4M_RESPONSE"))',
            ],
            check=True,
            env={
                **os.environ,
                "OCTAVE_PATH": os.pathsep.join(
                    map(str, [DRIVER.parent, *args.octave_path])
                ),
                "LD_PRELOAD": str(args.library),
                "N4M_ANCHORED_LIBRARY_SHA256": library_digest,
                "N4M_REQUEST": str(request),
                "N4M_RESPONSE": str(response),
            },
            stdout=subprocess.DEVNULL,
        )
        observed = json.loads(response.read_bytes())
    for job, result in zip(jobs, observed, strict=True):
        key = job["method"], job["scenario"], job["fixture_sha256"]
        try:
            if "error" in result:
                raise ValueError(result["error"])
            if result["matrix_sha256"] != job["input_sha256"]:
                raise ValueError("Octave processed different operands")
            scope = scopes[key]
            [binding] = [
                run
                for run in scope["runs"]
                if run["mode"] == "cli"
                and run["role"] == "binding"
                and run.get("binding_route") == "octave"
                and run["timing_scope"] == OCTAVE_REFERENCE_SCOPE
            ]
            ids, count = job["query_ids"], len(job["query_ids"])
            reference, witness = [], set()
            for pair in result["pairs"]:
                for arm, observation in pair.items():
                    values = np.asarray(observation["values"]).reshape(count, -1).tolist()
                    full = {"values": values, "sample_ids": ids, "folds": observation["folds"]}
                    if arm == "binding":
                        witness.add(digest(full))
                        folds = observation["folds"]
                    else:
                        reference.append((full, observation["elapsed_ms"]))
            if witness != {binding["output_sha256"]}:
                raise ValueError("the Octave binding differs from its archived run")
            x, y, query = octave_operands(job)
            params = job["parameters"]["methods"]
            native = []
            for _ in range(len(reference)):
                values, elapsed = native_predict(args, key[0], params, x, y[:, 0], query)
                predicted = []
                for fold in job["folds"]:
                    train = np.asarray(fold["train"]) - 1
                    validation = np.asarray(fold["validation"]) - 1
                    scores, fold_ms = native_predict(
                        args, key[0], params, x[train], y[train, 0], x[validation]
                    )
                    elapsed += fold_ms
                    predicted.append(np.asarray(scores).ravel().tolist())
                if predicted != [
                    np.atleast_1d(fold["values"]).ravel().tolist() for fold in folds
                ]:
                    raise ValueError("the C++ fold predictions differ from the Octave binding")
                output = {
                    "values": np.asarray(values).reshape(count, -1).tolist(),
                    "sample_ids": ids,
                }
                native.append((output, elapsed))
            pair = timing_pair(
                scope,
                {"native": native, "reference": reference},
                operation="Fit and predict for each declared calibration fold and the held-out refit",
            )
            pair["fold_witness"] = binding["id"]
            yield key[0], pair
        except (ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            print(key[:2], "unpaired Octave timing", error, flush=True)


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
        matrix,
        operands,
    )

    root, case = fixture
    if case["method"] == BEADS_ID:
        from benchmarks.cross_binding.run_transform_qualification import spectra
        from benchmarks.cross_binding.spectral_live_evidence import octave_beads_trials

        routes = {route["route"]: route for route in case["routes"]}
        if routes["methods"]["dataset"]["sha256"] != routes["reference"]["dataset"]["sha256"]:
            raise ValueError("The BEADS arms declare different inputs")
        inputs = read_record(root, routes["methods"]["dataset"])
        recipes = {arm: read_record(root, routes[arm]["recipe"]) for arm in ("methods", "reference")}
        if recipes["reference"]["pipeline"][0]["operator"] != "BEADS toolbox.beads":
            raise ValueError("The recipe does not name the authors’ BEADS toolbox")
        query = inputs["evaluate"]
        warm_reference = []
        for values, _, elapsed in octave_beads_trials(matrix(query), SAMPLES + 1):
            output = spectra(
                query["sample_ids"], query["axis"], values.astype(query["x_dtype"]),
                "Declared fixture and transform output axis",
            )
            output["axis_unit"] = query["axis_unit"]
            warm_reference.append((output, elapsed))
    else:
        inputs, recipes = operands(case, root)
        warm_reference = None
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
            if arm == "native":
                observed = native(case, inputs, recipes["methods"], build, direct_only=True)
            elif warm_reference is not None:
                observed = warm_reference[trial]
            else:
                observed = reference()
            measurements[arm].append(observed)
    return measurements


def timing_pair(scope, measurements, *, binding_language=None, operation=None):
    """Pair warm clocks against the archived outputs of the executed routes.

    The first trial of each arm warms it and is not timed. Every later trial is
    a sample; both arms must have the same number of samples.
    """
    counts = {len(trials) for trials in measurements.values()}
    if len(counts) != 1 or min(counts) < SAMPLES + 1:
        raise ValueError("The arms did not complete the same warm timing trials")
    pair = {
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "samples": counts.pop() - 1,
    }
    runs = {
        run["role"]: run
        for run in scope["runs"]
        if run["mode"] == "cli" and run["role"] in ("native", "reference")
    }
    for arm, trials in measurements.items():
        run = runs[arm]
        expected = run["output_sha256"]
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
            if arm == "native" and len(observed) == 1 and normalized == {expected}:
                pair["native_observed_output"] = next(iter(observed))
                pair["matched_axis_note"] = ARCHIVED_AXIS_NOTES[
                    trials[0][0]["axis_provenance"]
                ]
            elif arm == "native" and binding_language and len(observed) == 1:
                [observed_output] = observed
                witnesses = [
                    bound
                    for bound in scope["runs"]
                    if bound["mode"] == "cli"
                    and bound["role"] == "binding"
                    and bound["language"] == binding_language
                    and bound.get("build") in (None, "dev-release")
                    and bound["output_sha256"] == observed_output
                ]
                for bound in witnesses:
                    comparisons = [
                        row["status"] for row in scope["comparisons"]
                        if row["mode"] == "cli" and row["left"] == bound["id"]
                        and row["right"] == run["id"]
                    ]
                    if comparisons and set(comparisons) == {"pass"}:
                        pair["native_binding"] = bound["id"]
                        pair["native_observed_output"] = observed_output
                        break
                else:
                    raise ValueError("The timed binding output has no passing native parity comparison")
            else:
                raise ValueError(
                    f"{arm} output differs from the archived CLI observation"
                )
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


def merge(existing, added, *, replace=False):
    """Merge timing pairs of the same campaign, retaining old measurements by default.

    A pair measured on another native library than the receipt's names its own
    library, so every clock stays bound to the build that produced it.
    """
    if (
        existing["schema"] != SCHEMA
        or existing["campaign_sha256"] != added["campaign_sha256"]
        or existing["native_revision"] != added["native_revision"]
    ):
        raise ValueError("The merged receipts name another campaign or revision")
    methods = {method: list(pairs) for method, pairs in existing["methods"].items()}
    kept = 0
    for method, pairs in added["methods"].items():
        present = {
            (pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]): index
            for index, pair in enumerate(methods.get(method, ()))
        }
        for pair in pairs:
            key = pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]
            if key in present and not replace:
                kept += 1
                continue
            if added["native_library_sha256"] != existing["native_library_sha256"]:
                pair = {**pair, "native_library_sha256": added["native_library_sha256"]}
            if key in present:
                methods[method][present[key]] = pair
            else:
                pairs_for_method = methods.setdefault(method, [])
                present[key] = len(pairs_for_method)
                pairs_for_method.append(pair)
    if kept:
        print(kept, "already paired fixtures kept their existing receipts")
    return {**existing, "methods": methods}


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
        help="Time direct spectral and augmentation fixtures, including the BEADS toolbox",
    )
    parser.add_argument(
        "--python-predictions",
        action="store_true",
        help="Time all paired Python prediction fixtures",
    )
    parser.add_argument(
        "--typed", action="store_true", help="Time direct typed Python observations"
    )
    parser.add_argument(
        "--method", action="append", default=[], help="Restrict every route to these methods"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=SAMPLES,
        help="Timed samples per arm of the operator-clocked diagnostics",
    )
    parser.add_argument(
        "--cox-recipe",
        type=Path,
        action="append",
        default=[],
        help="Archived R PLS-Cox reference recipe to pair with the R binding",
    )
    parser.add_argument(
        "--octave-request",
        type=Path,
        action="append",
        default=[],
        help="Archived Octave reference request to pair with the Octave binding",
    )
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--octave-path", type=Path, action="append", default=[])
    parser.add_argument(
        "--merge",
        type=Path,
        help="Existing paired CLI receipt of the same campaign; its pairs are kept",
    )
    parser.add_argument(
        "--refresh-diagnostic-clocks", action="store_true",
        help="Replace CLI timing pairs that included the direct typed diagnostic driver",
    )
    args = parser.parse_args()
    if args.refresh_diagnostic_clocks and not (args.typed and args.merge):
        parser.error("--refresh-diagnostic-clocks requires --typed and --merge")
    previous = json.loads(gzip.decompress(args.merge.read_bytes())) if args.merge else None
    refresh_keys = (
        {(method, pair["fixture"], pair["fixture_sha256"])
         for method, pairs in previous["methods"].items()
         for pair in pairs if pair["scope"] == "Direct Python calls and typed output capture"}
        if args.refresh_diagnostic_clocks else None
    )
    if args.samples < SAMPLES:
        raise ValueError(f"Use at least {SAMPLES} timed samples")
    args.library = args.library.resolve()
    raw = args.campaign.read_bytes()
    scopes = {scope_key(s): s for s in json.loads(gzip.decompress(raw))["scopes"]}
    if args.method:
        scopes = {key: scope for key, scope in scopes.items() if key[0] in args.method}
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
    if args.cox_recipe:
        for method, pair in r_survival_pairs(args, scopes, library_digest):
            result[method].append(pair)
    for method, pair in octave_pairs(args, scopes, library_digest):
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
            or (
                references[0]["language"].casefold() != "python"
                and not (key[0] == BEADS_ID and args.python_spectra)
            )
            or scope["revision"] != args.revision
        ):
            continue
        operation = fixture[1]["operation"]
        if refresh_keys is not None and (operation != "diagnostics" or key not in refresh_keys):
            continue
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
                    else "Portable C++ estimator and authors’ BEADS command in GNU Octave"
                    if key[0] == BEADS_ID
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
                if operation == "diagnostics" and (
                    args.refresh_diagnostic_clocks or operator_clock.supported(key[0])
                ):
                    measure = diagnostic_operator_run if operator_clock.supported(key[0]) else diagnostic_profile_clocks
                    measurements, calls = measure(fixture, args.samples)
                    pair = timing_pair(scope, measurements, binding_language="Python")
                    pair["scope"] = operator_clock.BOUNDARY
                    pair["operator_calls"] = calls
                    if pair.get("native_binding") and key[1] == "model_agnostic-additive-permutation":
                        pair["native_route"] = "Methods Python binding with scikit-learn Ridge"
                else:
                    pair = timing_pair(
                        scope,
                        typed_run(fixture, references[0]),
                        binding_language="Python",
                    )
                result[key[0]].append(pair)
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
    receipt = {
        "schema": SCHEMA,
        "campaign_sha256": sha256(raw).hexdigest(),
        "native_library_sha256": library_digest,
        "native_revision": args.revision,
        "methods": {method: pairs for method, pairs in result.items() if pairs},
    }
    print(
        sum(map(len, result.values())), "paired fixtures across", len(result), "methods"
    )
    if previous:
        receipt = merge(previous, receipt, replace=args.refresh_diagnostic_clocks)
    args.out.write_bytes(
        gzip.compress(
            (json.dumps(receipt, sort_keys=True) + "\n").encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    main()
