# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure paired selection clocks on the archived selector recipes and inputs."""

import argparse
import gzip
import json
import math
import os
import platform
import re
import subprocess
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import nirs4all
import numpy as np
from n4m._ffi import library_path
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.augmentation_timing import pinned_cpu, worker
from benchmarks.cross_binding.category_timing_receipts import SCHEMA, cli_spread
from benchmarks.cross_binding.hosted_reference import parameters_agree
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    repeated_call,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_cli_pairs import digest, timing_pair
from benchmarks.cross_binding.remeasure_filter_timings import sample_receipt
from benchmarks.cross_binding.remeasure_preprocessing_timings import sdk_operator_trials
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_reference_transform_fixtures import matrix
from benchmarks.cross_binding.run_transform_qualification import sdk_transform
from benchmarks.cross_binding.spectral_estimator_probe import (
    OperatorProbeSession,
    probe_transform,
)
from benchmarks.cross_binding.spectral_live_evidence import intervals_reference
from benchmarks.cross_binding.spectral_replay_evidence import positional_output

INTERVAL_GENERATOR = "selection.interval"
INTERVAL_SELECTOR = "selection.interval_select"
PIPELINE_SCOPE = (
    "Run the public Python SDK recipe and capture the ordered interval columns"
)
R_PIPELINE_MISMATCH = (
    "The archived native R role recipe also fits a terminal learner and executes its "
    "prediction. The archived reference R recipe only selects and projects columns. "
    "The alternate generated wrapper recipe has a different SHA-256 from the native archive."
)
R_DRIVER = Path(__file__).with_name("qualification_drivers") / "r_selection_timing.R"
# Archived CSV operands are read once before the clock (r_selection_timing.R).
REFERENCE_FILES = re.compile(r"\b(read\.table|scan|file|write\.table|tempfile)\s*\(")
DRAWN_OPERANDS = (
    " The R reference reads its archived random path, noise or permutation table before the clock;"
    " the C++ fit generates the same SplitMix64 operands inside its clock."
)


def archive_jobs(archive, reference_recipes):
    """Resolve archived R requests using verified recipe and source digests."""
    selected = {}
    for request in sorted(archive.glob("*/*/r-reference-request.json")):
        observations = request.with_name("r-reference-sdk.json")
        if not observations.is_file():
            continue
        for job, observation in zip(
            json.loads(request.read_bytes()),
            json.loads(observations.read_bytes()),
            strict=True,
        ):
            if (
                job["operation"] != "selection"
                or job["scenario"] not in reference_recipes
            ):
                continue
            recipe = request.parent / Path(job["recipe"]).name
            expected = reference_recipes[job["scenario"]]
            if (
                not recipe.is_file()
                or sha256(recipe.read_bytes()).hexdigest() != expected
            ):
                continue
            options = job["options"]
            source = Path(options["source"])
            source = (request.parent / source.parent.name / source.name).resolve()
            if not source.is_relative_to(archive) or not source.is_file():
                continue
            if sha256(source.read_bytes()).hexdigest() != options["source_sha256"]:
                continue
            node = json.loads(recipe.read_bytes())["pipeline"][0]["model"]
            if node != {"class": "r.qualification.reference", "params": options}:
                raise ValueError(
                    f"{job['scenario']}: the archived R request differs from the recipe"
                )
            if (
                observation.get("recipe_sha256") != expected
                or "runtime" not in observation
            ):
                continue
            measured = observation["runtime"]
            selected[job["scenario"]] = (
                job,
                source,
                expected,
                {"R": measured["R"], **measured["packages"]},
            )
    return selected


def checked_r_job(item, inputs, recipes):
    job, source, recipe_sha, runtime = item
    fit, query = inputs["fit"], inputs["evaluate"]
    train, target, held_out = (
        np.asarray(values, dtype=np.float32).astype(np.float64)
        for values in (fit["x"], fit["y"], query["x"])
    )
    native, reference = (
        recipes[arm]["pipeline"][0] for arm in ("binding", "reference")
    )
    if (
        native["method"] != reference["method"]
        or native["method"] != job["options"]["method"]
        or native["registry_id"] != reference["registry_id"]
        or not parameters_agree(reference["params"], native["params"])
        or job["fit_ids"] != fit["sample_ids"]
        or job["query_ids"] != query["sample_ids"]
        or not np.array_equal(train, job["x"])
        or not np.array_equal(target.ravel(), job["y"])
        or not np.array_equal(held_out, job["query"])
        or job["folds"]
    ):
        raise ValueError(
            "The archived selectors declare different parameters, rows, values or outer folds"
        )
    source_code = source.read_text()
    if REFERENCE_FILES.search(source_code):
        raise ValueError("The archived R selector performs other file operations")
    folds = fit.get("fold_ids")
    if (folds is None) != ("test_sets <-" not in source_code):
        raise ValueError("The archived selector validation folds differ between arms")
    cv = native["params"].get("cv")
    if cv is not None and (folds is None or cv != len(set(folds))):
        raise ValueError(
            "The native selector declares a different number of validation folds"
        )
    rank = native["params"].get("rank_method")
    if rank is not None and reference["operator"] != {
        "coefficient": "_PlsCoefRankReference",
        "vip": "_VipKernelRankReference",
        "selectivity_ratio": "_SelectivityRatioPlsReference",
    }.get(rank):
        raise ValueError(
            "The native and reference selectors declare different ranking algorithms"
        )
    return (
        train,
        target,
        held_out,
        {
            "drawn_operands": "read.csv(" in source_code,
            "x": job["x"],
            "y": job["y"],
            "fold_ids": folds,
            "prepared_plan": reference["method"] == INTERVAL_SELECTOR,
            "source": str(source),
            "source_sha256": job["options"]["source_sha256"],
        },
        recipe_sha,
        runtime,
    )


def r_result(request_r, request):
    result = request_r(json.dumps(request))
    if "error" in result:
        raise ValueError(result["error"])
    return result


def cli_case(args, scope, inputs, recipes, r_item, reference_runtime, request_r):
    method = scope["method"]
    fit, query = inputs["fit"], inputs["evaluate"]
    native, reference = (
        recipes[arm]["pipeline"][0] for arm in ("binding", "reference")
    )
    interval_generator = method == INTERVAL_GENERATOR
    extra = {}
    drawn = False
    if interval_generator:
        if native["params"] != reference["params"]:
            raise ValueError(
                "The archived interval recipes declare different ordered bands"
            )
        x, q = (matrix(part).astype(np.float64, copy=False) for part in (fit, query))
        y = folds = None
        boundary = (
            "Resolve the configured intervals and gather their ordered held-out columns"
        )
        symbol = "n4m_estimator_fit + n4m_estimator_transform"
        reference_runtime = {
            "python": platform.python_version(),
            "numpy": version("numpy"),
        }
    else:
        if r_item is None:
            raise ValueError(
                "The canonical archived R selector recipe and source are unavailable"
            )
        if request_r is None:
            raise ValueError(
                "A pinned Rscript runtime is required for the archived pls selector"
            )
        x, y, q, request, recipe_sha, archived_runtime = checked_r_job(
            r_item, inputs, recipes
        )
        if archived_runtime != reference_runtime:
            raise ValueError(
                "The installed R and pls versions differ from the measured reference"
            )
        folds = request["fold_ids"]
        drawn = request.pop("drawn_operands")
        if not r_result(request_r, request)["ready"]:
            raise ValueError("The archived R selector did not load")
        reference_runtime = {
            **reference_runtime,
            "source_sha256": request["source_sha256"],
        }
        extra["reference_recipe_sha256"] = recipe_sha
        boundary = "Fit the selector, including its feature search and declared validation scores, then obtain selected columns"
        symbol = (
            "n4m_feature_selection_interval_select"
            if method == INTERVAL_SELECTOR
            else "n4m_estimator_fit"
        )
    boundary += (
        " on prepared operands. Excludes process startup, transport and output capture."
    )
    if not interval_generator and drawn:
        boundary += DRAWN_OPERANDS
    repeats = 1

    def gather(values):
        return positional_output(
            "positional_features",
            query["sample_ids"],
            np.asarray(values, dtype=query["x_dtype"]),
        )

    def project(columns):
        if (
            not columns
            or columns != sorted(set(columns))
            or not 0 <= columns[0] <= columns[-1] < q.shape[1]
        ):
            raise ValueError("The selector did not emit an ordered nonempty support")
        return {
            "name": "selected-spectra",
            "sample_ids": query["sample_ids"],
            "values": q[:, columns].tolist(),
            "selected_columns": columns,
        }

    def native_trial():
        raw = []
        values, _ = probe_transform(
            args.probe,
            args.library,
            args.revision,
            args.version,
            method,
            native["params"],
            x,
            q if interval_generator else None,
            y,
            None,
            False,
            threads=1,
            role="transform" if interval_generator else "selected_indices",
            fold_ids=folds,
            operator_trials=repeats,
            operator_measurements=raw,
            session=session,
        )
        if len(raw) != repeats:
            raise ValueError("The C++ probe did not clock every selector call")
        if interval_generator:
            return gather(values), mean(raw)
        if values.shape != (1, x.shape[1]) or not np.isin(values, (0, 1)).all():
            raise ValueError(
                "The C++ selector did not publish its binary feature support"
            )
        return project(np.flatnonzero(values[0]).tolist()), mean(raw)

    def reference_trial():
        if interval_generator:
            result, elapsed = repeated_call(
                lambda: intervals_reference(q, **reference["params"], axis=1), repeats
            )
            return gather(result), elapsed
        result = r_result(request_r, {"repeats": repeats})
        return project(result["columns"]), result["ms"]

    operations = {"native": native_trial, "reference": reference_trial}
    with OperatorProbeSession() as session:
        pilot = paired_trials(operations, 3)
        fastest, slowest = sorted(
            median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
        )
        repeats = max(1, min(32, math.ceil(1 / fastest), math.floor(20 / slowest)))
        trials = paired_trials(operations, args.samples)
    pair = {
        "method": method,
        **timing_pair(scope, trials, operation=boundary, warmups=WARMUPS),
        **sample_receipt(trials, boundary),
        **extra,
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_threads": 1,
        "native_call": symbol,
        "native_revision": args.revision,
        "native_version": args.version,
        "native_library_sha256": args.library_sha256,
        "native_executable_sha256": args.probe_sha256,
        "reference_call": reference["operator"],
        "reference_runtime": reference_runtime,
    }
    cli_spread(pair)
    return pair


def interval_sdk(args, scope, case, inputs, recipes, pair):
    runs = {run["id"]: run for run in scope["runs"] if run["mode"] == "sdk"}
    executed = {}

    def pipeline(arm):
        output, result, elapsed = sdk_transform(
            scope["scenario"], inputs, deepcopy(recipes[arm])
        )
        execution = result["sdk_execution"]
        selected = runs[pair[arm]]
        actual = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(output),
        }
        if (
            execution["entry_point"] != selected["entry_point"]
            or execution["recipe_sha256"] != actual["recipe_sha256"]
            or any(actual[key] != selected[key] for key in actual)
        ):
            raise ValueError(
                f"{arm}: executed SDK entry point, recipe or output differs from the archive"
            )
        executed[arm] = actual
        return output, elapsed

    trials = paired_trials(
        {arm: lambda arm=arm: pipeline(arm) for arm in recipes}, args.sdk_samples
    )
    record = {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "executed": executed,
        "pipeline": sample_receipt(trials, PIPELINE_SCOPE),
        "runtime": args.sdk_runtime,
    }
    try:
        record.update(
            sdk_operator_trials(
                scope, case, inputs, recipes, pipeline, args.sdk_samples
            )
        )
    except (ValueError, RuntimeError) as error:
        record["operator_exclusion"] = str(error)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "archive",
        "campaign",
        "sdk-timings",
        "probe",
        "library",
        "out",
        "rscript",
    ):
        parser.add_argument(f"--{field}", type=Path, required=field != "rscript")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--sdk-samples", type=int, default=5)
    parser.add_argument("--method", action="append")
    options = parser.parse_args()
    if min(options.samples, options.sdk_samples) < 3:
        parser.error("Sample counts must be at least three")
    options.archive = options.archive.resolve()
    if Path(library_path()).resolve() != options.library.resolve():
        raise ValueError("Set N4M_LIB_PATH to the library used by the standalone probe")
    options.library_sha256 = sha256(options.library.read_bytes()).hexdigest()
    options.probe_sha256 = sha256(options.probe.read_bytes()).hexdigest()
    options.sdk_runtime = {
        "nirs4all": version("nirs4all"),
        "numpy": version("numpy"),
        "python": platform.python_version(),
        "sdk_source_revision": subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(nirs4all.__file__).resolve().parent),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip(),
        "library_sha256": options.library_sha256,
        "library_revision": options.revision,
    }
    campaign_raw, sdk_raw = (
        options.campaign.read_bytes(),
        options.sdk_timings.read_bytes(),
    )
    campaign, sdk = (
        json.loads(gzip.decompress(data)) for data in (campaign_raw, sdk_raw)
    )
    campaign_sha = sha256(campaign_raw).hexdigest()
    if sdk["campaign_sha256"] != campaign_sha:
        raise ValueError("The SDK timing index names another campaign")
    scopes = [
        scope
        for scope in campaign["scopes"]
        if scope["method"].startswith("selection.")
        and (not options.method or scope["method"] in options.method)
    ]
    if not scopes:
        parser.error("No archived selection method matches the request")
    matched = dict(fixtures(sorted(options.archive.glob("*/manifest.json"))))
    sdk_pairs = {
        (case["method"], case["fixture"], case["fixture_sha256"]): case["pairs"][0]
        for case in sdk["cases"]
        if case["method"].startswith("selection.")
    }
    references = {
        scope["scenario"]: run["recipe_sha256"]
        for scope in scopes
        for run in scope["runs"]
        if run["mode"] == "sdk" and run["id"] == "sdk-reference"
    }
    r_jobs = archive_jobs(options.archive, references)
    native_recipes = {
        sha256(raw).hexdigest(): raw
        for path in options.archive.glob("*/selection.*/*/pipeline.json")
        if (raw := path.read_bytes())
    }
    receipt = {
        "schema": SCHEMA,
        "category": "selection",
        "campaign_sha256": campaign_sha,
        "sdk_timings_sha256": sha256(sdk_raw).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    with pinned_cpu(), threadpool_limits(limits=1), ExitStack() as stack:
        reference_runtime, request_r = (
            stack.enter_context(worker([options.rscript, "--vanilla", R_DRIVER]))
            if options.rscript and references
            else ({}, None)
        )
        for scope in scopes:
            key = scope["method"], scope["scenario"], scope["fixture_sha256"]
            identity = {"method": key[0], "fixture": key[1], "fixture_sha256": key[2]}
            for mode in ("cli", "sdk"):
                try:
                    if mode == "sdk" and key[0] != INTERVAL_GENERATOR:
                        snapshot = next(
                            run
                            for run in scope["runs"]
                            if run["id"] == "sdk-selector-r-dev-release"
                        )
                        native_steps = json.loads(
                            native_recipes[snapshot["recipe_sha256"]]
                        )["pipeline"]
                        if (
                            len(native_steps) != 2
                            or not native_steps[-1]["class"].startswith("n4m:models.")
                            or sdk_pairs[key]["binding_recipe"]
                            == snapshot["recipe_sha256"]
                        ):
                            raise ValueError(
                                "The exact public R selector pipeline pair has not been qualified"
                            )
                        raise ValueError(R_PIPELINE_MISMATCH)
                    if key not in matched:
                        raise ValueError(
                            "The frozen paired recipe manifest is unavailable"
                        )
                    root, case = matched[key]
                    routes = {route["route"]: route for route in case["routes"]}
                    inputs, reference_inputs = (
                        read_record(root, routes[arm]["dataset"])
                        for arm in ("methods", "reference")
                    )
                    if inputs != reference_inputs:
                        raise ValueError("The two archived dataset members differ")
                    recipes = {
                        arm: read_record(root, routes[route]["recipe"])
                        for arm, route in (
                            ("binding", "methods"),
                            ("reference", "reference"),
                        )
                    }
                    if mode == "cli":
                        result = cli_case(
                            options,
                            scope,
                            inputs,
                            recipes,
                            r_jobs.get(key[1]),
                            reference_runtime,
                            request_r,
                        )
                    else:
                        result = interval_sdk(
                            options, scope, case, inputs, recipes, sdk_pairs[key]
                        )
                except (KeyError, RuntimeError, ValueError) as error:
                    receipt["excluded"].append(
                        {**identity, "mode": mode, "reason": str(error)}
                    )
                    print(mode, *key[:2], str(error), flush=True)
                else:
                    receipt[mode].append(result)
                    print(mode, *key[:2], "verified", flush=True)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_bytes(
        gzip.compress((json.dumps(receipt, sort_keys=True) + "\n").encode(), mtime=0)
    )
    print(
        f"{len(receipt['cli'])} CLI, {len(receipt['sdk'])} SDK, {len(receipt['excluded'])} exclusions"
    )


if __name__ == "__main__":
    main()
