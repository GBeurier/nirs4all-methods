# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the R regression references and matched native or public SDK arms."""

import argparse
import gzip
import json
import os
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.augmentation_timing import pinned_cpu, worker
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
)
from benchmarks.cross_binding.remeasure_cli_pairs import (
    CLI_REFERENCE_LIMITS,
    digest,
    native_predict,
    scope_key,
    timing_pair,
)
from benchmarks.cross_binding.remeasure_model_timings import clocks, files_sha
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_reference_r_fixtures import DRIVER, plan
from benchmarks.cross_binding.run_standalone_originals import mat, matrix_of
from benchmarks.cross_binding.spectral_estimator_probe import OperatorProbeSession

SCOPE = "Fit and predict on the same prepared rows for every declared calibration fold and the full-calibration refit"
PRECOMPUTED_DRAW_METHODS = {
    "models.ensembles.bagging_pls",
    "models.ensembles.random_subspace_pls",
}
PRECOMPUTED_DRAW_REASON = "The R reference receives precomputed draws while Methods generates its draws during fit. The archived workflows do not expose one shared timed draw and fit boundary."


def r_request(request, **payload):
    result = request(json.dumps(payload, allow_nan=False))
    if error := result.get("error"):
        raise ValueError(f"R model worker refused the route: {error}")
    return result


def prepare_regression(args, archived, work, request, scope):
    folder, entry = archived
    job = plan(folder, entry, work)
    if not job:
        raise ValueError(
            "The archived R recipe does not describe the folded regression route"
        )
    if job["fixture_sha256"] != scope["fixture_sha256"]:
        raise ValueError("The R regression plan used another archived fixture")
    x, y, query = (np.array(job[key], dtype=np.float64) for key in ("x", "y", "query"))
    prepared = r_request(request, op="prepare", job=job)
    na_bits = int.from_bytes(bytes.fromhex(prepared["na_f64le"]), "little")

    def r_input_sha(values):
        operand = values.astype("<f8", copy=True)
        operand.view("<u8")[np.isnan(operand)] = na_bits
        return sha256(operand.tobytes()).hexdigest()

    fingerprints = {
        key: r_input_sha(values)
        for key, values in (("x_train", x), ("y_train", y), ("x_eval", query))
    }
    if (
        prepared["runtime"]["methods_revision"] != args.revision
        or prepared["inputs"] != fingerprints
        or any(
            prepared[field] != job[field]
            for field in ("fixture_sha256", "fit_ids", "query_ids")
        )
    ):
        raise ValueError(
            "The R worker used different rows, sample identities or native build"
        )
    return job, (x, y, query), prepared["runtime"]


def output(observation, query_ids):
    return {
        "sample_ids": query_ids,
        "values": observation["values"],
        "folds": observation["folds"],
    }


def runner_matrix(array):
    result = mat(array)
    result["data"] = [None if np.isnan(value) else value for value in result["data"]]
    return result


def standalone_prediction(executable, args, stack, method, params):
    identity, request = stack.enter_context(
        worker([str(executable), "--single-thread"])
    )
    if (
        Path(identity["library_path"]).resolve(),
        identity["git_revision"],
        identity["version"],
    ) != (
        args.library.resolve(),
        args.revision,
        args.version,
    ):
        raise ValueError("The folded prediction runner uses another native build")

    def measure(train, y, test):
        response = request(
            json.dumps(
                {
                    "id": method,
                    "op": "fit",
                    "method_id": method,
                    "params": params,
                    "inputs": {"X": runner_matrix(train), "Y": runner_matrix(y)},
                    "eval": {"X": runner_matrix(test)},
                    "roles": ["predict"],
                    "operator_clock": True,
                },
                allow_nan=False,
            )
        )
        if (
            response["status"] != "ok"
            or response["id"] != method
            or response["operator_calls"] != 2
        ):
            raise ValueError("Expected one native regression fit and one prediction")
        return matrix_of(response["outputs"]["predict"]), response["operator_ms"]

    return measure


def cli_regression(args, scope, job, arrays, request, runtime, provenance):
    method = scope["method"]
    x, y, query = arrays
    folds = [
        (np.array(item["train"]) - 1, np.array(item["validation"]) - 1)
        for item in job["folds"]
    ]
    prepared = [(x[train], y[train], x[validation]) for train, validation in folds]
    prepared.append((x, y, query))
    identities = [
        [job["fit_ids"][int(i)] for i in validation] for _, validation in folds
    ]
    params = job["method_options"]["parameters"]

    # The role runner decodes the missing values in the archived JSON requests.
    role_runner = method == "models.specialized.missing_aware_nipals"
    with ExitStack() as stack:
        if role_runner:
            executable = args.probe.with_name("n4m_standalone_role_runner").resolve(
                strict=True
            )
            measure = standalone_prediction(executable, args, stack, method, params)
            provenance = {
                **provenance,
                "native_executable_sha256": files_sha(executable),
            }
        else:
            session = stack.enter_context(OperatorProbeSession(include_fit=True))

            def measure(train, y, test):
                return native_predict(
                    args,
                    method,
                    params,
                    train,
                    y,
                    test,
                    operator_trials=1,
                    session=session,
                )

        def native_call():
            elapsed = 0
            blocks = []
            for train, target, test in prepared:
                values, fit_predict = measure(train, target, test)
                elapsed += fit_predict
                blocks.append(values.tolist())
            return {
                "sample_ids": job["query_ids"],
                "values": blocks[-1],
                "folds": [
                    {"sample_ids": ids, "values": value}
                    for ids, value in zip(identities, blocks[:-1], strict=True)
                ],
            }, elapsed

        def reference_call():
            observation = r_request(request, op="run", arm="reference")
            return output(observation, job["query_ids"]), observation["elapsed_ms"]

        trials = paired_trials(
            {"native": native_call, "reference": reference_call}, args.samples
        )
    return {
        **timing_pair(scope, trials, operation=SCOPE, warmups=WARMUPS),
        **provenance,
        "method": method,
        "clock_samples": clocks(trials),
        "order": ORDER,
        "calls_per_sample": 1,
        "fold_fit_predict_calls_per_sample": len(prepared),
        "native_call": "n4m_estimator_fit + n4m_estimator_predict",
        "reference_call": runtime["reference_callable"],
        "reference_runtime": runtime,
        **({"reference_limit": limit} if (limit := CLI_REFERENCE_LIMITS.get(method)) else {}),
    }


def sdk_regression(args, scope, job, request, runtime):
    runs = {
        run["role"]: run
        for run in scope["runs"]
        if run["id"] in {"sdk-methods-dev-release", "sdk-reference-dev-release"}
    }
    if set(runs) != {"binding", "reference"} or any(
        run["language"].casefold() != "r" for run in runs.values()
    ):
        raise ValueError(
            "The archive has no same-language R SDK pair for this folded prediction route"
        )
    executed = {}

    def measure(arm):
        route = "methods" if arm == "binding" else "reference"
        observation = r_request(request, op="run", arm=route)
        run = runs[arm]
        identity = {
            "recipe_sha256": observation["recipe_sha256"],
            "output_sha256": digest(output(observation, job["query_ids"])),
        }
        if identity["recipe_sha256"] != files_sha(Path(job["recipes"][route])) or any(
            value != run[field] for field, value in identity.items()
        ):
            raise ValueError(
                f"{arm}: the R SDK did not reproduce the archived recipe and output"
            )
        executed[arm] = identity
        return None, observation["elapsed_ms"]

    trials = paired_trials(
        {arm: partial(measure, arm) for arm in ("binding", "reference")}, args.samples
    )
    raw = clocks(trials)
    return {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": runs["binding"]["id"],
        "reference": runs["reference"]["id"],
        "executed": executed,
        "runtime": runtime,
        "pipeline": {
            "scope": "R SDK nirs4all_fit and nirs4all_predict on the prepared JSON pipeline for every declared fold and refit",
            "samples": args.samples,
            "clock_samples": raw,
            "order": "binding-first then reference-first, alternating",
            **{f"{arm}_ms": median(rows["samples_ms"]) for arm, rows in raw.items()},
            **({"reference_limit": limit} if (limit := CLI_REFERENCE_LIMITS.get(scope["method"])) else {}),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "out", "library", "probe"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--mode", choices=("cli", "sdk"), required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--scenario", action="append", default=[])
    args = parser.parse_args()
    if args.samples < 3:
        parser.error("At least three measured observations are required")
    campaign = args.campaign.read_bytes()
    archived = dict(fixtures(args.manifest))
    selected = [
        scope
        for scope in json.loads(gzip.decompress(campaign))["scopes"]
        if scope["method"].startswith("models.")
        and (not args.method or scope["method"] in args.method)
        and (not args.scenario or scope["scenario"] in args.scenario)
        and any(
            run["mode"] == "cli"
            and run["role"] == "reference"
            and run["language"] == "R"
            for run in scope["runs"]
        )
    ]
    receipt = {
        "campaign_sha256": sha256(campaign).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    scopes = []
    for scope in selected:
        [reference] = [
            run
            for run in scope["runs"]
            if run["mode"] == "cli" and run["role"] == "reference"
        ]
        method, scenario, fixture_sha256 = scope_key(scope)
        if method in PRECOMPUTED_DRAW_METHODS:
            reason = PRECOMPUTED_DRAW_REASON
        elif (
            reference["timing_scope"]
            == "Declared calibration folds, full refit and prediction"
        ):
            scopes.append(scope)
            continue
        elif method == "models.heads.pls_cox":
            reason = "The archived Cox profile fits event-aligned survival outcomes and returns held-out risk predictions. No matched survival clock was captured by this replay."
        else:
            reason = "The R classifier reference and native classifier archive use different fit and prediction observation paths. No matched classifier clock was captured by this replay."
        receipt["excluded"].append(
            {
                "method": method,
                "fixture": scenario,
                "fixture_sha256": fixture_sha256,
                "mode": args.mode,
                "reason": reason,
            }
        )
    if not scopes:
        args.out.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        return
    with ExitStack() as stack:
        cpu = stack.enter_context(pinned_cpu())
        stack.enter_context(threadpool_limits(limits=1))
        work = Path(
            stack.enter_context(TemporaryDirectory(prefix="n4m-model-r-timings-"))
        )
        library_digest = files_sha(args.library)
        # Preload the same native binary as the C++ arm. The R driver verifies its mapped SHA-256.
        with patch.dict(
            os.environ,
            LD_PRELOAD=str(args.library.resolve()),
            N4M_ANCHORED_LIBRARY_SHA256=library_digest,
        ):
            identity, request = stack.enter_context(
                worker(
                    [
                        args.rscript,
                        "--vanilla",
                        str(DRIVER),
                        f"{args.mode}-timing-worker",
                    ]
                )
            )
        if identity["methods_revision"] != args.revision:
            raise ValueError("The R role binding exposes a different Methods revision")
        provenance = {
            "native_library_sha256": library_digest,
            "native_executable_sha256": files_sha(args.probe),
            "native_revision": args.revision,
            "native_version": args.version,
            "cpu_affinity": [cpu],
            "native_threads": 1,
        }
        for scope in scopes:
            method, scenario, fixture_sha256 = key = scope_key(scope)
            try:
                job, arrays, runtime = prepare_regression(
                    args, archived[key], work, request, scope
                )
                runtime.update(
                    cpu_affinity=[cpu], native_threads=1, library_sha256=library_digest
                )
                if args.mode == "cli":
                    record = cli_regression(
                        args, scope, job, arrays, request, runtime, provenance
                    )
                else:
                    record = sdk_regression(args, scope, job, request, runtime)
            except (
                ArithmeticError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                reason = str(error).splitlines()[0] or type(error).__name__
                print(f"{method}/{scenario}: {reason}", flush=True)
                receipt["excluded"].append(
                    {
                        "method": method,
                        "fixture": scenario,
                        "fixture_sha256": fixture_sha256,
                        "mode": args.mode,
                        "reason": reason,
                    }
                )
            else:
                receipt[args.mode].append(record)
    args.out.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    print(
        f"{len(receipt[args.mode])} paired R model {args.mode} fixtures, {len(receipt['excluded'])} excluded"
    )


if __name__ == "__main__":
    main()
