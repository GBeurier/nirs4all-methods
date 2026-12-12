# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Recheck failed campaign comparisons on the same fixtures, modes and builds."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualification_validation import (
    POLICY,
    field_pair,
    score_output,
)
from benchmarks.cross_binding.remeasure_cli_pairs import native_predict
from benchmarks.parity_timing._comparator import align_outputs, reference_parity

REPO = Path(__file__).resolve().parents[2]
R_DRIVER = (
    REPO / "benchmarks/cross_binding/qualification_drivers/r_regression_reference.R"
)
SCHEMA = "nirs4all-methods.campaign-failure-replay.v1"
MATCHED = "-matched-routes"
STACK_BUILDS = ("blas-on", "omp-on", "blas-omp", "cuda-on")


def sha256(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(value).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def failed_scopes(campaign: dict, methods: set[str]):
    for scope in campaign["scopes"]:
        if methods and scope["method"] not in methods:
            continue
        failed = [edge for edge in scope["comparisons"] if edge["status"] == "fail"]
        if failed:
            yield scope, failed


def manifest_cases(root: Path):
    cases = {}
    for path in sorted(root.glob("*/manifest.json")):
        try:
            scenarios = json.loads(path.read_text())["scenarios"]
        except (KeyError, TypeError, ValueError):
            continue
        for case in scenarios:
            routes = {route["route"]: route for route in case.get("routes", ())}
            if {"methods", "reference"} <= routes.keys():
                key = (
                    case["method"],
                    case["scenario"],
                    routes["methods"]["dataset"]["sha256"],
                )
                cases.setdefault(key, (path.parent, case))
    return cases


def python_sdk(scope, fixture):
    """Execute the fixture's methods and reference routes through the public SDK drivers."""
    from benchmarks.cross_binding.remeasure_python_sdk_pairs import replay
    from benchmarks.cross_binding.run_prediction_qualification import sdk_predictions

    root, case = fixture
    routes = {route["route"]: route for route in case["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    outputs = {}
    for arm in ("methods", "reference"):
        recipe = deepcopy(read_record(root, routes[arm]["recipe"]))
        if recipe["language"].casefold() != "python":
            raise ValueError(f"{arm} recipe is not a Python SDK recipe")
        if case.get("operation") in (None, "prediction"):
            # The archived recipe declares its engine; keep it as recorded.
            result = sdk_predictions(
                scope["scenario"],
                inputs,
                recipe,
                record_refit_inputs=True,
                require_recipe_file=True,
            )
            field = result["outputs"][0]
            outputs[arm] = {key: field[key] for key in ("sample_ids", "values")}
        else:
            outputs[arm] = replay(
                scope["scenario"],
                scope["method"],
                case.get("operation"),
                inputs,
                recipe,
            )[0]
    return {"sdk": {"route": "public Python SDK fixture driver", "outputs": outputs}}


def python_cli(scope, fixture, probe):
    """Run the standalone C ABI probe and the matching Python reference."""
    from benchmarks.cross_binding.pipeline_qualification import CPP_MULTIBLOCK_OPERATOR
    from benchmarks.cross_binding.run_anchored_domain_fixtures import (
        measure_observation,
    )
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        CPP_DIAGNOSTIC_OPERATOR,
    )
    from benchmarks.cross_binding.run_prediction_qualification import (
        materialize_prediction_dataset,
        prediction_fit_arrays,
        sdk_model,
    )
    from benchmarks.cross_binding.run_reference_typed_fixtures import direct_diagnostic

    root, case = fixture
    routes = {route["route"]: route for route in case["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    recipes = {
        arm: read_record(root, routes[arm]["recipe"])
        for arm in ("methods", "reference")
    }
    if scope["method"] == "utilities.q_residuals":
        step = recipes["methods"]["pipeline"][0]
        step.update(operator=CPP_DIAGNOSTIC_OPERATOR, implementation="Methods C++")
        observed = {
            arm: direct_diagnostic(inputs, recipe, native_runner=probe)
            for arm, recipe in recipes.items()
        }
    elif scope["method"] == "models.multiblock.on_pls":
        for recipe in recipes.values():
            recipe["pipeline"][0]["method"] = scope["method"]
        recipes["methods"]["pipeline"][0]["operator"] = CPP_MULTIBLOCK_OPERATOR
        recipes["reference"]["pipeline"][0]["operator"] = "OnPLS.estimators.OnPLS"
        observed = {
            arm: measure_observation(
                "cli",
                scope["scenario"],
                inputs,
                recipe,
                {**probe, "probe": probe["executable"]},
                None,
            )[0]
            for arm, recipe in recipes.items()
        }
    else:
        native, reference = (recipe["pipeline"][-1] for recipe in recipes.values())
        dataset, _ = materialize_prediction_dataset(
            scope["scenario"], inputs, recipes["methods"]
        )
        x, y, query = prediction_fit_arrays(dataset).values()
        args = SimpleNamespace(
            probe=probe["executable"],
            library=probe["library"],
            revision=probe["revision"],
            version=probe["version"],
        )
        actual, _ = native_predict(args, scope["method"], native["params"], x, y, query)
        expected = sdk_model(reference).fit(x, y).predict(query)
        ids = inputs["evaluate"]["sample_ids"]
        observed = {
            arm: {
                "sample_ids": ids,
                "values": np.asarray(values).reshape(len(ids), -1).tolist(),
            }
            for arm, values in (("methods", actual), ("reference", expected))
        }
    return {
        "cli": {
            "route": "standalone C ABI probe and direct Python reference",
            "outputs": observed,
        }
    }


NATIVE_R = "native-anchor-r-prediction-full/dev-release"
R_ARMS = ("methods", "cpp", "reference")


def r_job(scope, root: Path, runner: dict):
    """The archived three-arm R job of the scope, pointed at the candidate C++ runner.

    The campaign's ``{mode}-methods``, ``{mode}-cpp`` and ``{mode}-reference`` runs come
    from these jobs: ``methods`` fits the R binding role, ``cpp`` sends the same role to
    the standalone C++ runner from a nirs4all controller, and ``reference`` fits the R
    reference.
    """
    jobs = json.loads((root / NATIVE_R / "jobs.json").read_text())
    selected = [
        job
        for job in jobs
        if (job["method"], job["scenario"], job["fixture_sha256"])
        == (scope["method"], scope["scenario"], scope["fixture_sha256"])
    ]
    if len(selected) != 1 or set(selected[0]["recipes"]) != set(R_ARMS):
        raise ValueError("Expected exactly one archived three-arm R job")
    return {**selected[0], "cpp": runner}


def r_paired(scope, job, root: Path, library: Path, mode: str):
    """Run the archived R job in ``mode`` with the candidate library preloaded."""
    runs = {run["id"]: run for run in scope["runs"]}
    with tempfile.TemporaryDirectory(prefix="failed-scope-r-") as folder:
        request, result = Path(folder, "jobs.json"), Path(folder, "out.json")
        request.write_text(json.dumps([job]))
        environment = {
            **os.environ,
            "LD_PRELOAD": str(library),
            "N4M_LIB_PATH": str(library),
            "N4M_LIBRARY_PATH": str(library),
            "N4M_ANCHORED_LIBRARY_SHA256": sha256(library.read_bytes()),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        completed = subprocess.run(
            ["Rscript", "--vanilla", str(R_DRIVER), mode, str(request), str(result)],
            check=False,
            env=environment,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            return {
                "not_executed": f"R driver exited {completed.returncode}: "
                + completed.stderr.strip()[-400:]
            }
        record = json.loads(result.read_text())[job["id"]]
    if "error" in record:
        # The driver fits the three arms together; a failed arm leaves the whole job
        # without candidate operands rather than mixing builds.
        return {"not_executed": f"R driver ({mode}): {record['error']}"}
    expected_folds = [
        [job["fit_ids"][index - 1] for index in fold["validation"]]
        for fold in job["folds"]
    ]
    outputs = {}
    for arm in R_ARMS:
        values = record["arms"][arm]
        if [fold["sample_ids"] for fold in values["folds"]] != expected_folds:
            raise ValueError(f"{arm}: the R driver ran other calibration folds")
        identifier = f"{mode}-{arm}-dev-release"
        if (
            mode == "sdk"
            and values["recipe_sha256"] != runs[identifier]["recipe_sha256"]
        ):
            raise ValueError(f"{identifier}: the R SDK read another recipe")
        outputs[identifier] = {
            "sample_ids": record["query_ids"],
            "values": values["values"],
            "folds": values["folds"],
        }
    runtime = record["runtime"]
    route = f"archived three-arm R job ({mode})"
    if mode == "sdk":
        package = Path(runtime["r_sdk_path"]).resolve().relative_to(root.resolve())
        route += (
            f", nirs4all R {runtime['r_sdk_version']} from $campaign_root/{package}"
        )
    return {
        "route": route,
        "methods_revision": runtime["methods_revision"],
        "outputs_by_id": outputs,
    }


def exact_control(job, outputs, root: Path):
    """Score each binary64 arm against the 60-digit evaluation of the declared operation."""
    from benchmarks.cross_binding.kernel_pls_exact_control import (
        DIGITS,
        exact_outputs,
        scores_against_exact,
    )

    exact = exact_outputs(job)
    archived = json.loads((root / NATIVE_R / "cli.json").read_text())[job["id"]]["arms"]
    return {
        "operation": "sigmoid Gram, training-mean centring, single-response PLS on the centred Gram",
        "arithmetic": f"{DIGITS}-digit decimal from the exact binary64 fixture values",
        "candidate_cpp_controller": scores_against_exact(
            outputs["cli-cpp-dev-release"], exact
        ),
        "candidate_r_binding": scores_against_exact(
            outputs["cli-methods-dev-release"], exact
        ),
        "archived_cpp_controller": scores_against_exact(archived["cpp"], exact),
        "archived_r_binding": scores_against_exact(archived["methods"], exact),
        "reference": scores_against_exact(outputs["cli-reference-dev-release"], exact),
    }


def r_executions(scope, root: Path, library: Path, runner: dict):
    job = r_job(scope, root, runner)
    executions = {
        mode: r_paired(scope, job, root, library, mode) for mode in ("cli", "sdk")
    }
    if scope["method"] == "models.pls.kernel" and "outputs_by_id" in executions["cli"]:
        executions["cli"]["exact_control"] = exact_control(
            job, executions["cli"]["outputs_by_id"], root
        )
    return executions


def stack_binding(inputs, recipe, method):
    from benchmarks.cross_binding.run_stack_sdk_qualification import METHODS, measure

    outputs = {}
    for mode, schedule in (("cli", "direct"), ("sdk", "dag-ml")):
        step = deepcopy(recipe)
        step["pipeline"][-1]["qualification_route"] = schedule
        outputs[mode] = measure(inputs, step, METHODS[method])["outputs"]
    return outputs


def stack_anchor(scope, root, inputs, recipe, library, stack):
    """Re-execute both canonical C++ compositions, preserving their recorded schedules."""
    from benchmarks.cross_binding.run_archived_stack_dag import (
        evaluate,
        worker_identity,
    )

    cli, dag, worker, anchor = stack
    sys.path[:0] = [str(dag / "scripts"), str(dag / "examples/adapters")]
    import methods_stack_process_controller as adapter
    from test_process_nested_stack import branch

    filename = f"{scope['method']}-{scope['scenario']}.json"
    workload_path = root / "nested-stack-sdk-probe" / filename
    workload = json.loads(workload_path.read_bytes())
    if (
        workload["fixture_sha256"] != scope["fixture_sha256"]
        or workload["dataset"] != inputs
    ):
        raise ValueError(f"{filename}: the native composition uses another dataset")

    os.environ.update(DAGML_STACK_BACKEND="cpp", DAGML_STACK_CPP_FIT=str(worker))
    archive = {
        "recipe": recipe,
        "dataset": inputs,
        "run": {"method": scope["method"]},
        "result": {"outputs": workload["outputs"]},
    }
    try:
        with tempfile.TemporaryDirectory(prefix="recheck-stack-anchor-") as work:
            standalone, _, _ = evaluate(
                cli,
                dag,
                adapter,
                branch,
                Path(work),
                archive,
                float("inf"),
            )
        worker_identity(adapter, "cpp", sha256(library.read_bytes()))
    finally:
        adapter._close_hosts()

    result = subprocess.run(
        [str(anchor), str(workload_path)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LD_PRELOAD": str(library), "LD_DEBUG": "libs"},
    )
    loaded = [
        Path(line.split("calling init:", 1)[1].strip()).resolve()
        for line in result.stderr.splitlines()
        if "calling init:" in line and "libn4m.so" in line
    ]
    if loaded != [library]:
        raise ValueError(f"{filename}: the SDK anchor loaded {loaded!r}")
    native = json.loads(result.stdout)
    if (
        native["entry_point"]
        != "nirs4all::pipeline_workflow::run_nested_stack_pipeline"
    ):
        raise ValueError(f"{filename}: unexpected SDK stack entry point")
    observations = native["observations"]
    if not isinstance(observations, list):
        observations = [observations]
    oof = {}
    for campaign, record in zip(workload["campaigns"], observations, strict=True):
        if campaign["prediction_sample_ids"] != record["sample_ids"]:
            raise ValueError(f"{filename}: different SDK stack sample IDs")
    original = json.loads(
        workload_path.with_suffix(".json.cpp-sdk-dev-release.json").read_bytes()
    )
    if [r["recipe_sha256"] for r in observations] != [
        r["recipe_sha256"] for r in original["observations"]
    ]:
        raise ValueError(f"{filename}: different SDK stack recipes")
    for record in observations[:-1]:
        for sample, value in zip(record["sample_ids"], record["values"], strict=True):
            if sample in oof:
                raise ValueError(f"{filename}: duplicated validation sample {sample}")
            oof[sample] = value
    values = {
        "oof_prediction": oof,
        "heldout_prediction": dict(
            zip(
                observations[-1]["sample_ids"],
                observations[-1]["values"],
                strict=True,
            )
        ),
    }
    sdk = []
    for output in workload["outputs"]:
        actual = values[output["name"]]
        if actual.keys() != set(output["sample_ids"]):
            raise ValueError(f"{filename}: different SDK stack output identities")
        sdk.append(
            {**output, "values": [actual[sample] for sample in output["sample_ids"]]}
        )
    return {"cli": standalone, "sdk": sdk}


def python_stack(scope, fixture, root, library, stack, variants):
    fixture_root, case = fixture
    route = case["routes"][0]
    inputs, recipe = (
        read_record(fixture_root, route[key]) for key in ("dataset", "recipe")
    )
    method = scope["method"]
    native = stack_anchor(scope, root, inputs, recipe, library, stack)
    binding = stack_binding(inputs, recipe, method)
    executions = {
        mode: {
            "route": f"C++ composition and Python stack estimator ({mode})",
            "outputs_by_id": {
                f"{mode}-methods": binding[mode],
                "cli-cpp-composed-dev-release"
                if mode == "cli"
                else "sdk-cpp-nested-dev-release": native[mode],
            },
        }
        for mode in ("cli", "sdk")
    }
    for build, variant in variants.items():
        process = subprocess.run(
            [sys.executable, "-m", __spec__.name, "--stack-worker", method],
            input=json.dumps({"inputs": inputs, "recipe": recipe}),
            text=True,
            capture_output=True,
            check=False,
            env={
                **os.environ,
                "N4M_LIB_PATH": str(variant),
                "N4M_LIBRARY_PATH": str(variant),
            },
        )
        if process.returncode:
            raise ValueError(f"{method}/{build}: {process.stderr[-3000:]}")
        values = json.loads(process.stdout)
        if values["library_sha256"] != sha256(variant.read_bytes()):
            raise ValueError(f"{method}/{build}: the process loaded another library")
        for mode in executions:
            executions[mode]["outputs_by_id"][f"{mode}-python-nested-{build}"] = values[
                mode
            ]
    return executions


def execute(scope, fixtures, args, probe, runner):
    method = scope["method"]
    if method in {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}:
        key = (method, scope["scenario"], scope["fixture_sha256"])
        return python_stack(
            scope, fixtures[key], args.root, args.library, args.stack, args.variants
        )
    runs = {run["id"]: run for run in scope["runs"]}
    if any(
        run["role"] == "reference" and run.get("reference_role", "primary") == "primary"
        and run["language"] == "R"
        for run in runs.values()
    ):
        if runner is None:
            raise ValueError("R scopes need the candidate C++ role runner (--runner)")
        return r_executions(scope, args.root, args.library, runner)
    key = (method, scope["scenario"], scope["fixture_sha256"])
    if key not in fixtures:
        key = (method, scope["scenario"].removesuffix(MATCHED), scope["fixture_sha256"])
    return {
        **python_cli(scope, fixtures[key], probe),
        **python_sdk(scope, fixtures[key]),
    }


def operand(run, executions):
    """Map an archived run to the output executed for its role and mode, if any."""
    if run["mode"] not in executions:
        return None
    execution = executions[run["mode"]]
    if "not_executed" in execution:
        return None
    if "outputs_by_id" in execution:
        return execution["outputs_by_id"].get(run["id"])
    outputs = execution["outputs"]
    if run["role"] == "reference" and run.get("reference_role", "primary") == "primary":
        return outputs.get("reference")
    if run["role"] == "native" and "reference" in outputs:
        return outputs.get("methods")
    if run["id"] in {"cli-methods", "sdk-methods"}:
        return outputs.get("methods")
    return None


def observed_delta(left, right, metric):
    if metric == "Maximum fold relative RMSE":
        return max(
            reference_parity(a["values"], b["values"], 0).rmse_rel
            for a, b in zip(left["folds"], right["folds"], strict=True)
        )
    a, b = field_pair(left, right, metric)
    if metric == "Relative RMSE":
        return reference_parity(a["values"], b["values"], 0).rmse_rel
    actual, expected = align_outputs(
        np.atleast_1d(a["values"]), np.atleast_1d(b["values"])
    )
    return float(np.max(np.abs(actual - expected)))


def replay_scope(scope, failed, fixtures, args, probe, runner=None):
    executions = execute(scope, fixtures, args, probe, runner)
    runs = {run["id"]: run for run in scope["runs"]}
    operands = {}
    outputs = {}
    for identifier, run in runs.items():
        output = operand(run, executions)
        if output is None:
            continue
        outputs[identifier] = output
        observed_sha256 = sha256(output)
        operands[identifier] = {
            "role": run["role"],
            "implementation": run["implementation"],
            "archived_output_sha256": run["output_sha256"],
            "candidate_output_sha256": observed_sha256,
            "reproduces_archive": observed_sha256 == run["output_sha256"],
        }
    for edge in failed:
        for side in ("left", "right"):
            if edge[side] not in outputs:
                raise ValueError(
                    f"{scope['scenario']}: missing {edge[side]} from {executions.keys()}"
                )
    comparisons = []
    for edge in scope["comparisons"]:
        metric = edge["metric"]
        if not (
            edge["status"] in {"pass", "fail"}
            and edge["left"] in outputs
            and edge["right"] in outputs
            and (
                edge["status"] == "fail"
                or metric in {"Relative RMSE", "Maximum fold relative RMSE"}
                or metric.startswith("Maximum absolute error")
                or metric.endswith(" · elementwise_allclose")
            )
        ):
            continue
        actual, expected = (outputs[edge[side]] for side in ("left", "right"))
        result = score_output(
            edge,
            {**runs[edge["left"]], "output": actual},
            {**runs[edge["right"]], "output": expected},
            metric,
        )
        if result["rule"] == "declared":
            raise ValueError(
                f"{scope['scenario']}: no current output comparator for {metric}"
            )
        entry = {
            "mode": edge["mode"],
            "left": edge["left"],
            "right": edge["right"],
            "metric": metric,
            "archived": {
                "status": edge["status"],
                "score": edge["validation"]["score"],
            },
            "candidate": {
                "status": "pass" if result["within_budget"] else "fail",
                "basis": "both operands executed",
                "delta": observed_delta(actual, expected, metric),
                "validation": result,
                **{
                    key: result[key]
                    for key in ("score", "within_budget", "rms_ratio")
                    if key in result
                },
            },
        }
        comparisons.append(entry)
    return {
        "method": scope["method"],
        "scenario": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "routes": {
            mode: value["route"]
            for mode, value in executions.items()
            if "route" in value
        },
        **next(
            (
                {"exact_control": value["exact_control"]}
                for value in executions.values()
                if "exact_control" in value
            ),
            {},
        ),
        "operands": operands,
        "comparisons": comparisons,
    }


def native_revision(library):
    """Return the source revision embedded in a libn4m build."""
    handle = ctypes.CDLL(str(library))
    handle.n4m_get_git_revision.restype = ctypes.c_char_p
    return handle.n4m_get_git_revision().decode()


def main(argv=None):
    if len(sys.argv) == 3 and sys.argv[1] == "--stack-worker":
        from n4m._ffi import library_path

        payload = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            output = stack_binding(payload["inputs"], payload["recipe"], sys.argv[2])
        output["library_sha256"] = sha256(Path(library_path()).read_bytes())
        print(json.dumps(output, allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, required=True, help="Archived campaign measurement root"
    )
    parser.add_argument("--library", type=Path, required=True, help="Candidate libn4m")
    parser.add_argument(
        "--runner",
        type=Path,
        help="Candidate n4m_standalone_role_runner for the archived R C++ controller arm",
    )
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument(
        "--stack",
        nargs=4,
        type=Path,
        metavar=("DAG_CLI", "DAG_SOURCE", "ROLE_WORKER", "SDK_ANCHOR"),
    )
    parser.add_argument(
        "--variant", nargs=2, action="append", default=[], metavar=("BUILD", "LIBRARY")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    library = args.library = args.library.resolve(strict=True)
    args.variants = {
        name: Path(path).resolve(strict=True) for name, path in args.variant
    }
    stack_methods = {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}
    if not args.method or stack_methods.intersection(args.method):
        if args.stack is None or set(args.variants) != set(STACK_BUILDS):
            parser.error(
                "Stack rechecks require --stack and one library for each variant build"
            )
        args.stack = tuple(path.resolve(strict=True) for path in args.stack)
    import n4m
    from n4m._ffi import library_path

    from benchmarks.cross_binding.spectral_estimator_probe import find_probe

    if Path(library_path()).resolve() != library:
        raise SystemExit(
            f"The Python binding loads {library_path()}, not the candidate {library}"
        )
    raw = args.campaign.read_bytes()
    campaign = json.loads(gzip.decompress(raw))
    fixtures = manifest_cases(args.root)
    probe = {
        "route": "spectral_probe",
        "executable": find_probe(library),
        "library": library,
        "revision": native_revision(library),
        "version": n4m.version(),
    }
    runner = (
        {
            "executable": str(args.runner.resolve()),
            "revision": native_revision(library),
            "library": str(library),
        }
        if args.runner
        else None
    )
    scopes = []
    for scope, failed in failed_scopes(campaign, set(args.method)):
        print(scope["method"], scope["scenario"], flush=True)
        scopes.append(replay_scope(scope, failed, fixtures, args, probe, runner))
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "cpp",
            "bindings/python/src",
            "benchmarks/cross_binding",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    receipt = {
        "schema": SCHEMA,
        "campaign_sha256": sha256(raw),
        "validation_policy": POLICY,
        "candidate": {
            "source_revision": revision,
            "source_tree_clean": not dirty,
            "native_library_sha256": sha256(library.read_bytes()),
            "native_library_revision": native_revision(library),
            "replay_driver_sha256": sha256(Path(__file__).read_bytes()),
            "variants": {
                build: {
                    "sha256": sha256(path.read_bytes()),
                    "revision": native_revision(path),
                }
                for build, path in args.variants.items()
            },
            **(
                {
                    "stack_driver_sha256": [
                        sha256(path.read_bytes())
                        for path in args.stack
                        if path.is_file()
                    ]
                }
                if args.stack
                else {}
            ),
            **(
                {"role_runner_sha256": sha256(Path(runner["executable"]).read_bytes())}
                if runner
                else {}
            ),
        },
        "scopes": scopes,
    }
    args.out.write_text(
        json.dumps(receipt, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    sys.exit(main())
