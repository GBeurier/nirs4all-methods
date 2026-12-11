# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived failed campaign scopes against a candidate Methods build.

The archived campaign and its verdicts are inputs only. For every scope with a
failed comparison, the operands that can be executed locally are executed again
with the candidate library and the current reference adapters:

* Python operands through the public SDK fixture drivers;
* the paired R regression driver (``cli`` mode) for R references;
* the Python stack estimators, compared with the archived C++ composition.

An operand whose implementation is unchanged must reproduce its archived output
digest; the receipt records this control. The candidate pair is scored with the
campaign comparator under the archived metric. Every archived operand that was
not executed again is listed as such and never scored with candidate outputs.
"""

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
from copy import deepcopy
from pathlib import Path

from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualification_validation import POLICY, score_output

REPO = Path(__file__).resolve().parents[2]
R_DRIVER = (
    REPO / "benchmarks/cross_binding/qualification_drivers/r_regression_reference.R"
)
SCHEMA = "nirs4all-methods.campaign-failure-replay.v1"
MATCHED = "-matched-routes"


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


def python_stack(scope, fixture):
    from benchmarks.cross_binding.run_stack_sdk_qualification import METHODS, measure

    root, case = fixture
    route = case["routes"][0]
    inputs, recipe = (read_record(root, route[key]) for key in ("dataset", "recipe"))
    executions = {}
    # The archived cli-methods operand fits the estimator directly; sdk-methods runs the
    # same estimator through nirs4all.run with the DAG-ML engine.
    for mode, schedule in (("cli", "direct"), ("sdk", "dag-ml")):
        step = deepcopy(recipe)
        step["pipeline"][-1]["qualification_route"] = schedule
        result = measure(inputs, step, METHODS[scope["method"]])
        executions[mode] = {
            "route": f"n4m Python stack estimator ({schedule})",
            "outputs": {"methods": result["outputs"]},
        }
    return executions


def execute(scope, fixtures, root: Path, library: Path, runner: dict | None):
    method = scope["method"]
    if method in {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}:
        key = (method, scope["scenario"], scope["fixture_sha256"])
        return python_stack(scope, fixtures[key])
    runs = {run["id"]: run for run in scope["runs"]}
    if any(
        run["role"] == "reference" and run["language"] == "R" for run in runs.values()
    ):
        if runner is None:
            raise ValueError("R scopes need the candidate C++ role runner (--runner)")
        return r_executions(scope, root, library, runner)
    key = (method, scope["scenario"], scope["fixture_sha256"])
    if key not in fixtures:
        key = (method, scope["scenario"].removesuffix(MATCHED), scope["fixture_sha256"])
    return python_sdk(scope, fixtures[key])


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
    if run["role"] == "reference":
        return outputs.get("reference")
    if run["role"] == "native" and "reference" in outputs:
        return outputs.get("methods")
    if run["id"] in {"cli-methods", "sdk-methods"}:
        return outputs.get("methods")
    return None


def replay_scope(scope, failed, fixtures, root, library, runner=None):
    executions = execute(scope, fixtures, root, library, runner)
    runs = {run["id"]: run for run in scope["runs"]}
    operands = {}
    # Operands of the failed comparisons, then any other archived run the candidate
    # executed (for example the R binding beside the C++ controller).
    identifiers = [i for edge in failed for i in (edge["left"], edge["right"])]
    identifiers += [
        i
        for execution in executions.values()
        for i in execution.get("outputs_by_id", ())
    ]
    for identifier in dict.fromkeys(identifiers):
        run = runs[identifier]
        output = operand(run, executions)
        operands[identifier] = {
            "role": run["role"],
            "implementation": run["implementation"],
            "archived_output_sha256": run["output_sha256"],
            **(
                {
                    "candidate_output_sha256": sha256(output),
                    "reproduces_archive": sha256(output) == run["output_sha256"],
                }
                if output is not None
                else {"executed": False}
            ),
        }
        if output is not None:
            operands[identifier]["_output"] = output
    comparisons = []
    for edge in failed:
        left, right = (operands[edge[key]] for key in ("left", "right"))
        entry = {
            "mode": edge["mode"],
            "left": edge["left"],
            "right": edge["right"],
            "metric": edge["metric"],
            "archived": {
                "status": edge["status"],
                "score": edge["validation"]["score"],
            },
        }
        executed_left, executed_right = "_output" in left, "_output" in right
        if executed_left and executed_right:
            basis = "both operands executed with the candidate"
        elif (executed_left or executed_right) and runs[
            edge["right"] if executed_left else edge["left"]
        ]["implementation"].startswith("C++ Methods roles"):
            basis = "candidate operand versus the archived C++ composition (not executed again)"
        else:
            entry["candidate"] = {"status": "not executed"}
            comparisons.append(entry)
            continue
        actual = (
            left["_output"] if executed_left else archived_output(scope, edge["left"])
        )
        expected = (
            right["_output"]
            if executed_right
            else archived_output(scope, edge["right"])
        )
        if actual is None or expected is None:
            entry["candidate"] = {"status": "not executed"}
        else:
            result = score_output(
                edge,
                {"output": actual, "role": left["role"]},
                {"output": expected, "role": right["role"]},
                edge["metric"],
            )
            entry["candidate"] = {
                "status": "pass" if result["within_budget"] else "fail",
                "basis": basis,
                **{
                    key: result[key]
                    for key in ("score", "within_budget")
                    if key in result
                },
                **({"rms_ratio": result["rms_ratio"]} if "rms_ratio" in result else {}),
            }
        comparisons.append(entry)
    for value in operands.values():
        value.pop("_output", None)
    executed_ids = {
        key for key, value in operands.items() if value.get("executed", True)
    }
    return {
        "method": scope["method"],
        "scenario": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "routes": {
            mode: value["route"]
            for mode, value in executions.items()
            if "route" in value
        },
        **(
            {"unexecuted_modes": unexecuted}
            if (
                unexecuted := {
                    mode: value["not_executed"]
                    for mode, value in executions.items()
                    if "not_executed" in value
                }
            )
            else {}
        ),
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
        "not_executed": sorted(run for run in runs if run not in executed_ids),
    }


ARCHIVED_OUTPUTS: dict = {}


def archived_output(scope, identifier):
    return ARCHIVED_OUTPUTS.get((scope["method"], scope["scenario"], identifier))


def load_composed_outputs(root: Path):
    """Archived C++ composition outputs (the native anchor of the stack scopes)."""
    for path in sorted((root / "native-composed-current-cli-v1").glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("status") != "pass":
            continue
        method, scenario = path.stem.split("-", 1)
        for identifier in (
            "cli-cpp-composed-dev-release",
            "sdk-cpp-nested-dev-release",
        ):
            ARCHIVED_OUTPUTS[(method, scenario, identifier)] = record["outputs"]


def native_revision(library):
    """Return the source revision embedded in a libn4m build."""
    handle = ctypes.CDLL(str(library))
    handle.n4m_get_git_revision.restype = ctypes.c_char_p
    return handle.n4m_get_git_revision().decode()


def main(argv=None):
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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    library = args.library.resolve()
    from n4m._ffi import library_path

    if Path(library_path()).resolve() != library:
        raise SystemExit(
            f"The Python binding loads {library_path()}, not the candidate {library}"
        )
    raw = args.campaign.read_bytes()
    campaign = json.loads(gzip.decompress(raw))
    fixtures = manifest_cases(args.root)
    load_composed_outputs(args.root)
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
        scopes.append(replay_scope(scope, failed, fixtures, args.root, library, runner))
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
            **(
                {"role_runner_sha256": sha256(Path(runner["executable"]).read_bytes())}
                if runner
                else {}
            ),
        },
        "archived_verdicts": "unchanged; this receipt does not alter the campaign",
        "scopes": scopes,
    }
    args.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(main())
