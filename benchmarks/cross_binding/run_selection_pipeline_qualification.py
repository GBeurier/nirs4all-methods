# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify matched deterministic feature-selection pipelines across R and Octave hosts.

Each case fits ``selector -> SIMPLS PLS`` on one materialized calibration
partition and evaluates one held-out partition through four pipelines:

* ``r-reference``: the R SDK runs an independent R selection policy (base R
  with ``pls``, or ``plsVarSel`` for VIP and selectivity-ratio ranking)
  followed by ``pls::plsr`` inside one ``nirs4all_controller``.
* ``r-methods``: the R SDK fits the portable n4m role recipe
  ``n4m:<selector> -> n4m:models.pls.pls_regression`` with
  ``nirs4all_fit_role_recipe``.
* ``octave-dag-mex``: DAG-ML drives one calibration-only REFIT of the same
  role recipe in an Octave worker through the public ``n4m.RolePipeline``
  MEX. A second, target-free Octave worker hydrates the exported states and
  predicts the held-out rows, which the host supplies in reverse order.
* ``core-wasm``: the Core JavaScript SDK fits the same role recipe with
  ``N4mRolePipeline.fit`` on the Methods WASM binding, then transforms and
  predicts the held-out rows.

Profiles listed in ``THIRD_PARTY_DISCREPANCIES`` add an ``r-third-party-*``
pipeline for a genuinely different published definition of the operation. It
runs and is archived like the others, but its comparisons are reported as
documented discrepancies, not as gates.

The runner compares ordered selected feature IDs, masks, held-out
projections, the fitted N4ME selector states and held-out predictions. Core
seals every pipeline in a results-only archive. Fresh R processes then refit
each archived R recipe and must reproduce its outputs exactly.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding import pipeline_qualification as evidence
from benchmarks.cross_binding.qualify_registry_selectors import (
    NO_FOLDS,
    PROFILES,
    RANKS,
)
from benchmarks.cross_binding.run_r_prediction_qualification import (
    TOLERANCE,
    r_environment,
    sha256,
    source_sha256,
)
from benchmarks.parity_timing import registry

# Selection policies without random draws; the stochastic selectors need a
# shared-RNG protocol and are outside this cohort (the selectors that follow a
# published implementation are qualified by qualify_selector_published.py).
DETERMINISTIC = (
    "bipls_select",
    "shaving_select",
    "sipls_select",
    "spa_select",
    "stability_select",
    "t2_select",
    "variable_select_coef",
    "variable_select_sr",
    "variable_select_vip",
    "vip_spa_select",
    "wvc_select",
    "wvc_threshold_select",
)
# (label, seed, calibration rows, features, held-out rows, generator)
DESIGNS = (
    ("correlated-48x16", 1089, 48, 16, 12, "correlated"),
    ("correlated-58x20", 1193, 58, 20, 12, "correlated"),
    ("smooth-wide-36x48", 20261204, 36, 48, 10, "smooth"),
)
COMPONENTS = 2
PLS = "models.pls.pls_regression"
PLS_PARAMS = {
    "center_x": True,
    "center_y": True,
    "scale_x": False,
    "scale_y": False,
    "solver": "simpls",
}
R_PLS_PARAMS = {
    "ncomp": COMPONENTS,
    "center": True,
    "scale": False,
    "validation": "none",
    "method": "simpls",
}
DRIVER = Path(__file__).with_name("run_selection_pipeline_qualification.R")
WASM_DRIVER = Path(__file__).with_name("run_selection_pipeline_qualification.mjs")
TESTED_NODE = "model"
# Pinned R libraries that may supply an independent selection policy.
R_LIBRARIES = {"pls": "2.8.5", "mdatools": "0.15.0", "plsVarSel": "0.10.0"}
ROLE_REFERENCES = {
    "variable_select_vip": registry._PlsVipRankReference,
    "variable_select_sr": registry._PlsSrRankReference,
}
# Genuinely different third-party definitions of the same operation. Their
# pipelines run and are archived, but their comparisons are reported as
# documented discrepancies, not as gates.
THIRD_PARTY_DISCREPANCIES = {
    "variable_select_vip": {"mdatools-projection-weights": registry._VipSimplsProjectionRankReference},
}
DISCREPANCY = "third-party-discrepancy"
DAG_NODE = "model:selection-pls"


def design_matrix(kind, seed, rows, features, held_out):
    """Generate calibration and held-out rows from one known linear model."""
    if kind == "correlated":
        # The calibration rows are those of qualify_registry_selectors.cases().
        def draw(rng, n):
            x = rng.normal(size=(n, features))
            x[:, 1] += x[:, 0] * 0.5
            x[:, 5] -= x[:, 4] * 0.4
            y = 2.1 * x[:, 0] - 1.2 * x[:, 4] + 0.9 * x[:, 9] + 0.4 * rng.normal(size=n)
            return x, y

        (x_fit, y_fit), (x_eval, y_eval) = (
            draw(np.random.default_rng(seed), rows),
            draw(np.random.default_rng(seed + 1), held_out),
        )
        return x_fit, y_fit, x_eval, y_eval
    rng = np.random.default_rng(seed)
    n = rows + held_out
    z = rng.normal(size=(n, 5))
    axis = np.linspace(0.15, 2.8, features)
    x = z @ np.cos(np.arange(1, 6)[:, None] * axis) + np.sin(axis)
    x += rng.normal(0, 0.13, size=(n, features))
    y = z @ np.array([0.8, -0.5, 0.25, 0.4, -0.1]) + rng.normal(0, 0.12, size=n)
    return x[:rows], y[:rows], x[rows:], y[rows:]


def materialize(label, seed, rows, features, held_out, kind):
    x_fit, y_fit, x_eval, y_eval = design_matrix(kind, seed, rows, features, held_out)
    names = [f"feature-{i:03d}" for i in range(features)]

    def partition(role, x, y):
        return {
            "sample_ids": [f"{label}:{role}:{i:03d}" for i in range(len(x))],
            "feature_names": names,
            "x": x.tolist(),
            "y": y.tolist(),
        }

    return {
        "fit": partition("fit", x_fit, y_fit),
        "evaluate": partition("evaluate", x_eval, y_eval),
    }


def reference_policy(name, reference, options):
    """Describe one independent R selection policy as a saved recipe step."""
    library = reference.library_name
    if R_LIBRARIES.get(library) != reference.library_version:
        raise ValueError(f"{name}: unpinned reference library {library}")
    if isinstance(reference, registry._PlsVarSelRReference):
        body = reference._r_call(None, None)
        score = "VIP" if name == "variable_select_vip" else "SR"
        if score == "VIP":
            # Orthogonal-scores PLS is the NIPALS implementation in pls.
            body = body.replace("method='kernelpls'", "method='oscorespls'")
        source = (
            f"y <- drop(Y)\nplsr <- pls::plsr\n{score} <- plsVarSel::{score}\n"
            + body
            # The registry mask adapters sort indices. The pipeline also compares rank order.
            + "selected <- o[seq_along(selected)]\n"
        )
    else:
        if type(reference)._r_inputs is not registry._PlsMaskReference._r_inputs:
            raise ValueError(f"{name}: the reference consumes external draws or inputs")
        source = reference._r_selection().strip() + "\n"
    return {
        "call": type(reference).__name__,
        "params": {"n_components": COMPONENTS, **options},
        "library": library,
        "library_version": reference.library_version,
        "policy_source": "benchmarks/parity_timing/registry.py",
        "r_source": source,
        "r_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def selector_profile(name):
    """Return the catalog method, native parameters and independent R policies.

    The first policy is the comparable reference. Registry definitions listed
    in ``THIRD_PARTY_DISCREPANCIES`` follow as separately gated alternatives.
    """
    options = PROFILES[name]
    short = "variable_select" if name in RANKS else name.removesuffix("_select")
    params = {"n_components": COMPONENTS, **options}
    if name in RANKS:
        params["rank_method"] = RANKS[name]
    if short not in NO_FOLDS:
        # Three contiguous calibration folds, as in the R reference objective.
        params["cv"] = 3
    arguments = {"n_components": COMPONENTS, **options}
    reference = ROLE_REFERENCES.get(name, registry.get_method(name).r_reference)
    policies = [
        (
            "r-reference",
            "reference",
            reference_policy(name, reference(**arguments), options),
        )
    ]
    for label, factory in THIRD_PARTY_DISCREPANCIES.get(name, {}).items():
        policies.append(
            (
                f"r-third-party-{label}",
                DISCREPANCY,
                reference_policy(name, factory(**arguments), options),
            )
        )
    return f"selection.{short}", params, policies


def r_plan(method, params, policies):
    def recipe(model):
        return {
            "language": "R",
            "pipeline": [
                {"id": "input", "kind": "input", "inputs": []},
                {"id": TESTED_NODE, "kind": "model", "inputs": ["input"], **model},
            ],
        }

    return [
        {
            "id": "r-methods",
            "role": "methods",
            "recipe": recipe(
                {
                    "entrypoint": "nirs4all_fit_role_recipe",
                    "library": "n4m",
                    "library_version": "1.6.0",
                    "steps": [
                        {"class": f"n4m:{method}", "params": params},
                        {
                            "class": f"n4m:{PLS}",
                            "params": {"n_components": COMPONENTS, **PLS_PARAMS},
                        },
                    ],
                }
            ),
        },
        *(
            {
                "id": identifier,
                "role": role,
                "recipe": recipe(
                    {
                        "entrypoint": "nirs4all_controller",
                        "steps": [
                            policy,
                            {
                                "call": "pls::plsr",
                                "library": "pls",
                                "library_version": R_LIBRARIES["pls"],
                                "params": R_PLS_PARAMS,
                            },
                        ],
                    }
                ),
            }
            for identifier, role, policy in policies
        ),
    ]


def run_r(args, env, dataset, plan, method, scenario):
    with TemporaryDirectory(prefix="r-selection-") as directory:
        data_path, plan_path = (
            Path(directory) / name for name in ("dataset.json", "plan.json")
        )
        evidence.write_json(data_path, dataset)
        evidence.write_json(plan_path, plan)
        result = json.loads(
            subprocess.check_output(
                [
                    args.rscript,
                    "--vanilla",
                    str(DRIVER),
                    str(plan_path),
                    str(data_path),
                    method,
                    scenario,
                ],
                text=True,
                env=env,
            )
        )
    runs = result["runs"]
    if (result["method_id"], result["scenario"]) != (method, scenario) or [
        (run["id"], run["role"], run["recipe"]) for run in runs
    ] != [(alt["id"], alt["role"], alt["recipe"]) for alt in plan]:
        raise ValueError(
            f"{scenario}: the R driver returned another identity or recipe"
        )
    for run in runs:
        runtime = run["runtime"]
        expected = {
            "language_version": "4.3.3",
            "n4m": "1.6.0+abi.2.25.0",
            "pls": R_LIBRARIES["pls"],
            "mdatools": R_LIBRARIES["mdatools"],
            "native_sha256": args.native_sha256,
            "sdk_version": args.r_sdk_version,
            "sdk_revision": args.r_sdk_revision,
            "sdk_source_sha256": args.sdk_hash,
        }
        if any(runtime.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{scenario}: unexpected R runtime {runtime}")
    return runs


def selection_output(ids, values, columns, features, **fields):
    mask = [0] * len(features)
    for column in columns:
        mask[column] = 1
    return {
        "name": "selected-spectra",
        "sample_ids": ids,
        "values": values,
        "selected_columns": columns,
        "selected_feature_names": [features[i] for i in columns],
        "selection_mask": mask,
        **fields,
    }


def run_octave(args, adapter, dataset, method, params, label, work):
    """Execute the DAG REFIT/replay route and read the Octave-fitted selector state."""
    from dag_ml import _dag_ml as dag_native
    from n4m.roles._base import NativeEstimator

    from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
        ENTRYPOINTS,
        OWNER_ADAPTER,
        OWNER_DRIVER,
        file_sha256,
        run_dag_octave,
    )

    steps = [
        {"methodId": method, "params": params},
        {"methodId": PLS, "params": PLS_PARAMS},
    ]
    # DAG-ML identifiers are limited to 128 bytes; derive a short stable label.
    dag_label = "sel-" + hashlib.sha256(label.encode()).hexdigest()[:12]
    predictions, runtime, dsl, payload = run_dag_octave(
        args, adapter, dataset, steps, {"n_components": COMPONENTS}, dag_label, work, node=DAG_NODE
    )
    saved = json.loads(payload.decode("utf-8"))
    # DAG-ML names each fitted column by its input binding and source feature.
    qualified = [f"data:x/{name}" for name in dataset["fit"]["feature_names"]]
    if (
        saved["schema"] != "dagml.methods.regression.v1"
        or saved["feature_names"] != qualified
        or len(saved["states"]) != 2
    ):
        raise ValueError(f"{label}: unexpected Octave REFIT artifact")
    state = bytes(saved["states"][0])
    selector = NativeEstimator.from_n4me(state)
    if selector._method_id != method:
        raise ValueError(
            f"{label}: the exported first state is not the {method} selector"
        )
    # The state keeps the native rank or pick order; transform is ascending.
    order = [int(i) for i in selector.selected_indices_]
    columns = sorted(order)
    evaluate = dataset["evaluate"]
    projected = selector.transform(np.asarray(evaluate["x"], dtype=np.float64))
    runtime.update(
        methods_revision=args.methods_revision,
        native_library_sha256=args.native_sha256,
        dag_revision=args.dag_adapter_revision,
        dag_version=importlib.metadata.version("dag-ml"),
        dag_extension_sha256=file_sha256(Path(dag_native.__file__)),
        dag_octave_adapter_sha256=file_sha256(args.dag_source / OWNER_ADAPTER),
        dag_octave_driver_sha256=file_sha256(args.dag_source / OWNER_DRIVER),
        refit_artifact_sha256=hashlib.sha256(payload).hexdigest(),
        dag_label=dag_label,
        selection_reader="n4m.roles.NativeEstimator.from_n4me on the exported REFIT "
        "selector state (Python binding, same Methods library)",
    )
    if list(ENTRYPOINTS) != runtime["entrypoints"]:
        raise ValueError(f"{label}: unexpected DAG entrypoints")
    ids = evaluate["sample_ids"]
    return {
        "id": "octave-dag-mex",
        "role": "binding",
        "mode": "in-n4a",
        "runtime": runtime,
        "recipe": {
            "language": "Octave",
            "pipeline": [
                {
                    "id": TESTED_NODE,
                    "kind": "model",
                    "inputs": [],
                    "operator": "n4m.RolePipeline",
                    "steps": steps,
                    "node_params": {"n_components": COMPONENTS},
                }
            ],
            "dag_recipe": dsl,
        },
        "outputs": [
            selection_output(
                ids,
                projected.tolist(),
                columns,
                dataset["fit"]["feature_names"],
                selection_order=order,
                fitted_feature_ids=[qualified[i] for i in columns],
                selector_state_sha256=hashlib.sha256(state).hexdigest(),
                projection_executor="n4m Python binding transform of the "
                "Octave-fitted selector state",
            ),
            {"name": "prediction", "sample_ids": ids, "values": predictions},
        ],
    }


def run_wasm(args, dataset, method, params, scenario):
    """Fit the role recipe with the Core JavaScript SDK on Methods WASM."""
    recipe = {
        "language": "JavaScript",
        "pipeline": [
            {
                "id": TESTED_NODE,
                "kind": "model",
                "inputs": [],
                "class": "N4mRolePipeline",
                "steps": [
                    {"class": f"n4m:{method}", "params": params},
                    {
                        "class": f"n4m:{PLS}",
                        "params": {"n_components": COMPONENTS, **PLS_PARAMS},
                    },
                ],
            }
        ],
    }
    with TemporaryDirectory(prefix="wasm-selection-") as directory:
        case = Path(directory) / "case.json"
        evidence.write_json(
            case, {"scenario": scenario, "recipe": recipe, "dataset": dataset}
        )
        result = json.loads(
            subprocess.check_output(
                [
                    args.node,
                    str(WASM_DRIVER),
                    "--core-sdk",
                    str(args.core_sdk),
                    "--methods-sdk",
                    str(args.methods_sdk),
                    "--case",
                    str(case),
                ],
                text=True,
            )
        )
    runtime = result["runtime"]
    if (
        result["scenario"] != scenario
        or runtime["methods_revision"] != args.methods_revision
        or runtime["methods_version"] != "1.6.0+abi.2.25.0"
    ):
        raise ValueError(f"{scenario}: unexpected Core WASM runtime {runtime}")
    return {
        "id": "core-wasm",
        "role": "binding",
        "mode": "in-n4a",
        "recipe": recipe,
        "runtime": runtime,
        "outputs": result["outputs"],
    }


def outputs(run):
    found = {output["name"]: output for output in run["outputs"]}
    if set(found) != {"selected-spectra", "prediction"}:
        raise ValueError(f"{run['id']}: expected selection and prediction outputs")
    return found["selected-spectra"], found["prediction"]


def check_projection(run, dataset):
    """Every projected held-out value must be the input value of a selected column."""
    selection, _ = outputs(run)
    evaluate = dataset["evaluate"]
    columns = selection["selected_columns"]
    expected = np.asarray(evaluate["x"])[:, columns]
    observed = np.asarray(selection["values"], dtype=np.float64)
    passed = (
        selection["sample_ids"] == evaluate["sample_ids"]
        and columns == sorted(set(columns))
        and observed.shape == expected.shape
        and np.array_equal(observed, expected)
    )
    return {
        "id": f"projection:{run['id']}",
        "kind": "projection",
        "selected": len(columns),
        "passed": bool(passed),
    }


def compare_runs(left, right, ids):
    a, p = outputs(left)
    b, q = outputs(right)
    if (
        p["sample_ids"] != ids
        or q["sample_ids"] != ids
        or a["sample_ids"] != b["sample_ids"]
    ):
        raise ValueError("Outputs do not follow the ordered held-out identities")
    rows = [
        {
            "id": f"selection:{left['id']}-vs-{right['id']}",
            "kind": "selection",
            "left_feature_ids": a["selected_feature_names"],
            "right_feature_ids": b["selected_feature_names"],
            **evidence.compare_selection(a, b),
        }
    ]
    rows[0]["passed"] = (
        rows[0]["passed"]
        and a["selected_columns"] == b["selected_columns"]
        and a["selected_feature_names"] == b["selected_feature_names"]
        and a["selection_mask"] == b["selection_mask"]
    )
    rows.append(
        {
            "id": f"selection-order:{left['id']}-vs-{right['id']}",
            "kind": "selection_order",
            "left": a["selection_order"],
            "right": b["selection_order"],
            "passed": a["selection_order"] == b["selection_order"],
        }
    )
    if "selector_state_sha256" in a and "selector_state_sha256" in b:
        rows.append(
            {
                "id": f"selector-state:{left['id']}-vs-{right['id']}",
                "kind": "n4me_state",
                "left": a["selector_state_sha256"],
                "right": b["selector_state_sha256"],
                "passed": a["selector_state_sha256"] == b["selector_state_sha256"],
            }
        )
    delta = np.asarray(p["values"], dtype=np.float64) - np.asarray(
        q["values"], dtype=np.float64
    )
    maximum = float(np.max(np.abs(delta)))
    rows.append(
        {
            "id": f"prediction:{left['id']}-vs-{right['id']}",
            "kind": "prediction",
            "max_absolute_difference": maximum,
            "tolerance": TOLERANCE,
            "passed": maximum <= TOLERANCE,
        }
    )
    return rows


def qualify_case(args, env, adapter, name, design):
    label, *spec = design
    method, params, policies = selector_profile(name)
    scenario = f"{name.removesuffix('_select')}-{label}"
    dataset = materialize(label, *spec)
    plan = r_plan(method, params, policies)
    methods, control, *third_party = run_r(args, env, dataset, plan, method, scenario)
    with TemporaryDirectory(prefix="dag-octave-selection-", dir=args.out) as work:
        octave = run_octave(
            args, adapter, dataset, method, params, scenario, Path(work)
        )
    wasm = run_wasm(args, dataset, method, params, scenario)
    ids = dataset["evaluate"]["sample_ids"]
    runs = [control, methods, octave, wasm, *third_party]
    comparisons = [check_projection(run, dataset) for run in runs]
    for index, left in enumerate(runs[1:], start=1):
        for right in runs[:index]:
            gate = DISCREPANCY if DISCREPANCY in (left["role"], right["role"]) else None
            comparisons += [
                {**row, "gate": gate} if gate else row
                for row in compare_runs(left, right, ids)
            ]
    return method, {
        "id": scenario,
        "registry_profile": name,
        "design": label,
        "inputs": dataset,
        "runs": runs,
        "comparisons": comparisons,
    }


def gated_failure(row):
    return not row["passed"] and row.get("gate") != DISCREPANCY


def discrepancy(row):
    return not row["passed"] and row.get("gate") == DISCREPANCY


def replay_r(args, env, destination, method, case):
    """Reopen the R archives through Core and refit their saved recipes in fresh R."""
    rows = []
    for run in case["runs"]:
        path = destination / case["id"] / f"{run['id']}.n4a"
        stored = evidence.read_archive(path, args.core_sdk, args.node)
        if (
            stored["dataset"] != case["inputs"]
            or stored["recipe"] != run["recipe"]
            or stored["run"]["runtime"] != run["runtime"]
            or stored["result"]["outputs"] != run["outputs"]
        ):
            raise ValueError(
                f"{path}: archive inputs, recipe, runtime or outputs changed"
            )
        if stored["recipe"]["language"] != "R":
            continue
        (fresh,) = run_r(
            args,
            env,
            stored["dataset"],
            [{"id": run["id"], "role": run["role"], "recipe": stored["recipe"]}],
            method,
            case["id"],
        )
        rows.append(
            {
                "id": f"r-replay:{run['id']}",
                "kind": "replay",
                "archive_sha256": stored["sha256"],
                "passed": fresh["outputs"] == stored["result"]["outputs"]
                and fresh["runtime"] == stored["run"]["runtime"],
            }
        )
    return rows


def main():
    from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
        DAG_REVISION,
        owner_adapter,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "r-sdk-source",
        "dag-source",
        "octave",
        "methods-octave",
        "native-library",
        "core-sdk",
        "methods-sdk",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--r-sdk-version", default="0.8.0")
    parser.add_argument("--dag-adapter-revision", default=DAG_REVISION,
                        help="Exact Git commit of the DAG Octave driver and adapter source")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--profile",
        action="append",
        choices=DETERMINISTIC,
        help="Repeat to select registry profiles (default: all deterministic)",
    )
    parser.add_argument(
        "--design",
        action="append",
        choices=[d[0] for d in DESIGNS],
        help="Repeat to select designs (default: all)",
    )
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.methods_octave = args.methods_octave.resolve(strict=True)
    args.octave = args.octave.resolve(strict=True)
    args.dag_source = args.dag_source.resolve(strict=True)
    args.core_sdk = args.core_sdk.resolve(strict=True)
    args.methods_sdk = args.methods_sdk.resolve(strict=True)
    source = args.r_sdk_source.resolve(strict=True)
    if Path(os.environ.get("N4M_LIB_PATH", "")).resolve() != args.native_library:
        parser.error("Set N4M_LIB_PATH to --native-library for the Python state reader")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.sdk_hash = source_sha256(source)
    args.native_sha256 = sha256(args.native_library)
    library = ctypes.CDLL(str(args.native_library))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    args.methods_revision = library.n4m_get_git_revision().decode()
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    env = r_environment(args.native_library, source, args.r_sdk_revision)
    adapter = owner_adapter(args.dag_source, args.dag_adapter_revision)
    args.out.mkdir(parents=True)
    profiles = args.profile or list(DETERMINISTIC)
    designs = [d for d in DESIGNS if not args.design or d[0] in args.design]
    by_method = {}
    for name in profiles:
        for design in designs:
            method, case = qualify_case(args, env, adapter, name, design)
            by_method.setdefault(method, []).append(case)
            failed = [row["id"] for row in case["comparisons"] if gated_failure(row)]
            differing = [row["id"] for row in case["comparisons"] if discrepancy(row)]
            print(
                f"{case['id']}: {'pass' if not failed else 'FAIL ' + ', '.join(failed)}"
                + (
                    f" (third-party discrepancy: {', '.join(differing)})"
                    if differing
                    else ""
                ),
                flush=True,
            )
    summary = []
    for method, cases in by_method.items():
        destination = args.out / method
        evidence.collect(
            {"method_id": method, "cases": cases},
            TESTED_NODE,
            destination,
            args.core_sdk,
            args.node,
        )
        for case in cases:
            case["comparisons"] += replay_r(args, env, destination, method, case)
            summary.extend(
                {
                    "method": method,
                    "case": case["id"],
                    "registry_profile": case["registry_profile"],
                    "design": case["design"],
                    **row,
                }
                for row in case["comparisons"]
            )
    if (
        sha256(args.native_library) != args.native_sha256
        or source_sha256(source) != args.sdk_hash
    ):
        raise ValueError(
            "The Methods library or R SDK source changed during qualification"
        )
    campaign = {
        "methods_revision": args.methods_revision,
        "native_sha256": args.native_sha256,
        "r_sdk_revision": args.r_sdk_revision,
        "r_sdk_source_sha256": args.sdk_hash,
        "core_sdk_entry_sha256": sha256(args.core_sdk),
        "methods_wasm_sha256": sha256(args.methods_sdk.with_name("n4m.wasm")),
        "node": subprocess.check_output([args.node, "--version"], text=True).strip(),
        "numpy": np.__version__,
        "profiles": profiles,
        "designs": [d[0] for d in designs],
        "cases": sum(len(cases) for cases in by_method.values()),
        "comparisons": len(summary),
        "third_party_discrepancies": {
            "profiles": {
                name: {label: factory.__name__ for label, factory in labels.items()}
                for name, labels in THIRD_PARTY_DISCREPANCIES.items()
            },
            "differing": [
                f"{row['case']}/{row['id']}" for row in summary if discrepancy(row)
            ],
        },
        "failed": [
            f"{row['case']}/{row['id']}" for row in summary if gated_failure(row)
        ],
    }
    evidence.write_json(args.out / "campaign.json", campaign)
    evidence.write_json(args.out / "comparisons.json", summary)
    print(
        json.dumps(
            {
                key: campaign[key]
                for key in (
                    "cases",
                    "comparisons",
                    "third_party_discrepancies",
                    "failed",
                )
            },
            indent=2,
        )
    )
    return int(bool(campaign["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
