# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived stack designs through the DAG-ML nested stack coordinator."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_REFERENCE_BASIS,
    CPP_RIDGE_STACK_OPERATOR,
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.stack_host_evidence import (
    HOSTS,
    LINEAR,
    METHODS,
    default_ridge_options,
)
from benchmarks.cross_binding.stack_sdk_evidence import TOLERANCE

PROCESS_HOSTS = {
    host: language for host, (_, language, _) in HOSTS.items() if host != "wasm"
}
PROCESS_HOSTS["cpp"] = "C++"
ENTRYPOINT = "run-process-nested-stack-selection"
RIDGE = "models.regularized.ridge"
PLS = "models.pls.pls_regression"
AOM_FIXED_RIDGE = "aom_pop.aom_chain_fixed_fit"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def moment_heads(options: dict):
    """Translate the two measured MomentStack profiles to the owner's registered roles."""
    shared = {
        key: options.get(key) for key in ("center_x", "center_y", "scale_x", "scale_y")
    }
    shared = {key: value for key, value in shared.items() if value is not None}
    components = int(options["n_components"])
    if "continuum_tau" in options and "continuum_alpha" in options:
        raise ValueError("The MomentStack recipe supplies two continuum parameters")
    continuum_alpha = options.get("continuum_alpha", options.get("continuum_tau", 0.5))
    definitions = {
        "ridge": (
            RIDGE,
            {
                "alpha": options["ridge_alpha"],
                "scale_x": False,
                **{k: v for k, v in shared.items() if k != "scale_y"},
            },
        ),
        "pls": (
            PLS,
            {"n_components": components, "scale_x": False, "scale_y": False, **shared},
        ),
        "pcr": (
            "models.pls.pcr",
            {"n_components": components, "scale_x": False, "scale_y": False, **shared},
        ),
        "continuum": (
            "models.regularized.continuum_regression",
            {"n_components": components, "alpha": continuum_alpha},
        ),
        "ecr": (
            "models.specialized.ecr",
            {"n_components": components, "alpha": options.get("ecr_alpha", 0.5)},
        ),
        "cppls": (
            "models.pls.cppls",
            {"n_components": components, "gamma": options.get("cppls_gamma", 0.5)},
        ),
    }
    return [(name, *definitions[name]) for name in options["base_models"]]


def process_json(argv, *, env=None, timeout=600):
    completed = subprocess.run(
        [str(value) for value in argv],
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            completed.stderr.strip() or f"{argv[0]} returned {completed.returncode}"
        )
    return json.loads(completed.stdout)


def worker_identity(adapter, host, expected):
    """Verify the Methods library actually mapped by the host's public role worker."""
    worker, _ = adapter._persistent_host(host)
    paths = {
        Path(parts[5])
        for line in Path(f"/proc/{worker.pid}/maps").read_text().splitlines()
        if len(parts := line.split(maxsplit=5)) == 6 and parts[5].startswith("/")
    }
    libraries = {path for path in paths if path.name.startswith("libn4m.so")}
    if len(libraries) != 1 or digest(next(iter(libraries))) != expected:
        raise ValueError(
            f"{host}: the running worker loaded a different Methods library"
        )
    bindings = {
        path.name: digest(path)
        for path in paths
        if path.name == "n4m.so" or path.name.startswith("n4m_role_pipeline_mex.")
    }
    return {
        "role_worker_sha256": digest(Path(f"/proc/{worker.pid}/exe")),
        "binding_artifacts": bindings,
    }


def prepare_stack(cli, branch, folder, x, y, ids, target_names, method_id, options):
    """Prepare the fold and role requests independently of the execution host."""
    default_ridge = default_ridge_options(method_id, options)
    raw = json.dumps(
        {
            sid: {"x": row, "y": target}
            for sid, row, target in zip(ids, x, y, strict=True)
        },
        allow_nan=False,
    ).encode()
    data = folder / "data.json"
    data.write_bytes(raw)
    dataset_sha = sha256(raw).hexdigest()
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": sha256(
            b"n4m-moment-stack:ordered-regression-rows"
        ).hexdigest(),
        "plan_fingerprint": dataset_sha,
        "relation_fingerprint": None,
        "coordinator_relations": None,
    }
    folds = options.get("fold_ids")
    if folds is None:
        cv = int(options["cv"])
        folds = [
            index * cv // len(ids) if method_id == LINEAR else index % cv
            for index in range(len(ids))
        ]
    if len(folds) != len(ids):
        raise ValueError(
            "MomentStack fold membership differs from the calibration cohort"
        )
    outer = {
        "id": "moment-stack-outer",
        "sample_ids": ids,
        "sample_groups": {sample: sample for sample in ids},
        "folds": [
            {
                "fold_id": f"fold:{fold}",
                "train_sample_ids": [
                    sample
                    for sample, value in zip(ids, folds, strict=True)
                    if value != fold
                ],
                "validation_sample_ids": [
                    sample
                    for sample, value in zip(ids, folds, strict=True)
                    if value == fold
                ],
            }
            for fold in sorted(set(folds))
        ],
    }
    paths = {
        name: folder / f"{name}.json"
        for name in ("outer", "ids", "envelope", "request", "responses")
    }
    for key, value in (
        ("outer", outer),
        ("ids", ids),
        ("envelope", envelope),
        ("responses", target_names),
    ):
        write_json(paths[key], value)
    inner_splits = options.get("inner_cv", 3)
    inner = (
        {}
        if default_ridge
        else process_json(
            [
                cli,
                "contiguous-stack-training-scopes",
                "--outer-folds",
                paths["outer"],
                "--inner-splits",
                inner_splits,
            ]
        )
    )
    branches = []
    full_folds = {}
    if default_ridge:
        meta_alpha = None  # The selected ridge option is determined during execution.
        from n4m._impl.native import _AOM_STRICT_OPERATOR_KINDS
        from n4m.model_selection.aom_calibration import BANK

        heads = [
            (
                name,
                AOM_FIXED_RIDGE,
                {
                    "head": "ridge",
                    "op_kinds": [_AOM_STRICT_OPERATOR_KINDS[operator]],
                    "param_offsets": [0, len(params)],
                    "chain_params": list(params),
                    "center_x": True,
                    "center_y": True,
                    "scale_x": False,
                    "scale_y": False,
                },
            )
            for name, (operator, params) in BANK
        ]
    elif method_id == LINEAR:
        if (
            options["operators"] != ["identity"]
            or len(options.get("meta_alphas") or []) != 1
        ):
            raise ValueError(
                "Archived Linear Ridge Stack requires the identity view and one declared meta alpha"
            )
        heads = [("ridge", RIDGE, {"scale_x": False})]
        meta_alpha = options["meta_alphas"][0]
    else:
        heads = moment_heads(options)
        meta_alpha = options["meta_alpha"]
    for index, (name, method, params) in enumerate(heads):
        node = f"base:{index:02}:{name}"
        candidates = [{"candidate_id": "fixed", "params": {}}]
        if name == "pls":
            grid = options.get("pls_components") or range(
                1, options["n_components"] + 1
            )
            candidates = [
                {
                    "candidate_id": f"components:{count}",
                    "params": {"n_components": count},
                }
                for count in grid
            ]
            full_folds[node] = process_json(
                [
                    cli,
                    "contiguous-stack-folds",
                    "--sample-ids",
                    paths["ids"],
                    "--splits",
                    inner_splits,
                ]
            )
        if method_id == LINEAR and not default_ridge:
            candidates = [
                {"candidate_id": f"alpha:{index:03}", "params": {"alpha": alpha}}
                for index, alpha in enumerate(options["alphas"])
            ]
            full_folds[node] = outer
        spec = branch(node, method, candidates, outer, envelope)
        spec["outer"]["n_splits"] = len(outer["folds"])
        spec["inner"]["n_splits"] = inner_splits
        spec["graph"]["nodes"][0]["params"] = {
            **params,
            "method_id": method,
            "stack_data_sha256": dataset_sha,
        }
        branches.append(spec)
    request = {
        "meta_node": "meta:moment",
        "target_name": target_names[0],
        "outer_folds": outer,
        "branches": branches,
        "scope_overrides": {
            fold: {"folds": scope, "candidates": {}} for fold, scope in inner.items()
        },
        "full_fit_folds": full_folds,
    }
    if default_ridge:
        from dag_ml.nested_stack import prepare_linear_ridge_stack_request

        by_sample = dict(zip(ids, x, strict=True))
        request = prepare_linear_ridge_stack_request(
            request,
            lambda samples: (samples, [by_sample[sample] for sample in samples]),
            dag_cli=cli,
            inner_splits=inner_splits,
        )
    write_json(paths["request"], request)
    plan = {
        "dataset_sha256": dataset_sha,
        "envelope": envelope,
        "request": request,
        "response_names": target_names,
        "meta_steps": [{"method_id": RIDGE, "params": {"alpha": meta_alpha, "scale_x": False}}],
    }
    return plan, paths, data


def execute_stack(
    cli,
    dag,
    adapter,
    branch,
    folder,
    x,
    y,
    ids,
    query,
    target_names,
    method_id,
    options,
):
    """Fit the declared stack on one calibration cohort, returning OOF columns and held-out predictions."""
    default_ridge = default_ridge_options(method_id, options)
    plan, paths, data = prepare_stack(cli, branch, folder, x, y, ids, target_names, method_id, options)
    request = plan["request"]
    envelope = plan["envelope"]
    meta_alpha = plan["meta_steps"][0]["params"]["alpha"]
    command = [
        cli,
        ENTRYPOINT,
        "--persistent",
        "--request",
        paths["request"],
        "--controllers",
        dag / "examples/controllers/methods_stack_process.json",
        "--envelope",
        paths["envelope"],
        "--adapter",
        adapter.__file__,
        "--process-timeout-ms",
        "60000",
    ]
    if len(target_names) > 1:
        command.extend(("--responses", paths["responses"]))
    environment = {
        **os.environ,
        "DAGML_STACK_DATA": str(data),
        "DAGML_STACK_TARGET_NAMES": json.dumps(target_names),
    }
    # The strict10 search makes many sequential fits through Octave's process adapter.
    timeout = 3600 if default_ridge and environment.get("DAGML_STACK_BACKEND") == "octave" else 600
    selection = process_json(command, env=environment, timeout=timeout)
    calibration = selection["calibration"]
    features = calibration["features"]
    if (
        features["sample_ids"] != ids
        or calibration["targets"]["target_names"] != target_names
    ):
        raise ValueError(
            "The stack coordinator changed calibration row or response identities"
        )
    base = []
    for spec in request["branches"]:
        node = spec["target_node"]
        picked = selection["branches"][node]["full_fit"]["decision"][
            "selected_candidate_id"
        ]
        params = dict(spec["graph"]["nodes"][0]["params"])
        method = params.pop("method_id")
        params.pop("stack_data_sha256")
        params.update(
            next(
                item["params"]
                for item in spec["candidates"]
                if item["candidate_id"] == picked
            )
        )
        base.append(
            adapter.fit_query([{"method_id": method, "params": params}], x, y, query)
        )
    columns = np.column_stack(base).tolist()
    meta_search = None
    if default_ridge:
        from dag_ml.nested_stack import prepare_linear_ridge_candidates

        outer = request["outer_folds"]
        meta_search = branch(request["meta_node"], RIDGE, [], outer, envelope)
        meta_search["outer"]["n_splits"] = len(outer["folds"])
        concrete = deepcopy(meta_search)
        concrete["candidates"] = prepare_linear_ridge_candidates(features["values"])
        meta_data = json.dumps(
            {
                sid: {"x": row, "y": target}
                for sid, row, target in zip(ids, features["values"], y, strict=True)
            },
            allow_nan=False,
        ).encode()
        data.write_bytes(meta_data)
        concrete["graph"]["nodes"][0]["params"]["stack_data_sha256"] = sha256(
            meta_data
        ).hexdigest()
        write_json(paths["request"], concrete)
        meta_selection = process_json(
            [*command, "--fit-only-folds", paths["outer"]], env=environment
        )
        selected = meta_selection["decision"]["selected_candidate_id"]
        meta_alpha = next(
            item["params"]["alpha"]
            for item in concrete["candidates"]
            if item["candidate_id"] == selected
        )
    meta = [{"method_id": RIDGE, "params": {"alpha": meta_alpha, "scale_x": False}}]
    prediction = adapter.fit_query(meta, features["values"], y, columns)
    plan["meta_steps"] = meta
    if meta_search is not None:
        plan["meta_search"] = meta_search
        plan["meta_alpha"] = meta_alpha
        del plan["meta_steps"][0]["params"]["alpha"]
    return features["values"], prediction, plan


def evaluate(cli, dag, adapter, branch, folder, archive, tolerance):
    """Reconstruct every archived stack output on the dataset and recipe saved by the SDK."""
    from sklearn.model_selection import KFold

    recipe = archive["recipe"]
    step = recipe["pipeline"][-1]
    method = archive["run"]["method"]
    options = step["params"]
    dataset = archive["dataset"]
    fit, query = dataset["fit"], dataset["evaluate"]
    ids, names = fit["sample_ids"], dataset.get("response_names", ["y"])
    matrices, plans = {}, []
    if any(
        output["name"] == "oof_prediction" for output in archive["result"]["outputs"]
    ):
        folds = recipe["pipeline"][0]
        if (
            len(recipe["pipeline"]) != 2
            or folds["operator"] != "sklearn.model_selection.KFold"
        ):
            raise ValueError(
                "The SDK stack requires its recorded KFold validation partition"
            )
        oof = np.empty((len(ids), len(names)), dtype=np.float64)
        for train, validation in KFold(**folds["params"]).split(ids):
            _, oof[validation], plan = execute_stack(
                cli,
                dag,
                adapter,
                branch,
                folder,
                [fit["x"][i] for i in train],
                [fit["y"][i] for i in train],
                [ids[i] for i in train],
                [fit["x"][i] for i in validation],
                names,
                method,
                options,
            )
            plans.append(
                {**plan, "prediction_sample_ids": [ids[i] for i in validation]}
            )
        matrices["oof_prediction"] = oof
    bases, predictions, plan = execute_stack(
        cli,
        dag,
        adapter,
        branch,
        folder,
        fit["x"],
        fit["y"],
        ids,
        query["x"],
        names,
        method,
        options,
    )
    plans.append({**plan, "prediction_sample_ids": query["sample_ids"]})
    matrices.update(
        oof_base_predictions=bases,
        heldout_response_values=predictions,
        heldout_prediction=predictions,
    )
    if method == LINEAR:
        matrices["prediction"] = predictions
    outputs, delta = compare_stack_outputs(archive, matrices, tolerance)
    return outputs, plans, delta


def compare_stack_outputs(archive, matrices, tolerance):
    """Align the reproducible output with the archived operand, including rows and responses."""
    dataset = archive["dataset"]
    names = dataset.get("response_names", ["y"])
    outputs = []
    delta = {}
    for output in archive["result"]["outputs"]:
        part = output.get("input_partition", "evaluate")
        if (
            output["sample_ids"] != dataset[part]["sample_ids"]
            or output.get("response_ids", names) != names
        ):
            raise ValueError(
                f"{output['name']}: unexpected archived sample or response identities"
            )
        actual = np.asarray(matrices[output["name"]], dtype=np.float64)
        expected = np.asarray(output["values"], dtype=np.float64)
        if expected.ndim == 1 and actual.shape == (len(expected), 1):
            actual = actual[:, 0]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(
                f"{output['name']}: unexpected host output shape or non-finite value"
            )
        delta[output["name"]] = float(np.max(np.abs(actual - expected)))
        if delta[output["name"]] > tolerance:
            raise ValueError(
                f"{output['name']}: host difference {delta[output['name']]:.17g} exceeds {tolerance:g}"
            )
        outputs.append({**output, "values": actual.tolist()})
    return outputs, delta


def seal_stack_rows(rows, ready, core_sdk, node):
    """Use Core to write and reopen result-only archive records before cold replay."""
    ready.mkdir()
    recordings = []
    for method, row in rows:
        (run,) = row["runs"]
        tested_node = run["recipe"]["pipeline"][-1]["id"]
        method_cases = ready / method / row["id"]
        method_cases.parent.mkdir(exist_ok=True)
        collect(
            {"method_id": method, "cases": [row]},
            tested_node,
            method_cases,
            core_sdk,
            node,
        )
        recordings.append(method_cases / row["id"] / f"{run['id']}.n4a")
    return read_archives(recordings, core_sdk, node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "core-sdk", "dag", "dag-cli", "native"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--host", choices=PROCESS_HOSTS, required=True)
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--node", default="node")
    parser.add_argument("--standalone", action="store_true", help="Run the raw binding workers without sealing a pipeline")
    parser.add_argument(
        "--worker", type=Path, help="Methods host worker for C++ or a Rust linkage"
    )
    args = parser.parse_args()
    dag = args.dag.resolve(strict=True)
    sys.path[:0] = [str(dag / "scripts"), str(dag / "examples/adapters")]
    import methods_stack_process_controller
    from test_process_nested_stack import branch

    cli, native = (path.resolve(strict=True) for path in (args.dag_cli, args.native))
    os.environ.update(
        DAGML_STACK_BACKEND=args.host,
        DAGML_STACK_PERSIST_HOST="1",
        N4M_LIB_PATH=str(native),
    )
    cpp_reference = args.host == "cpp"
    if cpp_reference or args.host.startswith("rust_"):
        if args.worker is None:
            parser.error("--worker is required for the selected host")
        worker_env = "DAGML_STACK_CPP_FIT" if cpp_reference else "DAGML_STACK_RUST_FIT"
        os.environ[worker_env] = str(args.worker.resolve(strict=True))
    preview = args.preview.resolve(strict=True)
    index = json.loads((preview / "index.json").read_bytes())
    cases = [
        (method, case)
        for method in dict.fromkeys(args.method or METHODS)
        for case in index[method]["cases"]
        if not args.case or case["id"] in args.case
    ]
    if not cases or args.case and set(args.case) != {case["id"] for _, case in cases}:
        parser.error("Select existing stack SDK scenarios")
    archives = read_archives(
        [preview / case["native"] for _, case in cases], args.core_sdk, args.node
    )
    sdk_version = (
        subprocess.check_output([str(cli), "--version"], text=True).strip().split()[-1]
    )
    library_sha = digest(native)
    runtime = {
        "sdk": "dag-ml",
        "sdk_version": sdk_version,
        "entrypoint": ENTRYPOINT,
        "host": args.host,
        "native_library_sha256": library_sha,
        "dag_cli_sha256": digest(cli),
    }
    if args.host.startswith("rust_"):
        runtime.update(
            worker_sha256=digest(args.worker),
            methods_binding_linkage=args.host.removeprefix("rust_"),
        )
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    worker = None
    for (method, case), archive in zip(cases, archives, strict=True):
        source = archive["run"]
        source_runtime = source["runtime"]
        if cpp_reference and not default_ridge_options(method, archive["recipe"]["pipeline"][-1]["params"]):
            raise ValueError(f"{method}/{case['id']}: the C++ reference uses the default Ridge stack recipe")
        if (source["method"], source["scenario"], source["role"], source["mode"]) != (
            method,
            case["id"],
            "binding",
            "in-n4a",
        ) or source["runtime"]["native_library_sha256"] != library_sha:
            raise ValueError(
                f"{case['id']}: the archive is from another method, role or Methods build"
            )
        tolerance = case.get("tolerance", TOLERANCE)
        with TemporaryDirectory(prefix="n4m-moment-stack-dag-") as work:
            outputs, campaigns, delta = evaluate(
                cli,
                dag,
                methods_stack_process_controller,
                branch,
                Path(work),
                archive,
                tolerance,
            )
        if worker is None:
            worker = worker_identity(
                methods_stack_process_controller, args.host, library_sha
            )
        recipe = deepcopy(archive["recipe"])
        recipe.update(engine="dag-ml", dag_campaigns=campaigns)
        run = {
            "id": f"dag-stack-{args.host.replace('_', '-')}",
            "role": "binding",
            "mode": "out-n4a" if args.standalone else "in-n4a",
            "recipe": recipe,
            "outputs": outputs,
            "runtime": {
                **runtime,
                **worker,
                "input_archive_sha256": archive["sha256"],
                "library_revision": source_runtime["library_revision"],
                **({} if args.standalone else {"cold_replay": True}),
            },
        }
        if cpp_reference:
            recipe["pipeline"][-1]["operator"] = CPP_RIDGE_STACK_OPERATOR
            run.update(id="n4m-cpp-reference", role="reference")
            run["runtime"].update(
                evidence_basis=CPP_REFERENCE_BASIS,
                implementation_language="C++",
                build_profile="dev-release",
                native_probe_sha256=worker["role_worker_sha256"],
                library_version=source_runtime["methods_version"].split("+")[0],
                source_archive_sha256=archive["sha256"],
                dataset_sha256=archive["datasetSha256"],
                original_workflow="dag-ml-nested-ridge-stack",
            )
        else:
            recipe["language"] = PROCESS_HOSTS[args.host]
        rows.append(
            (
                method,
                {
                    "id": case["id"],
                    "inputs": archive["dataset"],
                    "runs": [run],
                    "comparisons": [
                        {
                            "tolerance": tolerance,
                            "max_abs_errors": delta,
                            "status": "pass",
                        }
                    ],
                },
            )
        )
        print(case["id"], delta, flush=True)
    if args.standalone:
        args.out.mkdir()
        write_json(args.out / "standalone-stacks.json", rows)
        methods_stack_process_controller._close_hosts()
        return
    with TemporaryDirectory(prefix="stack-evidence-", dir=args.out.parent) as work:
        ready = Path(work) / "ready"
        recordings = seal_stack_rows(rows, ready, args.core_sdk, args.node)
        methods_stack_process_controller._close_hosts()
        replay_worker = None
        for recorded in recordings:
            with TemporaryDirectory(prefix="n4m-stack-replay-") as replay:
                outputs, campaigns, _ = evaluate(
                    cli,
                    dag,
                    methods_stack_process_controller,
                    branch,
                    Path(replay),
                    recorded,
                    0,
                )
            if replay_worker is None:
                replay_worker = worker_identity(
                    methods_stack_process_controller, args.host, library_sha
                )
            if (
                outputs != recorded["result"]["outputs"]
                or campaigns != recorded["recipe"]["dag_campaigns"]
                or any(
                    recorded["run"]["runtime"][key] != value
                    for key, value in replay_worker.items()
                )
            ):
                raise ValueError(
                    f"{recorded['run']['scenario']}: sealed DAG stack replay differs"
                )
        ready.rename(args.out)


if __name__ == "__main__":
    main()
