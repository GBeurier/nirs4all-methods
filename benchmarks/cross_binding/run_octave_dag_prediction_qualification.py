# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify the DAG full-refit and fresh replay route through the Octave Methods MEX."""

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import shlex
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import dag_ml
import tomllib
from dag_ml import _dag_ml as dag_native

from benchmarks.cross_binding import pipeline_qualification as evidence
from benchmarks.cross_binding.run_r_prediction_qualification import (
    PROFILES,
    SCENARIOS,
    compare,
    r_environment,
    run_r,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    OCTAVE_DAG_ENTRYPOINTS as ENTRYPOINTS,
)

SIMPLS = "models.pls.pls_regression"
DAG_REVISION = "220fb3e4fd57b729dd7a565ecd000b2ae78f461b"
OWNER_DRIVER = "scripts/qualify_multimodal_methods_hpo_octave.py"
OWNER_ADAPTER = "examples/adapters/octave_methods_roles_adapter.m"
SOURCE = "spectra"
NODE = "model:snv-latent-regression"
def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matched_reference(path, sdk, node):
    """Read a pinned scalar SNV plus latent-regression profile through Core."""
    reference = evidence.read_archive(path, sdk, node)
    run = reference["run"]
    recipe = reference["recipe"]
    method = run["method"]
    scenarios = {scenario[0]: scenario[1:] for scenario in SCENARIOS}
    if (
        method not in PROFILES
        or run["scenario"] not in scenarios
        or run["role"] != "reference"
        or recipe["language"] != "R"
        or recipe["preprocessing"] != "legacy"
        or run["runtime"]["language_version"] != "4.3.3"
    ):
        raise ValueError("Expected a pinned R SIMPLS or PCR cohort reference archive")
    n_fit, width, n_query, rank, scale, ddof, _ = scenarios[run["scenario"]]
    algo, call, algorithm = PROFILES[method]
    _, snv, model = recipe["pipeline"]
    if (
        snv["call"] != "nirs4all_snv"
        or snv["params"] != {"ddof": ddof, "with_mean": True, "with_std": True}
        or model["call"] != call
        or model["library_version"] != "2.8.5"
        or model["params"]
        != {
            "ncomp": rank,
            "center": True,
            "scale": scale,
            "validation": "none",
            "method": algorithm,
        }
    ):
        raise ValueError(
            "The reference recipe does not match the pinned SNV and learner profile"
        )
    fit, evaluate = (reference["dataset"][part] for part in ("fit", "evaluate"))
    train_ids, query_ids = fit["sample_ids"], evaluate["sample_ids"]
    if (
        len(set(train_ids)) != n_fit
        or len(train_ids) != n_fit
        or len(set(query_ids)) != n_query
        or len(query_ids) != n_query
        or set(train_ids) & set(query_ids)
        or fit["feature_names"] != evaluate["feature_names"]
        or len(fit["feature_names"]) != width
    ):
        raise ValueError(
            "The reference partitions do not match the pinned cohort design"
        )
    model_params = {
        "center_x": True,
        "center_y": True,
        "scale_x": scale,
        "scale_y": False,
    }
    methods_pipeline = [
        {"methodId": "preprocessing.scatter.snv", "params": snv["params"]},
        {
            "methodId": method,
            "params": {**model_params, **({"solver": "simpls"} if method == SIMPLS else {})},
        },
    ]
    r_model_params = {"algo": algo, "n_components": rank, **model_params}
    return reference, methods_pipeline, r_model_params


def relation_set(sample_ids, *, labeled):
    return {
        "records": [
            {
                "observation_id": f"obs:{sid}",
                "sample_id": sid,
                "target_id": f"target:{sid}" if labeled else None,
                "group_id": None,
                "origin_sample_id": None,
                "source_id": SOURCE,
                "is_augmented": False,
            }
            for sid in sample_ids
        ]
    }


def phase_inputs(fit, evaluate, operator, node_params, label, node=NODE, *, target_names=("y",), allow_missing=False):
    """Bind the host's dense materialized table to one DAG model and an external cohort.

    ``node_params`` are the DAG-planned parameters; the owner adapter applies them to
    the last RolePipeline step.
    """
    table = "tabular_numeric"
    def content_digest(partition):
        rows = partition["x"]
        if allow_missing:
            rows = [[None if math.isnan(value) else value for value in row] for row in rows]
        return fingerprint({"sample_ids": partition["sample_ids"], "rows": rows})

    plan = {
        "id": f"octave-{label}-materialized",
        "output_representation": table,
        "issues": [],
        "steps": [
            {
                "kind": "materialize",
                "source_id": SOURCE,
                "adapter_id": None,
                "input_representation": None,
                "output_representation": table,
                "fit_scope": "stateless",
                "requires_user_choice": False,
                "metadata": {"output": "src:spectra"},
            },
            {
                "kind": "join",
                "source_id": None,
                "adapter_id": None,
                "input_representation": table,
                "output_representation": table,
                "fit_scope": "stateless",
                "requires_user_choice": False,
                "metadata": {"inputs": ["src:spectra"], "output": "port:X"},
            },
        ],
    }
    relations = relation_set(fit["sample_ids"], labeled=True)
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": fingerprint(
            {
                "source_id": SOURCE,
                "representation": table,
                "feature_names": fit["feature_names"],
            }
        ),
        "plan_fingerprint": fingerprint(plan),
        "relation_fingerprint": dag_native.sample_relation_set_fingerprint_json(
            canonical_json(relations)
        ),
        "plan": plan,
        "output_representation": table,
        "coordinator_relations": relations,
        "metadata": {},
        "data_content_fingerprint": content_digest(fit),
        "target_content_fingerprint": fingerprint(
            {"sample_ids": fit["sample_ids"], "y": fit["y"]}
        ),
    }
    dsl = {
        "id": f"dsl:octave-{label}",
        "campaign_id": f"campaign:octave-{label}",
        "root_seed": 7,
        "input": {"name": "x", "representation": table},
        "leakage_policy": {
            "split_unit": "sample",
            "forbid_origin_cross_fold": True,
            "allow_observation_split_with_shared_target": False,
            "require_group_ids": False,
            "unsafe_flags": [],
        },
        "data_bindings": [
            {
                "node_id": node,
                "input_name": "x",
                "request_id": plan["id"],
                "schema_fingerprint": envelope["schema_fingerprint"],
                "plan_fingerprint": envelope["plan_fingerprint"],
                "relation_fingerprint": envelope["relation_fingerprint"],
                "output_representation": table,
                "feature_set_id": "x",
                "source_ids": [SOURCE],
                "require_relations": True,
                "view_policy": {
                    "fit_partition": "fold_train",
                    "predict_partition": "fold_validation",
                    "include_augmented_train": False,
                    "include_augmented_validation": False,
                    "include_excluded": False,
                    "require_sample_ids": True,
                },
                "metadata": {},
            }
        ],
        "steps": [
            {
                "kind": "model",
                "id": node,
                "operator": operator,
                "params": node_params,
            }
        ],
    }
    query_hash = content_digest(evaluate)
    prediction_envelope = dag_ml.attach_predict_cohort_to_envelope(
        {
            **envelope,
            "data_content_fingerprint": query_hash,
            "target_content_fingerprint": None,
        },
        {
            "role": "inference",
            "target_names": list(target_names),
            "data_content_fingerprint": query_hash,
            "target_content_fingerprint": None,
            "relations": relation_set(evaluate["sample_ids"], labeled=False),
        },
    )
    return dsl, envelope, prediction_envelope


def owner_adapter(source, expected_revision=DAG_REVISION):
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != expected_revision:
        raise ValueError(f"Expected DAG-ML adapter revision {expected_revision}, found {revision}")
    manifest = subprocess.check_output(
        ["git", "-C", str(source), "show", f"{revision}:crates/dag-ml-py/pyproject.toml"], text=True,
    )
    expected_version = tomllib.loads(manifest)["project"]["version"]
    installed = importlib.metadata.version("dag-ml")
    if installed != expected_version:
        raise ValueError(f"DAG-ML adapter revision {revision} requires version {expected_version}. Found {installed}.")
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            OWNER_DRIVER,
            OWNER_ADAPTER,
        ],
        check=True,
    )
    spec = importlib.util.spec_from_file_location(
        "dag_octave_qualification", source / OWNER_DRIVER
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def prepared_worker(
    adapter, args, work, stage, partition, operator, targets, node=NODE, *, target_names=("y",),
    allow_training_rows=False, fit_inputs=None, allow_missing=False, row_inputs=None,
):
    sources = {
        SOURCE: {
            "sample_ids": partition["sample_ids"],
            "rows": partition["x"],
            "feature_names": partition["feature_names"],
        }
    }
    response_options = {} if target_names == ("y",) else {"target_names": target_names}
    if allow_training_rows:
        response_options["allow_training_rows"] = True
    if fit_inputs:
        response_options["fit_inputs"] = fit_inputs
    if allow_missing:
        response_options["allow_missing_features"] = True
    if row_inputs:
        response_options["row_inputs"] = row_inputs
    prepared = adapter.prepare_octave(args.octave, work, stage, sources, {node: operator}, targets, **response_options)
    wrapper = Path(prepared["workdir"]) / "run-frozen-worker"
    wrapper.write_text(
        f"#!/bin/sh\nset -eu\nexport LD_PRELOAD={shlex.quote(str(args.native_library))}\n"
        f'exec {shlex.quote(prepared["adapter"])} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    prepared["adapter"] = str(wrapper)
    return prepared


def attest_worker(worker, args):
    mex = args.methods_octave / "+n4m" / "n4m_role_pipeline_mex.mex"
    memory_map = Path(f"/proc/{worker.process.pid}/maps").read_text().splitlines()
    mapped = {Path(line.split(maxsplit=5)[-1]) for line in memory_map if "/" in line}
    methods = {path for path in mapped if path.name.startswith("libn4m.so")}
    if (
        methods != {args.native_library}
        or mex not in mapped
        or Path(worker.runtime["mex"]).resolve() != mex
    ):
        raise ValueError(
            "The Octave process did not map the requested Methods library and RolePipeline MEX"
        )
    return {
        **worker.runtime,
        "worker_pid": worker.process.pid,
        "loaded_methods_library": str(args.native_library),
    }


def binary64_digest(values):
    """Hash the actual row-major IEEE binary64 matrix expected by the adapter."""
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def run_dag_octave(args, adapter, dataset, steps, node_params, label, work, node=NODE, *,
                   target_names=None, allow_training_rows=False, fit_inputs=None, allow_missing=False,
                   fold_ids=None):
    """Fit one RolePipeline by DAG REFIT, then replay it in a fresh target-free worker.

    ``fold_ids`` (one integer per fit row, in ``dataset["fit"]`` order) is passed to the
    REFIT worker only, as the sample-ID keyed ``fold_ids`` row input of the DAG adapter;
    the target-free replay never receives it. The fit audit must show the vector of the
    fit rows in their REFIT order.

    Returns the held-out predictions in evaluation order, the route runtime, the
    DAG recipe and the exported REFIT artifact payload (the Methods states).
    When target names are provided, both the input targets and returned
    predictions are row matrices in that column order.
    """
    fit, evaluate = (dataset[part] for part in ("fit", "evaluate"))
    target_columns = target_names or ("y",)
    target_rows = fit["y"] if target_names else [[target] for target in fit["y"]]
    operator = {"type": "N4mRolePipeline", "steps": steps}
    dsl, training_envelope, predict_envelope = phase_inputs(
        fit, evaluate, operator, node_params, label, node, target_names=target_columns, allow_missing=allow_missing
    )
    targets = {
        "sample_ids": fit["sample_ids"],
        "values": target_rows,
    }
    row_inputs = None
    if fold_ids is not None:
        if len(fold_ids) != len(fit["sample_ids"]) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) for v in fold_ids):
            raise ValueError("The fold vector needs one integer per fit sample ID")
        row_inputs = {"fold_ids": {"sample_ids": list(fit["sample_ids"]), "values": [int(v) for v in fold_ids]}}
    capture = prepared_worker(
        adapter, args, work, "capture", fit, operator, targets, node, target_names=target_columns,
        allow_training_rows=allow_training_rows, fit_inputs=fit_inputs, allow_missing=allow_missing,
        row_inputs=row_inputs,
    )
    binary64_transport = isinstance(json.loads(Path(capture["config"]).read_bytes())["sources"][SOURCE]["rows"], dict)
    exported = []
    with adapter.OctaveWorker(capture) as worker:
        fit_runtime = attest_worker(worker, args)

        def export_callback(message):
            result = worker.artifact(message)
            if message["operation"] == "export":
                exported.append(bytes(result))
            return result

        result = json.loads(
            dag_ml.execute_phase_in_process(
                dsl,
                training_envelope,
                [adapter.OCTAVE_MANIFEST],
                worker.operator,
                "REFIT",
                training_sample_ids=fit["sample_ids"],
                package_id=f"package:octave-mex-{label}",
                artifact_callback=export_callback,
            )
        )
        package = result["initial_full_refit_package"]
        fit_calls = [call["operation"] for call in worker.calls]

    (artifact,) = package["artifacts"]
    (output,) = package["outputs"]
    if artifact["load_mode"] != "native_portable" or len(exported) != 1:
        raise ValueError("Expected a Methods-owned portable fitted artifact from REFIT")

    # Reverse the physical rows in the host lookup to exercise DAG identity alignment.
    reversed_query = {
        **evaluate,
        "x": evaluate["x"][::-1],
        "sample_ids": evaluate["sample_ids"][::-1],
    }
    predict = prepared_worker(
        adapter, args, work, "replay", reversed_query, operator, None, node, target_names=target_columns,
        allow_missing=allow_missing,
    )
    with adapter.OctaveWorker(predict) as worker:
        predict_runtime = attest_worker(worker, args)
        replay = dag_ml.replay_initial_full_refit_in_process(
            package,
            predict_envelope,
            worker.operator,
            {},
            [output["output_id"]],
            f"run:octave-mex-{label}:holdout",
            artifact_callback=worker.artifact,
        )
        predict_calls = [call["operation"] for call in worker.calls]
        if worker.hydrated:
            raise ValueError("DAG replay did not release its hydrated Methods artifact")

    fit_events, predict_events = adapter.audit(capture), adapter.audit(predict)
    fit_ids = [
        event["sample_ids"] for event in fit_events if event["operation"] == "fit"
    ]
    if (
        fit_calls != ["REFIT", "export"]
        or predict_calls != ["hydrate", "PREDICT", "release"]
        or fit_ids != [fit["sample_ids"]]
        or any(event["operation"] == "fit" for event in predict_events)
        or fit_runtime["worker_pid"] == predict_runtime["worker_pid"]
    ):
        raise ValueError(
            "Expected one calibration-only REFIT and fresh target-free replay"
        )

    (block,) = replay["replay_outcome"]["outputs"]
    prediction = block["prediction"]
    by_id = dict(zip(prediction["sample_ids"], prediction["values"], strict=True))
    ids = evaluate["sample_ids"]
    if (
        prediction["target_names"] != list(target_columns)
        or len(prediction["sample_ids"]) != len(ids)
        or set(by_id) != set(ids)
    ):
        raise ValueError(
            "DAG replay did not return the held-out sample IDs and ordered targets"
        )
    values = [by_id[sample] if target_names else by_id[sample][0] for sample in ids]
    runtime = {
        "capture": fit_runtime,
        "replay": predict_runtime,
        "entrypoints": list(ENTRYPOINTS),
        "refit_calls": fit_calls,
        "replay_calls": predict_calls,
        "fit_sample_ids": fit_ids[0],
        "replay_sample_ids": ids,
    }
    if binary64_transport:
        (fit_record,) = [row for row in fit_events if row["operation"] == "fit"]
        (predict_record,) = [row for row in predict_events if row["operation"] == "PREDICT"]
        replay_ids = predict_record["sample_ids"]
        if sorted(replay_ids) != sorted(ids):
            raise ValueError("The Octave controller received different held-out sample IDs")
        evaluation_rows = dict(zip(ids, evaluate["x"], strict=True))
        expected = {
            "x_train": binary64_digest([value for row in fit["x"] for value in row]),
            "y_train": binary64_digest([value for row in target_rows for value in row]),
            "x_eval": binary64_digest([value for sample in replay_ids for value in evaluation_rows[sample]]),
        }
        observed = {"x_train": fit_record["x_sha256"], "y_train": fit_record["y_sha256"],
                    "x_eval": predict_record["x_sha256"]}
        if mismatch := [key for key, digest in expected.items() if observed[key] != digest]:
            raise ValueError(f"Octave controller inputs differ from the archived binary64 values: {', '.join(mismatch)}")
        runtime["input_transport"] = "binary64 little-endian"
        runtime["attested_input_sha256"] = observed
        runtime["effective_replay_sample_ids"] = replay_ids
        if fit_inputs:
            inputs = {key: binary64_digest([value for row in values for value in row] if key == "X_target" else values)
                      for key, values in fit_inputs.items()}
            attached = {key: fit_record[f"{key}_sha256"] for key in fit_inputs}
            if inputs != attached:
                raise ValueError("The Octave controller received different additional fit input values")
            runtime["fit_input_raw_f64le_sha256"] = attached
    if fold_ids is not None:
        (fit_record,) = [row for row in fit_events if row["operation"] == "fit"]
        # The adapter joins the vector to its REFIT rows by sample ID; the fit order is fit["sample_ids"].
        if fit_record.get("fold_ids_sha256") != binary64_digest([float(v) for v in fold_ids]):
            raise ValueError("The Octave controller did not fit with the archived fold vector of its rows")
        runtime["fold_ids_raw_f64le_sha256"] = fit_record["fold_ids_sha256"]
        runtime["fold_ids_transport"] = "DAG adapter row input keyed by fit sample ID (REFIT only)"
    return values, runtime, dsl, exported[0]


def qualify_case(args, adapter, env, runtime_sha, reference_path, binding_path):
    """Rerun both R pipelines and the DAG/Octave route for one archived R cohort case."""
    reference, steps, r_model_params = matched_reference(
        reference_path, args.core_sdk, args.node
    )
    method, scenario = (reference["run"][key] for key in ("method", "scenario"))
    r_binding = evidence.read_archive(binding_path, args.core_sdk, args.node)
    if (
        r_binding["datasetSha256"] != reference["datasetSha256"]
        or r_binding["run"]["method"] != method
        or r_binding["run"]["role"] != "methods"
        or r_binding["run"]["scenario"] != scenario
        or r_binding["recipe"]["pipeline"][:2] != reference["recipe"]["pipeline"][:2]
        or r_binding["recipe"]["pipeline"][2]["call"] != "nirs4all_pls"
        or r_binding["recipe"]["pipeline"][2]["params"] != r_model_params
    ):
        raise ValueError(
            "The portable R recipe and reference must describe the same input cohort"
        )
    control, portable = run_r(
        args.rscript,
        env,
        reference["dataset"],
        [
            {"id": "r-reference", "role": "reference", "recipe": reference["recipe"]},
            {"id": "r-portable", "role": "methods", "recipe": r_binding["recipe"]},
        ],
        method,
        scenario,
    )
    for fresh, archived in ((control, reference), (portable, r_binding)):
        if (
            fresh["mode"] != "in-n4a"
            or fresh["runtime"]["native_sha256"] != runtime_sha
            or any(fresh["runtime"].get(key) != value for key, value in archived["run"]["runtime"].items())
        ):
            raise ValueError(
                "The fresh R pipelines did not rerun the archived recipes with the "
                "archived R SDK, packages and exact Methods library"
            )
    learner = "snv-pls" if method == SIMPLS else "snv-pcr"
    with TemporaryDirectory(prefix="dag-octave-qualification-", dir=args.out) as temp:
        values, runtime, dsl, _ = run_dag_octave(
            args,
            adapter,
            reference["dataset"],
            steps,
            {"n_components": r_model_params["n_components"]},
            learner,
            Path(temp),
        )
    runtime.update(
        methods_revision=args.methods_revision,
        native_library_sha256=runtime_sha,
        dag_revision=args.dag_adapter_revision,
        dag_version=importlib.metadata.version("dag-ml"),
        dag_extension_sha256=file_sha256(Path(dag_native.__file__)),
        dag_octave_adapter_sha256=file_sha256(args.dag_source / OWNER_ADAPTER),
        dag_octave_driver_sha256=file_sha256(args.dag_source / OWNER_DRIVER),
        reference_archive_sha256=reference["sha256"],
        portable_archive_sha256=r_binding["sha256"],
    )
    ids = reference["dataset"]["evaluate"]["sample_ids"]
    observed = {
        "id": "octave-dag-mex-binding",
        "role": "binding",
        "mode": "in-n4a",
        "runtime": runtime,
        "recipe": {
            "language": "Octave",
            "pipeline": [
                {
                    "id": "learner",
                    "kind": "model",
                    "inputs": [],
                    "operator": "n4m.RolePipeline",
                    "steps": steps,
                },
            ],
            "dag_recipe": dsl,
        },
        "outputs": [
            {
                "name": "prediction",
                "input_partition": "evaluate",
                "sample_ids": ids,
                "values": values,
            }
        ],
    }
    comparisons = [
        # Fresh R processes must reproduce their archived predictions bit for bit.
        compare("r-reference-rerun-vs-archive", ids, control, reference["result"], 0.0),
        compare("r-portable-rerun-vs-archive", ids, portable, r_binding["result"], 0.0),
    ] + [
        compare(label, ids, left, right)
        for label, left, right in (
            ("r-portable-vs-r-reference", portable, control),
            ("octave-mex-vs-r-portable", observed, portable),
            ("octave-mex-vs-r-reference", observed, control),
        )
    ]
    case = {
        "id": f"dag-octave-mex-{learner}-{scenario}-v1",
        "inputs": reference["dataset"],
        "runs": [observed, portable, control],
        "comparisons": comparisons,
    }
    return method, case, reference["datasetSha256"]


def campaign_archives(campaign):
    """List the reference and portable archives of every SIMPLS/PCR cohort case."""
    pairs = []
    for method in PROFILES:
        for scenario, *_ in SCENARIOS:
            directory = campaign / method / scenario
            pairs.append(
                tuple(
                    (directory / f"{run}.n4a").resolve(strict=True)
                    for run in ("r-reference", "r-methods")
                )
            )
    return pairs


def verify_archives(out, method, cases, datasets, sdk, node):
    """Reopen every results-only archive and require the recorded run unchanged."""
    for case in cases:
        for run in case["runs"]:
            path = out / case["id"] / f"{run['id']}.n4a"
            stored = evidence.read_archive(path, sdk, node)
            if (
                stored["datasetSha256"] != datasets[case["id"]]
                or stored["run"]["method"] != method
                or stored["run"]["runtime"] != run["runtime"]
                or stored["recipe"] != run["recipe"]
                or stored["result"]["outputs"] != run["outputs"]
            ):
                raise ValueError(
                    f"{path}: results-only archive changed inputs, recipe, runtime or predictions"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--r-campaign",
        type=Path,
        help="Output of run_r_prediction_qualification.py; qualify all six SIMPLS/PCR cases",
    )
    source.add_argument(
        "--r-reference", type=Path, help="One archived R reference (with --r-binding)"
    )
    parser.add_argument("--r-binding", type=Path)
    for name in (
        "r-sdk-source",
        "dag-source",
        "octave",
        "methods-octave",
        "native-library",
        "core-sdk",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--r-sdk-revision",
        required=True,
        help="Git revision of the R SDK snapshot used by the archived R runs",
    )
    parser.add_argument(
        "--rscript",
        default="Rscript",
        help="R executable for the fresh reference pipeline",
    )
    parser.add_argument("--node", default="node")
    parser.add_argument("--dag-adapter-revision", default=DAG_REVISION,
                        help="Exact Git commit of the DAG Octave driver and adapter source")
    args = parser.parse_args()
    if (args.r_reference is None) != (args.r_binding is None):
        parser.error("--r-reference and --r-binding must be given together")
    args.native_library = args.native_library.resolve(strict=True)
    args.methods_octave = args.methods_octave.resolve(strict=True)
    args.octave = args.octave.resolve(strict=True)
    args.dag_source = args.dag_source.resolve(strict=True)
    sdk_source = args.r_sdk_source.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    pairs = (
        campaign_archives(args.r_campaign)
        if args.r_campaign
        else [(args.r_reference, args.r_binding)]
    )
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    env = r_environment(args.native_library, sdk_source, args.r_sdk_revision)
    adapter = owner_adapter(args.dag_source, args.dag_adapter_revision)
    library = ctypes.CDLL(str(args.native_library))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    args.methods_revision = library.n4m_get_git_revision().decode()
    runtime_sha = file_sha256(args.native_library)
    args.out.mkdir(parents=True)
    by_method, datasets = {}, {}
    for reference_path, binding_path in pairs:
        method, case, dataset_sha = qualify_case(
            args, adapter, env, runtime_sha, reference_path, binding_path
        )
        by_method.setdefault(method, []).append(case)
        datasets[case["id"]] = dataset_sha
    if file_sha256(args.native_library) != runtime_sha:
        raise ValueError("Methods runtime changed during qualification")
    summary = []
    for method, cases in by_method.items():
        destination = args.out / method
        evidence.collect(
            {"method_id": method, "cases": cases},
            "learner",
            destination,
            args.core_sdk,
            args.node,
        )
        verify_archives(destination, method, cases, datasets, args.core_sdk, args.node)
        summary.extend(
            {"method": method, "case": case["id"], **row}
            for case in cases
            for row in case["comparisons"]
        )
    print(json.dumps(summary, indent=2))
    return int(any(not row["passed"] for row in summary))


if __name__ == "__main__":
    raise SystemExit(main())
