# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify the DAG full-refit and fresh replay route through the Octave Methods MEX."""

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import dag_ml
from dag_ml import _dag_ml as dag_native

from benchmarks.cross_binding import pipeline_qualification as evidence
from benchmarks.cross_binding.run_r_prediction_qualification import compare, run_r

METHOD = "models.pls.pls_regression"
DAG_REVISION = "220fb3e4fd57b729dd7a565ecd000b2ae78f461b"
OWNER_DRIVER = "scripts/qualify_multimodal_methods_hpo_octave.py"
OWNER_ADAPTER = "examples/adapters/octave_methods_roles_adapter.m"
SOURCE = "spectra"
NODE = "model:snv-pls"
ENTRYPOINTS = (
    "dag_ml.execute_phase_in_process",
    "dag_ml.replay_initial_full_refit_in_process",
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matched_reference(path, sdk, node):
    """Read the fixed scalar SIMPLS scenario from the R campaign through Core."""
    reference = evidence.read_archive(path, sdk, node)
    run = reference["run"]
    recipe = reference["recipe"]
    if (
        run["method"] != METHOD
        or run["scenario"] != "tall-normal"
        or run["role"] != "reference"
        or recipe["language"] != "R"
        or recipe["preprocessing"] != "legacy"
        or run["runtime"]["language_version"] != "4.3.3"
    ):
        raise ValueError("Expected the pinned R tall-normal SIMPLS reference archive")
    _, snv, model = recipe["pipeline"]
    if (
        snv["call"] != "nirs4all_snv"
        or snv["params"] != {"ddof": 0, "with_mean": True, "with_std": True}
        or model["call"] != "pls::plsr"
        or model["library_version"] != "2.8.5"
        or model["params"]
        != {
            "ncomp": 3,
            "center": True,
            "scale": False,
            "validation": "none",
            "method": "simpls",
        }
    ):
        raise ValueError(
            "The reference recipe does not match the SNV and SIMPLS profile"
        )
    fit, evaluate = (reference["dataset"][part] for part in ("fit", "evaluate"))
    train_ids, query_ids = fit["sample_ids"], evaluate["sample_ids"]
    if (
        len(set(train_ids)) != 41
        or len(train_ids) != 41
        or len(set(query_ids)) != 11
        or len(query_ids) != 11
        or set(train_ids) & set(query_ids)
        or fit["feature_names"] != evaluate["feature_names"]
        or len(fit["feature_names"]) != 12
    ):
        raise ValueError(
            "Expected 41 calibration and 11 disjoint evaluation rows on 12 named features"
        )
    return reference, [
        {"methodId": "preprocessing.scatter.snv", "params": snv["params"]},
        {
            "methodId": METHOD,
            "params": {
                "solver": "simpls",
                "center_x": True,
                "center_y": True,
                "scale_x": False,
                "scale_y": False,
            },
        },
    ]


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


def phase_inputs(fit, evaluate, operator):
    """Bind the host's dense materialized table to one DAG model and an external cohort."""
    table = "tabular_numeric"
    plan = {
        "id": "octave-snv-pls-materialized",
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
        "data_content_fingerprint": fingerprint(
            {"sample_ids": fit["sample_ids"], "rows": fit["x"]}
        ),
        "target_content_fingerprint": fingerprint(
            {"sample_ids": fit["sample_ids"], "y": fit["y"]}
        ),
    }
    dsl = {
        "id": "dsl:octave-snv-pls",
        "campaign_id": "campaign:octave-snv-pls",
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
                "node_id": NODE,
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
                "id": NODE,
                "operator": operator,
                "params": {"n_components": 3},
            }
        ],
    }
    query_hash = fingerprint(
        {"sample_ids": evaluate["sample_ids"], "rows": evaluate["x"]}
    )
    prediction_envelope = dag_ml.attach_predict_cohort_to_envelope(
        {
            **envelope,
            "data_content_fingerprint": query_hash,
            "target_content_fingerprint": None,
        },
        {
            "role": "inference",
            "target_names": ["y"],
            "data_content_fingerprint": query_hash,
            "target_content_fingerprint": None,
            "relations": relation_set(evaluate["sample_ids"], labeled=False),
        },
    )
    return dsl, envelope, prediction_envelope


def owner_adapter(source):
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != DAG_REVISION or importlib.metadata.version("dag-ml") != "0.7.1":
        raise ValueError(
            "Expected DAG-ML 0.7.1 and its matching adapter source checkout"
        )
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


def prepared_worker(adapter, args, work, stage, partition, operator, targets):
    sources = {
        SOURCE: {
            "sample_ids": partition["sample_ids"],
            "rows": partition["x"],
            "feature_names": partition["feature_names"],
        }
    }
    prepared = adapter.prepare_octave(
        args.octave, work, stage, sources, {NODE: operator}, targets
    )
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


def run_dag_octave(args, adapter, reference, steps, work):
    fit, evaluate = (reference["dataset"][part] for part in ("fit", "evaluate"))
    operator = {"type": "N4mRolePipeline", "steps": steps}
    dsl, training_envelope, predict_envelope = phase_inputs(fit, evaluate, operator)
    targets = {
        "sample_ids": fit["sample_ids"],
        "values": [[target] for target in fit["y"]],
    }
    capture = prepared_worker(adapter, args, work, "capture", fit, operator, targets)
    with adapter.OctaveWorker(capture) as worker:
        fit_runtime = attest_worker(worker, args)
        result = json.loads(
            dag_ml.execute_phase_in_process(
                dsl,
                training_envelope,
                [adapter.OCTAVE_MANIFEST],
                worker.operator,
                "REFIT",
                training_sample_ids=fit["sample_ids"],
                package_id="package:octave-mex-snv-pls",
                artifact_callback=worker.artifact,
            )
        )
        package = result["initial_full_refit_package"]
        fit_calls = [call["operation"] for call in worker.calls]

    (artifact,) = package["artifacts"]
    (output,) = package["outputs"]
    if artifact["load_mode"] != "native_portable":
        raise ValueError("Expected a Methods-owned portable fitted artifact from REFIT")

    # Reverse the physical rows in the host lookup to exercise DAG identity alignment.
    reversed_query = {
        **evaluate,
        "x": evaluate["x"][::-1],
        "sample_ids": evaluate["sample_ids"][::-1],
    }
    predict = prepared_worker(
        adapter, args, work, "replay", reversed_query, operator, None
    )
    with adapter.OctaveWorker(predict) as worker:
        predict_runtime = attest_worker(worker, args)
        replay = dag_ml.replay_initial_full_refit_in_process(
            package,
            predict_envelope,
            worker.operator,
            {},
            [output["output_id"]],
            "run:octave-mex-snv-pls:holdout",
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
        prediction["target_names"] != ["y"]
        or len(prediction["sample_ids"]) != len(ids)
        or set(by_id) != set(ids)
    ):
        raise ValueError(
            "DAG replay did not return the held-out sample IDs and single target"
        )
    values = [by_id[sample][0] for sample in ids]
    runtime = {
        "capture": fit_runtime,
        "replay": predict_runtime,
        "entrypoints": list(ENTRYPOINTS),
        "refit_calls": fit_calls,
        "replay_calls": predict_calls,
        "fit_sample_ids": fit_ids[0],
        "replay_sample_ids": ids,
    }
    return values, runtime, dsl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "r-reference",
        "r-binding",
        "dag-source",
        "octave",
        "methods-octave",
        "native-library",
        "core-sdk",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--rscript",
        default="Rscript",
        help="R executable for the fresh reference pipeline",
    )
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.methods_octave = args.methods_octave.resolve(strict=True)
    args.octave = args.octave.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    os.environ["N4M_QUALIFICATION_R_NATIVE_LIBRARY"] = str(args.native_library)
    args.dag_source = args.dag_source.resolve(strict=True)
    adapter = owner_adapter(args.dag_source)
    reference, steps = matched_reference(args.r_reference, args.core_sdk, args.node)
    r_binding = evidence.read_archive(args.r_binding, args.core_sdk, args.node)
    if (
        r_binding["datasetSha256"] != reference["datasetSha256"]
        or r_binding["run"]["method"] != METHOD
        or r_binding["run"]["role"] != "methods"
        or r_binding["run"]["scenario"] != reference["run"]["scenario"]
    ):
        raise ValueError(
            "The portable R recipe and reference must describe the same input cohort"
        )
    control, portable = run_r(
        args.rscript,
        os.environ.copy(),
        reference["dataset"],
        [
            {"id": "r-reference", "role": "reference", "recipe": reference["recipe"]},
            {"id": "r-portable", "role": "methods", "recipe": r_binding["recipe"]},
        ],
        METHOD,
        reference["run"]["scenario"],
    )
    if (
        control["mode"] != "in-n4a"
        or portable["mode"] != "in-n4a"
        or any(
            control["runtime"][key] != reference["run"]["runtime"][key]
            for key in ("sdk_version", "language_version", "library", "library_version")
        )
    ):
        raise ValueError(
            "The fresh R pipeline did not execute the archived reference recipe and versions"
        )
    library = ctypes.CDLL(str(args.native_library))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    runtime_sha = file_sha256(args.native_library)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix="dag-octave-qualification-", dir=args.out.parent
    ) as temp:
        values, runtime, dsl = run_dag_octave(
            args, adapter, reference, steps, Path(temp)
        )
    if file_sha256(args.native_library) != runtime_sha:
        raise ValueError("Methods runtime changed during qualification")
    runtime.update(
        methods_revision=library.n4m_get_git_revision().decode(),
        native_library_sha256=runtime_sha,
        dag_revision=DAG_REVISION,
        dag_version=importlib.metadata.version("dag-ml"),
        dag_extension_sha256=file_sha256(Path(dag_native.__file__)),
        dag_octave_adapter_sha256=file_sha256(args.dag_source / OWNER_ADAPTER),
        dag_octave_driver_sha256=file_sha256(args.dag_source / OWNER_DRIVER),
        reference_archive_sha256=reference["sha256"],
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
        compare(label, ids, left, right)
        for label, left, right in (
            ("r-portable-vs-r-reference", portable, control),
            ("octave-mex-vs-r-portable", observed, portable),
            ("octave-mex-vs-r-reference", observed, control),
        )
    ]
    case = {
        "id": "dag-octave-mex-snv-pls-tall-normal-v1",
        "inputs": reference["dataset"],
        "runs": [observed, portable, control],
        "comparisons": comparisons,
    }
    evidence.collect(
        {"method_id": METHOD, "cases": [case]},
        "learner",
        args.out,
        args.core_sdk,
        args.node,
    )
    for run in case["runs"]:
        path = args.out / case["id"] / f"{run['id']}.n4a"
        stored = evidence.read_archive(path, args.core_sdk, args.node)
        if (
            stored["datasetSha256"] != reference["datasetSha256"]
            or stored["run"]["runtime"] != run["runtime"]
            or stored["recipe"] != run["recipe"]
            or stored["result"]["outputs"] != run["outputs"]
        ):
            raise ValueError(
                f"{path}: results-only archive changed inputs, recipe, runtime or predictions"
            )
    print(json.dumps(comparisons, indent=2))
    return int(any(not row["passed"] for row in comparisons))


if __name__ == "__main__":
    raise SystemExit(main())
