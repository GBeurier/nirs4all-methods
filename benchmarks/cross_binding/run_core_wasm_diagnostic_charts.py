# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce the Preflight and Tree SHAP qualification through the Core WASM SDK."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.diagnostics_live_evidence import unbundle
from benchmarks.cross_binding.pipeline_qualification import (
    compare_diagnostic_outputs,
    write_json,
)
from benchmarks.cross_binding.procedure_chart_attestation import read_chart
from benchmarks.cross_binding.replay_evidence import read_output

METHODS = ("diagnostics.preflight_qualification", "diagnostics.explain.tree_shap")
DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_diagnostic_charts.mjs"


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def workload(preview: Path, out: Path, dag_scripts: Path) -> list[dict]:
    """Bind the host recipe and the binary64 inputs to an existing qualification dataset."""
    sys.path.insert(0, str(dag_scripts))
    from qualify_raw_procedures_python import build_dsl, canonical, dag_ml, relations

    index = read_json(preview / "index.json")
    jobs = []
    for method in METHODS:
        for case in index[method]["cases"]:
            with ZipFile(preview / case["native"]) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                dataset, recipe = (json.loads(bundle.read(f"{name}.json")) for name in ("dataset", "recipe"))
                dataset_identity = next(row["identity"] for row in manifest["artifacts"] if row["id"] == "dataset")
                if dataset_identity["fingerprint"] != hashlib.sha256(bundle.read("dataset.json")).hexdigest():
                    raise ValueError(f"{case['id']}: dataset bytes differ from the archive identity")
            step, = recipe["pipeline"]
            partition = "evaluate" if step["entry"] == "tree_shap" else "fit"
            samples = dataset[partition]["sample_ids"]
            X = dataset[partition]["x"]
            values = np.asarray(X["values"], dtype="<f8").reshape(len(samples), -1)
            raw = values.tobytes()
            binary = f"{case['id']}.f64le"
            (out / binary).write_bytes(raw)
            training = relations(samples)
            envelope = {
                "schema_version": 1,
                "schema_fingerprint": canonical({"artifact_schema": dataset_identity["schema"],
                                                  "schema_version": dataset_identity["schema_version"],
                                                  "field": f"{partition}.x", "dtype": X["dtype"],
                                                  "width": values.shape[1]}),
                "plan_fingerprint": canonical({"container_id": manifest["container_id"], "member": "dataset.json",
                                                "view": f"{partition}.x"}),
                "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
                "coordinator_relations": training,
                "data_content_fingerprint": dataset_identity["fingerprint"],
                "target_content_fingerprint": None,
            }
            aux = dataset.get("auxiliary", {})
            params = {**step["parameters"], "entry": step["entry"], **{key: value["values"] for key, value in aux.items()}}
            if "reference" in aux:
                params["reference_cols"] = aux["reference"]["shape"][1]
            dsl = build_dsl(envelope, method, params)
            dsl["steps"][0]["metadata"]["controller_id"] = "controller:methods.wasm.diagnostic-chart"
            jobs.append({"method": method, "id": case["id"], "input": binary, "width": values.shape[1],
                         "sha": hashlib.sha256(raw).hexdigest(), "dataset": dataset_identity, "ids": samples,
                         "dsl": json.dumps(dsl, allow_nan=False), "envelope": json.dumps(envelope)})
    return jobs


def typed_fields(outputs: list[dict], baseline: dict) -> dict:
    """Recover the declared scalar, vector and matrix fields from the DAG record."""
    if {field["name"] for field in outputs} != baseline["fields"].keys():
        raise ValueError("The chart's output fields differ from the archived diagnostic")
    fields = {}
    for field in outputs:
        name, kind = field["name"], field["kind"]
        template = baseline["fields"][name]
        shape = template["shape"]
        if kind == "double_matrix" and template["dtype"] == "float64":
            dimensions = shape if len(shape) == 2 else [1, *shape]
            if [field["rows"], field["cols"]] != dimensions:
                raise ValueError(f"{name}: the chart returned a different matrix shape")
            values = [None if value == "NaN" else value for row in field["values"] for value in row]
        elif kind == "int64_vector" and template["dtype"] == "int64":
            values = [int(value) for value in field["values"]]
        elif kind == "scalar" and not shape and template["dtype"] == "float64":
            values = [field["value"]]
        else:
            raise ValueError(f"{name}: the chart returned a different result kind")
        if len(values) != len(template["values"]):
            raise ValueError(f"{name}: the chart returned a different number of values")
        fields[name] = {**template, "values": values}
    return {**baseline, "fields": fields}


def independently_compare(preview: Path, cli: Path, out: Path, jobs: list[dict]) -> list[dict]:
    """Check cold replay and recompute the comparisons against the binding, C++ and reference."""
    index = read_json(preview / "index.json")
    direct_path = cli / "diagnostics-live-evidence-v1.json"
    checked = read_json(cli / "verified.json")
    if checked["status"] != "checked" or checked["sha256"] != hashlib.sha256(direct_path.read_bytes()).hexdigest():
        raise ValueError("The native diagnostic receipt must pass its independent verifier")
    direct = {cell["scenario"]["id"]: cell for cell in read_json(direct_path)["cells"]}
    measurements, replays = (read_json(out / f"initial-{mode}.json") for mode in ("run", "replay"))
    if measurements != replays:
        raise ValueError("The cold WASM chart replay differs from the original output")
    rows = []
    for job, run in zip(jobs, measurements, strict=True):
        method, identifier = job["method"], job["id"]
        if (run["method"], run["id"]) != (method, identifier):
            raise ValueError("The WASM driver returned another scenario")
        case, = (value for value in index[method]["cases"] if value["id"] == identifier)
        chart = read_chart(out / "initial-archives" / f"{identifier}.n4a", run["archive_sha256"])
        record, = chart["record"]["procedure_results"]
        if (chart["training_sample_ids"] != job["ids"]
                or record["sample_ids"] != job["ids"]
                or chart["recipe"] != {"dsl": json.loads(job["dsl"]), "training_envelope": json.loads(job["envelope"])}
                or chart["artifacts"]["input.dataset"]["identity"] != job["dataset"]
                or not chart["controllers"]
                or any(c["controller_version"] != run["controller_version"] for c in chart["controllers"])
                or record["outputs"] != run["outputs"]):
            raise ValueError(f"{identifier}: the sealed chart differs from the run or its input")
        with ZipFile(preview / case["native"]) as bundle:
            dataset, recipe, binding = (json.loads(bundle.read(f"{name}.json"))
                                        for name in ("dataset", "recipe", "result"))
        with ZipFile(preview / case["reference"]) as bundle:
            reference, = json.loads(bundle.read("result.json"))["outputs"]
        baseline, = binding["outputs"]
        actual = typed_fields(run["outputs"], baseline)
        step, = recipe["pipeline"]
        scenario = f"{method}/{step['entry']}/{step['label']}"
        native = direct[scenario]
        if native["scenario"]["parameters"] != step["parameters"] or scenario not in checked["direct_reference_scenario_ids"]:
            raise ValueError(f"{identifier}: the standalone protocol does not apply")
        operands = {"X": dataset["fit"]["x"]}
        if step["entry"] == "tree_shap":
            operands = {"X": dataset["evaluate"]["x"], "train_X": dataset["fit"]["x"], "train_Y": dataset["fit"]["y"]}
        operands.update(dataset.get("auxiliary", {}))
        for key, tensor in operands.items():
            saved = read_output(cli, native["scenario"]["inputs"][key])
            expected = np.asarray(tensor["values"], dtype=tensor["dtype"]).reshape(tensor["shape"])
            if saved.shape != expected.shape or not np.array_equal(saved, expected, equal_nan=True):
                raise ValueError(f"{identifier}: the standalone run used different {key} values")
        cpp = {}
        unpacked = unbundle(cli, native["operands"]["native_c_abi"])
        for name, template in baseline["fields"].items():
            values = unpacked[name].astype(template["dtype"]).reshape(template["shape"]).ravel().tolist()
            cpp[name] = {**template, "values": [None if np.isnan(value) else value for value in values]}
        comparisons = {name: compare_diagnostic_outputs(actual, expected) for name, expected in
                       (("binding", baseline), ("cpp", {**baseline, "fields": cpp}), ("reference", reference))}
        rows.append({"method": method, "case": identifier, "checks": comparisons, "chart": chart["sha256"],
                     "dataset": job["dataset"]["fingerprint"]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "native-evidence", "dag-source", "dag-chart", "core-root", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    jobs = workload(args.preview, args.out, args.dag_source / "scripts")
    write_json(args.out / "initial-workload.json", jobs)
    for mode in ("run", "replay"):
        with (args.out / f"initial-{mode}.log").open("w") as log:
            subprocess.run([args.node, str(DRIVER), str(args.core_root.resolve()), str(args.out.resolve()), mode,
                            str(args.dag_chart.resolve())], stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = independently_compare(args.preview, args.native_evidence, args.out, jobs)
    write_json(args.out / "initial-independent.json", rows)
    passing = sum(all(field["status"] == "pass" for fields in row["checks"].values() for field in fields) for row in rows)
    print(json.dumps({"executed": len(rows), "passing": passing}))
    return int(passing != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
