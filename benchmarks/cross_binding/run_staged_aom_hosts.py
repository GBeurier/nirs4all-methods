# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the archived AOM selection campaigns in the bound CLI or SDK runtimes."""

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tomllib

from benchmarks.cross_binding.affine_stack_host_evidence import archived_dataset
from benchmarks.cross_binding.collect_portable_aom import observed_linkage
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_portable_aom import (
    compare,
    observed_output,
    read_json,
    sha256,
    verify_provenance,
    verify_rust,
)
from benchmarks.cross_binding.staged_aom_host_evidence import (
    BINDING_ROUTES,
    BINDINGS,
    METHODS,
    PROFILE,
    campaign_fixture,
    effective_inputs,
    observation,
    verify_campaign_host,
)


def run_hosts(fixtures, hosts, dag, library, out, node):
    """Use the already qualified DAG/Methods adapters on exact new inputs."""
    manifest = read_json(hosts / "collection-inputs.json")["arguments"]
    provenance = read_json(hosts / "runtime-provenance.json")
    examples = dag / "examples"
    out.mkdir()
    paths = {route: out / f"fixture-{route}.json" for route in fixtures}
    for route, path in paths.items():
        write_json(path, fixtures[route])
    process_driver = [sys.executable, str(examples / "qualify_staged_aom_process.py"), "--fixture"]
    commands = {
        "r": [*process_driver, str(paths["r"]), "--cli", manifest["dag_cli"], "--adapter", str(hosts / "r-adapter"),
              "--output", str(out / "r")],
        "octave": [*process_driver, str(paths["octave"]), "--native", str(hosts / "octave-adapter"), "--output", str(out / "octave")],
        "wasm": [node, str(examples / "qualify_staged_aom.mjs"), manifest["dag_wasm"], manifest["methods_sdk"], str(paths["wasm"])],
        **{route: [str(hosts / route), str(paths[route])] for route in ("rust-linked", "rust-dynamic")},
    }

    def run(route):
        environment = dict(os.environ)
        environment.pop("LD_PRELOAD", None)
        if route != "wasm":
            environment["LD_DEBUG"] = "libs"
        if route in {"r", "octave"}:
            environment["LD_PRELOAD"] = str(library)
        if route == "r":
            environment["R_LIBS"] = manifest["r_library"]
        path, log = out / f"{route}.json", out / f"{route}.log"
        with path.open("w") as stream, log.open("w") as stderr:
            subprocess.run(commands[route], env=environment, stdout=stream, stderr=stderr, check=True)
        if route != "wasm":
            dependencies = {"libn4m.so.2": library}
            if route == "octave":
                dependencies["libdag_ml_capi.so"] = Path(provenance["dag"]["c_library"]["path"])
            observed_linkage(log, dependencies)
        results = read_json(path)
        if len(results) != len(fixtures[route]):
            raise ValueError(f"{route}: the host did not measure every requested scenario")
        return route, results

    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        return dict(executor.map(run, commands))


def qualify(preview, hosts, dag, library, core, node, out, *, standalone=False):
    """Seal the matched runs and reproduce every result in new host processes."""
    catalog = read_json(preview / "index.json")
    cases = [(method, case) for method in METHODS for case in catalog[method]["cases"]]
    paths = [preview / path for _, case in cases for path in (case["native"], case["cppReference"]["archive"])]
    records = iter(read_archives(paths, core, node))
    sources = [(method, case, next(records), next(records)) for method, case in cases]
    pairs = zip(paths[::2], paths[1::2], strict=True)
    for (_, _, primary, cpp), (primary_path, cpp_path) in zip(sources, pairs, strict=True):
        primary["dataset"] = archived_dataset(primary_path, primary["datasetSha256"])
        cpp["dataset"] = archived_dataset(cpp_path, cpp["datasetSha256"])
    revision = sources[0][2]["run"]["runtime"]["library_revision"]
    dag_revision = subprocess.check_output(["git", "-C", str(dag), "rev-parse", "HEAD"], text=True).strip()
    dag_version = tomllib.loads((dag / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    provenance = verify_provenance(hosts, library, revision, dag_revision)
    _, rust = verify_rust(hosts, provenance)
    native_version = provenance["methods_shared"]["version"]
    fixtures = [campaign_fixture(method, primary, cpp) for method, _, primary, cpp in sources]
    with TemporaryDirectory(prefix="staged-aom-", dir=out.parent) as temp:
        work = Path(temp)
        measured = run_hosts(dict.fromkeys(BINDINGS, fixtures), hosts, dag, library, work / "initial", node)
        if standalone:
            count = record_direct_bindings(preview, sources, fixtures, measured, hosts, provenance, rust, work / "cli")
            (work / "cli").rename(out)
            print(json.dumps({"scenarios": len(cases), "passing_standalone_bindings": count}))
            return
        stage = work / "sealed"
        stage.mkdir()
        receipts = defaultdict(list)
        sealed_cases = {route: [] for route in BINDINGS}
        for index, (method, item, primary, cpp) in enumerate(sources):
            case, dataset = item["id"], primary["dataset"]
            _, effective, raw = effective_inputs(dataset)
            runs, edges = [], []
            for route, (language, linkage) in BINDINGS.items():
                campaign, predictions = observation(measured[route][index])
                outputs = [{"name": "prediction", "sample_ids": dataset["evaluate"]["sample_ids"],
                            "values": [[value] for value in predictions]}]
                identifier = f"aom-dag-{route}"
                runtime = {"engine": "dag-ml-staged-selection", "entrypoint": "execute_staged_selection",
                           "dag_version": dag_version, "dag_git_commit": dag_revision, "build_profile": "dev-release",
                           "methods_revision": revision, "methods_version": native_version, "methods_binding_linkage": linkage,
                           "staged_aom_route": route, "cold_replay": True, "input_archive_sha256": primary["sha256"],
                           "cpp_archive_sha256": cpp["sha256"], "dataset_sha256": primary["datasetSha256"],
                           "effective_input_sha256": effective, "effective_input_raw_f64le_sha256": raw}
                if route == "wasm":
                    runtime["methodsWasmSha256"] = provenance["methods_wasm"]["sha256"]
                    runtime["dagWasmSha256"] = provenance["dag"]["wasm"]["sha256"]
                else:
                    runtime["native_library_sha256"] = provenance["methods_shared"]["sha256"]
                    if linkage:
                        runtime["hostExecutableSha256"] = rust["rust"][linkage]["executable"]["sha256"]
                step = {**primary["recipe"]["pipeline"][-1], "operator": f"n4m:{method}",
                        "qualification_route": "dag-ml-host", "dag_recipe": fixtures[index]["request"]}
                recipe = {**primary["recipe"], "language": language, "profile": PROFILE,
                          "engine": "dag-ml-staged-selection", "pipeline": [*primary["recipe"]["pipeline"][:-1], step]}
                runs.append({"id": identifier, "mode": "in-n4a", "role": "binding", "recipe": recipe,
                             "runtime": runtime, "outputs": outputs, "metrics": {"campaign": campaign}})
                left = Path(item["native"]).stem
                rule = {"left": left, "right": identifier, "metric": "max_abs", "tolerance": item["tolerance"]}
                edge = recompute(rule, {left: primary["result"], identifier: {"outputs": outputs}})
                edges.append({**edge, "comparison_kind": "host_vs_same_build_pipeline", "left_archive_sha256": primary["sha256"]})
                sealed_cases[route].append(stage / method / case / f"{identifier}.n4a")
            receipts[method].append({"id": case, "inputs": dataset, "runs": runs, "comparisons": edges})
        for method, jobs in receipts.items():
            collect({"method_id": method, "cases": jobs}, "learner", stage / method, core, node)
        replay_inputs = defaultdict(list)
        sealed = {route: read_archives(paths, core, node) for route, paths in sealed_cases.items()}
        for index, (method, item, primary, cpp) in enumerate(sources):
            for route in BINDINGS:
                record = sealed[route][index]
                verify_campaign_host(method, item, primary, cpp, record)
                replay = campaign_fixture(method, {**primary, "dataset": record["dataset"]}, cpp)
                replay["request"] = record["recipe"]["pipeline"][-1]["dag_recipe"]
                replay_inputs[route].append(replay)
        replayed = run_hosts(replay_inputs, hosts, dag, library, work / "replay", node)
        for route, records in sealed.items():
            for record, fresh in zip(records, replayed[route], strict=True):
                campaign, values = observation(fresh)
                if (campaign != record["result"]["metrics"]["campaign"]
                        or [[value] for value in values] != record["result"]["outputs"][0]["values"]):
                    raise ValueError(f"{record['run']['scenario']}: the {route} run did not reproduce from its archive")
        write_json(stage / "replay-results.json", {"runs": sum(map(len, sealed.values())),
                   "archives": {route: [sha256(path) for path in paths] for route, paths in sealed_cases.items()}})
        stage.rename(out)
    print(json.dumps({"scenarios": len(cases), "passing_and_replayed_runs": len(cases) * len(BINDINGS)}))


def record_direct_bindings(preview, sources, fixtures, measured, hosts, provenance, rust, out):
    """Compare standalone binding calls against the verified native C++ observations."""
    from benchmarks.cross_binding import run_shared_spectral_bindings as direct
    from benchmarks.cross_binding.run_aom_sdk_qualification import predict_direct

    version = provenance["methods_shared"]["version"]
    revision = provenance["methods_shared"]["revision"]
    manifest = read_json(hosts / "collection-inputs.json")["arguments"]
    r_version = subprocess.check_output(
        [manifest["rscript"], "--vanilla", "-e", "cat(as.character(getRversion()))"], text=True,
    ).strip()
    octave_version = subprocess.check_output(
        [manifest["octave"], "--quiet", "--norc", "--eval", "disp(version());"], text=True,
    ).strip()
    count = 0
    for index, (method, case, primary, _) in enumerate(sources):
        _, identity, portable, _, _ = direct._prediction_operand(preview, method, case, revision)
        fixture = fixtures[index]
        reference = observed_output(fixture["outcome"], fixture["predictions"])
        raw = primary["dataset"]
        data = {**raw, "fit": {**raw["fit"], "x": fixture["x"], "y": fixture["y"]}}
        [python] = predict_direct(data, primary["recipe"])["outputs"]
        bindings = {"python": {"output": python, "runtime": {"package_version": version,
                                 "python": platform.python_version()}, **direct._delta("prediction", portable, python)}}
        for route, binding in BINDING_ROUTES.items():
            campaign, values = observation(measured[route][index])
            deltas = compare(observed_output(campaign, values), reference)
            if deltas["heldout_prediction_max_abs"] > case["tolerance"]:
                raise ValueError(f"{method}/{case['id']}/{route}: standalone selection differs from C++")
            result = {**portable, "values": np.asarray(values).reshape(len(values), -1).tolist()}
            runtime = {"package_version": version, "dag_revision": provenance["dag_native_code_revision"]}
            if route == "wasm":
                runtime.update(node=provenance["methods_wasm"]["node"], wasm_sha256=provenance["methods_wasm"]["sha256"])
            elif route == "octave":
                runtime["octave"] = octave_version
            elif route == "r":
                runtime["r"] = r_version
            else:
                linkage = route.removeprefix("rust-")
                runtime.update(version=version, linkage=linkage,
                               executable_sha256=rust["rust"][linkage]["executable"]["sha256"])
            bindings[binding] = {"output": result, "runtime": runtime, **direct._delta("prediction", portable, result)}
        if any(row["check"] != "pass" for row in bindings.values()):
            raise ValueError(f"{method}/{case['id']}: a standalone binding differs from the native prediction")
        target = out / method / case["id"]
        target.mkdir(parents=True)
        write_json(target / "standalone-bindings.json", {"schema": direct.SCHEMA, "kind": "prediction",
                                                        "identity": identity, "bindings": bindings})
        count += len(bindings)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preview", "hosts", "dag-source", "methods-library", "core-sdk", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--standalone", action="store_true", help="Execute the public roles without writing n4a archives")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    qualify(args.preview.resolve(), args.hosts.resolve(), args.dag_source.resolve(), args.methods_library.resolve(),
            args.core_sdk.resolve(), args.node, args.out.resolve(), standalone=args.standalone)


if __name__ == "__main__":
    main()
