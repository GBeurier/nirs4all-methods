# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce the archived Python SDK selector scopes through the R SDK, Core WASM and Core Rust role pipelines.

One batch walks every ``selection`` case of a staged preview whose primary is a ``python-binding`` archive. Each case
that a Methods selector role can express (the method has the ``selector`` role and the archived parameters are its
parameters) is fitted by every requested host on the exact archived dataset bytes, with the archived calibration fold
vector as the ``fold_ids`` fit input where the selector declares it. A host states the selected columns it reads from
its fitted Methods selector state, the projected held-out spectra and the terminal predictions. The collector

* checks the canonical identities of the case (primary and reference archive, dataset digest, library, revision);
* compares each host's selected columns, coordinates and projection exactly with the archived selection;
* seals each host run as a results-only Core archive and rereads it with Core;
* replays each sealed run in a fresh host process (R and WASM from the sealed recipe and dataset members, Rust from
  the same archived operand in a second process) and requires the same observation.

A case that no role can express is listed with its reason, never silently skipped.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import verify_host_receipt
from benchmarks.cross_binding.method_operations import role_method
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import methods_manifest
from benchmarks.cross_binding.run_matched_transform_hosts import archive_member, sha
from benchmarks.cross_binding.run_r_prediction_qualification import (
    r_environment,
)
from benchmarks.cross_binding.selection_host_evidence import (
    HOSTS,
    HOSTS_TERMINAL,
    OCTAVE_FOLD_GAP,
    SELECTION_OBSERVER,
    SELECTION_PROFILES,
    SOURCE_ROUTE,
    expected_inputs,
    host_comparison,
    host_run,
    host_steps,
)

DRIVERS = Path(__file__).with_name("qualification_drivers")
WASM_DRIVER = Path(__file__).with_name("run_archived_selection_wasm.mjs")
BATCH = 16  # archives per Core process


def native_fold_plan(rows: int, folds: int) -> list[int]:
    """The canonical contiguous fold plan of the Methods selector adapters: size max(1, n // k), the last fold absorbs the rest."""
    size = max(1, rows // folds)
    return [min(index // size, folds - 1) for index in range(rows)]


def native_manifest(library: Path) -> dict[str, dict]:
    """The role manifest of the exact library under qualification, read through its C ABI.

    The Methods WASM module is only needed to run the WASM host; every other host qualifies the native library itself,
    whose own ``n4m_method_manifest_json`` is the manifest its roles are resolved from.
    """
    native = ctypes.CDLL(str(library))
    native.n4m_method_manifest_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    needed = ctypes.c_size_t()
    if native.n4m_method_manifest_json(None, 0, ctypes.byref(needed)):
        raise RuntimeError(f"{library.name}: n4m_method_manifest_json refused the size query")
    buffer = ctypes.create_string_buffer(needed.value)
    size = ctypes.c_size_t(needed.value)
    if native.n4m_method_manifest_json(buffer, size.value, ctypes.byref(size)):
        raise RuntimeError(f"{library.name}: n4m_method_manifest_json failed")
    return {entry["method_id"]: entry for entry in json.loads(buffer.raw[:size.value])["methods"]}


def bound_binding_library(library: Path) -> None:
    """Refuse a Python binding that loaded another libn4m than the one under qualification."""
    mapped = {Path(line.split(maxsplit=5)[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libn4m.so" in line}
    if mapped != {library.resolve()}:
        raise ValueError(f"The Python binding mapped {sorted(map(str, mapped))}, not {library}")


def scopes(args, manifest):
    """Select and verify the archived selector scopes of the preview; return (scopes, withheld)."""
    index = json.loads((args.preview / "index.json").read_bytes())
    wanted = [(method, case) for method, entry in sorted(index.items()) for case in entry["cases"]
              if (case.get("kind"), case.get("language")) == ("selection", "Python")
              and (not args.method or method in args.method)]
    found, withheld = [], []
    for start in range(0, len(wanted), BATCH):
        chunk = wanted[start:start + BATCH]
        primaries = [(args.preview / case["native"]).resolve() for _, case in chunk]
        references = [(args.preview / case["reference"]).resolve() for _, case in chunk]
        if any(not path.is_relative_to(args.preview) for path in (*primaries, *references)):
            raise ValueError("A source archive leaves the preview")
        records = read_archives(primaries + references, args.core_sdk, args.node)
        for (method, case), path, source, reference in zip(chunk, primaries, records[:len(chunk)],
                                                           records[len(chunk):], strict=True):
            raw = archive_member(path, "dataset.json")
            dataset = json.loads(raw)
            run, recipe = source["run"], source["recipe"]
            runtime = run["runtime"]
            if (source["sha256"] != sha(path.read_bytes()) or source["datasetSha256"] != sha(raw)
                    or (run["method"], run["scenario"]) != (method, case["id"]) or run["mode"] != "in-n4a"
                    or run["role"] != "binding" or recipe.get("profile") not in SELECTION_PROFILES
                    or recipe["pipeline"][1].get("operator") != SELECTION_OBSERVER
                    or len(source["result"]["outputs"]) != 1
                    or source["result"]["outputs"][0]["name"] != "selected-spectra"):
                raise ValueError(f"{path}: not a Python SDK selection operand of {method}/{case['id']}")
            step = recipe["pipeline"][0]
            # A Method id that groups several operations runs each one through its own generic role.
            role = role_method(method, step)
            entry = manifest.get(role)
            reason = None
            if (runtime.get("library_revision"), runtime.get("native_library_sha256")) != (args.revision, args.library_sha):
                reason = "different source build"
            elif entry is None or step["method"] != method:
                reason = "method absent from the frozen role manifest"
            elif "selector" not in entry["roles"]:
                reason = (f"the Methods role method {role} has roles {entry['roles']}, not selector: its archived "
                          f"operand ({', '.join(sorted(step['params']))}) is not expressible as a generic role")
            elif extra := sorted(set(step["params"]) - {param["name"] for param in entry["params"]}):
                reason = f"archived parameters {extra} are not parameters of the Methods role method"
            if reason:
                withheld.append({"method": method, "case": case["id"], "reason": reason})
                continue
            declared = entry["inputs"].get("fold_ids", "none") != "none"
            present = "fold_ids" in dataset["fit"]
            folds = step["params"].get("cv")
            default_plan = (native_fold_plan(len(dataset["fit"]["sample_ids"]), folds)
                            if present and isinstance(folds, int) else None)
            ref_output = reference["result"]["outputs"][0]
            found.append({
                "method": method, "role_method": role, "id": case["id"], "path": path, "source": source,
                "dataset": dataset,
                "dataset_raw": raw, "params": step["params"], "fold_ids": declared and present,
                "fold_policy": {"declared_by_method": declared, "archived_vector_present": present,
                                "passed_as_fit_input": declared and present,
                                "archived_equals_native_default_plan":
                                    None if default_plan is None else default_plan == dataset["fit"]["fold_ids"]},
                "reference": {"archive": case["reference"], "sha256": reference["sha256"],
                              "dataset_sha256": reference["datasetSha256"], "role": reference["run"]["role"],
                              "same_dataset": reference["datasetSha256"] == source["datasetSha256"],
                              "selected_columns_equal": ref_output["selected_columns"]
                              == source["result"]["outputs"][0]["selected_columns"]},
            })
    return found, withheld


def stage(work: Path, host: str, scope: dict) -> tuple[Path, Path, dict]:
    """Write one scope's dataset member and host recipe; return their paths and the host recipe."""
    name = f"{scope['method']}--{scope['id']}"
    directory = work / host / name
    directory.mkdir(parents=True)
    recipe = {"language": HOSTS[host]["language"], "pipeline": host_steps(scope["role_method"], scope["params"])}
    (directory / "dataset.json").write_bytes(scope["dataset_raw"])
    write_json(directory / "recipe.json", recipe)
    return directory / "dataset.json", directory / "recipe.json", recipe


def run_r(args, jobs, work):
    """One fresh R process over (name, dataset, recipe, fold flag) jobs."""
    plan = work / "r-plan.json"
    write_json(plan, [{"id": name, "dataset": str(data), "recipe": str(recipe), "fold_ids": folds, "record_refusal": True}
                      for name, data, recipe, folds in jobs])
    env = r_environment(args.native_library, args.r_sdk_source, args.r_sdk_revision)
    env["R_LIBS"] = str(args.r_library)
    child = subprocess.run([args.rscript, "--vanilla", str(DRIVERS / "role_selection.R"), str(plan)], env=env,
                           capture_output=True, text=True, check=False, timeout=7200)
    (work / "r.log").write_text(child.stderr, encoding="utf-8")
    if child.returncode:
        raise RuntimeError(f"r: host exited {child.returncode}: {child.stderr[-3000:]}")
    result = json.loads(child.stdout)
    runtime = result["runtime"]
    if runtime["loaded_libn4m"] != str(args.native_library) or runtime["native_sha256"] != args.library_sha:
        raise ValueError("r: the host did not load exactly the requested libn4m")
    runtime["loaded_libn4m"] = Path(runtime["loaded_libn4m"]).name
    runtime |= {"engine": "nirs4all-r-sdk", "methods_binding_linkage": "dynamic"}
    return runtime, result["results"]


def run_wasm(args, jobs, work):
    """One fresh Node process over the same jobs, on Core's N4mRolePipeline and the Methods WASM module."""
    plan = work / "wasm-plan.json"
    write_json(plan, [{"id": name, "dataset": str(data), "recipe": str(recipe), "fold_ids": folds, "record_refusal": True}
                      for name, data, recipe, folds in jobs])
    child = subprocess.run([args.node, str(WASM_DRIVER), "--core-sdk", str(args.wasm_core_sdk), "--methods-sdk",
                            str(args.methods_sdk), "--plan", str(plan)],
                           capture_output=True, text=True, check=False, timeout=7200)
    (work / "wasm.log").write_text(child.stderr, encoding="utf-8")
    if child.returncode:
        raise RuntimeError(f"wasm: host exited {child.returncode}: {child.stderr[-3000:]}")
    result = json.loads(child.stdout)
    if result["runtime"]["methods_revision"] != args.revision:
        raise ValueError("wasm: the Methods WASM module is not the requested revision")
    return result["runtime"] | {"engine": "core-wasm-sdk"}, result["results"]


def process_independent(result):
    """A Rust result without the temporary directory of the library copy that the Core SDK loads in each process."""
    runtime = dict(result.get("runtime", {}))
    runtime.pop("loaded_libn4m", None)
    runtime["runtime_attestation"] = {key: value for key, value in runtime.get("runtime_attestation", {}).items()
                                      if key != "library_path"}
    return {**result, "runtime": runtime}


def run_rust(args, jobs, work, linkage):
    """Core Rust: one fresh process per archived primary (the harness reads the primary archive itself)."""
    binary = args.rust_executable[linkage]
    with Path(binary).open("rb") as stream:
        executable_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results, runtime = [], None
    for name, archive, _, _ in jobs:
        with TemporaryDirectory(prefix="rust-selection-", dir=work) as directory:
            child = subprocess.run([binary, str(archive), str(args.native_library), args.revision], env=environment | {
                "TMPDIR": directory}, capture_output=True, text=True, check=False, timeout=900)
        if child.returncode:
            results.append({"id": name, "refusal": child.stderr.strip() or f"Rust exited with {child.returncode}"})
            continue
        raw = json.loads(child.stdout)
        if raw["runtime"].get("core_feature") != f"methods-{linkage}":
            raise ValueError(f"{name}: expected the exclusive Rust {linkage} runtime")
        (observed,) = raw["outputs"]
        runtime = {**raw["runtime"], "rust_executable_sha256": executable_sha}
        results.append({
            "id": name, "recipe": raw["recipe"], "runtime": runtime, **observed,
            "effective_input_raw_f64le_sha256": runtime["effective_input_raw_f64le_sha256"],
            "effective_input_shapes": runtime["effective_input_shapes"],
            "fitted_state_replay_exact": runtime["fitted_state_replay_exact"],
            "fitted_envelope_sha256": runtime["fitted_envelope_sha256"],
            "values": [value for row in observed["values"] for value in row],
        })
    with Path(binary).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != executable_sha:
            raise ValueError(f"{binary}: Rust executable changed during selector replay")
    return runtime or {}, results


def run_octave(args, found, work):
    """Octave through DAG-ML: REFIT, export and a fresh target-free replay per scope.

    A selector that takes the archived ``fold_ids`` receives it through the DAG adapter's sample-ID keyed ``fold_ids``
    row input, at REFIT only, when ``--octave-fold-ids`` is given; the fit audit must show the archived vector of the
    fit rows. Without the flag such a scope stays unsupported, never run under another fold plan. The Octave
    qualification adapter returns predictions and the REFIT payload. The collector reads the selected columns from
    the fitted selector state through the Methods Python binding (declared in ``selection_reader``), which also
    projects the held-out rows.
    """
    import importlib.metadata

    from dag_ml import _dag_ml as dag_native
    from n4m.roles._base import NativeEstimator
    from n4m.roles._base import manifest as binding_manifest

    binding_manifest()  # load the binding's libn4m now, so that the reader below is attested
    bound_binding_library(args.native_library)

    from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
        ENTRYPOINTS,
        OWNER_ADAPTER,
        OWNER_DRIVER,
        file_sha256,
        owner_adapter,
        run_dag_octave,
    )

    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    adapter = owner_adapter(args.dag_source, args.dag_adapter_revision)
    terminal = HOSTS_TERMINAL
    results = []
    for scope in found:
        name = f"{scope['method']}--{scope['id']}"
        if scope["fold_ids"] and not args.octave_fold_ids:
            results.append({"id": name, "unsupported": OCTAVE_FOLD_GAP})
            continue
        fit, evaluate = scope["dataset"]["fit"], scope["dataset"]["evaluate"]
        names = [f"column-{index}" for index in range(len(evaluate["axis"]))]
        dataset = {"fit": {"sample_ids": fit["sample_ids"], "x": fit["x"], "feature_names": names,
                           "y": [float(row[0]) for row in fit["y"]]},
                   "evaluate": {"sample_ids": evaluate["sample_ids"], "x": evaluate["x"], "feature_names": names}}
        steps = [{"methodId": scope["role_method"], "params": scope["params"]},
                 {"methodId": terminal["class"].removeprefix("n4m:"), "params": terminal["params"]}]
        label = "sel-" + hashlib.sha256(name.encode()).hexdigest()[:12]
        directory = work / "octave" / label
        directory.mkdir(parents=True)
        predictions, runtime, dsl, payload = run_dag_octave(
            args, adapter, dataset, steps, {}, label, directory, node="model:selection-ridge",
            fold_ids=fit["fold_ids"] if scope["fold_ids"] else None)
        saved = json.loads(payload.decode("utf-8"))
        qualified = [f"data:x/{column}" for column in names]
        if saved["schema"] != "dagml.methods.regression.v1" or saved["feature_names"] != qualified or len(saved["states"]) != 2:
            raise ValueError(f"{name}: unexpected Octave REFIT artifact")
        state = bytes(saved["states"][0])
        selector = NativeEstimator.from_n4me(state)
        if selector._method_id != scope["role_method"]:
            raise ValueError(f"{name}: the exported first state is not the {scope['role_method']} selector")
        order = [int(index) for index in selector.selected_indices_]
        projected = selector.transform(np.asarray(evaluate["x"], dtype=np.float64))
        runtime.update(
            methods_revision=args.revision, native_library_sha256=args.library_sha,
            dag_revision=args.dag_adapter_revision, dag_version=importlib.metadata.version("dag-ml"),
            dag_extension_sha256=file_sha256(Path(dag_native.__file__)),
            dag_octave_adapter_sha256=file_sha256(args.dag_source / OWNER_ADAPTER),
            dag_octave_driver_sha256=file_sha256(args.dag_source / OWNER_DRIVER),
            octave_role_pipeline_mex_sha256=file_sha256(args.methods_octave / "+n4m" / "n4m_role_pipeline_mex.mex"),
            refit_artifact_sha256=hashlib.sha256(payload).hexdigest(), dag_label=label,
            projection_executor="n4m Python binding transform of the Octave-fitted selector state")
        if list(ENTRYPOINTS) != runtime["entrypoints"]:
            raise ValueError(f"{name}: unexpected DAG entrypoints")
        expected = expected_inputs(scope["dataset"], scope["fold_ids"])
        if scope["fold_ids"] and runtime["fold_ids_raw_f64le_sha256"] != expected["sha256"]["fold_ids"]:
            raise ValueError(f"{name}: the Octave fit received another fold vector than the archived one")
        results.append({
            "id": name, "runtime": runtime,
            "recipe": {"language": "Octave", "pipeline": [{"id": "model", "kind": "model", "inputs": [],
                                                           "operator": "n4m.RolePipeline", "steps": steps,
                                                           "node_params": {}}], "dag_recipe": dsl},
            "effective_input_raw_f64le_sha256": expected["sha256"], "effective_input_shapes": expected["shapes"],
            "fitted_state_replay_exact": True,
            "fitted_envelope_sha256": hashlib.sha256(payload).hexdigest(),
            "selection_order": order, "selector_state_sha256": hashlib.sha256(state).hexdigest(),
            "sample_ids": evaluate["sample_ids"], "shape": list(projected.shape),
            "values": [value for row in projected.tolist() for value in row],
            "prediction": [float(value) for value in predictions]})
    return {}, results


def measure(host, scope, result, runtime, recipe, args):
    """Verify one host result and type it as one sealed case of its method."""
    run = host_run(host, scope, result, runtime, recipe, args)
    steps = result.get("steps")
    if steps is not None and ([step["method_id"] for step in steps] != [scope["role_method"], "models.regularized.ridge"]
                              or [step["role"] for step in steps] != ["selector", "regressor"]):
        raise ValueError(f"{host} {scope['method']}/{scope['id']}: unexpected fitted step roles")
    comparison = host_comparison(host, scope, run)
    return {"id": scope["id"], "inputs": scope["dataset"], "runs": [run], "comparisons": [comparison]}


def seal(args, host, measured, tested):
    """Seal each method's cases of one host, reopen them with Core and check them against the archived primary."""
    root = args.out / host
    root.mkdir(parents=True)
    sealed = []
    for method, observations in measured.items():
        directory = root / method
        collect({"method_id": method, "cases": [outcome for _, outcome in observations]}, tested, directory,
                args.core_sdk, args.node)
        index = json.loads((directory / "comparison-index.json").read_bytes())
        for (scope, outcome), recorded in zip(observations, index["cases"], strict=True):
            source = scope["source"]
            anchored = {"dataset_sha256": source["datasetSha256"], "records": {SOURCE_ROUTE: source},
                        "outputs": {SOURCE_ROUTE: source["result"]}}
            verify_host_receipt(directory, method, recorded, anchored, args.core_sdk, args.node)
            (run,) = recorded["runs"]
            sealed.append((scope, directory / run["archive"]))
    return sealed


def replay_equal(stored: dict, fresh: dict, scope: dict) -> bool:
    """A fresh process must reproduce the sealed selection, spectra and predictions exactly."""
    if "refusal" in fresh:
        return False
    order = [int(index) for index in fresh["selection_order"]]
    values = np.asarray([float(value) for value in fresh["values"]], dtype=np.float64)
    prediction = np.asarray([float(value) for value in fresh["prediction"]], dtype=np.float64)
    selected, predicted = stored["outputs"]
    return (order == selected["selection_order"] and fresh["selector_state_sha256"] == selected["selector_state_sha256"]
            and values.tobytes() == np.asarray(selected["values"], dtype=np.float64).reshape(-1).tobytes()
            and prediction.tobytes() == np.asarray(predicted["values"], dtype=np.float64).reshape(-1).tobytes())


def replay_sealed(args, host, sealed, work):
    """Replay every sealed host archive in a fresh process from its own members; one row per archive."""
    if not sealed:
        return []
    records = read_archives([path for _, path in sealed], args.core_sdk, args.node)
    rows = []
    if host == "octave":
        _, fresh = run_octave(args, [scope for scope, _ in sealed], work / "replay-octave")
    elif host.startswith("rust"):
        jobs = [(f"{scope['method']}--{scope['id']}", scope["path"], None, None) for scope, _ in sealed]
        _, results = run_rust(args, jobs, work, host.removeprefix("rust-"))
        fresh = results
    else:
        jobs = []
        for (scope, path), record in zip(sealed, records, strict=True):
            name = f"{scope['method']}--{scope['id']}"
            directory = work / "replay" / name
            directory.mkdir(parents=True)
            (directory / "dataset.json").write_bytes(archive_member(path, "dataset.json"))
            write_json(directory / "recipe.json", record["recipe"])
            jobs.append((name, directory / "dataset.json", directory / "recipe.json",
                         bool(record["run"]["runtime"]["fold_ids_passed"])))
        runner = run_r if host == "r" else run_wasm
        _, fresh = runner(args, jobs, work)
    for (scope, path), record, observed in zip(sealed, records, fresh, strict=True):
        rows.append({"method": scope["method"], "case": scope["id"], "archive_sha256": record["sha256"],
                     "status": "pass" if replay_equal(record["result"], observed, scope) else "fail",
                     **({"refusal": observed["refusal"]} if "refusal" in observed else {})})
    return rows


def campaign(args):
    args.library_sha = sha(args.native_library.read_bytes())
    manifest = methods_manifest(args) if args.methods_sdk else native_manifest(args.native_library)
    found, withheld = scopes(args, manifest)
    args.out.mkdir(parents=True)
    summary = {"revision": args.revision, "native_library_sha256": args.library_sha, "preview": str(args.preview),
               "index_sha256": sha((args.preview / "index.json").read_bytes()),
               "scopes_requested": len(found) + len(withheld), "scopes_expressible": len(found),
               "unmatched": withheld, "hosts": {}}
    failures = 0
    for host in args.host:
        started = time.monotonic()
        measured, refused, unsupported, mismatches = defaultdict(list), [], [], []
        with TemporaryDirectory(prefix=f"selection-{host}-", dir=args.out.parent) as temp:
            work = Path(temp)
            if host == "octave":
                runtime, results = run_octave(args, found, work)
                recipes = {}
            elif host.startswith("rust"):
                jobs = [(f"{scope['method']}--{scope['id']}", scope["path"], None, None) for scope in found]
                runtime, results = run_rust(args, jobs, work, host.removeprefix("rust-"))
                first_pass = [process_independent(result) for result in results]
                _, again = run_rust(args, jobs, work, host.removeprefix("rust-"))
                again = [process_independent(result) for result in again]
                if first_pass != again:
                    differing = {first["id"]: sorted(key for key in first.keys() | second.keys()
                                                     if first.get(key) != second.get(key))
                                 for first, second in zip(first_pass, again, strict=True) if first != second}
                    raise ValueError(f"{host}: a fresh Rust process did not reproduce the observations or refusals: "
                                     f"{dict(list(differing.items())[:5])}")
                recipes = {}
            else:
                jobs, recipes = [], {}
                for scope in found:
                    data, recipe_path, recipe = stage(work, host, scope)
                    name = f"{scope['method']}--{scope['id']}"
                    jobs.append((name, data, recipe_path, scope["fold_ids"]))
                    recipes[name] = recipe
                runner = run_r if host == "r" else run_wasm
                runtime, results = runner(args, jobs, work)
            for scope, result in zip(found, results, strict=True):
                name = f"{scope['method']}--{scope['id']}"
                if result["id"] != name:
                    raise ValueError(f"{host}: results differ from the planned cases")
                if "unsupported" in result:
                    unsupported.append({"method": scope["method"], "case": scope["id"], "reason": result["unsupported"]})
                    continue
                if "refusal" in result:
                    refused.append({"method": scope["method"], "case": scope["id"], "refusal": result["refusal"]})
                    continue
                own = host.startswith("rust") or host == "octave"
                recipe = result["recipe"] if own else recipes[name]
                run_runtime = result["runtime"] if own else runtime
                outcome = measure(host, scope, result, run_runtime, recipe, args)
                measured[scope["method"]].append((scope, outcome))
                if outcome["comparisons"][0]["status"] != "pass":
                    mismatches.append({"method": scope["method"], "case": scope["id"], "comparison": outcome["comparisons"][0]})
            tested = {"octave": "model"}.get(host, "tested" if host.startswith("rust") else "0")
            sealed = seal(args, host, measured, tested)
            replays = replay_sealed(args, host, sealed, work)
        replay_failures = [row for row in replays if row["status"] != "pass"]
        summary["hosts"][host] = {
            "executed": len(found), "sealed": len(sealed), "pass": len(sealed) - len(mismatches),
            "fail": len(mismatches), "refused": len(refused), "unmatched": len(unsupported), "mismatches": mismatches,
            "refusals": refused, "unsupported": unsupported,
            "replays": dict(Counter(row["status"] for row in replays)), "replay_failures": replay_failures,
            "seconds": round(time.monotonic() - started, 1)}
        failures += len(mismatches) + len(refused) + len(replay_failures)
        print(json.dumps({host: {key: summary["hosts"][host][key] for key in
                                 ("executed", "sealed", "pass", "fail", "refused", "unmatched", "replays", "seconds")}}), flush=True)
    write_json(args.out / "summary.json", summary)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "native-library", "core-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--methods-sdk", type=Path,
                        help="Methods WASM module (the role manifest of the WASM host); without it the role manifest "
                             "is read from --native-library")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--host", action="append", choices=list(HOSTS), required=True)
    parser.add_argument("--dag-source", type=Path, help="DAG-ML owner source of the Octave adapter")
    parser.add_argument("--dag-adapter-revision")
    parser.add_argument("--octave", type=Path)
    parser.add_argument("--methods-octave", type=Path)
    parser.add_argument("--octave-fold-ids", action="store_true",
                        help="pass archived fold vectors to the DAG Octave adapter's fold_ids row input")
    parser.add_argument("--r-sdk-source", type=Path)
    parser.add_argument("--r-sdk-revision")
    parser.add_argument("--r-library", type=Path)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--wasm-core-sdk", type=Path, help="Core JS SDK 0.7.0 entry module (fitInputs on N4mRolePipeline.fit)")
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    args = parser.parse_args()
    args.preview = args.preview.resolve(strict=True)
    args.native_library = args.native_library.resolve(strict=True)
    args.out = args.out.resolve()
    args.rust_executable = {"linked": args.rust_linked, "dynamic": args.rust_dynamic}
    for name in ("dag_source", "octave", "methods_octave"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    if "r" in args.host and not (args.r_sdk_source and args.r_sdk_revision and args.r_library):
        parser.error("the r host needs --r-sdk-source, --r-sdk-revision and --r-library")
    if "wasm" in args.host and not (args.wasm_core_sdk and args.methods_sdk):
        parser.error("the wasm host needs --wasm-core-sdk and --methods-sdk")
    if "octave" in args.host and not (args.dag_source and args.dag_adapter_revision and args.octave and args.methods_octave):
        parser.error("the octave host needs --dag-source, --dag-adapter-revision, --octave and --methods-octave")
    for host in args.host:
        if host.startswith("rust") and not args.rust_executable[host.removeprefix("rust-")]:
            parser.error(f"the {host} host needs --{host}")
    if args.methods_sdk:
        args.methods_sdk = args.methods_sdk.resolve(strict=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
