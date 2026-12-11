# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived EPO external-D and spectral-encoding scopes, refitted through the SDK pipeline of every host.

Five matched ``python-binding`` archives of the transform-variants preview
(old candidate e1168a37, ABI 2.26) qualify two SDK contracts of Methods ABI 2.28:

- ``preprocessing.orthogonalization.epo`` / ``external-d-centered-{false,true}``:
  EPO fitted on the fit rows with their measured D (``calibration_d``), then
  applied to the evaluate rows with theirs (``all_d``). The row input
  ``external_parameter`` is keyed by sample ID; the result is the evaluate
  ``spectra`` on the evaluate axis;
- ``preprocessing.feature_selection.spectral_encoding`` / ``lvse-heldout-scores``,
  ``gcu-heldout``, ``gcu-changed-other-rows``: LVSE / GCU fitted on the fit rows;
  the result is the ``component_scores`` of the evaluate rows on the one-based
  component axis.

The runner

1. verifies each archive container and member digests against its receipt;
2. writes one case JSON: the archived partitions, the recipe as n4m role tokens
   (EPO ``{scale}``; ``n4m.decomposition.LVSE``/``GCU`` parameters become the
   ``spectral_encoding`` role parameters with ``kind`` ``lvse``/``gcu``), then a
   terminal Ridge, and for EPO the measured D of every fit and evaluate row,
   mapped by sample ID from ``calibration_d`` / ``all_d``. Role pipelines end with
   an estimator and the archives have no target: the Ridge target is the
   archived fit index of each sample (``bookkeeping-fit-index``). It never
   reaches the transform and no prediction is compared;
3. fits and transforms in a fresh process of each route:

   - ``wasm``: Core WASM ``N4mRolePipeline.fitSpectra`` + ``transformSpectra`` /
     ``componentScores`` (``rowInputs.externalParameter``);
   - ``rust-dynamic`` / ``rust-linked``: Core Rust ``fit_spectra_with_rows`` +
     ``transform_spectra_with_rows`` / ``component_scores`` (``--row-inputs`` of the
     Rust qualification host);
   - ``r``: R SDK ``nirs4all_fit_role_recipe`` + ``nirs4all_preprocess`` /
     ``nirs4all_component_scores`` (``row_inputs``);
   - ``octave``: DAG-ML packaged REFIT on the fit rows, then a cold replay of the
     package on the evaluate rows in a fresh target-free Octave worker; typed data
     port of the Methods transform (``RolePipeline.transformWithInputs``);

4. compares each result with the archive: the sample IDs, axis, unit and every
   value exactly at the archived binary32 precision;
5. seals every archived-variant run as a results-only Core archive (the common
   ``collect`` writer, Methods qualification wire) and reopens it with Core.

Controls and negatives (fresh processes too, never sealed):

- ``reversed``: fit and evaluate rows (and their D) in reversed physical order;
  the result must match by sample ID and a positional comparison must be refused;
- ``missing-d`` (EPO): the first evaluate row has no measured D; every route must
  refuse it;
- ``invalid-rank`` (encoders): ``rank: 0``, below the documented manifest bound
  (``rank >= 1``); every route must refuse it before any result.

``--cold OUT`` (a fresh process): reopens every sealed archive with Core,
rebuilds the case from the sealed dataset and recipe, refits it in a fresh
process of its route and requires the sealed result exactly; linked and dynamic
Rust must agree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import collect, read_archives

PROFILE = "sdk-row-inputs-and-component-scores-v1"
EPO = "preprocessing.orthogonalization.epo"
ENCODING = "preprocessing.feature_selection.spectral_encoding"
SCOPES = ((EPO, "external-d-centered-false"), (EPO, "external-d-centered-true"),
          (ENCODING, "lvse-heldout-scores"), (ENCODING, "gcu-heldout"),
          (ENCODING, "gcu-changed-other-rows"))
ENCODERS = {"n4m.decomposition.LVSE": "lvse", "n4m.decomposition.GCU": "gcu"}
TESTED = "test"
HERE = Path(__file__).resolve().parent
ROUTES = {
    "wasm": {"run_id": "core-wasm-sdk", "language": "js-wasm",
             "binding": ("js_wasm", "Core WASM SDK", "JavaScript")},
    "rust-dynamic": {"run_id": "core-rust-dynamic-sdk", "language": "rust",
                     "binding": ("rust_dynamic", "Core Rust SDK · dynamic", "Rust")},
    "rust-linked": {"run_id": "core-rust-linked-sdk", "language": "rust",
                    "binding": ("rust_linked", "Core Rust SDK · linked", "Rust")},
    "r": {"run_id": "r-sdk", "language": "r", "binding": ("r", "R SDK", "R")},
    "octave": {"run_id": "octave-dag-sdk", "language": "octave",
               "binding": ("octave", "Octave MEX via DAG-ML", "Octave")},
}
VARIANTS = {"archived": (EPO, ENCODING), "reversed": (EPO, ENCODING), "missing-d": (EPO,),
            "invalid-rank": (ENCODING,)}
# The owner refusal each negative must reach, per route.
REFUSALS = {
    "missing-d": {"wasm": "not aligned", "rust-dynamic": "not aligned", "rust-linked": "not aligned",
                  "r": "not aligned", "octave": "external_parameter has no value for some sample IDs"},
    "invalid-rank": dict.fromkeys(ROUTES, "rank"),
}
TERMINAL = {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.125}}
BOOKKEEPING = "bookkeeping-fit-index"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_source(path: Path) -> dict:
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    return {"path": str(path), "revision": revision, "dirty": bool(dirty)}


def read_case(root: Path, method: str, name: str) -> dict:
    archive = root / method / name / "python-binding.n4a"
    receipt = json.loads(archive.with_name("python-binding.receipt.json").read_bytes())
    if file_sha(archive) != receipt["container_sha256"]:
        raise ValueError(f"{archive}: container digest differs from its receipt")
    members, digests = {}, {}
    with zipfile.ZipFile(archive) as package:
        for member in receipt["members"]:
            data = package.read(member["path"])
            if sha(data) != member["sha256"] or len(data) != member["byte_length"]:
                raise ValueError(f"{archive}: member {member['path']} differs from its receipt")
            members[member["path"]] = json.loads(data)
            digests[member["path"]] = member["sha256"]
    recipe, dataset, run = members["recipe.json"], members["dataset.json"], members["run.json"]
    (step,) = [s for s in recipe["pipeline"] if s.get("id") == "domain-transform"]
    if step["method"] != method or run["scenario"] != name:
        raise ValueError(f"{archive}: the recipe method or scenario differs from the scope")
    (reference,) = members["result.json"]["outputs"]
    if reference["sample_ids"] != dataset["evaluate"]["sample_ids"]:
        raise ValueError(f"{archive}: the archived result does not cover the evaluate partition")
    return {"method": method, "case": name, "archive": str(archive),
            "container_sha256": receipt["container_sha256"], "dataset_sha256": digests["dataset.json"],
            "operator": step["operator"], "params": step["params"], "dataset": dataset,
            "reference": reference, "source_runtime": run["runtime"]}


def role_params(method: str, operator: str, params: dict) -> dict:
    """Archived SDK parameters as the parameters of the Methods role ``method``."""
    if method == EPO:
        return dict(params)
    return {"kind": ENCODERS[operator], **params}


def measured_d(dataset: dict) -> dict:
    """The measured D of every row by sample ID; calibration and apply D must agree on the fit rows."""
    calibration = dict(zip(dataset["calibration_d"]["source_sample_ids"], dataset["calibration_d"]["values"],
                           strict=True))
    every = dict(zip(dataset["all_d"]["source_sample_ids"], dataset["all_d"]["values"], strict=True))
    fit, evaluate = dataset["fit"]["sample_ids"], dataset["evaluate"]["sample_ids"]
    if sorted(calibration) != sorted(fit) or sorted(every) != sorted(fit + evaluate):
        raise ValueError("calibration_d must cover the fit rows and all_d every row")
    if any(calibration[sid] != every[sid] for sid in fit):
        raise ValueError("Calibration rows must have the same measured d at fit and apply")
    return every


def case_document(method: str, name: str, dataset: dict, params: dict, output: str, variant: str) -> dict:
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    fit = {"sample_ids": list(fit["sample_ids"]), "x": fit["x"], "axis": fit["axis"],
           "axis_unit": fit["axis_unit"], "y": [[float(i)] for i in range(len(fit["sample_ids"]))]}
    evaluate = {"sample_ids": list(evaluate["sample_ids"]), "x": evaluate["x"], "axis": evaluate["axis"],
                "axis_unit": evaluate["axis_unit"]}
    if variant == "reversed":
        fit = {**fit, **{key: fit[key][::-1] for key in ("sample_ids", "x", "y")}}
        evaluate = {**evaluate, **{key: evaluate[key][::-1] for key in ("sample_ids", "x")}}
    if variant == "invalid-rank":
        params = {**params, "rank": 0}
    document = {"method": method, "case": name, "variant": variant, "output": output,
                "target": BOOKKEEPING,
                "steps": [{"class": f"n4m:{method}", "params": params}, TERMINAL],
                "fit": fit, "evaluate": evaluate, "external_parameter": None}
    if method == EPO:
        d = measured_d(dataset)
        # In the physical row order of each partition; a missing ID is left out, never filled.
        rows = {part: [sid for sid in document[part]["sample_ids"]
                       if not (variant == "missing-d" and part == "evaluate"
                               and sid == dataset["evaluate"]["sample_ids"][0])]
                for part in ("fit", "evaluate")}
        document["external_parameter"] = {part: {"sample_ids": ids, "values": [d[sid] for sid in ids]}
                                          for part, ids in rows.items()}
    return document


def command(route: str, path: Path, work: Path, args) -> tuple[list[str], dict]:
    env = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "N4M_LIBRARY_PATH"}}
    if route == "wasm":
        return [args.node, str(HERE / "wasm_host.mjs"), str(path), str(args.core_index),
                str(args.methods_index)], env
    if route.startswith("rust-"):
        host = args.rust_dynamic if route == "rust-dynamic" else args.rust_linked
        env.pop("LD_LIBRARY_PATH", None)
        return [str(host), "--row-inputs", str(path), str(args.native_library), args.revision], env
    if route == "r":
        env.update(R_LIBS=args.r_libs, N4M_LIB_PATH=str(args.native_library), LD_PRELOAD=str(args.native_library),
                   LD_LIBRARY_PATH=f"{args.r_home}/lib", PATH=f"{args.r_home}/bin:{env['PATH']}")
        return [f"{args.r_home}/bin/Rscript", str(HERE / "r_host.R"), str(path)], env
    env.update(OCTAVE_HOME=args.r_home, DAG_ML_OCTAVE=args.octave, N4M_LIB_PATH=str(args.native_library),
               DAG_ML_OCTAVE_METHODS_PATH=str(args.methods_octave), DAG_ML_SOURCE=str(args.dag_source),
               PYTHONPATH=f"{args.dag_source}:{args.dag_python}")
    env.pop("LD_LIBRARY_PATH", None)
    return [sys.executable, str(HERE / "octave_host.py"), str(path), str(work)], env


def execute(document: dict, route: str, folder: Path, args) -> dict:
    """Run one case document in a fresh process of ``route``; return the parsed report or the refusal."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "case.json"
    path.write_text(json.dumps(document, allow_nan=False))
    (folder / "work").mkdir(exist_ok=True)
    argv, env = command(route, path, folder / "work", args)
    done = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=args.timeout, check=False)
    (folder / "stdout.json").write_text(done.stdout)
    (folder / "stderr.log").write_text(done.stderr)
    record = {"exit": done.returncode, "case_sha256": sha(path.read_bytes()), "argv": argv}
    if done.returncode != 0:
        lines = [line.strip() for line in done.stderr.strip().splitlines() if line.strip()]
        # The error lines, not the stack frames of the host language.
        errors = [line for line in lines if "error" in line.lower() and not line.startswith("at ")]
        return {**record, "status": "refused", "message": " | ".join((errors or lines)[-3:])[-1200:],
                "stderr_tail": done.stderr[-2000:]}
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    report = json.loads(lines[-1])
    return {**record, "status": "ran", "output": report["output"], "runtime": report.get("runtime"),
            "api": report.get("api")}


def compare(reference: dict, output: dict) -> dict:
    """Exact comparison at the archived binary32 precision; IDs, axis and unit in archived order."""
    if (output["name"] != reference["name"] or output["sample_ids"] != reference["sample_ids"]
            or output["axis_unit"] != reference["axis_unit"]
            or list(map(float, output["axis"])) != list(map(float, reference["axis"]))):
        raise ValueError("the result name, sample IDs, axis or unit differ from the archive")
    observed = np.asarray(output["values"], dtype=np.float64)
    expected = np.asarray(reference["values"], dtype=np.float64)
    if observed.shape != expected.shape or list(observed.shape) != reference["shape"]:
        raise ValueError(f"result shape {list(observed.shape)} differs from the archive {reference['shape']}")
    if not np.array_equal(expected.astype(np.float32).astype(np.float64), expected):
        raise ValueError("the archived values are not binary32")
    narrowed = observed.astype(np.float32).astype(np.float64)
    differences = int(np.count_nonzero(narrowed != expected))
    return {"passed": differences == 0, "binary32_differences": differences,
            "max_abs_binary64_minus_archived": float(np.max(np.abs(observed - expected))),
            "values": int(expected.size)}


def by_id(output: dict, order: list[str]) -> dict:
    """The route output in the archived evaluate order, mapped by sample ID."""
    rows = dict(zip(output["sample_ids"], output["values"], strict=True))
    if sorted(rows) != sorted(order):
        raise ValueError("the route result covers other sample IDs than the archived evaluate rows")
    return {**output, "sample_ids": order, "values": [rows[sid] for sid in order]}


def judge(reference: dict, variant: str, route: str, result: dict) -> dict:
    if variant in REFUSALS:
        expected = REFUSALS[variant][route]
        refused = result["status"] == "refused" and expected in result["stderr_tail"]
        return {"passed": refused, "expected_refusal": expected,
                **({} if refused else {"reason": "the route did not reach the owner refusal"})}
    if result["status"] != "ran":
        return {"passed": False, "reason": "the route process failed"}
    output = result["output"]
    if variant == "reversed":
        try:
            compare(reference, output)
            return {"passed": False, "reason": "a positional comparison of permuted rows was accepted"}
        except ValueError as error:
            positional = str(error)
        return {**compare(reference, by_id(output, reference["sample_ids"])),
                "positional_refused": positional, "compared": "by sample ID"}
    try:
        return compare(reference, output)
    except ValueError as error:
        return {"passed": False, "reason": str(error)}


def provenance(args) -> dict:
    """Static identities of the libraries, SDK sources and host binaries of this run."""
    mex = args.methods_octave / "+n4m" / "n4m_role_pipeline_mex.mex"
    extension = args.dag_python / "dag_ml" / "_dag_ml.abi3.so"
    dist = sorted(p.name for p in args.dag_python.glob("dag_ml-*.dist-info"))
    return {
        "methods": {**git_source(args.methods_repo), "library_revision": args.revision,
                    "native_library": str(args.native_library),
                    "native_library_sha256": file_sha(args.native_library),
                    "methods_wasm_sha256": file_sha(args.methods_index.with_name("n4m.wasm")),
                    "methods_js_index_sha256": file_sha(args.methods_index),
                    "octave_role_pipeline_mex_sha256": file_sha(mex)},
        "core": {**git_source(args.core_repo), "wasm_index": str(args.core_index)},
        # Results-only containers are written and read by this Core SDK build (container code only).
        "seal_core": {"index": str(args.seal_core),
                      "package_version": json.loads((args.seal_core.parent.parent / "package.json")
                                                    .read_bytes())["version"],
                      "native_wasm_sha256": file_sha(args.seal_core.parent.parent / "native"
                                                     / "nirs4all_core_wasm_native_bg.wasm")},
        "r_sdk": git_source(args.r_sdk_repo),
        "dag_octave": {**git_source(args.dag_source),
                       "adapter_sha256": file_sha(args.dag_source / "examples" / "adapters"
                                                  / "octave_methods_roles_adapter.m"),
                       "dag_python": str(args.dag_python), "dag_python_distribution": dist,
                       "dag_python_extension_sha256": file_sha(extension)},
        "dag_rust": git_source(args.dag_rust_source),
        "rust_hosts": {"dynamic": {"path": str(args.rust_dynamic), "sha256": file_sha(args.rust_dynamic)},
                       "linked": {"path": str(args.rust_linked), "sha256": file_sha(args.rust_linked)}},
    }


def route_identity(route: str, static: dict) -> dict:
    methods = {k: static["methods"][k] for k in ("library_revision", "native_library_sha256")}
    if route == "wasm":
        return {"library_revision": static["methods"]["library_revision"],
                "methods_wasm_sha256": static["methods"]["methods_wasm_sha256"],
                "core_revision": static["core"]["revision"]}
    if route.startswith("rust-"):
        kind = route.split("-")[1]
        return {**methods, "core_revision": static["core"]["revision"],
                "dag_rust_revision": static["dag_rust"]["revision"],
                "host_sha256": static["rust_hosts"][kind]["sha256"]}
    if route == "r":
        return {**methods, "r_sdk_revision": static["r_sdk"]["revision"]}
    return {**methods, "dag_octave_revision": static["dag_octave"]["revision"],
            "dag_octave_adapter_sha256": static["dag_octave"]["adapter_sha256"],
            "dag_python_extension_sha256": static["dag_octave"]["dag_python_extension_sha256"],
            "octave_role_pipeline_mex_sha256": static["methods"]["octave_role_pipeline_mex_sha256"]}


def sealed_recipe(route: str, case: dict, params: dict) -> dict:
    output = case["reference"]["name"]
    return {"language": ROUTES[route]["language"], "profile": PROFILE,
            "pipeline": [{"id": TESTED, "kind": "transform", "method": case["method"],
                          "operator": f"n4m:{case['method']}", "params": params,
                          "row_inputs": ["external_parameter"] if case["method"] == EPO else [],
                          "output": output},
                         {"id": "terminal", "kind": "model", "operator": TERMINAL["class"],
                          "params": TERMINAL["params"], "target": BOOKKEEPING}]}


def sealed_run(route: str, case: dict, params: dict, measured: dict, static: dict) -> dict:
    """One measured route run in the common qualification record (Methods wire)."""
    output = {k: measured["output"][k] for k in ("name", "sample_ids", "axis", "axis_unit", "values")}
    if "axis_provenance" in measured["output"]:
        output["axis_provenance"] = measured["output"]["axis_provenance"]
    output.update(input_partition="evaluate", dtype="float64",
                  shape=[len(output["values"]), len(output["values"][0])])
    host = measured["runtime"]
    runtime = {**route_identity(route, static), "execution_api": measured["api"], "host": host,
               "input_archive_sha256": case["container_sha256"], "dataset_sha256": case["dataset_sha256"]}
    if route == "wasm":
        runtime["methodsWasmSha256"] = host["methods_wasm_sha256"]
    elif route.startswith("rust-"):
        runtime.update(core_version=host["core_version"], methods_binding_linkage=host["methods_binding_linkage"])
    elif route == "r":
        runtime.update(sdk_version=host["nirs4all"], sdk_git_commit=runtime["r_sdk_revision"])
    else:
        runtime.update(dag_version=host["dag_ml"], dag_git_commit=runtime["dag_octave_revision"])
    return {
        "id": ROUTES[route]["run_id"], "role": "binding", "mode": "in-n4a",
        "recipe": sealed_recipe(route, case, params),
        "runtime": {**runtime,
                    "scope": "fit on the fit partition, then transform of the evaluate partition",
                    "target": f"{BOOKKEEPING}: the Ridge target is each fit sample's archived index; "
                              "no prediction is compared",
                    "source_candidate": {k: case["source_runtime"].get(k) for k in
                                         ("library_revision", "native_library_sha256", "abi_version",
                                          "methods_version", "sdk_version")}},
        "outputs": [output],
    }


def stage_binding(method: str, run_id: str, source: dict, record: dict, verdict: dict) -> tuple[str, dict]:
    """Check the typed-row recipe, actual runtime and held-out result of a sealed SDK binding."""
    run, recipe = record["run"], record["recipe"]
    route, = (name for name, spec in ROUTES.items() if spec["run_id"] == run_id)
    runtime, baseline = run["runtime"], source["run"]["runtime"]
    step, = (step for step in source["recipe"]["pipeline"] if step.get("id") == "domain-transform")
    expected, = source["result"]["outputs"]
    actual, = record["result"]["outputs"]
    if (method not in {EPO, ENCODING} or step["method"] != method or run["role"] != "binding"
            or runtime["library_revision"] != baseline["library_revision"]
            or not runtime.get("execution_api") or not verdict.get("right_rounded_to_binary32")
            or recipe != sealed_recipe(route, {"method": method, "reference": expected},
                                       role_params(method, step["operator"], step["params"]))):
        raise ValueError(f"{method}/{run['scenario']}: invalid SDK row-input receipt")
    host = runtime["host"]
    if route == "wasm":
        if (runtime["methodsWasmSha256"] != host["methods_wasm_sha256"]
                or host["methods_revision"] != runtime["library_revision"]):
            raise ValueError(f"{method}: the row-input receipt identifies a different WASM Methods build")
    elif runtime["native_library_sha256"] != baseline["native_library_sha256"]:
        raise ValueError(f"{method}: the row-input receipt identifies a different native Methods build")
    if route.startswith("rust-"):
        linkage = route.removeprefix("rust-")
        if (runtime["methods_binding_linkage"] != linkage or host["methods_binding_linkage"] != linkage
                or host["runtime_attestation"]["library_sha256"] != runtime["native_library_sha256"]):
            raise ValueError(f"{method}: invalid Rust linkage in row-input receipt")
    checked = compare(expected, actual)
    if checked["passed"] != (verdict["status"] == "pass"):
        raise ValueError(f"{method}/{run['scenario']}: wrong SDK row-input comparison")
    identity, label, language = ROUTES[route]["binding"]
    return identity, {"name": label, "language": language, "symbol": runtime["execution_api"],
                      "version": baseline["methods_version"], "browserReplay": False,
                      "note": ("Compared at archived binary32 precision. Unrounded maximum absolute difference "
                               f"{checked['max_abs_binary64_minus_archived']:.3g}.")}


def seal(args, out: Path, cases: dict, runs: dict, comparisons: dict) -> list[dict]:
    """Seal each method's measured runs with Core and reopen every archive."""
    reopened = []
    grouped = defaultdict(list)
    for (method, name), routes in sorted(runs.items()):
        grouped[method].append({"id": name, "inputs": cases[method, name]["dataset"],
                                "runs": list(routes.values()), "comparisons": comparisons[method, name]})
    for method, sealed_cases in grouped.items():
        directory = out / "evidence" / method
        directory.parent.mkdir(exist_ok=True)
        collect({"method_id": method, "cases": sealed_cases}, TESTED, directory, args.seal_core, args.node)
        index = json.loads((directory / "comparison-index.json").read_bytes())
        for sealed_case, indexed in zip(sealed_cases, index["cases"], strict=True):
            paths = [directory / run["archive"] for run in indexed["runs"]]
            records = read_archives(paths, args.seal_core, args.node)
            for run, record, path in zip(sealed_case["runs"], records, paths, strict=True):
                if (record["result"]["outputs"] != run["outputs"] or record["recipe"] != run["recipe"]
                        or record["run"]["runtime"] != run["runtime"]
                        or record["dataset"] != sealed_case["inputs"]):
                    raise ValueError(f"{path}: the sealed archive differs from the measured run")
                reopened.append({"method": method, "case": sealed_case["id"], "run_id": run["id"],
                                 "archive": str(path.relative_to(out)), "archive_sha256": record["sha256"],
                                 "dataset_sha256": record["datasetSha256"]})
    return reopened


def measure(args) -> int:
    cases = {(method, name): read_case(args.archives, method, name) for method, name in SCOPES}
    static = provenance(args)
    jobs = []
    for key, case in cases.items():
        params = role_params(case["method"], case["operator"], case["params"])
        for variant, methods in VARIANTS.items():
            if case["method"] in methods:
                jobs.extend((key, params, variant, route) for route in ROUTES)
    args.out.mkdir(parents=True)

    def run(job):
        key, params, variant, route = job
        case = cases[key]
        document = case_document(*key, case["dataset"], params, case["reference"]["name"], variant)
        folder = args.out / "runs" / key[0] / key[1] / variant / route
        return job, execute(document, route, folder, args)

    with ThreadPoolExecutor(args.jobs) as pool:
        executed = list(pool.map(run, jobs))
    records, runs, comparisons = [], defaultdict(dict), defaultdict(list)
    for (key, params, variant, route), result in executed:
        record = {"method": key[0], "case": key[1], "variant": variant, "route": route, **result}
        record["comparison"] = judge(cases[key]["reference"], variant, route, result)
        record["status"] = "matched" if record["comparison"]["passed"] else "differs"
        if variant == "archived" and result["status"] == "ran":
            run = runs[key][route] = sealed_run(route, cases[key], params, result, static)
            operands = {"python-binding": {"outputs": [cases[key]["reference"]]}, run["id"]: run}
            comparison = edge(operands, "python-binding", run["id"], "pipeline_binding_vs_portable",
                              {"atol": 0.0, "rtol": 0.0}, binary32_right=True)
            comparisons[key].append({**comparison, "left_archive_sha256": cases[key]["container_sha256"]})
        records.append(record)
    reopened = seal(args, args.out, cases, runs, comparisons)
    results = {
        "profile": PROFILE, "provenance": static,
        "sources": [{k: c[k] for k in ("method", "case", "archive", "container_sha256", "dataset_sha256",
                                       "operator", "params")}
                    | {"reference_sha256": sha(json.dumps(c["reference"], sort_keys=True).encode()),
                       "source_runtime": c["source_runtime"],
                       "role_params": role_params(c["method"], c["operator"], c["params"])}
                    for c in cases.values()],
        "records": records, "sealed": reopened,
    }
    raw = json.dumps(results, indent=1, allow_nan=False).encode()
    (args.out / "results.json").write_bytes(raw)
    (args.out / "results.sha256").write_text(f"{sha(raw)}  results.json\n")
    summarize(records)
    print(f"sealed: {len(reopened)} results-only Core archives reopened")
    return 0 if all(r["status"] == "matched" for r in records) else 1


def summarize(records: list[dict]) -> None:
    table: dict[tuple[str, str], dict[str, int]] = {}
    for record in records:
        key = (record["variant"], record["route"])
        table.setdefault(key, {}).setdefault(record["status"], 0)
        table[key][record["status"]] += 1
    for (variant, route), counts in sorted(table.items()):
        print(f"{variant:12s} {route:13s} {counts}")
    for record in records:
        if record["status"] != "matched":
            print(f"  {record['status']}: {record['method']}/{record['case']} {record['variant']} "
                  f"{record['route']}: {record.get('message') or record.get('comparison')}")


def cold(args) -> int:
    """Fresh process: reopen every sealed archive, refit its case from the sealed bytes, require its result."""
    out = args.cold
    raw = (out / "results.json").read_bytes()
    if sha(raw) != (out / "results.sha256").read_text().split()[0]:
        raise ValueError("results.json differs from its seal")
    results = json.loads(raw)
    routes = {spec["run_id"]: route for route, spec in ROUTES.items()}
    by_method = defaultdict(list)
    for sealed in results["sealed"]:
        by_method[sealed["method"]].append(sealed)
    jobs = []
    for method, entries in by_method.items():
        records = read_archives([out / e["archive"] for e in entries], args.seal_core, args.node)
        for entry, record in zip(entries, records, strict=True):
            if record["sha256"] != entry["archive_sha256"]:
                raise ValueError(f"{entry['archive']}: archive digest differs from the sealed record")
            jobs.append((entry, record))

    def refit(job):
        entry, record = job
        step = record["recipe"]["pipeline"][0]
        (sealed_output,) = record["result"]["outputs"]
        document = case_document(entry["method"], entry["case"], record["dataset"], step["params"],
                                 sealed_output["name"], "archived")
        folder = out / "cold" / entry["method"] / entry["case"] / entry["run_id"]
        return job, execute(document, routes[entry["run_id"]], folder, args)

    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(refit, jobs))
    failures, rows, outputs = [], [], {}
    for (entry, record), result in done:
        (sealed_output,) = record["result"]["outputs"]
        keys = ("name", "sample_ids", "axis", "axis_unit", "values")
        same = result["status"] == "ran" and all(result["output"][k] == sealed_output[k] for k in keys)
        rows.append({**entry, "refit_exit": result["exit"], "equals_sealed": same})
        if not same:
            failures.append(f"{entry['archive']}: cold refit differs from the sealed result")
        outputs[entry["method"], entry["case"], entry["run_id"]] = result.get("output")
    pairs = 0
    for (method, case, run_id), output in outputs.items():
        if run_id == "core-rust-dynamic-sdk":
            pairs += 1
            linked = outputs.get((method, case, "core-rust-linked-sdk"))
            if linked is None or any(linked[k] != output[k] for k in ("sample_ids", "values")):
                failures.append(f"{method}/{case}: linked and dynamic Rust differ")
    report = {"results_sha256": sha(raw), "refits": rows, "linked_dynamic_pairs": pairs, "failures": failures}
    report_raw = json.dumps(report, indent=1).encode()
    (out / "cold.json").write_bytes(report_raw)
    (out / "cold.sha256").write_text(f"{sha(report_raw)}  cold.json\n")
    print(f"cold replay: {len(rows)} sealed archives reopened and refitted, {pairs} linked/dynamic pairs, "
          f"{len(failures)} failures")
    for failure in failures:
        print("  " + failure)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archives", type=Path, help="transform-variants preview root")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cold", type=Path, help="reopen and refit the sealed archives of a run")
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--core-index", type=Path, required=True)
    parser.add_argument("--methods-index", type=Path, required=True)
    parser.add_argument("--seal-core", type=Path, required=True,
                        help="Core SDK index.js with the native container module, used to seal and reopen")
    parser.add_argument("--rust-dynamic", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path, required=True)
    parser.add_argument("--r-home", required=True, help="conda prefix holding R and Octave")
    parser.add_argument("--r-libs", required=True)
    parser.add_argument("--octave", required=True)
    parser.add_argument("--methods-octave", type=Path, required=True)
    parser.add_argument("--dag-source", type=Path, required=True)
    parser.add_argument("--dag-python", type=Path, required=True)
    parser.add_argument("--dag-rust-source", type=Path, required=True)
    parser.add_argument("--methods-repo", type=Path, required=True)
    parser.add_argument("--core-repo", type=Path, required=True)
    parser.add_argument("--r-sdk-repo", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.cold:
        return cold(args)
    if not args.archives or not args.out:
        parser.error("--archives and --out are required to measure")
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
