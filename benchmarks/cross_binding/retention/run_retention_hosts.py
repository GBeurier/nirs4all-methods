# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived calibration retention, refitted through the SDK pipeline of every host and sealed with Core.

Each case of ``cases.json`` names a ``python-binding`` archive of the profile
``python-sdk-calibration-exclusion-v1`` (old candidate e1168a37, ABI 2.26): one
sample filter fitted on the fit partition, whose result is the
``calibration-keep-mask``. The runner

1. verifies the archive container and member digests against its receipt;
2. writes one case JSON: the archived fit and evaluate partitions and the recipe
   as n4m role tokens. Single-role parameters are the archived ones (``null``
   means "not set", the role default); the composite parameters
   ``{mode, leverage{...}, quality{...}}`` become the ``filters.composite`` role
   parameters ``mode``, ``with_<kernel>`` and ``<kernel>_<key>``;
3. fits the same fit-only retention recipe (the filter alone: no estimator) in
   a fresh process of each route:

   - ``wasm``: Core WASM ``N4mRolePipeline.fitSpectra`` + ``calibrationRetention``;
   - ``rust-dynamic`` / ``rust-linked``: Core Rust ``N4mRolePipeline::fit_spectra``
     + ``calibration_retention`` (``--retention`` of the Rust qualification host);
   - ``r``: R SDK ``nirs4all_fit_role_recipe`` + ``nirs4all_calibration_retention``;
   - ``octave``: packaged DAG-ML REFIT of the retention recipe in the Octave Methods
     controller, typed data port ``calibration_keep_mask``;

4. compares each result with the archive by sample ID. The archive is an old
   candidate (ABI 2.26): the comparison is an old-candidate measured comparison,
   not a same-candidate identity;
5. seals every measured route run as a results-only Core archive (the common
   ``collect`` writer and Methods qualification wire, through a Core SDK build that has
   the native container module) with the exact new library
   and SDK provenance, then reopens each archive with Core.

Negative and control runs (fresh processes too, never sealed):

- ``reversed``: fit rows in reversed physical order; the result must match by
  sample ID and a positional comparison must be refused (identity drift);
- ``heldout``: the evaluate rows added to the fit; the comparator must refuse it;
- ``with-model``: control only, the same filter in front of a Ridge in the Octave
  controller, for cases whose kept rows are finite; the mask must equal the
  fit-only mask.

``--cold OUT`` (a fresh process): re-reads every sealed archive with Core, rebuilds
the case from the sealed dataset and recipe, refits it in a fresh process of its
route and requires the sealed result exactly; linked and dynamic Rust must agree.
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

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_retention,
    read_archives,
)

SOURCE_PROFILE = "python-sdk-calibration-exclusion-v1"
PROFILE = "sdk-calibration-retention-v1"
RESULT = "calibration-keep-mask"
TESTED = "test"
HERE = Path(__file__).resolve().parent
ROUTES = {
    "wasm": {"run_id": "core-wasm-sdk", "language": "JavaScript"},
    "rust-dynamic": {"run_id": "core-rust-dynamic-sdk", "language": "Rust"},
    "rust-linked": {"run_id": "core-rust-linked-sdk", "language": "Rust"},
    "r": {"run_id": "r-sdk", "language": "R"},
    "octave": {"run_id": "octave-dag-sdk", "language": "Octave"},
}
VARIANTS = {"archived": tuple(ROUTES), "reversed": tuple(ROUTES),
            "heldout": ("wasm", "rust-dynamic"), "with-model": ("octave",)}
TERMINAL = {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.125}}
OLD_CANDIDATE = "old-candidate-measured-comparison"
MATCHED_CANDIDATE = "matched-sdk-comparison"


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


def read_case(entry: dict) -> dict:
    archive = Path(entry["archive"])
    receipt = json.loads(archive.with_name(archive.stem + ".receipt.json").read_bytes())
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
    if recipe["profile"] != SOURCE_PROFILE:
        raise ValueError(f"{archive}: not a {SOURCE_PROFILE} recipe")
    (step,) = [s for s in recipe["pipeline"] if s.get("kind") == "exclude"]
    if step["method"] != entry["method"]:
        raise ValueError(f"{archive}: the recipe method differs from the case")
    (reference,) = [o for o in members["result.json"]["outputs"] if o["name"] == RESULT]
    if reference["input_partition"] != "fit" or reference["sample_ids"] != dataset["fit"]["sample_ids"]:
        raise ValueError(f"{archive}: the archived keep mask does not cover the fit partition")
    return {"method": entry["method"], "case": entry["case"], "archive": str(archive),
            "container_sha256": receipt["container_sha256"], "dataset_sha256": digests["dataset.json"],
            "params": step["params"], "dataset": dataset, "reference": reference,
            "source_runtime": run["runtime"]}


def role_params(method: str, params: dict) -> dict:
    """Archived SDK parameters as the parameters of the Methods role ``method``."""
    if method != "filters.composite":
        return {k: v for k, v in params.items() if v is not None}
    out = {"mode": params["mode"]}
    for kernel in ("leverage", "quality"):
        out[f"with_{kernel}"] = kernel in params
        for key, value in params.get(kernel, {}).items():
            if value is not None:
                out[f"{kernel}_{key}"] = value
    return out


def kept_rows_finite(case: dict) -> bool:
    fit, reference = case["dataset"]["fit"], case["reference"]
    return all(v is not None for row, keep in zip(fit["x"], reference["values"], strict=True) if keep
               for v in row)


def case_document(method: str, name: str, dataset: dict, params: dict, variant: str) -> dict:
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    steps = [{"class": f"n4m:{method}", "params": params}]
    if variant == "reversed":
        fit = {key: list(reversed(fit[key])) for key in ("sample_ids", "x", "y")}
    elif variant == "heldout":
        fit = {key: fit[key] + evaluate[key] for key in ("sample_ids", "x", "y")}
    elif variant == "with-model":
        steps.append(TERMINAL)
    return {"method": method, "case": name, "variant": variant, "steps": steps,
            "fit": fit, "evaluate": evaluate}


def command(route: str, path: Path, work: Path, args) -> tuple[list[str], dict]:
    env = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "N4M_LIBRARY_PATH"}}
    if route == "wasm":
        return [args.node, str(HERE / "wasm_host.mjs"), str(path), str(args.core_index),
                str(args.methods_index)], env
    if route.startswith("rust-"):
        host = args.rust_dynamic if route == "rust-dynamic" else args.rust_linked
        env.pop("LD_LIBRARY_PATH", None)
        return [str(host), "--retention", str(path), str(args.native_library), args.revision], env
    if route == "r":
        env.update(R_LIBS=args.r_libs, N4M_LIB_PATH=str(args.native_library),
                   LD_LIBRARY_PATH=f"{args.r_home}/lib", PATH=f"{args.r_home}/bin:{env['PATH']}")
        return [f"{args.r_home}/bin/Rscript", str(HERE / "r_host.R"), str(path)], env
    env.update(OCTAVE_HOME=args.r_home, DAG_ML_OCTAVE=args.octave, N4M_LIB_PATH=str(args.native_library),
               DAG_ML_OCTAVE_METHODS_PATH=str(args.methods_octave), DAG_ML_SOURCE=str(args.dag_source),
               PYTHONPATH=f"{args.dag_source}:{args.dag_python}")
    env.pop("LD_LIBRARY_PATH", None)
    return [sys.executable, str(HERE / "octave_host.py"), str(path), str(work)], env


def execute(document: dict, route: str, folder: Path, args) -> dict:
    """Fit one case document in a fresh process of ``route``; return the parsed report or the refusal."""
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
        lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
        return {**record, "status": "refused", "message": " | ".join(lines[-3:])[-900:]}
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    report = json.loads(lines[-1])
    return {**record, "status": "ran", "output": report["output"], "runtime": report.get("runtime"),
            "api": report.get("api")}


def by_id(output: dict, order: list[str]) -> dict:
    """The route output in the archived fit order, mapped by sample ID."""
    flags = dict(zip(output["sample_ids"], output["values"], strict=True))
    if sorted(flags) != sorted(order):
        raise ValueError("the route keep mask covers other sample IDs than the archived fit")
    values = [flags[sid] for sid in order]
    return {"sample_ids": order, "values": values,
            "retained_ids": [s for s, k in zip(order, values, strict=True) if k]}


def judge(reference: dict, variant: str, output: dict, fit_only: dict | None) -> dict:
    order = reference["sample_ids"]
    if output["retained_ids"] != [s for s, k in zip(output["sample_ids"], output["values"], strict=True) if k]:
        return {"passed": False, "reason": "retained_ids differ from the mask"}
    if variant == "heldout":
        try:
            compare_retention(reference, output)
        except ValueError as error:
            leaked = sorted(set(output["sample_ids"]) - set(order))
            return {"passed": True, "refused": str(error), "heldout_ids_in_result": len(leaked)}
        return {"passed": False, "reason": "the comparator accepted held-out rows"}
    if variant == "reversed":
        try:
            compare_retention(reference, output)
            return {"passed": False, "reason": "a positional comparison of permuted rows was accepted"}
        except ValueError as error:
            positional = str(error)
        comparison = compare_retention(reference, by_id(output, order))
        return {**comparison, "positional_refused": positional, "compared": "by sample ID"}
    if output["sample_ids"] != order:
        return {"passed": False, "reason": "the fit order differs from the archive"}
    comparison = compare_retention(reference, output)
    if variant == "with-model":
        same = fit_only is not None and fit_only["values"] == output["values"]
        return {**comparison, "equals_fit_only": same, "passed": comparison["passed"] and same}
    return {**comparison, "retained_ids_equal": output["retained_ids"] == reference["retained_ids"]}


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
        "core": {**git_source(args.core_repo), "wasm_index": str(args.core_index),
                 "native_wasm": "absent (optional wasm-pack build not present in this source)"},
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
                "methodsWasmSha256": static["methods"]["methods_wasm_sha256"],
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


def comparison_basis(source: dict, methods: dict) -> str:
    keys = ("library_revision", "native_library_sha256")
    matches = all(methods[key] and source.get(key) == methods[key] for key in keys)
    return MATCHED_CANDIDATE if matches else OLD_CANDIDATE


def sealed_run(route: str, case: dict, params: dict, measured: dict, static: dict) -> dict:
    """One measured route run in the common qualification record (Methods wire)."""
    identity, reported = route_identity(route, static), measured["runtime"]
    if route == "wasm" and reported["methods_wasm_sha256"] != identity["methodsWasmSha256"]:
        raise ValueError(f"{case['method']}/{case['case']}: WASM reported a different Methods binary")
    if route.startswith("rust-"):
        linkage = route.removeprefix("rust-")
        if (reported["methods_binding_linkage"] != linkage
                or reported["native_library_sha256"] != identity["native_library_sha256"]):
            raise ValueError(f"{case['method']}/{case['case']}: Rust reported a different Methods runtime")
        identity["methods_binding_linkage"] = linkage
    return {
        "id": ROUTES[route]["run_id"], "role": "binding", "mode": "in-n4a",
        "recipe": {"language": ROUTES[route]["language"], "profile": PROFILE,
                   "pipeline": [{"id": TESTED, "kind": "exclude", "method": case["method"],
                                 "operator": f"n4m:{case['method']}", "params": params}]},
        "runtime": {**identity, "execution_api": measured["api"], "host": reported,
                    "scope": "fit-only retention recipe; calibration keep mask of the fit partition",
                    "source_archive_sha256": case["container_sha256"],
                    "source_dataset_sha256": case["dataset_sha256"],
                    "source_candidate": {k: case["source_runtime"].get(k) for k in
                                         ("library_revision", "native_library_sha256", "abi_version",
                                          "methods_version", "sdk_version")}},
        "outputs": [{"name": RESULT, "input_partition": "fit", **measured["output"]}],
    }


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
    entries = json.loads(args.cases.read_bytes())
    cases = {(e["method"], e["case"]): read_case(e) for e in entries}
    static = provenance(args)
    jobs = []
    for key, case in cases.items():
        params = role_params(case["method"], case["params"])
        for variant, routes in VARIANTS.items():
            if variant == "with-model" and not kept_rows_finite(case):
                continue
            jobs.extend((key, params, variant, route) for route in routes)
    args.out.mkdir(parents=True)

    def run(job):
        key, params, variant, route = job
        document = case_document(*key, cases[key]["dataset"], params, variant)
        folder = args.out / "runs" / key[0] / key[1] / variant / route
        return job, execute(document, route, folder, args)

    with ThreadPoolExecutor(args.jobs) as pool:
        executed = list(pool.map(run, jobs))
    fit_only = {(key, route): result.get("output") for (key, _, variant, route), result in executed
                if variant == "archived"}
    records, runs, comparisons = [], defaultdict(dict), defaultdict(list)
    for (key, params, variant, route), result in executed:
        record = {"method": key[0], "case": key[1], "variant": variant, "route": route, **result}
        if result["status"] == "ran":
            record["comparison"] = judge(cases[key]["reference"], variant, result["output"],
                                         fit_only.get((key, "octave")))
            record["status"] = "matched" if record["comparison"]["passed"] else "differs"
            if variant == "archived":
                runs[key][route] = sealed_run(route, cases[key], params, result, static)
                comparisons[key].append({
                    "left": "python-binding", "right": ROUTES[route]["run_id"],
                    "basis": comparison_basis(cases[key]["source_runtime"], static["methods"]),
                    "left_archive_sha256": cases[key]["container_sha256"],
                    "left_library_revision": cases[key]["source_runtime"].get("library_revision"),
                    "status": "pass" if record["comparison"]["passed"] else "fail",
                    "membership_differences": record["comparison"].get("membership_differences")})
        records.append(record)
    reopened = seal(args, args.out, cases, runs, comparisons)
    results = {
        "profile": PROFILE, "source_profile": SOURCE_PROFILE,
        "cases_sha256": sha(args.cases.read_bytes()), "provenance": static,
        "sources": [{k: c[k] for k in ("method", "case", "archive", "container_sha256", "dataset_sha256")}
                    | {"reference": c["reference"], "source_runtime": c["source_runtime"],
                       "role_params": role_params(c["method"], c["params"])} for c in cases.values()],
        "records": records, "sealed": reopened,
    }
    raw = json.dumps(results, indent=1, allow_nan=False).encode()
    (args.out / "results.json").write_bytes(raw)
    (args.out / "results.sha256").write_text(f"{sha(raw)}  results.json\n")
    summarize(records)
    print(f"sealed: {len(reopened)} results-only Core archives reopened")
    # Expected refusals (held-out rows, positional permutations) are judged inside a run that ran;
    # a route process that failed is never a pass.
    return 0 if all(r["status"] == "matched" for r in records) else 1


def summarize(records: list[dict]) -> None:
    table: dict[tuple[str, str], dict[str, int]] = {}
    for record in records:
        key = (record["variant"], record["route"])
        table.setdefault(key, {}).setdefault(record["status"], 0)
        table[key][record["status"]] += 1
    for (variant, route), counts in sorted(table.items()):
        print(f"{variant:11s} {route:13s} {counts}")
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
    sources = {(s["method"], s["case"]): s for s in results["sources"]}
    by_method = defaultdict(list)
    for sealed in results["sealed"]:
        by_method[sealed["method"]].append(sealed)
    jobs = []
    for method, entries in by_method.items():
        records = read_archives([out / e["archive"] for e in entries], args.seal_core, args.node)
        for entry, record in zip(entries, records, strict=True):
            if record["sha256"] != entry["archive_sha256"]:
                raise ValueError(f"{entry['archive']}: archive digest differs from the sealed record")
            (step,) = record["recipe"]["pipeline"]
            jobs.append((entry, record, step))

    def refit(job):
        entry, record, step = job
        document = case_document(entry["method"], entry["case"], record["dataset"], step["params"], "archived")
        folder = out / "cold" / entry["method"] / entry["case"] / entry["run_id"]
        return job, execute(document, routes[entry["run_id"]], folder, args)

    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(refit, jobs))
    failures, rows, outputs = [], [], {}
    for (entry, record, _), result in done:
        (sealed_output,) = record["result"]["outputs"]
        keys = ("name", "input_partition", "sample_ids", "values", "retained_ids")
        expected = {k: sealed_output[k] for k in keys}
        same = result["status"] == "ran" and {k: result["output"][k] for k in keys} == expected
        source = sources[entry["method"], entry["case"]]
        basis = comparison_basis(source["source_runtime"], results["provenance"]["methods"])
        comparison = compare_retention(source["reference"], result["output"]) if same else None
        rows.append({**entry, "refit_exit": result["exit"], "equals_sealed": same,
                     basis: comparison})
        if not same:
            failures.append(f"{entry['archive']}: cold refit differs from the sealed result")
        outputs[entry["method"], entry["case"], entry["run_id"]] = result.get("output")
    pairs = 0
    for (method, case, run_id), output in outputs.items():
        if run_id == "core-rust-dynamic-sdk":
            pairs += 1
            if outputs.get((method, case, "core-rust-linked-sdk")) != output:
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
    parser.add_argument("--cases", type=Path)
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
    return cold(args) if args.cold else measure(args)


if __name__ == "__main__":
    sys.exit(main())
