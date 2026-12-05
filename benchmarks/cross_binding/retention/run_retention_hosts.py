# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived Python SDK calibration retention, replayed through the SDK pipelines of every host.

Each case of ``cases.json`` names a ``python-binding`` archive of the profile
``python-sdk-calibration-exclusion-v1``: one sample filter fitted on the fit
partition, whose retained calibration IDs are the result
``calibration-keep-mask``. The runner

1. verifies the archive container and member digests against its receipt;
2. writes one case JSON: the archived fit and evaluate partitions and the
   recipe as n4m role tokens. Single-role parameters are the archived ones
   (``null`` means "not set", the role default); the composite parameters
   ``{mode, leverage{...}, quality{...}}`` become the ``filters.composite``
   role parameters ``mode``, ``with_leverage``, ``leverage_<key>``,
   ``with_quality``, ``quality_<key>``;
3. runs each route in a fresh process, as an actual SDK pipeline fit:

   - ``wasm``: Core WASM ``N4mRolePipeline.fitSpectra`` + ``calibrationRetention``;
   - ``rust-dynamic`` / ``rust-linked``: Core Rust ``N4mRolePipeline::fit_spectra``
     + ``calibration_retention`` (``--retention`` of the Rust qualification host);
   - ``r``: R SDK ``nirs4all_fit_role_recipe`` + ``nirs4all_calibration_retention``;
   - ``octave``: DAG-ML REFIT of ``[filter, terminal Ridge]`` in the Octave Methods
     controller, typed data port ``calibration_keep_mask``;

4. compares each result with the archive by sample ID (``compare_retention``).

Negative and control runs (fresh processes too):

- ``reversed``: the fit rows in reversed physical order. The result must match
  the archive once mapped by ID, and a positional comparison must be refused
  (fit -> calibration identity drift);
- ``heldout``: the evaluate rows added to the fit. The comparator must refuse the
  result (held-out rows are not calibration candidates);
- ``with-model``: the same filter in front of a Ridge (WASM only); the mask must
  equal the filter-only mask.

``--verify RESULTS`` re-reads the sealed results in a fresh process and
recompares them with the archives (cold step), and checks that the linked and
dynamic Rust routes produced identical results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import compare_retention

PROFILE = "python-sdk-calibration-exclusion-v1"
RESULT = "calibration-keep-mask"
HERE = Path(__file__).resolve().parent
ROUTES = ("wasm", "rust-dynamic", "rust-linked", "r", "octave")
# Variants run per route; the held-out negative and the model control need one route each.
VARIANTS = {"archived": ROUTES, "reversed": ("wasm", "rust-dynamic", "rust-linked", "r"),
            "heldout": ("wasm", "rust-dynamic"), "with-model": ("wasm",)}
TERMINAL = {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.125}}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_case(entry: dict) -> dict:
    archive = Path(entry["archive"])
    receipt = json.loads(archive.with_name(archive.stem + ".receipt.json").read_bytes())
    container = archive.read_bytes()
    if sha(container) != receipt["container_sha256"]:
        raise ValueError(f"{archive}: container digest differs from its receipt")
    members = {}
    with zipfile.ZipFile(archive) as package:
        for member in receipt["members"]:
            data = package.read(member["path"])
            if sha(data) != member["sha256"] or len(data) != member["byte_length"]:
                raise ValueError(f"{archive}: member {member['path']} differs from its receipt")
            members[member["path"]] = json.loads(data)
    recipe, dataset, run = members["recipe.json"], members["dataset.json"], members["run.json"]
    if recipe["profile"] != PROFILE:
        raise ValueError(f"{archive}: not a {PROFILE} recipe")
    (step,) = [s for s in recipe["pipeline"] if s.get("kind") == "exclude"]
    if step["method"] != entry["method"]:
        raise ValueError(f"{archive}: the recipe method differs from the case")
    (reference,) = [o for o in members["result.json"]["outputs"] if o["name"] == RESULT]
    if reference["input_partition"] != "fit" or reference["sample_ids"] != dataset["fit"]["sample_ids"]:
        raise ValueError(f"{archive}: the archived keep mask does not cover the fit partition")
    return {"method": entry["method"], "case": entry["case"], "archive": str(archive),
            "container_sha256": receipt["container_sha256"], "params": step["params"],
            "dataset": dataset, "reference": reference, "source_runtime": run["runtime"]}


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


def case_document(case: dict, variant: str) -> dict:
    fit, evaluate = case["dataset"]["fit"], case["dataset"]["evaluate"]
    steps = [{"class": f"n4m:{case['method']}", "params": role_params(case["method"], case["params"])}]
    if variant == "reversed":
        fit = {key: list(reversed(fit[key])) for key in ("sample_ids", "x", "y")}
    elif variant == "heldout":
        fit = {key: fit[key] + evaluate[key] for key in ("sample_ids", "x", "y")}
    elif variant == "with-model":
        steps.append(TERMINAL)
    return {"method": case["method"], "case": case["case"], "variant": variant,
            "source_container_sha256": case["container_sha256"], "steps": steps,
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


def by_id(output: dict, order: list[str]) -> dict:
    """The route output in the archived fit order, mapped by sample ID."""
    flags = dict(zip(output["sample_ids"], output["values"], strict=True))
    if sorted(flags) != sorted(order):
        raise ValueError("the route keep mask covers other sample IDs than the archived fit")
    values = [flags[sid] for sid in order]
    return {"sample_ids": order, "values": values,
            "retained_ids": [s for s, k in zip(order, values, strict=True) if k]}


def judge(case: dict, variant: str, output: dict, control: dict | None) -> dict:
    reference = case["reference"]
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
        same = control is not None and control["values"] == output["values"]
        return {**comparison, "equals_filter_only": same, "passed": comparison["passed"] and same}
    return {**comparison, "retained_ids_equal": output["retained_ids"] == reference["retained_ids"]}


def run_one(job, args, out: Path) -> dict:
    case, variant, route = job
    folder = out / "runs" / case["method"] / case["case"] / variant / route
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "case.json"
    path.write_text(json.dumps(case_document(case, variant), allow_nan=False))
    argv, env = command(route, path, folder / "work", args)
    (folder / "work").mkdir(exist_ok=True)
    done = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=args.timeout, check=False)
    (folder / "stdout.json").write_text(done.stdout)
    (folder / "stderr.log").write_text(done.stderr)
    record = {"method": case["method"], "case": case["case"], "variant": variant, "route": route,
              "exit": done.returncode, "case_sha256": sha(path.read_bytes()), "argv": argv}
    if done.returncode != 0:
        lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
        return {**record, "status": "refused", "message": " | ".join(lines[-3:])[-900:]}
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    report = json.loads(lines[-1])
    record.update(output=report["output"], runtime=report.get("runtime"), api=report.get("api"))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path, help="re-read sealed results and recompare (cold step)")
    parser.add_argument("--routes", nargs="*", default=list(ROUTES))
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--node", default="node")
    parser.add_argument("--core-index", type=Path)
    parser.add_argument("--methods-index", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--r-home", help="conda prefix holding R and Octave")
    parser.add_argument("--r-libs")
    parser.add_argument("--octave")
    parser.add_argument("--methods-octave", type=Path)
    parser.add_argument("--dag-source", type=Path)
    parser.add_argument("--dag-python", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify)

    entries = json.loads(args.cases.read_bytes())
    cases = [read_case(entry) for entry in entries]
    jobs = [(case, variant, route) for case in cases for variant, routes in VARIANTS.items()
            for route in routes if route in args.routes]
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(lambda job: run_one(job, args, args.out), jobs))
    by_case = {(c["method"], c["case"]): c for c in cases}
    controls = {(r["method"], r["case"], r["route"]): r.get("output") for r in records
                if r["variant"] == "archived"}
    for record in records:
        if record["exit"] == 0:
            control = controls.get((record["method"], record["case"], record["route"]))
            record["comparison"] = judge(by_case[(record["method"], record["case"])], record["variant"],
                                         record["output"], control)
            record["status"] = "matched" if record["comparison"]["passed"] else "differs"
    results = {
        "profile": "archived-python-sdk-calibration-retention-hosts-v1",
        "cases_sha256": sha(args.cases.read_bytes()),
        "native_library": str(args.native_library),
        "native_library_sha256": sha(args.native_library.read_bytes()),
        "methods_revision": args.revision,
        "sources": [{k: c[k] for k in ("method", "case", "archive", "container_sha256")}
                    | {"reference": c["reference"], "source_runtime": c["source_runtime"]} for c in cases],
        "records": records,
    }
    raw = json.dumps(results, indent=1, allow_nan=False).encode()
    (args.out / "results.json").write_bytes(raw)
    (args.out / "results.sha256").write_text(f"{sha(raw)}  results.json\n")
    summarize(records)
    return 0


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


def verify(path: Path) -> int:
    """Cold step: the sealed results, re-read in a fresh process, against the archives."""
    raw = path.read_bytes()
    expected = path.with_name("results.sha256").read_text().split()[0]
    if sha(raw) != expected:
        raise ValueError("results.json differs from its seal")
    results = json.loads(raw)
    cases = {(s["method"], s["case"]): read_case({"method": s["method"], "case": s["case"],
                                                  "archive": s["archive"]})
             for s in results["sources"]}
    failures, checked = [], 0
    outputs = {}
    for record in results["records"]:
        if record["status"] not in {"matched", "differs"}:
            continue
        key = (record["method"], record["case"])
        control = next((r["output"] for r in results["records"] if r["variant"] == "archived"
                        and r["route"] == record["route"] and (r["method"], r["case"]) == key
                        and r.get("output")), None)
        again = judge(cases[key], record["variant"], record["output"], control)
        checked += 1
        if again != record["comparison"]:
            failures.append(f"{key} {record['variant']} {record['route']}: comparison changed")
        outputs[(*key, record["variant"], record["route"])] = record["output"]
    pairs = 0
    for (method, case, variant, route), output in outputs.items():
        if route == "rust-dynamic" and (method, case, variant, "rust-linked") in outputs:
            pairs += 1
            if outputs[(method, case, variant, "rust-linked")] != output:
                failures.append(f"{method}/{case} {variant}: linked and dynamic Rust differ")
    print(f"cold verification: {checked} sealed comparisons re-derived, {pairs} linked/dynamic pairs, "
          f"{len(failures)} failures")
    for failure in failures:
        print("  " + failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
