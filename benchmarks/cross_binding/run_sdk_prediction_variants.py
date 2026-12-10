# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Project SDK prediction variants and execute shared prediction and observation workers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.build_conformance import (
    FIELD as CONFORMANCE,
)
from benchmarks.cross_binding.build_conformance import (
    PORTABLE,
    compare,
    conformance_row,
    require_same_scope,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_PREDICTION_OPERATOR,
    collect,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    path_key,
    read_archive,
    read_archives,
    write_json,
)

BUILDS = {
    PORTABLE: ("Portable", 1, set()),
    "blas-on": ("BLAS", 1, {"cblas", "lapacke"}),
    "omp-on": ("OpenMP", 2, {"openmp-team"}),
    "blas-omp": ("BLAS + OpenMP", 2, {"cblas", "lapacke", "openmp-team"}),
    "cuda-on": ("CUDA", 1, {"cublas"}),
}
CAPABILITIES = {
    PORTABLE: (False, False, False),
    "blas-on": (True, False, False),
    "omp-on": (False, True, False),
    "blas-omp": (True, True, False),
    "cuda-on": (False, False, True),
}
WITNESS = re.compile(r"^N4M_SDK_BACKEND (\S+) (\S+) (.+)$", re.MULTILINE)


def describe_cuda_device(selection: str) -> dict:
    """Resolve the selected adapter and use its UUID as the CUDA device mask."""
    inventory = subprocess.check_output(
        [
            "nvidia-smi",
            "--id",
            selection,
            "--query-gpu=index,name,uuid,compute_cap,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    [device] = csv.reader(inventory.splitlines(), skipinitialspace=True)
    return dict(
        zip(
            ("index", "name", "uuid", "compute_capability", "pci_bus_id"),
            device,
            strict=True,
        )
    )


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation_profile(recipe: dict) -> str | None:
    """Recognize recipes produced by the multiblock and stack qualification runners."""
    nodes = recipe["pipeline"]
    if len(nodes) == 1 and nodes[0].get("id") == "observer" and "operation" in nodes[0]:
        return "spectra"
    if (recipe.get("engine") == "dag-ml" and len(nodes) == 2
            and nodes[-1].get("qualification_route") == "dag-ml"):
        return "stack"
    return None


def worker(job: Path) -> None:
    from n4m import build_capabilities

    from benchmarks.cross_binding.execution_host import execution_host
    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_prediction_qualification import (
        R_LATENT_PACKAGES,
        octave_runtime,
        r_kernel_runtime,
        r_latent_runtime,
        sdk_predictions,
    )
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    plan = json.loads(job.read_bytes())
    # Keep tracing in this SDK process. Descendant probes and Core do not
    # participate in the backend observation.
    traced = bool(os.environ.pop("LD_PRELOAD", None))
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = sha(Path(__file__))
    native["build_capabilities"] = asdict(build_capabilities())
    runtime = {**native, **sdk, "scikit_learn": version("scikit-learn")}
    learner = plan["recipe"]["pipeline"][-1]
    symbol = learner["operator"]
    profile = observation_profile(plan["recipe"])
    if profile == "spectra":
        from benchmarks.cross_binding.run_multiblock_observation_sdk import sdk_observe

        output, route, _, _ = sdk_observe(plan["case"], plan["inputs"], plan["recipe"])
        print(json.dumps({"outputs": [output], "metrics": {}, "runtime": {**runtime, "route": route}}, allow_nan=False))
        return
    if profile == "stack":
        from benchmarks.cross_binding.run_stack_sdk_qualification import (
            METHODS,
            measure,
        )

        result = measure(plan["inputs"], plan["recipe"], METHODS[learner["method"]])
        print(json.dumps({**result, "runtime": {**runtime, "engine": "dag-ml"}}, allow_nan=False))
        return
    if symbol in R_LATENT_PACKAGES:
        runtime["r_latent_reference"] = r_latent_runtime({R_LATENT_PACKAGES[symbol]})
    elif symbol == "kernlab_pls_reference.KernelPLS":
        runtime["r_kernel_reference"] = r_kernel_runtime()
    elif symbol == "octave_reference.ECR":
        runtime["octave"] = octave_runtime()
    elif symbol == "diplslib.DIPLS":
        runtime["diplslib"] = version("diPLSlib")
    if symbol == CPP_PREDICTION_OPERATOR:
        from benchmarks.cross_binding.cpp_pipeline_prediction import replay_prediction

        value = replay_prediction(plan["case"], plan["inputs"], plan["recipe"], plan["cpp_replay"],
                                  runtime, Path(library_path()).resolve())
    elif "qualification_route" in learner:
        from benchmarks.cross_binding.run_aom_sdk_qualification import run_recipe

        value = run_recipe(plan["case"], plan["inputs"], plan["recipe"])
        runtime["evidence_basis"] = learner["qualification_route"]
    else:
        value = sdk_predictions(
            plan["case"],
            plan["inputs"],
            plan["recipe"],
            record_refit_inputs=plan.get("record_refit_inputs", False),
        )
        if "effective_input_sha256" in value:
            runtime["effective_input_sha256"] = value.pop("effective_input_sha256")
    if learner.get("qualification_route", "sdk") == "sdk":
        receipt = value.pop("engine_receipt")
        runtime["engine_receipt"] = receipt
        runtime["engine"] = receipt["engine"]
        elapsed_ms = value.pop("elapsed_ms")
        if not traced:
            runtime["elapsed_ms"] = elapsed_ms
            runtime["timing_host"] = execution_host()
            runtime["timing_scope"] = "One nirs4all.run call including CV, calibration refit and prediction"
    print(json.dumps({**value, "runtime": runtime}, allow_nan=False))


def run_build(
    job: Path,
    build: str,
    library: Path,
    auditor: Path | None,
    device: str,
    worker_module: str = "benchmarks.cross_binding.run_sdk_prediction_variants",
    agreement=None,
) -> dict:
    """Run one SDK job on a build and, with an auditor, trace its backend calls.

    ``worker_module`` names the module whose ``--worker`` mode executes the job.
    ``agreement(trace, result)`` returns the comparison of the traced and
    unmodified runs; the default compares one prediction output at 1e-8.
    """
    _, threads, _ = BUILDS[build]
    env = os.environ.copy()
    for variable in (
        "LD_AUDIT",
        "LD_DEBUG",
        "LD_DEBUG_OUTPUT",
        "LD_PRELOAD",
        "LD_BIND_NOW",
    ):
        env.pop(variable, None)
    env.update(
        N4M_LIB_PATH=str(library),
        OMP_NUM_THREADS=str(threads),
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES=device,
    )
    command = [
        sys.executable,
        "-m",
        worker_module,
        "--worker",
        str(job),
    ]

    def execute(result_env, suffix):
        child = subprocess.run(
            command,
            env=result_env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        job.with_suffix(f".{build}.{suffix}.log").write_text(
            child.stderr, encoding="utf-8"
        )
        if child.returncode != 0:
            raise RuntimeError(
                f"{build} SDK run exited {child.returncode}: {child.stderr[-1600:]}"
            )
        return json.loads(child.stdout), child.stderr

    result, _ = execute(env, "run")
    require_build(result["runtime"], build)
    dispatched = []
    if build != PORTABLE and auditor is not None:
        witness = auditor / f"{build}.so"
        libraries = subprocess.check_output(["ldd", str(library)], text=True, env=env)
        provider_environment = {}
        for match in re.finditer(r"^\s*(\S+) => (\S+) ", libraries, re.MULTILINE):
            label, path = match.groups()
            if label.startswith("libopenblas"):
                provider_environment["N4M_WITNESS_BLAS"] = path
            elif label.startswith("libgomp"):
                provider_environment["N4M_WITNESS_OMP"] = path
            elif label.startswith("libcublas.so"):
                provider_environment["N4M_WITNESS_CUDA"] = path
        trace, trace_stderr = execute(
            {**env, **provider_environment, "LD_PRELOAD": str(witness)}, "witness"
        )
        require_build(trace["runtime"], build)
        if (
            trace["runtime"]["native_library_sha256"]
            != result["runtime"]["native_library_sha256"]
        ):
            raise ValueError(f"{build}: witness loaded different Methods library bytes")
        agreement = (agreement or default_agreement)(trace, result)
        if agreement["status"] != "pass":
            raise ValueError(
                f"{build}: observed SDK run differs from the unmodified run"
            )
        for kind, symbol, provider in WITNESS.findall(trace_stderr):
            provider_path = Path(provider)
            dispatched.append(
                {
                    "kind": kind,
                    "symbol": symbol,
                    "provider": provider_path.name,
                    "provider_sha256": sha(provider_path),
                }
            )
        result["runtime"]["auditor_sha256"] = sha(witness)
        result["runtime"]["auditor_max_absolute_difference"] = agreement[
            "max_absolute_difference"
        ]
    result["runtime"].update(
        build_profile=build,
        openmp_requested_threads=threads,
        blas_requested_threads=1,
        cuda_visible_devices=device,
        backend_dispatch=dispatched,
    )
    return result


def default_agreement(trace: dict, result: dict) -> dict:
    return compare(trace, result, 1e-8, "witness", "unmodified")


def require_build(runtime: dict, build: str) -> None:
    """Verify the compile stamp from the libn4m loaded by the SDK worker."""
    stamp = runtime.get("build_capabilities", {})
    expected = dict(zip(("blas", "openmp", "cuda"), CAPABILITIES[build], strict=True))
    if stamp.get("schema_version") != 1 or any(
        stamp.get(key) is not value for key, value in expected.items()
    ):
        raise ValueError(
            f"{build}: the loaded libn4m does not match the requested build"
        )


def get_case(index: dict, selection: str, root: Path, core: Path, node: str, *, strict_dag: bool = False) -> tuple:
    method, scenario = map(path_key, selection.split(":", 1))
    (case,) = (row for row in index[method]["cases"] if row["id"] == scenario)
    (native, reference) = (
        read_archive(root / case[key], core, node) for key in ("native", "reference")
    )
    if native["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{selection}: archived inputs differ")
    for record, role in ((native, "binding"), (reference, "reference")):
        run = record["run"]
        if (run["method"], run["scenario"], run["role"]) != (
            method,
            case.get("archiveScenario", scenario),
            role,
        ):
            raise ValueError(f"{selection}: incorrect archived recipe")
        engine = "dag-ml" if strict_dag else "legacy"
        if record["recipe"].get("engine") != engine or (
            strict_dag and run["runtime"].get("engine_receipt", {}).get("engine") != engine
        ):
            raise ValueError(
                f"{selection}: this driver requires paired Python SDK recipes"
            )
    return method, scenario, native, reference, case["tolerance"]


def select_pls_svd(case: tuple) -> tuple:
    """Retain archived inputs while explicitly selecting the native SVD solver."""
    method, scenario, native, reference, tolerance = case
    learners = native["recipe"]["pipeline"]
    learner = learners[-1]
    if learner["operator"] != "n4m.roles.PLSRegression":
        raise ValueError(
            "The SVD solver selection requires an archived PLSRegression recipe"
        )
    recipe = {
        **native["recipe"],
        "pipeline": [
            *learners[:-1],
            {**learner, "params": {**learner["params"], "solver": "svd"}},
        ],
    }
    return (
        method,
        f"{scenario}-svd-solver",
        {**native, "recipe": recipe},
        reference,
        tolerance,
    )


def measure(case: tuple, args, builds: dict[str, Path], logs: Path) -> tuple[str, dict]:
    method, scenario, native, reference, tolerance = case
    archive_base = f"{method}-{scenario}"
    runs = []
    operands = [(build, library, native) for build, library in builds.items()]
    if args.strict_dag:
        reference_runtime = reference["run"]["runtime"]
        runs.append({
            **reference["result"],
            "id": "python-reference",
            "role": "reference",
            "mode": "in-n4a",
            "recipe": reference["recipe"],
            "runtime": {**reference_runtime, "input_archive_sha256": reference["sha256"],
                        "build_profile": PORTABLE},
        })
    else:
        operands.insert(0, (PORTABLE, builds[PORTABLE], reference))
    for build, library, candidate in operands:
        independent = candidate is reference
        role = "reference" if independent else "binding"
        suffix = role if independent or build == PORTABLE else build
        job = logs / f"{archive_base}-{suffix}.json"
        data = {
            "case": scenario,
            "inputs": candidate["dataset"],
            "recipe": candidate["recipe"],
        }
        write_json(job, data)
        run = run_build(job, build, library, args.auditor, args.device)
        if run["runtime"]["library_revision"] != args.revision:
            raise ValueError(
                f"{selection_name(method, scenario)}/{build}: mismatched owner build revision"
            )
        if run["runtime"]["native_library_sha256"] != sha(library):
            raise ValueError(
                f"{selection_name(method, scenario)}/{build}: mismatched owner library"
            )
        run["runtime"]["input_archive_sha256"] = candidate["sha256"]
        run["runtime"]["variant_tolerance"] = args.variant_tolerance
        if build == "cuda-on" and not independent and args.cuda_device is not None:
            run["runtime"]["cuda_device"] = args.cuda_device
        run.update(
            id=f"python-{suffix}",
            role=role,
            mode="in-n4a",
            recipe=candidate["recipe"],
        )
        runs.append(run)
    reference_run, baseline, *variants = runs
    checks = [
        compare(baseline, reference_run, tolerance, baseline["id"], reference_run["id"])
    ]
    checks.extend(
        compare(
            variant, baseline, args.variant_tolerance, variant["id"], baseline["id"]
        )
        for variant in variants
    )
    return method, {
        "id": f"{scenario}-builds-{args.revision[:8]}"
        + (
            f"-device-{args.cuda_device['index']}"
            if args.cuda_device is not None
            else ""
        ),
        "inputs": native["dataset"],
        "runs": runs,
        "comparisons": checks,
    }


def selection_name(method: str, scenario: str) -> str:
    return f"{method}/{scenario}"


def variant_display(runtime: dict, check: dict) -> dict | None:
    """Describe the observed numerical path and the result against portable."""
    build = runtime["build_profile"]
    label, _, eligible = BUILDS[build]
    calls = [call for call in runtime["backend_dispatch"] if call["kind"] in eligible]
    if not calls and check["status"] == "pass":
        return None
    observed_blas = any(call["kind"] in {"cblas", "lapacke"} for call in calls)
    observed_openmp = any(call["kind"] == "openmp-team" for call in calls)
    if calls and build == "blas-omp" and not (observed_blas and observed_openmp):
        observed = "BLAS" if observed_blas else "OpenMP"
        label = f"{label} build · {observed} observed"
    symbols = ", ".join(sorted({call["symbol"] for call in calls}))
    if build == "cuda-on" and (device := runtime.get("cuda_device")):
        label = f"{label} · {device['name']} (sm_{device['compute_capability'].replace('.', '')})"
    return {
        "name": f"{label} · {symbols}"
        if calls
        else f"{label} build · dispatch unconfirmed",
        "version": runtime["library_revision"][:8],
        "implementationType": "build",
        "language": "Python",
        "status": "measured",
        "nativeCheck": check["status"],
        "nativeDelta": {
            "metric": "Relative RMSE vs portable",
            "value": check["value"],
            "tolerance": check["tolerance"],
        },
        "note": (
            "The OpenMP witness observed multiple workers inside a native parallel region."
            if observed_openmp
            else "Runtime dispatch observed from libn4m during the SDK recipe."
            if calls
            else "The build differs from portable. The witness observed no target dispatch."
        ),
    }


def build_conformance(method: str, case: dict, root: Path) -> list[dict]:
    """Record every non-portable build run of a case, observed or not.

    The records follow ``case["runs"][2:]`` and ``case["comparisons"][1:]``. The
    archives are read from ``root``, where `collect` sealed them, so each record
    names the exact bytes it was computed from. A record states agreement with
    the portable run only; it makes no claim about backend dispatch.
    """
    _, baseline, *variants = case["runs"]
    directory = root / method / case["id"]
    source = sha(directory / f"{baseline['id']}.n4a")
    return [
        conformance_row(
            run["runtime"]["build_profile"],
            f"{method}/{case['id']}/{run['id']}.n4a",
            sha(directory / f"{run['id']}.n4a"),
            source,
            check,
        )
        for run, check in zip(variants, case["comparisons"][1:], strict=True)
    ]


def project(cases_by_method: dict, root: Path) -> dict:
    """Verify every live pair, show observed backend dispatch and keep all conformance.

    Variant rows and archive links are display claims and keep only builds whose
    dispatch was observed or whose comparison failed. Each case keeps its build
    conformance regardless, so a build that was not dispatched stays verified
    and a method with no dispatch anywhere keeps its scopes. ``root`` holds the
    sealed archives of every case.
    """
    from benchmarks.cross_binding.run_prediction_qualification import preview_index

    catalog = {}
    for method, cases in cases_by_method.items():
        reference, baseline = cases[0]["runs"][:2]
        first = {**reference["runtime"], **baseline["runtime"]}
        catalog.update(
            preview_index(
                {
                    method: [
                        {
                            **case,
                            "runs": case["runs"][:2],
                            "comparisons": case["comparisons"][:1],
                        }
                        for case in cases
                    ]
                },
                first,
            )
        )
        entry = catalog[method]
        for case, view, linked in zip(
            cases, entry["scenarios"], entry["cases"], strict=True
        ):
            linked["variantArchives"] = []
            linked[CONFORMANCE] = build_conformance(method, case, root)
            if "-svd-solver-" in case["id"]:
                view["basisNote"] += (
                    " The native recipes select the SVD solver on the archived PLS inputs."
                )
            view["basisNote"] += (
                " The portable build and candidate builds independently rerun the same archived SDK recipes. "
                "Variant rows require a relevant call from libn4m in this SDK run. "
                "Each candidate build is also compared with the portable run in a separate "
                "conformance record that makes no claim about backend dispatch."
            )
            for run, check in zip(
                case["runs"][2:], case["comparisons"][1:], strict=True
            ):
                display = variant_display(run["runtime"], check)
                if display is None:
                    continue
                view["variants"].append(display)
                linked["variantArchives"].append(
                    {
                        "label": f"{display['name']} SDK archive",
                        "path": f"{method}/{case['id']}/{run['id']}.n4a",
                    }
                )
    return catalog


def comparison_replays(check: dict, recorded: dict) -> bool:
    """Compare a recomputed check with its recorded one; floats differ only by rounding."""
    keys = ("left", "right", "metric", "tolerance", "max_absolute_difference", "status")
    return all(check[key] == recorded.get(key) for key in keys) and math.isclose(
        check["value"], recorded["value"], rel_tol=1e-12, abs_tol=0
    )


def load_case(source: Path, method: str, item: dict, core: Path, node: str) -> dict:
    """Rebuild a measured case from its sealed archives without refitting anything.

    Core verifies and reads every archive of the case. The recorded runtime of
    each route must equal the archived one, each candidate build must be the
    portable run's exact scope, and each recorded comparison must replay from
    the archived predictions. A status is recomputed, never copied.
    """
    routes = item["runs"]
    expected = ["python-reference", "python-binding"]
    expected += [f"python-{build}" for build in BUILDS if build != PORTABLE]
    ids = [route["id"] for route in routes]
    if (
        len(set(ids)) != len(ids) or ids[:2] != expected[:2]
        or any(identifier not in expected for identifier in ids)
        or ids != [identifier for identifier in expected if identifier in ids]
        or any(route.get("mode") != "in-n4a" for route in routes)
    ):
        raise ValueError(f"{method}/{item['id']}: unexpected routes {ids}")
    records = read_archives(
        [source / method / item["id"] / f"{route['id']}.n4a" for route in routes], core, node
    )
    runs = []
    for route, record in zip(routes, records, strict=True):
        run = record["run"]
        if (run["method"], run["scenario"], run["mode"], run["role"], run["runtime"]) != (
            method, item["id"], "in-n4a", route["role"], route["runtime"],
        ) or route["archive"] != f"{item['id']}/{route['id']}.n4a":
            raise ValueError(f"{method}/{item['id']}/{route['id']}: archive differs from its receipt")
        runs.append(
            {
                "id": route["id"], "role": route["role"], "mode": "in-n4a",
                "recipe": record["recipe"], "runtime": run["runtime"], **record["result"],
            }
        )
    reference, baseline, *variants = runs
    _, portable, *candidates = records
    for run, record in zip(variants, candidates, strict=True):
        require_same_scope(run["runtime"]["build_profile"], record, portable)
    recorded = item["comparisons"]
    checks = [
        compare(baseline, reference, recorded[0]["tolerance"], baseline["id"], reference["id"]),
        *(
            compare(run, baseline, run["runtime"]["variant_tolerance"], run["id"], baseline["id"])
            for run in variants
        ),
    ]
    if len(recorded) != len(checks) or not all(
        comparison_replays(check, claim) for check, claim in zip(checks, recorded, strict=True)
    ):
        raise ValueError(f"{method}/{item['id']}: recorded comparisons do not replay from the archives")
    return {"id": item["id"], "runs": runs, "comparisons": checks}


def reproject(source: Path, out: Path, core: Path, node: str, revision: str | None = None) -> dict:
    """Project a stored, sealed variants run again without rerunning any build.

    ``source`` is a finished output directory. Its archives are copied byte for
    byte beside a new ``index.json`` so the record digests stay valid, and
    ``source`` itself is never written. Every visible row of the stored index
    must come out unchanged. ``out`` appears only when everything verified.
    """
    receipts = sorted(source.glob("*/comparison-index.json"))
    if not receipts:
        raise ValueError(f"{source}: no comparison receipts")
    if out.exists():
        raise FileExistsError(out)
    grouped = {}
    with TemporaryDirectory(dir=out.parent) as temp, ThreadPoolExecutor(max_workers=4) as executor:
        stage = Path(temp) / "reprojected"
        stage.mkdir()
        for path in receipts:
            receipt = json.loads(path.read_bytes())
            method = path_key(receipt["method_id"])
            if path.parent.name != method:
                raise ValueError(f"{path}: receipt describes {method}")
            jobs = [executor.submit(load_case, source, method, item, core, node) for item in receipt["cases"]]
            grouped[method] = [job.result() for job in jobs]
            shutil.copytree(path.parent, stage / method)
        revisions = {
            case["runs"][1]["runtime"]["library_revision"] for cases in grouped.values() for case in cases
        }
        if len(revisions) != 1 or (revision is not None and revisions != {revision}):
            raise ValueError(f"{source}: owner revisions recorded by the archives are {sorted(revisions)}")
        index = project(grouped, stage)
        stored = source / "index.json"
        if stored.is_file():
            for method, entry in json.loads(stored.read_bytes()).items():
                scenarios = {row["id"]: row for row in index[method]["scenarios"]}
                cases = {row["id"]: row for row in index[method]["cases"]}
                for scenario, case in zip(entry["scenarios"], entry["cases"], strict=True):
                    now = {key: value for key, value in cases[case["id"]].items() if key != CONFORMANCE}
                    shown = {key: value for key, value in scenarios[scenario["id"]].items() if key != "basisNote"}
                    if now != case or shown != {k: v for k, v in scenario.items() if k != "basisNote"}:
                        raise ValueError(f"{method}/{case['id']}: reprojection changes a stored visible row")
        write_json(stage / "index.json", index)
        report = {
            "source": str(source),
            "source_index_sha256": sha(stored) if stored.is_file() else None,
            "library_revision": revisions.pop(),
            "methods": {},
        }
        for method, entry in index.items():
            rows = [row for case in entry["cases"] for row in case[CONFORMANCE]]
            report["methods"][method] = {
                "scopes": len(entry["cases"]),
                "scopes_with_variant_rows": sum(bool(case["variantArchives"]) for case in entry["cases"]),
                "variant_rows": sum(len(case["variantArchives"]) for case in entry["cases"]),
                "conformance_records": len(rows),
                "conformance_by_build": {
                    build: {
                        status: sum(row["build"] == build and row["comparison"]["status"] == status for row in rows)
                        for status in ("pass", "fail")
                    }
                    for build in sorted({row["build"] for row in rows})
                },
            }
        write_json(stage / "reprojection.json", report)
        stage.rename(out)
    return report


def replay(archives: list[Path], args, builds: dict[str, Path]) -> int:
    report = []
    with TemporaryDirectory() as temp:
        for i, path in enumerate(archives):
            record = read_archive(path, args.core_sdk, args.node)
            run = record["run"]
            runtime = run["runtime"]
            build = runtime["build_profile"]
            if sha(builds[build]) != runtime["native_library_sha256"]:
                raise ValueError(
                    f"{path}: replay requires matching native library bytes"
                )
            job = Path(temp) / f"replay-{i}.json"
            is_cpp = is_cpp_pipeline_method(record["recipe"], run) or is_cpp_pipeline_reference(record["recipe"], run)
            write_json(
                job,
                {
                    "case": run["scenario"],
                    "inputs": record["dataset"],
                    "recipe": record["recipe"],
                    **({"cpp_replay": runtime} if is_cpp else {}),
                },
            )
            device = runtime.get("cuda_device", {}).get("uuid", args.device)
            result = run_build(job, build, builds[build], None, device)
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "build_profile": build,
                    "archive_sha256": record["sha256"],
                    "exact_replay": all(
                        result[key] == record["result"][key]
                        for key in ("outputs", "metrics")
                    ),
                }
            )
    print(json.dumps(report, indent=2))
    return int(any(not item["exact_replay"] for item in report))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--core-sdk", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--strict-dag", action="store_true",
                        help="Measure the build variants of an attested DAG-ML pair")
    parser.add_argument(
        "--pls-svd",
        action="store_true",
        help="Select the native SVD solver on the archived PLS inputs",
    )
    parser.add_argument("--replay", type=Path, action="append")
    parser.add_argument(
        "--reproject",
        type=Path,
        metavar="SOURCE",
        help="Project the sealed archives of a finished run again into --out, "
        "without refitting any build; --revision, when given, must equal the archived one",
    )
    parser.add_argument("--library", action="append", default=[], metavar="BUILD=PATH")
    parser.add_argument("--revision")
    parser.add_argument("--auditor", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--device-identity",
        action="store_true",
        help="Resolve one NVIDIA adapter by UUID and keep device-specific case IDs",
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--variant-tolerance", type=float, default=1e-8)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    if args.reproject:
        if not (args.out and args.core_sdk):
            parser.error("Reprojection requires --out and the Core SDK")
        print(json.dumps(reproject(args.reproject, args.out, args.core_sdk, args.node, args.revision), indent=2))
        return 0
    parsed = {
        build: Path(path).resolve(strict=True)
        for build, path in (value.split("=", 1) for value in args.library)
    }
    if not parsed or set(parsed) - BUILDS.keys():
        parser.error("Provide supported variant library paths")
    if args.replay:
        if not args.core_sdk:
            parser.error("Replay requires the Core SDK")
        return replay(args.replay, args, parsed)
    if not all(
        (args.preview, args.out, args.core_sdk, args.auditor, args.revision, args.case)
    ):
        parser.error(
            "Provide preview, out, Core SDK, auditor, build revision and at least one case"
        )
    args.auditor = args.auditor.resolve(strict=True)
    if PORTABLE not in parsed or len(parsed) < 2:
        parser.error("Provide dev-release and at least one supported variant library")
    if args.device_identity and "cuda-on" not in parsed:
        parser.error("--device-identity requires a CUDA build")
    args.cuda_device = (
        describe_cuda_device(args.device) if args.device_identity else None
    )
    if args.cuda_device is not None:
        args.device = args.cuda_device["uuid"]
    builds = {key: parsed[key] for key in BUILDS if key in parsed}
    index = json.loads((args.preview / "index.json").read_bytes())
    selected = [
        get_case(index, text, args.preview, args.core_sdk, args.node, strict_dag=args.strict_dag)
        for text in args.case
    ]
    for method, case, native, _, _ in selected:
        if observation_profile(native["recipe"]) == "spectra":
            parser.error(f"{method}/{case}: use prediction_build_conformance replay for a multiblock observation")
    if args.pls_svd:
        selected = [select_pls_svd(case) for case in selected]
    args.out.mkdir(parents=True, exist_ok=False)
    logs = args.out / "logs"
    logs.mkdir()
    grouped = defaultdict(list)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [
            (item, executor.submit(measure, item, args, builds, logs))
            for item in selected
        ]
        for item, future in jobs:
            try:
                method, case = future.result()
            except (
                ArithmeticError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                failures.append(
                    {"method": item[0], "scenario": item[1], "reason": str(error)}
                )
                print(f"{item[0]}/{item[1]}: {error}", file=sys.stderr, flush=True)
                continue
            grouped[method].append(case)
            print(
                f"{method}/{case['id']}: {[check['status'] for check in case['comparisons']]}",
                flush=True,
            )
    write_json(args.out / "execution-errors.json", failures)
    for method, cases in grouped.items():
        collect(
            {"method_id": method, "cases": cases},
            "learner",
            args.out / method,
            args.core_sdk,
            args.node,
        )
    os.environ["N4M_LIB_PATH"] = str(builds[PORTABLE])
    write_json(args.out / "index.json", project(grouped, args.out))
    return int(
        bool(failures)
        or any(
            check["status"] != "pass"
            for cases in grouped.values()
            for case in cases
            for check in case["comparisons"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
