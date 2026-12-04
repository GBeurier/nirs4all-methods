# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Re-run matched SDK prediction recipes on the same-revision native builds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_PREDICTION_OPERATOR,
    collect,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    path_key,
    read_archive,
    write_json,
)
from benchmarks.parity_timing._comparator import reference_parity

PORTABLE = "dev-release"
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


def worker(job: Path) -> None:
    from n4m import build_capabilities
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
    os.environ.pop("LD_PRELOAD", None)
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = sha(Path(__file__))
    native["build_capabilities"] = asdict(build_capabilities())
    runtime = {**native, **sdk, "scikit_learn": version("scikit-learn")}
    learner = plan["recipe"]["pipeline"][-1]
    symbol = learner["operator"]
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
        runtime["engine_receipt"] = value.pop("engine_receipt")
        # Tracing is an eligibility check, not a timing measurement.
        value.pop("elapsed_ms")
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


def compare(
    left: dict, right: dict, tolerance: float, left_id: str, right_id: str
) -> dict:
    (output,), (expected,) = left["outputs"], right["outputs"]
    if output["sample_ids"] != expected["sample_ids"]:
        raise ValueError("Builds returned different prediction identities")
    actual, reference = (np.asarray(row["values"]) for row in (output, expected))
    parity = reference_parity(actual, reference, tolerance)
    return {
        "left": left_id,
        "right": right_id,
        "metric": "rmse_rel",
        "value": parity.rmse_rel,
        "tolerance": tolerance,
        "max_absolute_difference": float(np.max(np.abs(actual - reference))),
        "status": "pass" if parity.ok else "fail",
    }


def get_case(index: dict, selection: str, root: Path, core: Path, node: str) -> tuple:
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
        if record["recipe"].get("engine") != "legacy":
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
    for build, library, candidate in (
        (PORTABLE, builds[PORTABLE], reference),
        *((build, library, native) for build, library in builds.items()),
    ):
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


def project(cases_by_method: dict) -> dict:
    """Verify every live pair and expose only runtime-observed backend dispatch."""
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
            if "-svd-solver-" in case["id"]:
                view["basisNote"] += (
                    " The native recipes select the SVD solver on the archived PLS inputs."
                )
            view["basisNote"] += (
                " The portable build and candidate builds independently rerun the same archived SDK recipes. "
                "Variant rows require a relevant call from libn4m in this SDK run."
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
        visible = {case["id"] for case in entry["cases"] if case["variantArchives"]}
        entry["cases"] = [case for case in entry["cases"] if case["id"] in visible]
        entry["scenarios"] = [
            scenario for scenario in entry["scenarios"] if scenario["id"] in visible
        ]
        if not visible:
            del catalog[method]
    return catalog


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
    parser.add_argument(
        "--pls-svd",
        action="store_true",
        help="Select the native SVD solver on the archived PLS inputs",
    )
    parser.add_argument("--replay", type=Path, action="append")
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
        get_case(index, text, args.preview, args.core_sdk, args.node)
        for text in args.case
    ]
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
    write_json(args.out / "index.json", project(grouped))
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
