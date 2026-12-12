# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run one materialized spectral transform cohort through every eligible route.

Each case shares one binary32-stored dataset across a live independent
reference, the standalone C ABI probe on each documented CPU build, Python SDK
pipelines on the same builds and a Core WASM SDK pipeline. Core seals the SDK
runs, and each archive is replayed with its own execution profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    SDK_MIXTURE_CAPTURE,
    collect,
    path_key,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.qualify_compute_variants import VARIANTS
from benchmarks.cross_binding.run_sdk_prediction_variants import require_build
from benchmarks.cross_binding.run_transform_qualification import (
    TransformProfile,
    spectra,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    SYMBOL,
    TIMING_SCOPE,
    probe_transform,
)
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL, digest

DRIVER = Path(__file__).with_name("run_pipeline_qualification.mjs")
REPLAY = Path(__file__).with_name("replay_pipeline_archive.mjs")
PORTABLE = "dev-release"
PRESETS = dict(zip(VARIANTS, (PORTABLE, "blas-on", "omp-on", "blas-omp"), strict=True))
UNIT = "cm-1"
INPUT_PROFILE = "matched-float32-storage-v1"
# The Core WASM transform profile needs a terminal learner; it is fitted on the
# transformed calibration rows but never contributes to the compared spectra.
# Binary64 tolerances: live references and builds use the documented spectral
# tolerances. SDK spectra are stored in binary32, so independently computed
# binary64 results may round to adjacent binary32 values.
REFERENCE_TOLERANCE = {"rtol": 1e-10, "atol": 1e-11}
BUILD_TOLERANCE = {"rtol": 1e-10, "atol": 1e-12}
BINARY32_TOLERANCE = {"rtol": 2.0**-23, "atol": 1e-11}
EXACT = {"rtol": 0.0, "atol": 0.0}
TIMING_SAMPLES = 3
NATIVE_RUNTIME = {
    "methods_version",
    "abi_version",
    "library_revision",
    "native_library_sha256",
    "build_capabilities",
}
WORKER_SCOPE = (
    "One nirs4all.run call including SDK setup, fitting, transform, capture and "
    "report generation; excludes dataset construction and archive I/O; one SDK "
    "worker process runs at a time"
)

OMISSIONS = [
    {
        "route": "R SDK pipeline and Octave MEX role pipeline",
        "status": "separate_runner",
        "reason": "run_matched_transform_hosts.py measures both hosts on this "
        "runner's portable Python SDK and Core WASM archives. The separate Octave DAG "
        "cohort measures the controller's typed spectral output on archived Python SDK inputs.",
    },
    {
        "route": "Rust Core N4mRolePipeline",
        "status": "separate_runner",
        "reason": "rust_pls_qualification/collect_rust_transforms.py measures the "
        "dynamic Rust Core route on this runner's portable Python SDK archives; "
        "published Core crates cannot use the linked Methods binding.",
    },
    {
        "route": "cuda-on build",
        "status": "not_eligible",
        "reason": "The documented spectral CPU build evidence covers only CPU presets.",
    },
    {
        "method": "preprocessing.scaling.standard_scale",
        "option": "ddof=1",
        "status": "no_matching_reference",
        "reason": "sklearn.preprocessing.StandardScaler has no ddof option.",
    },
    {
        "method": "preprocessing.scatter.snv",
        "option": "ddof=1",
        "status": "no_matching_reference",
        "reason": "sklearn.preprocessing.scale has no ddof option.",
    },
    {
        "method": "preprocessing.baselines.detrend",
        "option": "polyorder>=2",
        "status": "no_matching_reference",
        "reason": "scipy.signal.detrend supports only constant and linear trends.",
    },
]


def cohort() -> list[TransformProfile]:
    """Return the options that the live reference and every route all support."""
    scipy = {"scipy": version("scipy"), "numpy": version("numpy")}
    sklearn = {"scikit_learn": version("scikit-learn"), "numpy": version("numpy")}
    numpy = {"numpy": version("numpy")}
    profiles = []
    for window, degree, order, delta, mode in (
        (5, 2, 0, 1.0, "mirror"),
        (7, 3, 2, 0.5, "interp"),
        (4, 2, 1, 1.7, "constant"),
        (5, 2, 1, 1.3, "nearest"),
        (6, 3, 0, 1.0, "wrap"),
    ):
        params = {
            "window_length": window,
            "polyorder": degree,
            "deriv": order,
            "delta": delta,
            "mode": mode,
            "cval": -0.25,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.derivatives.savitzky_golay",
                "scipy.signal.savgol_filter",
                params,
                "n4m.roles.SavitzkyGolay",
                params,
                scipy,
                f"{mode}-w{window}-p{degree}-d{order}",
            )
        )
    for sigma, order, mode, truncate in (
        (0.6, 0, "reflect", 4.0),
        (1.3, 1, "nearest", 2.5),
        (1.7, 2, "constant", 3.0),
        (2.1, 3, "mirror", 4.0),
        (0.9, 0, "wrap", 2.0),
    ):
        params = {
            "sigma": sigma,
            "order": order,
            "mode": mode,
            "truncate": truncate,
            "cval": -0.5,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.smoothing.gaussian",
                "scipy.ndimage.gaussian_filter1d",
                params,
                "n4m.roles.Gaussian",
                params,
                scipy,
                f"{mode}-order{order}",
            )
        )
    for order, leaf, role in (
        (1, "first_derivative", "FirstDerivative"),
        (2, "second_derivative", "SecondDerivative"),
    ):
        for edge_order, delta in ((1, 0.5), (2, 1.7)):
            params = {"delta": delta, "edge_order": edge_order}
            profiles.append(
                TransformProfile(
                    f"preprocessing.derivatives.{leaf}",
                    "numpy.gradient",
                    {"order": order, **params},
                    f"n4m.roles.{role}",
                    params,
                    numpy,
                    f"edge-{edge_order}",
                )
            )
    for polyorder, kind in ((0, "constant"), (1, "linear")):
        profiles.append(
            TransformProfile(
                "preprocessing.baselines.detrend",
                "scipy.signal.detrend",
                {"type": kind},
                "n4m.roles.Detrend",
                {"polyorder": polyorder},
                scipy,
                kind,
            )
        )
    for with_mean, with_std in ((True, True), (True, False), (False, True)):
        variant = f"center-{int(with_mean)}-scale-{int(with_std)}"
        options = {"with_mean": with_mean, "with_std": with_std}
        profiles.append(
            TransformProfile(
                "preprocessing.scaling.standard_scale",
                "sklearn.preprocessing.StandardScaler",
                options,
                "n4m.roles.StandardScale",
                {**options, "ddof": 0},
                sklearn,
                variant,
            )
        )
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.snv",
                "sklearn.preprocessing.scale",
                options,
                "n4m.roles.SNV",
                {**options, "ddof": 0},
                sklearn,
                variant,
            )
        )
    profiles.extend(
        [
            TransformProfile(
                "preprocessing.scaling.baseline",
                "sklearn.preprocessing.StandardScaler",
                {"with_std": False},
                "n4m.roles.BaselineCenter",
                {},
                sklearn,
                "calibration-mean",
            ),
            TransformProfile(
                "preprocessing.scaling.normalize",
                "sklearn.preprocessing.normalize",
                {"axis": 0},
                "n4m.roles.Normalize",
                {},
                sklearn,
                "column-l2",
            ),
            TransformProfile(
                "preprocessing.scaling.normalize",
                "sklearn.preprocessing.MinMaxScaler",
                {"feature_range": [0, 1]},
                "n4m.roles.Normalize",
                {"feature_min": 0, "feature_max": 1},
                sklearn,
                "range-0-1",
            ),
            TransformProfile(
                "preprocessing.scaling.normalize",
                "sklearn.preprocessing.MinMaxScaler",
                {"feature_range": [-1, 2]},
                "n4m.roles.Normalize",
                {"feature_min": -1, "feature_max": 2},
                sklearn,
                "range-minus1-2",
            ),
            TransformProfile(
                "preprocessing.scaling.row_l2_normalize",
                "sklearn.preprocessing.Normalizer",
                {"norm": "l2"},
                "n4m.roles.RowL2Normalize",
                {},
                sklearn,
                "l2",
            ),
        ]
    )
    return profiles


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(scenario, profile: TransformProfile) -> dict:
    """Store the generated design once in binary32, shared by every route."""
    design = generate(scenario)
    delta = profile.binding_params.get("delta")
    if delta is not None:
        axis = (4100.0 + np.arange(scenario.features) * delta).tolist()
    else:
        axis = np.linspace(4100.0, 6200.0, scenario.features).tolist()
    inputs = {}
    for role, x, y in (
        ("fit", design["x_train"], design["y_train"]),
        ("evaluate", design["x_eval"], design["y_eval"]),
    ):
        stored = np.array(x, dtype=np.float32, copy=True)
        if profile.method == "preprocessing.scaling.normalize":
            stored[:, :2] = (0.0, 2.0)
        inputs[role] = {
            "sample_ids": [f"{scenario.id}-{role}-{i + 1}" for i in range(len(x))],
            "x": stored.tolist(),
            "x_dtype": "float32",
            "axis": axis,
            "axis_unit": UNIT,
            # Bookkeeping target for the SDKs; unsupervised transforms ignore it.
            "y": [[float(value)] for value in np.asarray(y[:, 0], dtype=np.float32)],
        }
    return inputs


def arrays(inputs: dict) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(inputs["fit"]["x"], dtype=np.float64),
        np.asarray(inputs["evaluate"]["x"], dtype=np.float64),
    )


# --------------------------------------------------------------------------- worker


def worker(job: Path) -> None:
    """Run Python SDK recipes or archive replays on the libn4m given by N4M_LIB_PATH."""
    from n4m import build_capabilities
    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_transform_qualification import (
        Float64Transformer,
        runtime_versions,
        sdk_transform,
    )

    plan = json.loads(job.read_bytes())
    library = Path(library_path()).resolve()
    if library != Path(plan["library"]).resolve(strict=True):
        raise ValueError("The SDK worker loaded a different libn4m")
    native, sdk = runtime_versions(library)
    native["build_capabilities"] = asdict(build_capabilities())
    results = []
    for item in plan["items"]:
        if "archive" in item:
            evidence = read_archive(
                Path(item["archive"]), Path(plan["core_sdk"]), plan["node"]
            )
            scenario, inputs, recipe = (
                evidence["run"]["scenario"],
                evidence["dataset"],
                evidence["recipe"],
            )
        else:
            scenario, inputs, recipe = item["scenario"], item["inputs"], item["recipe"]
        Float64Transformer.input_digests = []
        try:
            capture = recipe["pipeline"][-1].get("operator")
            if capture == "qualification_capture_augmented_calibration":
                from benchmarks.cross_binding.run_augmentation_qualification import (
                    sdk_augmentation,
                )

                output, route, elapsed = sdk_augmentation(scenario, inputs, recipe)
            elif capture == "qualification_capture_mixed_calibration":
                from benchmarks.cross_binding.run_mixup_qualification import sdk_mixture

                output, route, elapsed = sdk_mixture(scenario, inputs, recipe)
            elif capture == "qualification_capture_retained_samples":
                from benchmarks.cross_binding.run_filter_qualification import sdk_filter

                output, route, elapsed = sdk_filter(scenario, inputs, recipe)
            elif capture == SDK_MIXTURE_CAPTURE:
                from benchmarks.cross_binding.sdk_mixture_route import (
                    sdk_mixture as sdk_supervised_mixture,
                )

                output, route, elapsed, _ = sdk_supervised_mixture(scenario, inputs, recipe)
            else:
                output, route, elapsed = sdk_transform(scenario, inputs, recipe)
            observed = Float64Transformer.input_digests
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            if not plan.get("record_case_errors"):
                raise
            results.append({"error": f"{type(error).__name__}: {error}"})
            continue
        finally:
            Float64Transformer.input_digests = None
        result = {
            "output": output,
            "route": route,
            "elapsed_ms": elapsed,
            "inputs": observed,
        }
        if "archive" in item:
            result.update(
                archive_sha256=evidence["sha256"],
                dataset_sha256=evidence["datasetSha256"],
                saved_outputs=evidence["result"]["outputs"],
                saved_runtime=evidence["run"]["runtime"],
            )
        results.append(result)
    print(
        json.dumps({"runtime": {**native, **sdk}, "results": results}, allow_nan=False)
    )


def run_worker(work: Path, label: str, build: dict, items: list[dict], args, *, record_case_errors=False) -> dict:
    job = work / f"{label}.json"
    write_json(
        job,
        {
            "library": str(build["library_path"]),
            "core_sdk": str(args.core_sdk),
            "node": args.node,
            "items": items,
            "record_case_errors": record_case_errors,
        },
    )
    env = {**build["env"], "N4M_LIB_PATH": str(build["library_path"])}
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.cross_binding.run_matched_transform_routes",
            "--worker",
            str(job),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=3600,
    )
    job.with_suffix(".log").write_text(child.stderr, encoding="utf-8")
    if child.returncode:
        raise RuntimeError(
            f"{label}: SDK worker exited {child.returncode}: {child.stderr[-2000:]}"
        )
    result = json.loads(child.stdout)
    require_build(result["runtime"], build["preset"])
    if (
        result["runtime"]["library_revision"] != args.revision
        or result["runtime"]["native_library_sha256"]
        != build["metadata"]["library_sha256"]
    ):
        raise ValueError(f"{label}: unexpected Methods revision or library bytes")
    return result


def run_workers(
    work: Path, prefix: str, builds: dict, items: dict, args, *, parallel: bool
) -> dict:
    """Run one SDK worker per build and iterate its results in submission order.

    Timed runs must be sequential: concurrent workers inflate each other's timings.
    """

    def run(build: str) -> dict:
        result = run_worker(
            work, f"{prefix}-{build}", builds[build], items[build], args
        )
        return {**result, "results": iter(result["results"])}

    if not parallel:
        return {build: run(build) for build in items}
    with ThreadPoolExecutor(len(items)) as pool:
        return dict(zip(items, pool.map(run, items), strict=True))


# --------------------------------------------------------------------------- builds


def documented_builds(args) -> tuple[dict, dict]:
    """Identify the frozen builds and the methods documented on each of them."""
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    evidence = json.loads(args.cpu_evidence.read_bytes())
    if evidence["release_sha"] != args.revision or evidence["source_dirty"]:
        raise ValueError("The CPU build evidence is not from the clean frozen revision")
    builds = {}
    for key, preset in PRESETS.items():
        build = identify_build(args.build_root, key, preset, args.revision)
        documented = {
            cell["operands"][key]["library_sha256"]
            for cell in evidence["cells"]
            if key in cell["operands"]
        }
        if documented != {build["metadata"]["library_sha256"]}:
            raise ValueError(
                f"{preset}: library bytes differ from the documented evidence"
            )
        builds[preset] = {**build, "key": key, "preset": preset}
    eligible: dict[str, list[str]] = {}
    for cell in evidence["cells"]:
        passing = {
            edge["left"] for edge in cell["comparisons"] if edge["status"] == "pass"
        }
        keys = {key for key in VARIANTS if key in passing or key == "native_c_abi"}
        if cell["status"] != "pass":
            keys = set()
        current = eligible.get(cell["method"])
        eligible[cell["method"]] = sorted(
            keys if current is None else keys & set(current)
        )
    return builds, eligible


def direct_run(build: dict, profile: TransformProfile, inputs: dict, args) -> dict:
    fit, evaluate = arrays(inputs)
    samples, outputs = [], []
    for _ in range(TIMING_SAMPLES + 1):
        values, elapsed = probe_transform(
            build["probe"],
            build["library_path"],
            args.revision,
            build["metadata"]["library_version"],
            profile.method,
            profile.binding_params,
            fit,
            evaluate,
            None,
            None,
            False,
            env=build["env"],
            threads=build["metadata"]["effective_threads"],
        )
        outputs.append(values)
        samples.append(elapsed)
    if any(not np.array_equal(outputs[0], values) for values in outputs[1:]):
        raise ValueError(f"{build['preset']}: repeated probe outputs differ")
    output = spectra(
        inputs["evaluate"]["sample_ids"],
        inputs["evaluate"]["axis"],
        outputs[0],
        "Evaluation axis of the shared materialized input",
    )
    return {
        "id": f"cpp-{build['preset']}",
        "role": "direct",
        "mode": "out-n4a",
        "recipe": {
            "language": "C++",
            "pipeline": [
                {
                    "id": "transform",
                    "operator": SYMBOL,
                    "method": profile.method,
                    "params": profile.binding_params,
                }
            ],
        },
        "runtime": {
            **build["metadata"],
            "build_profile": build["preset"],
            "effective_input_raw_f64le_sha256": {
                "x_fit": digest(fit),
                "x_evaluate": digest(evaluate),
            },
            "timing": {
                "scope": TIMING_SCOPE,
                "unit": "ms",
                "warmup_ms": samples[0],
                "samples": samples[1:],
                "median": float(np.median(samples[1:])),
            },
        },
        "outputs": [output],
    }


def reference_run(profile: TransformProfile, inputs: dict) -> dict:
    from benchmarks.cross_binding.run_transform_qualification import transform_estimator

    fit, evaluate = arrays(inputs)
    estimator = transform_estimator(profile.reference, profile.reference_params).fit(
        fit
    )
    output = spectra(
        inputs["evaluate"]["sample_ids"],
        inputs["evaluate"]["axis"],
        estimator.transform(evaluate),
        "Evaluation axis of the shared materialized input",
    )
    return {
        "id": "python-reference-direct",
        "role": "reference",
        "mode": "out-n4a",
        "recipe": {
            "language": "Python",
            "pipeline": [
                {
                    "id": "transform",
                    "operator": profile.reference,
                    "params": profile.reference_params,
                }
            ],
        },
        "runtime": {
            **profile.reference_versions,
            "python": sys.version.split()[0],
            "execution": "binary64 fit on calibration rows and transform of held-out rows",
            "effective_input_raw_f64le_sha256": {
                "x_fit": digest(fit),
                "x_evaluate": digest(evaluate),
            },
        },
        "outputs": [output],
    }


def wasm_run(
    profile: TransformProfile, inputs: dict, case_id: str, work: Path, args
) -> dict:
    plan, dataset = work / f"{case_id}.wasm-plan.json", work / f"{case_id}.dataset.json"
    write_json(dataset, inputs)
    write_json(
        plan,
        [
            {
                "id": "javascript-binding",
                "role": "binding",
                "recipe": {
                    "language": "JavaScript",
                    "inputProfile": INPUT_PROFILE,
                    "pipeline": [
                        {
                            "class": f"n4m:{profile.method}",
                            "params": profile.binding_params,
                        },
                        WASM_TERMINAL,
                    ],
                },
            }
        ],
    )
    response = subprocess.run(
        [
            args.node,
            str(DRIVER),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--plan",
            str(plan),
            "--dataset",
            str(dataset),
            "--method",
            profile.method,
            "--scenario",
            case_id,
            "--operation",
            "transform",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if response.returncode:
        raise RuntimeError(
            f"{case_id}: Core WASM pipeline failed: {response.stderr.strip()}"
        )
    ((run,),) = (case["runs"] for case in json.loads(response.stdout)["cases"])
    fit, evaluate = arrays(inputs)
    effective = run["runtime"]["effective_input_raw_f64le_sha256"]
    if run["runtime"]["methods_revision"] != args.revision or (
        effective["x_train"],
        effective["x_eval"],
    ) != (digest(fit), digest(evaluate)):
        raise ValueError(
            f"{case_id}: Core WASM did not run the frozen build on the shared input"
        )
    return run


# --------------------------------------------------------------------------- comparisons


def comparisons(
    runs: dict, builds: list[str], reference_tolerance: dict = REFERENCE_TOLERANCE
) -> list[dict]:
    checks = [
        edge(
            runs,
            f"cpp-{PORTABLE}",
            "python-reference-direct",
            "direct_vs_live_reference",
            reference_tolerance,
        ),
        edge(
            runs,
            "python-reference",
            "python-reference-direct",
            "sdk_reference_vs_live_reference",
            EXACT,
            binary32_right=True,
        ),
        edge(
            runs,
            f"python-binding-{PORTABLE}",
            "python-reference",
            "sdk_binding_vs_sdk_reference",
            BINARY32_TOLERANCE,
        ),
        edge(
            runs,
            "javascript-binding",
            "python-reference-direct",
            "alternate_sdk_vs_live_reference",
            reference_tolerance,
        ),
        edge(
            runs,
            "javascript-binding",
            f"cpp-{PORTABLE}",
            "alternate_sdk_vs_standalone",
            BUILD_TOLERANCE,
        ),
    ]
    for build in builds:
        checks.append(
            edge(
                runs,
                f"python-binding-{build}",
                f"cpp-{build}",
                "sdk_binding_vs_standalone",
                EXACT,
                binary32_right=True,
            )
        )
        if build != PORTABLE:
            checks.append(
                edge(
                    runs,
                    f"cpp-{build}",
                    f"cpp-{PORTABLE}",
                    "standalone_variant_vs_portable",
                    BUILD_TOLERANCE,
                )
            )
            checks.append(
                edge(
                    runs,
                    f"python-binding-{build}",
                    f"python-binding-{PORTABLE}",
                    "sdk_variant_vs_portable",
                    EXACT,
                )
            )
    return checks


# --------------------------------------------------------------------------- campaign


def sdk_run(
    planned: dict,
    result: dict,
    runtime: dict,
    build: str | None,
    fit: np.ndarray,
    evaluate: np.ndarray,
    case_id: str,
) -> dict:
    calls = [(entry["call"], entry["raw_f64le_sha256"]) for entry in result["inputs"]]
    # The SDK fits on the calibration rows only, then transforms either the
    # held-out rows or the stacked calibration and held-out rows. The compared
    # transforms act on each row independently of the others.
    stacked = digest(np.vstack([fit, evaluate]))
    if (
        calls[0] != ("fit", digest(fit))
        or not calls[1:]
        or any(
            call != "transform" or sha not in {digest(evaluate), stacked}
            for call, sha in calls[1:]
        )
    ):
        raise ValueError(f"{case_id}/{planned['id']}: SDK estimator inputs differ")
    run = {
        **planned,
        "mode": "in-n4a",
        "runtime": {
            **runtime,
            "route": result["route"],
            "elapsed_ms": result["elapsed_ms"],
            "timing_scope": WORKER_SCOPE,
            "effective_input_raw_f64le_sha256": {
                "x_fit": digest(fit),
                "x_evaluate": digest(evaluate),
            },
            "estimator_calls": result["inputs"],
        },
        "outputs": [result["output"]],
    }
    if build is not None:
        run["id"] = f"python-binding-{build}"
        run["runtime"].update(build_profile=build, backend_dispatch="not traced")
    return run


def campaign(args) -> int:
    builds, eligible = documented_builds(args)
    profiles = cohort()
    if args.method:
        profiles = [profile for profile in profiles if profile.method in args.method]
    args.out.mkdir(parents=True)
    work = args.out / "work"
    work.mkdir()
    cases, skipped = [], []
    for profile in profiles:
        routes = [PRESETS[key] for key in eligible.get(profile.method, [])]
        if PORTABLE not in routes:
            skipped.append(
                {
                    "method": profile.method,
                    "variant": profile.variant,
                    "status": "no_documented_portable_build",
                }
            )
            continue
        for scenario in SCENARIOS[:3]:
            case_id = path_key(f"{scenario.id}-{profile.variant}")
            inputs = materialize(scenario, profile)
            cases.append(
                {"profile": profile, "id": case_id, "inputs": inputs, "builds": routes}
            )

    planned = {}
    items: dict[str, list[dict]] = {build: [] for build in PRESETS.values()}
    for case in cases:
        reference, binding = case["profile"].alternatives()
        planned[case["id"], case["profile"].method] = (reference, binding)
        items[PORTABLE].append(
            {
                "scenario": case["id"],
                "inputs": case["inputs"],
                "recipe": reference["recipe"],
            }
        )
        for build in case["builds"]:
            items[build].append(
                {
                    "scenario": case["id"],
                    "inputs": case["inputs"],
                    "recipe": binding["recipe"],
                }
            )
    sdk = run_workers(work, "sdk", builds, items, args, parallel=False)

    by_method: dict[str, list[dict]] = {}
    for case in cases:
        profile, inputs = case["profile"], case["inputs"]
        fit, evaluate = arrays(inputs)
        reference, binding = planned[case["id"], profile.method]
        runs = {}
        # The portable worker ran this case's reference recipe immediately
        # before its binding recipe.
        result = next(sdk[PORTABLE]["results"])
        runtime = {
            key: value
            for key, value in sdk[PORTABLE]["runtime"].items()
            if key not in NATIVE_RUNTIME
        }
        run = sdk_run(
            reference,
            result,
            {**runtime, **profile.reference_versions},
            None,
            fit,
            evaluate,
            case["id"],
        )
        runs[run["id"]] = run
        for build in case["builds"]:
            result = next(sdk[build]["results"])
            run = sdk_run(
                binding, result, sdk[build]["runtime"], build, fit, evaluate, case["id"]
            )
            runs[run["id"]] = run
        for build in case["builds"]:
            run = direct_run(builds[build], profile, inputs, args)
            runs[run["id"]] = run
        runs["python-reference-direct"] = reference_run(profile, inputs)
        runs["javascript-binding"] = wasm_run(profile, inputs, case["id"], work, args)
        reference_tolerance = (
            BUILD_TOLERANCE if profile.method == "preprocessing.scaling.normalize" else REFERENCE_TOLERANCE
        )
        checks = comparisons(runs, case["builds"], reference_tolerance)
        by_method.setdefault(profile.method, []).append(
            {
                "id": case["id"],
                "inputs": inputs,
                "runs": list(runs.values()),
                "comparisons": checks,
            }
        )
        failed = [check for check in checks if check["status"] != "pass"]
        print(
            f"{profile.method} {case['id']}: {len(checks) - len(failed)}/{len(checks)} pass",
            file=sys.stderr,
        )

    evidence = args.out / "evidence"
    evidence.mkdir()
    for method, method_cases in by_method.items():
        collect(
            {"method_id": method, "cases": method_cases},
            "transform",
            evidence / method,
            args.core_sdk,
            args.node,
            language_nodes={"JavaScript": "0"},
        )
    replays = replay_archives(evidence, by_method, builds, work, args)
    return summarize(args, by_method, builds, eligible, skipped, replays, sdk)


def replay_archives(
    evidence: Path, by_method: dict, builds: dict, work: Path, args
) -> list:
    """Reopen every sealed SDK archive and rerun it with its own execution profile."""
    python_items: dict[str, list[dict]] = {build: [] for build in PRESETS.values()}
    expected, receipts = [], []
    for method, cases in by_method.items():
        index = json.loads((evidence / method / "comparison-index.json").read_bytes())
        for case, indexed in zip(cases, index["cases"], strict=True):
            datasets = set()
            for run, recorded in zip(case["runs"], indexed["runs"], strict=True):
                if run["mode"] != "in-n4a":
                    continue
                archive = evidence / method / recorded["archive"]
                if run["recipe"]["language"] == "JavaScript":
                    response = subprocess.run(
                        [
                            args.node,
                            str(REPLAY),
                            "--core-sdk",
                            str(args.core_sdk),
                            "--methods-sdk",
                            str(args.methods_sdk),
                            "--archive",
                            str(archive),
                            "--tolerance",
                            "0",
                            "--operation",
                            "transform",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=600,
                    )
                    if response.returncode:
                        raise ValueError(
                            f"{archive}: WASM replay failed {response.stderr}"
                        )
                    replayed = json.loads(response.stdout)
                    (check,) = replayed["comparisons"]
                    datasets.add(replayed["datasetSha256"])
                    receipts.append(
                        {
                            "archive": str(archive.relative_to(evidence)),
                            "archive_sha256": replayed["sourceArchiveSha256"],
                            "runtime": "Core WASM",
                            "max_abs_error": check["maxAbsoluteDifference"],
                            "status": "pass" if check["passed"] else "fail",
                        }
                    )
                    continue
                build = run["runtime"].get("build_profile", PORTABLE)
                python_items[build].append({"archive": str(archive)})
                expected.append((build, archive, run))
            if len(datasets) > 1:
                raise ValueError(f"{case['id']}: archived datasets differ")
    # Replays are untimed, so the builds run concurrently.
    replayed = run_workers(work, "replay", builds, python_items, args, parallel=True)
    dataset_by_case: dict[tuple[str, str], str] = {}
    for build, archive, run in expected:
        result = next(replayed[build]["results"])
        if (
            result["saved_runtime"] != run["runtime"]
            or result["saved_outputs"] != run["outputs"]
        ):
            raise ValueError(
                f"{archive}: reopened archive differs from the measured run"
            )
        key = (archive.parent.parent.name, archive.parent.name)
        if (
            dataset_by_case.setdefault(key, result["dataset_sha256"])
            != result["dataset_sha256"]
        ):
            raise ValueError(f"{archive}: archived datasets differ within the case")
        (saved,) = result["saved_outputs"]
        same = (
            result["output"]["sample_ids"] == saved["sample_ids"]
            and result["output"]["axis"] == saved["axis"]
            and np.array_equal(result["output"]["values"], saved["values"])
        )
        receipts.append(
            {
                "archive": str(archive.relative_to(archive.parents[2])),
                "archive_sha256": result["archive_sha256"],
                "runtime": f"Python SDK {build}",
                "max_abs_error": float(
                    np.max(
                        np.abs(np.subtract(result["output"]["values"], saved["values"]))
                    )
                ),
                "status": "pass" if same else "fail",
            }
        )
    return receipts


def summarize(args, by_method, builds, eligible, skipped, replays, sdk) -> int:
    checks = [
        check
        for cases in by_method.values()
        for case in cases
        for check in case["comparisons"]
    ]
    runs = [
        run for cases in by_method.values() for case in cases for run in case["runs"]
    ]
    node = subprocess.check_output([args.node, "--version"], text=True).strip()
    summary = {
        "schema_version": 1,
        "profile": "matched-spectral-transform-routes-v1",
        "revision": args.revision,
        "host": execution_host(),
        "environment": {
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit_learn": version("scikit-learn"),
            "python_sdk": {
                key: value
                for key, value in sdk[PORTABLE]["runtime"].items()
                if key.startswith(("sdk", "engine", "entrypoint"))
            },
            "node": node,
            "core_sdk_module": str(args.core_sdk),
            "core_sdk_module_sha256": file_sha(args.core_sdk),
            "methods_wasm_module": str(args.methods_sdk),
            "methods_wasm_sha256": file_sha(args.methods_sdk.with_name("n4m.wasm")),
            "cpu_evidence_sha256": file_sha(args.cpu_evidence),
            "builds": {
                preset: {
                    "library": str(build["library_path"]),
                    "probe": str(build["probe"]),
                    **{
                        key: build["metadata"][key]
                        for key in (
                            "library_sha256",
                            "native_probe_sha256",
                            "build_capabilities",
                            "library_version",
                            "linked_libraries",
                            "effective_threads",
                        )
                    },
                }
                for preset, build in builds.items()
            },
            "qualification_source_sha256": file_sha(Path(__file__)),
        },
        "methods": {
            method: {
                "cases": [case["id"] for case in cases],
                "eligible_builds": [PRESETS[key] for key in eligible.get(method, [])],
                "reference": sorted(
                    {
                        run["recipe"]["pipeline"][0]["operator"]
                        for case in cases
                        for run in case["runs"]
                        if run["id"] == "python-reference-direct"
                    }
                ),
            }
            for method, cases in by_method.items()
        },
        "counts": {
            "methods": len(by_method),
            "cases": sum(len(cases) for cases in by_method.values()),
            "runs": len(runs),
            "sdk_archives": sum(run["mode"] == "in-n4a" for run in runs),
            "direct_operands": sum(run["mode"] == "out-n4a" for run in runs),
            "comparisons": Counter(check["status"] for check in checks),
            "comparisons_by_kind": {
                kind: dict(
                    Counter(c["status"] for c in checks if c["comparison_kind"] == kind)
                )
                for kind in sorted({c["comparison_kind"] for c in checks})
            },
            "replays": Counter(receipt["status"] for receipt in replays),
        },
        "max_abs_error_by_kind": {
            kind: max(
                c["max_abs_error"] for c in checks if c["comparison_kind"] == kind
            )
            for kind in sorted({c["comparison_kind"] for c in checks})
        },
        "failures": [
            {"case": case["id"], **check}
            for cases in by_method.values()
            for case in cases
            for check in case["comparisons"]
            if check["status"] != "pass"
        ],
        "skipped": skipped,
        "omissions": OMISSIONS,
        "replays": replays,
    }
    write_json(args.out / "summary.json", summary)
    print(
        json.dumps(
            {key: summary[key] for key in ("counts", "max_abs_error_by_kind")}, indent=2
        )
    )
    failed = summary["failures"] or any(r["status"] != "pass" for r in replays)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--build-root", type=Path, help="CMake build root with CPU presets"
    )
    parser.add_argument(
        "--cpu-evidence",
        type=Path,
        help="Documented spectral-cpu-variants-evidence-v1.json for the builds",
    )
    parser.add_argument("--revision", help="Methods revision embedded in every binary")
    parser.add_argument("--core-sdk", type=Path, help="Core JS SDK entry module")
    parser.add_argument(
        "--methods-sdk", type=Path, help="Methods WASM SDK entry module"
    )
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--method", action="append", help="Restrict to these catalog IDs"
    )
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    required = (
        "out",
        "build_root",
        "cpu_evidence",
        "revision",
        "core_sdk",
        "methods_sdk",
    )
    missing = [
        f"--{name.replace('_', '-')}"
        for name in required
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"Missing {', '.join(missing)}")
    args.core_sdk, args.methods_sdk = (
        args.core_sdk.resolve(),
        args.methods_sdk.resolve(),
    )
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
