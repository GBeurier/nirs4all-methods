# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Re-time preprocessing operations with paired warm clocks on the frozen fixtures."""

import argparse
import gzip
import json
import math
import os
import platform
import shutil
import subprocess
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from select import select
from statistics import mean, median
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from n4m._ffi import library_path
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.augmentation_timing import pinned_cpu
from benchmarks.cross_binding.category_timing_receipts import SCHEMA
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    timing_reference,
)
from benchmarks.cross_binding.pipeline_qualification import ENCODER_KINDS
from benchmarks.cross_binding.profile_sdk_operator_timing import (
    Clock,
    _arm_specs,
    instrumented,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
    ASTROPY_RAW_ABSORBANCE,
)
from benchmarks.cross_binding.remeasure_cli_pairs import (
    CLI_REFERENCE_LIMITS,
    digest,
    scope_key,
    timing_pair,
)
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures, replay
from benchmarks.cross_binding.run_anchored_spectral_fixtures import native_transform
from benchmarks.cross_binding.run_domain_transform_qualification import (
    AXIS_CONVERSION,
    ENCODING,
    EXTERNAL,
    PAIRED,
    aligned_values,
    domain_estimator,
    native_encoding_params,
)
from benchmarks.cross_binding.run_reference_transform_fixtures import (
    MethodsResampler,
    Resampler,
    SpectraTransformerMixin,
    matrix,
    operands,
)
from benchmarks.cross_binding.run_transform_qualification import (
    POSITIONAL_OUTPUT_UNITS,
    PYBASELINES_METHODS,
    TIMING_SPECTRAL_REFERENCES,
    Float64Transformer,
    positional_output,
    spectra,
    transform_estimator,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    OperatorProbeSession,
    probe_transform,
    transform_symbol,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    BEADS_PARAMS,
    BEADS_TIMING_SCOPE,
    BEADS_TOOLBOX_SHA256,
    BEADS_TOOLBOX_VERSION,
)
from benchmarks.cross_binding.validation_limits import BEADS_ID

PIPELINE_SCOPE = "Public Python SDK recipe run, including SDK orchestration and ordered output capture"
SDK_OPERATOR_SCOPE = (
    "Matched outermost calls on each declared estimator inside the public Python SDK recipe. "
    "Includes binding marshalling within estimator calls."
)
FIT_SCOPE = "Fit the configured operator on calibration and transform held-out spectra"
APPLICATION_SCOPE = "Transform held-out spectra with configured stateless operator"
EXCLUSIONS = " on prepared inputs. Excludes estimator construction, transport and output capture."
# One reference decision per method for both modes. A CLI timing baseline that
# replaces the archived reference cannot replace the archived SDK recipe node.
SDK_REFERENCE_LIMITS = {
    **CLI_REFERENCE_LIMITS,
    **{
        method: (
            "The SDK runs the archived qualification reference node. "
            f"The CLI ratio uses the declared timing baseline {route}."
        )
        for method, route in TIMING_SPECTRAL_REFERENCES.items()
    },
}
SPEC_DAL = "specdal.operator.jump_correct"
WHITE_DARK = "sklearn.preprocessing.MinMaxScaler (white and dark reference rows)"


def receipt(trials, scope):
    clocks = {
        arm: {
            "warmup_ms": [ms for _, ms in rows[:WARMUPS]],
            "samples_ms": [ms for _, ms in rows[WARMUPS:]],
        }
        for arm, rows in trials.items()
    }
    return {
        "scope": scope,
        "samples": len(next(iter(clocks.values()))["samples_ms"]),
        "clock_samples": clocks,
        **{f"{arm}_ms": median(values["samples_ms"]) for arm, values in clocks.items()},
    }


def package_versions(*packages):
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result


def prepared_spectral(inputs, recipe):
    """Prepare arrays and a fresh estimator factory outside the paired clocks."""
    node, observer = recipe["pipeline"]
    fit, query = inputs["fit"], inputs["evaluate"]
    train, x = matrix(fit), matrix(query)
    y = np.asarray(fit.get("y", np.arange(len(train))), dtype=np.float32)
    train_axis, query_axis = np.asarray(fit["axis"]), np.asarray(query["axis"])
    kind = observer.get("params", {}).get("output", True)

    def estimator():
        return transform_estimator(node["operator"], node["params"])

    prototype = estimator()
    orient = False
    stateless = (
        isinstance(prototype, FunctionTransformer) and node["operator"] != WHITE_DARK
    )
    if node["operator"] in PYBASELINES_METHODS:
        from pybaselines import Baseline

        def estimator():
            return getattr(Baseline(), PYBASELINES_METHODS[node["operator"]])

        def calculate(estimate_baseline):
            return np.array(
                [row - estimate_baseline(row, **node["params"])[0] for row in x]
            )
    elif node["operator"] == SPEC_DAL:
        from pandas import Series
        from specdal.operator import jump_correct

        params = node["params"]
        stateless = True

        def estimator():
            # Specdal mutates the argument even on a repeated call.
            return [Series(row.copy(), index=params["axis_nm"]) for row in x]

        def calculate(series):
            return [
                jump_correct(row, params["splices"], params["reference_segment"])
                for row in series
            ]
    elif isinstance(prototype, MethodsResampler):

        def calculate(model):
            model.fit(train, y, axis=train_axis)
            return model.transform(x)
    elif isinstance(prototype, Resampler):

        def calculate(model):
            model.fit(train, y, wavelengths=train_axis)
            return model.transform(x)
    elif isinstance(prototype, SpectraTransformerMixin):
        if fit["axis_unit"] != query["axis_unit"] or not np.array_equal(
            train_axis, query_axis
        ):
            raise ValueError("The reference requires one shared spectral axis")

        def calculate(model):
            model.fit(train, y, wavelengths=train_axis)
            return model.transform(x, wavelengths=query_axis)
    elif isinstance(prototype, FunctionTransformer):
        if (
            prototype.validate
            or prototype.accept_sparse
            or prototype.check_inverse
            and prototype.inverse_func
        ):
            raise ValueError("The reference wrapper has additional transform work")

        def calculate(model):
            return model.func(x, **(model.kw_args or {}))
    else:
        orient = kind == "component_scores"

        def calculate(model):
            model.fit(train, y)
            values = model.transform(x)
            return (model, values) if orient else values

    def capture(values):
        if orient:
            model, values = values
            scores = model.transform(train)
            peaks = scores[
                np.argmax(np.abs(scores), axis=0), np.arange(scores.shape[1])
            ]
            values = values * np.copysign(1, peaks)
        values = np.asarray(values, dtype=query.get("x_dtype", "float32"))
        if kind in POSITIONAL_OUTPUT_UNITS:
            return positional_output(kind, query["sample_ids"], values)
        axis = node["params"].get("target_wavelengths", query["axis"])
        result = spectra(
            query["sample_ids"],
            axis,
            values,
            "Declared fixture and transform output axis",
        )
        result["axis_unit"] = query["axis_unit"]
        return result

    return stateless, estimator, calculate, capture


def reference_trials(estimator, calculate, capture, repeats):
    elapsed = 0
    values = None
    for _ in range(repeats):
        model = estimator()
        started = perf_counter_ns()
        values = calculate(model)
        elapsed += perf_counter_ns() - started
    result = capture(values)
    return result, elapsed / repeats / 1e6


def cli_trials(
    args, scope, operations, *, call, reference, runtime, boundary, set_repeats
):
    pilot = paired_trials(operations, 3)
    fastest, slowest = sorted(
        median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
    )
    repeats = max(1, min(32, math.ceil(1 / fastest), math.floor(20 / slowest)))
    set_repeats(repeats)
    trials = paired_trials(operations, args.samples)
    pair = timing_pair(scope, trials, operation=boundary, warmups=WARMUPS)
    return {
        "method": scope["method"],
        **pair,
        **receipt(trials, boundary),
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_threads": 1,
        "native_call": call,
        "native_revision": args.revision,
        "native_version": args.version,
        "native_library_sha256": args.library_sha256,
        "native_executable_sha256": args.probe_sha256,
        "reference_call": reference,
        "reference_runtime": runtime,
    }


def domain_cli(args, scope, inputs, recipes):
    method = scope["method"]
    binding, reference = (
        recipes[arm]["pipeline"][0] for arm in ("methods", "reference")
    )
    profile = binding["controller"]
    if profile != reference["controller"]:
        raise ValueError("The paired recipes use different controller inputs")
    fit, query = inputs["fit"], inputs["evaluate"]
    train, x = matrix(fit), matrix(query)
    params = binding["params"]
    axis = target = target_domain = evaluation_target = None
    calibration_orientation = False
    if profile == PAIRED:
        target_domain = aligned_values(fit["sample_ids"], inputs["target_domain"], "x")

        def calculate(estimator):
            return estimator.fit(train, X_target=target_domain).transform(x)
    elif profile == EXTERNAL:
        d_fit = aligned_values(fit["sample_ids"], inputs["calibration_d"], "values")
        d_all = aligned_values(
            fit["sample_ids"] + query["sample_ids"], inputs["all_d"], "values"
        )
        if not np.array_equal(d_all[: len(train)], d_fit):
            raise ValueError("Calibration rows changed their measured d")
        d_eval = d_all[len(train) :]
        target = np.asarray(d_fit).reshape(len(train), -1)
        evaluation_target = np.asarray(d_eval).reshape(len(x), -1)

        def calculate(estimator):
            return estimator.fit(train, d_fit).transform_with_d(x, d_eval)
    elif profile == AXIS_CONVERSION:
        axis = np.asarray(fit["axis"])

        def calculate(estimator):
            return estimator.fit(train, axis=axis).transform(x)
    elif profile == ENCODING:
        kind = ENCODER_KINDS[binding["operator"]]
        params = native_encoding_params(kind, params)
        calibration_orientation = kind == 0

        def calculate(estimator):
            return estimator.fit(train).transform(x)
    else:
        raise ValueError(f"Unknown paired transform controller {profile}")

    def orient(values, calibration):
        peaks = calibration[
            np.argmax(np.abs(calibration), axis=0), np.arange(calibration.shape[1])
        ]
        return values * np.copysign(1, peaks)

    def capture(values, fitted_axis=None):
        values = np.asarray(values, dtype=np.float32)
        if profile == ENCODING:
            return positional_output("component_scores", query["sample_ids"], values)
        output = {
            "name": "spectra",
            "sample_ids": query["sample_ids"],
            "axis": query["axis"],
            "axis_unit": query["axis_unit"],
            "shape": list(values.shape),
            "values": values.tolist(),
            "dtype": "float32",
        }
        if fitted_axis is not None:
            fitted_axis = np.asarray(fitted_axis).ravel()
            output.update(
                axis=[float(f"{value:.12g}") for value in fitted_axis],
                axis_unit=params["target_unit"],
                raw_fitted_axis=fitted_axis.tolist(),
            )
        return output

    def native_projection(evaluate, **kwargs):
        return probe_transform(
            args.probe,
            args.library,
            args.revision,
            args.version,
            method,
            params,
            train,
            evaluate,
            target,
            axis,
            profile == AXIS_CONVERSION,
            evaluation_target=evaluation_target,
            target_domain=target_domain,
            threads=1,
            **kwargs,
        )[0]

    calibration = native_projection(train) if calibration_orientation else None
    repeats = 1

    def set_repeats(count):
        nonlocal repeats
        repeats = count

    def native_trial():
        samples = []
        values = native_projection(
            x, operator_trials=repeats, operator_measurements=samples, session=session
        )
        if len(samples) != repeats:
            raise ValueError(
                "The native domain operation did not report every repeated clock"
            )
        if calibration_orientation:
            values = orient(values, calibration)
        output = capture(*values) if profile == AXIS_CONVERSION else capture(values)
        return output, mean(samples)

    def reference_trial():
        elapsed = 0
        for _ in range(repeats):
            estimator = domain_estimator(reference, profile)
            started = perf_counter_ns()
            values = calculate(estimator)
            elapsed += perf_counter_ns() - started
        if calibration_orientation:
            values = orient(values, estimator.transform(train))
        fitted_axis = (
            estimator.fit_result_["axis"] if profile == AXIS_CONVERSION else None
        )
        return capture(values, fitted_axis), elapsed / repeats / 1e6

    with OperatorProbeSession(env=args.build["env"]) as session:
        return cli_trials(
            args,
            scope,
            {"native": native_trial, "reference": reference_trial},
            call=transform_symbol(
                method, {"y_eval": d_eval} if profile == EXTERNAL else {}
            ),
            reference=reference["operator"],
            runtime=args.reference_runtime,
            boundary=FIT_SCOPE + EXCLUSIONS,
            set_repeats=set_repeats,
        )


@contextmanager
def octave_beads_clock(args, query):
    if not args.octave or not args.beads_toolbox:
        raise ValueError(
            "The BEADS operation clock requires octave-cli and the authors' toolbox ZIP"
        )
    if sha256(args.beads_toolbox.read_bytes()).hexdigest() != BEADS_TOOLBOX_SHA256:
        raise ValueError("The authors' BEADS toolbox source SHA-256 differs")
    drivers = Path(__file__).with_name("qualification_drivers").resolve()
    with TemporaryDirectory() as work, TemporaryFile() as errors:
        root = Path(work)
        with ZipFile(args.beads_toolbox) as archive:
            (root / "beads.m").write_bytes(archive.read("BEADS_toolbox/beads.m"))
        query_path = root / "query.bin"
        request = root / "request.json"
        x = matrix(query)
        query_path.write_bytes(x.astype("<f8", copy=False).tobytes())
        request.write_text(
            json.dumps({"input_path": str(query_path), "shape": x.shape})
        )
        command = [
            str(args.octave),
            "--quiet",
            "--norc",
            "--no-history",
            "--eval",
            'octave_reference("beads-warm-session", getenv("N4M_TIMING_REQUEST"), "")',
        ]
        env = {
            **os.environ,
            "OCTAVE_PATH": os.pathsep.join(map(str, (drivers, root))),
            "N4M_TIMING_REQUEST": str(request),
        }
        with subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        ) as process:
            runtime = {
                "BEADS toolbox": BEADS_TOOLBOX_VERSION,
                "toolbox_sha256": BEADS_TOOLBOX_SHA256,
            }

            def measure(repeats):
                process.stdin.write(f"{repeats:04d}")
                process.stdin.flush()
                if not select([process.stdout], [], [], 60)[0]:
                    raise TimeoutError(
                        "The persistent BEADS operation did not return a clock"
                    )
                payload = process.stdout.readline()
                if not payload:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace").strip())
                observed = json.loads(payload)
                samples = np.atleast_1d(observed["clock_ms"])
                if len(samples) != repeats:
                    raise ValueError(
                        "The reference BEADS operation did not report every repeated clock"
                    )
                runtime["Octave"] = observed["version"]
                values = np.asarray(observed["values"], dtype=query["x_dtype"])
                output = spectra(
                    query["sample_ids"],
                    query["axis"],
                    values,
                    "Declared fixture and transform output axis",
                )
                output["axis_unit"] = query["axis_unit"]
                return output, mean(samples)

            try:
                yield measure, runtime
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def beads_cli(args, scope, fixture):
    root, case = fixture
    routes = {route["route"]: route for route in case["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    recipes = {
        arm: read_record(root, routes[arm]["recipe"])
        for arm in ("methods", "reference")
    }
    reference = recipes["reference"]["pipeline"][0]["operator"]
    if (
        reference != "BEADS toolbox.beads"
        or recipes["methods"]["pipeline"][0]["params"] != BEADS_PARAMS
    ):
        raise ValueError(
            "The recipes do not declare the archived authors' BEADS settings"
        )
    repeats = 1

    def set_repeats(count):
        nonlocal repeats
        repeats = count

    def native():
        samples = []
        output, _ = native_transform(
            case,
            inputs,
            recipes["methods"],
            {
                **args.build,
                "operator_trials": repeats,
                "operator_measurements": samples,
                "operator_session": session,
            },
            direct_only=True,
        )
        if len(samples) != repeats:
            raise ValueError(
                "The native BEADS operation did not report every repeated clock"
            )
        return output, mean(samples)

    with (
        OperatorProbeSession(env=args.build["env"], include_fit=False) as session,
        octave_beads_clock(args, inputs["evaluate"]) as (reference_trial, runtime),
    ):
        return cli_trials(
            args,
            scope,
            {"native": native, "reference": lambda: reference_trial(repeats)},
            call="n4m_estimator_transform",
            reference=reference,
            runtime=runtime,
            boundary=BEADS_TIMING_SCOPE + EXCLUSIONS,
            set_repeats=set_repeats,
        )


def cli_case(args, scope, fixture):
    root, case = fixture
    method = scope["method"]
    if method == BEADS_ID:
        return beads_cli(args, scope, fixture)
    routes = {route["route"]: route for route in case["routes"]}
    binding = read_record(root, routes["methods"]["recipe"])
    if binding["pipeline"][0].get("controller"):
        reference = read_record(root, routes["reference"]["recipe"])
        inputs = read_record(root, routes["methods"]["dataset"])
        return domain_cli(
            args, scope, inputs, {"methods": binding, "reference": reference}
        )
    inputs, recipes = operands(case, root)
    archived = deepcopy(recipes["reference"])
    node = recipes["reference"]["pipeline"][0]
    if reference_route := TIMING_SPECTRAL_REFERENCES.get(method):
        node["operator"] = reference_route
    stateless, estimator, calculate, capture = prepared_spectral(
        inputs, recipes["reference"]
    )
    repeats = 1

    def set_repeats(count):
        nonlocal repeats
        repeats = count

    def native():
        samples = []
        output, _ = native_transform(
            case,
            inputs,
            recipes["methods"],
            {
                **args.build,
                "operator_trials": repeats,
                "operator_measurements": samples,
                "operator_session": session,
            },
            direct_only=True,
        )
        if len(samples) != repeats:
            raise ValueError("The native operation did not report every repeated clock")
        return output, mean(samples)

    with OperatorProbeSession(
        env=args.build["env"], include_fit=not stateless
    ) as session:
        pair = cli_trials(
            args,
            scope,
            {
                "native": native,
                "reference": lambda: reference_trials(
                    estimator, calculate, capture, repeats
                ),
            },
            call=(
                "n4m_estimator_transform"
                if stateless
                else "n4m_estimator_fit + n4m_estimator_transform"
            ),
            reference=node["operator"],
            runtime=args.reference_runtime,
            boundary=(
                "Fit on declared white and dark references and transform held-out spectra"
                if node["operator"] == WHITE_DARK
                else APPLICATION_SCOPE
                if stateless
                else FIT_SCOPE
            )
            + EXCLUSIONS,
            set_repeats=set_repeats,
        )
    if reference_route:
        pair["reference_route"] = reference_route
        # Clock the archived public call once on the same prepared inputs.
        _, public_estimator, public_calculate, public_capture = prepared_spectral(inputs, archived)
        public_output, public_ms = reference_trials(public_estimator, public_calculate, public_capture, 1)
        if digest(public_output) != pair["reference_output"]:
            raise ValueError("The timing baseline does not reproduce the archived reference output")
        pair["timing_reference"] = timing_reference(
            reference_route, archived["pipeline"][0]["operator"], pair["reference_output"], public_ms
        )
    return pair


def sdk_operator_trials(scope, case, inputs, recipes, run, samples):
    """Require the same sequence of fitted/operator calls on both SDK arms."""
    if limit := SDK_REFERENCE_LIMITS.get(scope["method"]):
        raise ValueError(limit)
    _, specs = _arm_specs(
        scope["method"], case["operation"], scope["scenario"], inputs, recipes
    )
    if any(spec["kind"] != "estimator" for spec in specs.values()):
        raise ValueError("The pair has different standalone SDK operator boundaries")
    signature = {}

    def observe(arm):
        clock = Clock()
        Float64Transformer.input_digests = []
        try:
            with instrumented(clock, specs[arm]):
                _, wall = run(arm)
            input_digests = Float64Transformer.input_digests
        finally:
            Float64Transformer.input_digests = None
        operator = {
            name: rows
            for name, rows in clock.calls.items()
            if name.startswith("operator.")
        }
        if (
            not operator
            or clock.spawned
            or clock.precomputed
            or len(clock.calls["nirs4all.run"]) != 1
        ):
            raise ValueError(
                f"{arm}: the expected SDK estimator calls were not observable"
            )
        observed = {
            "calls": {
                name: [shape for _, shape in rows] for name, rows in operator.items()
            },
            "binary64_inputs": input_digests,
        }
        if signature.setdefault(arm, observed) != observed:
            raise ValueError(
                f"{arm}: SDK operator inputs or call pattern vary between trials"
            )
        return wall, sum(elapsed for rows in operator.values() for elapsed, _ in rows)

    trials = paired_trials(
        {arm: lambda arm=arm: observe(arm) for arm in recipes}, samples
    )
    if signature["binding"] != signature["reference"]:
        raise ValueError(
            "SDK estimators made different calls or received different binary64 arrays"
        )
    return {
        "operator": receipt(trials, SDK_OPERATOR_SCOPE),
        # The pipeline clocks of the same SDK runs.
        "pipeline": receipt(
            {arm: [(None, wall) for wall, _ in rows] for arm, rows in trials.items()},
            PIPELINE_SCOPE,
        ),
        "shared_ms": mean(
            wall - elapsed
            for rows in trials.values()
            for wall, elapsed in rows[WARMUPS:]
        ),
        "call_signature": signature["binding"],
    }


def sdk_envelope(recipe):
    """Keep the declared SDK work outside the tested operator."""
    first, *suffix = recipe["pipeline"]
    return {
        **recipe,
        "pipeline": [
            {
                key: value
                for key, value in first.items()
                if key not in {"operator", "params"}
            },
            *suffix,
        ],
    }


def sdk_case(args, scope, fixture, pair):
    if not pair:
        raise ValueError(
            "No archived paired public SDK recipes for the canonical comparison"
        )
    if scope["method"] == BEADS_ID:
        raise ValueError(
            "The archived Octave binding recipe also runs a terminal ridge regressor. "
            "The authors' recipe only transforms spectra."
        )
    root, case = fixture
    routes = {route["route"]: route for route in case["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    recipes = {
        arm: read_record(root, routes[route]["recipe"])
        for arm, route in (("binding", "methods"), ("reference", "reference"))
    }
    if {recipe["language"].casefold() for recipe in recipes.values()} != {"python"}:
        raise ValueError(
            "The archived pair requires its same-language non-Python SDK driver"
        )
    if sdk_envelope(recipes["binding"]) != sdk_envelope(recipes["reference"]):
        raise ValueError("The archived pipelines differ outside the tested operator")
    reference = recipes["reference"]["pipeline"][0]
    if scope["method"] == "preprocessing.signal_conversion.to_absorbance" and (
        reference["operator"] == ASTROPY_RAW_ABSORBANCE
    ):
        # The canonical route declares the Methods floor. Stock Dex is a
        # separate third-party observation when transmittance reaches that floor.
        reference["operator"] = ASTROPY_FLOORED_ABSORBANCE
    elif scope["method"] == "preprocessing.feature_selection.spectral_encoding":
        # Replay the controller name and kind used by the campaign projection.
        kind = {
            "numpy.linalg.svd (LVSE)": "lvse",
            "sklearn.decomposition.NMF (GCU)": "gcu",
        }.get(reference["operator"])
        if kind:
            reference.update(
                operator="spectral_encoding_reference",
                params={"kind": kind, **reference["params"]},
            )
    runs = {run["id"]: run for run in scope["runs"] if run["mode"] == "sdk"}
    executed = {}

    def run(arm):
        output, result, elapsed = replay(
            scope["scenario"],
            scope["method"],
            case["operation"],
            inputs,
            deepcopy(recipes[arm]),
        )
        execution = result["sdk_execution"]
        archived = runs[pair[arm]]
        if (
            execution["entry_point"] != archived["entry_point"]
            or execution["recipe_format"] != "json"
        ):
            raise ValueError(
                f"{arm}: the SDK used a different public recipe entry point"
            )
        actual = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(output),
        }
        if actual["recipe_sha256"] != execution["recipe_sha256"] or (
            actual["recipe_sha256"] != archived["recipe_sha256"]
        ):
            raise ValueError(
                f"{arm}: the executed SDK recipe SHA-256 differs from the archive"
            )
        if actual["output_sha256"] != archived["output_sha256"]:
            raise ValueError(f"{arm}: the SDK result SHA-256 differs from the archive")
        executed[arm] = actual
        return None, elapsed

    result = {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "executed": executed,
        "runtime": args.sdk_runtime,
    }
    limit = SDK_REFERENCE_LIMITS.get(scope["method"])
    if args.sdk_operators and not limit:
        try:
            result.update(
                sdk_operator_trials(scope, case, inputs, recipes, run, args.sdk_samples)
            )
        except (ValueError, RuntimeError) as error:
            result["operator_exclusion"] = str(error)
    if "pipeline" not in result:
        trials = paired_trials(
            {arm: lambda arm=arm: run(arm) for arm in recipes}, args.sdk_samples
        )
        result["pipeline"] = receipt(trials, PIPELINE_SCOPE)
    if limit:
        result["pipeline"]["reference_limit"] = limit
    return result


def read(path):
    payload = path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def candidate_fixtures(manifests):
    found = defaultdict(list)
    for key, fixture in fixtures(manifests):
        if not key[0].startswith("preprocessing."):
            continue
        signature = tuple(
            route["recipe"]["sha256"]
            for route in fixture[1]["routes"]
            if route["route"] in {"methods", "reference"}
        )
        if not any(other == signature for other, _ in found[key]):
            found[key].append((signature, fixture))
    return {key: [fixture for _, fixture in rows] for key, rows in found.items()}


def attempt(scopes, candidates, collection, result, operation):
    for scope in scopes:
        errors = []
        for fixture in candidates.get(scope_key(scope), ()):
            try:
                result[collection].append(operation(scope, fixture))
            except (
                ArithmeticError,
                AttributeError,
                ImportError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                message = str(error).strip() or type(error).__name__
                if message not in errors:
                    errors.append(message)
            else:
                break
        else:
            result["excluded"].append(
                {
                    "method": scope["method"],
                    "fixture": scope["scenario"],
                    "fixture_sha256": scope["fixture_sha256"],
                    "mode": collection,
                    "reason": " / ".join(errors)
                    or "The frozen paired recipe manifest is unavailable",
                }
            )
        if (
            len(result[collection])
            + sum(e["mode"] == collection for e in result["excluded"])
        ) % 25 == 0:
            print(collection, len(result[collection]), "measured", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk-timings", "probe", "library", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--mode", choices=("cli", "sdk", "both"), default="both")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--sdk-samples", type=int, default=5)
    parser.add_argument("--sdk-operators", action="store_true")
    parser.add_argument("--octave", default=shutil.which("octave-cli"))
    parser.add_argument("--beads-toolbox", type=Path)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    if args.samples < 3 or args.sdk_samples < 3:
        parser.error("sample counts must be at least three")
    args.library_sha256 = sha256(args.library.read_bytes()).hexdigest()
    args.probe_sha256 = sha256(args.probe.read_bytes()).hexdigest()
    if Path(library_path()).resolve() != args.library.resolve():
        raise ValueError("Set N4M_LIB_PATH to the library used by the standalone probe")
    args.reference_runtime = {
        "python": platform.python_version(),
        **package_versions(
            "numpy",
            "scipy",
            "scikit-learn",
            "PyWavelets",
            "pybaselines",
            "specdal",
            "astropy",
            "pandas",
        ),
    }
    args.sdk_runtime = {
        **args.reference_runtime,
        **package_versions("nirs4all"),
        "native_library_sha256": args.library_sha256,
        "native_revision": args.revision,
        "cpu_affinity": [min(os.sched_getaffinity(0))],
    }
    args.build = {
        "probe": args.probe,
        "library_path": args.library,
        "env": os.environ.copy(),
        "metadata": {
            "library_revision": args.revision,
            "library_version": args.version,
            "effective_threads": 1,
        },
    }
    campaign = read(args.campaign)
    campaign_sha256 = sha256(args.campaign.read_bytes()).hexdigest()
    scopes = [
        scope
        for scope in campaign["scopes"]
        if scope["method"].startswith("preprocessing.")
        and (not args.method or scope["method"] in args.method)
    ]
    candidates = candidate_fixtures(args.manifest)
    sdk_manifest = read(args.sdk_timings)
    if sdk_manifest["campaign_sha256"] != campaign_sha256:
        raise ValueError("The archived SDK pairs name another campaign")
    sdk_pairs = {
        (row["method"], row["fixture"], row["fixture_sha256"]): row["pairs"][0]
        for row in sdk_manifest["cases"]
    }
    result = {
        "schema": SCHEMA,
        "category": "preprocessing",
        "campaign_sha256": campaign_sha256,
        "sdk_timings_sha256": sha256(args.sdk_timings.read_bytes()).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    with ExitStack() as stack:
        stack.enter_context(pinned_cpu())
        stack.enter_context(threadpool_limits(limits=1))
        if args.mode in ("cli", "both"):
            attempt(
                scopes,
                candidates,
                "cli",
                result,
                lambda scope, fixture: cli_case(args, scope, fixture),
            )
        if args.mode in ("sdk", "both"):
            attempt(
                scopes,
                candidates,
                "sdk",
                result,
                lambda scope, fixture: sdk_case(
                    args, scope, fixture, sdk_pairs.get(scope_key(scope))
                ),
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
