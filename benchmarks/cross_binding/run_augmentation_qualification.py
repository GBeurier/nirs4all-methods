# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare training-only sample augmentation in paired Python SDK recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m import roles
from n4m._ffi import library_path
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from nirs4all.operators.base.spectra_mixin import SpectraTransformerMixin
from sklearn.base import BaseEstimator, TransformerMixin

from benchmarks.cross_binding.augmentation_physical_references import (
    PHYSICAL_METHODS,
    physical_cases,
)
from benchmarks.cross_binding.augmentation_spline_reference import spline_smoothing
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    collect,
    read_archive,
    recipe_alternatives,
    write_json,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.run_transform_qualification import (
    UNIT,
    compare,
    runtime_versions,
    sdk_run_runtime,
    spectra,
)
from benchmarks.cross_binding.sdk_execution_attestation import (
    attesting,
    observe_sdk_run,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.spectral_live_evidence import (
    SPLINE_REFERENCE_PACKAGES,
    SPLINE_SMOOTHING,
    augmentation_cases,
)

CAPTURE = "qualification_capture_augmented_calibration"

# Reference operators whose SDK run is attested (``--attest``): label -> the third-party callables the pipeline must
# call. Each is the callable the claim table of the reference identity proof names for the same label.
ATTESTED_REFERENCES = {"scipy_reference.SplineSmoothing": ("scipy.interpolate.UnivariateSpline",)}

# The NumPy recipe uses the same explicit PCG64 seed and full-batch draw shape.
PROFILES = {
    "augmentation.noise.gaussian_noise": ("GaussianNoise", {"sigma": 0.19}),
    "augmentation.noise.hetero_noise": (
        "HeteroNoise",
        {"noise_base": 0.13, "noise_signal_dep": 0.07},
    ),
    "augmentation.noise.multiplicative_noise": (
        "MultiplicativeNoise",
        {"sigma_gain": 0.1},
    ),
    "augmentation.drift.path_length": (
        "PathLength",
        {"path_length_std": 0.5, "min_path_length": 0.9},
    ),
    "augmentation.drift.linear_drift": (
        "LinearDrift",
        {"offset_min": -0.2, "offset_max": 0.5, "slope_min": -0.13, "slope_max": 0.02},
    ),
    "augmentation.drift.poly_drift": (
        "PolyDrift",
        {"coeff_min": [-0.3, -0.7, 0.1, -0.2], "coeff_max": [0.2, -0.1, 0.5, 0.3]},
    ),
}


class AugmentationReference(TransformerMixin, BaseEstimator):
    """Match the named augmentation equation with NumPy's random generator."""

    def __init__(self, symbol, parameters):
        self.symbol = symbol
        self.parameters = parameters

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.compute(np.asarray(X, dtype=np.float64))

    def compute(self, X):
        """Compute the selected equation on a prepared binary64 matrix."""
        rows, cols = X.shape
        params = dict(self.parameters)
        rng = np.random.Generator(np.random.PCG64(params.pop("seed")))
        if self.symbol == "GaussianNoise":
            return X + params["sigma"] * X.std(
                axis=1, keepdims=True
            ) * rng.standard_normal(X.shape)
        if self.symbol == "HeteroNoise":
            sigma = params["noise_base"] + params["noise_signal_dep"] * np.abs(X)
            return X + sigma * rng.standard_normal(X.shape)
        if self.symbol == "MultiplicativeNoise":
            return X * (1 + params["sigma_gain"] * rng.standard_normal((rows, 1)))
        if self.symbol == "PathLength":
            path_length = rng.normal(1, params["path_length_std"], (rows, 1))
            return X * np.maximum(params["min_path_length"], path_length)
        if self.symbol == "LinearDrift":
            offset = rng.uniform(params["offset_min"], params["offset_max"], (rows, 1))
            slope = rng.uniform(params["slope_min"], params["slope_max"], (rows, 1))
            return X + offset + slope * (np.arange(cols) - (cols - 1) / 2)
        if self.symbol == "PolyDrift":
            low, high = np.asarray(params["coeff_min"]), np.asarray(params["coeff_max"])
            coefficients = rng.uniform(low[:, None], high[:, None], (len(low), rows))
            return X + np.polynomial.polynomial.polyval(
                np.linspace(-1, 1, cols), coefficients
            )
        raise ValueError(f"Unknown independent augmentation equation {self.symbol!r}")


def spline_reference_in_process(x):
    """The smoothing-spline oracle of ``spectral_live_evidence.spline_reference``, called in this interpreter.

    That oracle hands the batch to a child process, so an SDK run that uses it never calls SciPy itself. An attesting
    run needs the callable to run inside ``nirs4all.run``: same equation and options (cubic, unit weights, band index
    as abscissa, smoothing budget ``1 / channel count``), on the interpreter that holds the catalog's pinned versions.
    """
    if any(version(name) != expected for name, expected in SPLINE_REFERENCE_PACKAGES.items()):
        raise RuntimeError("An in-process spline reference needs the NumPy 1.26.4 and SciPy 1.11.4 environment")
    return spline_smoothing(x)


class SharedReference(TransformerMixin, BaseEstimator):
    """Reuse the independent augmentation equation on the SDK's calibration rows.

    ``in_process`` runs the smoothing spline inside this process (see ``spline_reference_in_process``): the SDK run then
    calls ``scipy.interpolate.UnivariateSpline`` itself, which is what lets it attest the call.
    """

    def __init__(self, method, variant, parameters, in_process=False):
        self.method = method
        self.variant = variant
        self.parameters = parameters
        self.in_process = in_process

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.compute(self.prepare(np.asarray(X, dtype=np.float64)))

    def prepare(self, X, *, axis=None):
        """Resolve the selected equation and verify the fixture before timing."""
        (oracle,) = (
            case
            for case in (
                physical_cases(X)
                if self.method in PHYSICAL_METHODS
                else augmentation_cases(X, include_mixtures=False)
            )
            if (case.method, case.variant) == (self.method, self.variant)
        )
        if oracle.params != self.parameters or not np.array_equal(oracle.x, X):
            raise ValueError(
                f"{self.method}/{self.variant}: calibration or reference parameters changed"
            )
        if axis is not None and oracle.axis is not None and not np.array_equal(oracle.axis, axis):
            raise ValueError(f"{self.method}/{self.variant}: calibration axis changed")
        if self.in_process and self.method == SPLINE_SMOOTHING:
            return partial(spline_reference_in_process, oracle.x)
        if oracle.external_reference:
            return lambda: oracle.reference()[0]
        return oracle.reference

    def compute(self, operation):
        """Evaluate the selected equation after preparing the fixture."""
        return operation()


def _calibration_digest(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


class CppAugmenter(SpectraTransformerMixin):
    """Run the native augmentation on the SDK's full calibration batch."""

    def __init__(self, method, params, probe, input_sha256):
        self.method = method
        self.params = params
        self.probe = probe
        self.input_sha256 = input_sha256

    @property
    def _requires_wavelengths(self):
        requirement = roles.method_class(self.method).input_requirements()["axis"]
        return {"none": False, "optional": "optional", "required": True}[requirement]

    def _transform_impl(self, X, wavelengths):
        if _calibration_digest(X) != self.input_sha256:
            raise ValueError(f"{self.method}: the SDK passed a different calibration batch")
        probe = self.probe
        try:
            values, _ = probe_transform(
                Path(probe["probe"]), Path(probe["library"]), probe["revision"], probe["version"],
                self.method, self.params, X, X, None, wavelengths, False, threads=probe.get("threads", 1),
            )
        except CalledProcessError as error:
            raise RuntimeError(f"{self.method}: {error.stderr.strip() or error}") from error
        return values


@register_controller
class CaptureAugmentedCalibration(OperatorController):
    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        train = {"partition": "train"}
        test = {"partition": "test"}
        # The SDK persists row and origin IDs together in its dataset index.
        indexer = dataset._indexer
        rows = indexer.x_indices(train)
        origins = indexer.y_indices(train)
        generated = rows != origins
        origin_labels = dataset.metadata(train, columns=["sample_id"])[
            "sample_id"
        ].to_list()
        axis_unit = dataset.header_unit(0)
        if axis_unit == UNIT:
            axis, provenance = (
                dataset.wavelengths_cm1(),
                "SDK SpectroDataset.wavelengths_cm1()",
            )
        elif axis_unit == "nm":
            axis, provenance = (
                dataset.wavelengths_nm(),
                "SDK SpectroDataset.wavelengths_nm()",
            )
        else:
            raise ValueError(f"Unexpected augmented spectra unit {axis_unit}")
        output = spectra(
            [f"sample:{row}" for row in rows[generated]],
            axis,
            dataset.x(train)[generated],
            provenance,
        )
        output["axis_unit"] = axis_unit
        output.update(
            partition="generated_calibration",
            origin_ids=[
                label
                for label, keep in zip(origin_labels, generated, strict=True)
                if keep
            ],
            origin_sample_indices=origins[generated].tolist(),
            y=dataset.y(train)[generated].reshape(-1).tolist(),
        )
        type(self).captured = (
            output,
            dataset.x(train, include_augmented=False),
            dataset.x(test),
            dataset.metadata(test, columns=["sample_id"])["sample_id"].to_list(),
            dataset.y(test).reshape(-1),
        )
        return context, None


def augmentation_estimator(scenario: str, inputs: dict, recipe: dict, *, native_probe=None):
    """Resolve the augmentation operator for the direct and SDK execution paths."""
    control, transform, _ = recipe["pipeline"]
    namespace, _, symbol = transform["operator"].rpartition(".")
    if transform["operator"] == CPP_AUGMENTATION_OPERATOR:
        if (native_probe is None or control["operator"] != "sample_augmentation"
                or control["params"] != {"count": 1, "selection": "all", "variation_scope": "batch"}):
            raise ValueError(f"{scenario}: C++ augmentation requires one complete calibration batch")
        method = transform["method"]
        if ("shared_profile" in transform and transform["shared_profile"][0] != method
                or not method.startswith("augmentation.")):
            raise ValueError(f"{scenario}: the C++ augmenter must match its qualified method")
        estimator = CppAugmenter(method, transform["params"], native_probe, _calibration_digest(inputs["fit"]["x"]))
    elif "shared_profile" in transform:
        method_id, variant = transform["shared_profile"]
        if not method_id.startswith("augmentation."):
            raise ValueError(f"Unknown augmentation method {method_id!r}")
        if namespace == "n4m.roles":
            factory = roles.method_class(method_id)
            if (
                not issubclass(factory, roles.NativeAugmenter)
                or factory.__name__ != symbol
            ):
                raise ValueError(f"Unknown native augmentation {symbol!r}")
            estimator = factory(**transform["params"])
        elif namespace in {"numpy_reference", "scipy_reference"}:
            estimator = SharedReference(
                method_id, variant, transform["params"], in_process=True
            )
        else:
            raise ValueError(f"Unknown augmentation namespace {namespace!r}")
    elif namespace == "n4m.roles":
        allowed = {name for name, _ in PROFILES.values()}
        if symbol not in allowed:
            raise ValueError(f"Unknown native augmentation {symbol!r}")
        estimator = getattr(roles, symbol)(**transform["params"])
    elif namespace == "numpy_reference":
        estimator = AugmentationReference(symbol, transform["params"])
    else:
        raise ValueError(f"Unknown augmentation namespace {namespace!r}")
    return estimator


def direct_augmentation(scenario: str, inputs: dict, recipe: dict) -> tuple[dict, float]:
    """Apply the declared augmentation to the calibration rows using its direct API."""
    control = recipe["pipeline"][0]
    if control["params"] != {"count": 1, "selection": "all", "variation_scope": "batch"}:
        raise ValueError(f"{scenario}: direct qualification requires one full calibration augmentation")
    fit = inputs["fit"]
    x = np.asarray(fit["x"], dtype=fit["x_dtype"]).astype(np.float64)
    axis = np.asarray(fit["axis"])
    started = perf_counter()
    operator = augmentation_estimator(scenario, inputs, recipe)
    if isinstance(operator, roles.NativeAugmenter):
        requirements = operator.input_requirements()
        values = operator.augment(x, axis=axis if requirements["axis"] != "none" else None)
    elif isinstance(operator, SpectraTransformerMixin):
        operator.fit(x, fit["y"], wavelengths=axis)
        values = operator.transform(x)
    else:
        values = operator.fit(x, fit["y"]).transform(x)
    values = np.asarray(values, dtype=fit["x_dtype"])
    elapsed = (perf_counter() - started) * 1000
    return augmentation_output(inputs, values), elapsed


def augmentation_output(inputs, values):
    """Capture a single-parent augmentation in the archived output format."""
    fit = inputs["fit"]
    size = len(fit["x"])
    rows = size + len(inputs["evaluate"]["x"])
    output = spectra(
        [f"sample:{rows + i}" for i in range(size)],
        fit["axis"], np.asarray(values, dtype=fit["x_dtype"]), "Calibration input spectral axis",
    )
    output.update(axis_unit=fit["axis_unit"], partition="generated_calibration", origin_ids=fit["sample_ids"],
                  origin_sample_indices=list(range(size)), y=fit["y"])
    return output


def sdk_augmentation(
    scenario: str, inputs: dict, recipe: dict, *, native_probe=None,
) -> tuple[dict, dict, float]:
    """Run the recipe through ``nirs4all.run``; inside ``attesting`` the run also records the callables it invoked."""
    with observe_sdk_run(recipe) as observed:
        output, route, elapsed = _sdk_augmentation(scenario, inputs, recipe, native_probe=native_probe)
    observed.attach(route)
    return output, route, elapsed


def _sdk_augmentation(
    scenario: str, inputs: dict, recipe: dict, *, native_probe=None,
) -> tuple[dict, dict, float]:
    data = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        data.add_samples(
            np.asarray(block["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        data.add_targets(np.asarray(block["y"], dtype=float))
        data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])
    control, _, observer = recipe["pipeline"]
    estimator = augmentation_estimator(scenario, inputs, recipe, native_probe=native_probe)
    CaptureAugmentedCalibration.captured = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        source = Path(work) / "pipeline.json"
        execution = write_sdk_pipeline(source, [
            {control["operator"]: {"transformers": [estimator], **control["params"]}},
            {observer["operator"]: True},
        ])
        start = perf_counter()
        nirs4all.run(
            str(source),
            data,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed = (perf_counter() - start) * 1000
    receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if (
        len(receipts) != 1
        or receipts[0]["engine"] != "legacy"
        or CaptureAugmentedCalibration.captured is None
    ):
        raise ValueError("The explicit legacy SDK route did not capture augmented rows")
    output, base, test, test_ids, test_y = CaptureAugmentedCalibration.captured
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    if (
        Counter(output["origin_ids"]) != Counter(fit["sample_ids"])
        or output["axis"] != fit["axis"]
        or output["axis_unit"] != fit["axis_unit"]
        or not np.array_equal(base, fit["x"])
        or not np.array_equal(test, evaluate["x"])
        or test_ids != evaluate["sample_ids"]
        or not np.array_equal(test_y, evaluate["y"])
    ):
        raise ValueError(
            f"{scenario}: augmentation changed base rows, held-out rows or calibration origins"
        )
    fit_targets = dict(zip(fit["sample_ids"], fit["y"], strict=True))
    for origin, target in zip(output["origin_ids"], output["y"], strict=True):
        if target != fit_targets[origin]:
            raise ValueError(
                f"{scenario}: augmented target does not belong to origin {origin}"
            )
    return output, {**receipts[0], "sdk_execution": execution}, elapsed


def compare_augmentation(
    left: dict,
    right: dict,
    label: str,
    tolerance: float,
    *,
    record_failure: bool = False,
) -> dict:
    for key in ("partition", "origin_ids", "origin_sample_indices", "y"):
        if left[key] != right[key]:
            raise ValueError(f"{label}: generated output {key} differs")
    return compare(left, right, label, tolerance, record_failure=record_failure)


@dataclass(frozen=True)
class Witness:
    method: str
    scenario: str
    inputs: dict
    alternatives: list[dict]
    seed: int
    reference_versions: dict


def augmentation_inputs(case, design, axis, unit) -> dict:
    return {
        role: {
            "sample_ids": [
                f"{case}-{role}-{i + 1}" for i in range(len(design[f"x_{suffix}"]))
            ],
            "x": design[f"x_{suffix}"].astype(np.float32).tolist(),
            "y": design[f"y_{suffix}"][:, 0].astype(np.float32).tolist(),
            "x_dtype": "float32",
            "axis": axis.tolist(),
            "axis_unit": unit,
        }
        for role, suffix in (("fit", "train"), ("evaluate", "eval"))
    }


def plan_alternatives(reference, binding) -> list[dict]:
    template = {
        "language": "Python",
        "engine": "legacy",
        "compute_dtype": "float64",
        "pipeline": [
            {
                "id": "sample-control",
                "operator": "sample_augmentation",
                "params": {"count": 1, "selection": "all", "variation_scope": "batch"},
            },
            {"id": "augmenter"},
            {"id": "observer", "operator": CAPTURE},
        ],
    }
    return recipe_alternatives(
        template,
        "augmenter",
        [
            {"id": f"python-{role}", "role": role, "implementation": implementation}
            for role, implementation in (("reference", reference), ("binding", binding))
        ],
    )


def starter_witnesses(methods=()):
    for method, (symbol, params) in PROFILES.items():
        if methods and method not in methods:
            continue
        for seed, scenario in zip((107, 619, 719), SCENARIOS[:3], strict=True):
            case = f"{scenario.id}-augmentation-seed{seed}"
            inputs = augmentation_inputs(
                case,
                generate(scenario),
                np.linspace(4100.0, 6200.0, scenario.features),
                UNIT,
            )
            settings = {**params, "seed": seed}
            alternatives = plan_alternatives(
                {"operator": f"numpy_reference.{symbol}", "params": settings},
                {"operator": f"n4m.roles.{symbol}", "params": settings},
            )
            yield Witness(
                method, case, inputs, alternatives, seed, {"numpy": version("numpy")}
            )


def shared_witnesses(methods: list[str]):
    for scenario in SCENARIOS[:2]:
        design = generate(scenario)
        fit = design["x_train"].astype(np.float32).astype(np.float64)
        for oracle in chain(augmentation_cases(fit), physical_cases(fit)):
            method = oracle.method
            if methods and method not in methods:
                continue
            if method in PROFILES or oracle.target is not None:
                continue
            if oracle.external_reference and method not in methods:
                continue
            factory = roles.method_class(method)
            case = f"{scenario.id}-augmentation-{oracle.variant}-seed{oracle.seed}"
            if oracle.axis is not None:
                axis, unit = oracle.axis, "nm"
            elif factory(**oracle.params).input_requirements()["axis"] == "optional":
                # These references work in band coordinates. A one-nm spacing
                # is the same grid when the SDK forwards physical coordinates.
                axis, unit = 950.0 + np.arange(scenario.features), "nm"
            else:
                axis, unit = np.linspace(4100.0, 6200.0, scenario.features), UNIT
            inputs = augmentation_inputs(
                case, {**design, "x_train": oracle.x}, axis, unit
            )
            selector = {
                "params": oracle.params,
                "shared_profile": [method, oracle.variant],
            }
            versions = (
                SPLINE_REFERENCE_PACKAGES
                if method == SPLINE_SMOOTHING
                else {package: version(package) for package in oracle.packages}
            )
            reference_module = (
                "scipy_reference" if "scipy" in versions else "numpy_reference"
            )
            alternatives = plan_alternatives(
                {
                    "operator": f"{reference_module}.{factory.__name__}",
                    **selector,
                    "reference_symbol": oracle.symbol,
                },
                {"operator": f"n4m.roles.{factory.__name__}", **selector},
            )
            yield Witness(
                method,
                case,
                inputs,
                alternatives,
                oracle.seed,
                versions,
            )


def collect_profiles(
    output: Path, core_sdk: Path, node: str, *, shared: bool, methods: list[str], attest: bool = False
) -> int:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    output.mkdir(parents=True, exist_ok=False)
    cases = defaultdict(list)
    observations = []
    # Inside ``attesting`` the reference runs of the declared labels record the callables the SDK run called.
    declared = ATTESTED_REFERENCES if attest else {}
    for witness in shared_witnesses(methods) if shared else starter_witnesses(methods):
        report = {"method": witness.method, "scenario": witness.scenario}
        try:
            runs = []
            for planned in witness.alternatives:
                with attesting(declared):
                    result, receipt, elapsed = sdk_augmentation(
                        witness.scenario, witness.inputs, planned["recipe"]
                    )
                versions = (
                    native
                    if planned["role"] == "binding"
                    else witness.reference_versions
                )
                runs.append(
                    {
                        **planned,
                        "mode": "in-n4a",
                        "outputs": [result],
                        "runtime": {
                            **sdk_run_runtime({**sdk, **versions}, receipt, elapsed),
                            "seed": witness.seed,
                        },
                    }
                )
            reference, binding = (run["outputs"][0] for run in runs)
            check = compare_augmentation(
                binding,
                reference,
                "Methods and independent augmentation equation",
                5e-7,
                record_failure=True,
            )
            report.update(check)
            cases[witness.method].append(
                {
                    "id": witness.scenario,
                    "inputs": witness.inputs,
                    "runs": runs,
                    "comparisons": [check],
                }
            )
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
            report.update(
                status="execution_error", reason=f"{type(error).__name__}: {error}"
            )
        print(
            f"{witness.method}/{witness.scenario}: {report['status']}",
            file=sys.stderr,
            flush=True,
        )
        observations.append(report)
    for method, runs in cases.items():
        collect(
            {"method_id": method, "cases": runs},
            "augmenter",
            output / method,
            core_sdk,
            node,
        )
    if not observations:
        raise ValueError(f"No augmentation witnesses for {methods!r}")
    write_json(output / "augmentation-campaign.json", observations)
    return int(any(row["status"] != "pass" for row in observations))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--shared-oracles", action="store_true")
    parser.add_argument("--method", action="append", default=[], help="Run only the selected method IDs")
    parser.add_argument(
        "--attest",
        action="store_true",
        help="record the third-party callables the SDK run called (reference operators "
        f"{sorted(ATTESTED_REFERENCES)}); run in the interpreter that holds the reference's pinned versions",
    )
    args = parser.parse_args()
    if args.method and args.replay:
        parser.error("--method selects new measurements and cannot be used with --replay")
    if args.attest and (not args.shared_oracles or args.replay):
        parser.error("--attest records new --shared-oracles measurements")
    if args.replay:
        report = []
        for archive in args.replay:
            evidence = read_archive(archive, args.core_sdk, args.node)
            run = evidence["run"]
            recipe = evidence["recipe"]
            probe = None
            if recipe["pipeline"][1]["operator"] == CPP_AUGMENTATION_OPERATOR:
                from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
                    PYTHON_SDK_IDENTITY,
                )
                from benchmarks.cross_binding.qualify_spectral_variants import (
                    identify_build,
                )

                runtime = run["runtime"]
                library = Path(library_path()).resolve()
                _, sdk = runtime_versions(library)
                build = identify_build(library.parents[3], "native_c_abi", "dev-release", runtime["library_revision"])
                metadata = build["metadata"]
                if (any(sdk.get(key) != runtime.get(key) for key in PYTHON_SDK_IDENTITY)
                        or metadata["library_sha256"] != runtime["native_library_sha256"]
                        or metadata["native_probe_sha256"] != runtime["native_probe_sha256"]):
                    raise ValueError(f"{archive.name}: replay requires the recorded SDK, library and C++ probe")
                probe = {"library": str(library), "probe": str(build["probe"]),
                         "revision": runtime["library_revision"], "version": runtime["library_version"]}
            fresh, route, _ = sdk_augmentation(
                run["scenario"], evidence["dataset"], recipe, native_probe=probe
            )
            if probe is not None and route != run["runtime"]["route"]:
                raise ValueError(f"{archive.name}: C++ augmentation replay used a different SDK route")
            (saved,) = evidence["result"]["outputs"]
            check = compare_augmentation(
                fresh, saved, "Python SDK augmentation replay", 0
            )
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": evidence["sha256"],
                    **check,
                }
            )
        print(json.dumps(report, indent=2))
    else:
        raise SystemExit(
            collect_profiles(
                args.out,
                args.core_sdk,
                args.node,
                shared=args.shared_oracles,
                methods=args.method,
                attest=args.attest,
            )
        )


if __name__ == "__main__":
    main()
