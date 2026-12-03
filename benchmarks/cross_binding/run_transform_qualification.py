# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure a transformer through Methods and the Python SDK and archive SDK results."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import n4m
import nirs4all
import numpy as np
from n4m._ffi import lib, library_path
from n4m.roles import BaselineCenter, Normalize, RowL2Normalize, StandardScale
from n4m.roles import Resampler as MethodsResampler
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from nirs4all.operators.transforms import Resampler
from scipy.interpolate import make_interp_spline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    recipe_alternatives,
)
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.spectral_estimator_probe import (
    SYMBOL,
    TIMING_SCOPE,
    find_probe,
    probe_transform,
)

METHOD = "preprocessing.resampling.resampler"
UNIT = "cm-1"
CAPTURE = "qualification_capture_spectra"


class MethodsSdkResampler(Resampler):
    """Adapt the SDK controller's wavelength argument to the Methods role."""

    def fit(self, X, y=None, wavelengths=None):
        self.native_ = MethodsResampler(
            target_wavelengths=self.target_wavelengths,
            method=self.method,
            bounds_error=self.bounds_error,
        ).fit(X, axis=wavelengths)
        self.interpolator_params_ = {
            "target_wavelengths": np.array(
                self.native_.get_params()["target_wavelengths"]
            ),
        }
        return self

    def transform(self, X):
        return self.native_.transform(X)


class Float64Transformer(TransformerMixin, BaseEstimator):
    """Run both transform alternatives in binary64 on identical SDK inputs."""

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None):
        self.transformer_ = clone(self.transformer).fit(
            np.asarray(X, dtype=np.float64), y
        )
        return self

    def transform(self, X):
        return self.transformer_.transform(np.asarray(X, dtype=np.float64))


@register_controller
class CaptureSpectra(OperatorController):
    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        selector = context.with_partition("test").selector
        if dataset.header_unit(0) != UNIT:
            raise ValueError(f"Expected output wavelengths in {UNIT}")
        ids = dataset.metadata(selector, columns=["sample_id"])["sample_id"].to_list()
        type(self).captured = spectra(
            ids,
            dataset.wavelengths_cm1(),
            dataset.x(selector),
            "SDK SpectroDataset.wavelengths_cm1()",
        )
        return context, None


def spectra(ids: list[str], axis, values, axis_provenance: str) -> dict:
    values = np.asarray(values)
    if values.shape != (len(ids), len(axis)) or not np.isfinite(values).all():
        raise ValueError(
            "Spectral result must have one finite value per sample and axis position"
        )
    return {
        "name": "spectra",
        "sample_ids": ids,
        "axis": np.asarray(axis).tolist(),
        "axis_unit": UNIT,
        "axis_provenance": axis_provenance,
        "dtype": str(values.dtype),
        "shape": list(values.shape),
        "values": values.tolist(),
    }


def sdk_transform(scenario: str, inputs: dict, recipe: dict) -> tuple[dict, dict]:
    dataset = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        values = np.asarray(block["x"], dtype=block.get("x_dtype"))
        dataset.add_samples(
            values,
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        # The SDK requires bookkeeping targets. The graph contains no model or scoring.
        dataset.add_targets(np.arange(len(block["x"]), dtype=float))
        dataset.add_metadata(np.array(block["sample_ids"])[:, None], ["sample_id"])
        if "x_dtype" in block:
            stored = dataset.x({"partition": partition})
            if stored.dtype != values.dtype or not np.array_equal(stored, values):
                raise ValueError(
                    f"{scenario}: SDK changed the {role} input values or dtype"
                )

    transform, observer = recipe["pipeline"]
    operator = {
        "nirs4all.operators.transforms.Resampler": Resampler,
        "MethodsSdkResampler": MethodsSdkResampler,
        "sklearn.preprocessing.StandardScaler": StandardScaler,
        "sklearn.preprocessing.MinMaxScaler": MinMaxScaler,
        "sklearn.preprocessing.Normalizer": Normalizer,
        "n4m.roles.StandardScale": StandardScale,
        "n4m.roles.BaselineCenter": BaselineCenter,
        "n4m.roles.Normalize": Normalize,
        "n4m.roles.RowL2Normalize": RowL2Normalize,
    }[transform["operator"]]
    estimator = operator(**transform["params"])
    if recipe.get("compute_dtype") == "float64":
        estimator = Float64Transformer(estimator)
    CaptureSpectra.captured = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        nirs4all.run(
            [estimator, {observer["operator"]: True}],
            dataset,
            engine="legacy",
            workspace_path=workspace,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
    routes = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if (
        len(routes) != 1
        or routes[0]["engine"] != "legacy"
        or CaptureSpectra.captured is None
    ):
        raise RuntimeError("The explicit legacy route did not collect held-out spectra")
    return CaptureSpectra.captured, routes[0]


def compare(left: dict, right: dict, label: str, atol: float) -> dict:
    for key in ("name", "axis", "axis_unit", "sample_ids", "shape"):
        if left[key] != right[key]:
            raise ValueError(f"{label}: different {key}")
    np.testing.assert_allclose(left["values"], right["values"], atol=atol, rtol=0)
    error = np.asarray(left["values"]) - np.asarray(right["values"])
    return {
        "comparison": label,
        "atol": atol,
        "rtol": 0.0,
        "max_abs_error": float(np.max(np.abs(error))),
        "axis_equal": True,
        "sample_ids_equal": True,
        "shape_equal": True,
    }


def measure(
    scenario: str,
    source: list[float],
    target: list[float],
    train: list[list[float]],
    test: list[list[float]],
    native_runtime: dict,
    sdk_runtime: dict,
    probe: Path,
    library: Path,
) -> dict:
    inputs = {
        role: {
            "sample_ids": [f"{scenario}-{role}-{i + 1}" for i in range(len(values))],
            "x": values,
            "axis": source,
            "axis_unit": UNIT,
        }
        for role, values in (("fit", train), ("evaluate", test))
    }
    ids = inputs["evaluate"]["sample_ids"]
    params = {"target_wavelengths": target, "method": "linear", "bounds_error": True}
    independent = make_interp_spline(source, np.asarray(test), k=1, axis=1)
    reference = spectra(
        ids,
        target,
        independent(target, extrapolate=False),
        "SciPy evaluation coordinates",
    )
    method = MethodsResampler(**params).fit(train, axis=source)
    binding = spectra(
        ids,
        method.get_params()["target_wavelengths"],
        method.transform(test),
        "Methods Resampler declared target grid",
    )
    values, elapsed = probe_transform(
        probe,
        library,
        native_runtime["library_revision"],
        n4m.version(),
        METHOD,
        params,
        np.asarray(train),
        np.asarray(test),
        None,
        np.asarray(source),
        False,
    )
    native = spectra(
        ids, target, values, "Target grid supplied to the direct C ABI resampler"
    )
    runs = [
        {
            "mode": "out-n4a",
            "role": role,
            "runtime": {**runtime, "implementation": operator},
            "recipe": {
                "language": language,
                "pipeline": [
                    {"id": "transform", "operator": operator, "params": parameters}
                ],
            },
            "outputs": [output],
        }
        for role, language, operator, parameters, runtime, output in (
            (
                "reference",
                "Python",
                "scipy.interpolate.make_interp_spline",
                {"target_wavelengths": target, "k": 1, "axis": 1, "extrapolate": False},
                {
                    "python": platform.python_version(),
                    "scipy": version("scipy"),
                    "numpy": version("numpy"),
                },
                reference,
            ),
            (
                "native",
                "C++",
                SYMBOL,
                params,
                {
                    **native_runtime,
                    "endpoint_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
                    "elapsed_ms": elapsed,
                    "timing_scope": TIMING_SCOPE,
                },
                native,
            ),
            (
                "binding",
                "Python",
                "n4m.roles.Resampler",
                params,
                {
                    **native_runtime,
                    "python": platform.python_version(),
                    "numpy": version("numpy"),
                },
                binding,
            ),
        )
    ]
    template = {
        "language": "Python",
        "pipeline": [
            {"id": "transform"},
            {
                "id": "capture",
                "operator": CAPTURE,
                "params": {"partition": "test", "source": 0},
            },
        ],
    }
    alternatives = [
        {
            "id": name,
            "role": role,
            "implementation": {"operator": operator, "params": params},
        }
        for name, role, operator in (
            (
                "python-reference",
                "reference",
                "nirs4all.operators.transforms.Resampler",
            ),
            ("python-binding", "binding", "MethodsSdkResampler"),
        )
    ]
    for planned in recipe_alternatives(template, "transform", alternatives):
        sdk_output, route = sdk_transform(scenario, inputs, planned["recipe"])
        if planned["role"] == "binding":
            runtime = {**sdk_runtime, **native_runtime}
        else:
            runtime = {**sdk_runtime, "scipy": version("scipy")}
        runs.append(
            {
                **planned,
                "mode": "in-n4a",
                "runtime": {**runtime, "route": route},
                "outputs": [sdk_output],
            }
        )
    sdk_reference, sdk_binding = (run["outputs"][0] for run in runs[-2:])
    if sdk_reference["axis"] != target or sdk_binding["sample_ids"] != ids:
        raise ValueError(
            "SDK result axis or identities differ from the requested evaluation"
        )
    return {
        "id": scenario,
        "inputs": inputs,
        "runs": runs,
        "comparisons": [
            compare(
                native,
                reference,
                "Native C++ vs SciPy spline",
                1e-12,
            ),
            compare(binding, native, "Methods Python binding vs native C++", 0),
            compare(
                sdk_binding, sdk_reference, "SDK-hosted Methods vs SDK Resampler", 5e-7
            ),
            compare(sdk_binding, native, "SDK-hosted Methods vs native C++", 5e-7),
        ],
    }


def runtime_versions(library: Path) -> tuple[dict, dict]:
    native_runtime = {
        "methods_version": n4m.version(),
        "abi_version": list(n4m.abi_version()),
        "library_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "native_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }
    sdk_package = Path(nirs4all.__file__).resolve().parent
    head = subprocess.run(
        ["git", "-C", str(sdk_package), "rev-parse", "--show-prefix"],
        check=False,
        capture_output=True,
        text=True,
    )
    sdk_runtime = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "sdk": "nirs4all",
        "sdk_version": nirs4all.__version__,
        "engine": "legacy",
        "entrypoint": "nirs4all.run",
    }
    if head.returncode == 0 and head.stdout.strip() == "nirs4all/":
        sdk_runtime["sdk_git_commit"] = subprocess.check_output(
            ["git", "-C", str(sdk_package), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        sdk_runtime["sdk_source_dirty"] = bool(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(sdk_package),
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                ],
                text=True,
            )
        )
    return native_runtime, sdk_runtime


def collect_resampler(output: Path, core_sdk: Path, node: str) -> None:
    library = Path(library_path()).resolve()
    probe = find_probe(library)
    native_runtime, sdk_runtime = runtime_versions(library)
    cases = [
        measure(
            "linear-nonuniform-contracting",
            [4000.0, 4400.0, 5450.0, 6200.0],
            [4050.0, 5000.0, 5900.0],
            [[2.0, 4.0, 1.0, 5.0], [1.0, 6.0, 2.0, -2.0]],
            [[3.0, 1.0, 6.0, 8.0], [9.0, -2.0, 1.0, 4.0], [0.0, 2.0, 4.0, 2.0]],
            native_runtime,
            sdk_runtime,
            probe,
            library,
        ),
        measure(
            "linear-nonuniform-expanding",
            [3900.0, 4080.0, 4700.0, 5850.0, 6900.0],
            [3900.0, 4100.0, 4550.0, 5000.0, 5850.0, 6400.0, 6900.0],
            [
                [1.0, 6.0, 2.0, -2.0, 1.0],
                [2.0, 4.0, 1.0, 5.0, -4.0],
                [4.0, 2.0, 3.0, 1.0, 0.0],
            ],
            [[2.0, 6.0, 1.0, 8.0, 4.0], [1.0, -3.0, 5.0, 8.0, 2.0]],
            native_runtime,
            sdk_runtime,
            probe,
            library,
        ),
    ]
    collect({"method_id": METHOD, "cases": cases}, "transform", output, core_sdk, node)


def collect_scaling(output: Path, core_sdk: Path, node: str) -> None:
    """Run same-width spectral transformations through actual Python SDK recipes."""
    methods = {
        "standard_scale": ("StandardScaler", {}, "StandardScale", {"ddof": 0}),
        "baseline": ("StandardScaler", {"with_std": False}, "BaselineCenter", {}),
        "normalize": (
            "MinMaxScaler",
            {"feature_range": (-1, 2)},
            "Normalize",
            {"feature_min": -1, "feature_max": 2},
        ),
        "row_l2_normalize": ("Normalizer", {"norm": "l2"}, "RowL2Normalize", {}),
    }
    native, sdk = runtime_versions(Path(library_path()).resolve())
    output.mkdir(parents=True, exist_ok=False)
    for leaf, (ref_symbol, ref_params, native_symbol, native_params) in methods.items():
        method = f"preprocessing.scaling.{leaf}"
        alternatives = recipe_alternatives(
            {
                "language": "Python",
                "engine": "legacy",
                "compute_dtype": "float64",
                "pipeline": [
                    {"id": "transform"},
                    {"id": "observer", "operator": CAPTURE},
                ],
            },
            "transform",
            [
                {
                    "id": "python-reference",
                    "role": "reference",
                    "implementation": {
                        "operator": f"sklearn.preprocessing.{ref_symbol}",
                        "params": ref_params,
                    },
                },
                {
                    "id": "python-binding",
                    "role": "binding",
                    "implementation": {
                        "operator": f"n4m.roles.{native_symbol}",
                        "params": native_params,
                    },
                },
            ],
        )
        cases = []
        for scenario in SCENARIOS[:3]:
            design = generate(scenario)
            axis = np.linspace(4100.0, 6200.0, scenario.features).tolist()
            inputs = {
                role: {
                    "sample_ids": [
                        f"{scenario.id}-{role}-{i + 1}" for i in range(len(values))
                    ],
                    "x": values.astype(np.float32).tolist(),
                    "x_dtype": "float32",
                    "axis": axis,
                    "axis_unit": UNIT,
                }
                for role, values in (
                    ("fit", design["x_train"]),
                    ("evaluate", design["x_eval"]),
                )
            }
            runs = []
            for recipe in alternatives:
                result, route = sdk_transform(scenario.id, inputs, recipe["recipe"])
                runtime = {
                    **sdk,
                    **(
                        native
                        if recipe["role"] == "binding"
                        else {"scikit_learn": version("scikit-learn")}
                    ),
                }
                runs.append(
                    {
                        **recipe,
                        "mode": "in-n4a",
                        "runtime": {**runtime, "route": route},
                        "outputs": [result],
                    }
                )
            reference, binding = (run["outputs"][0] for run in runs)
            comparison = compare(
                binding,
                reference,
                "Methods Python SDK vs scikit-learn Python SDK",
                5e-7,
            )
            cases.append(
                {
                    "id": scenario.id,
                    "inputs": inputs,
                    "runs": runs,
                    "comparisons": [comparison],
                }
            )
        collect(
            {"method_id": method, "cases": cases},
            "transform",
            output / method,
            core_sdk,
            node,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=["resampler", "scaling"], default="resampler"
    )
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument(
        "--replay",
        type=Path,
        action="append",
        help="Repeat to verify several archives.",
    )
    parser.add_argument(
        "--core-sdk", type=Path, required=True, help="Local Core JS SDK entry module"
    )
    parser.add_argument("--node", default="node", help="Node.js executable")
    args = parser.parse_args()
    if args.replay:
        replays = []
        for path in args.replay:
            evidence = read_archive(path, args.core_sdk, args.node)
            run = evidence["run"]
            fresh, _ = sdk_transform(
                run["scenario"], evidence["dataset"], evidence["recipe"]
            )
            (saved,) = evidence["result"]["outputs"]
            result = compare(fresh, saved, "Python SDK replay", 0)
            replays.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": evidence["sha256"],
                    **result,
                }
            )
        print(json.dumps(replays, indent=2))
        return
    collect_profile = {"resampler": collect_resampler, "scaling": collect_scaling}
    collect_profile[args.profile](args.out, args.core_sdk, args.node)


if __name__ == "__main__":
    main()
