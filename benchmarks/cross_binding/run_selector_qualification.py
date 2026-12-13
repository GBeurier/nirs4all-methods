"""Measure supervised Methods selectors and live references through the Python SDK."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import warnings
import zipfile
from contextlib import redirect_stdout
from importlib import metadata as importlib_metadata
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from n4m import roles
from n4m.feature_selection import Selector
from n4m.roles._base import NativeSelector
from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.data.dataset import SpectroDataset
from scipy.stats import pearsonr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold

from benchmarks.cross_binding.pipeline_qualification import (
    SDK_ENGINE,
    collect,
    compare_selection,
    read_archive,
    run_sdk_strict,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualify_registry_selectors import (
    INTERVAL_SELECTOR_METHOD,
    Case,
    cases,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.cross_binding.selector_library_evidence import (
    COLUMN_FILTER_PROFILE,
    COLUMN_REFERENCES,
    PYTHON_DEPENDENCIES,
    PYTHON_SOURCES,
    R_ALTERNATIVE_DEPENDENCIES,
    alternative_reference_params,
    alternatives,
    declared_methods,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.parity_timing import registry

UNIT = "cm-1"
CAPTURE = "qualification_capture_selection"
PROFILE = "python-sdk-supervised-selection-v1"
INTERVAL_METHOD = "selection.interval"
INTERVAL_OPERATOR = "n4m.feature_selection.Selector(interval_select)"


def alternative_versions(package: str, language: str, adapter) -> dict:
    if language == "R":
        return {
            "R": registry.R_PACKAGE_VERSIONS["base"],
            package: registry.R_PACKAGE_VERSIONS[package.lower()],
        }
    if language == "Python":
        # The library runs in this interpreter: its own ``__version__`` is the receipt, not the adapter's static pin.
        released = importlib.import_module(package).__version__
        if released != adapter.library_version:
            raise RuntimeError(f"{package} {released} is installed but the registry adapter expects {adapter.library_version}")
        return {"Python": platform.python_version(), package: released}
    octave, env = registry._resolve_octave()
    if octave is None:
        raise RuntimeError("Octave is required for the selected libPLS procedure")
    release = subprocess.check_output(
        [octave, "--quiet", "--eval", "disp(version());"], env=env, text=True
    ).strip()
    return {language: release, package: adapter.library_version}


def source_proof(package: str) -> dict:
    """Prove where an in-process Python alternative came from, or raise: nothing is inferred from a version string.

    A library with a pinned git revision (auswahl, withdrawn upstream) must be a clean checkout of that revision. An
    installed distribution must have every installed file match its RECORD hash. Both record the library versions
    that decide cross-validation and PLS results.
    """
    pin = PYTHON_SOURCES[package]
    module = importlib.import_module(package)
    root = Path(module.__file__).resolve().parent
    proof = {"dependencies": {name: version(name) for name in PYTHON_DEPENDENCIES}}
    if "revision" in pin:
        git = ["git", "-C", str(root)]
        status = subprocess.check_output([*git, "status", "--porcelain", "--", str(root)], text=True)
        files = subprocess.check_output([*git, "ls-files", "--", str(root)], text=True).split()
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\x00")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        proof |= {
            "origin": subprocess.check_output([*git, "config", "--get", "remote.origin.url"], text=True).strip(),
            "revision": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
            "checkout_clean": not status.strip() and bool(files),
            # The same digest the registry adapter records as ``library_source_sha256``.
            "source_sha256": digest.hexdigest(),
        }
    else:
        distribution = importlib_metadata.distribution(package)
        # The RECORD is relative to the site-packages that holds the imported package, wherever a symlink exposes it
        # from; resolving the package directory checks the very files this process imports.
        site = root.parent
        checked = 0
        for entry in distribution.files or ():
            if entry.hash is None or entry.suffix == ".pyc":
                continue
            data = (site / entry).read_bytes()
            actual = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, data).digest()).rstrip(b"=").decode()
            if actual != entry.hash.value:
                raise RuntimeError(f"{package}: {entry} does not match the distribution RECORD")
            checked += 1
        proof |= {"record_verified": checked > 0, "files_verified": checked}
    return proof


SELECTORS = {
    cls._method_id: cls
    for cls in vars(roles).values()
    if isinstance(cls, type)
    and issubclass(cls, NativeSelector)
    and cls is not NativeSelector
}


def variance_filter_support(x: np.ndarray, selector: VarianceThreshold) -> np.ndarray:
    """Fit the prepared variance selector and return its input-order support."""
    return selector.fit(x).get_support()


def column_filter_support(
    method: str, x: np.ndarray, y: np.ndarray, threshold: float
) -> np.ndarray:
    """Fit the independent column filter on prepared calibration values."""
    if method == "filters.variance":
        return variance_filter_support(x, VarianceThreshold(threshold=threshold))
    if method != "filters.correlation":
        raise ValueError(f"{method} is not a column filter")
    nonconstant = np.ptp(x, axis=0) > 0
    support = np.zeros(x.shape[1], dtype=bool)
    if np.any(nonconstant):
        correlations = pearsonr(x[:, nonconstant], y.reshape(-1, 1), axis=0).statistic
        support[nonconstant] = np.abs(correlations) >= threshold
    return support


class MeasuredSelector(TransformerMixin, BaseEstimator):
    """Adapt both owner and reference selectors to the SDK's supervised transform protocol."""

    fit_rows: tuple[np.ndarray, np.ndarray] | None = None
    selected_columns: np.ndarray | None = None
    # The score receipt of an adapter that ranks stock scores (plsVarSel::RC); None for every other operand.
    score_receipt: dict | None = None

    def __init__(
        self,
        method: str,
        registry_id: str,
        params: dict,
        role: str,
        fold_ids: list[int] | None = None,
        alternative: str | None = None,
        native_probe: dict[str, str] | None = None,
    ):
        self.method = method
        self.registry_id = registry_id
        self.params = params
        self.role = role
        self.fold_ids = fold_ids
        self.alternative = alternative
        self.native_probe = native_probe

    def fit(self, X: np.ndarray, y: np.ndarray):
        if type(self).fit_rows is not None:
            raise RuntimeError(
                "The selection qualification profile expects one calibration fit"
            )
        type(self).fit_rows = (X.copy(), y.reshape(-1, 1).copy())
        if self.native_probe is not None:
            probe = self.native_probe
            mask, _ = probe_transform(
                Path(probe["executable"]), Path(probe["library"]), probe["revision"],
                probe["version"], self.method, self.params, X, None, y, None, False,
                role="selected_indices", threads=1, fold_ids=self.fold_ids,
                operator_trials=probe.get("operator_trials", 0),
                operator_measurements=probe.get("operator_measurements"),
            )
            support = mask[0]
        elif self.role == "binding" and self.method == INTERVAL_METHOD:
            # The public fixed-window selector uses three contiguous validation
            # folds on these fixtures rather than accepting a fold vector.
            expected = np.minimum(np.arange(len(X)) // (len(X) // 3), 2).tolist()
            if self.fold_ids != expected:
                raise ValueError(
                    "Archived interval folds differ from the public selector policy"
                )
            self.selector_ = Selector(
                method="interval_select",
                n_components=self.params["n_components"],
                method_params={
                    "interval_width": self.params["interval_width"],
                    "step": self.params["interval_step"],
                },
            ).fit(X, y.ravel())
            support = self.selector_.get_support(indices=False)
        elif self.role == "binding":
            folds = (
                {}
                if self.fold_ids is None
                else {"fold_ids": np.asarray(self.fold_ids, dtype=np.int64)}
            )
            selector = SELECTORS[self.method](**self.params)
            target = None if selector.input_requirements()["y"] == "none" else y
            self.selector_ = selector.fit(X, target, **folds)
            support = self.selector_.get_support(indices=False)
        elif self.method in COLUMN_REFERENCES:
            support = column_filter_support(
                self.method, X.astype(np.float64, copy=False),
                y.astype(np.float64, copy=False), self.params["threshold"],
            )
        elif self.role in {"reference", "third_party"}:
            x64 = X.astype(np.float64)
            spec = registry.get_method(self.registry_id)
            factory = (
                spec.r_reference
                if self.role == "reference"
                else dict(spec.extra_references)[self.alternative]
            )
            self.selector_ = factory(**self.params)
            if self.selector_ is None:
                raise RuntimeError(
                    f"Selector reference {self.alternative} is unavailable"
                )
            self.selector_.fit(x64, y.astype(np.float64).reshape(-1, 1))
            support = np.asarray(self.selector_.predict(x64)).ravel()
        else:
            raise ValueError(f"Unknown selector operand {self.role}")
        if (
            support.shape != (X.shape[1],)
            or not np.isin(support, (0, 1)).all()
            or not support.any()
        ):
            raise ValueError(
                "A fitted selector must emit a nonempty binary support mask for the input columns"
            )
        self.columns_ = np.flatnonzero(support)
        type(self).selected_columns = self.columns_
        recorder = getattr(getattr(self, "selector_", None), "score_receipt", None)
        type(self).score_receipt = recorder() if self.role == "third_party" and callable(recorder) else None
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.role == "binding" and self.native_probe is None:
            return self.selector_.transform(X)
        return X[:, self.columns_]


@register_controller
class CaptureSelection(OperatorController):
    captured: tuple[list[str], np.ndarray] | None = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        selector = context.with_partition("test").selector
        metadata = dataset.metadata(selector, columns=["sample_id"])
        type(self).captured = (metadata["sample_id"].to_list(), dataset.x(selector))
        return context, None


def sdk_select(
    scenario: str, inputs: dict, recipe: dict, *, native_probe: dict[str, str] | None = None,
) -> tuple[dict, dict, float]:
    """Run one real SDK transform and verify calibration-only fit and held-out projection."""
    step, observer = recipe["pipeline"]
    dataset = SpectroDataset(scenario)
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        data = inputs[role]
        dataset.add_samples(
            np.asarray(data["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in data["axis"]],
            header_unit=data["axis_unit"],
        )
        dataset.add_targets(np.asarray(data["y"], dtype=np.float32))
        dataset.add_metadata(np.array(data["sample_ids"])[:, None], ["sample_id"])

    operand = MeasuredSelector(
        step["method"],
        step["registry_id"],
        step["params"],
        step["operand"],
        inputs["fit"].get("fold_ids"),
        step.get("alternative"),
        native_probe=native_probe,
    )
    MeasuredSelector.fit_rows = MeasuredSelector.selected_columns = MeasuredSelector.score_receipt = (
        CaptureSelection.captured
    ) = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(workspace) / "pipeline.json"
        execution = write_sdk_pipeline(path, [operand, {observer["operator"]: True}])
        started = perf_counter()
        _, receipt = run_sdk_strict(
            str(path),
            dataset,
            engine=recipe.get("engine", SDK_ENGINE),
            workspace_path=workspace,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed_ms = (perf_counter() - started) * 1000
    fitted = MeasuredSelector.fit_rows
    columns = MeasuredSelector.selected_columns
    captured = CaptureSelection.captured
    if (
        any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught)
        or fitted is None
        or columns is None
        or captured is None
    ):
        raise RuntimeError(
            f"{scenario}: explicit SDK selector did not produce held-out observations"
        )
    for actual, expected in zip(
        fitted, (inputs["fit"]["x"], inputs["fit"]["y"]), strict=True
    ):
        if not np.array_equal(actual, expected):
            raise ValueError(
                f"{scenario}: selector fit did not receive exactly the archived calibration matrix and targets"
            )
    ids, values = captured
    evaluate = inputs["evaluate"]
    if ids != evaluate["sample_ids"] or not np.array_equal(
        values, np.asarray(evaluate["x"])[:, columns]
    ):
        raise ValueError(
            f"{scenario}: transformed SDK data differs from the selected input columns"
        )
    axis = np.asarray(evaluate["axis"], dtype=float)
    return (
        {
            "name": "selected-spectra",
            "sample_ids": ids,
            "values": values.tolist(),
            "dtype": str(values.dtype),
            "selected_columns": columns.tolist(),
            "selected_axis": axis[columns].tolist(),
            "selected_axis_unit": evaluate["axis_unit"],
            "axis_provenance": "Archived physical input coordinates indexed by fitted selector support",
        },
        {**receipt, "sdk_execution": execution},
        elapsed_ms,
    )


def column_filter_cases():
    for seed, n, p in ((1089, 48, 16), (1193, 58, 20)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p))
        x[:, 0] = 4.0
        y = 2.0 * x[:, 2] + x[:, 3]
        variance_input = x.copy()
        variance_input[:, 1] *= 0.05
        for method, matrix, thresholds in (
            ("filters.correlation", x, (0.2, 0.55)),
            ("filters.variance", variance_input, (0.0, 0.02)),
        ):
            for threshold in thresholds:
                label = method.split(".")[1] + f"-threshold{threshold}"
                params = {"threshold": threshold}
                yield Case(
                    method, label, seed, {"X": matrix, "Y": y[:, None]}, params, params
                )


def read_sealed(path: Path) -> dict:
    """Read one sealed run with its members exactly as stored (Python JSON keeps ``3.0`` a float, Core's reader does not).

    Every member is re-hashed against the container manifest, so a replay can only reproduce the archive's own bytes.
    """
    with zipfile.ZipFile(path) as container:
        manifest = json.loads(container.read("manifest.json"))
        records = {}
        for member in manifest["members"]:
            data = container.read(member["path"])
            if (
                len(data) != member["byte_length"]
                or hashlib.sha256(data).hexdigest() != member["sha256"]
            ):
                raise ValueError(f"{path}: member {member['path']} does not match its manifest")
            records[member["path"].removesuffix(".json")] = json.loads(data)
    if set(records) != {"dataset", "recipe", "run", "result"}:
        raise ValueError(f"{path}: unexpected member inventory {sorted(records)}")
    return {**records, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_base(directory: Path, method: str) -> dict:
    """Read the sealed runs of an earlier run of one method, keyed by (scenario, route)."""
    index = json.loads((directory / "comparison-index.json").read_bytes())
    if index["method_id"] != method:
        raise ValueError(f"{directory}: holds {index['method_id']}, not {method}")
    return {
        (case["id"], run["id"]): read_sealed(directory / run["archive"])
        for case in index["cases"]
        for run in case["runs"]
    }


def reused_run(record: dict, role: str, inputs: dict, recipe: dict, route: dict) -> dict:
    """An archived run replayed verbatim, once its dataset and recipe equal the regenerated ones."""
    if record["dataset"] != json.loads(json.dumps(inputs)) or record["recipe"] != recipe:
        raise ValueError(
            f"{record['run']['scenario']}/{role}: the archive was not produced from this dataset and recipe"
        )
    run = record["run"]
    if (run["role"], run["mode"]) != (role, "in-n4a"):
        raise ValueError(f"{run['scenario']}: archived run is not the {role} operand")
    return {
        **route,
        "role": role,
        "mode": "in-n4a",
        "recipe": record["recipe"],
        "outputs": record["result"]["outputs"],
        "metrics": record["result"].get("metrics", {}),
        "runtime": run["runtime"],
        "reused_archive_sha256": record["sha256"],
    }


def asserted_shape(recipe: dict) -> tuple | None:
    """The fit-matrix shape a recipe asserts in its parameters, or None when it asserts none."""
    params = recipe["pipeline"][0].get("params", {})
    return (params["n_samples"], params["n_features"]) if {"n_samples", "n_features"} <= params.keys() else None


def true_shape_recipe(recipe: dict, spec, case, shape: tuple[int, int]) -> tuple[dict, dict]:
    """The recipe of a third-party run that records the real fit shape, and the parameters it runs with.

    ``recipe`` is the legacy form (registry cell merged under the case parameters, so it asserts the cell's 200 x 40).
    The case's own parameters win, the shape is the matrix actually fitted, and every registry default the case does not
    set is named under ``ambient_parameters`` (see ``third_party_params``).
    """
    params, ambient = alternative_reference_params(spec, case, shape)
    if recipe["pipeline"][0].get("alternative") == "carsalgo":
        # Use the scenario seed as the stock selector's explicit random_state.
        params["seed"] = case.seed
        params["monte_carlo_runs"] = 50
    step = {**recipe["pipeline"][0], "params": params}
    if ambient:
        step["ambient_parameters"] = ambient
    return {**recipe, "pipeline": [step, *recipe["pipeline"][1:]]}, params


def experiment(
    method: str,
    library: Path,
    secondary_references: bool = False,
    base: dict | None = None,
    refresh_shape: bool = False,
) -> dict:
    """Run the operands of one method. With ``base``, every archived run is replayed verbatim and only the declared
    alternatives the base lacks are executed, so the extension keeps the earlier archives byte for byte.

    ``refresh_shape`` re-executes an archived third-party run live when its recipe asserts a fit-matrix shape that is not
    the shape it was fitted on (the registry cell's 200 x 40). The refreshed run keeps the case's dataset and parameters
    and records the true shape; it replaces the archived run only when it selects exactly the archived output, otherwise
    the archived run is replayed unchanged and the report names it as isolated with the parameters it asserted."""
    native_runtime, sdk_runtime = runtime_versions(library)
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    versions = registry.R_PACKAGE_VERSIONS
    rows = []
    shape_report = []
    fixture_method = INTERVAL_SELECTOR_METHOD if method == INTERVAL_METHOD else method
    for case in column_filter_cases() if method in COLUMN_REFERENCES else cases():
        # The ranked-selector variants are CLI-only registry campaign cells.
        if case.method != fixture_method or getattr(case, "variant", ""):
            continue
        x, y = (case.inputs[key].astype(np.float32) for key in ("X", "Y"))
        rng = np.random.default_rng(case.seed + 1)
        evaluate = rng.normal(size=(5, x.shape[1])).astype(np.float32)
        axis = (975 + np.arange(x.shape[1]) * 7.25).tolist()
        inputs = {
            "fit": {
                "x": x.tolist(),
                "y": y.tolist(),
                "axis": axis,
                "axis_unit": UNIT,
                "sample_ids": [f"calibration-{case.seed}-{i}" for i in range(len(x))],
            },
            "evaluate": {
                "x": evaluate.tolist(),
                "y": rng.normal(loc=300, size=(len(evaluate), 1))
                .astype(np.float32)
                .tolist(),
                "axis": axis,
                "axis_unit": UNIT,
                "sample_ids": [
                    f"evaluation-{case.seed}-{101 + i * 7}"
                    for i in range(len(evaluate))
                ],
            },
        }
        if "fold_ids" in case.inputs:
            inputs["fit"]["fold_ids"] = case.inputs["fold_ids"].tolist()
        identifier = f"{case.registry_method}-{x.shape[0]}x{x.shape[1]}-{case.seed}"
        if method in COLUMN_REFERENCES:
            reference_symbol, package = COLUMN_REFERENCES[method]
            reference_versions = {package: version(package)}
            profile = COLUMN_FILTER_PROFILE
        else:
            factory = registry.get_method(case.registry_method).r_reference
            if factory is None:
                raise ValueError(
                    f"{case.registry_method} has no reference route in the SDK selector cohort"
                )
            reference = factory(**case.reference_parameters)
            reference_symbol = type(reference).__name__
            reference_versions = {"R": versions["base"], "pls": versions["pls"]}
            profile = PROFILE
        runs = []
        operands = [
            (
                "binding",
                INTERVAL_OPERATOR
                if method == INTERVAL_METHOD
                else f"n4m.roles.{SELECTORS[method].__name__}",
                case.parameters,
                {**sdk_runtime, **native_runtime},
                None,
            ),
            (
                "reference",
                reference_symbol,
                case.reference_parameters,
                {
                    **sdk_runtime,
                    "reference_versions": reference_versions,
                },
                None,
            ),
        ]
        if secondary_references:
            # A registry cell without a stock counterpart (``variable_select_coef``) declares none and runs two operands.
            declared = alternatives(method, case.registry_method)
            for alternative, (package, operator, language, _) in declared.items():
                spec = registry.get_method(case.registry_method)
                # The earlier archives were recorded with the registry cell merged under the case parameters. Their
                # recipe must stay as sealed to be replayed; a run that does not exist yet gets the true shape below.
                legacy = {**spec.cell_params, **case.reference_parameters}
                operands.append(
                    ("third_party", operator, legacy, (package, language), alternative)
                )
        for role, operator, params, runtime, alternative in operands:
            recipe = {
                "language": "python",
                "profile": profile,
                "pipeline": [
                    {
                        "id": "test",
                        "kind": "selector",
                        "method": method,
                        "registry_id": case.registry_method,
                        "operator": operator,
                        "operand": role,
                        "params": params,
                    },
                    {
                        "id": "observe",
                        "kind": "selection_observer",
                        "operator": CAPTURE,
                    },
                ],
            }
            route = {}
            current = None
            if role == "third_party":
                recipe["pipeline"][0]["alternative"] = alternative
                route["id"] = f"python-third-party-{alternative}"
                current, current_params = true_shape_recipe(recipe, spec, case, x.shape)
            archived = (base or {}).get((identifier, route.get("id", f"python-{role}")))
            replayed = None
            if archived is not None:
                # An archive is the legacy form (the registry cell's shape) or, since the true-shape protocol, the current form.
                is_current = current is not None and archived["recipe"] == current
                replayed = reused_run(archived, role, inputs, current if is_current else recipe, route)
                if is_current or not (refresh_shape and role == "third_party"):
                    runs.append(replayed)
                    continue
            if base is not None and role != "third_party":
                raise ValueError(f"{identifier}: the base run has no {role} archive")
            if role == "third_party":
                package, language = runtime
                recipe, params = current, current_params
                adapter = dict(spec.extra_references)[alternative](**params)
                if adapter is None:
                    raise RuntimeError(
                        f"{method}: reference {alternative} is unavailable"
                    )
                runtime = {
                    **sdk_runtime,
                    "alternative": alternative,
                    "reference_versions": alternative_versions(package, language, adapter),
                    **({"reference_provenance": {package: source_proof(package)}} if language == "Python" else {}),
                }
                if dependencies := R_ALTERNATIVE_DEPENDENCIES.get(package):
                    runtime["reference_provenance"] = {package: {"dependencies": {
                        name: registry.R_PACKAGE_VERSIONS[name.lower()] for name in dependencies}}}
            try:
                output, receipt, elapsed_ms = sdk_select(identifier, inputs, recipe)
            except Exception as error:
                if replayed is None:
                    raise
                output = None
                reason = f"the live run with the true shape failed: {type(error).__name__}: {error}"
            else:
                reason = None
            if replayed is not None and output is not None and output != replayed["outputs"][0]:
                reason = "the live run with the true shape selected different columns than the archived run"
            if replayed is not None:
                shape_report.append(
                    {
                        "scope": identifier,
                        "route": route["id"],
                        "asserted_shape": list(asserted_shape(replayed["recipe"])),
                        "true_shape": list(x.shape),
                        "asserted_params": replayed["recipe"]["pipeline"][0]["params"],
                        "archived_sha256": replayed["reused_archive_sha256"],
                        "status": "refreshed" if reason is None else "isolated",
                        "reason": reason or "the live run with the true shape reproduced the archived output exactly",
                        "selected_columns": replayed["outputs"][0]["selected_columns"],
                    }
                )
                if reason is not None:
                    runs.append(replayed)
                    continue
            scores = MeasuredSelector.score_receipt
            runs.append(
                {
                    **route,
                    "role": role,
                    "mode": "in-n4a",
                    "recipe": recipe,
                    "outputs": [output],
                    "runtime": {
                        **runtime,
                        **({"reference_scores": scores} if scores is not None else {}),
                        "engine_receipt": receipt,
                        "execution_engine": receipt["engine"],
                        "elapsed_ms": elapsed_ms,
                        "timing_scope": "Full Python SDK selection and held-out projection capture",
                    },
                }
            )
        binding, reference, *others = [run["outputs"][0] for run in runs]
        comparisons = [compare_selection(binding, reference)]
        for run, output in zip(runs[2:], others, strict=True):
            comparisons.append(
                {
                    "route": run["id"],
                    "status": "informational",
                    "different_columns": compare_selection(output, reference)[
                        "different_columns"
                    ],
                }
            )
        rows.append(
            {
                "id": identifier,
                "inputs": inputs,
                "runs": runs,
                "comparisons": comparisons,
            }
        )
    return {"method_id": method, "cases": rows, "shape_refresh": shape_report}


def main() -> int:
    available = (
        {case.method for case in cases()} | COLUMN_REFERENCES.keys()
    ) & SELECTORS.keys()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=sorted(available | {INTERVAL_METHOD, INTERVAL_SELECTOR_METHOD}))
    parser.add_argument("--third-party", dest="secondary_references", action="store_true")
    parser.add_argument(
        "--extend",
        type=Path,
        help="Earlier run root: replay its archives verbatim and execute only the missing declared alternatives",
    )
    parser.add_argument(
        "--refresh-shape",
        action="store_true",
        help="With --extend: re-run archived third-party runs whose recipe asserts a false fit shape, keep the archive "
        "unchanged where the live run does not select exactly the same columns",
    )
    parser.add_argument(
        "--shape-report", type=Path, help="Write what --refresh-shape refreshed and what it isolated (must not exist)"
    )
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            archived = read_archive(archive, args.core_sdk, args.node)
            recipe = archived["recipe"]
            if recipe.get("profile") not in {PROFILE, COLUMN_FILTER_PROFILE}:
                raise ValueError("Unsupported selector qualification recipe")
            fresh, _, _ = sdk_select(
                archived["run"]["scenario"], archived["dataset"], recipe
            )
            report.append(
                {
                    "archive": str(archive),
                    # A run that recorded scores must reproduce them too; every other run records none.
                    "exact_replay": [fresh] == archived["result"]["outputs"]
                    and MeasuredSelector.score_receipt == archived["run"]["runtime"].get("reference_scores"),
                }
            )
        print(json.dumps(report, indent=2))
        return int(not all(item["exact_replay"] for item in report))
    if args.out is None or args.method is None:
        parser.error("--method and --out are required for new experiments")
    if args.secondary_references and args.method not in declared_methods():
        parser.error(f"--third-party supports: {', '.join(declared_methods())}")
    if args.extend and not args.secondary_references:
        parser.error("--extend adds declared third-party alternatives; pass --third-party")
    if args.refresh_shape and not args.extend:
        parser.error("--refresh-shape refreshes archives of an earlier run; pass --extend")
    if args.shape_report is not None and (not args.refresh_shape or args.shape_report.exists()):
        parser.error("--shape-report needs --refresh-shape and a path that does not exist")
    base = (
        load_base(args.extend / args.method, args.method)
        if args.extend
        else None
    )
    results = experiment(
        args.method, Path(os.environ["N4M_LIB_PATH"]), args.secondary_references, base, args.refresh_shape
    )
    reused = {
        (case["id"], run.get("id", f"python-{run['role']}")): run.pop(
            "reused_archive_sha256"
        )
        for case in results["cases"]
        for run in case["runs"]
        if "reused_archive_sha256" in run
    }
    collect(results, "test", args.out, args.core_sdk, args.node)
    if args.shape_report is not None:
        with args.shape_report.open("x", encoding="utf-8") as file:
            json.dump({"method": args.method, "refresh": results["shape_refresh"]}, file, indent=2, allow_nan=False)
            file.write("\n")
    # Sealing is deterministic: every replayed run must come back as the very archive it was read from.
    for (scenario, route), digest in reused.items():
        sealed = hashlib.sha256((args.out / scenario / f"{route}.n4a").read_bytes()).hexdigest()
        if sealed != digest:
            raise RuntimeError(f"{scenario}/{route}: the replayed archive differs from the base archive")
    return int(any(not row["comparisons"][0]["passed"] for row in results["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
