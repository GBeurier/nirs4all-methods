"""Measure standalone fold assignment through the Python SDK and seal results with Core."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from n4m.roles import (
    SPXY,
    BinnedStratifiedGroupKFold,
    KBinsStratified,
    KennardStone,
    KMeans,
    SPlitSplitter,
    SPXYFold,
    SPXYGroupFold,
    SystematicCircular,
)
from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.data.dataset import SpectroDataset
from scipy.spatial.distance import cdist

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_FOLDS_OPERATOR,
    SDK_ENGINE,
    collect,
    compare_fold_outputs,
    read_archive,
    run_sdk_strict,
    splitter_group_sha256,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualify_registry_splitters import (
    REFS,
    Case,
    cases,
    kennard_stone,
    scipy_spxy,
    sklearn_kbins,
    sklearn_kmeans,
    twinning,
)
from benchmarks.cross_binding.run_standalone_originals import mat, run_role_request
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

CAPTURE = "qualification_capture_folds"
METHODS = {
    cls._method_id.split(".")[-1]: cls
    for cls in (
        SPXY,
        BinnedStratifiedGroupKFold,
        KBinsStratified,
        KennardStone,
        KMeans,
        SPXYFold,
        SPXYGroupFold,
        SPlitSplitter,
        SystematicCircular,
    )
}


GROUPED_METHODS = {"binned_strat_group_kfold", "spxy_g_fold"}
X_ONLY_METHODS = {"kennard_stone", "kmeans", "split_splitter"}


@dataclass(frozen=True, kw_only=True)
class GroupedCase(Case):
    groups: np.ndarray


class IndependentSplitter:
    """Expose the independent reference through the SDK splitter protocol."""

    def __init__(
        self, method: str, params: dict, quantile_method: str | None = None
    ) -> None:
        self.method = method
        self.params = params
        self.quantile_method = quantile_method

    def input_requirements(self) -> dict[str, str]:
        return {"groups": "required" if self.method in GROUPED_METHODS else "none"}

    def split(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None
    ) -> Iterator[tuple]:
        yield from self.split_prepared(
            X.astype(np.float64, copy=False),
            y.astype(np.float64, copy=False).reshape(len(X), -1),
            groups,
        )

    def split_prepared(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None
    ) -> Iterator[tuple]:
        """Allocate complete folds from inputs already materialized in binary64."""
        params = self.params
        if self.method == "kennard_stone":
            # Methods holds out ceil(test_size * n) rows when n_train is not given.
            count = params.get("n_train") or len(X) - int(
                np.ceil(len(X) * params["test_size"])
            )
            yield kennard_stone(X, count)
        elif self.method == "spxy":
            yield scipy_spxy(X, y, params["test_size"])
        elif self.method == "kmeans":
            count = len(X) - int(np.ceil(len(X) * params["test_size"]))
            yield sklearn_kmeans(X, count, params["seed"])
        elif self.method == "kbins_stratified":
            yield sklearn_kbins(
                X,
                y,
                params["strategy"],
                params["seed"],
                quantile_method=self.quantile_method,
            )
        elif self.method == "split_splitter":
            start = int(np.random.default_rng(params["seed"]).random() * len(X))
            yield twinning_holdout(X, params["test_size"], start)
        elif self.method == "binned_strat_group_kfold":
            yield from binned_group_folds(y, groups, params)
        elif self.method == "spxy_g_fold":
            yield from spxy_group_folds(X, y, groups, params)
        elif self.method == "systematic_circular":
            yield systematic_split(y, params["test_size"], params["seed"])
        elif self.method == "spxy_fold":
            yield from spxy_folds(X, y, params["n_splits"], params["y_metric"])
        else:
            raise ValueError(f"Unknown independent splitter {self.method}")


@register_controller
class CaptureFolds(OperatorController):
    captured: list[dict] | None = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        selector = {"partition": "train"}
        row_ids = dataset.index_column("sample", selector)
        sample_ids = dataset.metadata(selector, columns=["sample_id"])[
            "sample_id"
        ].to_list()
        by_row = dict(zip(row_ids, sample_ids, strict=True))
        outputs = []
        for fold_index, (train, validation) in enumerate(dataset.folds):
            ranks = {
                by_row[row]: sign * rank
                for rows, sign in ((train, 1), (validation, -1))
                for rank, row in enumerate(rows, start=1)
            }
            if len(train) + len(validation) != len(by_row) or set(ranks) != set(
                sample_ids
            ):
                raise ValueError("Fold must partition the candidate cohort")
            outputs.append(
                {
                    "name": f"fold-{fold_index}",
                    "input_partition": "fit",
                    "sample_ids": sample_ids,
                    "values": [ranks[sample_id] for sample_id in sample_ids],
                }
            )
        type(self).captured = outputs
        return context, None


class XOnlyMethodsSplitter:
    """Expose the owner splitter's X-only inputs to the SDK signature inspection."""

    def __init__(self, splitter) -> None:
        self.splitter = splitter

    def split(self, X: np.ndarray) -> Iterator[tuple]:
        yield from self.splitter.split(X)


class GroupedMethodsSplitter:
    """Check the SDK group identities and pass their recorded int64 representation."""

    def __init__(self, splitter, group_ids: list[int]) -> None:
        self.splitter = splitter
        self.group_ids = group_ids

    def input_requirements(self) -> dict[str, str]:
        return {"groups": "required"}

    def split(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Iterator[tuple]:
        recorded = np.asarray(self.group_ids, dtype=np.int64)
        if not np.array_equal(np.asarray(groups, dtype=str), recorded.astype(str)):
            raise ValueError("The SDK supplied different calibration group IDs")
        yield from self.splitter.split(X, y, recorded)


class CppMethodsSplitter:
    """Run the C ABI splitter on the SDK's calibration rows and groups."""

    def __init__(self, method: str, params: dict, runner: dict, x_sha256: str,
                 y_sha256: str | None = None, groups_sha256: str | None = None):
        self.method = method
        self.params = params
        self.runner = runner
        self.x_sha256 = x_sha256
        self.y_sha256 = y_sha256
        self.groups_sha256 = groups_sha256

    def input_requirements(self) -> dict[str, str]:
        return {"groups": "none" if self.groups_sha256 is None else "required"}

    def split(self, X: np.ndarray, y=None, groups=None) -> Iterator[tuple]:
        actual_y = None if y is None else splitter_input_sha256(y)
        if splitter_input_sha256(X) != self.x_sha256 or actual_y != self.y_sha256:
            raise ValueError(f"{self.method}: SDK supplied different calibration inputs")
        observed_groups = np.asarray(groups, dtype="<i8") if groups is not None else None
        actual_groups = None if observed_groups is None else splitter_group_sha256(observed_groups)
        if actual_groups != self.groups_sha256:
            raise ValueError(f"{self.method}: SDK supplied different calibration group IDs")
        inputs = {"X": mat(X)}
        if y is not None:
            inputs["Y"] = mat(y)
        if observed_groups is not None:
            inputs["groups"] = observed_groups.tolist()
        request = {"id": self.method, "op": "procedure", "method_id": self.method,
                   "params": self.params, "inputs": inputs}
        for train, validation in run_role_request(self.runner, request)["folds"]:
            yield np.asarray(train, dtype=np.intp), np.asarray(validation, dtype=np.intp)


def splitter_input_sha256(values) -> str:
    matrix = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(matrix.tobytes()).hexdigest()


def twinning_reference_supported(x: np.ndarray, fraction: float) -> bool:
    """R Twinning is an external reference for this holdout.

    ``twinning::twin`` holds out ``ceil(n / r)`` rows for an integer ``r`` and
    standardizes the columns. A holdout of ``ceil(fraction * n)`` rows that no
    integer ``r`` gives, or an X without a varying column, has no external
    reference: such cells run Methods only.
    """
    rows = len(x)
    count = int(np.ceil(fraction * rows))
    if rows < 4 or not 0 < fraction < 1 or not 2 <= count <= (rows + 1) // 2:
        return False
    group_size = (rows + count - 1) // count
    return (rows + group_size - 1) // group_size == count and bool(np.any(x != x[0]))


def has_external_reference(method: str, case: Case) -> bool:
    """Whether the cell compares Methods with an independent reference."""
    if method != "split_splitter":
        return True
    return twinning_reference_supported(case.x, case.params["test_size"])


def twinning_holdout(x: np.ndarray, fraction: float, start: int) -> tuple:
    """R Twinning holdout of ``ceil(fraction * n)`` rows from ``start``."""
    if not twinning_reference_supported(x, fraction):
        raise ValueError(f"R Twinning is no reference for test_size {fraction} on {len(x)} rows")
    count = int(np.ceil(fraction * len(x)))
    return twinning(x, 1 / ((len(x) + count - 1) // count), start)


def systematic_split(y: np.ndarray, fraction: float, seed: int) -> tuple:
    count = len(y) - int(np.ceil(len(y) * fraction))
    offset = int(np.random.default_rng(seed).random() * len(y))
    order = np.roll(np.argsort(y[:, 0], kind="stable"), offset)
    positions = np.rint(np.arange(count) * (len(y) / count)).astype(np.int64)
    return order[positions], np.delete(order, positions)


def spxy_folds(
    X: np.ndarray, y: np.ndarray, count: int, metric: str
) -> Iterator[tuple]:
    distance = cdist(X, X)
    distance /= distance.max()
    if metric == "euclidean":
        dy = cdist(y, y)
        distance += dy / dy.max()
    elif metric == "hamming":
        distance += cdist(y, y, metric="hamming") > 0
    seeds = np.argsort(distance.mean(axis=1), kind="stable")[-count:]
    folds = [[seed] for seed in seeds]
    remaining = set(range(len(X))) - set(seeds)
    while remaining:
        for fold in folds:
            if not remaining:
                break
            sample = max(remaining, key=lambda row: distance[row, fold].min())
            remaining.remove(sample)
            fold.append(sample)
    for fold in folds:
        yield np.setdiff1d(np.arange(len(X)), fold), np.sort(fold)


def binned_group_folds(
    y: np.ndarray, groups: np.ndarray, params: dict
) -> Iterator[tuple]:
    """Independently allocate first-observed group strata to the recorded folds."""
    target = y.ravel()
    bins = params["n_bins"]
    count = params["n_splits"]
    if params["strategy"] == "uniform":
        edges = np.linspace(target.min(), target.max(), bins + 1)[1:-1]
        strata = np.searchsorted(edges, target, side="right")
    else:
        ranks = np.argsort(np.argsort(target, kind="stable"))
        strata = ranks * bins // len(target)
    first_stratum = {}
    for group, stratum in zip(groups, strata, strict=True):
        first_stratum.setdefault(group, stratum)
    ordered_groups = []
    draws = np.random.default_rng(params["seed"])
    for stratum in range(bins):
        members = [
            group for group, observed in first_stratum.items() if observed == stratum
        ]
        if params["shuffle"]:
            for i in range(len(members) - 1, 0, -1):
                j = int(draws.random() * (i + 1))
                members[i], members[j] = members[j], members[i]
        ordered_groups.extend(members)
    assignment = {group: pos % count for pos, group in enumerate(ordered_groups)}
    fold_ids = np.array([assignment[group] for group in groups])
    for fold in range(count):
        yield np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)


def spxy_group_folds(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, params: dict
) -> Iterator[tuple]:
    """Apply the independent SPXY reference to one representative per group."""
    order = np.array(list(dict.fromkeys(groups)))
    statistic = np.mean if params["aggregation"] == "mean" else np.median
    x_group = np.stack([statistic(X[groups == label], axis=0) for label in order])
    y_group = np.stack([statistic(y[groups == label], axis=0) for label in order])
    for _, validation in spxy_folds(
        x_group, y_group, params["n_splits"], params["y_metric"]
    ):
        membership = np.isin(groups, order[validation])
        yield np.flatnonzero(~membership), np.flatnonzero(membership)


def splitter_operator(inputs: dict, recipe: dict, *, native_runner: dict | None = None):
    """Resolve the actual method or reference splitter."""
    split, _ = recipe["pipeline"]
    if native_runner:
        fit = inputs["fit"]
        y = np.asarray(fit["y"], dtype=np.float32) if split["adapter"] != "x-only" else None
        groups = np.asarray(fit["groups"], dtype="<i8") if split.get("group_by") else None
        method = split["method"]
        if not method.startswith("splitters."):
            method = f"splitters.{method}"
        operator = CppMethodsSplitter(
            method, split["params"], native_runner, splitter_input_sha256(fit["x"]),
            None if y is None else splitter_input_sha256(y),
            None if groups is None else splitter_group_sha256(groups),
        )
    else:
        method = split["method"]
        native = METHODS[method]
        operator = {
            f"n4m.roles.{native.__name__}": lambda: native(**split["params"]),
            REFERENCES[method][0]: lambda: IndependentSplitter(
                method, split["params"], split.get("quantile_method")
            ),
        }[split["operator"]]()
    if split["adapter"] == "x-only":
        operator = XOnlyMethodsSplitter(operator)
    elif not native_runner and split.get("group_by") and split["operator"] == f"n4m.roles.{native.__name__}":
        operator = GroupedMethodsSplitter(operator, inputs["fit"]["groups"])
    return operator


def sdk_split(
    scenario: str, inputs: dict, recipe: dict, *, native_runner: dict | None = None,
) -> tuple[list[dict], dict, float]:
    """Capture SDK fold assignments; positive ordinal is train, negative is validation."""
    split, observer = recipe["pipeline"]
    operator = splitter_operator(inputs, recipe, native_runner=native_runner)
    dataset = SpectroDataset(scenario)
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        block = inputs[role]
        x = np.asarray(block["x"], dtype=np.float32)
        y = np.asarray(block["y"], dtype=np.float32)
        dataset.add_samples(x, indexes={"partition": partition})
        dataset.add_targets(y)
        metadata = {"sample_id": block["sample_ids"]}
        if "groups" in block:
            metadata["cv_group"] = block["groups"]
        dataset.add_metadata(pl.DataFrame(metadata))
        selector = {"partition": partition}
        for saved, original in ((dataset.x(selector), x), (dataset.y(selector), y)):
            if saved.dtype != original.dtype or not np.array_equal(saved, original):
                raise ValueError(
                    f"{scenario}: SDK changed the {partition} input {original.shape} {original.dtype} to {saved.shape} {saved.dtype}"
                )
    CaptureFolds.captured = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(workspace) / "pipeline.json"
        execution = write_sdk_pipeline(path, [
            {"split": operator, "group_by": split["group_by"]} if split.get("group_by") else operator,
            {observer["operator"]: True},
        ])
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
    if (
        any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught)
        or not CaptureFolds.captured
    ):
        raise RuntimeError(
            f"{scenario}: explicit SDK splitter did not produce any folds"
        )
    if split.get("group_by"):
        cohort = inputs["fit"]
        group_by_id = dict(zip(cohort["sample_ids"], cohort["groups"], strict=True))
        validation_counts = dict.fromkeys(group_by_id, 0)
        for fold in CaptureFolds.captured:
            train_groups, validation_groups = set(), set()
            for identifier, rank in zip(
                fold["sample_ids"], fold["values"], strict=True
            ):
                if rank > 0:
                    train_groups.add(group_by_id[identifier])
                else:
                    validation_counts[identifier] += 1
                    validation_groups.add(group_by_id[identifier])
            if train_groups & validation_groups:
                raise ValueError(
                    f"{scenario}: a group appears in both train and validation"
                )
        if any(count != 1 for count in validation_counts.values()):
            raise ValueError(
                f"{scenario}: grouped K-fold validation must cover every sample once"
            )
    return CaptureFolds.captured, {**receipt, "sdk_execution": execution}, elapsed_ms


def split_cases(method: str) -> Iterator[Case]:
    if method == "systematic_circular":
        for n in (17, 40, 59):
            for seed in (0, 17):
                y = (
                    np.random.default_rng(227)
                    .permutation(np.arange(n) // 2)
                    .reshape(-1, 1)
                )
                yield Case(
                    method,
                    f"{n}-seed{seed}",
                    np.zeros_like(y),
                    {"test_size": 0.3, "seed": seed},
                    systematic_split,
                    y,
                )
    elif method == "spxy_fold":
        for n, p in ((48, 9), (24, 24), (15, 42)):
            rng = np.random.default_rng(413)
            x = rng.standard_t(4, size=(n, p)) * np.geomspace(0.01, 100, p) + 35
            y = np.column_stack((x[:, 2] + rng.normal(size=n), rng.normal(size=n)))
            for metric in ("x_only", "euclidean", "hamming"):
                targets = y >= np.median(y, axis=0) if metric == "hamming" else y
                yield Case(
                    method,
                    f"{n}x{p}-{metric}",
                    x,
                    {"n_splits": 3, "y_metric": metric},
                    spxy_folds,
                    targets,
                )
    elif method == "binned_strat_group_kfold":
        rng = np.random.default_rng(43)
        groups = rng.permutation(np.arange(210) % 70) * 7 - 111
        y = rng.permutation(np.arange(len(groups)) // 2).reshape(-1, 1)
        for count in (2, 4):
            for strategy in ("uniform", "quantile"):
                for shuffle in (False, True):
                    yield GroupedCase(
                        method,
                        f"{count}fold-{strategy}-shuffle{int(shuffle)}",
                        np.zeros_like(y),
                        {
                            "n_splits": count,
                            "n_bins": 3,
                            "strategy": strategy,
                            "shuffle": shuffle,
                            "seed": 43,
                        },
                        binned_group_folds,
                        y,
                        groups=groups,
                    )
        for n in (5, 10):
            y = np.arange(n, dtype=float).reshape(-1, 1)
            yield GroupedCase(
                method,
                f"default-sparse-strata-{n}-groups",
                y.copy(),
                {"n_splits": 5, "n_bins": 5, "strategy": "uniform", "shuffle": True, "seed": 0},
                binned_group_folds,
                y,
                groups=100 + np.arange(n),
            )
    elif method == "spxy_g_fold":
        for n, p in ((52, 9), (24, 24), (15, 42)):
            rng = np.random.default_rng(413)
            x = rng.standard_t(4, size=(n, p)) * np.geomspace(0.01, 100, p) + 35
            y = np.column_stack((x[:, 2] + rng.normal(size=n), rng.normal(size=n)))
            groups = np.random.default_rng(815).permutation(np.arange(n) % 8) * 4 - 15
            for aggregation in ("mean", "median"):
                yield GroupedCase(
                    method,
                    f"{n}x{p}-{aggregation}",
                    x,
                    {
                        "n_splits": 3,
                        "y_metric": "euclidean",
                        "aggregation": aggregation,
                    },
                    spxy_group_folds,
                    y,
                    groups=groups,
                )
    else:
        yield from (case for case in cases() if case.method == method)


REFERENCES = {
    **REFS,
    "binned_strat_group_kfold": (
        "NumPy seeded group allocation",
        "numpy",
        "numpy-binned-group-fold-v1",
    ),
    "spxy_g_fold": (
        "SciPy distances and round-robin maximin group representatives",
        "scipy",
        "scipy-spxy-group-fold-v1",
    ),
    "systematic_circular": (
        "NumPy circular offset and evenly spaced ranks",
        "numpy",
        "numpy-circular-v1",
    ),
    "spxy_fold": (
        "SciPy distances and round-robin maximin",
        "scipy",
        "scipy-maximin-fold-v1",
    ),
}


def case_inputs(case: Case) -> dict:
    """Materialize one fixture as the fit cohort plus a retained sentinel row."""
    x = case.x.astype(np.float32)
    y = case.y if case.y is not None else np.arange(len(x), dtype=float).reshape(-1, 1)
    y = y.astype(np.float32)
    inputs = {
        "fit": {
            "x": x.tolist(),
            "y": y.tolist(),
            "sample_ids": [f"specimen-{31 * i + 17}" for i in range(len(x))],
        },
        # A declared test partition keeps SDK's single holdout assignment in CV form.
        # Its sentinel never participates in the split or appears in the fold output.
        "evaluate": {
            "x": [x[0].tolist()],
            "y": [y[0].tolist()],
            "sample_ids": ["retained-sentinel"],
        },
    }
    if isinstance(case, GroupedCase):
        groups = case.groups.tolist()
        inputs["fit"]["groups"] = groups
        inputs["evaluate"]["groups"] = [max(groups) + 1]
    return inputs


def experiment(method: str, library: Path, *, default_quantile: bool = False) -> dict:
    native_runtime, sdk_runtime = runtime_versions(library)
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    reference, package, profile = REFERENCES[method]
    if package in {"prospectr", "twinning"}:
        from benchmarks.parity_timing.registry import _r_package_versions

        versions = _r_package_versions()
        reference_versions = {"R": versions["base"], package: versions[package]}
    else:
        dependencies = {
            "scikit-learn": ("numpy", "scipy", "scikit-learn"),
            "scipy": ("numpy", "scipy"),
            "numpy": ("numpy",),
        }
        reference_versions = {dep: version(dep) for dep in dependencies[package]}
    rows = []
    for case in split_cases(method):
        if default_quantile and case.params["strategy"] != "quantile":
            continue
        scenario = case.label.replace("/", "-")
        if default_quantile:
            scenario += "-sklearn-default"
        inputs = case_inputs(case)
        runs = []
        roles = [
            (
                "binding",
                f"n4m.roles.{METHODS[method].__name__}",
                {**sdk_runtime, **native_runtime},
            ),
        ]
        if has_external_reference(method, case):
            roles.append(
                ("reference", reference, {**sdk_runtime, "reference_versions": reference_versions})
            )
        # A cell without an external reference runs Methods only.
        for role, operator, runtime in roles:
            recipe = {
                "language": "python",
                "profile": "sdk-fold-membership-v1",
                "comparison_scope": "exploratory_default_quantile"
                if default_quantile
                else "matched",
                "pipeline": [
                    {
                        "id": "test",
                        "kind": "splitter",
                        "method": method,
                        "operator": operator,
                        "adapter": "x-only"
                        if role == "binding" and method in X_ONLY_METHODS
                        else "y",
                        "params": case.params,
                    },
                    {"id": "observe", "kind": "fold_observer", "operator": CAPTURE},
                ],
            }
            if (
                role == "reference"
                and not default_quantile
                and method == "kbins_stratified"
                and case.params["strategy"] == "quantile"
            ):
                # Methods computes linear percentiles. Recent sklearn changed its default.
                recipe["pipeline"][0]["quantile_method"] = "linear"
            if method in GROUPED_METHODS:
                recipe["pipeline"][0]["group_by"] = "cv_group"
            outputs, receipt, elapsed_ms = sdk_split(scenario, inputs, recipe)
            runs.append(
                {
                    "mode": "in-n4a",
                    "role": role,
                    "recipe": recipe,
                    "outputs": outputs,
                    "runtime": {
                        **runtime,
                        "engine_receipt": receipt,
                        "execution_engine": receipt["engine"],
                        "reference_profile": profile,
                        "elapsed_ms": elapsed_ms,
                        "timing_scope": "Full Python SDK split and fold capture",
                    },
                    "metrics": {"elapsed_ms": elapsed_ms},
                }
            )
        comparisons = [
            {
                "name": "SDK-hosted Methods and SDK-hosted independent reference",
                **compare_fold_outputs(runs[0]["outputs"], runs[1]["outputs"]),
            }
        ] if len(runs) == 2 else []
        rows.append(
            {"id": scenario, "inputs": inputs, "runs": runs, "comparisons": comparisons}
        )
    return {"method_id": f"splitters.{method}", "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--cpp-role-runner", type=Path, help="Standalone role runner required by C++ fold archives")
    parser.add_argument(
        "--default-quantile",
        action="store_true",
        help="Archive the exploratory sklearn default quantile comparison",
    )
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            archived = read_archive(archive, args.core_sdk, args.node)
            recipe = archived["recipe"]
            if recipe.get("profile") != "sdk-fold-membership-v1":
                raise ValueError("Unsupported splitter qualification recipe")
            runner = None
            run = archived["run"]
            if recipe["pipeline"][0]["operator"] == CPP_FOLDS_OPERATOR:
                from n4m._ffi import library_path

                from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
                    PYTHON_SDK_IDENTITY,
                )

                if args.cpp_role_runner is None:
                    parser.error("Pass --cpp-role-runner for a C++ fold archive")
                executable = args.cpp_role_runner.resolve(strict=True)
                library = Path(library_path()).resolve()
                native, sdk = runtime_versions(library)
                runtime = run["runtime"]
                if (any(sdk.get(key) != runtime.get(key) for key in PYTHON_SDK_IDENTITY)
                        or native["native_library_sha256"] != runtime["native_library_sha256"]
                        or hashlib.sha256(executable.read_bytes()).hexdigest() != runtime["native_probe_sha256"]):
                    raise ValueError(f"{archive.name}: replay requires the recorded SDK, library and C++ runner")
                runner = {"executable": str(executable), "library": str(library),
                          "revision": runtime["library_revision"], "version": runtime["library_version"]}
            fresh, route, _ = sdk_split(
                run["scenario"], archived["dataset"], recipe, native_runner=runner
            )
            outcome = compare_fold_outputs(fresh, archived["result"]["outputs"])
            report.append(
                {
                    "archive": str(archive),
                    "exact_replay": outcome["order_differences"] == 0
                    and (runner is None or route == run["runtime"]["engine_receipt"]),
                    **outcome,
                }
            )
        print(json.dumps(report, indent=2))
        return int(not all(item["exact_replay"] for item in report))
    if args.out is None or args.method is None:
        parser.error("--method and --out are required for new experiments")
    if args.default_quantile and args.method != "kbins_stratified":
        parser.error("--default-quantile requires --method kbins_stratified")
    results = experiment(
        args.method,
        Path(os.environ["N4M_LIB_PATH"]),
        default_quantile=args.default_quantile,
    )
    collect(results, "test", args.out, args.core_sdk, args.node)
    return int(
        any(not c["passed"] for row in results["cases"] for c in row["comparisons"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
