# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Supervised Mixup and LocalMixup through the SDK ``sample_augmentation`` step.

The recipe is ``[{sample_augmentation: {transformers: [n4m.roles.<Role>(...)], count: 1,
selection: "all", variation_scope: "batch"}}, observer]`` run by ``nirs4all.run`` with the
legacy engine. The SDK controller calls the role once with ``return_lineage=True`` on the
non-excluded training rows and records each generated row with both parents, the primary
weight and the mixed target. The observer only reads those rows back from the SDK dataset.

With the C++ operator, the same unchanged SDK controller runs, and the one role call it makes
is executed by the standalone C ABI role runner instead of the Python binding. The parameters
the SDK set and the matrices it passed are checked against the recipe and the archived rows.
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import mock

import nirs4all
import numpy as np
from n4m import roles
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    MIXED_CALIBRATION,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.pipeline_qualification import (
    SDK_MIXTURE_CAPTURE as CAPTURE,
)
from benchmarks.cross_binding.run_standalone_originals import (
    mat,
    matrix_of,
    run_role_request,
)
from benchmarks.cross_binding.run_transform_qualification import spectra

CONTROL = {"count": 1, "selection": "all", "variation_scope": "batch"}
METHODS = ("augmentation.mixup.mixup", "augmentation.mixup.local_mixup")


@register_controller
class CaptureSdkMixture(OperatorController):
    """Read generated rows, SDK lineage and targets back from the SDK dataset (no mutation)."""

    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        train, test = {"partition": "train"}, {"partition": "test"}
        rows = dataset._indexer.x_indices(train).tolist()
        base = dataset._indexer.x_indices(train, include_augmented=False).tolist()
        lineage = dataset.mixture_lineage(rows)
        names = dataset.metadata(train, columns=["sample_id"], include_augmented=False)["sample_id"].to_list()
        labels = dict(zip(base, names, strict=True))
        generated = [row for row, entry in zip(rows, lineage, strict=True) if entry is not None]
        position = {row: i for i, row in enumerate(rows)}
        picked = [position[row] for row in generated]
        x, y = dataset.x(train), dataset.y(train).reshape(-1)
        type(self).captured = {
            "generated": generated,
            "lineage": [entry for entry in lineage if entry is not None],
            "labels": labels,
            "x": x[picked],
            "y": y[picked],
            "axis": dataset.wavelengths_nm(),
            "axis_unit": dataset.header_unit(0),
            "base": (dataset.x(train, include_augmented=False),
                     dataset.y(train, include_augmented=False).reshape(-1), [labels[b] for b in base]),
            "test": (dataset.x(test), dataset.y(test).reshape(-1),
                     dataset.metadata(test, columns=["sample_id"])["sample_id"].to_list()),
            "untouched_rows": [row for row, entry in zip(rows, lineage, strict=True) if entry is None] == base,
        }
        return context, None


def mixture_ids(scenario: str, count: int) -> list[str]:
    return [f"{scenario}-mixture-{i + 1}" for i in range(count)]


def raw_sha256(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def runner_lineage(runner: dict, method: str, params: dict, x: np.ndarray, y: np.ndarray) -> dict:
    """One standalone C ABI role-runner call with lineage, in the shape the n4m role returns."""
    request = {"id": method, "op": "procedure", "method_id": method,
               "params": {**params, "return_lineage": True}, "inputs": {"X": mat(x), "Y": mat(y)}}
    result = run_role_request(runner, request)["result"]
    kinds = {name: entry["kind"] for name, entry in result.items()}
    if kinds != {"X": "double_matrix", "Y": "double_matrix", "partner_indices": "int64_vector",
                 "primary_weights": "double_matrix"}:
        raise ValueError(f"{method}: unexpected C++ mixture entries {kinds}")
    return {"X": matrix_of(result["X"]["value"]), "Y": matrix_of(result["Y"]["value"]),
            "partner_indices": np.asarray(result["partner_indices"]["value"], dtype=np.int64),
            "primary_weights": matrix_of(result["primary_weights"]["value"])}


@contextmanager
def cpp_role_execution(method: str, params: dict, runner: dict, inputs: dict):
    """Execute the one role call of the SDK controller with the standalone C++ role runner.

    The SDK controller selects supervised mixtures by the ``n4m.roles`` type of the role, so the
    role keeps its type and only its native call is routed to the runner. The call must carry the
    recipe parameters with ``return_lineage`` and the archived calibration rows and targets.
    """
    factory = roles.method_class(method)
    fit = inputs["fit"]
    expected = {"x": raw_sha256(np.asarray(fit["x"], dtype=np.float32)),
                "y": raw_sha256(np.asarray(fit["y"], dtype=np.float32).reshape(-1, 1))}
    calls: list[dict] = []

    def run(role, X, y=None, **extra):
        if calls or extra or type(role) is not factory:
            raise ValueError(f"{method}: the SDK made an unexpected role call")
        given = role.get_params()
        if given != {**params, "return_lineage": True}:
            raise ValueError(f"{method}: the SDK set role parameters {given}, not the recipe's")
        x = np.asarray(X, dtype=np.float64)
        target = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
        call = {"call": "mixture", "params": given, "x_shape": list(x.shape), "y_shape": list(target.shape),
                "x_raw_f64le_sha256": raw_sha256(x), "y_raw_f64le_sha256": raw_sha256(target)}
        if (call["x_raw_f64le_sha256"], call["y_raw_f64le_sha256"]) != (expected["x"], expected["y"]):
            raise ValueError(f"{method}: the SDK passed other calibration rows or targets than the archive")
        calls.append(call)
        return runner_lineage(runner, method, params, x, target)

    with mock.patch.object(factory, "run", run):
        yield calls
    if len(calls) != 1:
        raise ValueError(f"{method}: the SDK made {len(calls)} role calls instead of one")


def sdk_mixture(scenario: str, inputs: dict, recipe: dict, *, native_runner: dict | None = None):
    """Run the recipe through ``nirs4all.run``; return the mixture, engine receipt, time and role calls."""
    if recipe["engine"] != "legacy" or [node["id"] for node in recipe["pipeline"]] != [
        "sample-control", "augmenter", "observer"
    ]:
        raise ValueError(f"{scenario}: unexpected SDK recipe")
    control, transform, observer = recipe["pipeline"]
    method = transform["method"]
    factory = roles.method_class(method)
    cpp = transform["operator"] == CPP_AUGMENTATION_OPERATOR
    if (method not in METHODS or control["operator"] != "sample_augmentation" or control["params"] != CONTROL
            or observer["operator"] != CAPTURE
            or transform["operator"] not in {f"n4m.roles.{factory.__name__}", CPP_AUGMENTATION_OPERATOR}):
        raise ValueError(f"{scenario}: the recipe is not the supported supervised mixture step")
    if cpp and native_runner is None:
        raise ValueError(f"{scenario}: the C++ mixture requires the standalone role runner")
    data = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        data.add_samples(np.asarray(block["x"], dtype=np.float32), indexes={"partition": partition},
                         headers=[str(v) for v in block["axis"]], header_unit=block["axis_unit"])
        data.add_targets(np.asarray(block["y"], dtype=np.float64))
        data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])
    CaptureSdkMixture.captured = None
    calls: list[dict] = []
    with TemporaryDirectory() as work, warnings.catch_warnings(record=True) as caught, redirect_stdout(sys.stderr):
        warnings.simplefilter("always")
        steps = [{"sample_augmentation": {"transformers": [{"class": f"n4m.roles.{factory.__name__}",
                                                           "params": transform["params"]}], **control["params"]}},
                 {CAPTURE: True}]
        path = Path(work) / "pipeline.json"
        receipt = write_sdk_pipeline(path, steps)
        start = perf_counter()
        if cpp:
            with cpp_role_execution(method, transform["params"], native_runner, inputs) as calls:
                nirs4all.run(str(path), data, engine=recipe["engine"], workspace_path=work, save_artifacts=False,
                             save_charts=False, refit=False, verbose=0)
        else:
            nirs4all.run(str(path), data, engine=recipe["engine"], workspace_path=work, save_artifacts=False,
                         save_charts=False, refit=False, verbose=0)
        elapsed = (perf_counter() - start) * 1000
    receipts = [json.loads(str(w.message)) for w in caught if w.category.__name__ == "LegacyEngineUsageWarning"]
    seen = CaptureSdkMixture.captured
    if len(receipts) != 1 or receipts[0]["engine"] != "legacy" or seen is None:
        raise ValueError(f"{scenario}: the explicit legacy SDK recipe did not capture mixed rows")
    for (x, y, ids), role in ((seen["base"], "fit"), (seen["test"], "evaluate")):
        block = inputs[role]
        if ids != block["sample_ids"] or not np.array_equal(x, block["x"]) or not np.array_equal(y, block["y"]):
            raise ValueError(f"{scenario}: the SDK step changed original {role} rows")
    if not seen["untouched_rows"] or seen["axis_unit"] != inputs["fit"]["axis_unit"]:
        raise ValueError(f"{scenario}: unexpected SDK row layout")
    labels = seen["labels"]
    output = spectra(mixture_ids(scenario, len(seen["generated"])), seen["axis"], seen["x"],
                     "SDK SpectroDataset.wavelengths_nm()")
    output.update(
        axis_unit=seen["axis_unit"],
        partition=MIXED_CALIBRATION,
        parent_ids=[[labels[primary], labels[partner]] for primary, partner, _ in seen["lineage"]],
        parent_weights=[[weight, 1 - weight] for _, _, weight in seen["lineage"]],
        y=seen["y"].tolist(),
        sdk_sample_ids=seen["generated"],
        sdk_parent_sample_ids=[[primary, partner] for primary, partner, _ in seen["lineage"]],
    )
    return output, {**receipts[0], "sdk_execution": receipt}, elapsed, calls


def lineage_output(scenario: str, inputs: dict, mixed, targets, partners, weights, provenance: str) -> dict:
    """A mixture computed outside the SDK, keyed by the archived calibration IDs."""
    fit = inputs["fit"]
    ids = fit["sample_ids"]
    output = spectra(mixture_ids(scenario, len(ids)), fit["axis"], mixed, provenance)
    output.update(
        axis_unit=fit["axis_unit"],
        partition=MIXED_CALIBRATION,
        parent_ids=[[ids[i], ids[int(p)]] for i, p in enumerate(partners)],
        parent_weights=[[float(w), 1 - float(w)] for w in np.asarray(weights).ravel()],
        y=np.asarray(targets, dtype=np.float64).ravel().tolist(),
    )
    return output


def standalone_mixture(scenario: str, inputs: dict, method: str, params: dict, runner: dict) -> dict:
    """The C++ role runner called directly on the archived calibration rows (no SDK)."""
    fit = inputs["fit"]
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float32).astype(np.float64)[:, None]
    result = runner_lineage(runner, method, params, x, y)
    return lineage_output(scenario, inputs, result["X"], result["Y"], result["partner_indices"],
                          result["primary_weights"], "Recorded calibration axis")
