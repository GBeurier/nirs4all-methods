"""Verify that the standalone route compares the actual archived stock prediction."""

from copy import deepcopy

import pytest

from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.stock_prediction_reference import _direct_row


def test_direct_scope_keeps_the_stock_version_and_rejects_mismatched_sdk_results():
    method = "models.multiblock.rosa"
    case = {"id": "test", "label": "Synthetic", "tolerance": 1e-8}
    recipe = {"language": "R", "pipeline": [{"call": "multiblock::rosa"}]}
    inputs = {"x_train": "x", "y_train": "y", "x_eval": "held-out"}
    runtime = {"language_version": "4.3.3", "library": "multiblock", "library_version": "0.8.10",
               "dataset_sha256": "dataset", "effective_input_sha256": inputs, "native_sha256": "library"}
    build = {"library_revision": "revision", "library_version": "1.6.0", "library_sha256": "library",
             "native_probe_sha256": "probe", "build_preset": "dev-release"}
    output = {"name": "prediction", "sample_ids": ["one", "two"], "values": [[2.0], [3.0]]}
    native = {"outputs": [{**output, "values": [[2.0], [3.0 + 1e-10]]}]}
    reference = {"mode": "out-n4a", "role": "third_party", "recipe": recipe, "runtime": runtime,
                 "outputs": [output]}
    stock = {"result": {"outputs": [deepcopy(output)]},
             "run": {"runtime": {**runtime, "stock_source_archive_sha256": "stock"}}}
    direct = {"case": "test", "stockArchiveSha256": "stock", "native": native, "reference": reference,
              "nativeBuild": build, "effectiveInputs": inputs,
              "comparison": recompute({"left": "cpp", "right": "r", "metric": "rmse_rel", "tolerance": 1e-8},
                                      {"cpp": native, "r": reference})}
    named = {"symbol": "multiblock::rosa", "language": "R", "version": "0.8.10"}
    args = ({"recipe": recipe, "effective": inputs}, {"datasetSha256": "dataset"}, stock, named, build)
    row = _direct_row(method, case, direct, *args)
    assert row["reference"]["version"] == "0.8.10"
    assert row["native"]["referenceDelta"]["value"] == direct["comparison"]["value"] > 0

    reference["runtime"]["library_version"] = "0.8.11"
    with pytest.raises(ValueError, match="differ from the matched SDK scope"):
        _direct_row(method, case, direct, *args)

    reference["runtime"]["library_version"] = "0.8.10"
    output["values"][0] = [2.002]
    with pytest.raises(ValueError, match="differ from the matched SDK scope"):
        _direct_row(method, case, direct, *args)
