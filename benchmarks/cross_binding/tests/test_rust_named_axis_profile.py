"""The Core Rust route of the strict archived named-axis profile: shared verifier, collector and stager."""

import hashlib
import json
import os
import zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cross_binding.rust_pls_qualification import (
    collect_rust_transforms as rust,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    RUST_NAMED_AXIS_API,
    RUST_NAMED_AXIS_FIT_INPUT,
    WASM_TERMINAL,
    digest,
    named_axis_inputs,
    published_axis,
    verify_named_axis_run,
)
from benchmarks.cross_binding.stage_spectral_sdk_preview import _archived_rust_spectra

METHOD = "preprocessing.resampling.axis_unit_conversion"
RAW = [1242.2360248447205, 1449.2753623188405, 1694.915254237288]
PARAMS = {"source_unit": "cm-1", "target_unit": "nm", "spectral_density": False}
STEP = {"operator": "n4m.roles.AxisUnitConversion", "id": "transform", "params": PARAMS}


def partition(ids, rows):
    return {"sample_ids": ids, "x": rows, "x_dtype": "float32", "axis": [4100.0, 4800.0, 5900.0], "axis_unit": "cm-1"}


def dataset():
    return {"fit": partition(["f1", "f2"], [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]),
            "evaluate": partition(["e1", "e2"], [[0.75, 0.5, 0.25], [8.0, 4.0, 2.0]])}


def output():
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": published_axis(RAW), "raw_fitted_axis": RAW,
            "axis_unit": "nm", "dtype": "float32", "shape": [2, 3], "values": [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]}


def native():
    return {"recipe": {"language": "Python", "pipeline": [STEP, {"id": "observer",
                                                                 "operator": "qualification_capture_spectra"}]},
            "dataset": dataset(), "result": {"outputs": [output()]}}


def rust_record():
    inputs = named_axis_inputs(dataset(), output())
    return {
        "recipe": {"language": "Rust", "engine": "nirs4all-core-role-pipeline", "compute_dtype": "float64",
                   "input_profile": NAMED_AXIS_PROFILE, "fit_inputs": {"axis": RUST_NAMED_AXIS_FIT_INPUT},
                   "pipeline": [{"id": "transform", "operator": f"n4m:{METHOD}", "params": PARAMS},
                                {"id": "terminal", "operator": WASM_TERMINAL["class"],
                                 "params": WASM_TERMINAL["params"]}]},
        "run": {"runtime": {"execution_api": RUST_NAMED_AXIS_API, "calibration_target": "row_ordinal",
                            "effective_input_raw_f64le_sha256": {k: digest(v) for k, v in inputs.items()},
                            "axis_steps": [{"step": 0, "method_id": METHOD, "basis": "owner_fit_result",
                                            "fit_axis_verified": True}]}},
        "result": {"outputs": [{**output(), "axis": list(RAW), "dtype": "float64"}]},
    }


COMPARISON = {"axis_basis": "raw_fitted_axis"}


def refused(record, check, comparison=COMPARISON):
    with pytest.raises(ValueError, match=check):
        verify_named_axis_run(METHOD, native(), record, comparison, WASM_TERMINAL)


def test_the_shared_verifier_reads_the_rust_receipt_form():
    verify_named_axis_run(METHOD, native(), rust_record(), COMPARISON, WASM_TERMINAL)
    for change in ({"input_profile": None}, {"inputProfile": NAMED_AXIS_PROFILE, "input_profile": None},
                   {"pipeline": [{"id": "transform", "operator": f"n4m:{METHOD}",
                                  "params": {**PARAMS, "spectral_density": True}}]}):
        record = rust_record()
        record["recipe"].update(change)
        refused(record, "the named-axis recipe")
    record = rust_record()
    record["run"]["runtime"]["effective_input_raw_f64le_sha256"] = {"axis": "0" * 64}
    refused(record, "the archived binary64 inputs and axis")
    for step in ({"basis": "owner_fit_result", "fit_axis_verified": False},
                 {"basis": "owner_fit_result", "fitAxisVerified": True},  # the WASM key is not the Rust one
                 {"basis": "owner_axis", "fit_axis_verified": True}):  # the R basis is not a Core basis
        record = rust_record()
        record["run"]["runtime"]["axis_steps"] = [step]
        refused(record, "owner-verified axis steps")
    shifted = rust_record()
    shifted["result"]["outputs"][0]["axis"] = [*RAW[:2], float(np.nextafter(RAW[2], np.inf))]
    refused(shifted, "the owner-stated output axis and unit")
    relabelled = rust_record()
    relabelled["result"]["outputs"][0]["axis_unit"] = "cm-1"
    refused(relabelled, "the owner-stated output axis and unit")
    refused(rust_record(), "the recorded axis basis", {"axis_basis": "archived_axis"})


# The sealed Rust receipts of the e1168a37 typed cases and their source preview, when present.
RUNS = Path(os.environ.get("N4M_RUST_NAMED_AXIS_RUNS", "/nonexistent"))
PREVIEW = Path(os.environ.get("N4M_RUST_NAMED_AXIS_PREVIEW", "/nonexistent"))
LIBRARY = Path(os.environ.get("N4M_RUST_NAMED_AXIS_LIBRARY", "/nonexistent"))
REVISION = os.environ.get("N4M_RUST_NAMED_AXIS_REVISION", "")
REAL = pytest.mark.skipif(not (RUNS.is_dir() and PREVIEW.is_dir() and LIBRARY.is_file()),
                          reason="needs N4M_RUST_NAMED_AXIS_{RUNS,PREVIEW,LIBRARY,REVISION}")
CASE = ("preprocessing.resampling.resampler", "linear-nonuniform-contracting")


def zipped(archive):
    """The qualification records of an archive with the digests Core reports."""
    with zipfile.ZipFile(archive) as package:
        records = {name: json.loads(package.read(f"{name}.json")) for name in ("dataset", "recipe", "run", "result")}
        data = package.read("dataset.json")
    return {**records, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "datasetSha256": hashlib.sha256(data).hexdigest()}


@REAL
@pytest.mark.parametrize("linkage", ["dynamic", "linked"])
def test_the_collector_checks_a_real_rust_named_axis_run(linkage):
    method, case = CASE
    source = zipped(PREVIEW / method / case / "python-binding.n4a")
    raw = json.loads((RUNS / linkage / "raw" / method / f"{case}.json").read_bytes())
    args = SimpleNamespace(linkage=linkage, native_library=LIBRARY, revision=REVISION,
                           rust_executable=RUNS.parent / "bin" / f"host-{linkage}")
    params = source["recipe"]["pipeline"][0]["params"]
    detail = {"recipe": {"language": "JavaScript", "inputProfile": NAMED_AXIS_PROFILE,
                         "pipeline": [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL]}}
    library_sha = hashlib.sha256(LIBRARY.resolve().read_bytes()).hexdigest()
    executable_sha = rust.file_sha(args.rust_executable)
    record = rust.archived_rust_case(source, deepcopy(raw), detail, {}, case, args, library_sha, executable_sha)
    (comparison,) = record["comparisons"]
    assert record["runs"][0]["runtime"]["rust_executable_sha256"] == executable_sha
    assert comparison["status"] == "pass" and comparison["axis_basis"] == "archived_axis"
    for path, value in ((("recipe", "fit_inputs"), {}), (("recipe", "input_profile"), None),
                        (("runtime", "axis_steps"), []), (("runtime", "calibration_target"), "archived_binary32"),
                        (("runtime", "execution_api"), "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform")):
        altered = deepcopy(raw)
        altered[path[0]][path[1]] = value
        with pytest.raises(ValueError):
            rust.archived_rust_case(source, altered, detail, {}, case, args, library_sha, executable_sha)
    relabelled = deepcopy(raw)
    relabelled["outputs"][0]["axis_unit"] = "nm"
    with pytest.raises(ValueError):
        rust.archived_rust_case(source, relabelled, detail, {}, case, args, library_sha, executable_sha)


@REAL
@pytest.mark.parametrize("linkage", ["dynamic", "linked"])
def test_the_stager_checks_a_real_sealed_rust_receipt(linkage):
    method, case = CASE
    native = zipped(PREVIEW / method / case / "python-binding.n4a")
    root = RUNS / linkage / "evidence" / method
    (indexed,) = [item for item in json.loads((root / "comparison-index.json").read_bytes())["cases"]
                  if item["id"] == case]
    (run,) = indexed["runs"]
    archived = zipped(root / run["archive"])
    comparison = {**indexed["comparisons"][0], "primary_run": "python-binding"}
    item = {"id": case}
    _archived_rust_spectra(method, item, native, archived, run, comparison)
    alterations = {
        "API": lambda record, _: record["run"]["runtime"].update(execution_api="x"),
        "calibration target": lambda record, _: record["run"]["runtime"].update(calibration_target="archived_binary32"),
        "fit input": lambda record, _: record["recipe"].update(fit_inputs={}),
        "unverified step": lambda record, _: record["run"]["runtime"]["axis_steps"][0].update(fit_axis_verified=False),
        "profile": lambda record, _: record["recipe"].pop("input_profile"),
        "step id": lambda record, _: record["recipe"]["pipeline"][0].update(id="learner"),
        "axis basis": lambda _, compared: compared.pop("axis_basis"),
        "other linkage": lambda record, _: record["run"]["runtime"].update(
            methods_binding_linkage="linked" if linkage == "dynamic" else "dynamic"),
    }
    for alter in alterations.values():
        record, compared = deepcopy(archived), deepcopy(comparison)
        alter(record, compared)
        with pytest.raises(ValueError):
            _archived_rust_spectra(method, item, native, record, run, compared)
