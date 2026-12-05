"""The strict archived named-axis profile: input, axis, unit and order checks, and a whole-system smoke."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.matched_route_evidence import edge, recompute
from benchmarks.cross_binding.run_archived_wasm_transforms import SDK_WRAPPERS, plan
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    digest,
    named_axis_inputs,
    published_axis,
    verify_named_axis_run,
)

METHOD = "preprocessing.resampling.axis_unit_conversion"
RAW = [1242.2360248447205, 1449.2753623188405, 1694.915254237288]
STEP = {"operator": "n4m.roles.AxisUnitConversion", "id": "transform",
        "params": {"source_unit": "cm-1", "target_unit": "nm", "spectral_density": False}}
MANIFEST = {METHOD: {"params": [{"name": name} for name in STEP["params"]],
                     "inputs": {"y": "optional", "axis": "required", "target_domain": "none"},
                     "capabilities": ["transform"]}}


def partition(ids, rows):
    return {"sample_ids": ids, "x": rows, "x_dtype": "float32", "axis": [4100.0, 4800.0, 5900.0], "axis_unit": "cm-1"}


def dataset():
    return {"fit": partition(["f1", "f2"], [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]),
            "evaluate": partition(["e1", "e2"], [[0.75, 0.5, 0.25], [8.0, 4.0, 2.0]])}


def output(values=((0.5, 0.25, 0.125), (1.0, 2.0, 4.0))):
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": published_axis(RAW), "raw_fitted_axis": RAW,
            "axis_unit": "nm", "dtype": "float32", "shape": [2, 3], "values": [list(row) for row in values]}


def host_output(**changes):
    return {**output(), "axis": list(RAW), "dtype": "float64", **changes}


def source(data=None, out=None):
    return {"recipe": {"language": "Python", "pipeline": [STEP, {"id": "observer", "operator": "qualification_capture_spectra"}]},
            "dataset": data or dataset(), "result": {"outputs": [out or output()]}}


def compare(**changes):
    runs = {"python": {"outputs": [output()]}, "wasm": {"outputs": [host_output(**changes)]}}
    return edge(runs, "python", "wasm", "pipeline_binding_vs_portable", {"atol": 0.0, "rtol": 0.0},
                binary32_right=True, named_axis=True)


def mutate(path, value):
    data = dataset()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_the_strict_profile_returns_the_binary64_inputs_and_axis():
    inputs = named_axis_inputs(dataset(), output())
    assert sorted(inputs) == ["axis", "x_eval", "x_train", "y_train"]
    assert inputs["axis"].tolist() == [4100.0, 4800.0, 5900.0]
    assert inputs["y_train"].tolist() == [[0.0], [1.0]]  # row-ordinal target of a target-free archive


@pytest.mark.parametrize("data", [
    mutate(("evaluate", "axis"), [4100.0, 4800.0, 5900.5]),
    mutate(("evaluate", "axis_unit"), "nm"),
    mutate(("fit", "axis_unit"), ""),
    mutate(("evaluate", "sample_ids"), ["f1", "e2"]),
    mutate(("fit", "x"), [[0.1, 0.25, 0.125], [1.0, 2.0, 4.0]]),
    mutate(("fit", "x_dtype"), "float64"),
    {**dataset(), "target_domain": {}},
], ids=["axis", "unit", "no-unit", "overlap", "binary64", "dtype", "partition"])
def test_the_strict_profile_refuses_an_input_that_changes_the_archived_meaning(data):
    with pytest.raises(ValueError, match="not a strict archived named-axis case"):
        named_axis_inputs(data, output())


@pytest.mark.parametrize("changes", [
    {"sample_ids": ["e2", "e1"]}, {"shape": [3, 2]}, {"axis": published_axis(RAW)[:2] + [1.0]},
    {"raw_fitted_axis": [*RAW[:2], RAW[2] + 1e-6]}, {"axis_unit": ""},
], ids=["order", "shape", "axis-width", "published-not-raw", "no-unit"])
def test_the_strict_profile_refuses_an_output_off_its_identities(changes):
    with pytest.raises(ValueError, match="not a strict archived named-axis case"):
        named_axis_inputs(dataset(), {**output(), **changes})


def test_the_host_axis_is_compared_with_the_exact_raw_fitted_axis():
    check = compare()
    assert (check["status"], check["axis_basis"], check["max_abs_error"]) == ("pass", "raw_fitted_axis", 0.0)
    assert recompute(check, {"python": {"outputs": [output()]}, "wasm": {"outputs": [host_output()]}}) == check
    # The published (rounded) axis is not the host's: the old profile compares it and refuses the exact one.
    runs = {"python": {"outputs": [output()]}, "wasm": {"outputs": [host_output()]}}
    with pytest.raises(ValueError, match="different axis"):
        edge(runs, "python", "wasm", "pipeline_binding_vs_portable", {"atol": 0.0, "rtol": 0.0})


@pytest.mark.parametrize("changes,message", [
    ({"axis": [RAW[0], RAW[1], float(np.nextafter(RAW[2], np.inf))]}, "differs from the raw_fitted_axis"),
    ({"axis": published_axis(RAW)}, "differs from the raw_fitted_axis"),
    ({"axis_unit": "cm-1"}, "different axis_unit"),
    ({"sample_ids": ["e2", "e1"]}, "different sample_ids"),
    ({"values": [[0.5, 0.25], [1.0, 2.0]], "shape": [2, 2]}, "different shapes"),
], ids=["one-ulp", "rounded-axis", "unit", "order", "shape"])
def test_a_host_output_off_the_axis_unit_order_or_shape_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        compare(**changes)


def test_a_source_without_a_raw_axis_is_compared_with_its_archived_axis():
    out = {key: value for key, value in output().items() if key != "raw_fitted_axis"}
    runs = {"python": {"outputs": [{**out, "axis": list(RAW)}]}, "wasm": {"outputs": [host_output()]}}
    check = edge(runs, "python", "wasm", "pipeline_binding_vs_portable", {"atol": 0.0, "rtol": 0.0},
                 binary32_right=True, named_axis=True)
    assert check["axis_basis"] == "archived_axis"


def test_the_gate_admits_the_profile_only_when_asked():
    roles = {"n4m.roles.AxisUnitConversion": METHOD}
    assert plan(METHOD, source(), MANIFEST, roles)[0] == "unsupported_fit_input_profile"
    gap, detail = plan(METHOD, source(), MANIFEST, roles, axis_profile=True)
    assert gap is None
    assert detail["recipe"] == {"language": "JavaScript", "inputProfile": NAMED_AXIS_PROFILE,
                                "pipeline": [{"class": f"n4m:{METHOD}", "params": STEP["params"]}, WASM_TERMINAL]}
    gap, detail = plan(METHOD, source(mutate(("evaluate", "axis_unit"), "nm")), MANIFEST, roles, axis_profile=True)
    assert gap == "invalid_named_axis_input" and "recipe" not in detail


def test_the_harness_wrappers_map_to_their_methods():
    assert SDK_WRAPPERS == {"MethodsSdkResampler": "preprocessing.resampling.resampler",
                            "MethodsSdkSplice": "preprocessing.signal_conversion.splice_correction"}


def host_record(**runtime):
    inputs = named_axis_inputs(dataset(), output())
    fingerprints = {key: digest(value) for key, value in inputs.items()}
    return {"recipe": {"language": "JavaScript", "inputProfile": NAMED_AXIS_PROFILE, "pipeline": [
                {"class": f"n4m:{METHOD}", "params": STEP["params"]}, WASM_TERMINAL]},
            "run": {"runtime": {"effective_input_raw_f64le_sha256": fingerprints, "axis_steps": [
                {"step": 0, "methodId": METHOD, "basis": "owner_fit_result", "fitAxisVerified": True}], **runtime}},
            "result": {"outputs": [host_output()]}}


def test_the_host_run_is_checked_against_the_verified_source():
    native, comparison = source(), {"axis_basis": "raw_fitted_axis"}
    verify_named_axis_run(METHOD, native, host_record(), comparison, WASM_TERMINAL)
    broken = {
        "inputs": {"effective_input_raw_f64le_sha256": {"axis": "0" * 64}},
        "steps": {"axis_steps": []},
        "unverified": {"axis_steps": [{"step": 0, "basis": "caller", "fitAxisVerified": False}]},
    }
    for name, runtime in broken.items():
        record = host_record()
        record["run"]["runtime"].update(runtime)
        with pytest.raises(ValueError, match="differs from its verified source"):
            verify_named_axis_run(METHOD, native, record, comparison, WASM_TERMINAL)
    other = host_record()
    other["recipe"]["pipeline"][0]["params"] = {**STEP["params"], "spectral_density": True}
    with pytest.raises(ValueError, match="the named-axis recipe"):
        verify_named_axis_run(METHOD, native, other, comparison, WASM_TERMINAL)
    with pytest.raises(ValueError, match="the recorded axis basis"):
        verify_named_axis_run(METHOD, native, host_record(), {"axis_basis": "archived_axis"}, WASM_TERMINAL)
    shifted = host_record()
    shifted["result"]["outputs"][0]["axis"] = [*RAW[:2], float(np.nextafter(RAW[2], np.inf))]
    with pytest.raises(ValueError, match="the owner-stated output axis and unit"):
        verify_named_axis_run(METHOD, native, shifted, comparison, WASM_TERMINAL)


# Whole system: the real typed Core WASM collector on the staged cases, then the existing stager.
SMOKE = {name: os.environ.get(f"N4M_NAMED_AXIS_{name}") for name in ("PREVIEW", "CORE_DIR", "METHODS", "REVISION")}


@pytest.mark.skipif(not all(SMOKE.values()), reason="needs N4M_NAMED_AXIS_{PREVIEW,CORE_DIR,METHODS,REVISION}")
def test_the_typed_core_route_collects_verifies_replays_and_stages_a_real_case(tmp_path):
    method = "preprocessing.resampling.resampler"
    repository, preview, core_dir = Path(__file__).resolve().parents[3], Path(SMOKE["PREVIEW"]), Path(SMOKE["CORE_DIR"])
    core = core_dir / "src" / "index.js"
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repository), os.environ.get("PYTHONPATH", "")])}
    collect = tmp_path / "wasm"
    subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.run_archived_wasm_transforms",
                    "--evidence", str(preview), "--revision", SMOKE["REVISION"], "--core-sdk", str(core),
                    "--methods-sdk", SMOKE["METHODS"], "--output", str(collect), "--method", method, "--named-axis"],
                   check=True, cwd=repository, env=environment, capture_output=True)
    summary = json.loads((collect / "summary.json").read_bytes())
    assert summary["counts"]["measured_cases"] == 2 and summary["counts"]["not_run"] == {}
    assert summary["counts"]["comparisons"] == {"pass": 2} and summary["counts"]["replays"] == {"pass": 2}
    # The stager: the method's staged cases plus the typed Core runtime.
    subset = tmp_path / "preview"
    shutil.copytree(preview / method, subset / method)
    (subset / "index.json").write_text(json.dumps({method: json.loads((preview / "index.json").read_bytes())[method]}))
    for name in ("src", "native"):
        shutil.copytree(core_dir / name, subset / "runtime" / "core" / name)
    shutil.copy(core_dir / "package.json", subset / "runtime" / "core" / "package.json")
    staged = tmp_path / "staged"
    subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.stage_spectral_sdk_preview", "--preview", str(subset),
                    "--out", str(staged), "--core-sdk", str(core), "--methods-sdk", SMOKE["METHODS"],
                    "--spectral-host-replays", str(collect / "evidence")],
                   check=True, cwd=repository, env=environment, capture_output=True)
    scenarios = json.loads((staged / "index.json").read_bytes())[method]["scenarios"]
    assert len(scenarios) == 2
    for scenario in scenarios:
        (variant,) = scenario["variants"]
        assert (variant["name"], variant["nativeCheck"], variant["nativeDelta"]["value"]) == ("Core WASM SDK", "pass", 0.0)
        assert "stated by the fitted Methods state" in variant["note"]
