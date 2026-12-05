"""The R SDK route of the strict archived named-axis profile: host typing, verifier and a whole-system smoke."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_archived_r_transforms import plan_options
from benchmarks.cross_binding.run_matched_transform_hosts import (
    host_run,
    run_host,
    sha,
    stage,
)
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    digest,
    named_axis_inputs,
    verify_named_axis_run,
)
from benchmarks.cross_binding.tests.test_named_axis_profile import (
    METHOD,
    RAW,
    STEP,
    dataset,
    host_output,
    output,
    source,
)

R_STEPS = [{"method_id": METHOD, "basis": "owner_axis", "fit_axis_verified": True, "fit_axis_unit": "cm-1"}]
ARGS = SimpleNamespace(revision="e" * 40, library_sha="2" * 64)


def case(profile=NAMED_AXIS_PROFILE):
    inputs = named_axis_inputs(dataset(), output())
    return {"method": METHOD, "id": "case", "dataset": dataset(), "input_profile": profile,
            "steps": [{"class": f"n4m:{METHOD}", "params": STEP["params"]}, WASM_TERMINAL],
            "source": {"sha256": "a" * 64, "datasetSha256": "d" * 64},
            "inputs": {"sha256": {key: digest(value) for key, value in inputs.items()},
                       "shapes": {key: list(value.shape) for key, value in inputs.items()}}}


def r_result(**changes):
    """One role_transform.R result of the typed route, as the driver writes it."""
    staged = case()
    result = {
        "id": "case", "effective_input_raw_f64le_sha256": staged["inputs"]["sha256"],
        "effective_input_shapes": staged["inputs"]["shapes"],
        "axis": [f"{value:.17g}" for value in RAW], "axis_unit": "nm",
        "axis_unit_basis": ["owner", "fit_declaration"], "axis_defined_by": 1, "axis_steps": R_STEPS,
        "steps": [{"method_id": METHOD, "role": "transformer"}, {"method_id": "models.regularized.ridge", "role": "regressor"}],
        "fitted_state_replay_exact": True, "fitted_envelope_sha256": "f" * 64,
        "terminal_prediction_raw_f64le_sha256": "t" * 64, "sample_ids": ["e1", "e2"], "shape": [2, 3],
        "values": [f"{value:.17g}" for row in output()["values"] for value in row],
    }
    return {**result, **changes}


def test_the_r_host_keeps_the_axis_and_unit_its_fitted_state_states():
    run = host_run("r", case(), r_result(), {"sdk": "nirs4all"}, ARGS)
    (out,) = run["outputs"]
    assert (out["axis"], out["axis_unit"]) == (RAW, "nm")
    assert out["axis_provenance"] == "Methods fitted state (R SDK nirs4all_spectral_axis)"
    assert run["recipe"] == {"language": "R", "pipeline": case()["steps"], "inputProfile": NAMED_AXIS_PROFILE}
    assert run["runtime"]["axis_steps"] == R_STEPS and run["runtime"]["engine"] == "nirs4all-r-sdk"


@pytest.mark.parametrize("changes", [
    {"axis_steps": []},
    {"axis_steps": [{**R_STEPS[0], "fit_axis_verified": False}]},
    {"axis_unit": ""},
], ids=["no-steps", "unverified", "no-unit"])
def test_the_r_host_refuses_an_output_axis_it_did_not_verify(changes):
    with pytest.raises(ValueError, match="did not state a verified output axis"):
        host_run("r", case(), r_result(**changes), {}, ARGS)


def test_the_r_host_refuses_other_inputs_or_a_width_off_its_stated_axis():
    other = r_result()
    other["effective_input_raw_f64le_sha256"] = {**other["effective_input_raw_f64le_sha256"], "axis": "0" * 64}
    with pytest.raises(ValueError, match="host inputs or state differ"):
        host_run("r", case(), other, {}, ARGS)
    with pytest.raises(ValueError, match="host inputs or state differ"):
        host_run("r", case(), r_result(axis=[f"{value:.17g}" for value in RAW[:2]]), {}, ARGS)


def test_only_named_axis_cases_ask_the_driver_for_the_typed_route():
    named = {"terminal_row_targets": True, "input_profile": NAMED_AXIS_PROFILE}
    assert plan_options(named) == {"binary32_targets": True, "record_refusal": True,
                                   "terminal_row_targets": True, "axis_profile": True}
    assert "axis_profile" not in plan_options({**named, "input_profile": "archived-python-sdk-spectra-v1"})


def r_record(steps=R_STEPS, language="R"):
    inputs = named_axis_inputs(dataset(), output())
    return {"recipe": {"language": language, "inputProfile": NAMED_AXIS_PROFILE, "pipeline": [
                {"class": f"n4m:{METHOD}", "params": STEP["params"]}, WASM_TERMINAL]},
            "run": {"runtime": {"effective_input_raw_f64le_sha256": {key: digest(value) for key, value in inputs.items()},
                                "axis_steps": steps}},
            "result": {"outputs": [host_output()]}}


def test_the_verifier_reads_each_host_in_its_own_sdk_terms():
    comparison = {"axis_basis": "raw_fitted_axis"}
    verify_named_axis_run(METHOD, source(), r_record(), comparison, WASM_TERMINAL)
    core = [{"step": 0, "methodId": METHOD, "basis": "owner_fit_result", "fitAxisVerified": True}]
    for record in (r_record(steps=core), r_record(language="JavaScript"), r_record(language="Octave"),
                   r_record(steps=[{**R_STEPS[0], "basis": "undefined"}])):
        with pytest.raises(ValueError, match="owner-verified axis steps"):
            verify_named_axis_run(METHOD, source(), record, comparison, WASM_TERMINAL)


# Whole system: the real R SDK collector and stager on staged cases, and the owner's unit refusal.
SMOKE = {name: os.environ.get(f"N4M_R_NAMED_AXIS_{name}") for name in (
    "PREVIEW", "CORE", "METHODS", "REVISION", "LIBRARY", "R_SDK", "R_SDK_REVISION")}
NEEDS_R = pytest.mark.skipif(not all(SMOKE.values()), reason="needs N4M_R_NAMED_AXIS_* and an R with nirs4all/n4m")


def collect(tmp_path, *extra):
    repository = Path(__file__).resolve().parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repository), os.environ.get("PYTHONPATH", "")])}
    out = tmp_path / "r"
    child = subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.run_archived_r_transforms",
                            "--preview", SMOKE["PREVIEW"], "--methods-sdk", SMOKE["METHODS"], "--native-library",
                            SMOKE["LIBRARY"], "--r-sdk-source", SMOKE["R_SDK"], "--core-sdk", SMOKE["CORE"],
                            "--out", str(out), "--revision", SMOKE["REVISION"], "--r-sdk-revision",
                            SMOKE["R_SDK_REVISION"], "--method", "preprocessing.resampling.resampler", *extra],
                           cwd=repository, env=environment, capture_output=True, text=True, check=False)
    return child, json.loads((out / "summary.json").read_bytes()), out, repository, environment


@NEEDS_R
def test_the_default_profile_keeps_the_named_axis_methods_unsupported(tmp_path):
    child, summary, *_ = collect(tmp_path)
    assert child.returncode == 1 and summary["measured"] == 0
    assert {row["reason"] for row in summary["refusals"]} == {"unsupported_fit_input_profile"}


@NEEDS_R
def test_the_typed_r_route_collects_replays_and_stages_a_real_case(tmp_path):
    child, summary, out, repository, environment = collect(tmp_path, "--named-axis")
    assert child.returncode == 0, child.stderr
    assert (summary["measured"], summary["replays"], summary["failures"]) == (2, {"pass": 2}, [])
    method, preview = "preprocessing.resampling.resampler", Path(SMOKE["PREVIEW"])
    subset = tmp_path / "preview"
    shutil.copytree(preview / method, subset / method)
    (subset / "index.json").write_text(json.dumps({method: json.loads((preview / "index.json").read_bytes())[method]}))
    staged = tmp_path / "staged"
    subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.stage_spectral_sdk_preview", "--preview", str(subset),
                    "--out", str(staged), "--core-sdk", SMOKE["CORE"], "--spectral-host-replays", str(out)],
                   check=True, cwd=repository, env=environment, capture_output=True)
    for scenario in json.loads((staged / "index.json").read_bytes())[method]["scenarios"]:
        (variant,) = scenario["variants"]
        assert (variant["name"], variant["nativeCheck"], variant["nativeDelta"]["value"]) == ("R SDK", "pass", 0.0)
        assert "nirs4all_spectral_axis, equal to the archived axis" in variant["note"]


@NEEDS_R
def test_the_r_sdk_refuses_a_held_out_axis_in_another_unit(tmp_path):
    """The driver states nothing itself: the owner refuses a held-out unit off the fitted state."""
    method = "preprocessing.resampling.resampler"
    archive = Path(SMOKE["PREVIEW"]) / method / "linear-nonuniform-expanding" / "python-binding.n4a"
    with zipfile.ZipFile(archive) as package:
        data = json.loads(package.read("dataset.json"))
        params = json.loads(package.read("recipe.json"))["pipeline"][0]["params"]
    data["evaluate"]["axis_unit"] = "nm" if data["evaluate"]["axis_unit"] != "nm" else "cm-1"
    steps = [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL]
    work = tmp_path / "work"
    items = [("other-unit", *stage(work, "other-unit", "r", json.dumps(data).encode(), steps))]
    library = Path(SMOKE["LIBRARY"]).resolve()
    args = SimpleNamespace(native_library=library, library_sha=sha(library.read_bytes()), r_sdk_source=Path(SMOKE["R_SDK"]),
                           r_sdk_revision=SMOKE["R_SDK_REVISION"], rscript="Rscript")
    result = run_host("r", work, items, args, {"other-unit": plan_options(
        {"terminal_row_targets": True, "input_profile": NAMED_AXIS_PROFILE})})
    (row,) = result["results"]
    assert "the declared axis unit" in row["refusal"] and "differs from the unit" in row["refusal"]
