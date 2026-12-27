"""R runs of the strict archived named-axis profile: the verifier reads sealed ones, and the R collector makes no new one."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    digest,
    named_axis_inputs,
    verify_named_axis_run,
)
from benchmarks.cross_binding.tests.test_named_axis_profile import (
    METHOD,
    STEP,
    dataset,
    host_output,
    output,
    source,
)

R_STEPS = [{"method_id": METHOD, "basis": "owner_axis", "fit_axis_verified": True, "fit_axis_unit": "cm-1"}]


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


# The real R SDK collector.
SMOKE = {name: os.environ.get(f"N4M_R_NAMED_AXIS_{name}") for name in (
    "PREVIEW", "CORE", "METHODS", "REVISION", "LIBRARY", "R_SDK", "R_SDK_REVISION")}
NEEDS_R = pytest.mark.skipif(not all(SMOKE.values()), reason="needs N4M_R_NAMED_AXIS_* and an R with nirs4all/n4m")


def collect(tmp_path):
    repository = Path(__file__).resolve().parents[3]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repository), os.environ.get("PYTHONPATH", "")])}
    out = tmp_path / "r"
    child = subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.run_archived_r_transforms",
                            "--preview", SMOKE["PREVIEW"], "--methods-sdk", SMOKE["METHODS"], "--native-library",
                            SMOKE["LIBRARY"], "--r-sdk-source", SMOKE["R_SDK"], "--core-sdk", SMOKE["CORE"],
                            "--out", str(out), "--revision", SMOKE["REVISION"], "--r-sdk-revision",
                            SMOKE["R_SDK_REVISION"], "--method", "preprocessing.resampling.resampler"],
                           cwd=repository, env=environment, capture_output=True, text=True, check=False)
    return child, json.loads((out / "summary.json").read_bytes())


@NEEDS_R
def test_the_default_profile_keeps_the_named_axis_methods_unsupported(tmp_path):
    child, summary = collect(tmp_path)
    assert child.returncode == 1 and summary["measured"] == 0
    assert {row["reason"] for row in summary["refusals"]} == {"unsupported_fit_input_profile"}
