"""Check the Octave DAG typed-transform cohort runner.

The numerical route needs real GNU Octave, the Methods MEX and the pinned DAG-ML wheel; no mock can
close that gate, so ``test_real_cohort_case`` runs the actual route when ``N4M_OCTAVE_COHORT_MANIFEST``
names a manifest and is skipped otherwise. The other tests cover the runner's own decisions on small
synthetic records: manifest validation, identity alignment of the typed output, grouping of
unsupported scopes, the pinned-owner check and the receipt verifier.
"""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nirs4all")
pytest.importorskip("dag_ml")

from benchmarks.cross_binding import run_octave_dag_transform_cohort as cohort
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL, digest

MANIFEST = Path(cohort.__file__).with_name("octave_dag_transform_cohort.example.json")
METHOD = "preprocessing.scatter.snv"
PARAMS = {"with_mean": True, "with_std": True, "ddof": 0}
AXIS = {"axis": [1.0, 2.0], "axis_unit": "cm-1", "x_dtype": "float32"}
FIT = {"sample_ids": ["a", "b", "c"], "x": [[1.0, 2.0], [3.0, 5.0], [4.0, 4.0]], **AXIS}
EVALUATE = {"sample_ids": ["e1", "e2"], "x": [[5.0, 6.0], [7.0, 9.0]], **AXIS}
STORED = {
    "name": "spectra", "sample_ids": ["e1", "e2"], "axis": AXIS["axis"], "axis_unit": "cm-1",
    "dtype": "float32", "shape": [2, 2], "values": [[-0.5, 0.5], [-0.5, 0.5]],
}
SDK = {"sdk": "nirs4all", "library_revision": "r", "native_library_sha256": "lib"}


def native_record():
    return {
        "sha256": "source-archive", "datasetSha256": "source-dataset",
        "recipe": {"language": "Python", "pipeline": [
            {"operator": "n4m.roles.SNV", "params": PARAMS, "id": "transform"},
            {"id": "observer", "operator": "qualification_capture_spectra"}]},
        "run": {"method": METHOD, "mode": "in-n4a", "role": "binding", "runtime": SDK},
        "dataset": {"fit": FIT, "evaluate": EVALUATE},
        "result": {"outputs": [STORED]},
    }


def octave_record(native):
    """A receipt that satisfies every check of the verifier, built from the same digests the runner records."""
    inputs = cohort.archived_inputs(native["dataset"], False)
    effective = ["e2", "e1"]  # the order in which DAG handed the held-out rows to the controller
    rows = dict(zip(EVALUATE["sample_ids"], inputs["x_eval"], strict=True))
    worker = {"methods_version": "1.6.0+abi.2.25.0", "mex_sha256": "mex", "octave": "10.3.0",
              "loaded_methods_library": "/lib/libn4m.so.2"}
    runtime = {
        "engine": cohort.ENGINE, "build_profile": cohort.SOURCE_BUILD, "methods_version": worker["methods_version"],
        "library_revision": "r", "native_library_sha256": "lib",
        "source_archive_sha256": "source-archive", "source_dataset_sha256": "source-dataset",
        "entrypoints": list(cohort.ENTRYPOINTS), "refit_calls": ["REFIT", "export"],
        "replay_calls": ["hydrate", "PREDICT", "release"],
        "capture": {**worker, "worker_pid": 10}, "replay": {**worker, "worker_pid": 11},
        "replay_lifecycle": dict(cohort.REPLAY_LIFECYCLE),
        "replay_targets_supplied": False, "replay_calibration_rows_supplied": False,
        "input_transport": "binary64 little-endian",
        "effective_input_raw_f64le_sha256": {key: digest(value) for key, value in inputs.items()},
        "attested_input_sha256": {
            "x_train": digest(inputs["x_train"]), "y_train": digest(inputs["y_train"]),
            "x_eval": digest(np.asarray([rows[sample] for sample in effective]))},
        "effective_replay_sample_ids": effective, "calibration_target": "row_ordinal",
        "typed_output": {"port": "x_transformed", "representation": cohort.TABLE,
                         "refit": {"phase": "REFIT"},
                         "replay": {"phase": "PREDICT", "shape": [2, 2], "dag_sample_ids": effective,
                                    "sha256": digest(np.asarray(STORED["values"])[::-1])}},
        "dag_wheel_sha256": "w", "dag_extension_sha256": "e",
        "dag_octave_adapter_sha256": "a", "dag_octave_driver_sha256": "d",
    }
    terminal = {"methodId": WASM_TERMINAL["class"].removeprefix("n4m:"), "params": WASM_TERMINAL["params"]}
    archived = {
        "run": {"runtime": runtime},
        "recipe": {"language": "Octave", "pipeline": [{
            "id": "transform", "kind": "model", "inputs": [], "operator": "n4m.RolePipeline",
            "steps": [{"methodId": METHOD, "params": PARAMS}, terminal],
            "data_output": {"port": "x_transformed", "representation": cohort.TABLE}}]},
        "result": {"outputs": [{**STORED, "values": [[-0.5, 0.5], [-0.5, 0.5]]}]},
    }
    run = {"id": cohort.ROUTE, "role": "binding"}
    comparison = {
        "comparison_kind": "pipeline_binding_vs_portable", "left": "python-binding", "primary_run": "python-binding",
        "metric": "elementwise_allclose", "atol": 0.0, "rtol": 0.0, "right_rounded_to_binary32": True,
    }
    return archived, run, comparison


def test_shipped_manifest_is_valid_and_names_each_unsupported_scope_once():
    manifest = cohort.load_manifest(MANIFEST)
    expectations = {case.get("expect", "measured") for case in manifest["cases"]}
    assert expectations <= {"measured", "refused", *cohort.GAP_CLASSES}
    assert {"measured", "refused"} | set(cohort.GAP_CLASSES) <= expectations
    assert len({(case["method"], case["case"]) for case in manifest["cases"]}) == len(manifest["cases"])


@pytest.mark.parametrize("mutate", [
    lambda m: m.pop("pins"),
    lambda m: m["pins"].pop("dag_extension_sha256"),
    lambda m: m["environment"].update(extra="x"),
    lambda m: m["cases"].append(dict(m["cases"][0])),
    lambda m: m["cases"][0].update(expect="passes"),
    lambda m: m["typed_port"].update(representation="image"),
    lambda m: m.update(cases=[]),
])
def test_manifest_refuses_unknown_or_inconsistent_content(tmp_path, mutate):
    manifest = json.loads(MANIFEST.read_bytes())
    mutate(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        cohort.load_manifest(path)


def test_owner_message_keeps_the_octave_error_line_not_the_traceback_tail():
    error = RuntimeError(
        "callback failed\nerror: role_pipeline_fit: missing 'axis'\nerror: called from\n  fit at line 4")
    assert cohort.owner_message(error) == "error: role_pipeline_fit: missing 'axis'"
    assert cohort.owner_message(RuntimeError("plain refusal")) == "plain refusal"


def test_held_out_spectra_follow_archive_order_by_sample_id_on_the_archived_axis():
    data = {"evaluate": EVALUATE}
    applied = {"sample_ids": ["e2", "e1"], "shape": [2, 2], "values": [[9.0, 8.0], [7.0, 6.0]]}
    output = cohort.held_out_spectra(applied, {"sample_ids": ["e1", "e2"]}, data)
    assert output["sample_ids"] == ["e1", "e2"] and output["values"] == [[7.0, 6.0], [9.0, 8.0]]
    assert output["axis"] == AXIS["axis"] and output["axis_unit"] == "cm-1" and output["shape"] == [2, 2]
    with pytest.raises(ValueError, match="exactly the held-out sample IDs"):
        cohort.held_out_spectra({**applied, "sample_ids": ["e2", "x"]}, {"sample_ids": ["e1", "e2"]}, data)
    with pytest.raises(ValueError, match="not one value per row and archived axis position"):
        cohort.held_out_spectra({**applied, "shape": [2, 3]}, {"sample_ids": ["e1", "e2"]}, data)


def test_outcomes_are_grouped_by_measured_refused_failed_and_unsupported_scope():
    row = {"method": "m", "source_archive_sha256": "s"}
    outcomes = [
        {**row, "case": "a", "status": "measured"},
        {**row, "case": "b", "status": "refused", "message": "refusal one"},
        {**row, "case": "c", "status": "refused", "message": "refusal one"},
        {**row, "case": "d", "status": "failed", "message": "differs"},
        {**row, "case": "e", "status": "owner_not_column_aligned", "observed": {"status": "completed"}},
        {**row, "case": "f", "status": "owner_not_column_aligned"},
        {**row, "case": "g", "status": "generated_calibration_output"},
    ]
    groups = cohort.group_outcomes(outcomes)
    assert groups["measured"] == ["m/a"] and groups["failed"] == [{"case": "m/d", "message": "differs"}]
    assert groups["refused_by_octave_controller"] == [{"reason": "refusal one", "cases": ["m/b", "m/c"]}]
    gaps = {group["gap"]: group["cases"] for group in groups["not_run"]}
    assert gaps["owner_not_column_aligned"] == [{"case": "m/e", "observed": {"status": "completed"}}, {"case": "m/f"}]
    assert gaps["generated_calibration_output"] == [{"case": "m/g"}]
    assert all(group["reason"] for group in groups["not_run"])


def test_observed_cases_accept_any_explained_outcome_and_the_others_stay_strict(tmp_path):
    manifest = json.loads(MANIFEST.read_bytes())
    manifest["cases"][0]["expect"] = cohort.OBSERVED
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert cohort.load_manifest(path)["cases"][0]["expect"] == "observed"
    row = {"method": "m", "source_archive_sha256": "s"}
    outcomes = [{**row, "case": name, "status": status} for name, status in (
        ("a", "measured"), ("b", "refused"), ("c", "owner_not_column_aligned"), ("d", "failed"), ("e", "measured"))]
    expected = {("m", name): cohort.OBSERVED for name in "abcd"} | {("m", "e"): "refused"}
    # Only the case that states another outcome is unexpected; a failed comparison is counted as failed elsewhere.
    assert cohort.unexpected_outcomes(outcomes, expected) == [{"case": "m/e", "expected": "refused", "observed": "measured"}]


def test_owner_driver_pins_are_checked_before_anything_is_executed(tmp_path):
    for relative in (cohort.OWNER_DRIVER, cohort.OWNER_ADAPTER):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not the pinned owner source")
    pins = {"dag_octave_driver_sha256": "0" * 64, "dag_octave_adapter_sha256": "0" * 64,
            "dag_source_base_revision": "r"}
    with pytest.raises(ValueError, match="differs from the manifest pins"):
        cohort.load_owner_driver(type("Args", (), {"dag_source": tmp_path}), pins)


def test_verifier_accepts_a_complete_receipt():
    native = native_record()
    archived, run, comparison = octave_record(native)
    cohort.verify_octave_typed_transform(METHOD, native, archived, run, comparison)


@pytest.mark.parametrize(("name", "mutate"), [
    ("a cold replay worker", lambda a, r, c: a["run"]["runtime"]["replay"].update(worker_pid=10)),
    ("a cold replay worker", lambda a, r, c: a["run"]["runtime"].update(replay_targets_supplied=True)),
    ("a cold replay worker", lambda a, r, c: a["run"]["runtime"]["replay_lifecycle"].update(fit=1)),
    ("the archived binary64 inputs", lambda a, r, c: a["run"]["runtime"]["attested_input_sha256"].update(x_train="0")),
    ("the archived binary64 inputs", lambda a, r, c: a["run"]["runtime"].update(effective_replay_sample_ids=["e1"])),
    ("the pinned Methods library", lambda a, r, c: a["run"]["runtime"].update(native_library_sha256="other")),
    ("the pinned Methods library", lambda a, r, c: a["run"]["runtime"].update(source_archive_sha256="other")),
    ("the exact binary32 comparison", lambda a, r, c: c.update(atol=1e-9)),
    ("the exact binary32 comparison", lambda a, r, c: c.update(right_rounded_to_binary32=False)),
    ("the role recipe", lambda a, r, c: a["recipe"]["pipeline"][0]["steps"][0]["params"].update(ddof=1)),
    ("the DAG entry points and call sequences", lambda a, r, c: a["run"]["runtime"].update(replay_calls=["PREDICT"])),
    ("the typed data output", lambda a, r, c: a["run"]["runtime"]["typed_output"]["replay"].update(shape=[2, 3])),
    ("the typed data output", lambda a, r, c: a["run"]["runtime"]["typed_output"]["replay"].update(phase="REFIT")),
    ("the typed data output", lambda a, r, c: a["result"]["outputs"][0]["values"][0].__setitem__(0, 0.0)),
    ("the Octave binding run", lambda a, r, c: r.update(role="reference")),
    ("the owner DAG and adapter identity", lambda a, r, c: a["run"]["runtime"].pop("dag_extension_sha256")),
])
def test_verifier_names_the_failed_check(name, mutate):
    native = native_record()
    archived, run, comparison = octave_record(native)
    broken = copy.deepcopy((archived, run, comparison))
    mutate(*broken)
    with pytest.raises(ValueError, match=name):
        cohort.verify_octave_typed_transform(METHOD, native, *broken)


def test_verifier_refuses_a_paired_source():
    native = native_record()
    native["recipe"]["pipeline"][0]["controller"] = "qualification_paired_calibration"
    native["dataset"]["target_domain"] = {"source_sample_ids": FIT["sample_ids"], "x": FIT["x"]}
    archived, run, comparison = octave_record(native_record())
    with pytest.raises(ValueError, match="an unpaired single-transform source"):
        cohort.verify_octave_typed_transform(METHOD, native, archived, run, comparison)


@pytest.mark.skipif(not os.environ.get("N4M_OCTAVE_COHORT_MANIFEST"),
                    reason="Real Octave, the Methods MEX and the pinned DAG-ML wheel are needed")
def test_real_cohort_case(tmp_path):
    """One real SNV case: DAG REFIT and cold replay over Octave, sealed, reopened and verified."""
    case = "preprocessing.scatter.snv/pls-normal-tall-v1-center-1-scale-1-ddof-0"
    out = Path(os.environ.get("N4M_OCTAVE_COHORT_OUT", tmp_path)) / "real-case"
    assert cohort.main(["--manifest", os.environ["N4M_OCTAVE_COHORT_MANIFEST"], "--out", str(out),
                        "--case", case]) == 0
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["counts"]["measured"] == 1 and summary["counts"]["comparisons"] == {"pass": 1}
    assert summary["max_abs_error"] == 0.0 and summary["unexpected_outcomes"] == []
    (archive,) = summary["reopened_archives"]
    assert archive["case"] == case.split("/")[1]


# Named-axis profile: a recipe whose only required fit input is the archived spectral axis.
AXIS_METHOD = "preprocessing.resampling.axis_unit_conversion"
AXIS_ENTRY = {"inputs": {"y": "optional", "axis": "required"},
              "params": [{"name": name} for name in ("source_unit", "target_unit", "spectral_density")]}
AXIS_PARAMS = {"source_unit": "cm-1", "target_unit": "nm", "spectral_density": False}
CM = {"axis": [8000.0, 7000.0], "axis_unit": "cm-1"}
RAW_NM = [1e7 / 8000.0, 1e7 / 7000.0]  # 1250.0, 1428.5714285714287


def axis_source(operator="n4m.roles.AxisUnitConversion", params=AXIS_PARAMS, evaluate=None):
    fit = {"sample_ids": ["a", "b"], "x": [[1.0, 2.0], [3.0, 4.0]], **CM}
    return {"recipe": {"language": "Python", "pipeline": [
                {"operator": operator, "params": params, "id": "domain-transform"},
                {"id": "observer", "operator": "qualification_capture_spectra"}]},
            "dataset": {"fit": fit, "evaluate": evaluate or {"sample_ids": ["e1", "e2"],
                                                             "x": [[5.0, 6.0], [7.0, 8.0]], **CM}}}


def axis_plan(source, gap="unsupported_fit_input_profile", inputs=("axis",), entry=AXIS_ENTRY):
    roles = {"n4m.roles.AxisUnitConversion": AXIS_METHOD}
    return cohort.named_axis_plan(AXIS_METHOD, source, entry, roles, gap, {"recipe": {}, "inputs": list(inputs)})


def test_manifest_fit_input_profiles_are_an_explicit_opt_in(tmp_path):
    manifest = json.loads(MANIFEST.read_bytes())
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**manifest, "fit_input_profiles": ["axis"]}))
    assert cohort.load_manifest(path)["fit_input_profiles"] == ["axis"]
    for profiles in ([], ["blocks"], ["axis", "axis"], "axis"):
        path.write_text(json.dumps({**manifest, "fit_input_profiles": profiles}))
        with pytest.raises(ValueError, match="fit_input_profiles"):
            cohort.load_manifest(path)


def test_named_axis_plan_admits_one_axis_only_step_with_a_declared_unit():
    gap, detail = axis_plan(axis_source())
    assert gap is None and detail["recipe"]["inputProfile"] == cohort.NAMED_AXIS_PROFILE
    assert detail["recipe"]["pipeline"] == [{"class": f"n4m:{AXIS_METHOD}", "params": AXIS_PARAMS}, WASM_TERMINAL]
    assert cohort.role_steps(detail["recipe"])[0] == {"methodId": AXIS_METHOD, "params": AXIS_PARAMS}


def test_named_axis_plan_maps_the_forwarding_sdk_adapters_and_infers_no_splice_option():
    method = cohort.SDK_AXIS_ADAPTERS["MethodsSdkSplice"]
    params = {"splices": [1.5], "reference_segment": 0, "method": "additive", "window": 1, "taper": 0,
              "axis_unit": "cm-1"}
    entry = {"params": [{"name": name} for name in params]}
    source = axis_source("MethodsSdkSplice", params)
    gap, detail = cohort.named_axis_plan(method, source, entry, {}, "unsupported_fit_input_profile",
                                         {"recipe": {}, "inputs": ["axis"]})
    assert gap is None and detail["recipe"]["pipeline"][0] == {"class": f"n4m:{method}", "params": params}
    implicit = axis_source("MethodsSdkSplice", {key: value for key, value in params.items() if key != "taper"})
    assert cohort.named_axis_plan(method, implicit, entry, {}, "unsupported_fit_input_profile",
                                  {"recipe": {}, "inputs": ["axis"]})[0] == "unsupported_fit_input_profile"


@pytest.mark.parametrize(("source", "gap", "inputs"), [
    (axis_source(), "owner_not_column_aligned", ("axis",)),
    (axis_source(), "unsupported_fit_input_profile", ("axis", "groups")),
    (axis_source(), "unsupported_fit_input_profile", ("target_domain",)),
    (axis_source("n4m.roles.Other"), "unsupported_fit_input_profile", ("axis",)),
    (axis_source(evaluate={"sample_ids": ["e1"], "x": [[5.0, 6.0]], "axis": [8000.0, 7001.0], "axis_unit": "cm-1"}),
     "unsupported_fit_input_profile", ("axis",)),
    (axis_source(evaluate={"sample_ids": ["e1"], "x": [[5.0, 6.0]], "axis": CM["axis"], "axis_unit": "nm"}),
     "unsupported_fit_input_profile", ("axis",)),
])
def test_named_axis_plan_keeps_every_other_plan_unchanged(source, gap, inputs):
    detail = {"recipe": {}, "inputs": list(inputs)}
    roles = {"n4m.roles.AxisUnitConversion": AXIS_METHOD}
    assert cohort.named_axis_plan(AXIS_METHOD, source, AXIS_ENTRY, roles, gap, detail) == (gap, detail)


def test_named_axis_plan_refuses_parameters_outside_the_manifest():
    with pytest.raises(ValueError, match="not in the manifest"):
        axis_plan(axis_source(params={**AXIS_PARAMS, "guess": 1}))


def test_named_axis_spectra_publish_the_owner_axis_and_keep_its_raw_binary64():
    applied = {"sample_ids": ["e2", "e1"], "shape": [2, 2], "values": [[9.0, 8.0], [7.0, 6.0]],
               "axis": RAW_NM, "axis_unit": "nm"}
    output = cohort.named_axis_spectra(applied, {"sample_ids": ["e1", "e2"]})
    assert output["values"] == [[7.0, 6.0], [9.0, 8.0]] and output["axis_unit"] == "nm"
    assert output["axis"] == [1250.0, 1428.57142857] and output["raw_fitted_axis"] == RAW_NM
    exact = cohort.named_axis_spectra({**applied, "axis": [1250.0, 1400.0]}, {"sample_ids": ["e1", "e2"]})
    assert exact["axis"] == [1250.0, 1400.0] and "raw_fitted_axis" not in exact
    with pytest.raises(ValueError, match="one Methods coordinate"):
        cohort.named_axis_spectra({key: value for key, value in applied.items() if key != "axis"},
                                  {"sample_ids": ["e1", "e2"]})


def named_axis_records():
    native = axis_source()
    stored = {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": [1250.0, 1428.57142857], "axis_unit": "nm",
              "raw_fitted_axis": RAW_NM, "dtype": "float32", "shape": [2, 2], "values": [[1.0, 2.0], [3.0, 4.0]]}
    native["result"] = {"outputs": [stored]}
    sealed = {**stored, "axis_provenance": cohort.NAMED_AXIS_PROVENANCE}
    raw = digest(np.asarray(RAW_NM))
    runtime = {"spectra_axis_basis": "owner_stated_named_axis", "named_axis": {
        "profile": cohort.NAMED_AXIS_PROFILE, "fit_input": "axis", "fit_axis_unit": "cm-1", "replay_axis_unit": "cm-1",
        "fit_axis_raw_f64le_sha256": digest(np.asarray(CM["axis"])),
        "replay_axis_raw_f64le_sha256": digest(np.asarray(CM["axis"])),
        "output_axis_unit": "nm", "output_axis_raw_f64le_sha256": raw, "refit_output_axis_raw_f64le_sha256": raw,
        "axis_steps": [{"step": 0, "basis": "owner_fit_result", "fit_axis_verified": True}],
        "published_axis_rule": cohort.PUBLISHED_AXIS_RULE,
        "negative_controls": [{"replay": "cold", "declared_axis_unit": "nm", "status": "refused",
                               "message": "Methods requires the fit axis in cm-1, not nm"}]}}
    return native, {"run": {"runtime": runtime}, "result": {"outputs": [sealed]}}, {"raw_axis_bits_equal": True}


def test_named_axis_verifier_accepts_a_complete_receipt():
    cohort.verify_octave_named_axis(AXIS_METHOD, *named_axis_records())


@pytest.mark.parametrize(("name", "mutate"), [
    ("the named-axis profile", lambda n, a, c: a["run"]["runtime"].update(spectra_axis_basis="manifest_column_aligned")),
    ("the declared fit and held-out axes",
     lambda n, a, c: a["run"]["runtime"]["named_axis"].update(fit_axis_raw_f64le_sha256="0")),
    ("the declared fit and held-out axes", lambda n, a, c: a["run"]["runtime"]["named_axis"].update(fit_axis_unit="nm")),
    ("the published axis", lambda n, a, c: a["result"]["outputs"][0].update(axis=RAW_NM)),
    ("the published axis", lambda n, a, c: a["result"]["outputs"][0].pop("axis_provenance")),
    ("the owner axis", lambda n, a, c: a["run"]["runtime"]["named_axis"].update(output_axis_raw_f64le_sha256="0")),
    ("the owner axis", lambda n, a, c: a["run"]["runtime"]["named_axis"].update(axis_steps=[])),
    ("the archived raw axis", lambda n, a, c: n["result"]["outputs"][0].update(raw_fitted_axis=[1250.0, 1428.5714285714284])),
    ("the archived raw axis", lambda n, a, c: c.update(raw_axis_bits_equal=False)),
    ("the cold other-unit refusal", lambda n, a, c: a["run"]["runtime"]["named_axis"].update(negative_controls=[])),
    ("the cold other-unit refusal",
     lambda n, a, c: a["run"]["runtime"]["named_axis"]["negative_controls"][0].update(declared_axis_unit="cm-1")),
])
def test_named_axis_verifier_names_the_failed_check(name, mutate):
    records = copy.deepcopy(named_axis_records())
    mutate(*records)
    with pytest.raises(ValueError, match=name):
        cohort.verify_octave_named_axis(AXIS_METHOD, *records)
