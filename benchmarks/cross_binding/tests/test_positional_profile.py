"""The strict archived positional-output profile: kinds, inputs, planning, host runs and their verification."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_archived_wasm_transforms import plan
from benchmarks.cross_binding.run_matched_transform_hosts import HOSTS, host_run
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL
from benchmarks.cross_binding.run_transform_qualification import (
    POSITIONAL_OUTPUT_UNITS as SDK_UNITS,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    POSITIONAL_OUTPUT_UNITS,
    POSITIONAL_PROFILE,
    POSITIONAL_PROVENANCE,
    digest,
    positional_inputs,
    positional_kind,
    positional_output,
    verify_octave_positional,
    verify_positional_run,
)

METHOD = "preprocessing.wavelets.haar"
PARAMS = {"levels": 1}
STEP = {"operator": "n4m.roles.Haar", "id": "transform", "params": PARAMS}
MANIFEST = {METHOD: {"params": [{"name": "levels"}], "inputs": {"y": "optional"}, "capabilities": ["transform"]}}
ROLES = {"n4m.roles.Haar": METHOD}
IDS = ["e1", "e2"]


def partition(ids, rows):
    return {"sample_ids": ids, "x": rows, "x_dtype": "float32", "axis": [4000.0, 4001.0, 4002.0, 4003.0],
            "axis_unit": "cm-1"}


def dataset():
    return {"fit": partition(["f1", "f2", "f3"], [[0.5, 0.25, 0.125, 1.0], [1.0, 2.0, 4.0, 8.0], [0.0, 1.0, 0.5, 0.25]]),
            "evaluate": partition(IDS, [[0.75, 0.5, 0.25, 0.125], [8.0, 4.0, 2.0, 1.0]])}


def output(kind="wavelet_coefficients", values=((0.5, 1.5), (4.0, 3.0)), **changes):
    return {**positional_output(kind, IDS, np.asarray(values, dtype=np.float32)), "dtype": "float32", **changes}


def source(out=None, data=None):
    return {"recipe": {"language": "Python", "pipeline": [STEP, {"id": "observer", "operator": "qualification_capture_spectra"}]},
            "dataset": data or dataset(), "result": {"outputs": [out or output()]}}


def test_the_sdk_and_harness_unit_tables_agree():
    assert POSITIONAL_OUTPUT_UNITS == SDK_UNITS
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    module = Path(__file__).resolve().parents[1] / "sdk_pipeline_prediction.mjs"
    script = f"import({json.dumps(module.as_uri())}).then(m => console.log(JSON.stringify(m.POSITIONAL_OUTPUT_UNITS)))"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    if result.returncode:
        pytest.skip(f"the JS module needs its SDK dependencies: {result.stderr.strip().splitlines()[-1:]}")
    assert json.loads(result.stdout) == POSITIONAL_OUTPUT_UNITS


@pytest.mark.parametrize("kind", sorted(POSITIONAL_OUTPUT_UNITS))
def test_every_kind_is_recognised_with_its_unit_and_one_based_order(kind):
    assert positional_kind(output(kind)) == kind


@pytest.mark.parametrize("changes", [
    {"axis_unit": "cm-1"}, {"axis_provenance": "Methods fitted state"}, {"axis": [0, 1]}, {"axis": [1, 2, 3]},
    {"shape": [2]}, {"shape": [2, 0], "axis": []}, {"name": "spectra"},
], ids=["unit", "provenance", "zero-based", "axis-width", "rank", "empty", "spectra"])
def test_an_output_that_states_anything_else_is_not_positional(changes):
    assert positional_kind(output(**changes)) is None


def test_the_host_record_is_laid_out_as_the_sdk_records_its_own():
    record = positional_output("component_scores", IDS, np.asarray([[1.0, 2.0], [3.0, 4.0]]))
    assert record == {"name": "component_scores", "sample_ids": IDS, "axis": [1, 2], "axis_unit": "component index",
                      "axis_provenance": POSITIONAL_PROVENANCE, "dtype": "float64", "shape": [2, 2],
                      "values": [[1.0, 2.0], [3.0, 4.0]]}


@pytest.mark.parametrize("kind,sample_ids,values", [
    ("spectra", IDS, [[1.0, 2.0], [3.0, 4.0]]), ("component_scores", ["e1"], [[1.0, 2.0], [3.0, 4.0]]),
    ("component_scores", IDS, [[1.0, np.nan], [3.0, 4.0]]), ("component_scores", IDS, [1.0, 2.0]),
], ids=["kind", "rows", "finite", "rank"])
def test_a_host_output_needs_one_of_the_sdk_kinds_and_finite_rows_per_sample(kind, sample_ids, values):
    with pytest.raises(ValueError, match="positional output"):
        positional_output(kind, sample_ids, values)


def test_the_strict_inputs_are_the_binary64_rows_of_the_archive():
    inputs = positional_inputs(dataset(), output())
    assert sorted(inputs) == ["x_eval", "x_train", "y_train"]
    assert inputs["x_eval"].shape == (2, 4) and inputs["x_train"].shape == (3, 4)
    assert inputs["y_train"].tolist() == [[0.0], [1.0], [2.0]]  # row-ordinal target of a target-free archive


def mutate(path, value):
    data = dataset()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


@pytest.mark.parametrize("data", [
    mutate(("evaluate", "sample_ids"), ["f1", "e2"]),
    mutate(("fit", "x"), [[0.1, 0.25, 0.125, 1.0], [1.0, 2.0, 4.0, 8.0], [0.0, 1.0, 0.5, 0.25]]),
    mutate(("fit", "x_dtype"), "float64"),
    {**dataset(), "target_domain": {}},
], ids=["overlap", "binary64", "dtype", "partition"])
def test_the_strict_inputs_refuse_a_change_of_the_archived_meaning(data):
    with pytest.raises(ValueError, match="not a strict archived positional case"):
        positional_inputs(data, output())


@pytest.mark.parametrize("out", [output(sample_ids=["e2", "e1"]), output(name="spectra"), output(axis_unit="cm-1")],
                         ids=["order", "kind", "unit"])
def test_the_strict_inputs_refuse_an_output_off_the_held_out_rows_or_kind(out):
    with pytest.raises(ValueError, match="not a strict archived positional case"):
        positional_inputs(dataset(), out)


def test_the_planner_admits_a_positional_output_only_when_asked():
    gap, detail = plan(METHOD, source(), MANIFEST, ROLES)
    assert gap == "owner_not_column_aligned" and detail["recipe"]["inputProfile"] != POSITIONAL_PROFILE
    gap, detail = plan(METHOD, source(), MANIFEST, ROLES, positional=True)
    assert gap is None
    assert detail["recipe"] == {"language": "JavaScript", "inputProfile": POSITIONAL_PROFILE, "outputKind": "wavelet_coefficients",
                                "pipeline": [{"class": f"n4m:{METHOD}", "params": PARAMS}, WASM_TERMINAL]}


def test_the_planner_keeps_refusing_a_same_axis_output_the_owner_does_not_declare_aligned():
    spectra = {**output(), "name": "spectra", "axis": [4000.0, 4001.0, 4002.0], "axis_unit": "cm-1"}
    spectra.pop("axis_provenance")
    gap, detail = plan(METHOD, source(spectra), MANIFEST, ROLES, positional=True)
    assert gap == "owner_not_column_aligned" and "outputKind" not in detail["recipe"]
    aligned = {METHOD: {**MANIFEST[METHOD], "capabilities": ["transform", "column_aligned"]}}
    assert plan(METHOD, source(spectra), aligned, ROLES, positional=True)[0] is None


def native_record(out=None):
    return {**source(out), "sha256": "a" * 64, "datasetSha256": "b" * 64}


def host_record(language="JavaScript", width=None, **changes):
    out = output()
    inputs = positional_inputs(dataset(), out)
    sealed = positional_output("wavelet_coefficients", IDS, np.asarray(out["values"], dtype=np.float64))
    sealed.update(changes.pop("output", {}))
    recipe = {"language": language, "pipeline": [{"class": f"n4m:{METHOD}", "params": PARAMS}, WASM_TERMINAL]}
    if language == "Rust":
        recipe = {"language": "Rust", "input_profile": POSITIONAL_PROFILE, "output_kind": "wavelet_coefficients",
                  "pipeline": [{"id": "transform", "operator": f"n4m:{METHOD}", "params": PARAMS},
                               {"id": "terminal", "operator": WASM_TERMINAL["class"], "params": WASM_TERMINAL["params"]}]}
    else:
        recipe |= {"inputProfile": POSITIONAL_PROFILE, "outputKind": "wavelet_coefficients"}
    runtime = {"effective_input_raw_f64le_sha256": {key: digest(value) for key, value in inputs.items()},
               "owner_output_width": width or 2, **changes}
    return {"recipe": recipe, "run": {"runtime": runtime}, "result": {"outputs": [sealed]}}


@pytest.mark.parametrize("language", ["JavaScript", "R", "Rust"])
def test_a_host_run_is_checked_against_the_verified_source(language):
    verify_positional_run(METHOD, native_record(), host_record(language), {}, WASM_TERMINAL)


@pytest.mark.parametrize("name,record,comparison", [
    ("the owner-stated output width", host_record(width=3), {}),
    ("the archived binary64 inputs", host_record(effective_input_raw_f64le_sha256={"x_train": "0" * 64}), {}),
    ("the archived output kind, rows and one-based positions", host_record(output={"axis": [0, 1]}), {}),
    ("the archived output kind, rows and one-based positions", host_record(output={"sample_ids": ["e2", "e1"]}), {}),
    ("the archived output kind, rows and one-based positions", host_record(output={"name": "component_scores"}), {}),
    ("no axis claim", host_record(output={"raw_fitted_axis": [1.0, 2.0]}), {}),
    ("no axis claim", host_record(), {"axis_basis": "archived_axis"}),
], ids=["width", "inputs", "axis", "order", "kind", "raw-axis", "axis-basis"])
def test_a_host_run_off_the_source_is_refused(name, record, comparison):
    with pytest.raises(ValueError, match="differs from its verified source") as refusal:
        verify_positional_run(METHOD, native_record(), record, comparison, WASM_TERMINAL)
    assert name in str(refusal.value)


def test_a_host_run_with_another_recipe_or_kind_is_refused():
    other = host_record()
    other["recipe"]["pipeline"][0]["params"] = {"levels": 2}
    with pytest.raises(ValueError, match="the positional recipe"):
        verify_positional_run(METHOD, native_record(), other, {}, WASM_TERMINAL)
    unprofiled = host_record()
    unprofiled["recipe"]["inputProfile"] = "archived-python-sdk-transforms-core-wasm-v1"
    with pytest.raises(ValueError, match="the positional recipe"):
        verify_positional_run(METHOD, native_record(), unprofiled, {}, WASM_TERMINAL)
    with pytest.raises(ValueError, match="the positional recipe"):
        verify_positional_run(METHOD, native_record(output("component_scores")), host_record(), {}, WASM_TERMINAL)


def octave_record(**changes):
    record = host_record()
    record["recipe"] = {"language": "Octave", "inputProfile": POSITIONAL_PROFILE, "outputKind": "wavelet_coefficients",
                        "pipeline": []}
    record["run"]["runtime"] |= {"typed_output": {"replay": {"shape": [2, 2]}}, **changes}
    return record


def test_an_octave_run_states_the_width_through_its_typed_output():
    verify_octave_positional(METHOD, native_record(), octave_record(), {})
    with pytest.raises(ValueError, match="the owner-stated output width"):
        verify_octave_positional(METHOD, native_record(), octave_record(typed_output={"replay": {"shape": [2, 3]}}), {})
    with pytest.raises(ValueError, match="no axis claim"):
        verify_octave_positional(METHOD, native_record(), octave_record(named_axis={}), {})


def positional_case(width):
    values = np.arange(2 * width, dtype=float).reshape(2, width)
    case = {
        "method": METHOD, "id": "case", "dataset": dataset(), "steps": [{"class": f"n4m:{METHOD}", "params": PARAMS}, WASM_TERMINAL],
        "input_profile": POSITIONAL_PROFILE, "output_kind": "wavelet_coefficients", "output_width": width,
        "source": {"sha256": "a", "datasetSha256": "b", "result": {"outputs": [output()]}},
    }
    inputs = positional_inputs(dataset(), output())
    case["inputs"] = {"sha256": {key: digest(value) for key, value in inputs.items()},
                      "shapes": {key: list(value.shape) for key, value in inputs.items()}}
    result = {
        "effective_input_raw_f64le_sha256": case["inputs"]["sha256"],
        "effective_input_shapes": case["inputs"]["shapes"],
        "sample_ids": IDS, "shape": [2, width], "values": [f"{value:.17g}" for value in values.ravel()],
        "steps": [{"method_id": METHOD, "role": "transformer", "n_features_out": width},
                  {"method_id": "models.regularized.ridge", "role": "regressor", "n_features_out": 1}],
        "fitted_state_replay_exact": True, "terminal_prediction_raw_f64le_sha256": "p",
    }
    return case, result, values


class Args:
    revision = "r"
    library_sha = "l"


@pytest.mark.parametrize("host", sorted(HOSTS))
def test_a_matched_host_labels_the_rows_at_the_owner_width_by_kind_and_position(host):
    case, result, values = positional_case(2)
    run = host_run(host, case, result, {}, Args)
    (record,) = run["outputs"]
    assert record == positional_output("wavelet_coefficients", IDS, values)
    assert run["recipe"]["inputProfile"] == POSITIONAL_PROFILE and run["recipe"]["outputKind"] == "wavelet_coefficients"
    assert run["runtime"]["owner_output_width"] == 2


def test_a_matched_host_refuses_a_width_the_archive_does_not_state():
    case, result, _ = positional_case(2)
    result["steps"][0]["n_features_out"] = 3
    with pytest.raises(ValueError, match="did not state the archived output width"):
        host_run("r", case, result, {}, Args)


# --- the planner, the Octave cohort and the stager ---------------------------------------------------------


def write_preview(root: Path, outputs: dict[str, dict]) -> Path:
    """A one-method preview whose Python archives hold the given result outputs, with matching receipts."""
    import hashlib
    import zipfile

    method, index = "preprocessing.wavelets.haar", []
    for case_id, record in outputs.items():
        directory = root / method / case_id
        directory.mkdir(parents=True)
        archive = directory / "python-binding.n4a"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr("result.json", json.dumps({"outputs": [record]}))
        (directory / "python-binding.receipt.json").write_text(
            json.dumps({"container_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}))
        index.append({"id": case_id, "kind": "spectra", "language": "Python", "native": f"{method}/{case_id}/python-binding.n4a"})
    (root / method).mkdir(exist_ok=True)
    (root / method / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": [
        {"id": row["id"], "runs": [{"id": "python-binding", "archive": f"{row['id']}/python-binding.n4a"}]} for row in index]}))
    (root / "index.json").write_text(json.dumps({method: {"cases": index}}))
    return root.resolve()


def test_the_octave_selection_admits_positional_outputs_only_when_asked(tmp_path):
    pytest.importorskip("dag_ml")
    from benchmarks.cross_binding import run_octave_preview_spectra as campaign

    revision = "f9822fe0e4f247488d1344c0e6b1f95662684fef"
    spectra = {"name": "spectra", "sample_ids": IDS, "axis": [1.0, 2.0], "axis_unit": "cm-1", "shape": [2, 2]}
    preview = write_preview(tmp_path, {"a": output(), "b": spectra})
    selected, withheld = campaign.select_cases(preview, revision, None)
    assert selected == {METHOD: ["b"]} and [(row["case"], row["outputs"]) for row in withheld] == [("a", ["wavelet_coefficients"])]
    selected, withheld = campaign.select_cases(preview, revision, None, positional=True)
    assert selected == {METHOD: ["a", "b"]} and withheld == []


def test_the_octave_manifest_opts_into_the_positional_profile_explicitly(tmp_path):
    pytest.importorskip("dag_ml")
    from benchmarks.cross_binding import run_octave_dag_transform_cohort as cohort
    from benchmarks.cross_binding import run_octave_preview_spectra as campaign

    environment = {key: f"/pinned/{key}" for key in campaign.ENVIRONMENT_KEYS}
    pins = {key: f"{key}-pin" for key in campaign.PIN_KEYS}
    path = tmp_path / "manifest.json"
    plain = campaign.manifest_of(tmp_path, "i" * 64, "r" * 40, environment, pins, METHOD, ["a"])
    path.write_text(json.dumps(plain))
    assert "output_profiles" not in cohort.load_manifest(path)
    path.write_text(json.dumps(campaign.manifest_of(tmp_path, "i" * 64, "r" * 40, environment, pins, METHOD, ["a"], True)))
    assert cohort.load_manifest(path)["output_profiles"] == ["positional"]
    for profiles in ([], ["scores"], ["positional", "positional"], "positional"):
        path.write_text(json.dumps({**plain, "output_profiles": profiles}))
        with pytest.raises(ValueError, match="output_profiles"):
            cohort.load_manifest(path)


def test_the_octave_typed_output_is_labelled_by_kind_and_position_at_the_archived_width():
    pytest.importorskip("dag_ml")
    from benchmarks.cross_binding.run_octave_dag_transform_cohort import (
        positional_spectra,
    )

    applied = {"sample_ids": ["e2", "e1"], "shape": [2, 2], "values": [[9.0, 8.0], [7.0, 6.0]]}
    evaluate = {"sample_ids": IDS}
    labelled = positional_spectra(applied, evaluate, "wavelet_coefficients", 2)
    assert labelled == positional_output("wavelet_coefficients", IDS, [[7.0, 6.0], [9.0, 8.0]])
    with pytest.raises(ValueError, match="archived width 3"):
        positional_spectra(applied, evaluate, "wavelet_coefficients", 3)
    with pytest.raises(ValueError, match="exactly the held-out sample IDs"):
        positional_spectra({**applied, "sample_ids": ["e1", "x"]}, evaluate, "wavelet_coefficients", 2)


def test_the_stager_offers_browser_replay_for_positional_wasm_archives(tmp_path):
    from benchmarks.cross_binding.stage_spectral_sdk_preview import _wasm_replay_links

    rows = [{"bindingRoute": "js_wasm"}, {"bindingRoute": "js_wasm"}, {"bindingRoute": "r_sdk"}]
    links = [{"path": "m/js/same-axis.n4a"}, {"path": "m/js/positional.n4a"}, {"path": "m/r/positional.n4a"}]
    assert _wasm_replay_links(tmp_path, rows, links, {}) == ["m/js/same-axis.n4a", "m/js/positional.n4a"]
    assert _wasm_replay_links(tmp_path, rows, links, {}) == ["m/js/same-axis.n4a", "m/js/positional.n4a"]
