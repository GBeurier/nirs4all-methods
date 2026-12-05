"""The mixture profile of the host collector: scope selection, the C++ call the host must match, and the report audit."""

import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from benchmarks.cross_binding import collect_augmentation_hosts as collector
from benchmarks.cross_binding.augmentation_host_evidence import MIXTURE_HOSTS
from benchmarks.cross_binding.pipeline_qualification import MIXED_CALIBRATION
from benchmarks.cross_binding.tests.test_mixture_host_evidence import (
    LIBRARY,
    METHOD,
    PARAMS,
    REVISION,
    SCENARIO,
    TARGETS,
    VALUES,
    X,
    Y,
    _f64_column,
    _f64_digest,
    octave_record,
    python_record,
    r_record,
    rust_record,
    wasm_record,
)

SDK_COMMIT = "9" * 40
R_EXPECT = {"sdk_version": "0.8.0", "sdk_install_tree": "4" * 64, "n4m_r_version": "1.6.0", "n4m_r_so_sha256": "6" * 64,
            "n4m_r_source_commit": "7" * 40, "dagml_version": "0.7.1", "dag_cli_sha256": "5" * 64, "core_cli_sha256": "3" * 64}
ARCHIVE_BYTES = b"sealed-mixture-archive"


def cpp_record():
    record = python_record()
    record["sha256"] = "q" * 64
    record["run"]["runtime"]["estimator_calls"] = [{
        "call": "mixture", "params": {**PARAMS, "return_lineage": True}, "x_shape": [3, 4],
        "x_raw_f64le_sha256": _f64_digest(X), "y_raw_f64le_sha256": _f64_column(Y)}]
    return record


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """A one-scope mixture preview, a sealed R run, the same-SDK C++ reference and a reader that returns their records."""
    preview = tmp_path / "preview"
    folder = preview / METHOD / SCENARIO
    folder.mkdir(parents=True)
    case = {"id": SCENARIO, "kind": "spectra", "language": "Python", "partition": MIXED_CALIBRATION,
            "comparison": {"status": "pass"}, "tolerance": 5e-7, "native": f"{METHOD}/{SCENARIO}/python-binding.n4a",
            "reference": f"{METHOD}/{SCENARIO}/cpp-sdk-reference.n4a",
            "cppReference": {"archive": f"{METHOD}/{SCENARIO}/cpp-sdk-reference.n4a"}}
    scenario = {"id": SCENARIO, "comparisonProtocol": collector.MIXTURE_PROTOCOL, "native": {"referenceDelta": {"tolerance": 5e-7}}}
    other = {"augmentation.noise.gaussian_noise": {"name": "noise", "scenarios": [], "cases": [
        {"id": "single", "kind": "spectra", "language": "Python", "partition": "generated_calibration"}]}}
    (preview / "index.json").write_text(json.dumps({METHOD: {"name": METHOD, "scenarios": [scenario], "cases": [case]}, **other}))
    runs = tmp_path / "runs" / METHOD / SCENARIO
    runs.mkdir(parents=True)
    (runs / "r-sdk-binding.n4a").write_bytes(ARCHIVE_BYTES)
    state = {"native": python_record(), "reference": cpp_record(), "cpp": cpp_record(), "archived": r_record(), "peers": []}
    state["archived"]["sha256"] = sha256(ARCHIVE_BYTES).hexdigest()

    def read(paths, sdk, node, *, wires=None, packaged_yaml=None):
        records = [state["native"], state["reference"], state["cpp"], *state["peers"], state["archived"]]
        assert len(paths) == len(records) == len(wires)
        return [deepcopy(record) for record in records]

    monkeypatch.setattr(collector, "read_archives", read)
    return {"preview": preview, "case": case, "runs": tmp_path / "runs", "out": tmp_path / "out", "state": state}


def run(scope, **override):
    scope["out"].mkdir(exist_ok=True)
    options = {"host": MIXTURE_HOSTS["r"], "sdk_commit": SDK_COMMIT, "library_sha256": LIBRARY, "revision": REVISION,
               "expect": dict(R_EXPECT), **override}
    return collector.collect(scope["preview"], [scope["runs"]], scope["out"], scope["preview"], "node", **options)


def test_a_matching_mixture_scope_is_attached_with_its_audit_and_a_byte_copy(scope):
    report = run(scope)
    assert report["refused"] == [] and len(report["attached"]) == 1
    (attached,) = report["attached"]
    assert attached["seed"] == 1 and attached["binding_max_abs"] == 0.0 and attached["cpp_max_abs"] == 0.0
    assert attached["reference_max_abs"] == 0.0 and attached["float64_vs_hosts"] == {}
    # The host's binary64 rows against the binary32 rows of the Python SDK: recorded honestly, never hidden.
    assert attached["float64_vs_binary32_sdk_max_abs"] == 0.0
    directory = scope["out"] / METHOD / SCENARIO
    assert (directory / "r-sdk" / "r-sdk-binding.n4a").read_bytes() == ARCHIVE_BYTES
    (entry,) = json.loads((directory / "comparison-index.json").read_bytes())["cases"]
    (sealed,) = entry["runs"]
    assert sealed["wire"] == MIXTURE_HOSTS["r"].wire and sealed["id"] == "r-sdk-binding"
    (compared,) = entry["comparisons"]
    assert compared["comparison_kind"] == "sdk_generated_rows_vs_portable" and compared["right_rounded_to_binary32"] is True


def test_the_wider_precision_of_the_host_rows_is_reported_against_the_binary32_sdk_rows(scope):
    rows = np.asarray(VALUES, dtype=np.float64)
    rows[1, 2] += 1e-9  # a binary64 refinement far below binary32 storage: identical once stored, visible in the audit
    scope["state"]["archived"]["result"]["outputs"][0]["values"] = rows.tolist()
    scope["state"]["archived"]["result"]["observations"]["generated_raw_f64le_sha256"] = _f64_digest(rows)
    (attached,) = run(scope)["attached"]
    assert attached["binding_max_abs"] == 0.0 and 0 < attached["float64_vs_binary32_sdk_max_abs"] < 5e-9


def test_only_the_mixed_calibration_scopes_are_collected_by_the_mixture_profile(scope):
    report = run(scope)
    assert [(row["method"], row["scenario"]) for row in report["attached"]] == [(METHOD, SCENARIO)]
    # the single-parent scope of the preview is not a mixture scope and has no sealed mixture run, which is not an error
    assert "augmentation.noise.gaussian_noise" not in json.dumps(report)


@pytest.mark.parametrize("label", ["parameters", "rows", "targets", "extra call", "no call", "other call"])
def test_a_host_that_did_not_make_the_very_c_plus_plus_call_gets_no_receipt(scope, label):
    calls = scope["state"]["cpp"]["run"]["runtime"]["estimator_calls"]
    if label == "parameters":
        calls[0]["params"]["alpha"] = 0.5
    elif label == "rows":
        calls[0]["x_raw_f64le_sha256"] = "0" * 64
    elif label == "targets":
        calls[0]["y_raw_f64le_sha256"] = "0" * 64
    elif label == "extra call":
        calls.append(deepcopy(calls[0]))
    elif label == "no call":
        calls.clear()
    else:
        calls[0]["call"] = "augment"
    report = run(scope)
    assert report["attached"] == [] and "the C++ reference called the owner with other parameters, rows or targets" in report["refused"][0]["reason"]
    assert not (scope["out"] / METHOD).exists()


def test_the_cpp_call_must_ask_for_the_lineage(scope):
    scope["state"]["cpp"]["run"]["runtime"]["estimator_calls"][0]["params"].pop("return_lineage")
    report = run(scope)
    assert report["attached"] == [] and "other parameters, rows or targets" in report["refused"][0]["reason"]


def test_a_mixture_scope_without_a_cpp_reference_is_refused(scope, monkeypatch):
    del scope["case"]["cppReference"]
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["cases"][0] = scope["case"]
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    state = scope["state"]

    def read(paths, sdk, node, *, wires=None, packaged_yaml=None):  # no C++ archive is opened for this scope
        assert len(paths) == len(wires) == 3
        return [deepcopy(state["native"]), deepcopy(state["reference"]), deepcopy(state["archived"])]

    monkeypatch.setattr(collector, "read_archives", read)
    report = run(scope)
    assert report["attached"] == [] and "no same-SDK C++ reference" in report["refused"][0]["reason"]


@pytest.mark.parametrize("change", [
    {"comparisonProtocol": "python-sdk-generated-calibration-v1"},  # the single-parent protocol is not a mixture scope's
])
def test_a_scope_of_another_protocol_is_not_a_mixture_scope(scope, change):
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["scenarios"][0].update(change)
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    report = run(scope)
    assert report["attached"] == [] and "not a passing Python mixed-calibration scope" in report["refused"][0]["reason"]


def test_a_mixture_scope_that_is_not_a_passing_python_scope_is_refused(scope):
    scope["case"]["comparison"]["status"] = "fail"
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["cases"][0] = scope["case"]
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    report = run(scope)
    assert report["attached"] == [] and "not a passing Python mixed-calibration scope" in report["refused"][0]["reason"]


def test_a_host_that_names_a_different_exact_build_gets_no_receipt(scope):
    report = run(scope, expect={**R_EXPECT, "n4m_r_so_sha256": "8" * 64})
    assert report["attached"] == [] and "n4m_r_so_sha256 differs" in report["refused"][0]["reason"]
    with pytest.raises(ValueError, match="exact R SDK build is not named"):
        run(scope, expect={key: value for key, value in R_EXPECT.items() if key != "dag_cli_sha256"})


def test_the_float64_rows_of_two_mixture_hosts_are_compared_bit_for_bit_with_parents_targets_and_weights():
    ours, theirs = wasm_record(), r_record()
    ours["result"]["outputs"][0]["values"] = deepcopy(VALUES)
    audit = collector._float64_against(ours, theirs)
    assert audit["bit_identical"] is True and audit["cells_differing"] == 0
    assert audit["parent_ids_equal"] is True and audit["y_bit_identical"] is True
    assert audit["parent_weights_bit_identical"] is True and audit["binary32_identical"] is True
    theirs["result"]["outputs"][0]["y"] = [value + 1e-12 for value in TARGETS]
    theirs["result"]["outputs"][0]["values"][0][0] += 1e-12
    audit = collector._float64_against(ours, theirs)
    assert audit["y_bit_identical"] is False and audit["bit_identical"] is False and audit["binary32_identical"] is True
    assert audit["cells_differing"] == 1 and 0 < audit["max_abs"] < 1e-11


def test_a_mixture_host_profile_is_refused_when_the_single_parent_profile_is_asked_for_a_mixture_scope(scope):
    # The default (origin) profiles never select mixed-calibration scopes: their preview scopes are generated_calibration.
    from benchmarks.cross_binding.augmentation_host_evidence import HOSTS

    with pytest.raises(ValueError, match="runs and indexed scopes differ"):
        collector.collect(scope["preview"], [scope["runs"]], scope["out"], scope["preview"], "node", host=HOSTS["r"],
                          sdk_commit=SDK_COMMIT, library_sha256=LIBRARY, revision=REVISION, expect={})


@pytest.mark.parametrize(("name", "record", "keys"), [
    ("js_wasm", wasm_record, ("sdk_version", "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256",
                              "methods_estimator_roles_sha256", "harness_source_sha256", "methods_version")),
    ("rust_linked", lambda: rust_record("linked"), ("sdk_version", "harness_source_sha256", "harness_executable_sha256")),
    ("rust_dynamic", lambda: rust_record("dynamic"), ("sdk_version", "harness_source_sha256", "harness_executable_sha256")),
])
def test_core_mixture_hosts_must_be_told_every_build_fact_the_run_records(name, record, keys):
    assert tuple(MIXTURE_HOSTS[name].expected_keys) == keys
    assert record()["run"]["runtime"].get("harness_source_sha256") is not None


def test_the_octave_mixture_host_must_be_told_its_dag_ml_version_executable_and_every_hash():
    keys = set(MIXTURE_HOSTS["octave"].expected_keys)
    assert {"dag_ml_version", "octave_executable", "dag_cli_sha256", "core_cli_sha256", "procedure_mex_sha256",
            "role_pipeline_mex_sha256", "dag_ml_extension_sha256", "lane_driver_sha256"} <= keys
    assert "native_library_sha256" not in keys  # the Methods library is checked against the Python archive instead
    assert octave_record()["run"]["runtime"]["dag_ml_version"] == "0.7.1" and MIXTURE_HOSTS["octave"].mixture
