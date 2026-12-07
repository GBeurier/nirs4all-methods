"""Check the Rust Core route over archived Python SDK spectra cases."""

import hashlib
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_archived_wasm_transforms import plan
from benchmarks.cross_binding.run_matched_transform_routes import digest
from benchmarks.cross_binding.rust_pls_qualification.collect_rust_transforms import (
    archived_inputs,
    archived_rust_case,
    axis_basis,
    file_sha,
    refusal,
    verify_executables,
)

SNV = "preprocessing.scatter.snv"
DS = "models.transfer.ds"
AOM = "aom_pop.aom_preprocessing"
ROLES = {"n4m.roles.SNV": SNV, "n4m.roles.DS": DS}
NONE = {name: "none" for name in ("axis", "target_domain")}
MANIFEST = {
    SNV: {"params": [{"name": "ddof"}], "inputs": {**NONE, "y": "optional"},
          "capabilities": ["transform", "column_aligned"]},
    DS: {"params": [], "inputs": {**NONE, "target_domain": "required"}, "capabilities": ["transform"]},
}
AXIS = {"axis": [1.0, 2.0], "axis_unit": "nm", "x_dtype": "float32"}
FIT = {"sample_ids": ["a", "b"], "x": [[1.0, 2.0], [3.0, 4.0]], **AXIS}
EVALUATE = {"sample_ids": ["e"], "x": [[5.0, 6.0]], **AXIS}
STORED = float(np.float32(0.1))


def archived(operator, params=None, dataset=None, controller=None):
    step = {"operator": operator, "params": params or {}, "id": "transform"}
    if controller:
        step["controller"] = controller
    return {
        "sha256": "source-archive",
        "datasetSha256": "source-dataset",
        "recipe": {"language": "Python", "pipeline": [
            step, {"id": "observer", "operator": "qualification_capture_spectra"}]},
        "run": {"method": ROLES[operator], "mode": "in-n4a", "role": "binding",
                "runtime": {"native_library_sha256": "", "library_revision": "r"}},
        "dataset": dataset or {"fit": FIT, "evaluate": EVALUATE},
        "result": {"outputs": [{"name": "spectra", "sample_ids": ["e"], "axis": [1.0, 2.0],
                                "axis_unit": "nm", "dtype": "float32", "values": [[STORED, 2.0]]}]},
    }


@pytest.fixture
def host(tmp_path):
    library = tmp_path / "libn4m.so"
    library.write_bytes(b"methods")
    executable = tmp_path / "host"
    executable.write_bytes(b"rust")
    args = SimpleNamespace(linkage="dynamic", revision="r", native_library=library, rust_executable=executable)
    return args, hashlib.sha256(b"methods").hexdigest()


def rust_run(args, library_sha, source, inputs, values, *, basis, target, fit_inputs=None):
    """A Rust host receipt as the executable writes it for one archived case."""
    snapshot = "/tmp/core-snapshot/libn4m.so"
    planned = plan(source["run"]["method"], source, MANIFEST, ROLES)[1]["recipe"]["pipeline"]
    raw = {
        "id": "rust-core-dynamic-dev-release", "role": "binding", "mode": "in-n4a",
        "recipe": {"language": "Rust", "pipeline": [
            {"id": "transform", "operator": planned[0]["class"], "params": planned[0]["params"]},
            {"id": "terminal", "operator": planned[1]["class"], "params": planned[1]["params"]}]},
        "runtime": {
            "input_archive_sha256": source["sha256"], "dataset_sha256": source["datasetSha256"],
            "native_library_sha256": library_sha, "library_revision": "r", "build_profile": "dev-release",
            "methods_binding_linkage": "dynamic",
            "execution_api": "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform",
            "scope": "calibration fit and ordered held-out spectra", "fitted_state_replay_exact": True,
            "loaded_libn4m": {"before_first_call": [], "after_run": [snapshot]},
            "runtime_attestation": {"library_path": snapshot, "linkage": "dynamic", "library_sha256": library_sha,
                                    "source_library_path": str(args.native_library.resolve())},
            "effective_input_raw_f64le_sha256": {key: digest(value) for key, value in inputs.items()},
            "effective_input_shapes": {key: list(value.shape) for key, value in inputs.items()},
            "calibration_target": target, "spectra_axis_basis": basis,
        },
        "outputs": [{"name": "spectra", "sample_ids": ["e"], "axis": [1.0, 2.0], "axis_unit": "nm",
                     "shape": [1, 2], "values": values}],
    }
    if fit_inputs:
        raw["recipe"]["fit_inputs"] = fit_inputs
    return raw


def measure(args, library_sha, source, raw):
    detail = plan(source["run"]["method"], source, MANIFEST, ROLES)[1]
    return archived_rust_case(
        source, raw, detail, MANIFEST, "case", args, library_sha, file_sha(args.rust_executable)
    )


def test_pinned_executable_digest_refuses_a_replacement(tmp_path):
    executable = tmp_path / "host"
    executable.write_bytes(b"rust")
    pinned = {executable: file_sha(executable)}
    verify_executables(pinned)
    executable.write_bytes(b"another build")
    with pytest.raises(ValueError, match="Rust executable changed during qualification"):
        verify_executables(pinned)


def test_archived_inputs_use_row_ordinal_or_binary32_targets_and_pair_by_fit_order():
    unlabeled = archived_inputs({"fit": FIT, "evaluate": EVALUATE}, paired=False)
    assert unlabeled["y_train"].tolist() == [[0.0], [1.0]]
    labeled = archived_inputs({"fit": {**FIT, "y": [0.1, 0.2]}, "evaluate": EVALUATE}, paired=False)
    assert labeled["y_train"].tolist() == np.float32([[0.1], [0.2]]).astype(float).tolist()
    domain = {"source_sample_ids": ["b", "a"], "sample_ids": ["t:b", "t:a"], "x": [[7.0, 8.0], [9.0, 10.0]]}
    paired = archived_inputs({"fit": FIT, "evaluate": EVALUATE, "target_domain": domain}, paired=True)
    assert paired["x_target"].tolist() == [[9.0, 10.0], [7.0, 8.0]]


def test_axis_basis_follows_the_rust_precedence():
    aom = {"op_kinds": [0, 15], "param_offsets": [0, 0, 1], "op_params": [1], "gating_mode": "soft"}
    assert axis_basis(DS, {}, MANIFEST[DS], paired=True) == "paired_target_domain"
    assert axis_basis(AOM, aom, {"capabilities": ["transform"]}, paired=False) == "aom_identity_first_difference_bank"
    assert axis_basis(SNV, {}, MANIFEST[SNV], paired=False) == "manifest_column_aligned"
    with pytest.raises(ValueError, match="same-axis basis"):
        axis_basis(AOM, {**aom, "op_kinds": [0, 7]}, {"capabilities": ["transform"]}, paired=False)


def test_rust_spectra_rounded_to_binary32_match_the_archive_exactly(host):
    args, library_sha = host
    source = archived("n4m.roles.SNV", {"ddof": 1})
    source["run"]["runtime"]["native_library_sha256"] = library_sha
    inputs = archived_inputs(source["dataset"], paired=False)
    raw = rust_run(args, library_sha, source, inputs, [[0.1, 2.0]], basis="manifest_column_aligned",
                   target="row_ordinal")

    case = measure(args, library_sha, source, raw)

    (check,) = case["comparisons"]
    assert (check["left"], check["right"], check["status"]) == ("python-binding", raw["id"], "pass")
    assert check["right_rounded_to_binary32"] and check["max_abs_error"] == 0.0
    assert check["max_abs_error_unrounded"] > 0.0
    assert check["left_archive_sha256"] == raw["runtime"]["input_archive_sha256"] == "source-archive"
    assert raw["runtime"]["rust_executable_sha256"] == hashlib.sha256(b"rust").hexdigest()


def test_a_binary32_difference_is_a_failure_not_a_pass(host):
    args, library_sha = host
    source = archived("n4m.roles.SNV", {"ddof": 1})
    source["run"]["runtime"]["native_library_sha256"] = library_sha
    inputs = archived_inputs(source["dataset"], paired=False)
    differs = float(np.nextafter(np.float32(STORED), np.float32(1.0)))
    raw = rust_run(args, library_sha, source, inputs, [[differs, 2.0]], basis="manifest_column_aligned",
                   target="row_ordinal")

    (check,) = measure(args, library_sha, source, raw)["comparisons"]

    assert check["status"] == "fail" and check["max_abs_error"] > 0.0


@pytest.mark.parametrize("tamper", ["targets", "params", "replay", "library", "basis"])
def test_unverified_runs_are_refused(host, tamper):
    args, library_sha = host
    source = archived("n4m.roles.SNV", {"ddof": 1})
    source["run"]["runtime"]["native_library_sha256"] = library_sha
    inputs = archived_inputs(source["dataset"], paired=False)
    raw = rust_run(args, library_sha, source, inputs, [[0.1, 2.0]], basis="manifest_column_aligned",
                   target="row_ordinal")
    if tamper == "targets":
        raw["runtime"]["effective_input_raw_f64le_sha256"]["y_train"] = digest(np.ones((2, 1)))
    elif tamper == "params":
        raw["recipe"]["pipeline"][0]["params"] = {"ddof": 0}
    elif tamper == "replay":
        raw["runtime"]["fitted_state_replay_exact"] = False
    elif tamper == "library":
        source["run"]["runtime"]["native_library_sha256"] = "another-build"
    else:
        raw["runtime"]["spectra_axis_basis"] = "aom_identity_first_difference_bank"
    with pytest.raises(ValueError):
        measure(args, library_sha, source, raw)


def test_paired_transfer_fits_target_rows_in_calibration_order(host):
    args, library_sha = host
    domain = {"source_sample_ids": ["b", "a"], "sample_ids": ["t:b", "t:a"],
              "x": [[7.0, 8.0], [9.0, 10.0]], "axis": [1.0, 2.0], "axis_unit": "nm"}
    source = archived("n4m.roles.DS", dataset={"fit": FIT, "evaluate": EVALUATE, "target_domain": domain},
                      controller="qualification_paired_calibration")
    source["run"]["runtime"]["native_library_sha256"] = library_sha
    inputs = archived_inputs(source["dataset"], paired=True)
    fit_inputs = {"X_target": "target_domain rows in fit.sample_ids order by source_sample_ids"}
    raw = rust_run(args, library_sha, source, inputs, [[0.1, 2.0]], basis="paired_target_domain",
                   target="row_ordinal", fit_inputs=fit_inputs)

    assert measure(args, library_sha, source, raw)["comparisons"][0]["status"] == "pass"

    # Target rows in archived storage order, not paired with the calibration rows.
    raw["runtime"]["effective_input_raw_f64le_sha256"]["x_target"] = digest(np.asarray(domain["x"]))
    with pytest.raises(ValueError, match="archived inputs"):
        measure(args, library_sha, source, raw)


def test_refusal_reports_the_host_error_line():
    response = subprocess.CompletedProcess([], 1, b"", b"warning\nError: \"the method requires named fit inputs\"\n")
    assert refusal(response) == 'Error: "the method requires named fit inputs"'
