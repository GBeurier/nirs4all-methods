"""Stock R package transforms through the public R SDK: the claims they may support and the forgeries that must fail."""

import base64
import copy
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import pipeline_qualification as pq
from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding.stage_spectral_sdk_preview import spectral_libraries

MSC, SNV = "prospectr.msc", "prospectr.standardNormalVariate"
PACKAGE = {"package": "prospectr", "version": "0.2.8", "path": "/lib/prospectr", "repository": "CRAN",
           "files": {"DESCRIPTION": "a" * 64}}
FILE_SHA = "b" * 64


def encode(matrix):
    raw = np.ascontiguousarray(np.asarray(matrix, dtype="<f8")).tobytes()
    text = base64.b64encode(raw).decode()
    wrapped = "\n".join(text[i:i + 76] for i in range(0, len(text), 76))  # jsonlite wraps its base64 lines
    return {"rows": len(matrix), "cols": len(matrix[0]), "f64le_base64": wrapped,
            "raw_f64le_sha256": hashlib.sha256(raw).hexdigest()}


def dataset(rows_fit=6, rows_eval=3, width=5):
    rng = np.random.default_rng(3)
    axis = [4000.0 + 100.0 * i for i in range(width)]
    base = np.linspace(1.0, 2.0, width)

    def block(prefix, n):
        x = (rng.uniform(0.5, 1.5, (n, 1)) * base + rng.uniform(-0.2, 0.2, (n, 1))
             + 0.01 * rng.standard_normal((n, width))).astype(np.float32).astype(float)
        return {"sample_ids": [f"{prefix}-{i}" for i in range(n)], "x": x.tolist(), "x_dtype": "float32",
                "axis": axis, "axis_unit": "cm-1", "y": list(range(n))}

    return {"fit": block("fit", rows_fit), "evaluate": block("eval", rows_eval)}


def msc_rows(x, reference):
    rows = []
    for row in np.asarray(x, dtype=float):
        slope, offset = np.polyfit(reference, row, 1)
        rows.append((row - offset) / slope)
    return np.array(rows)


def msc_measurement(data):
    fit, held = np.asarray(data["fit"]["x"]), np.asarray(data["evaluate"]["x"])
    reference = fit.mean(axis=0)
    calibration, heldout = msc_rows(fit, reference), msc_rows(held, reference)
    runtime = {"R": "4.3.3", "sdk_version": "0.8.0", "sdk_rdb_sha256": "c" * 64, "sdk_rdx_sha256": "d" * 64,
               "external_package": PACKAGE, "n4m_r_version": "1.6.0", "n4m_r_so_sha256": "e" * 64,
               "library_revision": ev.PINS.methods_revision, "native_library_sha256": ev.PINS.library_sha256}
    recipe = {"name": MSC, "pipeline": [{"class": f"r.{MSC}", "params": {}},
                                        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}}]}
    return {
        "dataset_file_sha256": FILE_SHA,
        "direct": {"mode": "direct", "profile": MSC, "nirs4all_loaded": False, "dataset_sha256": FILE_SHA,
                   "runtime": {"R": "4.3.3", "prospectr": PACKAGE}, "calibration": encode(calibration),
                   "heldout": encode(heldout), "reference": encode(reference[None, :])},
        "sdk": {"mode": "sdk", "profile": MSC, "dataset_sha256": FILE_SHA, "recipe_text": json.dumps(recipe),
                "rebuilt_profile": MSC, "fit_calls": 1, "predict_calls": 1, "fit_refusal": None,
                "predict_refusal": None, "calibration": encode(calibration), "heldout": encode(heldout),
                "preprocess_equals_predict_input": True, "calibration_labels_preserved": True,
                "heldout_labels_preserved": True,
                "fitted_state": {"profile": MSC, "package": "prospectr", "callable": "msc", "operation": "fit_transform",
                                 "fit_scope": "training_rows", "package_version": "0.2.8",
                                 "n_features": len(data["fit"]["axis"])},
                "fitted_reference": encode(reference[None, :]),
                "n4m": {"step": "nirs4all_msc()", "fit_refusal": None, "calibration": encode(calibration + 1e-15),
                        "heldout": encode(heldout + 1e-15), "reference": encode(reference[None, :])},
                "runtime": runtime},
    }


def forged(measurement, *path, value):
    result = copy.deepcopy(measurement)
    node = result
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return result


class TestClaims:
    def test_snv_options_other_than_centre_scale_ddof1_are_refused_by_the_signature(self):
        data = dataset()
        for params in ({"with_mean": True, "with_std": True, "ddof": 0}, {"with_mean": False, "with_std": True, "ddof": 1},
                       {"with_mean": True, "with_std": False, "ddof": 0}):
            refusal = ev.scope_refusal(SNV, params, data)
            assert refusal["kind"] == "option" and "no form for" in refusal["reason"]

    def test_snv_ddof1_is_a_claim_only_on_rows_with_spread(self):
        params = {"with_mean": True, "with_std": True, "ddof": 1}
        data = dataset()
        assert ev.scope_refusal(SNV, params, data) is None
        for block in ("fit", "evaluate"):
            constant = copy.deepcopy(data)
            constant[block]["x"][1] = [0.6] * len(constant[block]["x"][1])
            refusal = ev.scope_refusal(SNV, params, constant)
            assert refusal["kind"] == "domain" and block in refusal["reason"] and "[1]" in refusal["reason"]

    def test_msc_has_no_option_and_refuses_constant_rows(self):
        data = dataset()
        assert ev.scope_refusal(MSC, {}, data) is None
        assert ev.scope_refusal(MSC, {"ddof": 1}, data)["kind"] == "option"
        data["evaluate"]["x"][0] = [2.0] * 5
        assert ev.scope_refusal(MSC, {}, data)["kind"] == "domain"

    def test_unknown_profiles_are_refused(self):
        with pytest.raises(ValueError, match="Unknown external profile"):
            ev.scope_refusal("prospectr.savitzkyGolay", {}, dataset())

    def test_a_scope_cannot_be_claimed_by_relabelling_its_options(self):
        params = {"with_mean": True, "with_std": True, "ddof": 1.0}  # 1.0 == 1, the same options
        assert ev.scope_refusal(SNV, params, dataset()) is None
        assert ev.scope_refusal(SNV, {"with_mean": True, "with_std": True}, dataset())["kind"] == "option"

    def test_dataset_join_compares_ids_axis_unit_shape_and_binary32_rows(self):
        data = dataset()
        assert ev.dataset_join(data, copy.deepcopy(data))["identical"]
        moved = copy.deepcopy(data)
        moved["fit"]["x"][0][0] += 1e-3
        join = ev.dataset_join(data, moved)
        assert not join["identical"] and join["blocks"]["fit"]["values"] is False and join["blocks"]["fit"]["sample_ids"]
        # One engineered row differs: the others are told apart from unrelated data by the row count.
        assert join["equal_rows"] == {"fit": 5, "evaluate": 3} and join["rows"] == {"fit": 6, "evaluate": 3}
        resized = dataset(rows_fit=7)
        assert ev.dataset_join(data, resized)["blocks"]["fit"]["shape"] is False


class TestMatrices:
    def test_wrapped_base64_is_accepted_and_checked(self):
        block = encode([[1.0, 2.0], [3.0, 4.0]])
        assert "\n" in encode(np.arange(60.0).reshape(3, 20).tolist())["f64le_base64"]
        assert ev.decode_matrix(block).tolist() == [[1.0, 2.0], [3.0, 4.0]]
        with pytest.raises(ValueError, match="shape or digest"):
            ev.decode_matrix({**block, "raw_f64le_sha256": "0" * 64})
        with pytest.raises(ValueError, match="shape or digest"):
            ev.decode_matrix({**block, "rows": 3})
        with pytest.raises(ValueError):
            ev.decode_matrix({**block, "f64le_base64": "not base64!"})


class TestMeasurement:
    def test_a_matching_run_is_summarised(self):
        data = dataset()
        summary = ev.verify_measurement(msc_measurement(data), data, MSC)
        assert summary["fit_calls"] == summary["predict_calls"] == 1
        assert summary["n4m_max_abs_heldout"] < 1e-14 and summary["reference_vs_column_means_max_abs"] == 0.0

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("direct", "nirs4all_loaded"), True, "loaded the SDK"),
        (("direct", "dataset_sha256"), "f" * 64, "same dataset"),
        (("sdk", "fit_calls"), 2, "traced calls"),
        (("sdk", "predict_calls"), 0, "traced calls"),
        (("sdk", "heldout_labels_preserved"), False, "traced calls"),
        (("sdk", "preprocess_equals_predict_input"), False, "traced calls"),
        (("sdk", "rebuilt_profile"), SNV, "R-native recipe"),
        (("sdk", "runtime", "R"), "4.4.0", "package, its version or R"),
        (("sdk", "runtime", "library_revision"), "0" * 40, "pinned"),
        (("sdk", "runtime", "native_library_sha256"), "0" * 64, "pinned"),
        (("sdk", "fitted_state", "n_features"), 4, "fitted state"),
        (("sdk", "fitted_state", "package_version"), "0.2.7", "fitted state"),
        (("sdk", "fit_refusal"), "refused", "recorded a refusal"),
    ])
    def test_a_forged_run_is_refused(self, path, value, message):
        data = dataset()
        with pytest.raises(ValueError, match=message):
            ev.verify_measurement(forged(msc_measurement(data), *path, value=value), data, MSC)

    def test_one_flipped_bit_between_the_direct_and_sdk_rows_is_refused(self):
        data = dataset()
        measurement = msc_measurement(data)
        rows = ev.decode_matrix(measurement["sdk"]["heldout"])
        rows[0, 0] = np.nextafter(rows[0, 0], np.inf)
        measurement["sdk"]["heldout"] = encode(rows)
        with pytest.raises(ValueError, match="not the stock callable's rows"):
            ev.verify_measurement(measurement, data, MSC)

    def test_a_nonfinite_row_is_refused(self):
        data = dataset()
        measurement = msc_measurement(data)
        rows = ev.decode_matrix(measurement["direct"]["calibration"])
        rows[1] = np.nan
        measurement["direct"]["calibration"] = measurement["sdk"]["calibration"] = encode(rows)
        with pytest.raises(ValueError, match="not the stock callable's rows"):
            ev.verify_measurement(measurement, data, MSC)

    def test_an_n4m_role_outside_the_predeclared_rule_is_refused_not_widened(self):
        data = dataset()
        measurement = msc_measurement(data)
        rows = ev.decode_matrix(measurement["sdk"]["n4m"]["heldout"])
        rows[0, 0] += 1e-9
        measurement["sdk"]["n4m"]["heldout"] = encode(rows)
        with pytest.raises(ValueError, match="outside the predeclared rule"):
            ev.verify_measurement(measurement, data, MSC)

    def test_the_fitted_reference_must_be_the_stock_one_and_the_calibration_means(self):
        data = dataset()
        measurement = msc_measurement(data)
        other = ev.decode_matrix(measurement["sdk"]["fitted_reference"])
        other[0, 0] += 1e-6
        measurement["sdk"]["fitted_reference"] = encode(other)
        with pytest.raises(ValueError, match="fitted reference"):
            ev.verify_measurement(measurement, data, MSC)

    def test_a_dataset_of_another_shape_is_refused(self):
        data = dataset()
        smaller = dataset(rows_eval=2)
        with pytest.raises(ValueError, match="shape differs"):
            ev.verify_measurement(msc_measurement(data), smaller | {"fit": data["fit"]}, MSC)


def comparison_rows(left, reference, atol=5e-7):
    return ev.scope_comparison(MSC, left, {"values": reference}, atol=atol, label="scipy.linalg.lstsq (gelsd, MSC)")


class TestComparison:
    def test_binary64_rows_are_rounded_to_the_reference_storage_and_both_deltas_are_kept(self):
        rows = np.array([[1.0000000123456789, 2.5], [3.25, -4.0000000987]])
        reference = rows.astype(np.float32).astype(np.float64)
        comparison = comparison_rows(rows, reference)
        assert comparison["max_abs_error"] == 0.0 and comparison["status"] == "pass"
        assert 0 < comparison["max_abs_error_binary64"] < 1e-7 and comparison["left_rounded_to_binary32"] is True

    def test_the_scope_tolerance_is_not_widened(self):
        rows = np.array([[1.0, 2.0]])
        comparison = comparison_rows(rows, rows + 1e-6, atol=5e-7)
        assert comparison["status"] == "fail" and comparison["atol"] == 5e-7 and comparison["rtol"] == 0.0

    def test_nonfinite_or_misshaped_rows_are_refused(self):
        with pytest.raises(ValueError, match="shape or are not finite"):
            comparison_rows(np.array([[np.nan, 1.0]]), np.array([[1.0, 1.0]]))
        with pytest.raises(ValueError, match="shape or are not finite"):
            comparison_rows(np.array([[1.0, 1.0]]), np.array([[1.0], [1.0]]))


SIGNATURES = {SNV: {"callable": "standardNormalVariate", "formals": ["X"]},
              MSC: {"callable": "msc", "formals": ["X", "ref_spectrum"]}}


class TestRefusalReceipts:
    def test_an_option_refusal_rests_on_the_callable_signature(self):
        refusal = ev.scope_refusal(SNV, {"with_mean": True, "with_std": True, "ddof": 0}, dataset())
        receipt = ev.refusal_receipt(SNV, "scope", {"ddof": 0}, refusal, None, SIGNATURES[SNV])
        assert receipt["claim"] == "no numeric cell" and receipt["formals"] == ["X"]
        with pytest.raises(ValueError, match="recorded signature"):
            ev.refusal_receipt(SNV, "scope", {}, refusal, None, {**SIGNATURES[SNV], "formals": ["X", "ddof"]})

    def test_a_domain_refusal_needs_the_sdk_to_refuse_before_calling_the_callable(self):
        refusal = {"kind": "domain", "reason": "fit rows [0] are exactly constant"}
        nan = encode([[float("nan"), float("nan")], [1.0, -1.0]])
        live = {"direct": {"calibration": nan, "heldout": nan},
                "sdk": {"fit_calls": 0, "fit_refusal": "constant rows (row 1)", "n4m": {"fit_refusal": None}}}
        receipt = ev.refusal_receipt(SNV, "scope", {}, refusal, live, SIGNATURES[SNV])
        assert receipt["stock_callable_nonfinite"] == {"calibration": True, "heldout": True}
        assert receipt["n4m_role"]["refusal"] is None
        with pytest.raises(ValueError, match="before calling"):
            ev.refusal_receipt(SNV, "scope", {}, refusal, forged(live, "sdk", "fit_calls", value=1), SIGNATURES[SNV])
        with pytest.raises(ValueError, match="live measurement"):
            ev.refusal_receipt(SNV, "scope", {}, refusal, None, SIGNATURES[SNV])


def owner_record(scenario="pls-normal-tall-v1", profile=MSC):
    rows = np.arange(12.0).reshape(3, 4) / 7
    outputs = [{"name": "transformed_spectra", "partition": part, "dtype": "float64", "shape": list(rows.shape),
                "raw_f64le_sha256": ev.f64_digest(rows), "values": rows.tolist()} for part in ("calibration", "heldout")]
    comparison = {"identical": False, "max_abs": 1e-12, "max_rel": 1e-12, "within_tolerance": True}
    return {
        "wire": ev.WIRE, "sha256": "9" * 64, "datasetSha256": "8" * 64, "dataset": {},
        "run": {"method": profile, "scenario": scenario, "mode": "in-n4a", "role": ev.OWNER_ROLE,
                "direct_runtime": {"R": "4.3.3", "prospectr": PACKAGE},
                "runtime": {"R": "4.3.3", "sdk": "nirs4all-r", "sdk_git_commit": ev.PINS.sdk_commit, "sdk_source_dirty": "0",
                            "external_package": PACKAGE, "library_revision": ev.PINS.methods_revision,
                            "native_library_sha256": ev.PINS.library_sha256}},
        "recipe": {"sdk": "nirs4all-r", "entrypoint": ev.ENTRYPOINT},
        "result": {"outputs": outputs, "observations": {
            "stock_callable": ev.PROFILES[profile]["symbol"], "direct_process_loaded_nirs4all": False,
            "row_ids_and_axis_preserved": True, "preprocess_equals_predict_input": True, "fit_calls": 1,
            "predict_calls": 1, "predict_refusal": None, "calibration_equals_direct": True, "heldout_equals_direct": True,
            "n4m_cpp": {"step": ev.PROFILES[profile]["n4m"], "atol": ev.N4M_ATOL, "rtol": ev.N4M_RTOL,
                        "calibration": dict(comparison), "heldout": dict(comparison)}}},
    }


class TestOwnerRecords:
    def test_a_genuine_record_is_summarised(self):
        summary = ev.verify_owner_record(owner_record())
        assert summary["fit_calls"] == summary["predict_calls"] == 1 and summary["documented_difference"] is False

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("wire",), "nirs4all-methods.pipeline-qualification", "not an external-transform"),
        (("run", "role"), "reference", "known profile"),
        (("run", "method"), "prospectr.savitzkyGolay", "known profile"),
        (("run", "runtime", "sdk_git_commit"), "0" * 40, "pinned clean commit"),
        (("run", "runtime", "sdk_source_dirty"), "1", "pinned clean commit"),
        (("run", "runtime", "native_library_sha256"), "0" * 64, "pinned one"),
        (("run", "runtime", "external_package", "version"), "0.2.7", "differ between"),
        (("run", "direct_runtime", "R"), "4.4.0", "differ between"),
        (("result", "observations", "direct_process_loaded_nirs4all"), True, "direct process"),
        (("result", "observations", "fit_calls"), 2, "call counts"),
        (("result", "observations", "calibration_equals_direct"), False, "exactly"),
        (("result", "observations", "n4m_cpp", "atol"), 1e-6, "predeclared rule"),
        (("result", "observations", "n4m_cpp", "heldout", "within_tolerance"), False, "outside the predeclared rule"),
    ])
    def test_a_forged_record_is_refused(self, path, value, message):
        with pytest.raises(ValueError, match=message):
            ev.verify_owner_record(forged(owner_record(), *path, value=value))

    def test_a_tampered_output_differs_from_its_digest(self):
        record = owner_record()
        record["result"]["outputs"][1]["values"][0][0] += 1e-9
        with pytest.raises(ValueError, match="digest"):
            ev.verify_owner_record(record)

    def test_the_documented_offset_loss_is_reported_as_a_difference_and_cannot_be_forged_into_a_match(self):
        record = owner_record(ev.OFFSET_SCENARIO)
        heldout = record["result"]["observations"]["n4m_cpp"]["heldout"]
        heldout.update(max_abs=6.089e-08, within_tolerance=False)
        assert ev.verify_owner_record(record)["documented_difference"] is True
        heldout.update(max_abs=7.0e-08)
        with pytest.raises(ValueError, match="documented"):
            ev.verify_owner_record(record)
        heldout.update(max_abs=6.089e-08, within_tolerance=True)
        with pytest.raises(ValueError, match="documented"):
            ev.verify_owner_record(record)

    def test_a_refused_predict_has_one_partition_and_no_heldout_claim(self):
        record = owner_record("pls-reflectance-wide-v1-constant-rows")
        observed = record["result"]["observations"]
        observed.update(predict_calls=0, predict_refusal="exactly constant rows")
        del observed["n4m_cpp"]["heldout"]
        record["result"]["outputs"].pop()
        assert ev.verify_owner_record(record)["predict_refusal"] == "exactly constant rows"
        record["result"]["outputs"].append(owner_record()["result"]["outputs"][1])
        with pytest.raises(ValueError, match="partitions"):
            ev.verify_owner_record(record)


def methods_reference_archive(data, tmp_path):
    """A Methods-wire record of an R SDK run beside the scope's Python reference, as Core would return them."""
    measurement = msc_measurement(data)
    run = ev.external_reference_run(measurement, data, MSC, owner_proof={"wire": ev.WIRE}, sdk_tarball_sha256="7" * 64)
    reference_rows = ev.decode_matrix(measurement["direct"]["heldout"]).astype(np.float32).astype(np.float64)
    reference = {
        "wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64,
        "recipe": {"language": "Python", "engine": "legacy", "compute_dtype": "float64", "pipeline": [
            {"operator": "scipy.linalg.lstsq (gelsd, MSC)", "params": {}, "id": "transform"},
            {"id": "observer", "operator": "qualification_capture_spectra"}]},
        "result": {"outputs": [{"name": "spectra", "sample_ids": data["evaluate"]["sample_ids"],
                                "axis": data["evaluate"]["axis"], "axis_unit": "cm-1", "dtype": "float32",
                                "shape": list(reference_rows.shape), "values": reference_rows.tolist()}]},
    }
    third = {"wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64, "dataset": data, "recipe": run["recipe"], "result": {
        "outputs": run["outputs"]}, "run": {"method": "preprocessing.scatter.msc", "scenario": "scope",
                                            "role": "third_party", "runtime": run["runtime"]}}
    return third, reference, run


class TestMethodsRun:
    def test_the_run_is_an_r_native_graph_with_the_exact_binary64_rows(self, tmp_path):
        data = dataset()
        third, reference, run = methods_reference_archive(data, tmp_path)
        output = run["outputs"][0]
        assert run["role"] == "third_party" and run["recipe"]["language"] == "R" and run["recipe"]["graph_kind"] == ev.GRAPH_KIND
        assert output["dtype"] == "float64" and output["raw_f64le_sha256"] == ev.f64_digest(output["values"])
        assert output["sample_ids"] == data["evaluate"]["sample_ids"] and "partition" not in output
        ev.verify_external_reference_archive(third, reference)

    def test_source_built_sdk_must_match_the_sealed_binding(self, tmp_path):
        third, reference, _ = methods_reference_archive(dataset(), tmp_path)
        runtime = third["run"]["runtime"]
        runtime.update(sdk_git_commit="a" * 40, library_revision="b" * 40, native_library_sha256="c" * 64)
        runtime["owner_proof"] = {"kind": ev.SOURCE_INSTALL, "sdk_git_commit": runtime["sdk_git_commit"],
                                  "sdk_tarball_sha256": runtime["sdk_tarball_sha256"], "binding_archive_sha256": "d" * 64}
        binding = {"datasetSha256": third["datasetSha256"], "sha256": "d" * 64,
                   "run": {"role": "binding", "method": third["run"]["method"], "scenario": third["run"]["scenario"],
                           "runtime": {key: runtime[key] for key in ("library_revision", "native_library_sha256")}}}
        ev.verify_external_reference_archive(third, reference, binding=binding)
        with pytest.raises(ValueError, match="sealed binding"):
            ev.verify_external_reference_archive(third, reference)
        with pytest.raises(ValueError, match="sealed binding"):
            ev.verify_external_reference_archive(third, reference, binding={**binding, "sha256": "e" * 64})
        with pytest.raises(ValueError, match="sealed binding"):
            ev.verify_external_reference_archive(third, reference, binding=forged(
                binding, "run", "runtime", "native_library_sha256", value="e" * 64))
        with pytest.raises(ValueError, match="installation provenance"):
            ev.verify_external_reference_archive(forged(third, "run", "runtime", "sdk_tarball_sha256", value="f" * 64),
                                          reference, binding=binding)

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("recipe", "language"), "Python", "R-native SDK graph"),
        (("recipe", "graph_kind"), "native_sdk", "R-native SDK graph"),
        (("run", "runtime", "entrypoint"), "nirs4all.run", "R-native SDK graph"),
        (("run", "runtime", "sdk_git_commit"), "0" * 40, "runtime record"),
        (("run", "runtime", "traced_calls"), {"fit": 1, "predict": 2}, "runtime record"),
        (("run", "runtime", "owner_proof"), {"wire": "other"}, "runtime record"),
        (("run", "role"), "reference", "third-party run"),
        (("wire",), ev.WIRE, "third-party run"),
    ])
    def test_a_forged_third_party_record_is_refused(self, tmp_path, path, value, message):
        third, reference, _ = methods_reference_archive(dataset(), tmp_path)
        with pytest.raises(ValueError, match=message):
            ev.verify_external_reference_archive(forged(third, *path, value=value), reference)

    def test_the_graph_must_keep_the_structure_of_the_scopes_graph(self, tmp_path):
        third, reference, _ = methods_reference_archive(dataset(), tmp_path)
        third["recipe"]["pipeline"][1]["inputs"] = ["somewhere else"]
        with pytest.raises(ValueError, match="structure"):
            ev.verify_external_reference_archive(third, reference)

    def test_another_callable_is_not_the_profile(self, tmp_path):
        third, reference, _ = methods_reference_archive(dataset(), tmp_path)
        third["recipe"]["pipeline"][0]["operator"] = "prospectr::standardNormalVariate"
        with pytest.raises(ValueError, match="profile's callable"):
            ev.verify_external_reference_archive(third, reference)


def staged_library(tmp_path, comparison_overrides=None, mutate=None):
    data = dataset()
    third, reference, run = methods_reference_archive(data, tmp_path)
    comparison = ev.scope_comparison(MSC, run["outputs"][0]["values"], reference["result"]["outputs"][0], atol=5e-7,
                                     label="scipy.linalg.lstsq (gelsd, MSC)")
    comparison |= {"left": ev.ROUTE, "right": "python-reference", **(comparison_overrides or {})}
    third["run"]["method"], third["run"]["scenario"] = "preprocessing.scatter.msc", "scope"
    if mutate:
        mutate(third, reference)
    case = {"id": "scope", "runs": [{"id": ev.ROUTE, "mode": "in-n4a", "role": "third_party",
                                      "archive": f"scope/{ev.ROUTE}.n4a"}], "comparisons": [comparison]}
    directory = tmp_path / "preprocessing.scatter.msc"
    key = (directory / "scope" / f"{ev.ROUTE}.n4a").resolve()
    return spectral_libraries(directory, "preprocessing.scatter.msc", "scope", case, reference, None, "node",
                              {key: third})


class TestStagedLibraryRow:
    def test_the_row_identifies_the_package_symbol_version_and_language(self, tmp_path):
        (row,), (link,) = staged_library(tmp_path)
        assert (row["name"], row["symbol"], row["version"], row["language"]) == ("prospectr", "prospectr::msc", "0.2.8", "R")
        assert row["referenceCheck"] == "pass" and row["referenceDelta"] == {
            "metric": "Max absolute spectral difference", "value": 0.0, "tolerance": 5e-07}
        assert link == {"label": "prospectr R SDK archive",
                        "path": f"preprocessing.scatter.msc/scope/{ev.ROUTE}.n4a"}

    def test_a_verdict_that_disagrees_with_the_archive_rows_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="verdict disagrees"):
            staged_library(tmp_path, {"status": "fail"})
        with pytest.raises(ValueError, match="verdict disagrees"):
            staged_library(tmp_path, {"max_abs_error": 1e-9})

    def test_binary64_rows_may_not_be_compared_without_the_declared_rounding(self, tmp_path):
        with pytest.raises(ValueError, match="binary32 storage"):
            staged_library(tmp_path, {"left_rounded_to_binary32": False})

    def test_a_run_of_another_dataset_is_unrelated(self, tmp_path):
        def other_dataset(third, reference):
            third["datasetSha256"] = "6" * 64

        with pytest.raises(ValueError, match="unrelated third-party run"):
            staged_library(tmp_path, mutate=other_dataset)

    def test_a_python_run_is_not_an_r_run_and_keeps_the_python_graph_rule(self, tmp_path):
        def python_graph(third, reference):
            third["recipe"]["language"] = "Python"

        with pytest.raises(ValueError, match="unrelated third-party run"):
            staged_library(tmp_path, mutate=python_graph)


def test_the_wire_is_registered_in_both_readers_with_the_owner_it_names():
    source = Path(pq.__file__).with_name("pipeline_archive_evidence.mjs").read_text(encoding="utf-8")
    assert f'export const R_EXTERNAL_TRANSFORM_WIRE = "{ev.WIRE}";' in source
    assert re.search(r"\[R_EXTERNAL_TRANSFORM_WIRE\]: \"nirs4all-r\"", source)
    assert pq.R_EXTERNAL_TRANSFORM_WIRE == ev.WIRE in pq.QUALIFICATION_WIRES


def _stock_r_ready():
    rscript = shutil.which("Rscript")
    if rscript is None:
        return False
    code = ('cat(all(vapply(c("prospectr", "mdatools", "jsonlite", "digest"), requireNamespace, TRUE, quietly = TRUE)) && '
            'as.character(packageVersion("prospectr")) == "0.2.8" && as.character(packageVersion("mdatools")) == "0.15.0")')
    done = subprocess.run([rscript, "--vanilla", "-e", code], capture_output=True, text=True, timeout=60, check=False)
    return done.stdout.strip() == "TRUE"


needs_stock_r = pytest.mark.skipif(not _stock_r_ready(), reason="needs Rscript with prospectr 0.2.8, mdatools 0.15.0, jsonlite and digest")


def run_driver(tmp_path, mode, profile, data=None):
    out = tmp_path / f"{mode}-{profile}.json"
    words = [mode] + ([str(tmp_path / "dataset.json")] if data is not None else []) + [profile, str(out)]
    if data is not None:
        (tmp_path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")
    subprocess.run([shutil.which("Rscript"), "--vanilla", str(rdriver), *words], check=True, timeout=120,
                   capture_output=True)
    return json.loads(out.read_text(encoding="utf-8"))


rdriver = Path(ev.__file__).with_name("qualification_drivers") / "r_external_transform.R"


@needs_stock_r
class TestStockCallableDriver:
    def test_the_signature_is_what_the_refusals_rest_on(self, tmp_path):
        for profile, spec in ev.PROFILES.items():
            record = run_driver(tmp_path, "signature", profile)
            assert record["formals"] == spec["formals"] and not record["nirs4all_loaded"]
            assert record["package_version"] == ev.pins_for(profile).package_version

    def test_msc_direct_rows_are_the_regression_on_the_calibration_mean(self, tmp_path):
        data = dataset()
        record = run_driver(tmp_path, "direct", MSC, data)
        fit, held = np.asarray(data["fit"]["x"]), np.asarray(data["evaluate"]["x"])
        assert record["nirs4all_loaded"] is False
        np.testing.assert_allclose(ev.decode_matrix(record["calibration"]), msc_rows(fit, fit.mean(axis=0)), rtol=0, atol=1e-10)
        np.testing.assert_allclose(ev.decode_matrix(record["heldout"]), msc_rows(held, fit.mean(axis=0)), rtol=0, atol=1e-10)
        np.testing.assert_allclose(ev.decode_matrix(record["reference"])[0], fit.mean(axis=0), rtol=0, atol=1e-15)

    def test_snv_direct_is_ddof1_and_nan_on_a_constant_row(self, tmp_path):
        data = dataset()
        data["fit"]["x"][0] = [0.6] * 5
        record = run_driver(tmp_path, "direct", SNV, data)
        rows = ev.decode_matrix(record["calibration"])
        assert np.isnan(rows[0]).all() and np.isfinite(rows[1:]).all()
        expected = np.asarray(data["fit"]["x"][1])
        np.testing.assert_allclose(rows[1], (expected - expected.mean()) / expected.std(ddof=1), rtol=0, atol=1e-14)
        assert ev.scope_refusal(SNV, {"with_mean": True, "with_std": True, "ddof": 1}, data)["kind"] == "domain"


# --- Kubelka-Munk: mdatools::prep.ref2km and stats::uniroot over it -------------------------------------------------

KM, KM_INVERSE = "mdatools.prep.ref2km", "mdatools.prep.ref2km.uniroot_inverse"
KM_METHODS = {KM: "preprocessing.signal_conversion.kubelka_munk",
              KM_INVERSE: "preprocessing.signal_conversion.from_kubelka_munk"}
KM_PACKAGE = {"package": "mdatools", "version": "0.15.0", "path": "/lib/mdatools", "repository": "CRAN",
              "files": {"DESCRIPTION": "a" * 64}}
KM_CALLABLES = {"prep.ref2km": "1" * 64, "uniroot": "2" * 64}
FORWARD_OPTIONS = {"is_percent": False, "epsilon": 1e-10}
PERCENT_OPTIONS = {"is_percent": True, "epsilon": 0.15}


def km_dataset(scale=1.0, inverse=False, low=None, low_in_heldout=True, high=None):
    """Reflectance rows in (0, scale) (or Kubelka-Munk values for the inverse); ``low`` plants a value below the clamp
    in the first calibration row and, unless ``low_in_heldout`` is false, in the first held-out row; ``high`` plants a
    value above the upper clamp in the second row of each block."""
    rng = np.random.default_rng(5)

    def block(prefix, n):
        x = rng.uniform(0.25, 0.75, (n, 5)) * scale if not inverse else rng.uniform(0.05, 3.0, (n, 5))
        if low is not None and not inverse and (prefix == "fit" or low_in_heldout):
            x[0, 0] = low * scale
        if high is not None and not inverse:
            x[1, 1] = high * scale
        return {"sample_ids": [f"{prefix}-{i}" for i in range(n)], "x": x.astype(np.float32).astype(float).tolist(),
                "x_dtype": "float32", "axis": [4000.0 + 100.0 * i for i in range(5)], "axis_unit": "cm-1",
                "y": list(range(n))}

    return {"fit": block("fit", 6), "evaluate": block("eval", 3)}


def km_stock(profile, rows, options):
    """What the stock functions return, in numbers: the whole-matrix forward and the converged inverse root."""
    x = np.asarray(rows, dtype=float)
    scale = 100.0 if options["is_percent"] else 1.0
    if profile == KM:
        return (1 - x / scale) ** 2 / (2 * x / scale)
    return scale / (1 + x + np.sqrt(x * (x + 2)))


def km_n4m(profile, rows, options):
    """The n4m role: the forward clamps the reflectance to [epsilon, 1 - epsilon], the inverse is the closed form."""
    if profile != KM:
        return km_stock(profile, rows, options) + 1e-15
    scale, epsilon = (100.0 if options["is_percent"] else 1.0), options["epsilon"]
    r = np.clip(np.asarray(rows, dtype=float) / scale, epsilon, 1 - epsilon)
    return (1 - r) ** 2 / (2 * r)


ADAPTER_FILE_SHA, ADAPTER_FUNCTION_SHA = "f" * 64, "1" * 64


def km_clipped_stock(options, rows):
    """The stock formula on the adapter's output: the reflectance fraction clipped to [epsilon, 1 - epsilon]."""
    fraction = ev.km_adapt(options, rows)[0]
    return (1 - fraction) ** 2 / (2 * fraction)


def km_measurement(profile, options, data, protocol=None):
    """A driver measurement. The forward defaults to the adapted protocol, the inverse to its only one."""
    forward = profile == KM
    protocol = protocol or (ev.PROTOCOL_CLIP if forward else ev.PROTOCOL_STOCK)
    clip = protocol == ev.PROTOCOL_CLIP
    unit = ev.km_step_unit(profile, options, protocol)
    adapter = (ev.adapter_record(options, data, function_sha256=ADAPTER_FUNCTION_SHA, file_sha256=ADAPTER_FILE_SHA)
               if clip else None)
    width, parts = len(data["fit"]["axis"]), {"calibration": data["fit"], "heldout": data["evaluate"]}
    stock = {part: km_clipped_stock(options, block["x"]) if clip else km_stock(profile, block["x"], options)
             for part, block in parts.items()}
    elements = {part: np.asarray(block["x"]).size for part, block in parts.items()}
    sdk_calls = {part: {"prep.ref2km": 1, "uniroot": 0} if forward else
                 {"prep.ref2km": 5 * n, "uniroot": n} for part, n in elements.items()}
    runtime = {"R": "4.3.3", "stats": "4.3.3", "sdk_version": "0.8.0", "sdk_rdb_sha256": "c" * 64, "sdk_rdx_sha256": "d" * 64,
               "external_package": dict(KM_PACKAGE), "n4m_r_version": "1.6.0", "n4m_r_so_sha256": "e" * 64,
               "library_revision": ev.KM_PINS.methods_revision, "native_library_sha256": ev.KM_PINS.library_sha256}
    recipe = {"name": profile, "pipeline": [{"class": f"r.{profile}", "params": {"reflectance_unit": unit}},
                                            {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}}]}
    state = {"profile": profile, "package": "mdatools", "callable": "prep.ref2km", "operation": "transform",
             "fit_scope": "none", "package_version": "0.15.0", "n_features": width, "params": {"reflectance_unit": unit}}
    if not forward:
        state |= {"solver": "stats::uniroot", "package_versions": {"mdatools": "0.15.0", "stats": "4.3.3"}}
    direct = {"mode": "direct", "profile": profile, "params": options, "protocol": protocol, "adapter": adapter,
              "nirs4all_loaded": False, "dataset_sha256": FILE_SHA,
              "callable_sha256": dict(KM_CALLABLES), "runtime": {"R": "4.3.3", "stats": "4.3.3", "mdatools": dict(KM_PACKAGE)}}
    script = {part: {**encode(stock[part]), "calls": {"prep.ref2km": elements[part], "uniroot": 0}} if forward else
              {**encode(stock[part]), "calls": sdk_calls[part]} for part in parts}
    direct |= {part: {**encode(stock[part]), "calls": sdk_calls[part]} for part in parts} | {"methods_script": script}
    return {
        "dataset_file_sha256": FILE_SHA, "params": options, "protocol": protocol, "direct": direct,
        "sdk": {"mode": "sdk", "profile": profile, "params": options, "protocol": protocol, "adapter": copy.deepcopy(adapter),
                "dataset_sha256": FILE_SHA,
                "recipe_text": json.dumps(recipe), "rebuilt_profile": profile, "rebuilt_params": {"reflectance_unit": unit},
                "callable_sha256": dict(KM_CALLABLES), "fit_calls": sdk_calls["calibration"], "predict_calls": sdk_calls["heldout"],
                "fit_refusal": None, "predict_refusal": None, "calibration": encode(stock["calibration"]),
                "heldout": encode(stock["heldout"]), "preprocess_equals_predict_input": True,
                "calibration_labels_preserved": True, "heldout_labels_preserved": True, "fitted_state": state,
                "n4m": {"step": ev.km_n4m_step(profile, options),
                        "calibration": encode(km_n4m(profile, data["fit"]["x"], options)),
                        "heldout": encode(km_n4m(profile, data["evaluate"]["x"], options))},
                "runtime": runtime},
    }


KM_CASES = [
    pytest.param(KM, FORWARD_OPTIONS, {}, id="forward-fraction"),
    pytest.param(KM, PERCENT_OPTIONS, {"scale": 100.0}, id="forward-percent-clamp-inactive"),
    pytest.param(KM_INVERSE, {"is_percent": False}, {"inverse": True}, id="inverse-fraction"),
    pytest.param(KM_INVERSE, {"is_percent": True}, {"inverse": True}, id="inverse-percent"),
]


class TestKubelkaMunkClaims:
    def test_the_options_are_the_profiles_and_nothing_else(self):
        data = km_dataset()
        for profile, options in ((KM, FORWARD_OPTIONS), (KM_INVERSE, {"is_percent": True})):
            assert ev.scope_refusal(profile, options, data) is None
        for options in ({"is_percent": False}, {**FORWARD_OPTIONS, "clip": 1}, {"is_percent": 1, "epsilon": 1e-10},
                        {"is_percent": False, "epsilon": 0.6}, {"is_percent": False, "epsilon": True}):
            assert ev.scope_refusal(KM, options, data)["kind"] == "option"
        assert ev.scope_refusal(KM_INVERSE, FORWARD_OPTIONS, data)["kind"] == "option"

    def test_rows_outside_the_stock_domain_are_refused_not_clamped(self):
        for bad in (0.0, -0.1, 1.5, float("nan")):
            data = km_dataset()
            data["evaluate"]["x"][1][2] = bad
            refusal = ev.scope_refusal(KM, FORWARD_OPTIONS, data)
            assert refusal["kind"] == "domain" and "evaluate" in refusal["reason"]
        negative = km_dataset(inverse=True)
        negative["fit"]["x"][0][0] = -0.01
        assert ev.scope_refusal(KM_INVERSE, {"is_percent": False}, negative)["kind"] == "domain"
        # Fraction rows read as percent are in the stock domain (0, 100]; the declared epsilon then clamps all of them.
        assert ev.scope_refusal(KM, PERCENT_OPTIONS, km_dataset()) is None
        assert ev.scope_difference(KM, PERCENT_OPTIONS, km_dataset())["clamp"]["clamped"] == 45

    def test_the_epsilon_clamp_is_a_difference_only_where_it_changes_a_value(self):
        assert ev.scope_difference(KM, FORWARD_OPTIONS, km_dataset()) is None
        assert ev.scope_difference(KM_INVERSE, {"is_percent": False}, km_dataset(inverse=True)) is None
        planted = km_dataset(scale=100.0, low=0.05)  # 5 percent < epsilon 0.15
        found = ev.scope_difference(KM, PERCENT_OPTIONS, planted)
        assert found["kind"] == "epsilon_clamp" and found["clamp"]["clamped"] == 2
        assert "0.15" in found["reason"] and "has no clamp" in found["reason"]
        assert ev.scope_difference(KM, {**PERCENT_OPTIONS, "epsilon": 0.01}, planted) is None
        # The comparison is on held-out rows: a clamp that only touches calibration rows changes nothing compared.
        calibration_only = km_dataset(scale=100.0, low=0.05, low_in_heldout=False)
        assert ev.km_clamp(PERCENT_OPTIONS, calibration_only)["clamped"] == 1
        assert ev.scope_difference(KM, PERCENT_OPTIONS, calibration_only) is None

    def test_a_held_out_row_that_is_a_calibration_row_is_not_held_out(self):
        data = km_dataset()
        assert ev.heldout_disjoint(data)["disjoint"]
        data["evaluate"]["x"][0] = list(data["fit"]["x"][2])
        assert ev.heldout_disjoint(data) == {"shared_ids": [], "shared_rows": 1, "disjoint": False}
        data["evaluate"]["sample_ids"][1] = "fit-3"
        assert ev.heldout_disjoint(data)["shared_ids"] == ["fit-3"]


class TestKubelkaMunkMeasurement:
    @pytest.mark.parametrize(("profile", "options", "shape"), KM_CASES)
    def test_a_genuine_rerun_is_verified(self, profile, options, shape):
        data = km_dataset(**shape)
        summary = ev.verify_measurement(km_measurement(profile, options, data), data, profile)
        assert summary["profile"] == profile and summary["n4m_max_abs_heldout"] < 1e-12
        assert summary["clamped_calibration"] == summary["clamped_heldout"] == 0

    def test_the_clamp_accounts_for_exactly_the_elements_where_n4m_leaves_the_rule(self):
        data = km_dataset(scale=100.0, low=0.05)
        summary = ev.verify_measurement(km_measurement(KM, PERCENT_OPTIONS, data, ev.PROTOCOL_RAW), data, KM)
        assert summary["protocol"] == ev.PROTOCOL_RAW
        assert (summary["clamped_calibration"], summary["n4m_outside_rule_calibration"]) == (1, 1)
        assert (summary["clamped_heldout"], summary["n4m_outside_rule_heldout"]) == (1, 1)

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("direct", "nirs4all_loaded"), True, "loaded the SDK"),
        (("sdk", "runtime", "external_package", "version"), "0.14.0", "differ between the two processes"),
        (("sdk", "runtime", "stats"), "4.4.0", "differ between the two processes"),
        (("sdk", "runtime", "library_revision"), "0" * 40, "pinned one"),
        (("sdk", "callable_sha256", "prep.ref2km"), "3" * 64, "function bodies differ"),
        (("sdk", "rebuilt_params"), {"reflectance_unit": "percent"}, "declared unit"),
        (("sdk", "predict_refusal"), "refused", "recorded a refusal"),
        (("sdk", "fit_calls"), {"prep.ref2km": 2, "uniroot": 0}, "traced calls"),
        (("direct", "calibration", "calls"), {"prep.ref2km": 2, "uniroot": 0}, "traced calls"),
        (("direct", "methods_script", "heldout", "calls"), {"prep.ref2km": 1, "uniroot": 0}, "per-value script"),
        (("sdk", "n4m", "step"), "n4m::n4m_kubelka_munk(is_percent = TRUE, epsilon = 0.1)", "did not run"),
        (("sdk", "fitted_state", "params"), {"reflectance_unit": "percent"}, "fitted state"),
        (("params",), {"is_percent": False, "epsilon": 1e-9}, "options"),
    ])
    def test_a_forged_forward_rerun_is_refused(self, path, value, message):
        data = km_dataset()
        with pytest.raises(ValueError, match=message):
            ev.verify_measurement(forged(km_measurement(KM, FORWARD_OPTIONS, data), *path, value=value), data, KM)

    def test_sdk_rows_that_are_not_the_direct_rows_are_refused_bit_for_bit(self):
        data = km_dataset()
        rows = km_stock(KM, data["evaluate"]["x"], FORWARD_OPTIONS)
        rows[0, 0] = np.nextafter(rows[0, 0], np.inf)
        with pytest.raises(ValueError, match="not the stock callable's rows"):
            ev.verify_measurement(forged(km_measurement(KM, FORWARD_OPTIONS, data), "sdk", "heldout", value=encode(rows)),
                                  data, KM)

    def test_n4m_leaving_the_rule_away_from_the_clamp_is_not_a_difference_to_document(self):
        data = km_dataset(scale=100.0, low=0.05)
        measurement = km_measurement(KM, PERCENT_OPTIONS, data, ev.PROTOCOL_RAW)
        moved = km_n4m(KM, data["evaluate"]["x"], PERCENT_OPTIONS)
        moved[1, 1] *= 1.001
        measurement["sdk"]["n4m"]["heldout"] = encode(moved)
        with pytest.raises(ValueError, match="elsewhere than at the epsilon clamp"):
            ev.verify_measurement(measurement, data, KM)

    def test_n4m_agreeing_with_the_stock_rows_at_a_clamped_element_contradicts_the_clamp(self):
        data = km_dataset(scale=100.0, low=0.05)
        measurement = km_measurement(KM, PERCENT_OPTIONS, data, ev.PROTOCOL_RAW)
        measurement["sdk"]["n4m"]["calibration"] = encode(km_stock(KM, data["fit"]["x"], PERCENT_OPTIONS) + 1e-15)
        with pytest.raises(ValueError, match="elsewhere than at the epsilon clamp"):
            ev.verify_measurement(measurement, data, KM)

    def test_the_inverse_must_solve_once_per_value(self):
        data = km_dataset(inverse=True)
        options = {"is_percent": False}
        measurement = km_measurement(KM_INVERSE, options, data)
        for part, key in (("calibration", "fit_calls"), ("heldout", "predict_calls")):
            short = forged(measurement, "sdk", key, value={"prep.ref2km": 5, "uniroot": 1})
            short["direct"][part]["calls"] = {"prep.ref2km": 5, "uniroot": 1}
            with pytest.raises(ValueError, match="once per value"):
                ev.verify_measurement(short, data, KM_INVERSE)

    def test_overlapping_held_out_rows_are_refused(self):
        data = km_dataset()
        data["evaluate"]["x"][0] = list(data["fit"]["x"][0])
        with pytest.raises(ValueError, match="not disjoint"):
            ev.verify_measurement(km_measurement(KM, FORWARD_OPTIONS, data), data, KM)


def km_owner_record(profile=KM, options=FORWARD_OPTIONS, shape=None, scenario="scope"):
    data = km_dataset(**(shape or {}))
    # The owner ran the raw stock default on its own rows: its record is the raw-default protocol.
    measurement = km_measurement(profile, options, data, ev.PROTOCOL_RAW if profile == KM else None)
    forward, unit = profile == KM, ev.km_unit(options)
    outputs = [{"name": "transformed_spectra", "partition": part, "dtype": "float64", "shape": list(rows.shape),
                "raw_f64le_sha256": ev.f64_digest(rows), "values": rows.tolist()}
               for part, rows in ((p, ev.decode_matrix(measurement["direct"][p])) for p in ("calibration", "heldout"))]
    clamp = ev.km_clamp(options, data) if forward else None

    def comparison(block):
        n = clamp["blocks"][block]["below"] + clamp["blocks"][block]["above"] if forward else 0
        return {"identical": False, "max_abs": 1e-16, "max_rel": 1e-16, "within_tolerance": n == 0, "outside_tolerance": n}

    n4m = {"step": ev.km_n4m_step(profile, options), "atol": ev.N4M_ATOL, "rtol": ev.N4M_RTOL,
           "calibration": comparison("fit"), "heldout": comparison("evaluate"),
           "clamp": {part: {"epsilon": options.get("epsilon"), **{k: clamp["blocks"][block][k] for k in ("below", "above", "elements")}}
                     for part, block in (("calibration", "fit"), ("heldout", "evaluate"))} if forward else None}
    observed = measurement["sdk"]
    return {
        "wire": ev.WIRE, "sha256": "9" * 64, "datasetSha256": "8" * 64, "dataset": {**data, "source": {"case": scenario}},
        "run": {"method": "kubelka_munk" if forward else "from_kubelka_munk", "profile": profile, "scenario": scenario,
                "mode": "in-n4a", "role": ev.OWNER_ROLE,
                "direct_runtime": {"R": "4.3.3", "stats": "4.3.3", "mdatools": KM_PACKAGE},
                "runtime": {"R": "4.3.3", "stats": "4.3.3", "sdk": "nirs4all-r", "sdk_git_commit": ev.KM_PINS.sdk_commit,
                            "sdk_source_dirty": "0", "external_package": KM_PACKAGE,
                            "library_revision": ev.KM_PINS.methods_revision, "native_library_sha256": ev.KM_PINS.library_sha256}},
        "recipe": {"sdk": "nirs4all-r", "entrypoint": ev.ENTRYPOINT, "methods_params": options,
                   "r_native_recipe": observed["recipe_text"]},
        "result": {"outputs": outputs, "observations": {
            "stock_callable": ev.PROFILES[profile]["symbol"], "profile": profile, "params": {"reflectance_unit": unit},
            "fit_calls": observed["fit_calls"], "predict_calls": observed["predict_calls"],
            "direct_reference_calls": {"calibration": measurement["direct"]["methods_script"]["calibration"]["calls"],
                                       "heldout": measurement["direct"]["methods_script"]["heldout"]["calls"]},
            "direct_process_loaded_nirs4all": False, "calibration_equals_methods_reference": True,
            "heldout_equals_methods_reference": True, "calibration_equals_documented_call": True if forward else None,
            "heldout_equals_documented_call": True if forward else None, "preprocess_equals_predict_input": True,
            "row_ids_and_axis_preserved": True, "fitted_state": observed["fitted_state"], "predict_refusal": None,
            "n4m_cpp": n4m}},
    }


class TestKubelkaMunkOwnerRecords:
    @pytest.mark.parametrize(("profile", "options", "shape"), KM_CASES)
    def test_a_genuine_record_is_summarised(self, profile, options, shape):
        summary = ev.verify_owner_record(km_owner_record(profile, options, shape))
        assert summary["profile"] == profile and summary["documented_difference"] is False
        assert summary["heldout_disjoint"]["disjoint"] and summary["epsilon_clamped_elements"] in {0, None}

    def test_the_clamp_difference_is_documented_by_its_element_count(self):
        shape = {"scale": 100.0, "low": 0.05}
        summary = ev.verify_owner_record(km_owner_record(KM, PERCENT_OPTIONS, shape))
        assert summary["documented_difference"] is True and summary["epsilon_clamped_elements"] == 2

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("run", "runtime", "sdk_git_commit"), ev.PINS.sdk_commit, "pinned clean commit"),
        (("run", "runtime", "external_package", "version"), "0.14.0", "differ between"),
        (("run", "direct_runtime", "stats"), "4.4.0", "differ between"),
        (("run", "method"), "from_kubelka_munk", "another method"),
        (("run", "profile"), "mdatools.prep.ref2km.nothing", "known profile"),
        (("recipe", "methods_params"), {"is_percent": False}, "Methods options"),
        (("result", "observations", "params"), {"reflectance_unit": "percent"}, "direct process"),
        (("result", "observations", "fit_calls"), {"prep.ref2km": 3, "uniroot": 0}, "traced calls"),
        (("result", "observations", "calibration_equals_methods_reference"), False, "exactly"),
        (("result", "observations", "n4m_cpp", "step"), "n4m::n4m_kubelka_munk(is_percent = TRUE)", "predeclared rule"),
        (("result", "observations", "n4m_cpp", "calibration", "outside_tolerance"), 2, "exactly the epsilon clamp"),
        (("result", "observations", "n4m_cpp", "heldout", "within_tolerance"), False, "exactly the epsilon clamp"),
    ])
    def test_a_forged_record_is_refused(self, path, value, message):
        with pytest.raises(ValueError, match=message):
            ev.verify_owner_record(forged(km_owner_record(), *path, value=value))

    def test_a_clamp_that_is_not_the_datasets_is_refused(self):
        record = km_owner_record(KM, PERCENT_OPTIONS, {"scale": 100.0, "low": 0.05})
        record["result"]["observations"]["n4m_cpp"]["clamp"]["calibration"]["below"] = 0
        with pytest.raises(ValueError, match="clamp"):
            ev.verify_owner_record(record)

    def test_overlapping_held_out_rows_in_the_owner_dataset_are_refused(self):
        record = km_owner_record()
        record["dataset"]["evaluate"]["x"][0] = list(record["dataset"]["fit"]["x"][0])
        with pytest.raises(ValueError, match="not disjoint"):
            ev.verify_owner_record(record)

    def test_the_inverse_record_names_both_stock_packages(self):
        record = km_owner_record(KM_INVERSE, {"is_percent": False}, {"inverse": True})
        record["result"]["observations"]["fitted_state"]["package_versions"] = {"mdatools": "0.15.0"}
        with pytest.raises(ValueError, match="both stock packages"):
            ev.verify_owner_record(record)


def km_reference_archive(profile, options, data, tmp_path, protocol=None):
    """A Methods-wire record of a Kubelka-Munk R SDK run beside the scope's NumPy reference, as Core returns them."""
    measurement = km_measurement(profile, options, data, protocol)
    run = ev.external_reference_run(measurement, data, profile, owner_proof={"wire": ev.WIRE}, sdk_tarball_sha256="7" * 64)
    reference_rows = km_n4m(profile, data["evaluate"]["x"], options).astype(np.float32).astype(np.float64)
    reference = {
        "wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64,
        "recipe": {"language": "Python", "engine": "legacy", "compute_dtype": "float64", "pipeline": [
            {"operator": "Kubelka–Munk equation (NumPy)", "params": options, "id": "transform"},
            {"id": "observer", "operator": "qualification_capture_spectra"}]},
        "result": {"outputs": [{"name": "spectra", "sample_ids": data["evaluate"]["sample_ids"],
                                "axis": data["evaluate"]["axis"], "axis_unit": "cm-1", "dtype": "float32",
                                "shape": list(reference_rows.shape), "values": reference_rows.tolist()}]},
    }
    third = {"wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64, "dataset": data, "recipe": run["recipe"],
             "result": {"outputs": run["outputs"]},
             "run": {"method": KM_METHODS[profile], "scenario": "scope", "role": "third_party", "runtime": run["runtime"]}}
    return third, reference, run


class TestKubelkaMunkMethodsRun:
    @pytest.mark.parametrize(("profile", "options", "shape"), KM_CASES)
    def test_the_run_is_an_r_native_graph_carrying_the_declared_options(self, tmp_path, profile, options, shape):
        third, reference, run = km_reference_archive(profile, options, km_dataset(**shape), tmp_path)
        ev.verify_external_reference_archive(third, reference)
        assert run["id"] == "r-mdatools-sdk" and run["recipe"]["methods_params"] == options
        steps = {node["id"]: node for node in run["recipe"]["pipeline"]}
        assert steps["transform"]["params"] == {"reflectance_unit": "fraction" if profile == KM else ev.km_unit(options)}
        assert ("epsilon_clip" in steps) == (profile == KM) and run["recipe"]["protocol"] == (
            ev.PROTOCOL_CLIP if profile == KM else ev.PROTOCOL_STOCK)

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("recipe", "methods_params"), {"is_percent": False, "epsilon": 1e-9}, "declared options"),
        (("recipe", "pipeline", 1, "params"), {"reflectance_unit": "percent"}, "unit it ran"),
        (("run", "runtime", "traced_calls"), {"fit": {"prep.ref2km": 2, "uniroot": 0}, "predict": {"prep.ref2km": 1, "uniroot": 0}},
         "runtime record"),
        (("run", "runtime", "sdk_git_commit"), ev.PINS.sdk_commit, "runtime record"),
        (("run", "runtime", "mdatools"), "0.14.0", "runtime record"),
        (("run", "runtime", "stats"), "4.4.0", "declared options"),
    ])
    def test_a_forged_record_is_refused(self, tmp_path, path, value, message):
        third, reference, _ = km_reference_archive(KM, FORWARD_OPTIONS, km_dataset(), tmp_path)
        with pytest.raises(ValueError, match=message):
            ev.verify_external_reference_archive(forged(third, *path, value=value), reference)

    def test_the_inverse_traces_one_solve_per_value(self, tmp_path):
        data = km_dataset(inverse=True)
        third, reference, run = km_reference_archive(KM_INVERSE, {"is_percent": False}, data, tmp_path)
        assert run["runtime"]["traced_calls"]["predict"]["uniroot"] == 15
        short = forged(third, "run", "runtime", "traced_calls", "predict", "uniroot", value=14)
        with pytest.raises(ValueError, match="runtime record"):
            ev.verify_external_reference_archive(short, reference)

    def test_the_comparison_keeps_the_scope_tolerance_and_records_signed_differences(self):
        stock = km_stock(KM, [[0.3, 0.5]], FORWARD_OPTIONS)
        reference = {"values": (stock + np.array([[2e-7, -3e-7]])).tolist()}
        comparison = ev.scope_comparison(KM, stock, reference, atol=5e-7, label="NumPy")
        assert comparison["status"] == "pass" and comparison["atol"] == 5e-7 and comparison["rtol"] == 0.0
        assert comparison["signed_error"]["min"] < 0 < comparison["signed_error"]["max"]
        assert comparison["signed_error"]["elements_beyond_atol"] == 0 and "external_note" not in comparison
        wide = ev.scope_comparison(KM, stock, {"values": (stock + 1e-6).tolist()}, atol=5e-7, label="NumPy", note="why")
        assert wide["status"] == "fail" and wide["atol"] == 5e-7 and wide["external_note"] == "why"
        assert wide["signed_error"]["elements_beyond_atol"] == 2
        with pytest.raises(ValueError, match="inside the scope tolerance"):
            ev.scope_comparison(KM, stock, reference, atol=5e-7, label="NumPy", note="not a difference")


def km_staged(tmp_path, profile, options, data, overrides=None, note=None, protocol=None, route=None):
    third, reference, run = km_reference_archive(profile, options, data, tmp_path, protocol)
    comparison = ev.scope_comparison(profile, run["outputs"][0]["values"], reference["result"]["outputs"][0], atol=5e-7,
                                     label="Kubelka–Munk equation (NumPy)", note=note,
                                     protocol=third["recipe"]["protocol"])
    route = route or run["id"]
    comparison |= {"left": route, "right": "python-reference", **(overrides or {})}
    method = KM_METHODS[profile]
    case = {"id": "scope", "runs": [{"id": route, "mode": "in-n4a", "role": "third_party",
                                      "archive": f"scope/{route}.n4a"}], "comparisons": [comparison]}
    key = (tmp_path / method / "scope" / f"{route}.n4a").resolve()
    return spectral_libraries(tmp_path / method, method, "scope", case, reference, None, "node", {key: third})


class TestKubelkaMunkLibraryRows:
    def test_the_forward_row_names_mdatools_and_its_version(self, tmp_path):
        (row,), (link,) = km_staged(tmp_path, KM, FORWARD_OPTIONS, km_dataset())
        assert (row["name"], row["symbol"], row["version"], row["language"]) == (
            "mdatools", "mdatools::prep.ref2km", "0.15.0", "R")
        assert row["referenceCheck"] == "pass" and row["externalWarning"] is False
        assert link["label"] == "mdatools R SDK archive"

    def test_the_inverse_row_is_identified_by_its_solver_package_and_r_version(self, tmp_path):
        (row,), _ = km_staged(tmp_path, KM_INVERSE, {"is_percent": False}, km_dataset(inverse=True))
        assert (row["name"], row["symbol"], row["version"]) == (
            "stats", "stats::uniroot over mdatools::prep.ref2km", "4.3.3")

    def test_a_declared_clamp_is_published_as_a_documented_external_path(self, tmp_path):
        data = km_dataset(scale=100.0, low=0.05)
        note = ev.scope_difference(KM, PERCENT_OPTIONS, data)["reason"]
        (row,), _ = km_staged(tmp_path, KM, PERCENT_OPTIONS, data, note=note, protocol=ev.PROTOCOL_RAW)
        assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
        assert row["note"] == "External behaviour variant, the raw stock default (no epsilon clip): " + note
        assert row["referenceDelta"]["value"] > row["referenceDelta"]["tolerance"] == 5e-7

    def test_a_difference_without_its_documentation_stays_a_failure(self, tmp_path):
        with pytest.raises(ValueError, match="documented external variant"):
            km_staged(tmp_path, KM, PERCENT_OPTIONS, km_dataset(scale=100.0, low=0.05), protocol=ev.PROTOCOL_RAW)

    def test_another_documentation_than_the_scopes_own_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="not the declared setting"):
            km_staged(tmp_path, KM, PERCENT_OPTIONS, km_dataset(scale=100.0, low=0.05), note="the callable is slower",
                      protocol=ev.PROTOCOL_RAW)

    def test_a_clamp_note_on_a_scope_whose_clamp_changes_nothing_is_refused(self, tmp_path):
        data = km_dataset(scale=100.0, low=0.05)
        note = ev.scope_difference(KM, PERCENT_OPTIONS, data)["reason"]
        quiet = km_dataset(scale=100.0)
        with pytest.raises(ValueError, match="inside the scope tolerance|not the declared setting"):
            km_staged(tmp_path, KM, PERCENT_OPTIONS, quiet, note=note, protocol=ev.PROTOCOL_RAW)

    def test_the_declared_rounding_and_verdict_checks_apply_to_the_new_profiles(self, tmp_path):
        with pytest.raises(ValueError, match="binary32 storage"):
            km_staged(tmp_path, KM, FORWARD_OPTIONS, km_dataset(), {"left_rounded_to_binary32": False})
        with pytest.raises(ValueError, match="verdict disagrees"):
            km_staged(tmp_path, KM, FORWARD_OPTIONS, km_dataset(), {"status": "fail"})


PLANTED = {"scale": 100.0, "low": 0.02, "high": 0.97}
CLIP_OPTIONS = [
    pytest.param({"is_percent": False, "epsilon": 1e-10}, {"scale": 1.0, "low": 0.02, "high": 0.97}, 0, id="fraction-1e-10-inactive"),
    pytest.param({"is_percent": False, "epsilon": 0.05}, {"scale": 1.0, "low": 0.02, "high": 0.97}, 2, id="fraction-0.05"),
    pytest.param({"is_percent": True, "epsilon": 0.1}, PLANTED, 2, id="percent-0.1"),
    pytest.param({"is_percent": True, "epsilon": 0.15}, PLANTED, 2, id="percent-0.15"),
]


class TestEpsilonClipAdapter:
    """The named adapter ``epsilon_clip``: the n4m role's own clamp, recorded as a step before the external node."""

    @pytest.mark.parametrize(("options", "shape", "per_block"), CLIP_OPTIONS)
    def test_the_adapter_is_the_clamp_of_the_n4m_role_and_the_stock_rows_follow_it(self, options, shape, per_block):
        data = km_dataset(**shape)
        clipped, mask, below, above = ev.km_adapt(options, data["evaluate"]["x"])
        epsilon = options["epsilon"]
        assert clipped.min() >= epsilon and clipped.max() <= 1 - epsilon or not mask.any()
        assert (below, above) == ((1, 1) if per_block else (0, 0)) and int(mask.sum()) == per_block
        summary = ev.verify_measurement(km_measurement(KM, options, data), data, KM)
        assert summary["protocol"] == ev.PROTOCOL_CLIP
        assert summary["clamped_calibration"] == summary["clamped_heldout"] == per_block
        # With the adapter, n4m on the raw rows and the epsilon option is inside the rule everywhere, with the p95 recorded.
        assert summary["n4m_outside_rule_calibration"] == summary["n4m_outside_rule_heldout"] == 0
        assert summary["n4m_p95_abs"] <= summary["n4m_max_abs"] <= 1e-12 and summary["n4m_elements"] == 45

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("direct", "adapter", "heldout", "below"), 5, "differs between the direct process"),
        (("direct", "adapter"), None, "differs between the direct process"),
        (("sdk", "adapter"), None, "differs between the direct process"),
        (("direct", "protocol"), ev.PROTOCOL_RAW, "declared protocol"),
        (("sdk", "protocol"), ev.PROTOCOL_STOCK, "not a protocol|declared protocol"),
    ])
    def test_a_measurement_whose_two_processes_disagree_on_the_adapter_is_refused(self, path, value, message):
        data = km_dataset(**PLANTED)
        with pytest.raises(ValueError, match=message):
            ev.verify_measurement(forged(km_measurement(KM, PERCENT_OPTIONS, data), *path, value=value), data, KM)

    @pytest.mark.parametrize(("field", "value"), [
        (("heldout", "below"), 0), (("heldout", "above"), 5), (("calibration", "elements"), 10),
        (("heldout", "mask_sha256"), "0" * 64), (("calibration", "input_f64le_sha256"), "0" * 64),
        (("epsilon",), 0.2), (("scale",), 1.0), (("lower",), 0.0), (("upper",), 1.0),
    ])
    def test_an_adapter_record_that_is_not_the_datasets_own_clip_is_refused(self, field, value):
        data = km_dataset(**PLANTED)
        measurement = km_measurement(KM, PERCENT_OPTIONS, data)
        for source in ("direct", "sdk"):  # both processes agree on the wrong record
            node = measurement[source]["adapter"]
            for key in field[:-1]:
                node = node[key]
            node[field[-1]] = value
        with pytest.raises(ValueError, match="not the dataset's own"):
            ev.verify_measurement(measurement, data, KM)

    def test_a_clip_recorded_for_other_rows_is_refused_whatever_the_stock_rows_say(self):
        measurement = km_measurement(KM, PERCENT_OPTIONS, km_dataset(**PLANTED))
        other = km_dataset(**PLANTED)
        other["evaluate"]["x"][2][2] = 55.0  # an element the clip leaves alone, so the adapter's output rows differ
        with pytest.raises(ValueError, match="not the dataset's own"):
            ev.verify_measurement(measurement, other, KM)
        # A clipped element that only moves inside the clip leaves every recorded digest true: nothing to refuse.
        same = km_dataset(**PLANTED)
        same["evaluate"]["x"][0][0] = 4.0
        ev.verify_measurement(measurement, same, KM)

    def test_an_adapter_recorded_in_a_protocol_without_it_is_refused(self):
        data = km_dataset(**PLANTED)
        raw = km_measurement(KM, PERCENT_OPTIONS, data, ev.PROTOCOL_RAW)
        adapter = km_measurement(KM, PERCENT_OPTIONS, data)["direct"]["adapter"]
        for source in ("direct", "sdk"):
            raw[source]["adapter"] = adapter
        with pytest.raises(ValueError, match="without the adapter recorded one"):
            ev.verify_measurement(raw, data, KM)

    def test_n4m_leaving_the_rule_is_refused_although_the_adapter_applies_the_clamp(self):
        data = km_dataset(**PLANTED)
        measurement = km_measurement(KM, PERCENT_OPTIONS, data)
        moved = km_n4m(KM, data["evaluate"]["x"], PERCENT_OPTIONS)
        moved[0, 0] *= 1.0000001
        measurement["sdk"]["n4m"]["heldout"] = encode(moved)
        with pytest.raises(ValueError, match="although the adapter applies its clamp"):
            ev.verify_measurement(measurement, data, KM)

    def test_the_inverse_has_one_protocol_and_no_adapter(self):
        data = km_dataset(inverse=True)
        measurement = km_measurement(KM_INVERSE, {"is_percent": True}, data)
        assert measurement["protocol"] == ev.PROTOCOL_STOCK and measurement["direct"]["adapter"] is None
        assert ev.verify_measurement(measurement, data, KM_INVERSE)["n4m_elements"] == 45
        for protocol in (ev.PROTOCOL_CLIP, ev.PROTOCOL_RAW):
            with pytest.raises(ValueError, match="not a protocol"):
                ev.verify_measurement(forged(measurement, "protocol", value=protocol), data, KM_INVERSE)

    def test_the_two_protocols_differ_at_exactly_the_clipped_elements(self):
        data = km_dataset(**PLANTED)
        adapted = km_measurement(KM, PERCENT_OPTIONS, data)
        raw = km_measurement(KM, PERCENT_OPTIONS, data, ev.PROTOCOL_RAW)
        assert ev.verify_variant_pair(adapted, raw, data, KM) == {"differing_elements": {"calibration": 2, "heldout": 2},
                                                                  "equal_elsewhere": True}
        rows = ev.decode_matrix(raw["direct"]["heldout"])
        rows[2, 3] = np.nextafter(rows[2, 3], np.inf)  # an element the adapter does not clip
        n4m = ev.decode_matrix(raw["sdk"]["n4m"]["heldout"])
        n4m[2, 3] = rows[2, 3]  # n4m follows, so that the raw run is internally consistent
        raw["direct"]["heldout"] = encode(rows) | {"calls": {"prep.ref2km": 1, "uniroot": 0}}
        raw["sdk"]["heldout"] = encode(rows)
        raw["sdk"]["n4m"]["heldout"] = encode(n4m)
        raw["direct"]["methods_script"]["heldout"] = encode(rows) | {"calls": {"prep.ref2km": 15, "uniroot": 0}}
        ev.verify_measurement(raw, data, KM)
        with pytest.raises(ValueError, match="differ at exactly the elements the adapter clips"):
            ev.verify_variant_pair(adapted, raw, data, KM)
        same = km_measurement(KM, PERCENT_OPTIONS, data)
        with pytest.raises(ValueError, match="adapted and a raw-default"):
            ev.verify_variant_pair(adapted, same, data, KM)

    def test_the_adapted_run_records_its_step_before_the_external_node(self, tmp_path):
        data = km_dataset(**PLANTED)
        third, reference, run = km_reference_archive(KM, PERCENT_OPTIONS, data, tmp_path)
        pipeline = run["recipe"]["pipeline"]
        assert [node["id"] for node in pipeline] == ["epsilon_clip", "transform", "observer"] and run["id"] == "r-mdatools-sdk"
        assert pipeline[0]["operator"] == ev.ADAPTER_OPERATOR and pipeline[0]["params"]["heldout"]["above"] == 1
        assert pipeline[1]["params"] == {"reflectance_unit": "fraction"}
        ev.verify_external_reference_archive(third, reference, route="r-mdatools-sdk")

    @pytest.mark.parametrize(("mutate", "message"), [
        (lambda third: third["recipe"]["pipeline"].reverse(), "adapter step"),
        (lambda third: third["recipe"]["pipeline"].pop(0), "adapter step"),
        (lambda third: third["recipe"]["pipeline"][0]["params"]["calibration"].update(below=0), "exact clip"),
        (lambda third: third["recipe"]["pipeline"][0]["params"].update(epsilon=0.2), "exact clip"),
        (lambda third: third["recipe"]["pipeline"][0].update(operator="numpy.clip"), "exact clip"),
        (lambda third: third["dataset"]["evaluate"]["x"][0].__setitem__(0, 50.0), "exact clip"),
        (lambda third: third["recipe"].update(protocol=ev.PROTOCOL_RAW), "adapter step|route"),
        (lambda third: third["recipe"].update(protocol="made-up"), "protocol of its profile"),
    ])
    def test_a_forged_adapted_archive_is_refused(self, tmp_path, mutate, message):
        third, reference, _ = km_reference_archive(KM, PERCENT_OPTIONS, km_dataset(**PLANTED), tmp_path)
        mutate(third)
        with pytest.raises(ValueError, match=message):
            ev.verify_external_reference_archive(third, reference, route="r-mdatools-sdk")

    def test_a_raw_default_run_is_never_the_adapted_route_nor_the_reverse(self, tmp_path):
        data = km_dataset(**PLANTED)
        raw, reference, run = km_reference_archive(KM, PERCENT_OPTIONS, data, tmp_path, ev.PROTOCOL_RAW)
        assert run["id"] == "r-mdatools-sdk-raw-default" and [n["id"] for n in run["recipe"]["pipeline"]] == [
            "transform", "observer"] and run["recipe"]["pipeline"][0]["params"] == {"reflectance_unit": "percent"}
        ev.verify_external_reference_archive(raw, reference, route="r-mdatools-sdk-raw-default")
        with pytest.raises(ValueError, match="route of its protocol"):
            ev.verify_external_reference_archive(raw, reference, route="r-mdatools-sdk")
        adapted, reference, _ = km_reference_archive(KM, PERCENT_OPTIONS, data, tmp_path)
        with pytest.raises(ValueError, match="route of its protocol"):
            ev.verify_external_reference_archive(adapted, reference, route="r-mdatools-sdk-raw-default")

    def test_the_adapted_row_passes_and_says_what_the_step_clipped(self, tmp_path):
        data = km_dataset(**PLANTED)
        (row,), (link,) = km_staged(tmp_path, KM, PERCENT_OPTIONS, data)
        assert row["referenceCheck"] == "pass" and row["externalWarning"] is False and row["name"] == "mdatools"
        assert "epsilon_clip" in row["note"] and "[0.15, 0.85]" in row["note"] and "4 of 45 elements (held-out 2)" in row["note"]
        assert link["path"].endswith("r-mdatools-sdk.n4a")

    def test_the_raw_default_variant_is_the_documented_external_behaviour_and_the_adapted_run_cannot_be(self, tmp_path):
        data = km_dataset(**PLANTED)
        note = ev.scope_difference(KM, PERCENT_OPTIONS, data)["reason"]
        (row,), (link,) = km_staged(tmp_path, KM, PERCENT_OPTIONS, data, note=note, protocol=ev.PROTOCOL_RAW)
        assert (row["referenceCheck"], row["externalWarning"]) == ("informational", True)
        assert row["note"].startswith("External behaviour variant, the raw stock default") and link["path"].endswith(
            "r-mdatools-sdk-raw-default.n4a")
        # A documentation on a comparison that passes is refused outright.
        with pytest.raises(ValueError, match="inside the scope tolerance"):
            km_staged(tmp_path, KM, PERCENT_OPTIONS, data, note=note)

    def test_an_adapted_run_beyond_the_scope_tolerance_stays_a_failure(self, tmp_path):
        data = km_dataset(**PLANTED)
        third, reference, run = km_reference_archive(KM, PERCENT_OPTIONS, data, tmp_path)
        output = reference["result"]["outputs"][0]
        output["values"] = (np.asarray(output["values"]) + 1e-5).tolist()
        comparison = ev.scope_comparison(KM, run["outputs"][0]["values"], output, atol=5e-7, label="NumPy",
                                         protocol=ev.PROTOCOL_CLIP) | {"left": "r-mdatools-sdk", "right": "python-reference"}
        case = {"id": "scope", "runs": [{"id": "r-mdatools-sdk", "mode": "in-n4a", "role": "third_party",
                                          "archive": "scope/r-mdatools-sdk.n4a"}], "comparisons": [comparison]}
        key = (tmp_path / KM_METHODS[KM] / "scope" / "r-mdatools-sdk.n4a").resolve()
        (row,), _ = spectral_libraries(tmp_path / KM_METHODS[KM], KM_METHODS[KM], "scope", case, reference, None, "node",
                                       {key: third})
        assert (row["referenceCheck"], row["externalWarning"]) == ("fail", False)
        # Documenting that failure with the epsilon clamp is refused: the adapted run already applies the clamp.
        comparison["external_note"] = ev.scope_difference(KM, PERCENT_OPTIONS, data)["reason"]
        with pytest.raises(ValueError, match="raw stock default"):
            spectral_libraries(tmp_path / KM_METHODS[KM], KM_METHODS[KM], "scope", case, reference, None, "node", {key: third})


@needs_stock_r
class TestKubelkaMunkDriver:
    def test_the_direct_forward_is_the_whole_matrix_call_and_the_script_agrees(self, tmp_path):
        data = km_dataset(scale=100.0)
        out = tmp_path / "direct.json"
        (tmp_path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([shutil.which("Rscript"), "--vanilla", str(rdriver), "direct", str(tmp_path / "dataset.json"), KM,
                        str(out), json.dumps(PERCENT_OPTIONS)], check=True, timeout=120, capture_output=True)
        record = json.loads(out.read_text(encoding="utf-8"))
        rows = ev.decode_matrix(record["heldout"])
        np.testing.assert_allclose(rows, km_stock(KM, data["evaluate"]["x"], PERCENT_OPTIONS), rtol=1e-14, atol=0)
        script = ev.decode_matrix(record["methods_script"]["heldout"])
        assert np.array_equal(rows, script) and record["nirs4all_loaded"] is False
        assert record["heldout"]["calls"] == {"prep.ref2km": 1, "uniroot": 0}
        assert record["methods_script"]["heldout"]["calls"] == {"prep.ref2km": 15, "uniroot": 0}

    def test_the_adapter_runs_before_the_stock_call_and_is_the_recorded_clip(self, tmp_path):
        data = km_dataset(**PLANTED)
        out = tmp_path / "direct.json"
        (tmp_path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([shutil.which("Rscript"), "--vanilla", str(rdriver), "direct", str(tmp_path / "dataset.json"), KM,
                        str(out), json.dumps(PERCENT_OPTIONS), ev.PROTOCOL_CLIP], check=True, timeout=120, capture_output=True)
        record = json.loads(out.read_text(encoding="utf-8"))
        assert record["protocol"] == ev.PROTOCOL_CLIP and "epsilon_clip" in record["call"]
        adapter = record["adapter"]
        assert adapter == ev.adapter_record(PERCENT_OPTIONS, data, function_sha256=adapter["function_sha256"],
                                            file_sha256=adapter["file_sha256"])
        assert adapter["file_sha256"] == hashlib.sha256(rdriver.with_name("km_epsilon_clip.R").read_bytes()).hexdigest()
        rows = ev.decode_matrix(record["heldout"])
        assert np.array_equal(rows, km_clipped_stock(PERCENT_OPTIONS, data["evaluate"]["x"])) or np.allclose(
            rows, km_clipped_stock(PERCENT_OPTIONS, data["evaluate"]["x"]), rtol=1e-14, atol=0)
        assert np.array_equal(rows, ev.decode_matrix(record["methods_script"]["heldout"]))
        assert record["heldout"]["calls"] == {"prep.ref2km": 1, "uniroot": 0}

    def test_a_protocol_the_profile_does_not_have_is_refused_by_the_driver(self, tmp_path):
        data = km_dataset(**PLANTED)
        (tmp_path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")
        for profile, options, protocol in ((KM, PERCENT_OPTIONS, "stock-default"), (KM, PERCENT_OPTIONS, "made-up"),
                                           (KM_INVERSE, {"is_percent": True}, ev.PROTOCOL_CLIP)):
            done = subprocess.run([shutil.which("Rscript"), "--vanilla", str(rdriver), "direct", str(tmp_path / "dataset.json"),
                                   profile, str(tmp_path / f"{protocol}-{profile}.json"), json.dumps(options), protocol],
                                  timeout=120, capture_output=True, check=False)
            assert done.returncode != 0 and b"unknown protocol" in done.stderr

    def test_the_direct_inverse_solves_once_per_value(self, tmp_path):
        data = km_dataset(inverse=True)
        out = tmp_path / "direct.json"
        (tmp_path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([shutil.which("Rscript"), "--vanilla", str(rdriver), "direct", str(tmp_path / "dataset.json"),
                        KM_INVERSE, str(out), json.dumps({"is_percent": False})], check=True, timeout=120, capture_output=True)
        record = json.loads(out.read_text(encoding="utf-8"))
        np.testing.assert_allclose(ev.decode_matrix(record["heldout"]), km_stock(KM_INVERSE, data["evaluate"]["x"], {"is_percent": False}),
                                   rtol=0, atol=1e-12)
        assert record["heldout"]["calls"]["uniroot"] == 15 and record["heldout"]["calls"]["prep.ref2km"] >= 30
        assert record["callable_sha256"].keys() == {"prep.ref2km", "uniroot"}


def test_the_driver_runs_the_methods_reference_script_not_another_formula():
    """The stock inverse and the per-value forward are the identity proof's script, so both use one declared setting."""
    from benchmarks.cross_binding.reference_identity_worker import R_KM_SCRIPT

    driver = rdriver.read_text(encoding="utf-8").replace("km_one", "km").replace("km_inverse_one", "inverse")
    for expression in ("as.numeric(mdatools::prep.ref2km(matrix(x, 1, 1)))", "if (f == 0) return(1)",
                       "c(.Machine$double.xmin ^ 0.5, 1)", "tol = 1e-16)$root"):
        assert expression in R_KM_SCRIPT and expression in driver


def test_the_profiles_name_one_route_and_one_pin_set_per_family():
    assert {ev.PROFILES[name]["route"] for name in (SNV, MSC)} == {ev.ROUTE}
    assert {ev.PROFILES[name]["route"] for name in (KM, KM_INVERSE)} == {"r-mdatools-sdk"}
    assert ev.pins_for(MSC) is ev.PINS and ev.pins_for(KM) is ev.pins_for(KM_INVERSE) is ev.KM_PINS
    assert ev.KM_PINS.sdk_commit.startswith("7926d8e") and ev.PINS.sdk_commit.startswith("1075574")
    assert set(ev.BY_METHOD) == {spec["method"] for spec in ev.PROFILES.values()}


# --- Adopting the stock R SDK run as the scope's reference ---------------------------------------------------------------

SOURCE_SHA = "9" * 64


def promoted(tmp_path, profile=KM, options=FORWARD_OPTIONS, data=None, protocol=None):
    """(adopted record, control record, source record) of one scope: the sealed R SDK run, promoted, and the NumPy reference."""
    data = data or km_dataset()
    third, control, run = km_reference_archive(profile, options, data, tmp_path, protocol)
    control["run"] = {"method": KM_METHODS[profile], "scenario": "scope", "role": "reference", "mode": "in-n4a",
                      "runtime": {"numpy": "2.4.6", "python": "3.11", "sdk_version": "1.4.15"}}
    third["run"]["mode"] = "in-n4a"
    members = {"run.json": third["run"], "recipe.json": third["recipe"], "result.json": {"outputs": run["outputs"], "metrics": run["metrics"]}}
    minted = ev.adopted_run(members, "scope/r-mdatools-sdk.n4a", SOURCE_SHA)
    adopted = {"wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64, "dataset": data, "recipe": minted["recipe"],
               "result": {"outputs": minted["outputs"], "metrics": minted["metrics"]},
               "run": {"method": KM_METHODS[profile], "scenario": "scope", "mode": "in-n4a", "role": "reference",
                       "runtime": minted["runtime"]}}
    return adopted, control, third, minted


class TestAdoptedReference:
    def test_the_minted_run_is_the_source_under_the_reference_role(self, tmp_path):
        adopted, control, third, minted = promoted(tmp_path)
        assert (minted["id"], minted["role"], minted["mode"]) == (ev.ADOPTED_ROUTE, "reference", "in-n4a")
        assert minted["recipe"] == third["recipe"] and minted["outputs"] == third["result"]["outputs"]
        assert {key: value for key, value in minted["runtime"].items() if key != "derived_from"} == third["run"]["runtime"]
        assert minted["runtime"]["derived_from"] == ev.derivation("scope/r-mdatools-sdk.n4a", SOURCE_SHA)
        assert ev.is_adopted_reference(adopted) and not ev.is_adopted_reference(control)
        assert ev.verify_adopted_reference(adopted, control)["source_archive_sha256"] == SOURCE_SHA

    @pytest.mark.parametrize(("profile", "options", "shape"), KM_CASES)
    def test_every_scope_profile_can_be_promoted(self, tmp_path, profile, options, shape):
        adopted, control, _, _ = promoted(tmp_path, profile, options, km_dataset(**shape))
        ev.verify_adopted_reference(adopted, control)
        row = ev.reference_operand(adopted)
        assert (row["name"], row["symbol"], row["version"], row["language"]) == (
            ("mdatools", "mdatools::prep.ref2km", "0.15.0", "R") if profile == KM
            else ("stats", "stats::uniroot over mdatools::prep.ref2km", "4.3.3", "R"))
        assert row["status"] == "measured" and "referenceDelta" not in row and "referenceCheck" not in row

    def test_the_raw_stock_default_is_never_promoted(self, tmp_path):
        data = km_dataset(scale=100.0, low=0.05)
        third, _, run = km_reference_archive(KM, PERCENT_OPTIONS, data, tmp_path, ev.PROTOCOL_RAW)
        third["run"]["mode"] = "in-n4a"
        members = {"run.json": third["run"], "recipe.json": third["recipe"], "result.json": {"outputs": run["outputs"], "metrics": run["metrics"]}}
        with pytest.raises(ValueError, match="external behaviour variant"):
            ev.adopted_run(members, "scope/x.n4a", SOURCE_SHA)

    def test_only_a_sealed_third_party_run_can_be_promoted(self, tmp_path):
        adopted, _, third, _ = promoted(tmp_path)
        members = {"run.json": {**third["run"], "role": "binding"}, "recipe.json": third["recipe"],
                   "result.json": third["result"]}
        with pytest.raises(ValueError, match="sealed R SDK third-party run"):
            ev.adopted_run(members, "scope/x.n4a", SOURCE_SHA)
        again = {"run.json": adopted["run"], "recipe.json": adopted["recipe"], "result.json": adopted["result"]}
        with pytest.raises(ValueError, match="sealed R SDK third-party run"):
            ev.adopted_run(again, "scope/x.n4a", SOURCE_SHA)

    @pytest.mark.parametrize(("path", "value", "message"), [
        (("run", "runtime", "derived_from", "source_role"), "binding", "derivation record"),
        (("run", "runtime", "derived_from", "operation"), "edit", "derivation record"),
        (("run", "role"), "third_party", "not a promoted stock reference"),
        (("datasetSha256",), "6" * 64, "not the same scope"),
        (("run", "scenario"), "elsewhere", "not the same scope"),
        (("recipe", "protocol"), ev.PROTOCOL_RAW, "raw stock default"),
        (("run", "runtime", "mdatools"), "0.14.0", "runtime record"),
        (("recipe", "methods_params"), {"is_percent": False, "epsilon": 1e-9}, "declared options"),
    ])
    def test_a_forged_promotion_is_refused(self, tmp_path, path, value, message):
        adopted, control, _, _ = promoted(tmp_path)
        with pytest.raises(ValueError, match=message):
            ev.verify_adopted_reference(forged(adopted, *path, value=value), control)

    def test_the_rows_must_share_the_controls_coordinates(self, tmp_path):
        adopted, control, _, _ = promoted(tmp_path)
        control["result"]["outputs"][0]["sample_ids"] = ["other"] * len(control["result"]["outputs"][0]["sample_ids"])
        with pytest.raises(ValueError, match="differ in coordinates"):
            ev.verify_adopted_reference(adopted, control)

    def test_the_comparison_rounds_the_stock_rows_to_the_operand_storage_and_keeps_the_scope_tolerance(self):
        operand = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).astype(np.float64)
        stock = operand + np.array([[3e-8, -2e-8], [1e-8, 0.0]])
        comparison = ev.reference_comparison(operand, stock, atol=5e-7, symbol="mdatools::prep.ref2km")
        assert comparison["status"] == "pass" and comparison["atol"] == 5e-7 and comparison["rtol"] == 0.0
        assert (comparison["left"], comparison["right"]) == ("python-binding", ev.ADOPTED_ROUTE)
        assert comparison["right_rounded_to_binary32"] is True
        assert comparison["max_abs_error"] < comparison["max_abs_error_binary64"] or comparison["max_abs_error"] == 0.0
        assert comparison["signed_error"]["elements"] == 4 and comparison["signed_error"]["elements_beyond_atol"] == 0
        assert ev.reference_comparison(operand, stock + 1e-6, atol=5e-7, symbol="s")["status"] == "fail"
        with pytest.raises(ValueError, match="shape"):
            ev.reference_comparison(operand, stock[:1], atol=5e-7, symbol="s")


def adopted_case(tmp_path, adopted, control, third, binding, comparison_overrides=None):
    """A case of the staged pair with the adopted reference, its control and the sealed third-party run, and Core's records."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import spectral_pair

    method = adopted["run"]["method"]
    rows_a = adopted["result"]["outputs"][0]["values"]
    pair = {"left": "python-binding", "right": "python-reference", "atol": 5e-7, "rtol": 0.0,
            "max_abs_error": 0.0, "status": "pass"}
    stock = ev.reference_comparison(binding["result"]["outputs"][0]["values"], rows_a, atol=5e-7, symbol="mdatools::prep.ref2km")
    promoted_row = ev.scope_comparison(KM, rows_a, control["result"]["outputs"][0], atol=5e-7, label="NumPy",
                                       protocol=third["recipe"]["protocol"]) | {"left": ev.ADOPTED_ROUTE, "right": "python-reference"}
    third_row = {**promoted_row, "left": "r-mdatools-sdk"}
    routes = [("python-reference", "reference"), ("python-binding", "binding"), ("r-mdatools-sdk", "third_party"),
              (ev.ADOPTED_ROUTE, "reference")]
    case = {"id": "scope", "runs": [{"id": route, "mode": "in-n4a", "role": role, "archive": f"scope/{route}.n4a"}
                                    for route, role in routes],
            "comparisons": [pair, third_row, {**stock, **(comparison_overrides or {})}, promoted_row]}
    names = {"python-reference": control, "python-binding": binding, "r-mdatools-sdk": third, ev.ADOPTED_ROUTE: adopted}
    opened = {(tmp_path / method / "scope" / f"{route}.n4a").resolve(): record for route, record in names.items()}
    return lambda: spectral_pair(tmp_path / method, method, case, None, "node", opened)


def binding_of(control, third):
    rows = np.asarray(control["result"]["outputs"][0]["values"], dtype=np.float64)
    output = {**control["result"]["outputs"][0], "values": rows.tolist()}
    return {**control, "run": {**control["run"], "role": "binding", "runtime": {
        "methods_version": "1.6.0", "sdk_version": "1.4.15", "python": "3.11"}},
            "recipe": {"language": "Python", "compute_dtype": "float64", "pipeline": [
                {"operator": "n4m.roles.KubelkaMunk", "id": "transform", "params": FORWARD_OPTIONS},
                {"id": "observer", "operator": "qualification_capture_spectra"}]},
            "result": {"outputs": [output]}}


class TestStagedAdoptedPair:
    def staged(self, tmp_path, overrides=None):
        adopted, control, third, _ = promoted(tmp_path)
        control["run"]["runtime"]["numpy"] = "2.4.6"
        control["recipe"]["pipeline"][0]["operator"] = "Kubelka–Munk equation (NumPy)"
        return adopted_case(tmp_path, adopted, control, third, binding_of(control, third), overrides)

    def test_the_reference_is_the_stock_run_and_the_numpy_run_is_kept_as_the_control(self, tmp_path):
        scenario, item = self.staged(tmp_path)()
        assert (scenario["reference"]["name"], scenario["reference"]["language"]) == ("mdatools", "R")
        assert item["reference"].endswith("/scope/r-mdatools-reference.n4a")
        control, stock = scenario["libraries"][0], scenario["libraries"][1]
        assert (control["name"], control["analyticalControl"], control["referenceCheck"]) == ("NumPy", True, "pass")
        assert stock["name"] == "mdatools" and stock["referenceCheck"] == "pass"
        assert scenario["native"]["referenceCheck"] == "pass" and scenario["status"] == "pass"
        assert item["libraryArchives"][0]["label"] == "NumPy control archive"

    def test_the_stock_rows_must_be_compared_at_the_operand_storage(self, tmp_path):
        with pytest.raises(ValueError, match="binary32 storage"):
            self.staged(tmp_path, {"right_rounded_to_binary32": False})()

    def test_a_recorded_difference_that_disagrees_with_the_archives_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="recorded difference disagrees"):
            self.staged(tmp_path, {"max_abs_error": 1e-7})()
