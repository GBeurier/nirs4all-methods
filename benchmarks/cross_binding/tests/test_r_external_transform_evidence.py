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


def adoption_scopes(*, constant, measured):
    data = dataset()
    if constant:
        data["fit"]["x"][0] = [1.0] * 5
    ddof1 = {"with_mean": True, "with_std": True, "ddof": 1}
    return [{"id": "ddof-1", "params": ddof1, "dataset": data, "measured": measured},
            {"id": "ddof-0", "params": {**ddof1, "ddof": 0}, "dataset": dataset(), "measured": False}]


class TestAdoptionGate:
    def test_constant_rows_in_the_only_ddof1_scope_block_adoption(self):
        codes = [b["code"] for b in ev.snv_adoption_blockers(adoption_scopes(constant=True, measured=False))]
        assert codes == ["constant_rows_in_every_ddof1_scope", "r_sdk_call_not_attested"]

    def test_no_ddof1_scope_blocks_adoption(self):
        scopes = [scope for scope in adoption_scopes(constant=False, measured=True) if scope["id"] == "ddof-0"]
        assert ev.snv_adoption_blockers(scopes, attested=True)[0]["code"] == "no_ddof1_scope"

    def test_a_matched_scope_must_have_been_run_by_the_r_sdk_and_attested(self):
        codes = [b["code"] for b in ev.snv_adoption_blockers(adoption_scopes(constant=False, measured=False))]
        assert codes == ["matched_scope_not_run_by_r_sdk", "r_sdk_call_not_attested"]
        assert ev.snv_adoption_blockers(adoption_scopes(constant=False, measured=True), attested=True) == []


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


def methods_third_party(data, tmp_path):
    """A Methods-wire record of an R SDK run beside the scope's Python reference, as Core would return them."""
    measurement = msc_measurement(data)
    run = ev.third_party_run(measurement, data, MSC, owner_proof={"wire": ev.WIRE}, sdk_tarball_sha256="7" * 64)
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
    third = {"wire": pq.METHODS_WIRE, "datasetSha256": "5" * 64, "recipe": run["recipe"], "result": {
        "outputs": run["outputs"]}, "run": {"method": "preprocessing.scatter.msc", "scenario": "scope",
                                            "role": "third_party", "runtime": run["runtime"]}}
    return third, reference, run


class TestMethodsRun:
    def test_the_run_is_an_r_native_graph_with_the_exact_binary64_rows(self, tmp_path):
        data = dataset()
        third, reference, run = methods_third_party(data, tmp_path)
        output = run["outputs"][0]
        assert run["role"] == "third_party" and run["recipe"]["language"] == "R" and run["recipe"]["graph_kind"] == ev.GRAPH_KIND
        assert output["dtype"] == "float64" and output["raw_f64le_sha256"] == ev.f64_digest(output["values"])
        assert output["sample_ids"] == data["evaluate"]["sample_ids"] and "partition" not in output
        ev.verify_third_party_archive(third, reference)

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
        third, reference, _ = methods_third_party(dataset(), tmp_path)
        with pytest.raises(ValueError, match=message):
            ev.verify_third_party_archive(forged(third, *path, value=value), reference)

    def test_the_graph_must_keep_the_structure_of_the_scopes_graph(self, tmp_path):
        third, reference, _ = methods_third_party(dataset(), tmp_path)
        third["recipe"]["pipeline"][1]["inputs"] = ["somewhere else"]
        with pytest.raises(ValueError, match="structure"):
            ev.verify_third_party_archive(third, reference)

    def test_another_callable_is_not_the_profile(self, tmp_path):
        third, reference, _ = methods_third_party(dataset(), tmp_path)
        third["recipe"]["pipeline"][0]["operator"] = "prospectr::standardNormalVariate"
        with pytest.raises(ValueError, match="profile's callable"):
            ev.verify_third_party_archive(third, reference)


def staged_library(tmp_path, comparison_overrides=None, mutate=None):
    data = dataset()
    third, reference, run = methods_third_party(data, tmp_path)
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
    code = ('cat(all(vapply(c("prospectr", "jsonlite", "digest"), requireNamespace, TRUE, quietly = TRUE)) && '
            'as.character(packageVersion("prospectr")) == "0.2.8")')
    done = subprocess.run([rscript, "--vanilla", "-e", code], capture_output=True, text=True, timeout=60, check=False)
    return done.stdout.strip() == "TRUE"


needs_stock_r = pytest.mark.skipif(not _stock_r_ready(), reason="needs Rscript with prospectr 0.2.8, jsonlite and digest")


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
            assert record["formals"] == spec["formals"] and record["prospectr"] == "0.2.8" and not record["nirs4all_loaded"]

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
