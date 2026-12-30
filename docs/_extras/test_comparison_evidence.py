"""Integrity checks for the exact bytes that back the published numerical claims."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from comparison_site import _stage_arrays


def test_diagnostic_parity_preserves_signed_infinities_and_accepts_either_comparator():
    import numpy as np

    from benchmarks.cross_binding.run_matched_diagnostic_hosts import compare, outcome

    reference = np.array([3.0, np.inf, np.nan])
    same = compare(reference.copy(), reference, rtol=1e-8, atol=0.0)
    opposite_infinity = compare(np.array([3.0, -np.inf, np.nan]), reference, rtol=1e-8, atol=0.0)
    assert same["pass"] and same["bitwise_identical"] and same["max_abs"] == 0
    assert not opposite_infinity["pass"] and opposite_infinity["max_abs"] == np.inf
    binding = {"status": "ok", "vs_native": opposite_infinity, "vs_reference": same}
    assert outcome(binding, {"status": "ok"}, False) == "pass"
    assert outcome(dict(binding, exact_row_match=False), {"status": "ok"}, False) == "fail"


def test_snv_uses_one_measured_numpy_reference_in_both_execution_modes():
    from comparison_reference import attach_canonical_reference

    reference = {"name": "NumPy", "version": "2.5.5", "language": "Python", "status": "measured"}
    direct = {"reference": dict(reference, symbol="numpy.mean + numpy.std", analyticalControl=True),
              "native": {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"},
              "variants": [], "libraries": []}
    sdk = {"reference": dict(reference, symbol="numpy.mean+numpy.std"), "variants": [], "libraries": []}
    method = {"id": "preprocessing.scatter.snv", "validation": {"category": "reproducible_reference"},
              "scenarios": [direct], "pipelineScenarios": [sdk]}
    attach_canonical_reference(method)
    assert method["canonicalReference"]["kind"] == "external"
    assert method["canonicalReference"]["measurement"]["symbol"] == "numpy.mean + numpy.std"
    assert direct["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"
    assert direct["reference"]["composition"] == sdk["reference"]["composition"]


def test_sparse_pls_da_registry_control_cannot_be_chosen_as_external_reference():
    from comparison_reference import attach_canonical_reference

    reference = {"name": "numpy", "language": "Python", "version": "1.26.4", "status": "measured",
                 "symbol": "NumPy Chun–Keles sparse SIMPLS and class argmax"}
    method = {"id": "models.sparse.sparse_pls_da", "validation": {"category": "reproducible_reference"},
              "scenarios": [{"reference": reference, "variants": []}]}
    attach_canonical_reference(method)
    assert reference["analyticalControl"] is True
    assert method["canonicalReference"]["kind"] == "native"


def test_current_matrix_resolves_a_stale_pending_status_and_preserves_a_reviewed_limit(monkeypatch):
    import comparison_inventory as inventory

    cells = {route: {"state": "pass"} for route, _, _ in inventory.BINDING_VALIDATION_ROUTES}
    for route in ("sdk_python", "sdk_r", "sdk_wasm", "sdk_octave", "sdk_rust", "rust_linked", "rust_dynamic"):
        cells[route] = {"state": "pass", "detail": "Recorded comparison passed."}
    monkeypatch.setattr(inventory, "_matrix_cells",
                        lambda method, _: {**cells, "native_c_abi": {"state": "fail" if method["id"] == "limit" else "pass"}})
    methods = [{"id": key, "validation": {"status": "pending"}, "scenarios": []}
               for key in ("qualified", "limit", "missing")]
    receipt_rows = [method["validation"] for method in methods]
    methods[1]["scenarios"] = [{"status": "fail", "reviewedLimit": "Documented numerical difference."}]
    matrix = {"errors": [], "methods": {m["id"]: {"complete": m["id"] != "missing"} for m in methods}}
    inventory.apply_audited_validation({"methods": methods}, matrix, {})
    assert [m["validation"]["status"] for m in methods] == ["validated", "partial", "pending"]
    assert methods[1]["validation"]["reason"] == "Documented numerical difference."
    assert methods[0]["bindingValidation"]["n4a"]["js_wasm"]["state"] == "pass"
    assert "bindingValidation" not in methods[2]
    assert receipt_rows == [{"status": "pending"}] * 3


@pytest.mark.parametrize("state, status", [("pending", "pending"), ("fail", "failed")])
def test_current_matrix_cannot_keep_a_stale_pass_with_an_open_native_binding(monkeypatch, state, status):
    import comparison_inventory as inventory

    cells = {route: {"state": "pass"} for route, _, _ in inventory.BINDING_VALIDATION_ROUTES}
    cells["native_c_abi"] = {"state": "pass"}
    cells["js_wasm"] = {"state": state}
    monkeypatch.setattr(inventory, "_matrix_cells", lambda *_: cells)
    recorded = {"status": "validated", "reason": "The catalog report passed."}
    method = {"id": "example", "validation": recorded, "scenarios": []}
    matrix = {"errors": [], "methods": {"example": {"complete": True}}}

    inventory.apply_audited_validation({"methods": [method]}, matrix, {})

    assert method["validation"]["status"] == status
    assert recorded["status"] == "validated"


def test_diagnostic_api_limit_replaces_missing_binding_row_but_keeps_passed_hosts():
    from comparison_bindings import add_missing_bindings
    from comparison_standalone import add_matched_diagnostics, diagnostic_protocols

    method = {"id": "example", "scenarios": []}
    check = {"max_abs": 0.0, "atol": 0.0, "rtol": 0.0, "pass": True}
    case = {"id": "scenario", "method": "example", "build": "portable", "expected_refusal": False,
            "native": {"symbol": "fit"}, "description": "Fit", "inputs": {}}
    cells = [{"scenario_id": case["id"], "route": "r", "status": "ok", "outcome": "pass", "vs_native": check},
             {"scenario_id": case["id"], "route": "python", "status": "ok", "outcome": "api_limit",
              "api_limit": "The diagnostic cannot represent infinity.",
              "vs_native": {**check, "max_abs": float("inf"), "pass": False}}]
    receipt = {"scenarios": [case], "cells": cells, "candidate": {"version": "1.6.0"},
               "driver_source": {"revision": "test", "dirty": False}, "builds": {"portable": {"sha256": "sha"}}}
    add_matched_diagnostics({"methods": [method], "scenarioCount": 0}, receipt)
    add_missing_bindings(method, ["python", "r", "octave"])

    scenario, missing = method["scenarios"]
    passed, limited = scenario["variants"]
    assert passed["nativeCheck"] == "pass"
    assert limited["nativeCheck"] == "informational" and "nativeDelta" not in limited
    assert limited["note"] == cells[1]["api_limit"]
    assert scenario["native"]["note"] == "portable build · SHA-256 sha"
    assert [row["bindingRoute"] for row in missing["variants"]] == ["octave"]
    (protocol,) = diagnostic_protocols(receipt)["cells"]
    assert protocol["route_limits"] == [f"Methods Python: {limited['note']}"]


@pytest.mark.parametrize("schema", [None, "nirs4all-methods.witness-binding-replay.v1"])
def test_referenced_array_digest_and_path(tmp_path: Path, schema):
    run, site = tmp_path / "run", tmp_path / "site"
    (run / "arrays").mkdir(parents=True)
    site.mkdir()
    raw = b"frozen input"
    sha = hashlib.sha256(raw).hexdigest()
    item = {"sha256": sha, "shape": [1], "path": f"arrays/{sha}.npy"}
    evidence = {"schema": schema, "cells": []}
    if schema:
        evidence["scenarios"] = [{"native": {"output": item}}]
    else:
        evidence["cells"] = [{"scenario": {"inputs": {"train": item}}, "operands": {}}]
    src = run / item["path"]
    src.write_bytes(raw)
    _stage_arrays(evidence, run, site)
    assert (site / item["path"]).read_bytes() == raw
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        _stage_arrays(evidence, run, site)
    item["path"] = "../sample"
    with pytest.raises(ValueError, match="Invalid content-addressed"):
        _stage_arrays(evidence, run, site)


def test_sibling_receipts_must_match_revision(tmp_path: Path):
    import json

    from comparison_site import load_qualification

    base = {"release_sha": "a" * 40, "source_dirty": False}
    predict = tmp_path / "predict-evidence-v1.json"
    predict.write_text(json.dumps(base))
    (tmp_path / "family-evidence-v1.json").write_text(json.dumps(dict(base, release_sha="b" * 40)))
    with pytest.raises(ValueError, match="different source provenance"):
        load_qualification(predict)


def test_pipeline_controls_are_identified_by_execution_provenance(tmp_path: Path):
    import json
    from zipfile import ZipFile

    from comparison_pipeline import _annotate_pipeline_references

    scenarios, cases = [], []
    for label, runtime in (
        ("direct", {"sdk": "Independent scientific reference"}),
        ("sdk", {"sdk": "nirs4all"}),
        ("analytic", {"evidence_basis": "analytical-witness"}),
        ("owner", {"sdk": "nirs4all", "evidence_basis": "standalone-owner-conformance"}),
    ):
        path = f"{label}.n4a"
        with ZipFile(tmp_path / path, "w") as archive:
            archive.writestr("run.json", json.dumps({"runtime": runtime}))
            archive.writestr("recipe.json", json.dumps({"language": "Python"}))
        cases.append({"id": label, "kind": "prediction", "language": "JavaScript", "reference": path})
        scenarios.append({"id": label, "reference": {"name": "R library", "language": "R"}})
    _annotate_pipeline_references(tmp_path, {"example": {"cases": cases, "scenarios": scenarios}})
    assert scenarios[0]["reference"]["standaloneControl"] and cases[0]["standaloneControl"]
    assert "standaloneControl" not in scenarios[1]["reference"]
    assert "standaloneControl" not in cases[1]
    assert scenarios[1]["reference"]["executionHost"] == "Python"
    assert all(scenario["reference"]["standaloneControl"] for scenario in scenarios[2:])


def test_catalog_uses_the_same_implementation_and_version_in_both_modes():
    from comparison_reference import attach_canonical_reference

    sklearn = {"name": "scikit-learn", "language": "Python", "version": "1.4.2",
               "symbol": "sklearn.cross_decomposition.PLSRegression(scale=False)", "status": "measured"}
    direct = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    binding = {"name": "n4m (Python SDK)", "language": "Python", "referenceCheck": "pass"}
    scenario = {"libraries": [], "variants": []}
    cli = dict(scenario, reference=sklearn, native=direct)
    same = dict(scenario, reference=dict(sklearn, symbol="PLSRegression"), native=binding)
    new_version = dict(scenario, reference=dict(sklearn, version="1.9.1"), native=binding)
    other_reference = {"name": "pls", "language": "R", "version": "2.8.5", "symbol": "pls::plsr"}
    other = dict(scenario, reference=other_reference, native=binding)
    method = {"id": "models.pls.pls_regression", "scenarios": [cli],
              "pipelineScenarios": [other, new_version, same]}

    attach_canonical_reference(method)

    assert method["canonicalReference"]["measurement"]["symbol"] == sklearn["symbol"]
    assert method["canonicalReference"]["measurement"]["version"] == "1.4.2"
    assert cli["canonicalReferenceOperand"] == same["canonicalReferenceOperand"] == "reference"
    assert all("canonicalReferenceOperand" not in row for row in (other, new_version))
    assert other["reference"]["name"] == "pls"
    assert new_version["reference"]["referenceOtherVersion"]
    assert "referenceOtherVersion" not in other["reference"]


def test_catalog_prefers_the_measured_version_shared_by_both_modes():
    from comparison_reference import attach_canonical_reference

    row = {"name": "PyWavelets", "symbol": "pywt.dwt", "language": "Python", "version": "1.10.0"}
    native = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    direct = {"libraries": [], "variants": [], "native": native,
              "reference": {**row, "name": "pywt", "version": "PyWavelets 1.10.0; numpy 2.5.5"}}
    extra = {**direct, "reference": {**row, "version": "1.9.0"}}
    sdk = {**direct, "reference": row}
    method = {"id": "preprocessing.wavelets.wavelet", "scenarios": [extra, extra.copy(), direct],
              "pipelineScenarios": [sdk]}

    attach_canonical_reference(method)

    assert direct["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"
    assert extra["reference"]["referenceOtherVersion"]
    assert "canonicalReferenceOperand" not in extra


def test_wavelet_reference_requires_the_attested_threshold_sequence():
    from comparison_direct import wavelet_reference_identity

    method = "preprocessing.wavelets.wavelet_denoise"
    versions = {"PyWavelets": "1.10.0", "numpy": "2.5.5"}
    direct = wavelet_reference_identity(method, "pywt.wavedec/threshold/waverec", versions)
    operator = "pywt.wavedec+pywt.threshold+pywt.waverec"
    calls = {"pywt.wavedec": 1, "pywt.threshold": 2, "pywt.waverec": 1}
    assert wavelet_reference_identity(method, operator, versions, attested_calls=calls) == direct
    assert wavelet_reference_identity(method, operator, versions, attested_calls={"pywt.wavedec": 1}) == {}
    assert direct["composition"]["components"][1]["callable"] == "numpy.median"


def test_family_receipts_keep_the_shared_reference_identity():
    from comparison_direct import (
        augmentation_reference_identity,
        wavelet_reference_identity,
    )
    from comparison_families import add_family_evidence

    cases = (
        ("preprocessing.wavelets.wavelet_denoise", "pywt.wavedec/threshold/waverec",
         {"PyWavelets": "1.10.0", "numpy": "2.5.5"}, wavelet_reference_identity, "pywt.wavedec+pywt.threshold+pywt.waverec"),
        ("augmentation.mixup.local_mixup", "NumPy PCG64 beta and permutation; SciPy squared Euclidean neighbors",
         {"numpy": "2.5.5", "scipy": "1.18.1"}, augmentation_reference_identity, "scipy_reference.PCG64Mixup"),
    )
    for method, direct, versions, identity, sdk in cases:
        view = {"methods": [{"id": method, "scenarios": []}], "scenarioCount": 0}
        cell = {"method": method, "source_kind": "independent_reference", "status": "pass",
                "scenario": {"id": "case", "seed": 7, "inputs": {"X": {"shape": [2, 2]}}},
                "canonical_reference": "ref", "operands": {"ref": {"symbol": direct, "versions": versions,
                                                                      "status": "measured"}}, "comparisons": []}
        add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
        observed = view["methods"][0]["scenarios"][0]["reference"]
        expected = identity(method, sdk, versions)
        assert expected
        assert {key: observed[key] for key in expected} == expected


def test_spectral_quality_sdk_reference_matches_direct_numpy_only_for_the_recorded_filter():
    from comparison_reference import (
        attach_canonical_reference,
        expose_spectral_quality_reference,
    )

    params = {"max_nan_ratio": 0.25, "max_zero_ratio": 0.5, "min_variance": 0.02, "min_value": -1, "max_value": 3}
    step = {"method": "filters.spectral_quality", "kind": "exclude", "operand": "reference",
            "operator": "NumPy nanvar/nanmin/nanmax", "params": params}
    observer = {"operator": "qualification_capture_retained_samples"}
    recipe = {"language": "python", "profile": "python-sdk-calibration-exclusion-v1", "pipeline": [step, observer]}
    runtime = {"sdk": "nirs4all", "engine_receipt": {"operation": "run"}, "numpy": "2.5.5"}
    sdk_row = {"name": step["operator"], "symbol": step["operator"], "language": "Python", "version": "2.5.5"}
    other = dict(sdk_row)
    expose_spectral_quality_reference(other, {**recipe, "pipeline": [{**step, "operand": "binding"}, observer]}, runtime)
    assert other == sdk_row
    expose_spectral_quality_reference(sdk_row, recipe, runtime)
    direct_row = {"name": "NumPy nanvar, nanmin, nanmax and boolean reductions",
                  "symbol": "NumPy nanvar, nanmin, nanmax and boolean reductions",
                  "language": "Python", "version": "numpy 2.5.5"}
    native = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    cli = {"libraries": [], "variants": [], "reference": direct_row, "native": native}
    sdk = {"libraries": [], "variants": [], "reference": sdk_row,
           "native": {"name": "n4m", "language": "Python", "referenceCheck": "pass"}}
    method = {"id": "filters.spectral_quality", "scenarios": [cli], "pipelineScenarios": [sdk]}
    attach_canonical_reference(method)
    assert cli["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"


def test_external_parameter_reference_uses_the_captured_protocol_and_sklearn_version():
    from comparison_reference import expose_domain_reference

    method = "preprocessing.orthogonalization.epo"
    controller = "qualification_external_parameter"
    operator = "sklearn.linear_model (external-parameter regression)"
    step = {"method": method, "controller": controller, "operator": operator, "params": {"scale": False}}
    observer = {"operator": "qualification_capture_spectra"}
    runtime = {"sdk": "nirs4all", "route": {"operation": "run"}, "scikit_learn": "1.9.1"}
    recipe = {"language": "Python", "pipeline": [step, observer]}
    row = {"name": operator}
    wrong = {**recipe, "pipeline": [{**step, "params": {"scale": 0}}, observer]}
    expose_domain_reference(row, method, wrong, runtime)
    assert row == {"name": operator}
    expose_domain_reference(row, method, recipe, runtime)
    assert row == {"name": "scikit-learn", "language": "Python", "version": "1.9.1",
                   "symbol": "sklearn.linear_model.LinearRegression"}


def test_crop_reference_keeps_open_ended_slices_out_of_the_old_profile():
    import numpy as np
    from comparison_reference import expose_crop_reference

    from benchmarks.cross_binding.spectral_live_evidence import (
        POSITIONAL_CROP_REFERENCE,
        positional_crop,
    )

    runtime = {"sdk": "nirs4all", "route": {"operation": "run"}, "numpy": "2.5.5"}
    step = {"operator": "numpy slicing (NumPy)", "params": {"start": 1, "end": -1}}
    observer = {"operator": "qualification_capture_spectra", "params": {"output": "positional_features"}}
    recipe = {"language": "Python", "compute_dtype": "float64", "pipeline": [step, observer]}
    row = {"name": step["operator"]}
    expose_crop_reference(row, recipe, runtime)
    assert row == {"name": "numpy slicing (NumPy)"}
    step["operator"] = POSITIONAL_CROP_REFERENCE
    expose_crop_reference(row, recipe, runtime)
    assert row["symbol"] == POSITIONAL_CROP_REFERENCE and row["version"] == "2.5.5"
    np.testing.assert_array_equal(positional_crop(np.array([[1, 2, 3]]), 1, -1), [[2, 3]])


_CHAIN_SCOPE = "PLS-logistic on the two evaluated multiclass hold-out scopes; not a universal R/scikit-learn equivalence"


def _chain_row(**changes):
    """A reference row that declares its chain of stock packages (parent evidence tools emit this shape)."""
    row = {
        "name": "R pls and mgcv", "language": "R", "version": "pls 2.8-5 / mgcv 1.9-3", "status": "measured",
        "symbol": "pls::simpls.fit(X, one_hot) + mgcv::gam(multinom, sp=1e-4) composition of the score equations",
        "composition": {"scope": _CHAIN_SCOPE, "components": [
            {"language": "R", "package": "pls", "version": "2.8-5", "callable": "pls::simpls.fit"},
            {"language": "R", "package": "mgcv", "version": "1.9-3", "callable": "mgcv::gam"}]},
    }
    row.update(changes)
    return row


def _chain_method(cli_reference, n4a_reference, category=None):
    direct = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    binding = {"name": "n4m (Python SDK)", "language": "Python", "referenceCheck": "pass"}
    cli = {"libraries": [], "variants": [], "reference": cli_reference, "native": direct}
    n4a = {"libraries": [], "variants": [], "reference": n4a_reference, "native": binding}
    method = {"id": "models.classification.pls_logistic", "scenarios": [cli], "pipelineScenarios": [n4a]}
    if category:
        method["validation"] = {"category": category}
    return method, cli, n4a


def test_declared_composition_is_the_canonical_reference_in_both_modes():
    from comparison_reference import attach_canonical_reference

    cli_row = _chain_row()
    n4a_row = _chain_row(displaySymbol="pls::simpls.fit then mgcv::gam")
    method, cli, n4a = _chain_method(cli_row, n4a_row)

    attach_canonical_reference(method)

    canonical = method["canonicalReference"]
    assert canonical["kind"] == "external"
    measurement = canonical["measurement"]
    assert measurement["name"] == "R pls and mgcv" and measurement["language"] == "R"
    assert measurement["version"] == "pls 2.8-5 / mgcv 1.9-3"
    assert measurement["composition"] == cli_row["composition"] and measurement["composition"] is not cli_row["composition"]
    assert measurement["symbol"] == "pls::simpls.fit then mgcv::gam"
    assert _CHAIN_SCOPE in measurement["note"] and "pls 2.8-5 → mgcv 1.9-3" in measurement["note"]
    assert "Selection policy" not in measurement["note"]
    assert cli["canonicalReferenceOperand"] == n4a["canonicalReferenceOperand"] == "reference"
    assert cli_row["canonicalImplementation"] and n4a_row["canonicalImplementation"]
    assert "analyticalControl" not in cli_row and "analyticalControl" not in n4a_row
    # A second pass over the published rows is stable.
    attach_canonical_reference(method)
    assert method["canonicalReference"] == canonical and cli["canonicalReferenceOperand"] == "reference"


def test_chain_symbol_without_a_declared_composition_stays_analytical():
    from comparison_reference import attach_canonical_reference

    undeclared = _chain_row()
    del undeclared["composition"]
    method, cli, n4a = _chain_method(undeclared, dict(undeclared), category="reproducible_reference")

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "native"
    assert undeclared["analyticalControl"] and n4a["reference"]["analyticalControl"]
    assert "canonicalImplementation" not in undeclared and "canonicalImplementation" not in n4a["reference"]
    assert cli["canonicalReferenceOperand"] == "native" and "canonicalReferenceOperand" not in n4a


def test_continuum_predictions_use_cpp_with_the_internal_control_and_stock_alternative():
    from comparison_reference import attach_canonical_reference

    def control(name, symbol, language):
        return {"name": name, "symbol": symbol, "language": language, "version": "1.0", "status": "measured"}

    native = {**control("n4m", "models.regularized.continuum_regression", "C++"),
              "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    numpy = control("NumPy", "Stone and Brooks continuum regression (NumPy SVD)", "Python")
    jico = control("JICO", "JICO::continuum", "R")
    cli, sdk = ({"reference": reference, "native": native.copy(), "libraries": [], "variants": []}
                for reference in (numpy, jico))
    method = {"id": native["symbol"], "validation": {"category": "reproducible_reference"},
              "scenarios": [cli], "pipelineScenarios": [sdk]}

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "native"
    assert method["validation"]["category"] == "original"
    assert cli["canonicalReferenceOperand"] == "native"
    assert numpy["analyticalControl"]
    assert jico["canonicalEligible"] is False


def test_verified_stock_reference_is_preferred_over_repeated_adapted_comparisons():
    from comparison_reference import attach_canonical_reference

    stock = {"name": "lwpls", "symbol": "lwpls::lwpls_fit", "version": "0.3.0", "language": "R",
             "status": "measured", "verifiedStockReference": True}
    adapted = {"name": "scikit-learn", "symbol": "PLSRegression", "version": "1.9.1", "language": "Python",
               "status": "measured"}
    method, cli, n4a = _chain_method(stock, dict(stock))
    method["id"] = "models.local.lw_pls"
    method["scenarios"].extend([{**cli, "reference": dict(adapted)} for _ in range(3)])

    attach_canonical_reference(method)

    assert method["canonicalReference"]["measurement"]["symbol"] == "lwpls::lwpls_fit"
    assert cli["canonicalReferenceOperand"] == n4a["canonicalReferenceOperand"] == "reference"


def test_native_lwpls_control_uses_the_package_that_fitted_pls():
    from comparison_direct import _measurement

    reference = _measurement("reference", {
        "implementation": "query-local weighted sklearn PLSRegression", "status": "measured",
        "versions": {"numpy": "1.26.4", "scipy": "1.11.4", "scikit-learn": "1.4.2", "python": "3.11.14"},
    }, {}, {})
    assert (reference["name"], reference["version"]) == ("scikit-learn", "1.4.2")


@pytest.mark.parametrize(("name", "output"), [("lda", "decision_scores"), ("qda", "prediction_probabilities")])
def test_discriminant_reference_carries_the_two_measured_r_package_versions(name, output):
    from benchmarks.cross_binding.matched_classification_evidence import (
        expose_discriminant_reference,
    )

    method = f"models.classification.pls_{name}"
    recipe = {"profile": "python-sdk-classification-v1", "language": "python", "pipeline": [
        {"method": method, "operator": f"pls::simpls.fit + MASS::{name}", "operand": "reference", "observation": output},
    ]}
    row = {"analyticalControl": True}
    expose_discriminant_reference(row, method, recipe, {"reference_versions": {"R": "4.3.3", "pls": "2.8-5"}})
    assert row == {"analyticalControl": True}
    expose_discriminant_reference(row, method, recipe, {
        "reference_versions": {"R": "4.3.3", "pls": "2.8-5", "MASS": "7.3-60.0.1"},
    })
    assert row["language"] == "R" and "analyticalControl" not in row
    assert row["composition"]["components"][-1] == {
        "language": "R", "package": "MASS", "version": "7.3-60.0.1", "callable": f"MASS::{name}(method='moment')",
    }


@pytest.mark.parametrize(("name", "implementation", "versions", "label"), [
    ("lda", "pls::simpls.fit + MASS::lda", {"pls": "2.8-5", "MASS": "7.3-60.0.1", "R": "4.3.3"}, "R pls and MASS"),
    ("qda", "pls::simpls.fit + MASS::qda", {"pls": "2.8-5", "MASS": "7.3-60.0.1", "R": "4.3.3"}, "R pls and MASS"),
    ("logistic", "SIMPLS + scipy.optimize.root", {"numpy": "1.26.4", "scipy": "1.11.4"}, "SciPy"),
])
def test_direct_classifier_projection_names_the_measured_reference(name, implementation, versions, label):
    from comparison_direct import add_direct_evidence

    identifier = f"models.classification.pls_{name}"
    method = {"id": identifier, "scenarios": []}
    view = {"methods": [method], "scenarioCount": 0}
    cell = {"method": identifier, "scenario": {"id": "test"}, "canonical_reference": "reference",
            "status": "pass", "comparisons": [], "operands": {
                "native_c_abi": {"status": "measured", "language": "C++"},
                "reference": {"implementation": implementation, "status": "measured", "versions": versions},
            }}
    add_direct_evidence(view, "registry-heldout-evidence-v1.json", {}, [cell])
    reference = method["scenarios"][0]["reference"]
    assert reference["name"] == label
    if "R" in versions:
        assert [component["package"] for component in reference["composition"]["components"]] == ["pls", "MASS"]
    else:
        assert reference["version"] == versions["scipy"]


def test_pls_cox_heldout_and_sdk_use_one_versioned_reference():
    from comparison_direct import add_direct_evidence
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding.diagnostic_host_evidence import (
        diagnostic_reference_measurement,
    )

    identifier = "models.heads.pls_cox"
    call = "R survival::coxph Breslow on orthogonal PLS scores"
    versions = {"R": "4.3.3", "pls": "2.8-5", "survival": "3.8-3", "quadprog": "1.5-8"}
    sdk_ref = diagnostic_reference_measurement({
        "recipe": {"pipeline": [{"implementation": call}]},
        "run": {"method": identifier, "runtime": {"sdk_version": "1.4.15", "reference_language": "R",
                                                  "reference_versions": versions}},
    })
    sdk = {"reference": sdk_ref, "variants": [], "libraries": []}
    method = {"id": identifier, "scenarios": [], "pipelineScenarios": [sdk],
              "validation": {"category": "reproducible_reference"}}
    cell = {"method": identifier, "scenario": {"id": "test"}, "canonical_reference": "reference",
            "status": "pass", "comparisons": [], "operands": {
                "native_c_abi": {"status": "measured", "language": "C++"},
                "reference": {"implementation": call, "status": "measured", "versions": versions},
            }}
    add_direct_evidence({"methods": [method], "scenarioCount": 0}, "registry-heldout-evidence-v1.json", {}, [cell])
    attach_canonical_reference(method)
    direct, = method["scenarios"]
    assert direct["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"
    assert direct["reference"]["composition"] == sdk_ref["composition"]
    assert method["canonicalReference"]["measurement"]["version"] == "survival 3.8-3, pls 2.8-5"


@pytest.mark.parametrize("change", [
    {"components": [{"language": "R", "package": "pls", "version": "2.8-5", "callable": "pls::simpls.fit"}]},
    {"components": [{"language": "R", "package": "pls", "version": "2.8-5", "callable": "pls::simpls.fit"},
                    {"language": "R", "package": "mgcv", "version": "", "callable": "mgcv::gam"}]},
    {"components": [{"language": "R", "package": "pls", "version": "2.8-5", "callable": "pls::simpls.fit"},
                    {"language": "Python", "package": "n4m", "version": "1.6.0", "callable": "n4m.roles.PLSLogistic"}]},
    {"components": [{"language": "R", "package": "pls", "version": "2.8-5", "callable": "pls::simpls.fit"},
                    {"language": "R", "package": "mgcv", "version": "1.9-3", "callable": "pls4all::fit"}]},
    {"scope": "  "},
    {"scope": None},
    {"components": "pls, mgcv"},
])
def test_incomplete_or_owner_compositions_are_never_named_implementations(change):
    from comparison_reference import _named_implementation, attach_canonical_reference

    row = _chain_row()
    row["composition"] = {**row["composition"], **change}
    assert not _named_implementation(row)
    for malformed in (row, _chain_row(composition="pls and mgcv"), _chain_row(composition=None)):
        assert not _named_implementation(malformed)
    method, cli, _ = _chain_method(row, dict(row), category="reproducible_reference")

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "native"
    assert row["analyticalControl"] and "canonicalImplementation" not in row
    assert cli["canonicalReferenceOperand"] == "native"


def test_declared_composition_matches_only_the_same_chain_and_versions():
    from comparison_reference import attach_canonical_reference

    newer = _chain_row(version="pls 2.8-5 / mgcv 1.9-4")
    newer["composition"] = {**newer["composition"], "components": [
        newer["composition"]["components"][0], {**newer["composition"]["components"][1], "version": "1.9-4"}]}
    other_callable = _chain_row()
    other_callable["composition"] = {**other_callable["composition"], "components": [
        other_callable["composition"]["components"][0],
        {**other_callable["composition"]["components"][1], "callable": "mgcv::bam"}]}
    plain = {"name": "R pls and mgcv", "language": "R", "version": "pls 2.8-5 / mgcv 1.9-3", "status": "measured",
             "symbol": "pls::simpls.fit"}
    method, cli, n4a = _chain_method(_chain_row(), _chain_row())
    scenarios = [dict(n4a, reference=row) for row in (newer, other_callable, plain)]
    method["pipelineScenarios"].extend(scenarios)

    attach_canonical_reference(method)

    assert method["canonicalReference"]["measurement"]["version"] == "pls 2.8-5 / mgcv 1.9-3"
    assert cli["canonicalReferenceOperand"] == n4a["canonicalReferenceOperand"] == "reference"
    assert "canonicalImplementation" not in newer and newer["referenceOtherVersion"]
    assert "canonicalImplementation" not in other_callable and "referenceOtherVersion" not in other_callable
    assert "canonicalImplementation" not in plain and "referenceOtherVersion" not in plain
    assert all("canonicalReferenceOperand" not in scenario for scenario in scenarios)


def test_missing_cpp_run_keeps_the_identified_external_reference():
    from comparison_reference import attach_canonical_reference

    external = {"name": "multiblock", "language": "R", "version": "0.8.10", "symbol": "multiblock::mbpls"}
    scenario = {"reference": external, "libraries": [], "variants": []}
    control = {**scenario, "reference": {**external, "standaloneControl": True}}
    method = {"id": "test", "scenarios": [scenario], "pipelineScenarios": [control]}

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "external"
    assert method["canonicalReference"]["measurement"]["symbol"] == "multiblock::mbpls"
    assert scenario["canonicalReferenceOperand"] == "reference"
    assert "canonicalReferenceOperand" not in control


def test_reference_present_as_library_does_not_change_the_recorded_comparator():
    from comparison_reference import attach_canonical_reference

    r = {"name": "multiblock", "language": "R", "version": "0.8.10", "symbol": "multiblock::mbpls"}
    cli = {"reference": r, "libraries": [], "variants": []}
    pipeline_r = {**r, "referenceDelta": {"metric": "Relative RMSE", "value": 0.1}}
    pipeline = {"reference": {"name": "NumPy", "language": "Python", "version": "1.26.4",
                              "symbol": "EqualBlockMBPLS", "analyticalControl": True},
                "libraries": [pipeline_r], "variants": []}
    method = {"id": "test", "scenarios": [cli], "pipelineScenarios": [pipeline]}

    attach_canonical_reference(method)

    assert cli["canonicalReferenceOperand"] == "reference"
    assert pipeline_r["canonicalImplementation"] is True
    assert "canonicalReferenceOperand" not in pipeline
    assert pipeline_r["referenceDelta"]["value"] == 0.1


def test_r_selection_reference_keeps_its_identity_in_the_python_sdk(tmp_path):
    import json
    from zipfile import ZipFile

    from comparison_pipeline import _annotate_pipeline_references
    from comparison_reference import attach_canonical_reference

    symbol = "_BackwardPlsReference"
    records = {
        "cli": {"name": "pls", "language": "R", "version": "2.8-5", "symbol": symbol},
        "python": {"name": "R pls", "language": "Python", "version": "2.8-5", "symbol": symbol},
        "r": {"name": "pls", "language": "R", "version": "2.8.5", "symbol": symbol},
    }
    scenarios = {key: {"id": key, "reference": row, "variants": []} for key, row in records.items()}
    from benchmarks.cross_binding.tests.test_hosted_reference import (
        recipe as hosted_recipe,
    )
    from benchmarks.cross_binding.tests.test_hosted_reference import (
        runtime as hosted_runtime,
    )

    recipes = {
        # The Python-hosted archive proves R and pls through its receipt: audited adapter, legacy engine, versions.
        "python": hosted_recipe(symbol, "reference", "selection.bipls", "bipls_select"),
        "r": {"language": "R", "pipeline": [{"steps": [
            {"call": symbol, "library": "pls", "r_source": "fit <- pls::simpls.fit(x, y, 2)"},
        ]}]},
    }
    cases = [{"id": key, "kind": "selection", "reference": f"{key}.n4a"} for key in recipes]
    for key, recipe in recipes.items():
        with ZipFile(tmp_path / f"{key}.n4a", "w") as archive:
            archive.writestr("run.json", json.dumps({
                "runtime": hosted_runtime({"R": "4.3.3", "pls": "2.8-5"}) if key == "python" else {},
            }))
            archive.writestr("recipe.json", json.dumps(recipe))
    pipeline = [scenarios[key] for key in recipes]
    _annotate_pipeline_references(tmp_path, {"selection.bipls": {"cases": cases, "scenarios": pipeline}})
    method = {"id": "selection.bipls", "scenarios": [scenarios["cli"]], "pipelineScenarios": pipeline}
    attach_canonical_reference(method)

    reference = method["canonicalReference"]["measurement"]
    assert (reference["language"], reference["symbol"]) == ("R", "pls::simpls.fit")
    assert records["python"]["executionHost"] == "python"
    assert all(row["canonicalReferenceOperand"] == "reference" for row in scenarios.values())


def test_selector_profile_label_alone_does_not_relabel_the_hosted_reference_as_r(tmp_path):
    import json
    from zipfile import ZipFile

    import pytest
    from comparison_pipeline import _annotate_pipeline_references

    from benchmarks.cross_binding.hosted_reference import HostedReferenceError
    from benchmarks.cross_binding.tests.test_hosted_reference import (
        recipe as hosted_recipe,
    )
    from benchmarks.cross_binding.tests.test_hosted_reference import (
        runtime as hosted_runtime,
    )

    symbol = "_BackwardPlsReference"
    # The old rule relabelled any archive that carried the profile string and an R and pls version pair.
    runtimes = {
        "label": {"reference_versions": {"R": "4.3.3", "pls": "2.8-5"}},
        "dirty": hosted_runtime({"R": "4.3.3", "pls": "2.8-5"}, sdk_source_dirty=True),
        "other adapter": hosted_runtime({"R": "4.3.3", "pls": "2.8-5"}),
    }
    for label, runtime in runtimes.items():
        operator = "_Unaudited" if label == "other adapter" else symbol
        recipe = hosted_recipe(operator, "reference", "selection.bipls", "bipls_select")
        with ZipFile(tmp_path / f"{label}.n4a", "w") as archive:
            archive.writestr("run.json", json.dumps({"runtime": runtime}))
            archive.writestr("recipe.json", json.dumps(recipe))
        cases = [{"id": label, "kind": "selection", "reference": f"{label}.n4a"}]
        row = {"name": "R pls", "language": "Python", "version": "2.8-5", "symbol": operator}
        scenario = {"id": label, "reference": row, "variants": []}
        _annotate_pipeline_references(tmp_path, {"selection.bipls": {"cases": cases, "scenarios": [scenario]}})
        assert (row["name"], row["language"]) == ("R pls", "Python") and "displaySymbol" not in row, label
        # A row that does claim R for an archive that does not prove it is refused instead of published.
        claim = {**row, "name": "pls", "language": "R"}
        with pytest.raises(HostedReferenceError, match="claims R"):
            _annotate_pipeline_references(
                tmp_path, {"selection.bipls": {"cases": cases, "scenarios": [{"id": label, "reference": claim}]}})


def test_witness_description_does_not_become_a_reference_callable():
    from comparison_reference import attach_canonical_reference

    witness = {"name": "Symmetric beta mixing law", "language": "Python", "version": "SciPy 1.11.4",
               "status": "Executed witness"}
    scenario = {"reference": witness, "libraries": [], "variants": []}
    method = {"id": "test", "scenarios": [scenario], "validation": {"category": "reproducible_reference"}}

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "native"
    assert "canonicalReferenceOperand" not in scenario


def test_analytic_control_does_not_replace_the_native_reference():
    from comparison_reference import attach_canonical_reference

    native = {"name": "n4m", "language": "C++", "version": "1.6.0", "executionRoute": "native_c_abi",
              "referenceCheck": "pass"}
    analytical = {"name": "NumPy", "language": "Python", "version": "1.26.4", "symbol": "EqualBlockMBPLS",
                  "analyticalControl": True}
    cli = {"native": native, "reference": analytical, "libraries": [], "variants": []}
    pipeline = {**cli, "native": {"name": "n4m", "language": "Python", "referenceCheck": "pass"}}
    method = {"id": "models.multiblock.mb_pls", "scenarios": [cli], "pipelineScenarios": [pipeline],
              "validation": {"category": "reproducible_reference"}}

    attach_canonical_reference(method)

    assert method["canonicalReference"]["kind"] == "native"
    assert cli["canonicalReferenceOperand"] == "native"
    assert "canonicalReferenceOperand" not in pipeline


@pytest.mark.parametrize(("language", "name", "call", "raw_version", "sdk_version"), [
    ("R", "pls", "pls::simpls.fit", "2.8-5", "2.8.5"),
    ("Python", "scikit-learn", "sklearn.preprocessing.MinMaxScaler", "scikit-learn 1.9.1", "1.9.1"),
])
def test_reference_identity_uses_package_version_not_its_display_format(language, name, call, raw_version, sdk_version):
    from comparison_reference import attach_canonical_reference

    reference = {"name": name, "language": language, "symbol": call, "version": raw_version}
    native = {"language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    cli = {"native": native, "reference": reference, "variants": [], "libraries": []}
    sdk = {**cli, "reference": {**reference, "version": sdk_version}}
    method = {"id": "test", "scenarios": [cli], "pipelineScenarios": [sdk]}

    attach_canonical_reference(method)

    assert cli["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"
    assert cli["reference"]["version"] == raw_version
    assert sdk["reference"]["version"] == sdk_version


def test_matched_prediction_cli_requires_the_same_estimator_inputs(tmp_path):
    import json

    from comparison_matched_direct import project_matched_direct

    method = "models.regularized.ridge"
    inputs = {"x_train": "training", "y_train": "target", "x_eval": "held-out"}
    reference = {"operator": "sklearn.linear_model.Ridge", "params": {"alpha": 0.75}}
    recipe = {"language": "Python", "pipeline": [reference]}
    runtime = {"scikit_learn": "1.9.1", "effective_input_sha256": inputs}
    cli = {"id": "cli-cpp-dev-release", "role": "direct", "mode": "out-n4a",
           "recipe": {"language": "C++", "pipeline": [{"operator": "n4m_estimator_predict", "method": method,
                                                        "params": {"alpha": 0.75}}]},
           "runtime": {"library": "Portable libn4m", "library_revision": "candidate", "library_version": "1.6.0",
                       "build_profile": "dev-release", "effective_input_sha256": inputs},
           "outputs": [{"name": "prediction", "sample_ids": ["test:1"], "values": [[2.125]]}]}
    live = {"id": "live", "role": "reference", "mode": "out-n4a", "recipe": recipe, "runtime": runtime,
            "outputs": [{"name": "prediction", "sample_ids": ["test:1"], "values": [[2.0]]}]}
    sdk = {"id": "sdk", "archive": "case/reference.n4a", "runtime": runtime}
    direct = {"comparison_kind": "direct_vs_live_reference", "metric": "max_abs", "left": cli["id"],
              "right": live["id"], "value": 0.125, "tolerance": 0.2, "status": "pass"}
    pair = {"comparison_kind": "sdk_reference_vs_live_reference", "left": sdk["id"], "right": live["id"]}
    receipt = {"case": {"id": "case", "runs": [cli, live, sdk], "comparisons": [direct, pair]}}
    case = {"id": "case", "label": "Held-out prediction", "matchedReceipt": "receipt.json",
            "reference": f"{method}/case/reference.n4a", "directControls": {"comparisons": [direct]}}
    scenario = {"reference": {"name": "scikit-learn", "language": "Python", "version": "1.9.1", "symbol": "Ridge"}}
    path = tmp_path / case["matchedReceipt"]
    path.write_text(json.dumps(receipt), encoding="utf-8")

    projected = project_matched_direct(tmp_path, method, case, scenario, recipe, runtime, "candidate")
    assert projected["reference"]["symbol"] == "Ridge"
    assert projected["native"]["referenceDelta"]["value"] == 0.125

    cli["runtime"]["effective_input_sha256"] = {**inputs, "x_eval": "different rows"}
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="x_eval differs between routes"):
        project_matched_direct(tmp_path, method, case, scenario, recipe, runtime, "candidate")

def test_standalone_sopls_keeps_stock_r_alternative_with_an_analytical_control(tmp_path, monkeypatch):
    from comparison_matched_direct import project_matched_direct

    from benchmarks.cross_binding import spectral_direct_evidence as direct
    from benchmarks.cross_binding.pipeline_qualification import write_json

    method = "models.multiblock.so_pls"
    folder = tmp_path / method / "heldout"
    folder.mkdir(parents=True)
    receipt = folder / "spectral-direct.json"
    stock = folder / "standalone-sopls.json"
    write_json(receipt, {"schema": direct.SCHEMA, "timing": {"cpp": 1.0, "reference": 1.2}})
    write_json(stock, {"schema": direct.SOPLS_STOCK_SCHEMA})
    case = {"id": "heldout", "label": "Held-out responses", "kind": "spectra",
            direct.FIELD: str(receipt.relative_to(tmp_path)),
            direct.SOPLS_STOCK_FIELD: str(stock.relative_to(tmp_path))}
    alternative = {"name": "multiblock", "symbol": "multiblock::predict.sopls",
                   "externalWarning": True, "referenceCheck": "informational"}
    scenario = {"reference": {"name": "NumPy", "symbol": "rank-one analytical predictor"},
                "libraries": [alternative]}
    cpp = {"run": {"runtime": {"symbol": "n4m_estimator_predict", "library_version": "1.6.0"}}}
    monkeypatch.setattr(direct, "operands", lambda *args: (cpp, {}, {}))
    monkeypatch.setattr(direct, "check", lambda *args: {"status": "pass", "metric": "max_abs",
                                                       "value": 0.0, "tolerance": 1e-10})
    monkeypatch.setattr(direct, "reviewed_limit", lambda *args: None)
    monkeypatch.setattr(direct, "stock_sopls_row", lambda root, scope, verified, declared, observed: declared)

    row = project_matched_direct(tmp_path, method, case, scenario, {}, {}, "candidate")

    assert row["native"]["referenceCheck"] == "pass"
    assert row["libraries"] == [alternative]


def test_pipeline_variant_checks_compare_outputs_to_the_reference(tmp_path, monkeypatch):
    from benchmarks.cross_binding import pipeline_reference_checks

    def archived(role, sample, value):
        return {
            "run": {"method": "test", "role": role}, "datasetSha256": "matched",
            "result": {"outputs": [{"name": "prediction", "sample_ids": [sample], "values": [[value]]}]},
        }

    archives = {
        "reference.n4a": archived("reference", "held-out", 2.0),
        "variant.n4a": archived("variant", "held-out", 1.5),
        "binding.n4a": archived("binding", "calibration", 2.0),
    }
    monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                        lambda paths, *_, **__: [archives[path.name] for path in paths])
    case = {
        "id": "test-fit", "kind": "prediction", "reference": "reference.n4a",
        "comparison": {"metric": "max_abs"}, "tolerance": 0.1, "reviewedLimit": "Documented solver limit.",
        "variantArchives": [{"path": "variant.n4a"}, {"path": "binding.n4a"}],
    }
    scenario = {
        "id": "test-fit", "reference": {}, "canonicalReferenceOperand": "reference",
        "reviewedLimit": case["reviewedLimit"],
        "native": {"referenceCheck": "fail", "referenceDelta": {"metric": "Maximum absolute error", "value": 0.5,
                                                                 "tolerance": 0.1}},
        "variants": [{"nativeCheck": "pass", "nativeDelta": {"value": 0.0}}, {"nativeCheck": "pass"}],
    }

    pipeline_reference_checks.add_reference_checks(tmp_path, {"test": {"cases": [case], "scenarios": [scenario]}})

    variant, binding = scenario["variants"]
    assert variant["referenceDelta"] == {"metric": "Maximum absolute error", "value": 0.5, "tolerance": 0.1}
    assert variant["referenceCheck"] == "fail"
    assert variant["reviewedReferenceLimit"] == case["reviewedLimit"]
    assert "referenceDelta" not in binding
    assert "output rows or axes differ" in binding["note"]


def test_cpp_pipeline_reference_respects_the_verified_wasm_output_precision(tmp_path, monkeypatch):
    from benchmarks.cross_binding import pipeline_reference_checks

    def archived(role, value, source):
        return {
            "run": {"method": "test", "role": role, "runtime": {
                "engine": "core-wasm-sdk", "source_archive_sha256": source,
            }},
                "recipe": {"inputProfile": "archived-python-sdk-spectra-v1",
                           "pipeline": [{"class": "StandardNormalVariate", "params": {}}]},
            "datasetSha256": "matched",
            "result": {"outputs": [{"name": "spectra", "sample_ids": ["one"], "axis": [400],
                                    "axis_unit": "nm", "dtype": "float32" if role == "reference" else None,
                                    "values": [[value]]}]},
        }

    archives = {
        "reference.n4a": archived("reference", 1.0, "source"),
        "wasm.n4a": archived("binding", 1.0 + 2.0**-30, "source"),
        "unlinked.n4a": archived("binding", 1.0 + 2.0**-30, "another-source"),
    }
    monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                        lambda paths, *_, **__: [archives[path.name] for path in paths])
    case = {"id": "test-transform", "kind": "spectra", "reference": "reference.n4a", "tolerance": 0.0,
            "comparison": {"metric": "Max absolute spectral difference"}, "spectralHostReceipt": "hosts.json",
            "wasmReplay": "wasm.n4a",
            "cppReference": {"sourceArchiveSha256": "source",
                             "comparison": {"status": "pass", "right_rounded_to_binary32": False}},
            "variantArchives": [{"path": "wasm.n4a"}, {"path": "unlinked.n4a"}]}
    scenario = {"id": case["id"], "reference": {}, "canonicalReferenceOperand": "reference",
                "native": {"referenceDelta": {"metric": case["comparison"]["metric"], "tolerance": 0.0}},
                "variants": [{"nativeCheck": "pass"}, {"nativeCheck": "pass"}]}

    pipeline_reference_checks.add_reference_checks(tmp_path, {"test": {"cases": [case], "scenarios": [scenario]}})

    wasm, unlinked = scenario["variants"]
    assert (wasm["referenceCheck"], wasm["referenceDelta"]["value"]) == ("pass", 0.0)
    assert (unlinked["referenceCheck"], unlinked["referenceDelta"]["value"]) == ("fail", 2.0**-30)


def test_cpp_pipeline_projection_preserves_the_public_revision_pin(tmp_path, monkeypatch):
    from benchmarks.cross_binding import cpp_pipeline_reference_evidence as evidence

    archives = {"native.n4a": {}, "reference.n4a": {},
                "cpp.n4a": {"run": {"runtime": {"library_revision": "measured"}}}}
    observed = []
    monkeypatch.setattr(evidence, "read_archives", lambda paths, *_, **__: [archives[path.name] for path in paths])
    monkeypatch.setattr(evidence, "_project_external", lambda *args: observed.append(args[-1]))
    entries = {"method": {
        "cases": [{"id": "case", "native": "native.n4a", "reference": "reference.n4a",
                   "cppNative": {"archive": "cpp.n4a"}}],
        "scenarios": [{"id": "case"}],
    }}

    evidence.apply_cpp_pipeline_runs(tmp_path, entries, revision=None)
    evidence.apply_cpp_pipeline_runs(tmp_path, entries, revision="release")

    assert observed == ["measured", "release"]


def test_registry_operands_render_the_measured_octave_runtime():
    from comparison_registry import _operand

    data = {"language": "matlab", "kind": "external", "status": "measured",
            "version": "1.95", "versions": {"reference_library": "libPLS",
                                             "language": "GNU Octave 10.3.0"}}
    row = _operand("ref_matlab_libpls", data)
    assert row["language"] == "Octave"
    assert row["version"] == "1.95"
    assert "GNU Octave 10.3.0" in row["note"]


def test_live_scientific_comparison_keeps_axis_separate():
    from comparison_families import add_family_evidence
    view = {"methods": [{"id": "test", "scenarios": []}], "scenarioCount": 0}
    compare = {
        "left": "python_roles",
        "right": "r_stats",
        "rtol": 1e-8,
        "atol": 0,
        "max_absolute_delta": 0.0,
        "status": "pass",
    }
    cell = {"method": "test", "scenario": {"id": "case", "inputs": {"X": {"shape": [2, 5]}}},
            "canonical_reference": "r_stats",
            "operands": {"r_stats": {"symbol": "photobiology::A2T", "status": "measured",
                                    "versions": {"photobiology": ["1.0"]}},
                         "python_roles": {"version": "2.0"}}, "status": "fail",
            "comparisons": [compare, dict(compare, output="axis", status="divergence", max_absolute_delta=0.1)]}
    add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
    case = view["methods"][0]["scenarios"][0]
    assert case["reference"]["version"] == "1.0"
    assert [r["referenceDelta"]["value"] for r in case["variants"]] == [0, 0.1]
    assert [r["status"] for r in case["variants"]] == ["pass", "divergence"]
    assert "native" not in case


def test_family_receipt_omits_only_the_same_admitted_scoped_case():
    from comparison_families import add_family_evidence

    view = {"methods": [{"id": "test", "scenarios": []}], "scenarioCount": 0}
    cell = {"method": "test", "scenario": {"id": "case", "inputs": {}}, "status": "pass", "operands": {}}
    evidence = {"schema_version": 1, "cells": [cell]}
    add_family_evidence(view, evidence, scoped_cases=[cell])
    assert view["scenarioCount"] == 0
    add_family_evidence(view, evidence, scoped_cases=[{**cell, "status": "fail"}])
    assert view["scenarioCount"] == 1


@pytest.mark.parametrize("implementation", ["nirs4all 0.9.1", "NumPy"])
def test_archived_external_outputs_do_not_appear_in_catalog(implementation):
    from comparison_families import add_family_evidence

    reference = {"id": "reviewed_test", "implementation": implementation,
                 "environment": {"numpy": "1.26.4"}}
    view = {"methods": [{"id": "test", "scenarios": []}], "scenarioCount": 0}
    cell = {"method": "test", "operation": "fixture_replay", "source_kind": "frozen_replay",
            "fixture": {"path": "parity/fixture.json"}, "status": "pass",
            "test": {"suite": "n4m_tests", "case": "fixture review"},
            "reference": reference}
    add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
    assert view["methods"][0]["scenarios"] == []
    assert view["scenarioCount"] == 0


def test_frozen_assertion_receipt_names_only_declared_references():
    from comparison_families import scientific_reference

    receipt = {"source_kind": "frozen_output", "fixture": {"path": "parity/ranking.json"}}
    assert scientific_reference(receipt) is None
    declared = {**receipt, "scenario": {"id": "preregistered_ranking_v1"}, "witness": "OpenSkill"}
    assert scientific_reference(declared) == "OpenSkill"
    assert scientific_reference({**declared, "witness": "nirs4all 0.9.1"}) is None


def test_compute_profiles_join_only_on_identical_science():
    from comparison_site import _merge_compute_variants

    operand = {"library": "libn4m", "output": {"sha256": "same"}, "timing": {"value": 2}}
    common = {"catalog_id": "models.pls.pcr", "operation": "fit_predict",
              "scenario": {"id": "pcr-square", "components": 2, "inputs": {"X": {"sha256": "x"}}},
              "status": "pass", "comparisons": []}
    first = {"cells": [{**common, "operands": {"native_c_abi": operand, "python": operand}}]}
    second = {"cells": [{**common, "operands": {"native_c_abi": dict(operand, timing={"value": 3}), "native_blas": operand}}]}
    combined = _merge_compute_variants(first, second)
    row, = combined["cells"]
    assert row["operands"]["native_c_abi"]["timing"]["value"] == 2
    assert row["operands"]["variant_portable"]["timing"]["value"] == 3
    assert "native_blas" in row["operands"] and "python" in row["operands"]
    gpu = {"cells": [{**common, "operands": {"native_c_abi": {"library": "libn4m", "output": operand["output"]},
                                            "native_cuda": {"output": {"sha256": "gpu"}}}}]}
    row, = _merge_compute_variants(combined, gpu, include_timing_baseline=False)["cells"]
    assert row["operands"]["variant_portable"]["timing"]["value"] == 3
    assert "timing" not in row["operands"]["native_cuda"]
    second["cells"][0]["operands"]["native_c_abi"]["output"] = {"sha256": "different"}
    with pytest.raises(ValueError, match="Different native_c_abi output"):
        _merge_compute_variants(first, second)


def test_dataset_seed_does_not_imply_stochastic_operation_seed():
    from comparison_data import seed_fields

    random_method = {"seedParameters": ["seed"]}
    assert seed_fields(random_method, {}, 47) == {"seed": 47}
    assert seed_fields(random_method, {"seed": False}, 47) == {"seed": 47}
    assert seed_fields(random_method, {"seed": 0}, 47) == {
        "stochastic": True, "seedPolicy": "fixed", "seed": 47, "algorithmSeed": 0,
    }
    assert seed_fields({}, {}, 47) == {"seed": 47}


def test_qualification_report_requires_consistent_counts_and_revision(tmp_path: Path, monkeypatch):
    import json

    from comparison_site import load_qualification, presentation

    docs = tmp_path / "docs"
    (docs / "methods").mkdir(parents=True)
    (docs / "methods/comparison-index.json").write_text(json.dumps([
        {"id": "test.pls", "page": "pls", "name": "PLS", "family": "models"}]))
    source = {"schema_version": 1, "release_sha": "a" * 40, "source_dirty": False,
              "generated_at": "2026-12-02", "profile": "release", "cells": []}
    predict = tmp_path / "predict-evidence-v1.json"
    predict.write_text(json.dumps(source))
    report = {"release_sha": "a" * 40, "catalog_method_count": 1, "qualified_method_count": 0,
              "qualified_methods": [], "errors": [], "missing_methods": ["test.pls"]}
    coverage = tmp_path / "coverage-v1.json"
    coverage.write_text(json.dumps(report))
    evidence, companions = load_qualification(predict)
    assert "0/1 methods with qualifying evidence" in presentation(docs, evidence, "predict", companions)["caption"]
    (docs / "methods/comparison-index.json").write_text(json.dumps([
        {"id": "test.pls", "page": "pls", "name": "PLS", "family": "models"},
        {"id": "test.ridge", "page": "ridge", "name": "Ridge", "family": "models"},
    ]))
    with pytest.raises(ValueError, match="disagree"):
        presentation(docs, evidence, "predict", companions)
    monkeypatch.setenv("N4M_COMPARISON_PREVIEW", "1")
    assert "C++ report covers 1/2 current catalog entries" in presentation(docs, evidence, "predict", companions)["caption"]
    monkeypatch.setenv("N4M_REQUIRE_RELEASE_EVIDENCE", "1")
    with pytest.raises(ValueError, match="disagree"):
        presentation(docs, evidence, "predict", companions)
    monkeypatch.delenv("N4M_REQUIRE_RELEASE_EVIDENCE")
    companions["coverage-v1.json"][0]["qualified_method_count"] = 1
    with pytest.raises(ValueError, match="disagree"):
        presentation(docs, evidence, "predict", companions)


def test_protocols_document_the_observed_failure_without_promoting_aliases():
    from method_parity_protocols import protocol_sections

    cell = {
        "catalog_id": "models.example", "method": "example", "operation": "predict",
        "scenario": {"id": "test-wide", "seed": 0, "parameters": {"solver": "svd"}},
        "status": "divergence", "operands": {"ref": {"library": "oracle", "version": "2.0"}},
        "comparisons": [{"right": "ref", "metric": "rmse_rel", "tolerance": 1e-8,
                         "reason": "difference < threshold required"}],
    }
    receipt = {"release_sha": "f" * 40, "source_dirty": False, "cells": [
        cell,
        {**cell, "status": "pass"},
        {**cell, "status": "expected_refusal"},
        {**cell, "catalog_id": None, "catalog_ids": ["one", "two"], "method": "ambiguous"},
    ]}
    sections = protocol_sections({"registry-evidence-v1.json": receipt})
    assert sections.keys() == {"models.example", "registry.ambiguous"}
    html = sections["models.example"][0]
    for expected in ("test-wide", "divergence", "oracle", "2.0", "svd", "rmse_rel", "1e-08",
                     "difference &lt; threshold required", "registry-evidence-v1.json", "f" * 40,
                     'class="n4-protocol" data-producer="registry"', 'class="n4-case"',
                     'class="n4-summary-counts"', 'is-fail" data-status="divergence"',
                     'is-pass" data-status="pass"', 'is-info" data-status="expected_refusal"'):
        assert expected in html
    assert protocol_sections({}) == {}

def test_method_pages_batch_all_scenarios_for_the_shared_renderer(monkeypatch, tmp_path):
    import comparison_site

    app = SimpleNamespace(builder=SimpleNamespace(format="html"))
    callbacks = {}
    app.connect = callbacks.__setitem__
    renderer = tmp_path / "documentationTable.js"
    first = {"id": "frozen", "label": "frozen case", "native": {"referenceDelta": {"value": 2.3e-15}}}
    second = {"id": "other", "label": "other case"}
    method = {"id": "models.alpha", "documentation": "methods/alpha.html", "scenarios": [first, second],
              "pipelineReplay": "pipeline-replay.html?method=models.alpha"}
    empty = {"id": "models.empty", "documentation": "methods/empty.html", "scenarios": []}
    views = {
        "predict": {"date": "2026-12-02", "methods": [method, empty]},
    }
    calls = []

    def render(path, scenarios):
        calls.append((path, scenarios))
        return ["<div>shared candidate table</div>"]

    monkeypatch.setattr(comparison_site, "_render_documentation_tables", render)
    comparison_site._install_method_evidence(app, views, {}, renderer)
    callbacks["builder-inited"](app)
    source = ["# Alpha\n\n### Benchmarks\n\nPrevious table.\n"]
    callbacks["source-read"](app, "methods/alpha", source)
    assert calls == [(renderer, [method])]
    assert "Previous table" not in source[0]
    assert "<div>shared candidate table</div>" in source[0]
    assert "method=models.alpha&amp;evidence=predict" in source[0]
    assert 'href="../pipeline-replay.html?method=models.alpha"' in source[0]
    missing = ["# Empty"]
    callbacks["source-read"](app, "methods/empty", missing)
    assert "0 scenarios" in missing[0]
    assert "shared candidate table" not in missing[0]


def test_registry_fallback_requires_a_direct_equivalent_comparison():
    from comparison_registry import _active_reference

    cell = {"canonical_reference": "old", "operands": {
        "old": {"status": "measured"}, "alternate": {"status": "measured"},
    }, "comparisons": [
        {"left": "native", "right": "old", "status": "related_comparison"},
        {"left": "alternate", "right": "old", "status": "pass"},
    ]}
    assert _active_reference(cell, "native") is None
    cell["comparisons"].append({"left": "native", "right": "alternate", "status": "pass"})
    assert _active_reference(cell, "native") == "alternate"
    cell["comparisons"][0]["status"] = "divergence"
    assert _active_reference(cell, "native") == "old"


@pytest.mark.parametrize("library", ["nirs4all", "nirs4all-aom", "pls4all", "n4m::model", "n4a", "@nirs4all/methods"])
def test_owner_implementations_are_never_the_external_reference(library):
    from comparison_registry import _active_reference

    cell = {"canonical_reference": "wrapper", "operands": {
        "wrapper": {"status": "measured", "versions": {"reference_library": library}},
        "independent": {"status": "measured", "library": "multiblock"},
    }, "comparisons": [
        {"left": "native", "right": "wrapper", "status": "pass"},
        {"left": "native", "right": "independent", "status": "pass"},
    ]}
    assert _active_reference(cell, "native") == "independent"
    cell["comparisons"].pop()
    assert _active_reference(cell, "native") is None


def test_third_party_matrix_uses_the_right_operand_and_keeps_incompatible_outputs_blank(tmp_path):
    import numpy as np

    from benchmarks.cross_binding.qualify_predict import store_array
    from benchmarks.cross_binding.registry_pairwise import compare_third_party_outputs

    cell = {"operation": "predictions", "operands": {
        name: {"kind": "external", "status": "measured", "output": store_array(tmp_path, np.array(values))}
        for name, values in {"a": [1.0, 1.0], "b": [2.0, 2.0], "other_shape": [[1.0, 2.0]]}.items()
    }}
    entries = compare_third_party_outputs(tmp_path, cell)
    assert {(e["left"], e["right"]): e["difference"]["value"] for e in entries} == {
        ("a", "b"): 0.5, ("b", "a"): 1.0,
    }


def test_third_party_near_zero_agreement_uses_absolute_rmse():
    from comparison_registry import _aligned_output_tolerance

    policy = {"metric": "rmse_rel", "tolerance": 1e-6}
    assert _aligned_output_tolerance(policy, {"metric": "RMSE", "value": 0.0}) == {
        "tolerance": 1e-9, "acceptance": "maximum",
    }
    assert _aligned_output_tolerance(policy, {"metric": "RMSE", "value": 1.5e-9}) is None


def test_family_projection_preserves_the_raw_mdatools_comparison_as_external():
    from comparison_families import _replay

    scenario = _replay({
        "status": "pass", "canonical_reference": "spectral_reference",
        "scenario": {"id": "kubelka-munk/clipped", "inputs": {"X": {"shape": [3, 5]}}},
        "operands": {
            "spectral_reference": {"symbol": "mdatools::prep.ref2km", "status": "measured"},
            "python_roles": {"language": "Python", "library_version": "1.6.0"},
            "mdatools_raw_default": {"symbol": "mdatools::prep.ref2km (raw default, no epsilon clip)",
                                     "language": "R", "versions": {"mdatools": "0.15.0"}},
        },
        "comparisons": [
            {"left": "python_roles", "right": "native_c_abi", "status": "pass", "rtol": 0, "atol": 0,
             "max_absolute_delta": 0},
            {"left": "mdatools_raw_default", "right": "spectral_reference", "status": "divergence",
             "rtol": 1e-10, "atol": 1e-11, "max_absolute_delta": 8.0},
        ],
    })
    [binding] = scenario["variants"]
    [raw] = scenario["libraries"]
    assert binding["bindingRoute"] == "python" and binding["nativeCheck"] == "pass"
    assert raw["name"] == "mdatools (raw)" and raw["referenceDelta"]["value"] == 8.0
    assert raw["externalWarning"] and raw["canonicalEligible"] is False


def test_direct_projection_keeps_the_native_delta_and_live_third_party_failure(tmp_path):
    import hashlib
    import json

    import pytest
    from comparison_direct import SPECTRAL, add_direct_evidence, verified_cases

    method = {"id": "preprocessing.baselines.beads", "scenarios": []}
    cell = {
        "method": method["id"], "status": "fail", "canonical_reference": "spectral_reference",
        "scenario": {"id": "beads/uniform", "parameters": {}},
        "operands": {
            "spectral_reference": {"language": "Octave", "symbol": "BEADS toolbox.beads",
                                   "status": "measured", "versions": {"BEADS toolbox": "2014-10-29"}},
            "native_c_abi": {"language": "C++", "status": "measured", "library_version": "1.6.0"},
            "python_roles": {"language": "Python", "status": "measured", "library_version": "1.6.0"},
            "pybaselines": {"language": "Python", "status": "measured", "symbol": "pybaselines.Baseline.beads",
                            "versions": {"pybaselines": "1.2.1"}},
        },
        "comparisons": [
            {"left": left, "right": right, "metric": "elementwise_allclose", "status": status,
             "max_absolute_delta": value, "atol": 1e-6 if value else 0, "rtol": 1e-7 if value else 0}
            for left, right, status, value in [
                ("native_c_abi", "spectral_reference", "divergence", 0.001),
                ("python_roles", "native_c_abi", "pass", 0),
                ("pybaselines", "spectral_reference", "divergence", 0.002),
            ]
        ],
    }
    receipt = {"source_dirty": False, "release_sha": "candidate", "cells": [cell]}
    path = tmp_path / SPECTRAL
    contents = json.dumps(receipt).encode()
    path.write_bytes(contents)
    coverage = {"release_sha": "candidate", "spectral_check": {
        "sha256": hashlib.sha256(contents).hexdigest(), "direct_reference_scenario_ids": ["beads/uniform"],
    }}
    view = {"methods": [method], "scenarioCount": 0}
    add_direct_evidence(view, SPECTRAL, receipt, verified_cases(SPECTRAL, receipt, path, coverage))
    scenario, = method["scenarios"]
    assert scenario["reference"]["name"] == "BEADS toolbox"
    assert scenario["native"]["executionRoute"] == "native_c_abi"
    assert scenario["native"]["referenceCheck"] == "fail"
    assert scenario["native"]["referenceDelta"] == {"value": 0.001, "metric": "Max absolute difference"}
    assert scenario["variants"][0]["nativeDelta"]["value"] == 0
    assert scenario["libraries"][0]["referenceDelta"]["value"] == 0.002
    path.write_bytes(contents + b"\n")
    with pytest.raises(ValueError, match="stale direct comparison verification"):
        verified_cases(SPECTRAL, receipt, path, coverage)


def _documented_beads_cell(**environment):
    from benchmarks.cross_binding.tests.test_beads_reviewed_limit import uniform_row

    cell = uniform_row()
    cell["operands"].update({
        "native_c_abi": {"language": "C++", "status": "measured", "library_version": "1.6.0"},
        "python_roles": {"language": "Python", "status": "measured", "library_version": "1.6.0"},
    })
    cell["operands"]["spectral_reference"].update(language="Octave")
    cell["operands"]["pybaselines"].update(language="Python")
    cell["operands"]["pybaselines"]["versions"].update(environment)
    return cell


def _project_direct(cell):
    from comparison_direct import SPECTRAL, add_direct_evidence

    method = {"id": cell["method"], "scenarios": []}
    add_direct_evidence({"methods": [method], "scenarioCount": 0}, SPECTRAL, {"cells": [cell]}, [cell])
    (scenario,) = method["scenarios"]
    return scenario


def test_direct_cell_uses_its_own_measured_hardware():
    cell = _documented_beads_cell()
    timing = {"unit": "ms", "scope": "fit and transform", "statistic": "median", "sample_count": 3}
    cell["host"] = {"cpu_model": "Calibration host", "measurement_source": "local", "threads_per_cell": 1}
    cell["operands"]["native_c_abi"]["timing"] = {**timing, "value": 0.02}
    cell["operands"]["spectral_reference"]["timing"] = {**timing, "value": 0.3}
    scenario = _project_direct(cell)
    assert scenario["hardware"]["threadsPerCell"] == 1
    assert scenario["hardware"]["cpu"] == "Calibration host"
    assert scenario["native"]["milliseconds"] == 0.02
    assert scenario["reference"]["milliseconds"] == 0.3
    assert "milliseconds" not in scenario["variants"][0]


def test_direct_projection_points_pybaselines_at_the_documented_limit_without_touching_the_measurement():
    from benchmarks.cross_binding.validation_limits import (
        BEADS_LIMIT_NOTE,
        BEADS_PYBASELINES_NOTE,
    )

    scenario = _project_direct(_documented_beads_cell())
    (library,) = scenario["libraries"]
    # The measured verdicts and the exact deltas are exactly what the receipt recorded.
    assert scenario["native"]["referenceCheck"] == "fail"
    assert scenario["native"]["referenceDelta"] == {"value": 0.001314889202831182, "metric": "Max absolute difference"}
    assert (library["name"], library["version"], library["referenceCheck"]) == ("pybaselines", "1.2.1", "fail")
    assert library["referenceDelta"] == {"value": 0.001631533025886256, "metric": "Max absolute difference"}
    # Only the pointer, the warning flag and the readable explanation are added.
    assert library["reviewedReferenceLimit"] == BEADS_LIMIT_NOTE and library["externalWarning"] is True
    assert library["note"].endswith(BEADS_PYBASELINES_NOTE)
    assert "reviewedReferenceLimit" not in scenario["native"] and "reviewedLimit" not in scenario


@pytest.mark.parametrize("environment", [{"scipy": "1.17.1"}, {"pybaselines": "1.2.0"}, {"numpy": "2.4.6"}])
def test_direct_projection_leaves_other_pybaselines_environments_as_plain_failures(environment):
    (library,) = _project_direct(_documented_beads_cell(**environment))["libraries"]
    assert library["referenceCheck"] == "fail"
    assert not {"reviewedReferenceLimit", "externalWarning"} & library.keys()
    assert "External warning" not in library["note"]


def test_direct_projection_does_not_hide_a_larger_pybaselines_difference():
    cell = _documented_beads_cell()
    cell["comparisons"][2]["max_absolute_delta"] = 0.05
    (library,) = _project_direct(cell)["libraries"]
    assert library["referenceCheck"] == "fail" and "reviewedReferenceLimit" not in library
    assert library["referenceDelta"]["value"] == 0.05


def test_reviewed_limits_reach_every_display_path_from_the_gate_report_only():
    from comparison_site import apply_reviewed_limits

    limit = "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."
    method = {"scenarios": [{"id": "fails"}, {"id": "passes"}, {"id": "absent"}]}
    report = {"observations": [{"scenario_id": "fails", "reviewed_limit": limit},
                               {"scenario_id": "passes", "reviewed_limit": None}]}
    apply_reviewed_limits(method, report)
    assert [case.get("reviewedLimit") for case in method["scenarios"]] == [limit, None, None]
    apply_reviewed_limits(method, {})
    assert method["scenarios"][0]["reviewedLimit"] == limit


def test_validation_inventory_keeps_status_separate_from_method_type(tmp_path):
    import csv

    from comparison_inventory import validation_inventory, write_validation_csv

    method = {"name": "PLS", "id": "test.pls", "family": "models", "documentation": "methods/pls.html"}
    good = {"category": "reproducible_reference", "status": "validated", "reason": "Passing configured profile.", "variants": ["Native"]}
    groups = validation_inventory({"methods": [
        {**method, "validation": good},
        {**method, "id": "test.failed", "validation": {**good, "status": "failed", "reason": "Outside the tolerance."}},
        {**method, "id": "test.pending", "validation": {**good, "category": None, "status": "pending"}},
    ]})
    assert [(group["name"], len(group["rows"])) for group in groups] == [
        ("Original or theory-based method", 0), ("Reproducible reference", 2),
        ("Reference cannot be replayed exactly", 0), ("Awaiting classification", 1),
    ]
    path = tmp_path / "list.csv"
    write_validation_csv(path, groups)
    with path.open(newline="") as stream:
        index = {row["id"]: row for row in csv.DictReader(stream)}
    assert index["test.failed"]["status"] == "Validation failed"
    assert index["test.failed"]["category"] == "Reproducible reference"
    assert index["test.pls"]["sdk_coverage_complete"] == ""

    proof = {"errors": [], "methods": {
        "test.pls": {"complete": False, "gaps": [{"kind": "binding"}]},
        "test.failed": {"complete": True, "gaps": []},
    }}
    write_validation_csv(path, groups, proof)
    with path.open(newline="") as stream:
        index = {row["id"]: row for row in csv.DictReader(stream)}
    assert index["test.pls"]["sdk_open_checks"] == "1"
    assert index["test.pls"]["both_modes_covered"] == "False"
    assert index["test.failed"]["sdk_coverage_complete"] == "True"
    assert index["test.failed"]["both_modes_covered"] == "False"


def test_validation_matrix_keeps_native_and_sdk_provenance_separate():
    from comparison_inventory import validation_inventory

    method = {"name": "PLS", "id": "test.pls", "family": "models",
              "validation": {"category": "reproducible_reference", "status": "pending", "reason": "R missing"},
              "scenarios": [{"id": "native", "label": "Native test", "reference": {"name": "pls"},
                             "native": {"executionRoute": "native_c_abi", "status": "measured", "referenceCheck": "fail"},
                             "variants": [{"bindingRoute": "python", "nativeCheck": "pass"}],
                             "libraries": [{"referenceCheck": "informational"}]}],
              "pipelineScenarios": [{"reference": {"name": "pls"}, "native": {"referenceCheck": "pass"}}]}
    report = {"binding_checks": [{"route": "python", "operation": None, "status": "pass", "verified": True}],
              "missing_bindings": ["r"]}
    groups = validation_inventory({"methods": [method]}, {method["id"]: report})
    cells = groups[1]["rows"][0]["cells"]
    assert cells["reference"]["state"] == "fail"
    assert cells["native_c_abi"]["state"] == "fail"
    assert cells["third_party"]["state"] == "caveat"
    assert cells["n4a"]["state"] == "pass"
    assert cells["python"]["state"] == "pass"
    assert cells["r"]["state"] == "pending"

    method["scenarios"][0]["native"] = {"language": "Python", "status": "measured", "referenceCheck": "pass"}
    groups = validation_inventory({"methods": [method]}, {method["id"]: report})
    cells = groups[1]["rows"][0]["cells"]
    assert cells["reference"]["state"] == "pending"
    assert cells["native_c_abi"]["state"] == "pending"
    assert cells["python"]["state"] == "pending"
    assert "Binding checks passed" in cells["python"]["detail"]

    method["scenarios"][0]["variants"][0]["referenceCheck"] = "pass"
    groups = validation_inventory({"methods": [method]}, {method["id"]: report})
    cells = groups[1]["rows"][0]["cells"]
    assert cells["python"]["state"] == "pass"
    assert cells["native_c_abi"]["state"] == "pending"


def test_sdk_matrix_displays_measured_portable_binding_and_recipe_routes():
    from comparison_inventory import validation_inventory

    reference = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi"}
    scenario = {"id": "scope", "reference": reference, "canonicalReferenceOperand": "reference",
                "native": {"language": "Python", "referenceCheck": "pass"},
                "variants": [{"language": "R", "implementationType": "binding", "nativeCheck": "pass",
                              "nativeDelta": {"metric": "Maximum absolute spectral difference", "value": 0.0}}]}
    method = {"id": "example", "name": "Example", "family": "test", "scenarios": [], "pipelineScenarios": [scenario],
              "canonicalReference": {"kind": "native", "measurement": reference},
              "validation": {"category": "original", "status": "validated", "reason": "Measured."}}
    cells = validation_inventory({"methods": [method]})[0]["rows"][0]["cells"]
    assert cells["sdk_r"]["state"] == "pass"
    assert cells["r"]["state"] == "pending"
    del method["canonicalReference"]
    method["sdkRecipe"] = {"label": "SDK recipe"}
    cells = validation_inventory({"methods": [method]})[0]["rows"][0]["cells"]
    assert cells["sdk_python"]["state"] == "pass"
    assert cells["native_c_abi"]["state"] == "na"


def test_third_party_failure_is_partial_only_when_every_failure_carries_its_reviewed_limit():
    from comparison_inventory import validation_inventory

    reference = {"name": "BEADS toolbox", "language": "Octave", "version": "2014-10-29"}
    limit = "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."

    def case(identifier, check, reviewed=None):
        library = {"name": "pybaselines", "referenceCheck": check}
        if reviewed:
            library["reviewedReferenceLimit"] = reviewed
        return {"id": identifier, "canonicalReferenceOperand": "reference", "reference": reference,
                "native": {"language": "C++", "executionRoute": "native_c_abi", "referenceCheck": check},
                "libraries": [library]}

    method = {"name": "BEADS", "id": "test.beads", "family": "Baselines",
              "canonicalReference": {"kind": "external", "measurement": reference},
              "validation": {"category": "reproducible_reference", "status": "partial", "reason": limit},
              "scenarios": [case("gaussian", "pass"), case("uniform", "fail", limit)]}

    def third_party():
        return validation_inventory({"methods": [method]})[1]["rows"][0]["cells"]["third_party"]

    assert (third_party()["state"], third_party()["detail"]) == ("partial", limit)
    method["scenarios"][1]["libraries"][0].pop("reviewedReferenceLimit")
    assert third_party()["state"] == "fail"
    method["scenarios"][1]["libraries"][0]["reviewedReferenceLimit"] = limit
    method["scenarios"][0]["libraries"][0]["referenceCheck"] = "fail"   # an unreviewed failure elsewhere stays red
    assert third_party()["state"] == "fail"


def test_validation_matrix_distinguishes_cpp_from_sdk_bindings():
    from comparison_inventory import validation_inventory

    reference = {"name": "pybaselines", "language": "Python", "version": "1.2.1"}
    scenario = {"canonicalReferenceOperand": "reference", "reference": reference, "id": "test",
                "native": {"language": "Python", "referenceCheck": "pass"}}
    method = {"name": "Baseline", "id": "test.baseline", "family": "Baselines", "scenarios": [],
              "canonicalReference": {"kind": "external", "measurement": reference},
              "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Passed."},
              "pipelineScenarios": [scenario]}

    def row():
        return validation_inventory({"methods": [method]})[1]["rows"][0]

    assert row()["cells"]["sdk_native_c_abi"]["state"] == "pending"
    cpp = {"language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    scenario["variants"] = [cpp]
    assert row()["cells"]["sdk_native_c_abi"]["state"] == "pass"
    method["pipelineScenarios"].append({**scenario, "id": "uniform", "variants": [{
        **cpp, "referenceCheck": "fail", "reviewedReferenceLimit": "Uniform data numerical limit",
    }]})
    assert row()["cells"]["sdk_native_c_abi"]["state"] == "partial"
    assert row()["sdk_failed_scenarios"] == 1


def test_sdk_host_reference_limits_do_not_change_compute_build_verdicts():
    from comparison_inventory import validation_inventory

    reference = {"name": "BEADS toolbox", "language": "Octave", "version": "2014-10-29"}
    limit = "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study."
    hosts = (("R SDK", "R"), ("Core Rust SDK · dynamic", "Rust"), ("Core WASM SDK", "JavaScript"),
             ("Python binding", "Python"))

    def case(identifier, check, reviewed=None):
        # `add_reference_checks` marks each variant row that fails the reference while matching the primary natively.
        marker = {"reviewedReferenceLimit": reviewed} if reviewed else {}
        rows = [{"name": name, "language": language, "implementationType": "binding", "nativeCheck": "pass",
                 "referenceCheck": check, **marker} for name, language in hosts]
        rows.append({"name": "BLAS build", "language": "Python", "implementationType": "build", "nativeCheck": "pass",
                     "referenceCheck": check, **marker})
        scenario = {"id": identifier, "canonicalReferenceOperand": "reference", "reference": reference,
                    "native": {"language": "Python", "implementationType": "binding", "referenceCheck": check},
                    "variants": rows}
        if reviewed:
            scenario["reviewedLimit"] = reviewed
        return scenario

    method = {"name": "BEADS", "id": "test.beads", "family": "Baselines", "scenarios": [],
              "canonicalReference": {"kind": "external", "measurement": reference},
              "validation": {"category": "reproducible_reference", "status": "partial", "reason": limit},
              "pipelineScenarios": [case("gaussian", "pass"), case("uniform", "fail", limit)]}
    host_cells = ("sdk_r", "sdk_rust", "sdk_wasm", "sdk_python")
    uniform, gaussian = method["pipelineScenarios"][1], method["pipelineScenarios"][0]
    variants = {row["name"]: row for row in uniform["variants"]}

    def cells():
        return validation_inventory({"methods": [method]})[1]["rows"][0]["cells"]

    for cell in host_cells:
        assert (cells()[cell]["state"], cells()[cell]["detail"]) == ("partial", limit), cell
    assert cells()["sdk_variants"]["state"] == "pass"

    # A recorded comparison against an identical C++ output qualifies the binding even on the divergent reference case.
    variants["Core Rust SDK · dynamic"]["cppCheck"] = "pass"
    assert cells()["sdk_rust"]["state"] == "pass"
    assert "1 scenario agrees with the matching C++ pipeline" in cells()["sdk_rust"]["detail"]
    del variants["Core Rust SDK · dynamic"]["cppCheck"]

    # The scenario limit alone does not excuse a different row of the same scenario: that row failed on its own.
    variants["Core WASM SDK"].pop("reviewedReferenceLimit")
    variants["Core WASM SDK"]["nativeCheck"] = "fail"
    assert cells()["sdk_wasm"]["state"] == "fail"
    assert {cells()[cell]["state"] for cell in ("sdk_r", "sdk_rust", "sdk_python")} == {"partial"}
    variants["Core WASM SDK"]["reviewedReferenceLimit"] = "Another limit that the scenario does not carry."
    assert cells()["sdk_wasm"]["state"] == "fail"             # a marker must equal the scenario's own limit
    variants["Core WASM SDK"]["reviewedReferenceLimit"] = limit
    assert cells()["sdk_wasm"]["state"] == "partial"

    variants["BLAS build"]["nativeCheck"] = "fail"
    variants["BLAS build"]["referenceCheck"] = "pass"
    assert cells()["sdk_variants"]["state"] == "fail" and cells()["sdk_r"]["state"] == "partial"
    variants["BLAS build"]["nativeCheck"] = "pass"

    variants["Python binding"].pop("reviewedReferenceLimit")  # the primary does not excuse another Python row
    assert cells()["sdk_python"]["state"] == "fail" and cells()["sdk_variants"]["state"] == "pass"
    variants["Python binding"]["reviewedReferenceLimit"] = limit

    uniform.pop("reviewedLimit")                              # markers without the scenario's limit excuse nothing
    assert {cells()[cell]["state"] for cell in host_cells} == {"fail"}
    uniform["reviewedLimit"] = limit

    gaussian["variants"][0]["referenceCheck"] = "fail"        # an unreviewed failure in another scenario stays red
    assert cells()["sdk_r"]["state"] == "fail" and cells()["sdk_wasm"]["state"] == "partial"
    gaussian["variants"][0]["referenceCheck"] = "pass"

    method["pipelineScenarios"] = [uniform]                   # no passing comparison: nothing to be partial about
    for row in (uniform["native"], *uniform["variants"]):
        row["referenceCheck"] = "fail"
    assert cells()["sdk_wasm"]["state"] == "fail"


def test_direct_binding_cells_use_the_binding_measured_against_cpp_on_the_exact_matched_scenario():
    from comparison_bindings import STANDALONE_FIXTURE_BASIS
    from comparison_inventory import BINDING_VALIDATION_ROUTES, validation_inventory

    reference = {"name": "BEADS toolbox", "language": "Octave", "version": "2014-10-29"}
    routes = [route for route, _, _ in BINDING_VALIDATION_ROUTES]

    def binding(route, check="pass"):
        return {"name": route, "language": "Python", "implementationType": "binding", "bindingRoute": route,
                "nativeCheck": check, "nativeDelta": {"value": 0.0, "metric": "max. absolute error"}}

    def matched(identifier, cpp_check):
        return {"id": f"live-spectral/test/{identifier}", "canonicalReferenceOperand": "reference", "reference": reference,
                "native": {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": cpp_check},
                "variants": [binding("python")], "libraries": []}

    # A shared fixture has no reference operand: its bindings never ran on this method's own data.
    fixture = {"id": "generic-binding-conformance-v1", "libraries": [],
               "native": {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi"},
               "variants": [binding(route) for route in routes]}
    method = {"name": "BEADS", "id": "test.beads", "family": "Baselines",
              "canonicalReference": {"kind": "external", "measurement": reference},
              "validation": {"category": "reproducible_reference", "status": "partial", "reason": "Reviewed."},
              "scenarios": [matched("gaussian", "pass"), matched("uniform", "fail"), fixture]}

    def cells():
        return validation_inventory({"methods": [method]})[1]["rows"][0]["cells"]

    python = cells()["python"]
    assert python["state"] == "pass" and python["detail"].startswith("Binding versus n4m C++ on the exact matched inputs")
    assert "differs from the canonical reference in 1 of 2 matched scenarios" in python["detail"]
    assert {cells()[route]["state"] for route in routes if route != "python"} == {"pending"}   # the fixture does not count
    r_fixture = next(row for row in fixture["variants"] if row["bindingRoute"] == "r")
    r_fixture["bindingConformance"] = {"basis": STANDALONE_FIXTURE_BASIS, "outcome": "pass"}
    assert cells()["r"]["state"] == "pass"
    r_fixture.pop("bindingConformance")

    method["scenarios"][0]["variants"][0]["nativeCheck"] = "fail"          # a measured difference from C++ stays a failure
    assert cells()["python"]["state"] == "fail"
    method["scenarios"][0]["variants"][0]["nativeCheck"] = "pass"
    del method["scenarios"][0]["variants"][0]["nativeDelta"]               # a label without its measured delta is not evidence
    method["scenarios"][1]["variants"][0].pop("nativeDelta")
    assert cells()["python"]["state"] == "pending"
    for scenario in method["scenarios"][:2]:
        scenario["variants"][0]["nativeDelta"] = {"value": 0.0, "metric": "max. absolute error"}
    del method["scenarios"][0]["canonicalReferenceOperand"]                # C++ not compared with the reference here
    assert cells()["python"]["state"] == "pass"                            # the other exact scenario still qualifies
    del method["scenarios"][1]["canonicalReferenceOperand"]
    assert cells()["python"]["state"] == "pending"
    method["scenarios"][0]["canonicalReferenceOperand"] = method["scenarios"][1]["canonicalReferenceOperand"] = "reference"

    # Agreement with the C++ run qualifies the row even if it differs from the external reference.
    method["scenarios"][0]["variants"][0]["referenceCheck"] = "fail"
    method["scenarios"][1]["variants"][0]["referenceCheck"] = "pass"
    assert cells()["python"]["detail"].startswith("Binding versus the canonical reference or n4m C++")
    assert cells()["python"]["state"] == "pass"


def test_direct_binding_choice_is_made_per_row_so_one_comparison_cannot_hide_a_failure_on_another_dataset():
    from itertools import permutations

    from comparison_inventory import validation_inventory

    reference = {"name": "BEADS toolbox", "language": "Octave", "version": "2014-10-29"}
    delta = {"value": 0.0, "metric": "max. absolute error"}

    def scenario(identifier, cpp_check="pass", **row):
        binding = {"name": "python", "language": "Python", "implementationType": "binding", "bindingRoute": "python", **row}
        return {"id": f"live-spectral/test/{identifier}", "canonicalReferenceOperand": "reference", "reference": reference,
                "native": {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": cpp_check},
                "variants": [binding], "libraries": []}

    def python(*scenarios):
        method = {"name": "BEADS", "id": "test.beads", "family": "Baselines",
                  "canonicalReference": {"kind": "external", "measurement": reference},
                  "validation": {"category": "reproducible_reference", "status": "partial", "reason": "Reviewed."},
                  "scenarios": list(scenarios)}
        return validation_inventory({"methods": [method]})[1]["rows"][0]["cells"]["python"]

    on_reference = {"referenceCheck": "pass"}                          # compared with the canonical reference itself
    against_cpp = {"nativeCheck": "pass", "nativeDelta": delta}        # measured against the matched C++ run
    failing_cpp = {**against_cpp, "nativeCheck": "fail"}

    # A canonical comparison on one dataset and a failure against matched C++ on another: the failure stays,
    # whichever scenario comes first.
    for order in permutations([scenario("gaussian", **on_reference), scenario("uniform", **failing_cpp)]):
        cell = python(*order)
        assert cell["state"] == "fail" and "canonical reference or n4m C++" in cell["detail"]
    # The opposite mix: a failure against the canonical reference is not rescued by a matched C++ agreement elsewhere.
    for order in permutations([scenario("gaussian", referenceCheck="fail"), scenario("uniform", **against_cpp)]):
        assert python(*order)["state"] == "fail"
    # Both kinds measured and passing: one cell, both comparisons named, the C++ difference from the reference noted.
    cell = python(scenario("gaussian", **on_reference), scenario("uniform", cpp_check="fail", **against_cpp),
                  scenario("laplace", **against_cpp))
    assert cell["state"] == "pass" and cell["detail"].startswith("Binding versus the canonical reference or n4m C++")
    assert "differs from the canonical reference in 1 of 2 matched scenarios" in cell["detail"]
    # Only canonical comparisons, or only matched ones, keep their own wording.
    assert python(scenario("gaussian", **on_reference))["detail"].startswith("Binding versus the canonical reference ·")
    assert python(scenario("gaussian", **against_cpp))["detail"].startswith("Binding versus n4m C++ on the exact matched")

    # A pass against either operand qualifies this scenario, including when the external comparison is informational.
    assert python(scenario("gaussian", referenceCheck="fail", **against_cpp))["state"] == "pass"
    assert python(scenario("gaussian", referenceCheck="informational", **against_cpp))["state"] == "pass"
    assert python(scenario("gaussian", **on_reference, **failing_cpp))["state"] == "pass"
    assert python(scenario("gaussian", **on_reference, **failing_cpp))["detail"].startswith("Binding versus the canonical reference ·")
    # Without a measured delta, or outside a scenario that compared C++ with the reference, the fallback is not evidence.
    assert python(scenario("gaussian", **on_reference), scenario("uniform", nativeCheck="fail"))["state"] == "pass"
    unmatched = scenario("uniform", **failing_cpp)
    del unmatched["canonicalReferenceOperand"]
    assert python(scenario("gaussian", **on_reference), unmatched)["state"] == "pass"


def test_both_modes_publish_the_source_digest_that_the_runs_recorded_and_never_infer_one():
    from comparison_families import add_family_evidence
    from comparison_reference import attach_canonical_reference

    digest = "e4536acb5586e9874e17ad3254c4a5d278725669db4f8da84775ff83609cf8f5"
    versions = {"Octave": "10.3.0", "BEADS toolbox": "2014-10-29"}

    def direct(source=digest):
        operand = {"symbol": "BEADS toolbox.beads", "language": "Octave", "status": "measured", "version": "10.3.0",
                   "versions": versions, **({"source_sha256": source} if source else {})}
        cell = {"method": "test.beads", "scenario": {"id": "live/uniform", "inputs": {"X": {"shape": [2, 5]}}},
                "canonical_reference": "spectral_reference", "status": "pass",
                "operands": {"spectral_reference": operand, "python_roles": {"version": "1.6.0"}},
                "comparisons": [{"left": "python_roles", "right": "spectral_reference", "rtol": 0, "atol": 1e-6,
                                 "max_absolute_delta": 0.0, "status": "pass"}]}
        view = {"methods": [{"id": "test.beads", "scenarios": []}], "scenarioCount": 0}
        add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
        return view["methods"][0]

    sdk_reference = {"name": "Authors’ BEADS toolbox", "symbol": "BEADS toolbox.beads", "version": "2014-10-29",
                     "language": "Octave", "status": "measured"}
    sdk = {"reference": dict(sdk_reference), "native": {"name": "n4m (Python SDK)", "language": "Python",
                                                         "referenceCheck": "pass"}, "libraries": [], "variants": []}

    def measurement(method):
        attach_canonical_reference(method)
        return method["canonicalReference"]["measurement"]

    method = direct()
    method["pipelineScenarios"] = [sdk]
    shown = measurement(method)
    assert shown["sourceSha256"] == digest and shown["version"] == "2014-10-29" and shown["language"] == "Octave"
    assert "GNU Octave 10.3.0" in shown["note"]
    assert "sourceSha256" not in sdk["reference"]                 # an SDK archive that recorded no digest gains none

    assert "sourceSha256" not in measurement(dict(direct(source=None), pipelineScenarios=[dict(sdk)]))
    conflicting = direct()
    conflicting["scenarios"].append(dict(direct("0" * 64)["scenarios"][0], id="live/other"))
    assert "sourceSha256" not in measurement(dict(conflicting, pipelineScenarios=[dict(sdk)]))


def test_direct_reference_row_carries_the_source_digest_of_its_operand():
    from comparison_direct import _measurement

    operand = {"symbol": "BEADS toolbox.beads", "language": "Octave", "status": "measured",
               "versions": {"Octave": "10.3.0", "BEADS toolbox": "2014-10-29"}, "source_sha256": "ab" * 32}
    hardware = {"source": "unmeasured"}
    assert _measurement("spectral_reference", operand, {}, hardware)["sourceSha256"] == "ab" * 32
    assert "sourceSha256" not in _measurement("spectral_reference", {**operand, "source_sha256": None}, {}, hardware)


def test_native_reference_matrix_ignores_checks_against_a_python_primary():
    from comparison_inventory import _canonical_check

    cpp = {"language": "C++", "executionRoute": "native_c_abi"}
    python = {"language": "Python", "nativeCheck": "pass"}
    r = {"language": "R", "nativeCheck": "pass"}
    scenario = {"canonicalReferenceOperand": "native", "native": python, "variants": [cpp, r]}
    assert _canonical_check(scenario, r) is None

    scenario.update(native=cpp, variants=[python, r])
    assert _canonical_check(scenario, r) == "pass"



def test_shared_binding_case_requires_exact_fixture_and_operation():
    from comparison_bindings import add_binding_evidence

    method = {"id": "test.pls", "scenarios": []}
    receipt = {"schema_version": 1, "native": {"version": "1.6.0"},
               "routes": {route: {} for route in ("python", "r", "octave")},
               "cells": [{"method_id": method["id"], "route": route, "operation": op, "status": status,
                          "reference_case_sha256": digest} for route, op, status, digest in (
                              ("python", "fit", "baseline", "fixture-a"),
                              ("r", "fit", "pass", "fixture-a"),
                              ("r", "replay", "pass", "fixture-a"),
                              ("octave", "terminal_fit", "pass", "fixture-b"))]}
    run = {"version": "1.6.0", "symbols": ["n4m_estimator_fit"]}
    add_binding_evidence({"methods": [method], "scenarioCount": 0}, receipt,
                         {(method["id"], "fixture-a"): {"refit": run}})
    (case,) = method["scenarios"]
    assert case["native"]["executionRoute"] == "native_c_abi"
    assert case["status"] == "pass"
    assert case["variants"][0]["status"] == "measured"
    assert [row["nativeCheck"] for row in case["variants"]] == ["pass", "pass", "unavailable", "unavailable"]


def test_inventory_export_distinguishes_validation_profiles_from_compute_variants(tmp_path):
    import csv

    from comparison_inventory import write_validation_csv

    path = tmp_path / "validation.csv"
    row = {"variants": "portable, blas-on", "cells": {"variants": {"state": "pass"}}}
    write_validation_csv(path, [{"rows": [row]}])
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        (export,) = reader
    assert len(reader.fieldnames) == len(set(reader.fieldnames))
    assert export["validation_profiles"] == "portable, blas-on"
    assert export["variants"] == "pass"


def test_dedicated_binding_requires_a_measured_cpp_comparison_for_the_native_cell():
    from comparison_bindings import add_dedicated_evidence
    from comparison_inventory import validation_inventory

    method = _recipe_method("models.specialized.example")
    method["scenarios"].clear()
    view = {"methods": [method], "scenarioCount": 0}
    add_dedicated_evidence(view, {
        "native": {"revision": "41e567ab"},
        "inventory": [{"method_id": method["id"], "native_symbols": {"n4m_example": True}}],
        "cells": [
            {"method_id": method["id"], "route": "r", "status": "pass", "test": "r_example",
             "native_comparison": {"reference": "native_c_abi_same_build", "cases": 2, "max_absolute_difference": 0.0}},
            {"method_id": method["id"], "route": "js_wasm", "status": "pass", "test": "js_example"},
        ],
    })
    from comparison_reference import attach_canonical_reference

    attach_canonical_reference(method)
    cells = validation_inventory(view)[0]["rows"][0]["cells"]
    assert cells["r"]["state"] == "pass"
    assert cells["js_wasm"]["state"] == "pending"


def test_inventory_links_the_failing_sdk_scenario_without_changing_the_native_verdict():
    from comparison_inventory import validation_inventory

    method = {
        "name": "AirPLS", "id": "preprocessing.baselines.airpls", "family": "Baselines",
        "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Native passes."},
        "pipelineScenarios": [
            {"id": "wide", "status": "pass", "reference": {"name": "pybaselines"},
             "native": {"referenceCheck": "pass"}},
            {"id": "tall/normal", "status": "fail", "reference": {"name": "pybaselines"},
             "native": {"referenceCheck": "fail"}},
        ],
    }
    row, = validation_inventory({"methods": [method]})[1]["rows"]
    assert row["status_id"] == "validated"
    assert row["failed_scenarios"] == 0
    assert row["cells"]["n4a"]["state"] == "fail"
    assert row["sdk_failed_scenarios"] == 1
    assert row["sdk_first_failure"] == "./pipeline-replay.html?method=preprocessing.baselines.airpls&scenario=tall%2Fnormal"


def test_inventory_keeps_pass_beside_sdk_scientific_caveat():
    from comparison_inventory import validation_inventory

    reference = {"name": "sklearn"}
    method = {"name": "Grouped split", "id": "splitters.grouped", "family": "Splitters",
              "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Passed."},
              "pipelineScenarios": [{"reference": reference, "native": {"language": "Python", "referenceCheck": result}}
                                    for result in ("pass", "informational")]}
    row, = validation_inventory({"methods": [method]})[1]["rows"]
    for route in ("n4a", "sdk_reference"):
        assert row["cells"][route]["state"] == "pass"
        assert "1 additional comparison with scientific caveats" in row["cells"][route]["detail"]
    assert row["cells"]["sdk_python"]["state"] == "pass"


def test_complete_inventory_preserves_reference_metadata_and_marks_unused_routes():
    from comparison_inventory import validation_inventory

    reference = {"name": "pybaselines", "language": "Python", "version": "1.2.1",
                 "symbol": "pybaselines.Baseline.airpls"}
    method = {"name": "AirPLS", "id": "preprocessing.baselines.airpls", "family": "Baselines",
              "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Passed."},
              "canonicalReference": {"kind": "external", "measurement": reference}, "scenarios": []}
    matrix = {"errors": [], "methods": {method["id"]: {"complete": True, "scopes": [{"compute": {}}],
              "obligations": {"third_parties": {"python:pybaselines": {}}}}}}

    row, = validation_inventory({"methods": [method]}, matrix=matrix)[1]["rows"]

    assert row["reference_language"] == "Python"
    assert row["reference_version"] == "1.2.1"
    assert row["cells"]["sdk_third_party"]["state"] == "na"
    assert row["cells"]["sdk_variants"]["state"] == "na"


def test_inventory_uses_audited_third_party_results_and_preserves_cli_gaps():
    from comparison_inventory import validation_inventory

    reference = {"name": "pybaselines", "language": "Python", "version": "1.2.1",
                 "symbol": "pybaselines.Baseline.airpls"}
    method = {"name": "AirPLS", "id": "preprocessing.baselines.airpls", "family": "Baselines",
              "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Passed."},
              "canonicalReference": {"kind": "external", "measurement": reference}, "scenarios": []}
    comparison = {"status": "covered"}
    scope = {"compute": {}, "third_parties": {"python:pybaselines": comparison, "r:baseline": comparison}}
    audit = {"complete": True, "scopes": [scope]}
    report = {"errors": [], "methods": {method["id"]: audit}}

    def cells(gaps=()):
        row, = validation_inventory({"methods": [method]}, matrix=report, cli_gaps=gaps)[1]["rows"]
        return row["cells"]

    assert cells()["third_party"]["state"] == cells()["sdk_third_party"]["state"] == "pass"
    gap = {"kind": "third_party", "method": method["id"], "route": "r:baseline"}
    assert cells([gap])["third_party"]["state"] == "pending"
    assert cells([gap])["sdk_third_party"]["state"] == "pass"

    scope["third_parties"]["r:baseline"] = {"status": "documented_external_difference"}
    assert cells()["third_party"]["state"] == cells()["sdk_third_party"]["state"] == "caveat"

    scope["third_parties"]["r:baseline"] = {"status": "covered_not_declared"}
    assert cells()["third_party"]["state"] == "na"
    assert cells()["sdk_third_party"]["state"] == "pass"

    scope["third_parties"].pop("r:baseline")
    scope["third_party_calls"] = {"python:pybaselines": [("airpls", "1.2.1")]}
    assert cells()["sdk_third_party"]["state"] == "na"


def test_inventory_does_not_count_standalone_control_or_build_as_sdk_binding():
    from comparison_inventory import validation_inventory

    method = {"name": "Scaling", "id": "preprocessing.scaling", "family": "Scaling",
              "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Passed."},
              "pipelineScenarios": [{
                  "reference": {"name": "NumPy", "standaloneControl": True},
                  "native": {"language": "JavaScript", "referenceCheck": "pass"},
                  "variants": [{"language": "Python", "implementationType": "build", "nativeCheck": "pass"}],
              }]}
    row, = validation_inventory({"methods": [method]})[1]["rows"]
    assert row["cells"]["sdk_reference"]["state"] == "pending"
    assert row["cells"]["sdk_wasm"]["state"] == "pending"
    assert row["cells"]["sdk_python"]["state"] == "pending"
    assert row["cells"]["sdk_variants"]["state"] == "pass"


def test_catalog_status_refuses_a_stale_receipt_from_the_same_source(tmp_path, monkeypatch):
    import hashlib
    import json

    from comparison_site import load_qualification

    header = {"release_sha": "f" * 40, "source_dirty": False}
    predict = tmp_path / "predict-evidence-v1.json"
    predict.write_text(json.dumps({**header, "cells": []}))
    synthetic = tmp_path / "synthetic-registry-evidence-v1.json"
    initial = json.dumps({**header, "status": "incomplete", "cells": []})
    synthetic.write_text(initial)
    catalog = tmp_path / "catalog-execution-v1.json"
    catalog.write_text(json.dumps({**header, "artifacts": {
        predict.name: {"sha256": hashlib.sha256(predict.read_bytes()).hexdigest()},
        synthetic.name: {"sha256": hashlib.sha256(initial.encode()).hexdigest()},
    }}))
    assert catalog.name in load_qualification(predict)[1]
    synthetic.write_text(json.dumps({**header, "status": "complete", "cells": [{"outcome": "failure"}]}))
    with pytest.raises(ValueError, match="Catalog report does not match"):
        load_qualification(predict)
    monkeypatch.setenv("N4M_COMPARISON_PREVIEW", "1")
    assert catalog.name not in load_qualification(predict)[1]


def test_publication_requires_matching_catalog_and_coverage_reports():
    from comparison_site import REFERENCE_POLICY, qualification_passed

    catalog = {"status": "qualified"}
    coverage = {"errors": [], "missing_methods": []}
    companions = {"catalog-execution-v1.json": (catalog, None)}
    assert not qualification_passed(companions)
    companions["coverage-v1.json"] = (coverage, None)
    assert not qualification_passed(companions)
    catalog["reference_policy"] = REFERENCE_POLICY
    assert qualification_passed(companions)
    catalog["status"] = "incomplete"
    assert not qualification_passed(companions)
    catalog["status"] = "qualified"
    coverage["errors"].append("Variant execution failed")
    assert not qualification_passed(companions)


def test_registry_retains_a_numeric_diagnostic_without_claiming_equivalence():
    from comparison_registry import add_registry_evidence

    view = {"methods": [{"id": "test.mode", "documentation": "methods/mode.html", "scenarios": []}],
            "scenarioCount": 0}
    cell = {"method": "test", "catalog_id": "test.mode", "canonical_reference": "ref_r_pkg",
            "scenario": {"id": "test/synthetic", "rows": 96, "features": 24, "seed": 12},
            "status": "related_comparison", "operands": {
                "registry_pls4all": {"language": "Python", "build_slot": "dev-release", "requested_threads": 1, "status": "measured"},
                "ref_r_pkg": {"language": "R", "library": "pkg", "status": "measured"},
            }, "comparisons": [{
                "left": "registry_pls4all", "right": "ref_r_pkg", "status": "related_comparison",
                "value": 0.8, "metric": "jaccard_overlap", "direction": "higher_is_better",
                "tolerance": 1, "reason": "Distinct selection procedures",
            }]}
    add_registry_evidence(view, {"schema_version": 1, "cells": [cell]})
    scenario = view["methods"][0]["scenarios"][0]
    assert scenario["diagnosticReferenceName"] == "pkg"
    assert scenario["reference"] is None
    operand = scenario["variants"][0]
    assert operand["diagnosticCheck"] == "informational"
    assert operand["diagnosticDelta"]["value"] == 0.8
    assert "tolerance" not in operand["diagnosticDelta"]


def test_mb_pls_features_the_successful_r_holdout_and_keeps_other_profiles():
    from comparison_registry import add_registry_evidence

    view = {"methods": [{"id": "test.mode", "scenarios": [{"id": "registry"}]}], "scenarioCount": 1}
    native = {"language": "Python", "build_slot": "dev-release", "requested_threads": 1, "status": "measured"}
    donor = {"language": "R", "library": "multiblock", "status": "measured"}
    cell = {"method": "test", "catalog_id": "test.mode", "canonical_reference": "ref_r_multiblock",
            "operands": {"registry_pls4all": native, "ref_r_multiblock": donor}}
    cells = []
    for identifier, status in (("failed", "divergence"), ("held-out", "pass"), ("second-seed", "pass")):
        cells.append({
            **cell, "status": status, "scenario": {"id": identifier, "rows": 96, "features": 24, "seed": 12},
            "comparisons": [{"left": "registry_pls4all", "right": "ref_r_multiblock", "status": status,
                             "value": 0.1 if status == "divergence" else 0.0, "metric": "rmse_rel",
                             "tolerance": 1e-8}],
        })
    add_registry_evidence(view, {"schema_version": 1, "cells": cells}, featured_reference="ref_r_multiblock")
    scenarios = view["methods"][0]["scenarios"]
    assert [scenario["id"] for scenario in scenarios] == ["held-out", "registry", "failed", "second-seed"]
    assert scenarios[0]["reference"]["name"] == "multiblock"



def test_mb_pls_projects_same_input_native_bindings_scores_and_third_party_pairs(tmp_path):
    import numpy as np
    from comparison_registry import add_registry_evidence

    from benchmarks.cross_binding.qualify_predict import store_array

    methods = ["models.multiblock.mb_pls", "models.multiblock.mb_pls_standardized_simpls"]
    view = {"methods": [{"id": method, "scenarios": [{"id": "registry"}]} for method in methods],
            "scenarioCount": 2}
    outputs = {"native_c_abi": [1.0, 3.0], "native_blas": [1.0, 3.0], "rust_dynamic": [1.0, 3.0],
               "js_wasm": [1.0, 3.0], "ref_python_numpy": [1.0, 3.0], "ref_r_multiblock": [1.0, 3.1]}
    roles = {
        "native_c_abi": {"library": "libn4m portable", "language": "C++", "kind": "native"},
        "native_blas": {"library": "libn4m BLAS", "language": "C++", "kind": "native"},
        "rust_dynamic": {"library": "n4m", "language": "Rust", "kind": "pls4all_binding", "linkage": "dynamic"},
        "js_wasm": {"library": "@nirs4all/methods", "language": "JS/WASM", "kind": "pls4all_binding"},
        "ref_python_numpy": {"library": "NumPy", "language": "Python", "kind": "external"},
        "ref_r_multiblock": {"library": "multiblock", "language": "R", "kind": "external"},
    }
    inputs = []
    for method, canonical in zip(methods, ["ref_python_numpy", "ref_r_multiblock"], strict=True):
        operands = {
            key: {**role, "status": "measured", "version": "1.2.3",
                  "output": store_array(tmp_path, np.array(outputs[key])[:, None]),
                  "score": {"value": 0.25, "metric": "heldout_rmse", "unit": "synthetic target units"}}
            for key, role in roles.items()
        }
        operands["rust_dynamic"]["predict_symbol"] = "n4m_estimator_predict"
        measured_keys = ["native_c_abi", "native_blas", "rust_dynamic", "js_wasm"]
        references = [{"left": key, "right": canonical, "status": "pass", "value": 1e-14,
                        "metric": "rmse_rel", "tolerance": 1e-8} for key in measured_keys[:-1]]
        controls = [{"left": key, "right": "native_c_abi", "status": "pass", "value": 0.0,
                      "metric": "rmse_rel", "tolerance": 1e-8} for key in measured_keys[1:]]
        inputs.append({"method": method.rsplit(".", 1)[-1], "catalog_id": method, "operation": "fit_predict",
                       "canonical_reference": canonical, "scenario": {"id": "held-out", "rows": 80,
                                                                      "features": 61, "seed": 612},
                       "status": "pass", "operands": operands, "comparisons": references + controls})

    add_registry_evidence(view, {"schema_version": 1, "cells": inputs}, tmp_path,
                          featured_reference="ref_r_multiblock")
    assert view["scenarioCount"] == 4
    for method, expected in zip(view["methods"], ["NumPy", "multiblock"], strict=True):
        scenario, legacy = method["scenarios"]
        assert legacy["id"] == "registry"
        assert scenario["id"] == "held-out"
        assert scenario["native"]["name"] == "libn4m portable"
        assert scenario["native"]["referenceDelta"]["value"] == 1e-14
        assert scenario["reference"]["name"] == expected
        assert scenario["reference"]["score"]["value"] == 0.25
        variants = scenario["variants"]
        assert [row["implementationType"] for row in variants] == ["build", "binding", "binding"]
        assert [row["language"] for row in variants] == ["C++", "Rust", "JS/WASM"]
        assert variants[1]["name"] == "n4m (dynamic)"
        assert "n4m_estimator_predict" in variants[1]["note"]
        assert variants[1]["referenceCheck"] == "pass"
        assert variants[1]["nativeDelta"]["value"] == 0.0
        assert "referenceDelta" not in variants[2]  # No measured edge to the reference.
        assert len(scenario["libraries"]) == 1
        assert {(p["left"], p["right"]) for p in scenario["thirdPartyPairs"]} == {
            ("NumPy", "multiblock"), ("multiblock", "NumPy"),
        }


def test_registry_cpu_builds_keep_the_python_binding_label():
    from comparison_registry import add_registry_variants

    method = {"id": "example", "scenarios": []}
    view = {"methods": [method], "scenarioCount": 0}
    portable = {"language": "Python", "build_slot": "dev-release", "requested_threads": 1, "status": "measured"}
    operands = {"dev-release@1": portable, "blas-on@1": {**portable, "build_slot": "blas-on"}}
    reference = {"status": "measured", "language": "R"}
    edge = {"left": "blas-on@1", "status": "pass", "metric": "max_absolute_delta", "value": 0, "tolerance": 1e-12}
    cell = {"catalog_id": "example", "method": "test", "canonical_reference_operand": {"backend": "ref_r_pls", **reference},
            "canonical_reference_comparisons": [{**edge, "metric": "rmse_rel", "value": 1e-15, "tolerance": 1e-6}],
            "same_input_native_build_parity": [edge], "status": "pass", "operands": operands,
            "scenario": {"id": "fixed", "rows": 42, "features": 13}}
    add_registry_variants(view, {"native_baseline": "dev-release@1", "cells": [cell]})
    scenario = method["scenarios"][0]
    assert scenario["native"]["language"] == "Python"
    assert scenario["native"]["name"] == "Methods Python · Portable · 1 thread"
    assert scenario["variants"][0]["language"] == "Python"
    assert scenario["variants"][0]["nativeDelta"]["value"] == 0
    assert scenario["variants"][0]["referenceDelta"]["value"] == 1e-15


def test_timing_provenance_requires_local_or_labeled_historical_hardware(monkeypatch):
    from comparison_hardware import timing_hardware

    monkeypatch.setenv("N4M_TIMING_MACHINE", "Local calibration workstation")
    assert timing_hardware({"host": {"cpu_model": "Cloud VM", "measurement_source": "ci"}}) == {"source": "ci"}
    assert timing_hardware({"host": {}})["cpu"] == "Local calibration workstation"
    assert timing_hardware({"host": {"cpu_model": "Bench host", "measurement_source": "local"}})["source"] == "local"


def test_cpu_scaling_uses_all_samples_from_balanced_timing_blocks():
    from comparison_hardware import add_thread_scaling

    scenario = {"id": "pls-tall"}
    view = {"methods": [{"id": "pls", "scenarios": [scenario]}]}
    receipt = {"host": {"measurement_source": "local", "cpu_model": "Workstation"},
               "schema_version": 1, "build": {"library_revision": "revision"},
               "release_sha": "revision", "cells": [{
                   "catalog_id": "pls", "scenario": {"id": "pls-tall"},
                   "status": "pass", "output_comparison": {"status": "pass"},
                   "speedup_t1_over_t4": 2.0, "timings": {
                       "one_cpu": {"cpu_ids": [0], "raw_seconds": [[2., 4.], [8., 10.]],
                                   "median_seconds": 6.},
                       "four_cpus": {"cpu_ids": [0, 2, 4, 6], "openmp_worker_affinity_probe": [],
                                     "raw_seconds": [[1., 2.], [4., 5.]], "median_seconds": 3.},
                   },
               }]}
    add_thread_scaling(view, receipt)
    assert scenario["scaling"]["speedup"] == 2.
    assert scenario["scaling"]["fourCpuWorkersReported"] == 0
    receipt["cells"][0]["timings"]["one_cpu"]["median_seconds"] = 2.
    with pytest.raises(ValueError, match="Invalid CPU allocation or timing samples"):
        add_thread_scaling(view, receipt)


def test_spectral_cpu_compares_measured_outputs_to_the_matching_portable_run(tmp_path):
    import numpy as np
    from comparison_families import add_spectral_cpu_evidence

    from benchmarks.cross_binding.qualify_compute_variants import BASELINE, VARIANTS
    from benchmarks.cross_binding.qualify_predict import store_array
    from benchmarks.cross_binding.qualify_spectral_variants import ATOL, RTOL

    output = store_array(tmp_path, np.array([[1.0, 2.0]]))
    scenario = {"id": "test/case", "inputs": {}}
    operand = {"library_sha256": "portable", "library_version": "1.6.0",
               "symbol": "n4m_estimator_transform", "output": output}
    direct = {"method": "test", "operation": "fit_transform", "scenario": scenario,
              "operands": {BASELINE: operand}}
    cell = {**direct, "operands": {build: operand for build in VARIANTS},
            "comparisons": [
                {"left": build, "right": BASELINE, "output": "output",
                 "metric": "elementwise_allclose", "rtol": RTOL, "atol": ATOL,
                 "max_absolute_delta": 0.0, "status": "pass"}
                for build in VARIANTS if build != BASELINE
            ]}
    view_scenario = {"id": scenario["id"], "native": {"executionRoute": BASELINE}, "variants": []}
    view = {"methods": [{"id": "test", "scenarios": [view_scenario]}]}
    path = tmp_path / "spectral-cpu-variants-evidence-v1.json"
    add_spectral_cpu_evidence(view, {"cells": [cell]}, path, {"cells": [direct]})
    assert len(view_scenario["variants"]) == 3
    assert {row["nativeDelta"]["value"] for row in view_scenario["variants"]} == {0.0}

    cell["comparisons"][0]["max_absolute_delta"] = 0.5
    with pytest.raises(ValueError, match="does not replay"):
        add_spectral_cpu_evidence(view, {"cells": [cell]}, path, {"cells": [direct]})
    cell["scenario"] = {**scenario, "parameters": {"x": 1}}
    with pytest.raises(ValueError, match="no matching direct portable"):
        add_spectral_cpu_evidence(view, {"cells": [cell]}, path, {"cells": [direct]})


def _wrapped_scipy_methods(tmp_path, direct_version, *, execution_engine="dag-ml"):
    """A resampler whose direct runs call SciPy and whose SDK reference archive records the wrapper."""
    import json
    from zipfile import ZipFile

    from comparison_pipeline import _annotate_pipeline_references

    from benchmarks.cross_binding.tests.test_wrapped_reference import (
        RECIPE,
        RUNTIME,
        row,
    )

    root = tmp_path / "pipeline-preview"
    (root / "case").mkdir(parents=True)
    with ZipFile(root / "case" / "python-reference.n4a", "w") as archive:
        archive.writestr("recipe.json", json.dumps(RECIPE))
        archive.writestr("run.json", json.dumps({
            "runtime": {**RUNTIME, "execution_engine": execution_engine}
        }))
    native = {"language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}

    def direct(callable_, version=direct_version):
        reference = {"name": "SciPy", "language": "Python", "version": version, "symbol": f"scipy.interpolate.{callable_}"}
        return {"native": dict(native), "reference": reference, "variants": [], "libraries": []}

    cases = {"m": {"cases": [{"id": "c", "reference": "case/python-reference.n4a"}],
                   "scenarios": [{"id": "c", "reference": row(), "variants": [], "libraries": [],
                                  "native": dict(native)}]}}
    _annotate_pipeline_references(root.resolve(), cases)
    method = {"id": "m", "scenarios": [direct("interp1d"), direct("interp1d"), direct("CubicSpline")],
              "pipelineScenarios": cases["m"]["scenarios"]}
    return method


def test_sdk_resampler_reference_is_the_proven_scipy_callable_at_the_pinned_version_in_both_modes(tmp_path):
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding.wrapped_reference import CALLABLE, WRAPPER

    method = _wrapped_scipy_methods(tmp_path, "1.17.1")
    *interp, cubic = method["scenarios"]
    (pipeline,) = method["pipelineScenarios"]
    assert pipeline["reference"]["symbol"] == CALLABLE and WRAPPER in pipeline["reference"]["note"]

    attach_canonical_reference(method)

    measurement = method["canonicalReference"]["measurement"]
    assert (measurement["name"], measurement["language"], measurement["symbol"], measurement["version"]) == (
        "SciPy", "Python", CALLABLE, "1.17.1")
    assert "nirs4all" not in measurement["name"].casefold() + measurement["symbol"]
    assert all(scenario["canonicalReferenceOperand"] == "reference" for scenario in (*interp, pipeline))
    assert pipeline["reference"]["canonicalImplementation"] and not pipeline["reference"].get("referenceOtherVersion")
    # The alternative SciPy callable keeps its own identity and is not promoted to the canonical one.
    assert "canonicalReferenceOperand" not in cubic and not cubic["reference"].get("canonicalImplementation")
    assert cubic["reference"]["symbol"] == "scipy.interpolate.CubicSpline"


def test_sdk_resampler_reference_at_another_scipy_version_is_not_counted_as_canonical(tmp_path):
    from comparison_reference import attach_canonical_reference

    method = _wrapped_scipy_methods(tmp_path, "1.18.1")
    (pipeline,) = method["pipelineScenarios"]

    attach_canonical_reference(method)

    assert method["canonicalReference"]["measurement"]["version"] == "1.18.1"
    assert pipeline["reference"]["version"] == "1.17.1" and pipeline["reference"]["referenceOtherVersion"]
    assert "canonicalReferenceOperand" not in pipeline and not pipeline["reference"].get("canonicalImplementation")


def test_unproven_sdk_wrapper_keeps_its_sdk_identity_and_is_not_canonical(tmp_path):
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding.wrapped_reference import WRAPPER

    method = _wrapped_scipy_methods(tmp_path, "1.17.1", execution_engine="legacy")
    (pipeline,) = method["pipelineScenarios"]

    attach_canonical_reference(method)

    assert pipeline["reference"]["symbol"] == WRAPPER and "canonicalReferenceOperand" not in pipeline
    assert not pipeline["reference"].get("canonicalImplementation")


def _proven_numpy_methods(tmp_path, *, receipt, attested=False):
    """A derivative whose direct runs call numpy.diff and whose SDK reference archive ran an older NumPy.

    ``attested`` seals the archive with a run that recorded the numpy.diff call at the witness's NumPy.
    """
    import json

    from comparison_pipeline import _annotate_pipeline_references

    from benchmarks.cross_binding.tests import test_reference_identity_proof as proof

    root = proof._preview(tmp_path, runtime=proof.attested_runtime() if attested else None)
    out, *_ = proof._prove(tmp_path, root)
    case = proof._attach(root, out)
    if not receipt:
        case.pop("referenceIdentity")
    scenario = {"id": "case", "reference": {"name": "NumPy", "symbol": "numpy.diff", "version": "0.0.1-archived",
                                            "language": "Python", "status": "measured"},
                "variants": [], "libraries": [], "native": {"language": "C++", "executionRoute": "native_c_abi",
                                                            "referenceCheck": "pass"}}
    entries = {proof.METHOD: {"cases": [case], "scenarios": [scenario]}}
    _annotate_pipeline_references(root.resolve(), entries)

    def direct():
        reference = {"name": "numpy.diff", "language": "Python", "version": proof.NUMPY, "symbol": "numpy.diff"}
        return {"native": dict(scenario["native"]), "reference": reference, "variants": [], "libraries": []}

    json.dumps(entries)
    return {"id": proof.METHOD, "scenarios": [direct(), direct()], "pipelineScenarios": entries[proof.METHOD]["scenarios"]}


def test_sdk_reference_whose_run_attests_the_proven_callable_is_the_canonical_operand(tmp_path):
    from comparison_reference import attach_canonical_reference

    method = _proven_numpy_methods(tmp_path, receipt=True, attested=True)
    (pipeline,) = method["pipelineScenarios"]
    assert pipeline["reference"]["version"] != "0.0.1-archived"
    assert "reproduced exactly by numpy.diff" in pipeline["reference"]["note"]
    assert "executed by the archived run (numpy.diff ×1)" in pipeline["reference"]["note"]

    attach_canonical_reference(method)

    assert method["canonicalReference"]["measurement"]["symbol"] == "numpy.diff"
    assert pipeline["canonicalReferenceOperand"] == "reference" and pipeline["reference"]["canonicalImplementation"]
    assert not pipeline["reference"].get("referenceOtherVersion") and "identityWitness" not in pipeline["reference"]


def test_a_standalone_witness_without_an_attested_run_is_visible_but_not_the_canonical_operand(tmp_path):
    """The fresh call reproduced the sealed output exactly. The archive did not run it, so no canonical label is granted."""
    from comparison_reference import attach_canonical_reference

    method = _proven_numpy_methods(tmp_path, receipt=True)
    (pipeline,) = method["pipelineScenarios"]
    reference = pipeline["reference"]
    assert reference["version"] == "0.0.1-archived"
    assert reference["identityWitness"]["executedByArchive"] is False and reference["identityWitness"]["maxAbs"] == 0.0
    assert "Standalone witness, not executed by the archived run" in reference["note"]
    assert "attests no callable or package execution" in reference["note"]

    attach_canonical_reference(method)

    assert "canonicalReferenceOperand" not in pipeline and not reference.get("canonicalImplementation")
    assert reference["referenceOtherVersion"] and reference["identityWitness"]


def test_sdk_reference_without_an_identity_proof_stays_at_its_archived_version_and_is_not_canonical(tmp_path):
    from comparison_reference import attach_canonical_reference

    method = _proven_numpy_methods(tmp_path, receipt=False)
    (pipeline,) = method["pipelineScenarios"]

    attach_canonical_reference(method)

    assert pipeline["reference"]["version"] == "0.0.1-archived" and pipeline["reference"]["referenceOtherVersion"]
    assert "canonicalReferenceOperand" not in pipeline and not pipeline["reference"].get("canonicalImplementation")


# --- direct spectral cohort: the five hosts and the Python binding against the independent reference ---------------

SPECTRAL_HOSTS = ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
REFERENCE_RULE = {"metric": "elementwise_allclose", "output": "output", "rtol": 1e-10, "atol": 1e-11}
EXACT_RULE = {"metric": "elementwise_allclose", "output": "output", "rtol": 0, "atol": 0}


def spectral_runtime():
    return {
        "r": {"r": "4.3.3", "package_version": "1.6.0", "native_version": "1.6.0+abi.2.26.0"},
        "js-wasm": {"node": "v24.16.0", "package_version": "1.6.0+abi.2.26.0", "wasm_sha256": "39ea4c5b27f6485bea1e60e455e8cf49"},
        "octave": {"octave": "10.3.0", "package_version": "1.6.0+abi.2.26.0"},
        "rust-linked": {"version": "1.6.0+abi.2.26.0", "git_revision": "r1"},
        "rust-dynamic": {"version": "1.6.0+abi.2.26.0", "git_revision": "r1"},
    }


def spectral_cell(scenario="live-spectral/test.method/a/b", method="test.method", reference=("pass", 5e-13), hosts=None):
    """One cell of the cohort receipt: C++ against the reference, Python and the hosts on the same two edges."""
    hosts = hosts or {}
    cpp_status, cpp_delta = reference
    cell = {
        "method": method, "operation": "fit_transform", "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference", "scenario": {"id": scenario, "parameters": {"p": 1}, "inputs": {}},
        "operands": {"spectral_reference": {"symbol": "ref.call", "status": "measured"},
                     "native_c_abi": {"symbol": "n4m", "status": "measured"},
                     "python_roles": {"symbol": "n4m.roles", "status": "measured"}},
        "comparisons": [{"left": "native_c_abi", "right": "spectral_reference", **REFERENCE_RULE, "status": cpp_status,
                         "max_absolute_delta": cpp_delta},
                        {"left": "python_roles", "right": "native_c_abi", **EXACT_RULE, "status": "pass", "max_absolute_delta": 0.0},
                        {"left": "python_roles", "right": "spectral_reference", **REFERENCE_RULE, "status": cpp_status,
                         "max_absolute_delta": cpp_delta}],
        "bit_exact_vs_native": {}, "bit_identity_vs_native": {}, "binding_reference_status": {"python": cpp_status},
        "reference_status": cpp_status, "fresh_native_equals_recorded": True,
    }
    for route in SPECTRAL_HOSTS:
        host = {"identical": True, "ulp": 0, "native_delta": 0.0, "reference": reference, **hosts.get(route, {})}
        status, delta = host["reference"]
        cell["operands"][f"{route}_roles"] = {"symbol": f"{route} role", "status": "measured"}
        identity = {"identical": host["identical"], "entries": 100, "differing_entries": 0 if host["identical"] else 7,
                    "max_ulp": host["ulp"]}
        cell["bit_exact_vs_native"][route], cell["bit_identity_vs_native"][route] = host["identical"], identity
        cell["binding_reference_status"][route] = status
        cell["comparisons"] += [
            {"left": f"{route}_roles", "right": "native_c_abi", **EXACT_RULE,
             "status": "pass" if host["identical"] else "divergence", "max_absolute_delta": host["native_delta"]},
            {"left": f"{route}_roles", "right": "spectral_reference", **REFERENCE_RULE, "status": status,
             "max_absolute_delta": delta}]
    cell["status"] = "pass" if cpp_status == "pass" and all(
        cell["bit_exact_vs_native"][route] or cell["binding_reference_status"][route] == "pass"
        for route in SPECTRAL_HOSTS
    ) else "fail"
    return cell


def archived_of(*cells):
    """What the release gate admitted for these cells: the method and operation of each frozen scenario."""
    return {cell["scenario"]["id"]: {"method": cell["method"], "operation": cell["operation"]} for cell in cells}


def spectral_receipt(*cells):
    return {"revision": "r1", "native": {"version": "1.6.0+abi.2.26.0", "git_revision": "r1"},
            "source_archive": {"release_sha": "r1"}, "packages": {"rust_crate": "0.6.0"}, "hosts": spectral_runtime(),
            "harness": {"status": ""}, "cells": list(cells)}


def published_spectral_scenario(cell, **more):
    """The scenario the family receipt published for the cell: reference, C++ and the Python binding."""
    check = {"pass": "pass", "divergence": "fail"}[cell["reference_status"]]
    delta = {"value": cell["comparisons"][0]["max_absolute_delta"], "metric": "max. absolute error"}
    return {"id": cell["scenario"]["id"], "canonicalReferenceOperand": "reference", "libraries": [],
            "reference": {"name": "ref", "language": "R", "version": "1", "symbol": "ref.call", "status": "measured"},
            "native": {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": check,
                       "referenceDelta": delta},
            "variants": [{"name": "Methods Python · output", "language": "Python", "implementationType": "binding",
                          "bindingRoute": "python", "nativeCheck": "pass", "nativeDelta": {"value": 0.0, "metric": "max. absolute error"},
                          "note": "Elementwise allclose · rtol 0 · atol 0"}], **more}


def spectral_method(*scenarios, mid="test.method"):
    reference = {"name": "ref", "language": "R", "version": "1"}
    return {"name": "Test", "id": mid, "family": "Test", "canonicalReference": {"kind": "external", "measurement": reference},
            "validation": {"category": "reproducible_reference", "status": "validated", "reason": "Required checks passed."},
            "scenarios": list(scenarios)}


def test_the_hosts_join_the_frozen_scenario_with_a_bit_identity_check_and_their_own_reference_check():
    from comparison_matched_spectral import HOST_ROUTES, add_matched_direct_spectral

    # npm/WASM is four ulp from C++ and, measured on its own output, a different distance from the reference.
    cell = spectral_cell(hosts={"js_wasm": {"identical": False, "ulp": 4, "native_delta": 1.1e-13, "reference": ("pass", 4.8e-13)}})
    scenario = published_spectral_scenario(cell)
    method = spectral_method(scenario)
    view = {"methods": [method], "scenarioCount": 7}
    add_matched_direct_spectral(view, spectral_receipt(cell), archived_of(cell))
    assert view["scenarioCount"] == 7 and method["scenarios"] == [scenario]       # no scenario is created or counted twice
    python, *hosts = scenario["variants"]
    assert [row["bindingRoute"] for row in hosts] == list(HOST_ROUTES) == list(SPECTRAL_HOSTS)
    assert python["nativeCheck"] == "pass" and python["nativeDelta"]["value"] == 0.0          # what was published stays
    assert python["referenceCheck"] == "pass" and python["referenceDelta"]["value"] == 5e-13
    assert "rtol 1e-10 · atol 1e-11" in python["note"]
    exact = next(row for row in hosts if row["bindingRoute"] == "r")
    assert exact["implementationType"] == "binding" and not exact["primaryBinding"]
    # The shared table names a row by its symbol when it has one: the binding keeps the route name of the other
    # binding rows and carries the called symbol in its note.
    assert "symbol" not in exact and exact["implementationName"] == "Methods R" and "r role" in exact["note"]
    # The version is the binding package's, like the other binding rows; the library it loaded is in the note.
    assert exact["version"] == "1.6.0" and "libn4m 1.6.0+abi.2.26.0" in exact["note"]
    rust = next(row for row in hosts if row["bindingRoute"] == "rust_linked")
    assert rust["version"] == "0.6.0"
    assert (exact["nativeCheck"], exact["referenceCheck"]) == ("pass", "pass") and exact["bitIdentity"]["identical"]
    assert exact["nativeDelta"] == {"value": 0.0, "metric": "max. absolute error", "tolerance": 0}
    assert "R 4.3.3" in exact["note"] and "bit-identical to the C++ output" in exact["note"]
    near = next(row for row in hosts if row["bindingRoute"] == "js_wasm")
    # Bit identity stays a separate, failing fact at the exact tolerance; the verdict against the reference is its own.
    assert near["nativeCheck"] == "fail" and near["nativeDelta"] == {"value": 1.1e-13, "metric": "max. absolute error", "tolerance": 0}
    assert near["referenceCheck"] == "pass" and near["referenceDelta"]["value"] == 4.8e-13      # not the C++ value
    assert near["bitIdentity"] == {"identical": False, "entries": 100, "differing_entries": 7, "max_ulp": 4}
    assert "7 of 100 entries differ from the C++ output, by up to 4 ulp" in near["note"]
    assert "referenceDelta" in near and "tolerance" not in near["referenceDelta"]               # a relative rule has no single bound
    assert GAP_TEXT in scenario["basisNote"]


GAP_TEXT = "ran the generic fit and transform role on the exact arrays of this scenario"


def test_a_refused_host_is_a_row_without_a_verdict_and_an_unpublished_scenario_is_an_error():
    from comparison_matched_spectral import add_matched_direct_spectral

    cell = spectral_cell()
    cell["operands"]["octave_roles"] = {"symbol": "octave role", "status": "refused", "reason": "the MEX call refused the input"}
    cell["comparisons"] = [e for e in cell["comparisons"] if e["left"] != "octave_roles"]
    cell["bit_exact_vs_native"].pop("octave")
    cell["bit_identity_vs_native"].pop("octave")
    scenario = published_spectral_scenario(cell)
    add_matched_direct_spectral({"methods": [spectral_method(scenario)], "scenarioCount": 0}, spectral_receipt(cell), archived_of(cell))
    refused = next(row for row in scenario["variants"] if row.get("bindingRoute") == "octave")
    assert refused["nativeCheck"] == "unavailable" and "referenceCheck" not in refused and "nativeDelta" not in refused
    assert refused["note"] == "the MEX call refused the input"
    with pytest.raises(ValueError, match="not published"):
        add_matched_direct_spectral({"methods": [spectral_method()], "scenarioCount": 0}, spectral_receipt(cell),
                                    archived_of(cell))


def test_scenarios_of_a_run_method_that_no_host_ran_are_named_not_counted_as_covered():
    from comparison_matched_spectral import add_matched_direct_spectral

    ran = spectral_cell()
    other = spectral_cell(scenario="live-spectral/test.method/a/mask")
    published = [published_spectral_scenario(ran), published_spectral_scenario(other)]
    stranger = published_spectral_scenario(spectral_cell(scenario="live-spectral/other.method/a/b", method="other.method"))
    archived = {ran["scenario"]["id"]: {"method": "test.method", "operation": "fit_transform"},
                other["scenario"]["id"]: {"method": "test.method", "operation": "get_mask"},
                stranger["id"]: {"method": "other.method", "operation": "get_mask"}}
    view = {"methods": [spectral_method(*published), spectral_method(stranger, mid="other.method")], "scenarioCount": 0}
    add_matched_direct_spectral(view, spectral_receipt(ran), archived)
    assert "bindingGaps" not in published[0]
    assert set(published[1]["bindingGaps"]) == set(SPECTRAL_HOSTS)
    assert "get_mask operation is outside" in published[1]["bindingGaps"]["r"]
    assert "bindingGaps" not in stranger                     # a method the cohort never touched has no host rows to qualify


def beads_cell(**changes):
    """The documented uniform BEADS cell as the frozen receipt records it, for the exact-configuration recognizer."""
    from benchmarks.cross_binding import validation_limits as limits

    cell = {"method": limits.BEADS_ID, "status": "fail", "canonical_reference": "spectral_reference",
            "scenario": {"id": limits.BEADS_NATIVE_SCENARIO, "parameters": dict(limits.BEADS_PARAMS),
                         "inputs": {"X": {"sha256": limits.BEADS_INPUT_SHA256["uniform"]}}},
            "operands": {"spectral_reference": {"symbol": "BEADS toolbox.beads", "status": "measured",
                                                "source_sha256": limits.BEADS_TOOLBOX_SHA256,
                                                "versions": dict(limits.BEADS_REFERENCE_VERSIONS)}},
            "comparisons": [{"left": "native_c_abi", "right": "spectral_reference", "output": "output", "rtol": 1e-7,
                             "atol": 1e-6, "status": "divergence", "max_absolute_delta": 1.3e-3}]}
    return {**cell, **changes}


def beads_projection(hosts=None, **archived_changes):
    from comparison_matched_spectral import add_matched_direct_spectral

    from benchmarks.cross_binding import validation_limits as limits

    cell = spectral_cell(scenario=limits.BEADS_NATIVE_SCENARIO, method=limits.BEADS_ID, reference=("divergence", 1.3e-3), hosts=hosts)
    scenario = published_spectral_scenario(cell, reviewedLimit=limits.BEADS_LIMIT_NOTE)
    method = spectral_method(scenario, mid=limits.BEADS_ID)
    add_matched_direct_spectral({"methods": [method], "scenarioCount": 0}, spectral_receipt(cell),
                                {limits.BEADS_NATIVE_SCENARIO: beads_cell(**archived_changes)})
    return method, scenario


def test_the_reviewed_limit_marks_only_bit_identical_bindings_that_repeat_the_measured_failure():
    from benchmarks.cross_binding import validation_limits as limits

    _method, scenario = beads_projection()
    rows = [row for row in scenario["variants"]]
    assert {row["bindingRoute"] for row in rows} == {"python", *SPECTRAL_HOSTS}
    for row in rows:
        assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] == 1.3e-3      # the failure is kept
        assert row["reviewedReferenceLimit"] == limits.BEADS_LIMIT_NOTE
    # A host that is not bit-identical to the failing C++ run, or measures another delta, or passes, gets no pointer.
    _method, scenario = beads_projection(hosts={
        "r": {"identical": False, "ulp": 2, "native_delta": 3e-16, "reference": ("divergence", 1.3e-3)},
        "octave": {"reference": ("divergence", 1.31e-3)},
        "rust_linked": {"reference": ("pass", 1e-7)}})
    marked = {row["bindingRoute"] for row in scenario["variants"] if "reviewedReferenceLimit" in row}
    assert marked == {"python", "js_wasm", "rust_dynamic"}
    # Another documented configuration (input, parameters, toolbox, tolerance) is never recognized.
    for change in ({"scenario": {**beads_cell()["scenario"], "parameters": {"lam_0": 0.2}}},
                   {"status": "pass"}, {"method": "preprocessing.baselines.airpls"}):
        _, scenario = beads_projection(**change)
        assert not any("reviewedReferenceLimit" in row for row in scenario["variants"])
        assert all(row["referenceCheck"] == "fail" for row in scenario["variants"])


def binding_cells(*scenarios):
    from comparison_inventory import BINDING_VALIDATION_ROUTES, validation_inventory

    method = spectral_method(*scenarios)
    method["validation"] = {"category": "reproducible_reference", "status": "partial", "reason": "Reviewed."}
    cells = validation_inventory({"methods": [method]})[1]["rows"][0]["cells"]
    return {route: cells[route] for route, _, _ in BINDING_VALIDATION_ROUTES}


def test_a_failing_binding_cell_reads_partial_only_through_the_reviewed_limit_of_every_failing_row():
    from comparison_matched_spectral import add_matched_direct_spectral

    from benchmarks.cross_binding import validation_limits as limits

    passing = spectral_cell(scenario="live-spectral/beads/gaussian", method=limits.BEADS_ID)
    uniform = spectral_cell(scenario=limits.BEADS_NATIVE_SCENARIO, method=limits.BEADS_ID, reference=("divergence", 1.3e-3))
    scenarios = [published_spectral_scenario(passing), published_spectral_scenario(uniform, reviewedLimit=limits.BEADS_LIMIT_NOTE)]
    receipt = spectral_receipt(passing, uniform)
    add_matched_direct_spectral({"methods": [spectral_method(*scenarios, mid=limits.BEADS_ID)], "scenarioCount": 0}, receipt,
                                {**archived_of(passing), uniform["scenario"]["id"]: beads_cell()})
    cells = binding_cells(*scenarios)
    assert {cells[route]["state"] for route in ("python", *SPECTRAL_HOSTS)} == {"pass"}
    assert "n4m C++ differs from the canonical reference" in cells["r"]["detail"]

    # Each guard on its own: the cell is a failure again, and only the cells that lose their pointer.
    wasm = scenarios[1]["variants"][2]
    assert wasm["bindingRoute"] == "js_wasm"
    del wasm["nativeDelta"]
    marker = wasm.pop("reviewedReferenceLimit")
    assert {route: cell["state"] for route, cell in binding_cells(*scenarios).items() if cell["state"] == "fail"} == {"js_wasm": "fail"}
    wasm["reviewedReferenceLimit"] = marker + " (another limit)"
    assert binding_cells(*scenarios)["js_wasm"]["state"] == "fail"
    wasm["reviewedReferenceLimit"] = marker
    assert binding_cells(*scenarios)["js_wasm"]["state"] == "partial"
    del scenarios[1]["reviewedLimit"]                    # the release gate recognized no reviewed limit for the scenario
    assert binding_cells(*scenarios)["js_wasm"]["state"] == "fail"
    assert binding_cells(*scenarios)["r"]["state"] == "pass"
    scenarios[1]["reviewedLimit"] = limits.BEADS_LIMIT_NOTE
    scenarios[0]["variants"][1]["referenceCheck"] = "pass"
    scenarios[1]["variants"][1]["referenceCheck"] = "fail"
    del scenarios[1]["variants"][1]["nativeDelta"]
    del scenarios[1]["variants"][1]["reviewedReferenceLimit"]
    assert binding_cells(*scenarios)["r"]["state"] == "fail"
    # Nothing is rescued without another passing comparison: a lone failing scenario stays a failure.
    only = [scenarios[1]]
    scenarios[1]["variants"][1]["reviewedReferenceLimit"] = limits.BEADS_LIMIT_NOTE
    assert binding_cells(*only)["r"]["state"] == "fail"


def test_a_binding_that_agrees_with_the_reference_is_validated_although_it_is_not_bit_identical_to_cpp():
    from comparison_matched_spectral import add_matched_direct_spectral

    near = {"identical": False, "ulp": 4, "native_delta": 1.1e-13, "reference": ("pass", 4.8e-13)}
    cell = spectral_cell(hosts={"js_wasm": near})
    scenario = published_spectral_scenario(cell)
    add_matched_direct_spectral({"methods": [spectral_method(scenario)], "scenarioCount": 0}, spectral_receipt(cell), archived_of(cell))
    cells = binding_cells(scenario)
    assert {route: cells[route]["state"] for route in ("python", *SPECTRAL_HOSTS)} == {route: "pass" for route in ("python", *SPECTRAL_HOSTS)}
    assert cells["js_wasm"]["detail"].startswith("Binding versus the canonical reference ·")
    # This binding exceeds both the external rule and the exact C++ binding rule.
    wasm = next(row for row in scenario["variants"] if row.get("bindingRoute") == "js_wasm")
    wasm["referenceCheck"] = "fail"
    assert binding_cells(scenario)["js_wasm"]["state"] == "fail"
    assert binding_cells(scenario)["r"]["state"] == "pass"


def test_a_binding_without_a_run_on_part_of_the_method_says_so_and_a_route_without_rows_stays_pending():
    from comparison_matched_spectral import add_matched_direct_spectral

    ran = spectral_cell()
    gap = spectral_cell(scenario="live-spectral/test.method/a/mask")
    scenarios = [published_spectral_scenario(ran), published_spectral_scenario(gap)]
    add_matched_direct_spectral({"methods": [spectral_method(*scenarios)], "scenarioCount": 0}, spectral_receipt(ran),
                                {**archived_of(ran), gap["scenario"]["id"]: {"method": "test.method", "operation": "get_mask"}})
    cells = binding_cells(*scenarios)
    assert cells["r"]["state"] == "pass" and "1 further direct scenario has no run of this binding" in cells["r"]["detail"]
    assert "get_mask operation is outside" in cells["r"]["detail"]
    assert "further direct" not in cells["python"]["detail"]                      # the Python binding ran on both
    nothing = spectral_method(published_spectral_scenario(spectral_cell(scenario="live-spectral/x/a")))
    from comparison_inventory import validation_inventory
    assert validation_inventory({"methods": [nothing]})[1]["rows"][0]["cells"]["r"]["state"] == "pending"


def direct_spectral_receipt_dir(tmp_path, reference_shift=0.0, outputs=None):
    """A receipt directory as the cohort writes it, over a one-scenario archive, and the companions the site loads it with."""
    import json

    import numpy as np

    from benchmarks.cross_binding import run_matched_direct_spectral_hosts as cohort
    from benchmarks.cross_binding.run_matched_diagnostic_hosts import store

    archive, out = tmp_path / "archive", tmp_path / "run"
    archive.mkdir()
    out.mkdir()
    x = np.arange(12.0).reshape(3, 4)
    native = (x + 1) * 2
    operand = lambda values, **more: {"language": "Python", "status": "measured", "output": store(archive, values), **more}
    library = tmp_path / "libn4m.so"
    library.write_bytes(b"library")
    sha = hashlib.sha256(b"library").hexdigest()
    cell = {
        "method": "preprocessing.scaling.demo", "operation": "fit_transform", "source_kind": "independent_reference",
        "canonical_reference": "spectral_reference", "profile_id": "live_spectral_v1/demo",
        "scenario": {"id": "live-spectral/preprocessing.scaling.demo/a/b", "parameters": {"scale": 2.0},
                     "inputs": {"X": store(archive, x)}, "seed": 1},
        "operands": {
            "spectral_reference": operand(native + reference_shift, symbol="reference.demo", version="1.0", language="R"),
            "native_c_abi": operand(native, symbol="n4m", language="C++", library_sha256=sha, library_revision="r1"),
            "python_roles": operand(native, symbol="n4m.roles")},
        "comparisons": [
            {"left": "native_c_abi", "right": "spectral_reference", "output": "output", "metric": "elementwise_allclose",
             "rtol": 0, "atol": 1e-6, "status": "pass"},
            {"left": "python_roles", "right": "native_c_abi", "output": "output", "metric": "elementwise_allclose",
             "rtol": 0, "atol": 0, "status": "pass"}],
        "status": "pass"}
    prepared = {"record": {
        "files_sha256": {"X": hashlib.sha256(cohort.raw(x)).hexdigest()}, "shapes": {"X": [3, 4]}, "control": None,
        "perturbed": None, "layout": cohort.LAYOUT, "parameters_sha256": cohort.digest_of(cell["scenario"]["parameters"]),
        "request_parameters_sha256": cohort.digest_of([])}}
    runtimes = {family: spectral_runtime()[family] for family in cohort.ROUTES.values()}
    values = outputs or {route: native.copy() for route in cohort.ROUTES}
    built = cohort.build_cell(out, archive, cell, native, values, prepared, {}, runtimes, {})
    receipt = {"schema": cohort.SCHEMA, "mode": cohort.MODE, "role": cohort.ROLE, "profile": cohort.PROFILE, "revision": "r1",
               "negative_control": None, "source_archive": {"release_sha": "r1", "path": str(archive), "sha256": "0" * 64},
               "native": {"path": str(library), "sha256": sha, "git_revision": "r1", "version": "1.6.0+abi.2.26.0"},
               "packages": {"rust_crate": "0.6.0"}, "hosts": spectral_runtime(), "executables": {},
               "harness": {"status": ""}, "cells": [built], "summary": {"routes": list(cohort.ROUTES)}}
    (out / cohort.ARTIFACT).write_text(json.dumps(receipt))
    family = tmp_path / "family-evidence-v1.json"
    family.write_text(json.dumps({"cells": [cell]}))
    coverage = {"family_reference_check": {"sha256": hashlib.sha256(family.read_bytes()).hexdigest(),
                                           "direct_reference_scenario_ids": [cell["scenario"]["id"]]}}
    companions = {"coverage-v1.json": (coverage, tmp_path / "coverage-v1.json"),
                  "family-evidence-v1.json": (json.loads(family.read_text()), family)}
    return out, receipt, companions, cell


def test_the_site_loads_a_direct_spectral_receipt_only_when_every_claim_replays(tmp_path):
    import json

    from comparison_matched_spectral import (
        MATCHED_DIRECT_SPECTRAL,
        load_matched_direct_spectral,
    )

    from benchmarks.cross_binding import run_matched_direct_spectral_hosts as cohort

    assert MATCHED_DIRECT_SPECTRAL == cohort.ARTIFACT
    out, receipt, companions, _cell = direct_spectral_receipt_dir(tmp_path)
    loaded, path = load_matched_direct_spectral(out, "r1", companions)
    assert path == out / cohort.ARTIFACT and loaded["cells"][0]["binding_status"] == "exact"

    def refuses(change, message, companions=companions):
        changed = json.loads(json.dumps(receipt))
        change(changed)
        (out / cohort.ARTIFACT).write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            load_matched_direct_spectral(out, "r1", companions)
        (out / cohort.ARTIFACT).write_text(json.dumps(receipt))

    refuses(lambda r: r.update(revision="r2"), "different source revision")
    refuses(lambda r: r["native"].update(git_revision="r2"), "different source revision")
    refuses(lambda r: r["harness"].update(status=" M benchmarks/x.py"), "clean harness")
    refuses(lambda r: r["cells"][0].update(fresh_native_equals_recorded=False), "clean harness")
    refuses(lambda r: r.update(negative_control="reverse-rows"), "negative control")
    refuses(lambda r: r["cells"][0]["comparisons"][-1].update(max_absolute_delta=0.5), "does not replay")
    refuses(lambda r: r["cells"][0]["inputs"]["files_sha256"].update(X="0" * 64), "bytes the hosts received")
    refuses(lambda r: r["cells"][0]["operands"]["spectral_reference"].update(version="9.9"), "reference identity")
    refuses(lambda r: r["hosts"]["js-wasm"].update(package_version="1.5.2+abi.2.20.0"), "loaded library version")
    refuses(lambda r: r["hosts"]["rust-linked"].update(git_revision="r0"), "library revision")
    # The archive is the authority: a family receipt that changed after the gate admitted it, or a scenario it did not
    # admit, or a cell whose recorded rule is not the archived one, is refused.
    changed_family = json.loads(json.dumps(companions["family-evidence-v1.json"][0]))
    changed_family["cells"][0]["comparisons"][0]["atol"] = 1e-3
    path = companions["family-evidence-v1.json"][1]
    stale = {**companions, "coverage-v1.json": ({"family_reference_check": {**companions["coverage-v1.json"][0]["family_reference_check"],
                                                                           "sha256": "0" * 64}}, path)}
    refuses(lambda r: None, "admitted", stale)
    unadmitted = {**companions, "coverage-v1.json": ({"family_reference_check": {
        **companions["coverage-v1.json"][0]["family_reference_check"], "direct_reference_scenario_ids": []}}, path)}
    refuses(lambda r: None, "scenario differs", unadmitted)
    relaxed = {**companions, "family-evidence-v1.json": (changed_family, path)}
    refuses(lambda r: None, "rule the archive recorded|archived cell digest", relaxed)


def test_the_site_reads_the_direct_spectral_receipt_next_to_the_prediction_evidence(tmp_path, monkeypatch):
    import json

    import comparison_site

    base = {"release_sha": "a" * 40, "source_dirty": False}
    predict = tmp_path / "predict-evidence-v1.json"
    predict.write_text(json.dumps(base))
    folder = tmp_path / "matched-direct-spectral-hosts"
    folder.mkdir()
    (folder / comparison_site.MATCHED_DIRECT_SPECTRAL).write_text("{}")
    with pytest.raises(ValueError, match="needs the coverage and catalog reports"):
        comparison_site.load_qualification(predict)
    calls = []
    monkeypatch.setattr(comparison_site, "load_matched_direct_spectral",
                        lambda directory, revision, companions: calls.append((directory, revision)) or ({"cells": []}, directory))
    (tmp_path / "coverage-v1.json").write_text(json.dumps({**base, "family_reference_check": {}}))
    recorded = {"predict-evidence-v1.json": {"sha256": hashlib.sha256(predict.read_bytes()).hexdigest()}}
    (tmp_path / "catalog-execution-v1.json").write_text(json.dumps({**base, "artifacts": recorded}))
    _evidence, companions = comparison_site.load_qualification(predict)
    assert calls == [(folder, "a" * 40)] and comparison_site.MATCHED_DIRECT_SPECTRAL in companions


def test_the_protocol_names_the_binding_that_is_not_bit_identical_and_its_verdict_against_the_reference():
    from comparison_matched_spectral import matched_direct_spectral_protocols
    from method_parity_protocols import protocol_sections

    near = {"js_wasm": {"identical": False, "ulp": 4, "native_delta": 1.1e-13, "reference": ("pass", 4.8e-13)}}
    cell, bad = spectral_cell(hosts=near), spectral_cell(scenario="live-spectral/test.method/a/c", reference=("divergence", 1e-3))
    receipt = spectral_receipt(cell, bad)
    protocols = matched_direct_spectral_protocols(receipt)
    ok, failed = protocols["cells"]
    assert ok["status"] == "pass" and failed["status"] == "fail"             # the recorded divergence stays a failure
    assert ok["route_limits"] == [
        "Methods npm / WASM: 7 of 100 entries differ from the C++ output, by up to 4 ulp; against the reference pass"
    ]
    assert protocols["source_dirty"] is False and protocols["release_sha"] == "r1"
    sections = protocol_sections({"matched-direct-spectral-hosts-v1.json": protocols}, link_source=False)
    html = "".join(sections["test.method"])
    assert "Direct binding spectral tests" in html and "run_matched_direct_spectral_hosts.py" in html
    assert "4 ulp" in html and "live-spectral/test.method/a/c" in html


def _latent_twin(tmp_path, method):
    """A matched twin scope as the staged index states it, with the direct C++ receipt behind its CLI row."""
    import json
    from zipfile import ZipFile

    from benchmarks.cross_binding.latent_reference_scope import SCOPES
    from benchmarks.cross_binding.tests.test_latent_reference_scope import recipe, row

    inputs = {"x_train": "training", "y_train": "target", "x_eval": "held-out"}
    runtime = {"sdk": "nirs4all", "effective_input_sha256": inputs}
    (tmp_path / method / "twin").mkdir(parents=True)
    with ZipFile(tmp_path / method / "twin" / "reference.n4a", "w") as archive:
        archive.writestr("run.json", json.dumps({"runtime": runtime}))
        archive.writestr("recipe.json", json.dumps(recipe(method)))
    # The standalone C++ operation and the R program differ by one unit in the last place of a held-out value.
    delta = 2.0 ** -50
    cpp = {"id": "cli-cpp-dev-release", "role": "direct", "mode": "out-n4a",
           "recipe": {"language": "C++", "pipeline": [{"operator": "n4m_estimator_predict", "method": method,
                                                        "params": {"n_components": 1}}]},
           "runtime": {"library": "Portable libn4m", "library_revision": "candidate", "library_version": "1.6.0",
                       "build_profile": "dev-release", "effective_input_sha256": inputs},
           "outputs": [{"name": "prediction", "sample_ids": ["test:1"], "values": [[2.0 + delta]]}]}
    live = {"id": "live", "role": "reference", "mode": "out-n4a", "runtime": runtime,
            "recipe": {"language": "Python", "pipeline": [{"operator": SCOPES[method].adapter, "params": {"n_components": 1}}]},
            "outputs": [{"name": "prediction", "sample_ids": ["test:1"], "values": [[2.0]]}]}
    sdk = {"id": "sdk", "archive": "twin/reference.n4a", "runtime": runtime}
    direct = {"comparison_kind": "direct_vs_live_reference", "metric": "max_abs", "left": cpp["id"],
              "right": live["id"], "value": delta, "tolerance": 1e-8, "status": "pass"}
    pair = {"comparison_kind": "sdk_reference_vs_live_reference", "left": sdk["id"], "right": live["id"]}
    (tmp_path / "receipt.json").write_text(json.dumps({"case": {"id": "twin", "runs": [cpp, live, sdk],
                                                                 "comparisons": [direct, pair]}}), encoding="utf-8")
    case = {"id": "twin", "kind": "prediction", "language": "Python", "label": "Held-out prediction",
            "reference": f"{method}/twin/reference.n4a", "matchedReceipt": "receipt.json",
            "directControls": {"comparisons": [direct]}}
    observed = {"metric": "Relative RMSE", "value": 1.4e-15, "tolerance": 1e-8}
    scenario = {"id": "twin", "reference": row(), "variants": [], "libraries": [],
                "native": {"name": "n4m (Python SDK)", "language": "Python", "version": "1.6.0", "status": "measured",
                           "referenceCheck": "pass", "referenceDelta": dict(observed)}}
    return case, scenario, observed, delta


@pytest.mark.parametrize("category", ["original", "reproducible_reference"])
@pytest.mark.parametrize("method", ["models.multiblock.mir_pls", "models.sparse.fused_sparse_pls", "models.pls.kernel"])
def test_a_matching_latent_r_program_is_a_passing_adapted_comparison_beside_the_canonical_cpp_in_both_modes(
        tmp_path, method, category):
    import copy

    from comparison_pipeline import _annotate_pipeline_references
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding.latent_reference_scope import SCOPES

    case, twin, observed, delta = _latent_twin(tmp_path, method)
    cpp_check = {"name": "n4m (Python SDK)", "language": "Python", "status": "measured", "referenceCheck": "pass"}
    # n4a mode: the canonical comparison runs the C++ operation as the pipeline reference.
    base = {"id": "base", "libraries": [], "variants": [], "native": dict(cpp_check),
            "reference": {"name": "n4m", "language": "C++", "symbol": method, "version": "1.6.0", "status": "measured",
                          "executionRoute": "native_c_abi"}}
    # CLI mode: the canonical comparison is the standalone C++ run against an analytical control.
    cli_base = {"id": "cli/base", "libraries": [], "variants": [],
                "native": {"name": "n4m", "language": "C++", "version": "1.6.0", "executionRoute": "native_c_abi",
                           "referenceCheck": "pass"},
                "reference": {"name": "NumPy", "language": "Python", "version": "2.4.6", "symbol": "EqualBlockMBPLS",
                              "analyticalControl": True}}

    # The CLI row is projected from the receipt of the direct C++ call, then marked like the SDK row.
    (cli_twin,) = _annotate_pipeline_references(tmp_path, {method: {"cases": [case], "scenarios": [twin]}},
                                                "candidate")[method]
    described = {"id": method, "scenarios": [cli_base, cli_twin], "pipelineScenarios": [base, twin],
                 "validation": {"category": category}}
    # A copy keeps the marks to prove below that they, and nothing else, keep the C++ implementation canonical.
    without_the_flag = copy.deepcopy(described)
    attach_canonical_reference(described)

    canonical = described["canonicalReference"]
    assert canonical["kind"] == "native" and (canonical["measurement"]["name"], canonical["measurement"]["language"]) == ("n4m", "C++")
    assert base["canonicalReferenceOperand"] == "reference" and cli_base["canonicalReferenceOperand"] == "native"

    for mode, scenario, measured in (("n4a", twin, observed), ("CLI", cli_twin, {**observed, "value": delta})):
        reference = scenario["reference"]
        # The adapted R program says what it is and cannot be canonical, but it is not a divergence: no warning.
        assert reference["implementationScope"] == "adapted-primitive", mode
        assert reference["adaptedPolicy"] == SCOPES[method].adapter, mode
        assert reference["canonicalEligible"] is False and "canonicalImplementation" not in reference, mode
        assert "externalWarning" not in reference, mode
        assert "canonical reference is the portable n4m C++ implementation" in reference["note"], mode
        # The comparison stays a passing measured row with its observed delta.
        assert scenario["native"]["referenceCheck"] == "pass" and scenario["native"]["referenceDelta"]["value"] == measured["value"], mode
        assert scenario.get("canonicalReferenceOperand") != "reference", mode
    assert cli_twin["native"]["referenceDelta"] == {"metric": "Maximum absolute error", "value": delta, "tolerance": 1e-8}
    assert twin["native"]["referenceDelta"] == observed

    if category == "reproducible_reference":
        # Without the exclusion the same measured row would be a named external implementation and displace the C++ one.
        for scenario in (*without_the_flag["scenarios"], *without_the_flag["pipelineScenarios"]):
            scenario["reference"].pop("canonicalEligible", None)
        attach_canonical_reference(without_the_flag)
        assert without_the_flag["canonicalReference"]["kind"] == "external"


def test_only_the_latent_exclusion_removes_an_adapted_row_from_canonical_eligibility():
    from comparison_reference import _named_implementation

    # The hosted selector's canonical R row is an adapted primitive too; it stays an eligible named implementation.
    hosted = {"name": "pls", "language": "R", "version": "2.8.5", "symbol": "_BackwardPlsReference",
              "implementationScope": "adapted-primitive", "adaptedPolicy": "_BackwardPlsReference"}
    assert _named_implementation(hosted)
    assert not _named_implementation({**hosted, "canonicalEligible": False})
    # A measured divergence is a different fact and is still published by the warning.
    assert not _named_implementation({**hosted, "externalWarning": True})
    assert _named_implementation({**hosted, "canonicalEligible": True})


# --- SDK recipes: one explicitly declared method publishes a recipe in place of a native canonical reference -------------


def _recipe_method(method_id="models.ensembles.moment_stack", category="original"):
    native = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "symbol": method_id}
    cli = {"id": "direct", "reference": native, "native": native, "libraries": [], "variants": [{**native, "implementationType": "build"}]}
    sdk = {"id": "sdk", "reference": {"name": "Control", "language": "Python"}, "native": {"name": "n4m", "language": "Python"},
           "libraries": [], "variants": []}
    return {"id": method_id, "name": "moment stack", "family": "models", "validation": {
        "category": category, "status": "pending", "reason": "Binding conformance is incomplete.", "variants": []},
        "scenarios": [cli], "pipelineScenarios": [sdk]}


def test_the_declared_recipe_publishes_its_description_and_no_canonical_reference():
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding import sdk_recipes

    method = _recipe_method()
    attach_canonical_reference(method)

    assert method["sdkRecipe"] == sdk_recipes.public("models.ensembles.moment_stack")
    assert "canonicalReference" not in method and method["validation"]["category"] == "original"
    assert all("canonicalReferenceOperand" not in row for row in (*method["scenarios"], *method["pipelineScenarios"]))
    # Nothing synthesizes a native row: the direct scenario keeps exactly the rows it arrived with.
    assert len(method["scenarios"][0]["variants"]) == 1


def test_a_stale_native_canonical_reference_is_removed_when_the_recipe_applies():
    from comparison_reference import attach_canonical_reference

    method = _recipe_method()
    method["canonicalReference"] = {"kind": "native", "measurement": {"name": "n4m", "language": "C++"}}
    method["scenarios"][0]["canonicalReferenceOperand"] = "native"
    attach_canonical_reference(method)
    assert "canonicalReference" not in method and "canonicalReferenceOperand" not in method["scenarios"][0]


def test_every_other_original_method_keeps_its_native_canonical_reference():
    from comparison_reference import attach_canonical_reference

    for method_id in ("models.regularized.ridge", "models.multiblock.on_pls", "aom_pop.linear_ridge_stack"):
        method = _recipe_method(method_id)
        attach_canonical_reference(method)
        assert method["canonicalReference"]["kind"] == "native" and "sdkRecipe" not in method, method_id
        assert method["canonicalReference"]["measurement"]["symbol"] == method_id
        assert method["scenarios"][0]["canonicalReferenceOperand"] in {"native", "reference"}


def test_a_recipe_that_the_catalog_contradicts_falls_back_to_the_native_reference(monkeypatch):
    from comparison_reference import attach_canonical_reference

    from benchmarks.cross_binding import sdk_recipes

    monkeypatch.setattr(sdk_recipes, "catalog_surface", lambda method, root=sdk_recipes.REPO: {
        "method_id": method, "abi_symbols": ["n4m_moment_stack_fit"], "c_surface": ["n4m_moment_stack_fit"], "category": "original"})
    method = _recipe_method()
    method["sdkRecipe"] = {"label": "SDK recipe"}
    with pytest.warns(UserWarning, match="SDK recipe declaration does not apply"):
        attach_canonical_reference(method)
    assert method["canonicalReference"]["kind"] == "native" and "sdkRecipe" not in method


@pytest.mark.parametrize("category", [None, "reproducible_reference", "nonreplayable_reference"])
def test_the_recipe_needs_the_declared_category(category):
    from comparison_reference import attach_canonical_reference

    method = _recipe_method(category=category)
    with pytest.warns(UserWarning, match="validation category"):
        attach_canonical_reference(method)
    assert "sdkRecipe" not in method


def test_the_documentation_matrix_shows_a_recipe_as_not_applicable_and_credits_no_cpp_cell():
    from comparison_inventory import (
        BINDING_VALIDATION_ROUTES,
        SDK_RECIPE_NO_NATIVE,
        SDK_RECIPE_NO_REFERENCE,
        native_binding_gaps,
        validation_inventory,
    )
    from comparison_reference import attach_canonical_reference

    method = _recipe_method()
    attach_canonical_reference(method)
    (original,) = [group for group in validation_inventory({"methods": [method]}) if group["rows"]]
    row = original["rows"][0]
    assert original["name"] == "Original or theory-based method" and row["category"] == "Original or theory-based method"
    assert row["cells"]["reference"] == {"state": "na", "detail": SDK_RECIPE_NO_REFERENCE}
    for cell in ("native_c_abi", "sdk_native_c_abi"):
        assert row["cells"][cell] == {"state": "na", "detail": SDK_RECIPE_NO_NATIVE}
    assert not native_binding_gaps(row)
    # A native original method still reports its own C++ cells.
    other = _recipe_method("models.regularized.ridge")
    attach_canonical_reference(other)
    row = validation_inventory({"methods": [other]})[0]["rows"][0]
    cells = row["cells"]
    assert cells["native_c_abi"]["detail"] != SDK_RECIPE_NO_NATIVE and cells["sdk_native_c_abi"]["detail"] != SDK_RECIPE_NO_NATIVE
    assert native_binding_gaps(row) == [route for route, _, _ in BINDING_VALIDATION_ROUTES]


def test_the_staged_sdk_index_carries_the_published_recipe(tmp_path):
    import json

    from comparison_pipeline import stage_pipeline_preview

    from benchmarks.cross_binding import sdk_recipes

    method = "models.ensembles.moment_stack"
    root = tmp_path / "preview"
    root.mkdir()
    (root / "index.json").write_text("{}")
    (root / "run.n4a").write_bytes(b"sealed evidence")
    entries = {method: {"cases": [], "scenarios": []}, "other": {"cases": [], "scenarios": []}}
    stage_pipeline_preview(root, entries, Path(__file__).resolve().parents[2], tmp_path / "site",
                           {method: {"sdkRecipe": sdk_recipes.public(method), "validation": {"category": "original"}},
                            "other": {"validation": {"category": "original"}}})
    staged = json.loads((tmp_path / "site" / "pipeline-preview" / "index.json").read_text())
    assert staged[method]["sdkRecipe"] == sdk_recipes.public(method) and "canonicalReference" not in staged[method]
    assert "sdkRecipe" not in staged["other"]
    assert (root / "index.json").read_text() == "{}"
    assert (tmp_path / "site" / "pipeline-preview" / "run.n4a").samefile(root / "run.n4a")


def _variants_receipt(*digests):
    return {"release_sha": "a" * 40, "source_dirty": False, "cells": [
        {"operands": {"native_c_abi": {"native_library_sha256": digest}, "sklearn": {}}} for digest in digests]}


def test_candidate_library_comes_from_the_role_receipt_or_the_unique_portable_build():
    from comparison_site import ROLES, candidate_library

    variants = ("compute-variants-evidence-v1.json", (_variants_receipt("1" * 64, "1" * 64), None))
    assert candidate_library(dict([variants])) == "1" * 64
    # The binding-role receipt, when present, is the declared identity.
    assert candidate_library({ROLES: ({"native": {"sha256": "2" * 64}}, None), variants[0]: variants[1]}) == "2" * 64
    # Several portable builds, a cell without a digest or no CPU-build receipt leave the root without an identity.
    assert candidate_library({variants[0]: (_variants_receipt("1" * 64, "3" * 64), None)}) is None
    assert candidate_library({variants[0]: (_variants_receipt("1" * 64, None), None)}) is None
    assert candidate_library({variants[0]: (_variants_receipt(), None)}) is None
    assert candidate_library({}) is None


@pytest.fixture
def standalone_root(tmp_path, monkeypatch):
    """An evidence root with a CPU-build receipt, a current catalog and both standalone receipt directories."""
    import json

    import comparison_site

    def build(*digests, catalog=True):
        base = {"release_sha": "a" * 40, "source_dirty": False}
        blobs = {"predict-evidence-v1.json": json.dumps(base).encode(),
                 "compute-variants-evidence-v1.json": json.dumps({**base, **_variants_receipt(*digests)}).encode()}
        for name, blob in blobs.items():
            (tmp_path / name).write_bytes(blob)
        if catalog:
            artifacts = {name: {"sha256": hashlib.sha256(blob).hexdigest()} for name, blob in blobs.items()}
            (tmp_path / "catalog-execution-v1.json").write_text(json.dumps({**base, "artifacts": artifacts}))
        for directory, name in (("standalone-native", comparison_site.STANDALONE),
                                ("matched-diagnostic-hosts", comparison_site.MATCHED_DIAGNOSTICS)):
            (tmp_path / directory).mkdir(exist_ok=True)
            (tmp_path / directory / name).write_text("{}")
        calls = []
        monkeypatch.setattr(comparison_site, "load_standalone", lambda *args: calls.append(("standalone", *args[1:])) or ({}, None))
        monkeypatch.setattr(comparison_site, "load_matched_diagnostics",
                            lambda *args: calls.append(("matched", *args[1:])) or ({}, None))
        return comparison_site.load_qualification(tmp_path / "predict-evidence-v1.json"), calls

    return build


def test_standalone_receipts_are_read_for_the_exact_library_of_the_root_without_the_binding_campaign(standalone_root):
    (_, companions), calls = standalone_root("1" * 64, "1" * 64)
    assert calls == [("standalone", "a" * 40, "1" * 64), ("matched", "a" * 40, "1" * 64)]
    assert {"standalone-originals-evidence-v1.json", "matched-diagnostic-hosts-v1.json"} <= set(companions)


@pytest.mark.parametrize("digests", [("1" * 64, "3" * 64), ("1" * 64, None), ()])
def test_standalone_receipts_stay_unread_when_the_root_names_no_single_library(standalone_root, digests):
    (_, companions), calls = standalone_root(*digests)
    assert calls == []
    assert "standalone-originals-evidence-v1.json" not in companions


def test_standalone_receipts_stay_unread_without_a_current_catalog(standalone_root):
    assert standalone_root("1" * 64, catalog=False)[1] == []


def test_matched_diagnostics_must_name_the_revision_and_library_of_the_root(tmp_path):
    import json

    from comparison_standalone import load_matched_diagnostics

    def receipt(**changes):
        data = {"candidate": {"git_revision": "a" * 40, "sha256": "1" * 64},
                "driver_source": {"dirty": False}, "host_source": {"clean": True}}
        for key, value in changes.items():
            data[key] = {**data[key], **value}
        (tmp_path / "matched-diagnostic-hosts-v1.json").write_text(json.dumps(data))

    for changes in ({"candidate": {"git_revision": "b" * 40}}, {"candidate": {"sha256": "2" * 64}},
                    {"driver_source": {"dirty": True}}, {"host_source": {"clean": False}}):
        receipt(**changes)
        with pytest.raises(ValueError, match="different source or library provenance"):
            load_matched_diagnostics(tmp_path, "a" * 40, "1" * 64)


def test_standalone_originals_must_verify_against_the_library_and_a_clean_driver(tmp_path, monkeypatch):
    import json

    import comparison_standalone

    (tmp_path / comparison_standalone.ARTIFACT).write_text(json.dumps({"driver": {"source_dirty": False}}))
    seen = []

    def project(directory, revision, library):
        seen.append((revision, library))
        return {"verified": library == "1" * 64, "errors": ["library differs"]}

    monkeypatch.setattr(comparison_standalone, "project", project)
    assert comparison_standalone.load_standalone(tmp_path, "a" * 40, "1" * 64)[0]["driver"] == {"source_dirty": False}
    with pytest.raises(ValueError, match="library differs"):
        comparison_standalone.load_standalone(tmp_path, "a" * 40, "2" * 64)
    assert seen == [("a" * 40, "1" * 64), ("a" * 40, "2" * 64)]
    (tmp_path / comparison_standalone.ARTIFACT).write_text(json.dumps({"driver": {"source_dirty": True}}))
    with pytest.raises(ValueError, match="Invalid standalone"):
        comparison_standalone.load_standalone(tmp_path, "a" * 40, "1" * 64)


def _standalone_cell(method, cohort, operation="refit", *, status="pass", refusal=False, right="python_binding"):
    provenance = ({"test": "tests/test_x.py::test_witness", "test_outcome": "passed"} if cohort != "role_fixture"
                  else {"fixture": "role-fixture.json"})
    return {"method": method, "cohort": cohort, "operation": operation, "case_id": f"{cohort}/{method}/{operation}",
            "provenance": provenance, "expected_refusal": refusal, "status": status,
            "operands": {"native_c_abi": {"version": "1.6.0", "symbols": ["n4m_estimator_fit"]}},
            "comparisons": [{"right": right, "max_abs": 0.0}]}


def _standalone_view(*cells):
    from comparison_standalone import add_standalone_evidence

    view = {"methods": [{"id": "m.a", "scenarios": []}, {"id": "m.b", "scenarios": []}], "scenarioCount": 0}
    add_standalone_evidence(view, {"cells": list(cells)})
    return view, {method["id"]: method["scenarios"] for method in view["methods"]}


def test_role_fixture_refit_is_a_direct_cpp_scenario_only_for_a_method_without_an_owning_test():
    view, scenarios = _standalone_view(
        _standalone_cell("m.a", "role_fixture"), _standalone_cell("m.a", "role_fixture", "import"),
        _standalone_cell("m.b", "role_fixture"), _standalone_cell("m.b", "owning_test_capture", "predict"))
    assert [(row["id"], row["native"]["executionRoute"], row["native"]["language"]) for row in scenarios["m.a"]] == [
        ("role_fixture/m.a/refit", "native_c_abi", "C++")]
    assert scenarios["m.a"][0]["comparisonProtocol"] == "Standalone C++ role fixture refit"
    # The owning-test witness replaces the generic fixture, so the method does not gain a second direct scenario.
    assert [row["comparisonProtocol"] for row in scenarios["m.b"]] == ["Standalone C++ scientific witness"]
    assert view["scenarioCount"] == 2


@pytest.mark.parametrize("cell", [
    _standalone_cell("m.a", "role_fixture", status="fail"),
    _standalone_cell("m.a", "role_fixture", refusal=True),
    _standalone_cell("m.a", "role_fixture", "import"),
])
def test_role_fixture_cells_that_did_not_pass_or_did_not_refit_stay_out_of_the_catalog(cell):
    assert _standalone_view(cell)[1]["m.a"] == []


SELECTION_REVISION = "e1168a37a8b0132348b8abed5f3d3f75b1e36663"


def _direct_selection_root(tmp_path, *, live=(0, 1, 4, 7), cpp=(0, 1, 4, 7), sealed=(0, 1, 4, 7)):
    """A sealed hosted-selector reference archive and the direct selection receipt recorded beside its case."""
    import json
    from zipfile import ZipFile

    from comparison_matched_direct import (
        DIRECT,
        REFERENCE,
        SELECTION_SCHEMA,
        _selection_edge,
        _selection_inputs,
    )

    dataset = {"fit": {"x": [[0.5 * (i + j) for j in range(8)] for i in range(6)], "y": [[float(i)] for i in range(6)],
                       "fold_ids": [0, 1, 2, 0, 1, 2]}, "evaluate": {"x": [[1.0] * 8]}}
    versions = {"R": "4.3.3", "pls": "2.8-5"}
    node = {"id": "test", "kind": "selector", "method": "selection.t2", "registry_id": "t2_select",
            "operator": "_T2WeightPlsReference", "operand": "reference", "params": {"n_components": 2}}
    method, case_id = "selection.t2", "t2_select-6x8"
    directory = tmp_path / method / case_id
    directory.mkdir(parents=True)
    archive = directory / "python-reference.n4a"
    with ZipFile(archive, "w") as container:
        container.writestr("dataset.json", json.dumps(dataset))
        container.writestr("result.json", json.dumps({"outputs": [{"selected_columns": list(sealed)}]}))
        container.writestr("run.json", json.dumps({"runtime": {"reference_versions": versions}}))
        container.writestr("recipe.json", json.dumps({"pipeline": [node]}))
    dataset_sha = hashlib.sha256(json.dumps(dataset).encode()).hexdigest()
    inputs = _selection_inputs(dataset)
    shared = {"dataset_sha256": dataset_sha, "effective_input_sha256": inputs}
    runs = [
        {"id": "r-reference-direct", "mode": "out-n4a", "role": "reference",
         "recipe": {"language": "R", "pipeline": [node]}, "runtime": {**shared, "reference_versions": versions},
         "selected_columns": list(live)},
        {"id": "cli-cpp-dev-release", "mode": "out-n4a", "role": "direct",
         "recipe": {"language": "C++", "pipeline": [{**node, "operator": "n4m_estimator_fit", "operand": "direct",
                                                     "params": {"n_components": 2, "cv": 3}}]},
         "runtime": {**shared, "library": "Portable libn4m", "library_version": "1.6.0", "library_revision": SELECTION_REVISION,
                     "build_profile": "dev-release"}, "selected_columns": list(cpp)},
    ]
    columns = {"python-reference": list(sealed), "r-reference-direct": list(live), "cli-cpp-dev-release": list(cpp)}
    comparisons = [
        _selection_edge({"comparison_kind": REFERENCE, "left": "python-reference", "right": "r-reference-direct",
                         "metric": "selected_columns", "tolerance": 0,
                         "different_columns": sorted(set(sealed) ^ set(live)),
                         "membership_differences": len(set(sealed) ^ set(live)),
                         "status": "pass" if set(sealed) == set(live) else "fail"},
                        columns, "python-reference", "r-reference-direct"),
        _selection_edge({"comparison_kind": DIRECT, "left": "cli-cpp-dev-release", "right": "r-reference-direct",
                         "metric": "selected_columns", "tolerance": 0,
                         "different_columns": sorted(set(cpp) ^ set(live)),
                         "membership_differences": len(set(cpp) ^ set(live)),
                         "status": "pass" if set(cpp) == set(live) else "fail"},
                        columns, "cli-cpp-dev-release", "r-reference-direct"),
    ]
    receipt = {"schema": SELECTION_SCHEMA, "cases": [{
        "id": case_id, "method": method,
        "reference_archive": {"path": f"{method}/{case_id}/python-reference.n4a",
                              "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "dataset_sha256": dataset_sha},
        "runs": runs, "comparisons": comparisons}]}
    path = directory / "native-cpp" / "direct-receipt.json"
    path.parent.mkdir()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    case = {"id": case_id, "label": case_id, "kind": "selection", "reference": f"{method}/{case_id}/python-reference.n4a",
            "directControls": {"receipt": f"{method}/{case_id}/native-cpp/direct-receipt.json",
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    reference = {"name": "pls", "language": "R", "version": "2.8-5", "symbol": "_T2WeightPlsReference",
                 "displaySymbol": "pls::simpls.fit", "implementationScope": "adapted-primitive",
                 "adaptedPolicy": "_T2WeightPlsReference", "note": "sealed"}
    return tmp_path.resolve(), method, case, {"reference": reference}, path, receipt


def test_a_direct_selector_receipt_publishes_the_portable_c_abi_row_beside_the_live_r_reference(tmp_path):
    from comparison_matched_direct import project_matched_direct

    root, method, case, scenario, _, _ = _direct_selection_root(tmp_path)
    row = project_matched_direct(root, method, case, scenario, {}, {}, SELECTION_REVISION)
    assert (row["status"], row["native"]["executionRoute"], row["native"]["referenceCheck"]) == ("pass", "native_c_abi", "pass")
    assert row["native"]["referenceDelta"] == {"metric": "Different selected columns", "value": 0, "tolerance": 0}
    assert (row["reference"]["name"], row["reference"]["displaySymbol"], row["reference"]["implementationScope"]) == (
        "pls", "pls::simpls.fit", "adapted-primitive")
    assert "not a raw R implementation" in row["reference"]["note"] and "R 4.3.3 · pls 2.8-5" in row["reference"]["note"]
    assert "4 of 8 columns selected" in row["native"]["note"]


def test_a_direct_selector_that_selects_other_columns_is_published_as_a_failed_check(tmp_path):
    from comparison_matched_direct import project_matched_direct

    root, method, case, scenario, _, _ = _direct_selection_root(tmp_path, cpp=(0, 1, 4, 6))
    row = project_matched_direct(root, method, case, scenario, {}, {}, SELECTION_REVISION)
    assert (row["status"], row["native"]["referenceCheck"], row["native"]["referenceDelta"]["value"]) == ("fail", "fail", 2)


def test_a_direct_selector_receipt_is_refused_when_it_does_not_prove_its_claims(tmp_path):
    import json
    import shutil

    from comparison_matched_direct import project_matched_direct

    def refused(change, message, **kwargs):
        sandbox = tmp_path / message.replace(" ", "-")[:30]
        root, method, case, scenario, path, receipt = _direct_selection_root(sandbox, **kwargs)
        body = receipt["cases"][0]
        changed = change(body, case, scenario)
        revision = changed if isinstance(changed, str) and len(changed) == 40 else SELECTION_REVISION
        path.write_text(json.dumps(receipt), encoding="utf-8")
        if message != "digest differs":
            case["directControls"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match=message):
            project_matched_direct(root, method, case, scenario, {}, {}, revision)
        shutil.rmtree(sandbox)

    refused(lambda body, case, scenario: body["comparisons"][1].update(status="pass") or None,
            "differs from its selected columns", cpp=(0, 1, 4, 6))
    refused(lambda body, case, scenario: None, "the live reference differs from the sealed SDK reference", live=(0, 1, 4, 6))
    refused(lambda body, case, scenario: body["runs"][0]["runtime"]["reference_versions"].update(pls="2.8-4"),
            "other package versions or inputs")
    refused(lambda body, case, scenario: body["runs"][1]["runtime"]["effective_input_sha256"].update(x_train="0" * 64),
            "other package versions or inputs")
    refused(lambda body, case, scenario: body["runs"][1]["runtime"].update(build_profile="blas-on"),
            "expected a live R reference and the portable C\\+\\+ role")
    refused(lambda body, case, scenario: "0" * 40, "expected a live R reference and the portable C\\+\\+ role")
    refused(lambda body, case, scenario: body["runs"][1]["recipe"]["pipeline"][0]["params"].pop("n_components"),
            "another method or parameters")
    refused(lambda body, case, scenario: case["directControls"].update(sha256="0" * 64), "digest differs")
    refused(lambda body, case, scenario: scenario["reference"].pop("adaptedPolicy"),
            "no proven hosted R implementation")


def _direct_folds_root(tmp_path, *, live=(1, -1, 2, 3, -2, 4), cpp=(1, -1, 2, 3, -2, 4), sealed=(1, -1, 2, 3, -2, 4)):
    """A sealed splitter reference archive and the direct folds receipt recorded beside its case."""
    import json
    from zipfile import ZipFile

    from comparison_matched_direct import (
        DIRECT,
        FOLDS_SCHEMA,
        REFERENCE,
        _array_sha256,
        _fold_edge,
    )

    ids = [f"s{i}" for i in range(6)]
    dataset = {"fit": {"x": [[float(i + j) for j in range(3)] for i in range(6)], "y": [[float(i)] for i in range(6)],
                       "sample_ids": ids}, "evaluate": {"x": [[1.0] * 3]}}
    versions = {"numpy": "2.4.6", "scipy": "1.17.1", "scikit-learn": "1.9.1"}
    node = {"id": "test", "kind": "splitter", "method": "kmeans", "params": {"test_size": 0.5, "seed": 1},
            "operator": "sklearn KMeans Lloyd with shared starting centroids", "adapter": "y"}
    method, case_id = "splitters.kmeans", "6x3-seed1"
    directory = tmp_path / method / case_id
    directory.mkdir(parents=True)
    archive = directory / "python-sdk-reference.n4a"
    output = {"name": "fold-0", "input_partition": "fit", "sample_ids": ids, "values": list(sealed)}
    with ZipFile(archive, "w") as container:
        container.writestr("dataset.json", json.dumps(dataset))
        container.writestr("result.json", json.dumps({"outputs": [output]}))
        container.writestr("run.json", json.dumps({"runtime": {"reference_versions": versions}}))
        container.writestr("recipe.json", json.dumps({"pipeline": [node]}))
    dataset_sha = hashlib.sha256(json.dumps(dataset).encode()).hexdigest()
    shared = {"dataset_sha256": dataset_sha, "effective_input_sha256": {
        "x_train": _array_sha256(dataset["fit"]["x"]), "y_train": _array_sha256(dataset["fit"]["y"])}}
    runs = [
        {"id": "reference-direct", "mode": "out-n4a", "role": "reference", "recipe": {"language": "Python", "pipeline": [node]},
         "runtime": {**shared, "reference_versions": versions}, "values": list(live)},
        {"id": "cli-cpp-dev-release", "mode": "out-n4a", "role": "direct",
         "recipe": {"language": "C++", "pipeline": [{**node, "method": method, "operator": "n4m_procedure", "operand": "direct"}]},
         "runtime": {**shared, "library": "Portable libn4m", "library_version": "1.6.0", "library_revision": SELECTION_REVISION,
                     "build_profile": "dev-release"}, "values": list(cpp)},
    ]
    values = {"python-sdk-reference": list(sealed), "reference-direct": list(live), "cli-cpp-dev-release": list(cpp)}

    def edge(kind, left, right):
        pairs = list(zip(values[left], values[right], strict=True))
        membership = sum((a > 0) != (b > 0) for a, b in pairs)
        return {"comparison_kind": kind, "left": left, "right": right, "metric": "fold_membership", "tolerance": 0,
                "membership_differences": membership, "order_differences": sum(a != b for a, b in pairs),
                "status": "pass" if not membership else "fail"}

    comparisons = [edge(REFERENCE, "python-sdk-reference", "reference-direct"), edge(DIRECT, "cli-cpp-dev-release", "reference-direct")]
    assert [_fold_edge(row, values, row["left"], row["right"]) for row in comparisons] == comparisons
    receipt = {"schema": FOLDS_SCHEMA, "cases": [{
        "id": case_id, "method": method, "sealed_output": {"name": "fold-0", "values": list(sealed)},
        "reference_archive": {"path": f"{method}/{case_id}/python-sdk-reference.n4a",
                              "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "dataset_sha256": dataset_sha},
        "runs": runs, "comparisons": comparisons}]}
    path = directory / "native-cpp" / "direct-receipt.json"
    path.parent.mkdir()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    case = {"id": case_id, "label": case_id, "kind": "folds", "reference": f"{method}/{case_id}/python-sdk-reference.n4a",
            "directControls": {"receipt": f"{method}/{case_id}/native-cpp/direct-receipt.json",
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    reference = {"name": "scikit-learn", "language": "Python", "version": "1.9.1",
                 "symbol": "sklearn KMeans Lloyd with shared starting centroids"}
    return tmp_path.resolve(), method, case, {"reference": reference}, path, receipt


def test_a_direct_folds_receipt_publishes_the_portable_c_abi_row_beside_the_live_stock_splitter(tmp_path):
    from comparison_matched_direct import project_matched_direct

    root, method, case, scenario, _, _ = _direct_folds_root(tmp_path)
    row = project_matched_direct(root, method, case, scenario, {}, {}, SELECTION_REVISION)
    assert (row["status"], row["native"]["executionRoute"], row["native"]["referenceCheck"]) == ("pass", "native_c_abi", "pass")
    assert row["native"]["referenceDelta"] == {"metric": "Different fold memberships", "value": 0, "tolerance": 0}
    assert (row["reference"]["name"], row["reference"]["version"]) == ("scikit-learn", "1.9.1")
    # The same membership with another within-fold order is reported, not required.
    root, method, case, scenario, _, _ = _direct_folds_root(tmp_path / "order", cpp=(2, -1, 1, 3, -2, 4))
    row = project_matched_direct(root, method, case, scenario, {}, {}, SELECTION_REVISION)
    assert row["status"] == "pass" and row["native"]["note"] == "Reference order differences (not required): 2"
    # Another membership is a failed check.
    root, method, case, scenario, _, _ = _direct_folds_root(tmp_path / "member", cpp=(-1, 1, 2, 3, -2, 4))
    row = project_matched_direct(root, method, case, scenario, {}, {}, SELECTION_REVISION)
    assert (row["status"], row["native"]["referenceDelta"]["value"]) == ("fail", 2)


def test_a_direct_folds_receipt_is_refused_when_it_does_not_prove_its_claims(tmp_path):
    import json

    from comparison_matched_direct import project_matched_direct

    sandboxes = iter(range(100))

    def refused(change, message, **kwargs):
        root, method, case, scenario, path, receipt = _direct_folds_root(tmp_path / f"case-{next(sandboxes)}", **kwargs)
        changed = change(receipt["cases"][0], case)
        revision = changed if isinstance(changed, str) and len(changed) == 40 else SELECTION_REVISION
        path.write_text(json.dumps(receipt), encoding="utf-8")
        if message != "digest differs":
            case["directControls"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match=message):
            project_matched_direct(root, method, case, scenario, {}, {}, revision)

    refused(lambda body, case: body["comparisons"][1].update(status="pass"), "differs from its fold ranks", cpp=(-1, 1, 2, 3, -2, 4))
    refused(lambda body, case: None, "the live reference differs from the sealed SDK reference", live=(1, -1, 3, 2, -2, 4))
    refused(lambda body, case: body["runs"][0]["runtime"]["reference_versions"].update(numpy="2.5.5"),
            "other package versions or inputs")
    refused(lambda body, case: body["runs"][1]["runtime"]["effective_input_sha256"].update(y_train="0" * 64),
            "other package versions or inputs")
    refused(lambda body, case: "0" * 40, "expected a live reference and the portable C\\+\\+ role")
    refused(lambda body, case: body["runs"][1]["recipe"]["pipeline"][0]["params"].update(seed=2), "another method or parameters")
    refused(lambda body, case: body["runs"][1].update(values=[1, 1, 2, 3, -2, 4]), "not a train and validation partition", cpp=(1, 1, 2, 3, -2, 4))
    refused(lambda body, case: body["sealed_output"].update(name="fold-1"), "another case, reference archive or sealed output")
    refused(lambda body, case: case["directControls"].update(sha256="0" * 64), "digest differs")
def test_absorbance_keeps_the_same_floored_reference_in_both_modes():
    from comparison_reference import (
        attach_canonical_reference,
        expose_absorbance_reference,
    )

    raw = {"name": "astropy.units dimensionless to dex", "language": "Python", "version": "8.0.3",
           "symbol": "astropy.units dimensionless to dex", "status": "measured"}
    adapted = {**raw, "symbol": "astropy.units dimensionless to dex (epsilon floor)"}
    recipe = {"language": "Python", "pipeline": [
        {"operator": adapted["symbol"], "params": {"epsilon": 0.15, "is_percent": True}},
        {"operator": "qualification_capture_spectra"},
    ]}
    expose_absorbance_reference(adapted, recipe, {
        "astropy": "8.0.3", "numpy": "2.5.5", "sdk": "nirs4all", "route": {"operation": "run"},
    })
    native = {"name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "referenceCheck": "pass"}
    historical = {"reference": raw, "native": native, "variants": []}
    direct = {"reference": dict(adapted), "native": native, "variants": [], "libraries": [dict(raw)]}
    sdk = {"reference": dict(adapted), "native": native, "variants": [], "libraries": [dict(raw)]}
    method = {"id": "preprocessing.signal_conversion.to_absorbance", "scenarios": [historical, direct],
              "pipelineScenarios": [sdk], "validation": {"category": "reproducible_reference"}}

    attach_canonical_reference(method)

    reference = method["canonicalReference"]["measurement"]
    assert reference["symbol"] == "astropy.units.Dex.to_value"
    assert [component["callable"] for component in reference["composition"]["components"]] == [
        "numpy.maximum", "astropy.units.Dex.to_value",
    ]
    assert direct["canonicalReferenceOperand"] == sdk["canonicalReferenceOperand"] == "reference"
    assert "canonicalReferenceOperand" not in historical
    assert all("canonicalImplementation" not in scenario["libraries"][0] for scenario in (direct, sdk))


def test_campaign_issue_attribution_is_frozen():
    from comparison_site import _campaign_issues

    old = {"id": "a", "method_id": "m", "reference_id": "pkg"}
    new = dict(old, id="b")
    cell = {"register_ids": ["a"]}
    problems = {"register": {"entries": [old]}, "discrepancies": [cell]}
    assert _campaign_issues(problems, [old]) == {"a": [cell]}
    for changed in ([old, new], [new]):
        with pytest.raises(ValueError, match="differ"):
            _campaign_issues(problems, changed)
    with pytest.raises(ValueError, match="differ"):
        _campaign_issues(problems, [dict(old, reference_id="other")])
    with pytest.raises(ValueError, match="unknown discrepancy"):
        _campaign_issues(dict(problems, discrepancies=[{"register_ids": ["b"]}]), [old])


def test_campaign_digest_rejects_all_changes():
    import json

    from anchored_campaign import _same_reference_model

    model = {"methods": {"a": {"primary": "x"}}}
    original = (json.dumps(model, indent=1) + "\n").encode()
    campaign = {"reference_model_sha256": hashlib.sha256(original).hexdigest(),
                "scopes": [{"method": "a"}]}
    assert _same_reference_model(campaign, original)
    model["methods"]["b"] = {"primary": "y"}
    assert not _same_reference_model(campaign, json.dumps(model).encode())
    model["methods"]["a"]["primary"] = "z"
    assert not _same_reference_model(campaign, json.dumps(model).encode())


def test_reviewed_sdk_clocks_follow_the_selected_primary():
    from anchored_campaign import _reviewed_sdk_pairs
    from benchmarks.cross_binding import reference_model

    method = "models.pls.pls_regression"
    run = {"mode": "sdk", "id": "sdk-reference", "role": "reference",
           "implementation": "sklearn.cross_decomposition.PLSRegression", "language": "Python"}
    reference_model.assign_reference_roles(method, [run])
    assert run["reference_role"] == reference_model.UNQUALIFIED
    cases = [{"scenario": "tall", "fixture_sha256": "digest", "runs": [run]}]
    receipt = {"fixture": "tall", "fixture_sha256": "digest", "reference": run["id"],
               "binding": "sdk-binding", "projection": {"ratio": 2.0}}
    primary = ("R", "pls::plsr")
    assert _reviewed_sdk_pairs(method, cases, primary, {method: [receipt]}) == []
    run["version"] = "1.9.1"
    reference_model.assign_reference_roles(method, [run])
    assert run["reference_role"] == reference_model.SECONDARY
    assert _reviewed_sdk_pairs(method, cases, primary, {method: [receipt]}) == []
    run["reference_role"] = reference_model.PRIMARY
    with pytest.raises(ValueError, match="different selected reference"):
        _reviewed_sdk_pairs(method, cases, primary, {method: [receipt]})
    run.update(implementation="pls::plsr", language="R")
    assert _reviewed_sdk_pairs(method, cases, primary, {method: [receipt]})[0]["ratio"] == 2.0


def test_prediction_preview_register_uses_the_sealed_study(monkeypatch):
    import comparison_site

    docs = Path(__file__).resolve().parents[1]
    engine = comparison_site._preview_register(docs)
    assert engine["complete"] and engine["references"] and engine["discrepancies"]
    monkeypatch.setattr(comparison_site, "load_companions",
                        lambda path: ({}, {**engine, "register": {"entries": []}}))
    with pytest.raises(ValueError, match="campaign and discrepancy register differ"):
        comparison_site._preview_register(docs)


def test_sealed_study_uses_its_own_reference_declarations(monkeypatch):
    import anchored_campaign as campaign

    report = Path(__file__).resolve().parents[1] / "benchmarks/mf1" / campaign.PUBLIC_DATA
    _, _, declarations = campaign._load_campaign(report, register=[])
    method = "models.multiblock.on_pls"
    assert "8.78e-14" in declarations[method]["primary"]["provenance"]
    assert "50000" in campaign.reference_model.declaration(method)["primary"]["domain"]
    original = campaign._campaign_model(report)
    monkeypatch.setattr(campaign, "_campaign_model", lambda path: original + b" ")
    with pytest.raises(ValueError, match="reference model mismatch"):
        campaign._load_campaign(report, register=[])
