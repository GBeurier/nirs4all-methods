"""Check that the measured witnesses retain per-case numeric results and failures."""

import json
from xml.etree import ElementTree

import pytest

from benchmarks.cross_binding.family_evidence import (
    _witness_cases,
    append_live_spectral_supplements,
    statistics_witnesses,
)


def test_statistics_procedure_needs_its_own_case_in_the_passing_suite():
    profiles = [
        {"id": case, "test": f"cpp/tests/test_statistics_procedures.cpp:test_{case}",
         "kind": "analytic_witness", "operation": "score", "metric": "absolute error"}
        for case in ("classification_metrics", "classification_scores")
    ]
    crosswalk = {"methods": {"diagnostics.classification_metrics": {"evidence": {"profiles": profiles}}}}
    transcript = """20: [statistics] classification_metrics ... ok
21: [statistics] classification_scores ... ok
1/1 Test #20: n4m_statistics_procedure_tests ...   Passed    0.01 sec"""
    labels, scores = statistics_witnesses(crosswalk, "test", transcript)
    assert labels["status"] == "pass"
    assert scores["status"] == "missing_or_failed"
    assert statistics_witnesses(crosswalk, "test", transcript.replace("Passed", "Failed"))[0]["status"] == "missing_or_failed"


def test_pytest_metadata_is_retained_and_does_not_make_a_case_fail(tmp_path):
    xml = tmp_path / "receipt.xml"
    suite = ElementTree.Element("testsuite")
    for value, name in [(0.01, "ok"), (0.25, "divergent")]:
        case = ElementTree.SubElement(
            suite, "testcase", file="test_example.py", name=f"test_reference[{name}]"
        )
        properties = ElementTree.SubElement(case, "properties")
        ElementTree.SubElement(properties, "property", name="n4m_case", value=json.dumps({
            "label": name, "seed": 1, "shape": [4, 6],
            "reference": {"name": "example", "language": "Python", "version": "1.0"},
            "metrics": [{"name": "Absolute error", "value": value, "tolerance": 0.1}],
        }))
    case = ElementTree.SubElement(suite, "testcase", file="test_example.py", name="test_reference[skipped]")
    ElementTree.SubElement(case, "skipped", message="no suitable reference")
    ElementTree.ElementTree(suite).write(xml)

    results = _witness_cases(xml)["test_example.py:test_reference"]
    assert [r["status"] for r in results] == ["pass", "fail", "missing_or_failed"]
    assert results[1]["measurements"][0]["metrics"][0]["value"] == 0.25
    assert results[2]["reason"] == "no suitable reference"


def test_spectral_supplement_preserves_cells_and_requires_same_build(tmp_path):
    native = {"native_library_sha256": "native", "diagnostic_reference_sources": {}}
    measured = {"scenario": {"id": "spectral-base"}, "status": "pass"}
    transfer = {"scenario": {"id": "calibration-transfer"}, "status": "pass"}
    base = tmp_path / "live-spectral-v1.json"
    base.write_text(json.dumps({**native, "cells": [measured]}))
    supplement = tmp_path / "transfer"
    supplement.mkdir()
    arrays = supplement / "arrays"
    arrays.mkdir()
    (arrays / "transfer.npy").write_bytes(b"recorded transfer array")
    extra = supplement / base.name
    extra.write_text(json.dumps({**native, "cells": [transfer]}))

    append_live_spectral_supplements(base, [supplement])

    assembled = base.read_bytes()
    assert json.loads(assembled)["cells"] == [measured, transfer]
    assert (tmp_path / "arrays/transfer.npy").read_bytes() == b"recorded transfer array"
    with pytest.raises(ValueError, match="repeated scenario"):
        append_live_spectral_supplements(base, [supplement])
    extra.write_text(json.dumps({**native, "native_library_sha256": "another build", "cells": [transfer]}))
    with pytest.raises(ValueError, match="native build differs"):
        append_live_spectral_supplements(base, [supplement])
    assert base.read_bytes() == assembled


def test_shared_witness_requires_the_requested_method():
    from benchmarks.cross_binding.family_evidence import _profile_cases

    key = "test_partial_output_references.py:test_partial_output_reference"
    passed = {"test_case": "test_partial_output_reference[selection.wvc/r-pls/seed21]", "status": "pass"}
    failed = {"test_case": "test_partial_output_reference[selection.wvc_other/r-pls/seed21]", "status": "fail"}
    cases = {key: [passed, failed]}
    assert _profile_cases(cases, "selection.wvc", key) == [passed]
    assert _profile_cases(cases, "selection.wvc_other", key) == [failed]
    assert not _profile_cases(cases, "selection.absent", key)


def test_published_profiles_split_by_required_runtime(monkeypatch):
    from benchmarks.cross_binding.family_evidence import _profile_runtime

    monkeypatch.setenv("CAMPAIGN_PYTHON", "modern")
    monkeypatch.setenv("CAMPAIGN_NUMPY126_PYTHON", "numpy1")
    monkeypatch.setenv("CAMPAIGN_R_MDAT016_LIBS", "mdatools016")
    key = "test_s17a_published.py::test_published_profile"
    assert _profile_runtime(f"{key}[models.pls.kernel/seed]") == ("modern", "mdatools016")
    assert _profile_runtime(f"{key}[preprocessing.resampling.crop/seed]") == ("numpy1", "mdatools016")


def test_current_references_use_their_own_python_without_replacing_the_registry(monkeypatch):
    from benchmarks.cross_binding.family_evidence import _profile_runtime

    monkeypatch.setenv("CAMPAIGN_PYTHON", "registry")
    monkeypatch.setenv("N4M_CURRENT_REFERENCES_PYTHON", "current")
    monkeypatch.setenv("N4M_IKPLS_PYTHON", "ikpls")
    for node in (
        "test_aom_pls_da.py::test_live_reference",
        "test_aom_ridge_classifier.py::test_live_reference",
        "test_koopman_pls.py::test_live_reference",
        "test_paired_bootstrap.py::test_draws_and_interval_of_scipy",
        "test_training_projections.py::test_bin_edges_are_the_edges_of_the_transform",
    ):
        assert _profile_runtime(node) == ("current", "")
    key = "test_model_references.py::test_adapter_matches_its_declared_status"
    assert _profile_runtime(f"{key}[diagnostics.classification_metrics/sklearn/seed]") == ("current", "")
    assert _profile_runtime(f"{key}[augmentation.scattering.instrument_broaden/scipy/seed]") == ("current", "")
    assert _profile_runtime(f"{key}[models.pls.pls_regression/python-ikpls/seed]") == ("ikpls", "")
    assert _profile_runtime(f"{key}[models.pls.pls_regression/sklearn/seed]") == ("registry", "")


def test_standalone_primary_requires_the_exact_build_and_both_operands(tmp_path, monkeypatch):
    import numpy as np

    from benchmarks.cross_binding import family_primaries as primaries
    from benchmarks.cross_binding.qualify_predict import store_array

    method = "selection.swpa_pls"
    monkeypatch.setattr(primaries, "PRIMARY", {method: primaries.PRIMARY[method]})
    values = np.array([4, 8])
    scenario = f"family/standalone/{method}"
    native = {"status": "measured", "library_revision": "rc", "library_sha256": "portable",
              "language": "C++", "kind": "standalone_c_abi", "output": store_array(tmp_path, values)}
    reference = {"status": "measured", "kind": "external", "library": "plsVarSel",
                 "output": store_array(tmp_path, values)}
    row = {
        "method": method, "operation": "selected_indices", "status": "pass",
        "source_kind": "independent_reference", "canonical_reference": "published",
        "test": {"case": "test_swpa_pls_live_reference"}, "scenario": {
            "id": scenario, "inputs": {"X": store_array(tmp_path, np.array([[1.0], [2.0]]))}},
        "request": {"method_id": method, "id": scenario, "op": "fit", "roles": ["selected_indices"],
                    "inputs": {"X": {"rows": 2, "cols": 1, "data": [1.0, 2.0]}}},
        "operands": {"native_c_abi": native, "published": reference},
        "comparisons": [primaries.comparison(method, values, values)],
    }
    assert primaries.verify(tmp_path, [row], "rc", "portable") == [scenario]
    with pytest.raises(ValueError, match="repeated"):
        primaries.verify(tmp_path, [row, row], "rc", "portable")
    with pytest.raises(ValueError, match="wrong native"):
        primaries.verify(tmp_path, [row], "rc", "other")
    row["request"]["inputs"]["X"]["data"].reverse()
    with pytest.raises(ValueError, match="training matrix differs"):
        primaries.verify(tmp_path, [row], "rc", "portable")
    row["request"]["inputs"]["X"]["data"].reverse()
    reference["output"] = store_array(tmp_path, values[::-1])
    with pytest.raises(ValueError, match="standalone output differs"):
        primaries.verify(tmp_path, [row], "rc", "portable")


def test_rolling_ball_requires_all_primary_cases(monkeypatch):
    from benchmarks.cross_binding.family_evidence import rolling_ball_result
    from benchmarks.cross_binding.model_references import common

    def result(case):
        return {"id": case.id, "scenario": case.scenario, "parameters": case.parameters, "max_abs_diff": 0.0,
                "status": "within", "reference_versions": {"baseline": "1.3-7"},
                "checks": {"corrected": {"within_budget": True}}}

    monkeypatch.setattr(common, "run_case", result)
    assert rolling_ball_result()["status"] == "pass"
    monkeypatch.setattr(common, "run_case", lambda case: {**result(case), "id": "duplicate"})
    assert rolling_ball_result()["status"] == "fail"
