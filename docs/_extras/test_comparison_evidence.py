"""Integrity checks for the exact bytes that back the published numerical claims."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from comparison_site import _stage_arrays


def test_referenced_array_digest_and_path(tmp_path: Path):
    run, site = tmp_path / "run", tmp_path / "site"
    (run / "arrays").mkdir(parents=True)
    site.mkdir()
    raw = b"frozen input"
    sha = hashlib.sha256(raw).hexdigest()
    item = {"sha256": sha, "shape": [1], "path": f"arrays/{sha}.npy"}
    evidence = {"cells": [{"scenario": {"inputs": {"train": item}}, "operands": {}}]}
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


def test_scientific_replay_keeps_axis_separate():
    from comparison_families import add_family_evidence
    view = {"methods": [{"id": "test", "scenarios": []}], "scenarioCount": 0}
    compare = {"rtol": 1e-8, "atol": 0, "max_absolute_delta": 0.0, "status": "pass"}
    cell = {"method": "test", "scenario": {"id": "case", "inputs": {"X": {"shape": [2, 5]}}},
            "operands": {"frozen_external": {"symbol": "photobiology::A2T", "versions": {"photobiology": ["1.0"]}},
                         "python_roles": {"version": "2.0"}}, "status": "fail",
            "comparisons": [compare, dict(compare, output="axis", status="divergence", max_absolute_delta=0.1)]}
    add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
    case = view["methods"][0]["scenarios"][0]
    assert case["reference"]["version"] == "1.0"
    assert [r["referenceDelta"]["value"] for r in case["variants"]] == [0, 0.1]
    assert [r["status"] for r in case["variants"]] == ["pass", "divergence"]
    assert "native" not in case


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
    second["cells"][0]["operands"]["native_c_abi"]["output"] = {"sha256": "different"}
    with pytest.raises(ValueError, match="Different native_c_abi output"):
        _merge_compute_variants(first, second)


def test_dataset_seed_does_not_imply_stochastic_operation_seed():
    from comparison_data import seed_fields

    random_method = {"seedParameters": ["seed"]}
    assert seed_fields(random_method, {}, 47) == {"stochastic": True, "seedPolicy": "unrecorded", "seed": 47}
    assert seed_fields(random_method, {"seed": 0}, 47) == {
        "stochastic": True, "seedPolicy": "fixed", "seed": 47, "algorithmSeed": 0,
    }
    assert seed_fields({}, {}, 47) == {"seed": 47}


def test_qualification_report_requires_consistent_counts_and_revision(tmp_path: Path):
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

def test_method_pages_batch_first_scenarios_for_the_shared_renderer(monkeypatch, tmp_path):
    import comparison_site

    app = SimpleNamespace(builder=SimpleNamespace(format="html"))
    callbacks = {}
    app.connect = callbacks.__setitem__
    renderer = tmp_path / "documentationTable.js"
    first = {"label": "frozen case", "native": {"referenceDelta": {"value": 2.3e-15}}}
    second = {"label": "other case"}
    method = {"id": "models.alpha", "documentation": "methods/alpha.html", "scenarios": [first, second]}
    empty = {"id": "models.empty", "documentation": "methods/empty.html", "scenarios": []}
    archive = {**method, "scenarios": [{"label": "archive case"}]}
    views = {
        "predict": {"date": "2026-12-02", "methods": [method, empty]},
        "archive": {"date": "2026-05-01", "methods": [archive]},
    }
    calls = []

    def render(path, scenarios):
        calls.append((path, scenarios))
        return ["<div>shared candidate table</div>", "<div>shared archive table</div>"]

    monkeypatch.setattr(comparison_site, "_render_documentation_tables", render)
    comparison_site._install_method_evidence(app, views, {}, renderer)
    callbacks["builder-inited"](app)
    source = ["# Alpha\n\n### Benchmarks\n\nPrevious table.\n"]
    callbacks["source-read"](app, "methods/alpha", source)
    assert calls == [(renderer, [first, archive["scenarios"][0]])]
    assert "Previous table" not in source[0]
    assert "<div>shared candidate table</div>" in source[0]
    assert "<div>shared archive table</div>" in source[0]
    assert "method=models.alpha&amp;evidence=predict" in source[0]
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
