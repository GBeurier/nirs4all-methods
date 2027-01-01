# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the register shape and its links to the reference declarations."""

import json
import re

import jsonschema

from benchmarks.cross_binding import reference_model


def test_summaries_cover_exactly_the_current_register():
    parity = reference_model.PATH.parent
    records = json.loads((parity / "discrepancy_register.json").read_bytes())["entries"]
    document = json.loads((parity / "discrepancy_summaries.json").read_bytes())
    schema = json.loads((parity / "schema/discrepancy_summaries_v1.json").read_bytes())
    jsonschema.validate(document, schema)
    summaries = document["entries"]
    assert summaries.keys() == {record["id"] for record in records}
    for record in records:
        note = summaries[record["id"]]
        if not record["announced"]:
            assert note.get("effect"), record["id"]
        if record["nature"] == "reference-numerical-precision":
            assert note["effect"] == "rounding", record["id"]
        if record["nature"] == "defect":
            assert note.get("effect") in {"continuous", "discrete", "edge"}, record["id"]
        summary = note["summary"]
        assert len(summary.split()) <= 45, record["id"]
        assert len(re.split(r"(?<=[.!?])\s+", summary)) == 3, record["id"]
        assert not re.search(r"[—–]|\s-\s", summary), record["id"]
        assert "deliberately" not in summary.casefold()
        assert not (record["cited_paper"] or "").endswith(")."), record["id"]


def test_local_simpls_witness_is_separate_from_pds_settings() -> None:
    path = reference_model.PATH.with_name("discrepancy_register.json")
    entries = {item["id"]: item for item in json.loads(path.read_bytes())["entries"]}
    settings = entries["pds-specproc-rank-and-window"]
    solver = entries["pds-specproc-simpls-orthogonality"]
    assert settings["reference_id"] == solver["reference_id"]
    assert "affected_comparisons" not in settings
    assert solver["affected_comparisons"]
    for claim in solver["affected_comparisons"]:
        assert reference_model.valid_witness(solver, claim["fixture_sha256"])


def test_discrepancy_register_covers_every_declared_divergence():
    parity = reference_model.PATH.parent
    data = json.loads((parity / "discrepancy_register.json").read_bytes())
    schema = json.loads((parity / "schema/discrepancy_register_v1.json").read_bytes())
    jsonschema.validate(data, schema)

    methods = reference_model.load()["methods"]
    entries = {entry["id"]: entry for entry in data["entries"]}
    assert len(entries) == len(data["entries"])
    for entry in entries.values():
        assert entry["method_id"] in methods, entry["id"]
        # The register lists published references only, never nirs4all SDK self-comparisons.
        assert entry["implementation_kind"] == "third-party", entry["id"]
        assert entry["implementation"]["package"] != "nirs4all", entry["id"]
    for method, declaration in methods.items():
        primary = declaration["primary"]
        for secondary in declaration["secondaries"]:
            assert primary is None or secondary["id"] != primary["id"], method
            if secondary["status"] == "known-divergence":
                assert secondary.get("register_ids"), (method, secondary["id"])
            for entry_id in secondary.get("register_ids", ()):
                entry = entries[entry_id]
                assert entry["method_id"] == method, entry_id
                assert entry["reference_id"] == secondary["id"], entry_id
                assert entry["implementation_kind"] == secondary.get(
                    "implementation_kind", "third-party"
                ), entry_id


def test_documented_reference_discrepancies_annotate_only_the_reproduced_cell():
    path = reference_model.PATH.with_name("discrepancy_register.json")
    entries = json.loads(path.read_bytes())["entries"]
    for entry in entries:
        for claim in entry.get("affected_comparisons", ()):
            witnessed = reference_model.valid_witness(entry, claim["fixture_sha256"])
            key = "reference_discrepancy_ids" if witnessed else "unwitnessed_discrepancy_ids"
            edge = {
                "relation": reference_model.PRIMARY,
                "mode": claim["mode"],
                "metric": claim["metric"],
                "left": "native",
                "right": "ref",
                "status": "fail",
                "delta": 0.125,
                "validation": {
                    "rule": claim["rule"],
                    "reason": claim.get("reason"),
                    "within_budget": False,
                },
            }
            scope = {
                "runs": [{"id": "native"}, {"id": "ref", "reference_id": entry["reference_id"]}],
                "method": entry["method_id"],
                "scenario": claim["scenario"],
                "fixture_sha256": claim["fixture_sha256"],
                "comparisons": [edge],
            }
            reference_model.document_reference_discrepancies(scope)
            # The cell stays a failure with its delta; only the annotation explains it.
            assert edge["status"] == "fail"
            assert entry["id"] in edge[key]
            assert edge["delta"] == 0.125
            for field, changed in (("scenario", "different-fixture"), ("fixture_sha256", "0" * 64)):
                reference_model.document_reference_discrepancies({**scope, field: changed})
                assert key not in edge
            edge["status"] = "pass"
            reference_model.document_reference_discrepancies(scope)
            assert key not in edge


def test_witness_rule_requires_an_independent_implementation_or_precision():
    entry = {
        "implementation": {"package": "ref", "version": "1", "function": "f", "language": "R"},
        "reference_discrepancy": {"mechanism": {"source": "s", "statement": "t"}, "probe_fixtures": []},
    }
    assert not reference_model.valid_witness(entry)
    second = {
        "kind": "second-published-implementation", "comparison": "c", "max_abs_diff": 0.0,
        "within_budget": True, "evidence": "e",
        "implementation": {"package": "other", "version": "1", "function": "g", "language": "Python"},
    }
    precise = {
        "kind": "high-precision-control", "comparison": "c", "max_abs_diff": 1e-12,
        "within_budget": True, "evidence": "e", "digits": 80,
    }
    def with_witness(witness):
        return {**entry, "reference_discrepancy": {**entry["reference_discrepancy"], "witness": witness}}

    assert reference_model.valid_witness(with_witness(second))
    assert reference_model.valid_witness(with_witness(precise))
    same_package = {**second, "implementation": {**second["implementation"], "package": "ref"}}
    assert not reference_model.valid_witness(with_witness(same_package))
    assert not reference_model.valid_witness(with_witness({**precise, "digits": 30}))
    assert not reference_model.valid_witness(with_witness({**precise, "within_budget": False}))
    partial = with_witness({**second, "fixtures": ["a" * 64]})
    assert reference_model.valid_witness(partial, "a" * 64)
    assert not reference_model.valid_witness(partial, "b" * 64)


def test_register_match_without_mechanism_is_not_attributed(monkeypatch):
    original = json.loads(reference_model.PATH.with_name("discrepancy_register.json").read_bytes())
    entry = next(item for item in original["entries"] if item.get("affected_comparisons"))
    stripped = {key: value for key, value in entry.items() if key != "reference_discrepancy"}
    monkeypatch.setattr(reference_model, "_register_entries", lambda: [stripped])
    reference_model._discrepancy_attributions.cache_clear()
    try:
        assert not reference_model._discrepancy_attributions()
    finally:
        monkeypatch.undo()
        reference_model._discrepancy_attributions.cache_clear()
