# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the register shape and its links to the reference declarations."""

import json

import jsonschema

from benchmarks.cross_binding import reference_model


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
        if entry["implementation"]["package"] == "nirs4all":
            assert entry["implementation_kind"] == "internal-sdk", entry["id"]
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


def test_documented_reference_defects_are_specific_to_the_reproduced_cell():
    path = reference_model.PATH.with_name("discrepancy_register.json")
    entries = json.loads(path.read_bytes())["entries"]
    for entry in entries:
        for claim in entry.get("affected_comparisons", ()):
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
            reference_model.document_reference_defects(scope)
            assert edge["status"] == reference_model.REFERENCE_DEFECT
            assert entry["id"] in edge["reference_defect_ids"]
            assert edge["delta"] == 0.125
            for key, changed in (("scenario", "different-fixture"), ("fixture_sha256", "0" * 64)):
                reference_model.document_reference_defects({**scope, key: changed})
                assert edge["status"] == "fail"
                assert "reference_defect_ids" not in edge
            edge["status"] = "pass"
            reference_model.document_reference_defects(scope)
            assert edge["status"] == "pass"


def test_register_match_with_wrong_mechanism_is_not_classified(monkeypatch):
    original = json.loads(reference_model.PATH.with_name("discrepancy_register.json").read_bytes())
    entry = next(item for item in original["entries"] if item.get("affected_comparisons"))
    for override in (
        {"nature": "algorithmic-choice"},
        {"compatibility_status": "reproducible-on-domain"},
        {"implemented_rule": ""},
        {"reproduction": ""},
    ):
        def read_bytes(_path):
            return json.dumps({"entries": [{**entry, **override}]}).encode()

        with monkeypatch.context() as patch:
            patch.setattr(type(reference_model.PATH), "read_bytes", read_bytes)
            reference_model._defect_attributions.cache_clear()
            assert not reference_model._defect_attributions()
    reference_model._defect_attributions.cache_clear()
