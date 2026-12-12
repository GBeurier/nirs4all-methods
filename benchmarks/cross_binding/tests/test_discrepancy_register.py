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
