# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived recipes keep the computation that they recorded."""

import hashlib
import json

import pytest

from benchmarks.cross_binding.qualification_fixture_inventory import read_record


@pytest.mark.parametrize(
    ("operator", "recorded", "expected"),
    [
        ("n4m.roles.LWPLS", {"n_neighbors": 7}, {"n_neighbors": 7, "lambda_in_similarity": 0.0}),
        ("n4m.roles.LWPLS", {"lambda_in_similarity": 2.0}, {"lambda_in_similarity": 2.0}),
        ("n4m.roles.SparsePLSDA", {}, {"classifier": "indicator"}),
        ("n4m.roles.POPPLS", {"max_components": 2}, {"max_components": 2, "cv": 3}),
        ("sklearn_reference.WeightedLocalPLS", {"n_neighbors": 7}, {"n_neighbors": 7}),
    ],
)
def test_former_defaults_fill_only_missing_settings(tmp_path, operator, recorded, expected):
    data = json.dumps({"pipeline": [{"operator": operator, "params": recorded}]}).encode()
    (tmp_path / "recipe.json").write_bytes(data)
    entry = {"path": "recipe.json", "sha256": hashlib.sha256(data).hexdigest()}
    assert read_record(tmp_path, entry)["pipeline"][0]["params"] == expected
