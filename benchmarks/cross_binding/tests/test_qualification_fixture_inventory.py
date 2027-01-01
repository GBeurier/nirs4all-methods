# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived recipes keep the computation that they recorded."""

import hashlib
import json

import pytest

from benchmarks.cross_binding.qualification_fixture_inventory import read_record


def test_recipe_is_read_verbatim(tmp_path):
    data = json.dumps({"pipeline": [{"operator": "n4m.roles.LWPLS", "params": {"n_neighbors": 7}}]}).encode()
    (tmp_path / "recipe.json").write_bytes(data)
    entry = {"path": "recipe.json", "sha256": hashlib.sha256(data).hexdigest()}
    assert read_record(tmp_path, entry) == json.loads(data)
    (tmp_path / "recipe.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="fixture changed"):
        read_record(tmp_path, entry)
