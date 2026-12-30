"""Regression checks for live role evidence and its release replay."""

import json

import numpy as np
import pytest

from benchmarks.cross_binding import live_role_references as live
from catalog.scripts.validation_status import direct_native_reference


def test_replay_requires_every_measured_native_comparison(tmp_path, monkeypatch):
    library = tmp_path / "lib"
    library.write_bytes(b"test runtime")
    revision = "a" * 40
    digest = live.sha256(library)
    pins = dict(line.split("==") for line in live.LOCK.read_text().splitlines() if line)
    monkeypatch.setattr(live, "version", lambda lib: pins[lib.lower()])
    monkeypatch.setattr(live, "measure", lambda *_: ({"X": live.mat([1])}, {}, [1.0], [1.0]))
    receipt = live.collect(tmp_path, {"revision": revision, "library": library})
    path = tmp_path / live.ARTIFACT
    path.write_text(json.dumps(receipt))
    check, issues = live.verify(tmp_path, revision, digest, None)
    assert not issues
    assert len(set(check["direct_reference_scenario_ids"])) == 7
    assert all(direct_native_reference(row, revision) for row in receipt["cells"])
    assert live.verify(tmp_path, revision, "0" * 64, None)[1]
    row = receipt["cells"].pop()
    path.write_text(json.dumps(receipt))
    assert live.verify(tmp_path, revision, digest, None)[1]
    row["operands"]["native_c_abi"]["output"] = live.Store(tmp_path).array([1.5])
    receipt["cells"].append(row)
    path.write_text(json.dumps(receipt))
    assert live.verify(tmp_path, revision, digest, None)[1]


def test_relative_tolerance_is_checked_per_element():
    with pytest.raises(ValueError, match="comparison failed"):
        live.comparison(np.array([2.0, 1000.0]), np.array([1.0, 1000.0]), "test", 0.0, 0.01)
