"""Portable qualification receipts are decoded without loading their binaries."""

import shutil

import pytest

from benchmarks.cross_binding.qualify_binding_roles import artifact, verify_artifact


def test_artifact_can_move_with_the_evidence(tmp_path):
    source = tmp_path / "source.log"
    source.write_text("measured")
    staged = tmp_path / "staged"
    receipt = artifact(staged, source)
    destination = tmp_path / "destination"
    shutil.move(staged, destination)
    source.unlink()
    assert verify_artifact(destination, receipt).read_text() == "measured"


def test_invalid_artifact_paths_and_digests_are_refused(tmp_path):
    source = tmp_path / "source.log"
    source.write_text("measured")
    staged = tmp_path / "staged"
    receipt = artifact(staged, source)
    for path in (str(source), f"payloads/{receipt['sha256']}/../source.log"):
        with pytest.raises(ValueError, match="Invalid"):
            verify_artifact(staged.resolve(), {**receipt, "path": path})
    payload = staged / receipt["path"]
    payload.write_text("changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact(staged.resolve(), receipt)
    payload.unlink()
    payload.symlink_to(source)
    with pytest.raises(ValueError, match="symlinks"):
        verify_artifact(staged.resolve(), receipt)
