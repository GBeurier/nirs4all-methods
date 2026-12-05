"""Both execution modes run the pinned authors' BEADS toolbox, and only that archive."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.cross_binding import spectral_live_evidence as live
from benchmarks.cross_binding import validation_limits as limits

TOOLBOX_SHA256 = "e4536acb5586e9874e17ad3254c4a5d278725669db4f8da84775ff83609cf8f5"


def test_the_pinned_identity_is_one_value_across_the_producer_the_recognizer_and_the_gate():
    from benchmarks.cross_binding import verify_release_evidence as gate

    assert live.BEADS_TOOLBOX_SHA256 == limits.BEADS_TOOLBOX_SHA256 == gate.BEADS_TOOLBOX_SHA256 == TOOLBOX_SHA256
    assert live.BEADS_TOOLBOX_VERSION == limits.BEADS_REFERENCE_VERSIONS["BEADS toolbox"] == "2014-10-29"


def test_the_sdk_mode_reference_runs_the_same_checked_archive_as_the_direct_mode():
    run_transform = pytest.importorskip("benchmarks.cross_binding.run_transform_qualification")

    assert run_transform.REFERENCE_FUNCTIONS["BEADS toolbox.beads"] is run_transform.beads_toolbox_reference
    assert run_transform.octave_beads is live.octave_beads


@pytest.mark.parametrize("mode", ["direct", "sdk"])
def test_another_archive_is_refused_before_octave_runs(tmp_path, monkeypatch, mode):
    other = tmp_path / "BEADS_toolbox.zip"
    other.write_bytes(b"not the authors' toolbox")
    monkeypatch.setenv("N4M_BEADS_TOOLBOX", str(other))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("Octave must not start"))
    x = np.zeros((1, 8))
    if mode == "direct":
        reference = live.octave_beads
    else:
        run_transform = pytest.importorskip("benchmarks.cross_binding.run_transform_qualification")
        reference = run_transform.REFERENCE_FUNCTIONS["BEADS toolbox.beads"]

    def call():
        return reference(x) if mode == "direct" else reference(x, axis=None)

    with pytest.raises(ValueError, match="unexpected SHA-256"):
        call()
    monkeypatch.delenv("N4M_BEADS_TOOLBOX")
    with pytest.raises(ValueError, match="Set N4M_BEADS_TOOLBOX"):
        call()
