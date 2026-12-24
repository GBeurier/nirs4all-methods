"""Models saved by the published releases 1.5.1, 1.6.1 and 1.10.0.

Each state of ``parity/fixtures/n4me_earlier_releases.json`` was written, with its
transform of ``x_test``, by the PyPI package of its release.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from n4m import N4MError, roles

FIXTURE = (
    Path(__file__).resolve().parents[3] / "parity/fixtures/n4me_earlier_releases.json"
)
DOC = json.loads(FIXTURE.read_text(encoding="utf-8"))
CORRECTED = {
    "preprocessing.alignment.cow_align",
    "preprocessing.alignment.icoshift_align",
    "preprocessing.orthogonalization.epo",
    "preprocessing.scatter.emsc",
}
FIT_AGAIN = "The model was saved by an earlier release of Methods: fit it again"


def _cases(loads):
    return [
        pytest.param(case, id=f"{case['method_id']}-{case['release']}")
        for case in DOC["cases"]
        if case["loads"] == loads
    ]


@pytest.mark.parametrize("case", _cases(loads=False))
def test_state_of_a_changed_method_is_refused(case):
    with pytest.raises(N4MError) as error:
        roles.NativeEstimator.from_n4me(base64.b64decode(case["n4me_base64"]))
    assert FIT_AGAIN in str(error.value)
    if case["method_id"] in CORRECTED:
        assert error.value.status_name == "VERSION_INCOMPATIBLE"
        assert (
            f"release 1.10 corrected the calculation of '{case['method_id']}'"
            in str(error.value)
        )
    else:  # the parameters changed: 'formulation' and 'tau'
        assert error.value.status_name == "CORRUPT_BUFFER"
        assert "parameter" in str(error.value)


@pytest.mark.parametrize("case", _cases(loads=True))
def test_state_of_an_unchanged_calculation_loads(case):
    """Release 1.10.0, and icoshift without a shift, which returns the spectra."""
    est = roles.NativeEstimator.from_n4me(base64.b64decode(case["n4me_base64"]))
    np.testing.assert_allclose(
        est.transform(np.asarray(DOC["x_test"])),
        case["transform"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_every_corrected_method_has_refused_and_accepted_states():
    for loads, releases in ((False, {"1.5.1", "1.6.1"}), (True, {"1.10.0"})):
        found = {
            (c["method_id"], c["release"]) for c in DOC["cases"] if c["loads"] == loads
        }
        assert {(m, r) for m in CORRECTED for r in releases} <= found
