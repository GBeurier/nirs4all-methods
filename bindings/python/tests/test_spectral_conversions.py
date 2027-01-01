"""Spectral conversions against external references (frozen fixture).

``parity/spectral_conversions/generate.py`` computed every expected output
with an independent library (photobiology, mdatools, astropy, scipy, specdal,
spectrolab, prospectr, asdreader); this test replays the fixture through the
generic roles without those libraries installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from parity.spectral_conversions.replay import _unhex, replay

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "parity"
    / "fixtures"
    / "spectral_conversions_external_v1.json"
)
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_matches_external_reference(case):
    got, axis = replay(case)
    np.testing.assert_allclose(
        got,
        _unhex(case["expected"]),
        rtol=case["rtol"],
        atol=case["atol"],
        err_msg=case["reference"],
    )
    if axis is not None:
        np.testing.assert_allclose(
            axis, _unhex(case["expected_axis"]), rtol=case["axis_rtol"]
        )


def test_every_conversion_has_an_external_reference():
    covered = {case["method_id"] for case in CASES}
    assert covered == {
        "preprocessing.signal_conversion.to_absorbance",
        "preprocessing.signal_conversion.from_absorbance",
        "preprocessing.signal_conversion.kubelka_munk",
        "preprocessing.signal_conversion.from_kubelka_munk",
        "preprocessing.signal_conversion.percent_to_fraction",
        "preprocessing.signal_conversion.fraction_to_percent",
        "preprocessing.signal_conversion.reflectance_from_references",
        "preprocessing.signal_conversion.splice_correction",
        "preprocessing.resampling.resampler",
        "preprocessing.resampling.axis_unit_conversion",
    }


def test_fit_result_is_not_state():
    est = roles.AxisUnitConversion(source_unit="nm", target_unit="cm-1")
    X = np.array([[1.0, 2.0]])
    est.fit(X, axis=np.array([1000.0, 2000.0]))
    np.testing.assert_array_equal(est.fit_result_["axis"], [[5000.0, 10000.0]])
    np.testing.assert_array_equal(est.fit_result_["source_columns"], [1, 0])
    # The converted axis gives meaning to the output columns: an import rebuilds it.
    replay = type(est).from_n4me(est.to_n4me())
    np.testing.assert_array_equal(replay.fit_result_["axis"], [[5000.0, 10000.0]])
    assert roles.SNV().fit(X).fit_result_ is None


def test_inverse_kubelka_munk_does_not_overflow():
    values = np.array([[0.0, 1e99, 1e101, 1e160, 1e300]])
    got = roles.FromKubelkaMunk().fit_transform(values)
    np.testing.assert_allclose(got[0, 1:] * values[0, 1:], 0.5 * got[0, 0], rtol=1e-13)
