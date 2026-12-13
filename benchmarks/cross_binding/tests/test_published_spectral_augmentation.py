# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import numpy as np
import pytest

from benchmarks.cross_binding.model_references.common import run_case
from benchmarks.cross_binding.model_references.spectral_augmentation import cases

CASES = tuple(cases())


def profiles(*methods):
    return pytest.mark.parametrize(
        "case",
        [case for case in CASES if case.method.rsplit(".", 1)[-1] in methods],
        ids=lambda case: case.id,
    )


def measure(case):
    result = run_case(case)
    if result["status"] == "skipped":
        pytest.skip(result["reason"])
    print(json.dumps(result))
    return result


@profiles("instrument_broaden")
def test_instrument_broaden(case):
    assert measure(case)["status"] == "within"


@profiles("unsharp_mask")
def test_unsharp_mask(case):
    assert measure(case)["status"] == "within"


@profiles("linear_drift", "poly_drift", "scatter_sim_msc")
def test_scatter_shift(case):
    assert measure(case)["status"] == "within"


@profiles("gauss_jitter")
def test_gauss_jitter(case):
    assert measure(case)["status"] == "within"


@profiles("channel_dropout")
def test_channel_dropout(case):
    assert measure(case)["status"] == "within"


@profiles("random_x_op")
def test_random_x_op(case):
    assert measure(case)["status"] == "within"
    expected = case.reference()["outputs"]["X"]
    actual = case.native()["X"]
    assert expected.dtype == np.float32
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(expected, actual)
