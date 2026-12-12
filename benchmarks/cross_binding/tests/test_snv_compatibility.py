# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published undefined-row conventions for standard normal variate."""

import numpy as np
import pytest

from benchmarks.cross_binding.model_references.common import run_case
from benchmarks.cross_binding.model_references.snv import snv_case


@pytest.mark.parametrize("ddof", [0, 1])
def test_published_constant_row(ddof):
    cell = run_case(snv_case(7, ddof, constant=True))
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "within", cell


def test_nan_policy_is_only_for_scaling():
    from n4m import roles

    x = np.full((1, 7), 3.25)
    np.testing.assert_array_equal(roles.SNV().fit_transform(x), np.zeros_like(x))
    center = roles.SNV(with_std=False, zero_spread="nan")
    np.testing.assert_array_equal(center.fit_transform(x), np.zeros_like(x))
