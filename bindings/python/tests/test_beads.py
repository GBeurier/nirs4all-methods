# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Test the public BEADS transforms against the independent recurrence."""

import numpy as np
import pytest
from n4m import roles
from n4m.transform.baseline import BEADS


@pytest.mark.parametrize("transformer", [BEADS, roles.BEADS])
def test_beads_reweighted_peak_precision(transformer):
    """Preserve the 50/80-digit control on the native 30-update test row."""
    i = np.arange(96)
    signal = (100 + (37 * i**2 + 17 * i) % 101) / 8
    signal[[0, -1]] = 0
    model = transformer(lam_0=0.15, lam_1=0.5, lam_2=0.5, max_iter=29, tol=0.0)
    corrected = model.fit_transform(signal[None, :])
    np.testing.assert_allclose(
        corrected[0, [0, 11, 48, 95]],
        [-0.012856799202985358, 14.609273420388352, 13.658866846182638, -0.012856453431833385],
        atol=3e-13,
        rtol=0,
    )
