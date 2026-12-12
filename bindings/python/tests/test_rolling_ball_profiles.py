# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Native contract checks for variable radii and half-even rounding."""

import numpy as np
import pytest
from n4m import N4MError
from n4m.roles import RollingBall


def test_kneen_uses_each_radius_in_all_passes_and_rounds_the_background():
    spectra = np.array([[2, 3, 3, 4], [1, 2, 2, 3], [-1, 0, 0, 1]], dtype=float)
    widths = (1, 1, 0, 1)
    model = RollingBall(profile="kneen_1996", channel_half_widths=widths)
    # First windows contain two opened samples. Their mean ties at 2.5, 1.5 and -0.5.
    expected_background = np.array([[2, 3, 3, 3], [2, 2, 2, 2], [0, 0, 0, 0]])
    np.testing.assert_array_equal(
        model.fit_transform(spectra), spectra - expected_background
    )

    floating = RollingBall(
        profile="kneen_1996", channel_half_widths=widths, round_background=False
    ).fit_transform(spectra)
    np.testing.assert_allclose(
        spectra - floating,
        [[2.5, 8 / 3, 3, 3], [1.5, 5 / 3, 2, 2], [-0.5, -1 / 3, 0, 0]],
        atol=1e-12,
        rtol=0,
    )


def test_kneen_calibration_and_empty_radius_domain():
    # The published calibration yields negative radii at low channels. The
    # role defines those channels as radius zero to keep all windows nonempty.
    width = 280
    spectra = np.tile(np.arange(width, dtype=float), (2, 1))
    automatic = RollingBall(profile="kneen_1996", round_background=False).fit_transform(
        spectra
    )
    np.testing.assert_array_equal(automatic[:, :267], 0)
    assert np.any(automatic[:, 268:] != 0)


def test_kneen_rejects_mismatched_half_width_vector():
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        RollingBall(profile="kneen_1996", channel_half_widths=(1, 2)).fit(
            np.ones((2, 3))
        )
