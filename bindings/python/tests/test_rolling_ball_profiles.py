# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Native contract checks for variable radii and half-even rounding."""

import numpy as np
import pytest
from n4m import N4MError
from n4m.roles import RollingBall


def test_kneen_uses_each_radius_in_all_passes_and_rounds_the_background():
    spectra = np.array([[2, 3, 3, 4], [1, 2, 2, 3], [-1, 0, 0, 1]], dtype=float)
    widths = (1, 1, 0, 1)
    model = RollingBall(preset="kneen_1996", channel_half_widths=widths)
    # First windows contain two opened samples. Their mean ties at 2.5, 1.5 and -0.5.
    expected_background = np.array([[2, 3, 3, 3], [2, 2, 2, 2], [0, 0, 0, 0]])
    np.testing.assert_array_equal(
        model.fit_transform(spectra), spectra - expected_background
    )

    np.testing.assert_array_equal(
        model.transform(spectra[::-1].copy()), (spectra - expected_background)[::-1]
    )

    floating = RollingBall(
        radius_rule="per_channel", channel_half_widths=widths, round_background=False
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
    automatic = RollingBall(radius_rule="per_channel", round_background=False).fit_transform(
        spectra
    )
    np.testing.assert_array_equal(automatic[:, :267], 0)
    assert np.any(automatic[:, 268:] != 0)


def test_kneen_rejects_mismatched_half_width_vector():
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        RollingBall(preset="kneen_1996", channel_half_widths=(1, 2)).fit(
            np.ones((2, 3))
        )


@pytest.mark.parametrize("edge", ["linear_extrapolate", "staggered_recurrence"])
def test_per_channel_requires_truncation(edge):
    with pytest.raises(N4MError, match=f"is not implemented with edge_mode={edge}"):
        RollingBall(radius_rule="per_channel", edge_mode=edge).fit(np.ones((2, 20)))


@pytest.mark.parametrize("edge", ["truncate", "linear_extrapolate", "staggered_recurrence"])
def test_fixed_radius_rounds_only_on_request(edge):
    x = (np.arange(30.0) / 4)[None, :]
    params = dict(edge_mode=edge, half_window=3, smooth_half_window=2)
    background = x - RollingBall(**params).fit_transform(x)
    rounded = RollingBall(**params, round_background=True).fit_transform(x)
    np.testing.assert_array_equal(rounded, x - np.rint(background))
