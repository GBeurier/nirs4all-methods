# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published Dex conversion on the explicitly unfloored native profile."""

import numpy as np
import pytest


@pytest.mark.parametrize("percent", [False, True])
def test_unfloored_absorbance_matches_astropy_dex(percent):
    units = pytest.importorskip("astropy.units")
    from n4m.roles import ToAbsorbance

    reference_unit = units.percent if percent else units.dimensionless_unscaled
    transmittance = np.array([[-0.1, -0.0, 0.0, 1e-14, 0.5, 1.0, 4.0]])
    values = 100 * transmittance if percent else transmittance
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = -(values * reference_unit).to_value(units.dex())
    actual = ToAbsorbance(is_percent=percent, epsilon=0.0).fit_transform(values)
    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=1e-10)
    default = ToAbsorbance(is_percent=percent).fit_transform(values)
    assert default[0, 3] == pytest.approx(10.0, abs=1e-12)
    mask = np.isfinite(reference)
    print(
        f"Astropy Dex: absolute max {np.max(abs(actual[mask] - reference[mask])):.16g}"
    )
