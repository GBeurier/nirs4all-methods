# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published signal-conversion reference: astropy.units Dex for the native ToAbsorbance."""

from __future__ import annotations

import numpy as np

ASTROPY = "Python astropy.units.Dex"
MAPPING = {
    "is_percent": "input expressed in astropy's percent unit, converted to a fraction before the logarithm",
    "epsilon": "floor of the transmittance fraction before astropy.units.Dex (np.maximum(fraction, epsilon)); epsilon is in fractional units for both input encodings",
    "clip_negative": "no effect: values at or below zero fall to the epsilon floor in either setting",
}
DIVERGENCE = "astropy.units.Dex has no floor: transmittance at or below zero gives -inf or NaN, so the epsilon floor is applied by the caller"


def native_to_absorbance(
    x: np.ndarray, *, is_percent: bool, epsilon: float, clip_negative: bool
) -> np.ndarray:
    from n4m import roles

    return np.asarray(
        roles.ToAbsorbance(
            is_percent=is_percent, epsilon=epsilon, clip_negative=clip_negative
        )
        .fit(x)
        .transform(x)
    )


def absorbance_astropy(
    x: np.ndarray, *, is_percent: bool, epsilon: float
) -> np.ndarray:
    """-Dex(max(T, epsilon)): the absorbance of a transmittance or reflectance by astropy's decadic logarithmic unit."""
    import astropy.units as u

    fraction = (
        (x * u.percent).to_value(u.dimensionless_unscaled)
        if is_percent
        else np.asarray(x, dtype=np.float64)
    )
    return -u.Dex(np.maximum(fraction, epsilon) * u.dimensionless_unscaled).to_value(
        u.dex(u.dimensionless_unscaled)
    )
