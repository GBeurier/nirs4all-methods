# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published orthogonalization references: Python pyopls OPLS (the native OSC) and R rchemo::eposvd (the native EPO)."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.published_references import runtime

OSC_PYOPLS = "Python pyopls.OPLS"
EPO_RCHEMO = "R rchemo::eposvd"
EPO_PYCALTRANSFER = "Python pycaltransfer.caltransfer.epo_fit"

OSC_MAPPING = {
    "n_components": "n_components",
    "scale=True": "scale=True, output returned to the input scale (x * x_std_ + x_mean_)",
}
OSC_DOMAIN = (
    "scale=True and centred rank above n_components; the native scale=False applies no centring while "
    "pyopls scale=False still centres, and a rank-1 centred X has no orthogonal variation (pyopls then normalises rounding noise)"
)
EPO_MAPPING = {
    "n_components": "nlv",
    "differences='groups'": "D = rows minus their group means, the matrix handed to eposvd (the native builds the same D)",
    "scale=False": "corrected = X %*% M",
    "scale=True": "corrected = (X - m) %*% M + m with m the calibration mean (centring is the native's own option)",
}


def native_osc(
    x: np.ndarray,
    y: np.ndarray,
    evaluate: np.ndarray,
    *,
    n_components: int,
    scale: bool = True,
) -> np.ndarray:
    from n4m import roles

    return np.asarray(
        roles.OSC(n_components=n_components, scale=scale).fit(x, y).transform(evaluate)
    )


def osc_pyopls(
    x: np.ndarray, y: np.ndarray, evaluate: np.ndarray, *, n_components: int
) -> np.ndarray:
    """pyopls's O-PLS filter (Trygg & Wold 2002; equal to the libPLS MATLAB code), returned on the input scale."""
    from pyopls import OPLS

    model = OPLS(n_components=n_components, scale=True).fit(x, y)
    return model.transform(evaluate) * model.x_std_ + model.x_mean_


def native_epo(
    x: np.ndarray,
    groups: np.ndarray,
    evaluate: np.ndarray,
    *,
    n_components: int,
    scale: bool,
) -> np.ndarray:
    from n4m import roles

    estimator = roles.EPO(scale=scale, n_components=n_components, differences="groups")
    return np.asarray(estimator.fit(x, groups=groups).transform(evaluate))


def group_differences(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The rows of ``x`` minus the mean of their group (Roger's difference spectra between conditions)."""
    codes, inverse = np.unique(groups, return_inverse=True)
    means = np.stack([x[inverse == k].mean(axis=0) for k in range(len(codes))])
    return x - means[inverse]


def epo_rchemo(
    x: np.ndarray,
    groups: np.ndarray,
    evaluate: np.ndarray,
    *,
    n_components: int,
    scale: bool,
) -> tuple[np.ndarray, runtime.Run]:
    run = runtime.run_r(
        "orthogonalization",
        "eposvd",
        {"D": group_differences(x, groups)},
        {"nlv": n_components},
    )
    matrix = run.outputs["M"]
    if not scale:
        return evaluate @ matrix, run
    centre = x.mean(axis=0)
    return (evaluate - centre) @ matrix + centre, run


def epo_pycaltransfer(
    x: np.ndarray,
    groups: np.ndarray,
    evaluate: np.ndarray,
    *,
    n_components: int,
    scale: bool,
) -> np.ndarray:
    """pycaltransfer's EPO from the same difference rows (X_primary - X_secondary = D)."""
    from pycaltransfer.caltransfer import epo_fit

    difference = group_differences(x, groups)
    matrix, _ = epo_fit(difference, np.zeros_like(difference), epo_ncp=n_components)
    if not scale:
        return evaluate @ matrix
    centre = x.mean(axis=0)
    return (evaluate - centre) @ matrix + centre
