# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published scatter-correction references: prospectr (SNV, MSC), pls (MSC) and the EMSC package.

Every reference is fitted on the calibration rows and applied to the held-out rows, the way the n4m role is.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.published_references import runtime

SNV_PROSPECTR = "R prospectr::standardNormalVariate"
MSC_PROSPECTR = "R prospectr::msc"
MSC_PLS = "R pls::msc"
EMSC_PACKAGE = "R EMSC::EMSC"

# What each package callable can express of the native options. The native call uses exactly these.
SNV_MAPPING = {"with_mean": True, "with_std": True, "ddof": 1}
SNV_DOMAIN = (
    "Centre and divide by the sample standard deviation (ddof 1) on rows with positive variance. "
    "prospectr has no ddof 0, centre-only or scale-only form and returns NaN on a constant row."
)
MSC_MAPPING = {"reference": "mean of the calibration rows", "intercept": True}
EMSC_MAPPING = {
    "reference": "mean of the calibration rows",
    "degree": "degree (the constant term is part of both models)",
    "abscissa": "column index 1..p (EMSC_model default); the native index scaled to [-1, 1] spans the same space",
}


def native_snv(fit: np.ndarray, evaluate: np.ndarray, **options) -> np.ndarray:
    from n4m import roles

    return np.asarray(
        roles.SNV(**{**SNV_MAPPING, **options}).fit(fit).transform(evaluate)
    )


def native_msc(fit: np.ndarray, evaluate: np.ndarray) -> np.ndarray:
    from n4m import roles

    return np.asarray(roles.MSC().fit(fit).transform(evaluate))


def native_emsc(
    fit: np.ndarray, evaluate: np.ndarray, *, degree: int = 2
) -> np.ndarray:
    from n4m import roles

    return np.asarray(roles.EMSC(degree=degree).fit(fit).transform(evaluate))


def snv_prospectr(evaluate: np.ndarray) -> runtime.Run:
    return runtime.run_r("scatter", "snv_prospectr", {"evaluate": evaluate}, {})


def msc_prospectr(fit: np.ndarray, evaluate: np.ndarray) -> runtime.Run:
    return runtime.run_r(
        "scatter", "msc_prospectr", {"fit": fit, "evaluate": evaluate}, {}
    )


def msc_pls(fit: np.ndarray, evaluate: np.ndarray) -> runtime.Run:
    return runtime.run_r("scatter", "msc_pls", {"fit": fit, "evaluate": evaluate}, {})


def emsc_package(
    fit: np.ndarray, evaluate: np.ndarray, *, degree: int = 2
) -> runtime.Run:
    return runtime.run_r(
        "scatter",
        "emsc_package",
        {"fit": fit, "evaluate": evaluate},
        {"degree": degree},
    )
