# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published row standardization with sample and population variance."""

from warnings import catch_warnings, filterwarnings

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, py_version, run_r


def scipy_snv(x: np.ndarray) -> dict:
    version = py_version("scipy")
    from scipy.stats import zscore

    with catch_warnings():
        filterwarnings(
            "ignore", message="Precision loss occurred", category=RuntimeWarning
        )
        values = zscore(x, axis=1, ddof=0)
    return {"outputs": {"spectra": values}, "versions": {"scipy": version}}


def snv_case(width: int, ddof: int, constant: bool = False) -> Case:
    rng = np.random.default_rng(width)
    x = rng.normal(size=(8, width)) * np.arange(1, 9)[:, None] + np.arange(8)[:, None]
    if constant:
        x = np.full((1, width), 3.25)
    params = {"ddof": ddof}
    stock = ddof == 0

    def native():
        from n4m import roles

        return {"spectra": roles.SNV(**params).fit(x).transform(x)}

    return Case(
        "preprocessing.scatter.snv",
        "python-scipy-stats-zscore" if stock else "r-prospectr-standardnormalvariate",
        "secondary" if stock else "primary",
        "scipy.stats.zscore" if stock else "prospectr::standardNormalVariate",
        f"p{width}-ddof{ddof}-{'constant' if constant else 'varying'}",
        (lambda: scipy_snv(x)) if stock else (lambda: run_r("snv.R", {"X": x})),
        native,
        {"spectra": "spectra"},
        params,
        "Mean-centering and scaling by row. scipy zscore(axis=1, ddof=0); "
        "prospectr uses sample variance (ddof=1).",
        domain_note="Published zero-spread row yields NaN; Methods returns zero."
        if constant
        else "",
    )


def cases():
    for ddof in (0, 1):
        for width in (7, 64):
            yield snv_case(width, ddof)
        yield snv_case(7, ddof, constant=True)
