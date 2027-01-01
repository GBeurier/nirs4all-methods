# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Observed-entry mixOmics PLS and a mean-imputed SIMPLS variant."""

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, native_model, run_r
from benchmarks.cross_binding.model_references.pls import data, r_pls

METHOD = "models.specialized.missing_aware_nipals"
TOL = 1e-26
MAX_ITER = 10_000


def inputs(responses: int, stress: bool):
    x, y, query = data(710 + responses, 40, 12, 4, responses)
    rng = np.random.default_rng(413)
    mask = rng.random(x.shape) < (0.12 if stress else 0.15)
    if stress:
        mask[0, :9] = True
        mask[:28, 1] = True
    x[mask] = np.nan
    query[0, :9] = np.nan
    query[1, :] = np.nan
    return x, y, query


def mixomics(x, y, query, k, *, tight=True, max_iter=None):
    options = {"ncomp": k, "scale": False}
    if tight:
        options.update(tol=TOL, max_iter=MAX_ITER)
    if max_iter is not None:
        options["max_iter"] = max_iter
    return run_r("mixomics_pls.R", {"X": x, "Y": y, "Xt": query}, options)


def native_predictions(x, y, query, k, **options):
    model = native_model("MissingAwareNIPALS", {"n_components": k, **options}, x, y)
    return {"predictions": np.reshape(model.predict(query), (len(query), y.shape[1]))}


def nipals_case(responses: int, k: int, stress: bool) -> Case:
    x, y, query = inputs(responses, stress)

    def reference():
        result = mixomics(x, y, query, k)
        if np.any(result["outputs"]["iterations"] > MAX_ITER):
            raise RuntimeError("mixOmics hit the iteration limit before convergence")
        return result

    return Case(
        METHOD,
        "r-mixomics-pls-observed",
        "primary",
        "mixOmics::pls(mode='regression', scale=FALSE)",
        f"q{responses}-k{k}-{'sparse-row-and-column' if stress else 'scattered'}",
        reference,
        lambda: native_predictions(x, y, query, k, loadings="zero_filled"),
        {"predictions": "predictions"},
        {"n_components": k, "loadings": "zero_filled"},
        "Complete responses and observed-entry fitting. Use tol=1e-26 and max.iter=10000 "
        "to match native convergence. Stock predict centers using training means and sets "
        "missing centered entries to zero; test complete, partial and entirely missing query rows.",
    )


def mean_imputed_simpls_variant() -> Case:
    k = 2
    x, y, query = inputs(3, True)
    mean = np.nanmean(x, axis=0)

    return Case(
        METHOD,
        "r-mean-imputed-simpls",
        "variant",
        "Mean-imputed pls::simpls.fit",
        "q3-k2-sparse-row-and-column",
        lambda: r_pls(
            "plsr",
            "simpls",
            np.where(np.isnan(x), mean, x),
            y,
            np.where(np.isnan(query), mean, query),
            k,
            False,
            False,
        ),
        lambda: native_predictions(x, y, query, k),
        {"predictions": "predictions"},
        {"n_components": k},
        "Fill training and held-out missing cells with calibration-column means before SIMPLS.",
    )


def mixomics_compatibility_case(
    responses: int, k: int, stress: bool, *, short: bool = False, missing_y: bool = False
) -> Case:
    x, y, query = inputs(responses, stress)
    if missing_y:
        y = y.copy()
        y[[0, 3, 5], 0] = np.nan
        y[8, :] = np.nan
        if responses > 1:
            y[[2, 9], 1] = np.nan
    max_iter = 1 if short else 100
    options = {
        "tol": 1e-6,
        "max_iter": max_iter + 1,
        "on_exhaustion": "keep_last",
        "loadings": "zero_filled",
        "missing_response": "observed_entries" if missing_y else "drop_rows",
    }

    def reference():
        result = mixomics(x, y, query, k, tight=False, max_iter=max_iter if short else None)
        if short and not np.any(result["outputs"]["iterations"] == max_iter + 1):
            raise RuntimeError("The reference did not exercise iteration exhaustion")
        return result

    mode = "max-iter-one" if short else "missing-y" if missing_y else "stock-defaults"
    return Case(
        METHOD,
        "r-mixomics-pls-observed",
        "primary",
        "mixOmics::pls(mode='regression', scale=FALSE)",
        f"q{responses}-k{k}-{'sparse' if stress else 'scattered'}-{mode}",
        reference,
        lambda: native_predictions(x, y, query, k, **options),
        {"predictions": "predictions"},
        {"n_components": k, **options},
        "Use tol=1e-6 and match max.iter. The package returns its last iterate "
        "after max.iter + 1 sweeps; observed entries are used in each block.",
    )


def cases():
    for stress in (False, True):
        for responses in (1, 2, 3):
            for k in (1, 2, 3):
                # This stress design has no converged second component in either
                # implementation at the matched iterative settings.
                if stress and responses == 2 and k > 1:
                    continue
                yield nipals_case(responses, k, stress)
                yield mixomics_compatibility_case(responses, k, stress)
    yield mixomics_compatibility_case(2, 2, True, short=True)
    yield mixomics_compatibility_case(1, 2, True, missing_y=True)
    yield mixomics_compatibility_case(2, 3, False, missing_y=True)
    yield mean_imputed_simpls_variant()
