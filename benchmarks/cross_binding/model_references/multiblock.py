# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Multiblock regressions against their published implementations.

MB-PLS and the standardized SIMPLS profile: R multiblock::mbpls (Liland), Python
mbpls, ade4::mbpls, MBAnalysis::MBPLS. ROSA and SO-PLS: R multiblock::rosa and
multiblock::sopls. O2PLS: R OmicsPLS::o2m. Blocks are contiguous column ranges
of equal width; every reference is fitted on the calibration rows and predicts
the held-out rows with the calibration preprocessing.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    py_version,
    run_r,
    spectra,
)
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate

BLOCKS = [8, 8, 8]
STANDARDIZED_PRIMARY = "r-r-multiblock-mbpls-with-calibration-only-scaling-and-sqrtn"


def block_data(seed: int, responses: int, rows: int = 40, test: int = 15, sizes=BLOCKS):
    """Blocks sharing latent factors; responses depend on several of them."""
    X, y, scores = spectra(seed, rows + test, sum(sizes), k=4)
    rng = np.random.default_rng(seed + 100)
    columns = [y] + [
        scores @ rng.normal(size=scores.shape[1]) + 0.05 * rng.normal(size=rows + test)
        for _ in range(responses - 1)
    ]
    Y = np.column_stack(columns)
    return X[:rows], Y[:rows], X[rows:]


def native_predict(
    role: str, params: dict, X, Y, Xt, sizes=BLOCKS, blocks=True
) -> dict:
    from n4m import roles

    fit_inputs = {"blocks": sizes} if blocks else {}
    model = getattr(roles, role)(**params).fit(
        X, Y if Y.shape[1] > 1 else Y.ravel(), **fit_inputs
    )
    return {
        "predictions": np.asarray(model.predict(Xt), dtype=float).reshape(len(Xt), -1),
        "calibration": np.asarray(model.predict(X), dtype=float).reshape(len(X), -1),
    }


def r_multiblock(X, Y, Xt, **params):
    return run_r("multiblock_refs.R", {"X": X, "Y": Y, "Xt": Xt}, params)


def python_mbpls(X, Y, Xt, ncomp, standardized, sizes=BLOCKS):
    """Python mbpls (NIPALS, regression-derived superweights).

    The unscaled profile centres blocks and responses on the calibration rows
    before the call; the standardized profile lets the library standardize.
    mbpls 1.0.4 passes ``force_all_finite`` to ``check_array``, which newer
    scikit-learn renames: only that keyword is translated, the library itself
    is not modified.
    """
    import inspect

    from mbpls import mbpls as module
    from sklearn.utils import validation

    if "force_all_finite" not in inspect.signature(validation.check_array).parameters:
        original = module.check_array
        if not getattr(original, "n4m_keyword_translation", False):

            def check_array(*args, force_all_finite=None, **kwargs):
                if force_all_finite is not None:
                    kwargs["ensure_all_finite"] = force_all_finite
                return original(*args, **kwargs)

            check_array.n4m_keyword_translation = True
            module.check_array = check_array
    edges = np.cumsum([0, *sizes])
    split = lambda M: [M[:, edges[i] : edges[i + 1]] for i in range(len(sizes))]
    model = module.MBPLS(n_components=ncomp, method="NIPALS", standardize=standardized)
    if standardized:
        model.fit(split(X), Y)
        prediction = np.asarray(model.predict(split(Xt)))
    else:
        x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
        model.fit(split(X - x_mean), Y - y_mean)
        prediction = np.asarray(model.predict(split(Xt - x_mean))) + y_mean
    return {
        "outputs": {"predictions": prediction.reshape(len(Xt), -1)},
        "versions": {"mbpls": py_version("mbpls")},
    }


def mb_pls_cases():
    profiles = {
        "models.multiblock.mb_pls": ("MBPLS", False),
        "models.multiblock.mb_pls_standardized_simpls": (
            "MBPLSStandardizedSIMPLS",
            True,
        ),
    }
    for method, (role, standardized) in profiles.items():
        for responses in (1, 2):
            X, Y, Xt = block_data(40 + responses, responses)
            for ncomp in (2, 3):
                params = {"n_components": ncomp}
                scenario = f"3x8-q{responses}-k{ncomp}"
                native = lambda r=role, p=params, X=X, Y=Y, Xt=Xt: native_predict(
                    r, p, X, Y, Xt
                )
                keys = {"predictions": "predictions"}
                job = {"ncomp": ncomp, "blocks": BLOCKS}
                note = "n_components=ncomp; blocks=equal widths; "
                yield Case(
                    method,
                    STANDARDIZED_PRIMARY if standardized else "r-multiblock-mbpls",
                    "primary",
                    "R multiblock::mbpls"
                    + (
                        " (scale=TRUE, method='simpls', blockScale='sqrtnvar')"
                        if standardized
                        else " (package defaults, blockScale='sqrtnvar')"
                    ),
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, j=job, s=standardized: r_multiblock(
                        X, Y, Xt, kind="mbpls", standardized=s, **j
                    ),
                    native,
                    keys,
                    params,
                    note + "calibration centring and sqrt(width) block scaling applied "
                    "to the held-out rows; predictions from the fitted coefficients "
                    "(predict.mbpls recentres a new batch)",
                )
                yield Case(
                    method,
                    "python-mbpls",
                    "secondary",
                    "mbpls.MBPLS(method='NIPALS')",
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=standardized: python_mbpls(
                        X, Y, Xt, k, s
                    ),
                    native,
                    keys,
                    params,
                    note
                    + (
                        "standardize=True"
                        if standardized
                        else "calibration-centred blocks and "
                        "responses, standardize=False"
                    ),
                )
                yield Case(
                    method,
                    "r-ade4",
                    "secondary",
                    "R ade4::mbpls(option='uniform')",
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, j=job, s=standardized: r_multiblock(
                        X, Y, Xt, kind="ade4", standardized=s, **j
                    ),
                    native if standardized else (
                        lambda p=params, X=X, Y=Y, Xt=Xt: native_predict(
                            "MBPLS", {**p, "block_weighting": "uniform_inertia"}, X, Y, Xt
                        )
                    ),
                    keys,
                    params if standardized else {**params, "block_weighting": "uniform_inertia"},
                    note
                    + f"option='uniform', scale={standardized}; held-out rows centred (and scaled) on "
                    "the calibration columns and divided by the block inertia root",
                )
                yield Case(
                    method,
                    "r-mbanalysis",
                    "secondary",
                    "R MBAnalysis::MBPLS(scale=scale.block=standardized, scale.Y=FALSE)",
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, j=job, s=standardized: r_multiblock(
                        X, Y, Xt, kind="mbanalysis", standardized=s, **j
                    ),
                    native,
                    keys,
                    params,
                    note
                    + f"scale=scale.block={standardized} (columns to unit variance, blocks to unit "
                    "inertia), scale.Y=FALSE",
                )


def mb_pls_block_weight_cases():
    method = "models.multiblock.mb_pls"
    for shape, rows, features, distribution, seed, ncomp, nblocks in (
        ("tall", 72, 12, "normal", 7001, 1, 2),
        ("wide", 48, 64, "student_t", 7007, 2, 3),
    ):
        scenario = f"mb_pls_equal-{shape}-{distribution}-seed{seed}-components{ncomp}-libraries-v1"
        data = generate(Scenario(scenario, "mb_pls", rows, features, 1, ncomp, distribution, seed))
        # Replay the archived SDK input storage for spectra and targets.
        x, query = (data[key].astype(np.float32).astype(np.float64) for key in ("x_train", "x_eval"))
        y = data["y_train"]
        width, tail = divmod(features, nblocks)
        sizes = [width] * (nblocks - 1) + [width + tail]
        for weight, stock in (("none", "none"), ("sum_squares", "ssq")):
            options = {"n_components": ncomp, "block_weighting": weight, "solver": "simpls"}
            yield Case(
                method,
                "r-multiblock-mbpls-covariance",
                "secondary",
                f"R multiblock::mbpls (blockScale='{stock}', method='simpls')",
                f"{scenario}-{weight}",
                lambda x=x, y=y, query=query, k=ncomp, sizes=sizes, stock=stock: r_multiblock(
                    x, y, query, kind="mbpls", standardized=False, ncomp=k,
                    blocks=sizes, block_scale=stock, method="simpls",
                ),
                lambda x=x, y=y, query=query, sizes=sizes, p=options: native_predict(
                    "MBPLS", p, x, y, query, sizes=sizes,
                ),
                {"predictions": "predictions"},
                {**options, "blocks": sizes},
                "Calibrate block centering and weighting and apply fitted stock coefficients to the query.",
            )


def rosa_cases():
    """ROSA against the authors' package, on responses centred by the caller.

    multiblock 0.8.10 centres several responses with rep(colMeans(y), nrow(y)), which cycles
    the means through each column (a reference defect, docs/methods/rosa.md); responses
    centred beforehand make that step the identity, so every cell is on the valid domain.
    """
    method = "models.multiblock.rosa"
    for responses in (1, 2, 3):
        X, Y, Xt = block_data(50 + responses, responses)
        Y = Y - Y.mean(axis=0)
        for ncomp in (2, 3, 4):
            for reference_id, role, canonical, rule in (
                ("r-multiblock-rosa", "primary", True, "canonical"),
                ("r-multiblock-rosa-pls2", "secondary", False, "pls2"),
            ):
                if responses == 1 and not canonical:
                    continue  # the two rules coincide for one response
                params = {"n_components": ncomp, "weight_rule": rule}
                yield Case(
                    method,
                    reference_id,
                    role,
                    f"R multiblock::rosa(canonical={str(canonical).upper()})",
                    f"3x8-q{responses}-k{ncomp}",
                    lambda X=X, Y=Y, Xt=Xt, k=ncomp, c=canonical: r_multiblock(
                        X, Y, Xt, kind="rosa", ncomp=k, blocks=BLOCKS, canonical=c
                    ),
                    lambda p=params, X=X, Y=Y, Xt=Xt: native_predict("ROSA", p, X, Y, Xt),
                    {"predictions": "predictions"},
                    params,
                    f"n_components=ncomp; weight_rule={rule} is canonical={str(canonical).upper()}; "
                    "blocks=equal widths; validation='none'; responses centred by the caller",
                )

    for responses in (2, 3):
        X, Y, Xt = block_data(50 + responses, responses)
        Y = Y - Y.mean(axis=0) + np.arange(1, responses + 1) * 5
        for center in (True, False):
            params = {"n_components": 3, "weight_rule": "canonical"}
            yield Case(
                method,
                "r-multiblock-rosa" if center else "r-multiblock-rosa-cycled-means",
                "primary" if center else "secondary",
                "multiblock::rosa(canonical = TRUE)",
                f"3x8-q{responses}-k3-distinct-means-{'adapted' if center else 'stock'}",
                lambda X=X, Y=Y, Xt=Xt, center=center: r_multiblock(
                    X, Y, Xt, kind="rosa", ncomp=3, blocks=BLOCKS,
                    canonical=True, center_response=center
                ),
                lambda p=params, X=X, Y=Y, Xt=Xt: native_predict("ROSA", p, X, Y, Xt),
                {"predictions": "predictions"},
                params,
                "Use the same response matrix; for the adapted profile, subtract each response "
                "column mean in the reference fit and restore it in prediction.",
                domain_note=(
                    "" if center else "Stock rosa recycles distinct response means across rows."
                ),
            )


def sopls_cases():
    """SO-PLS calibration fit and two external prediction implementations."""
    method = "models.multiblock.so_pls"
    for responses in (1, 2):
        X, Y, Xt = block_data(60 + responses, responses)
        for comps in ([1, 1, 1], [2, 1, 1], [1, 2, 0], [2, 2, 2]):
            params = {"n_components_per_block": comps}
            job = {"kind": "sopls", "ncomp": 1, "ncomp_blocks": comps, "blocks": BLOCKS}
            scenario = f"3x8-q{responses}-comps={'-'.join(map(str, comps))}"

            def native(p=params, X=X, Y=Y, Xt=Xt):
                return native_predict("SOPLS", p, X, Y, Xt)

            yield Case(
                method,
                "r-multiblock-sopls",
                "primary",
                "R multiblock::sopls (calibration fit)",
                scenario + "-calibration",
                lambda X=X, Y=Y, Xt=Xt, j=job: _sopls_view(
                    r_multiblock(X, Y, Xt, **j, calibration_only=True), "calibration"
                ),
                native,
                {"predictions": "calibration"},
                params,
                "ncomp=n_components_per_block, scale=FALSE, validation='none'; the model's own fitted "
                "values (sopls$fitted) against native predictions on the calibration rows",
            )
            yield Case(
                method,
                "r-multiblock-predict-sopls",
                "secondary",
                "R multiblock::predict.sopls (held-out rows)",
                scenario + "-heldout",
                lambda X=X, Y=Y, Xt=Xt, j=job: _sopls_view(
                    r_multiblock(X, Y, Xt, **j), "predictions"
                ),
                native,
                {"predictions": "predictions"},
                params,
                "as the calibration cell, then predict(newdata = held-out rows)",
                domain_note="predict.sopls does not reproduce sopls$fitted on the calibration rows "
                "(max difference 1.0 on a 40 x 24 fixture), so held-out rows are outside the "
                "domain of the stock implementation",
            )

            yield Case(
                method,
                "r-rchemo-soplsr",
                "secondary",
                "rchemo::soplsr",
                scenario + "-heldout",
                lambda X=X, Y=Y, Xt=Xt, j=job: r_multiblock(
                    X, Y, Xt, **{**j, "kind": "rchemo"}
                ),
                native,
                {"predictions": "predictions"},
                params,
                "Unweighted, Xscaling='none', Yscaling='none', nlv=n_components_per_block; "
                "predict on the same held-out blocks.",
            )
        # Give predict.sopls the exact calibration rows to detect discrepancies
        # independently of any extrapolation or distribution shift.
        job = {"kind": "sopls", "ncomp": 1, "ncomp_blocks": [1, 2, 0], "blocks": BLOCKS}
        yield Case(
            method,
            "r-multiblock-predict-sopls",
            "secondary",
            "R multiblock::predict.sopls (calibration replay)",
            f"3x8-q{responses}-comps=1-2-0-calibration-replay",
            lambda X=X, Y=Y, j=job: _sopls_view(
                r_multiblock(X, Y, X, **j), "predictions"
            ),
            lambda X=X, Y=Y, Xt=Xt: native_predict(
                "SOPLS", {"n_components_per_block": [1, 2, 0]}, X, Y, Xt
            ),
            {"predictions": "calibration"},
            {"n_components_per_block": [1, 2, 0]},
            "Call stock predict.sopls with the original calibration rows.",
            domain_note="The package's predict method should reproduce its calibration fit.",
        )


def _sopls_view(result, key):
    return {
        "outputs": {"predictions": result["outputs"][key]},
        "versions": result["versions"],
    }


def o2pls_cases():
    method = "models.multiblock.o2pls"
    # Y needs at least n_predictive + max(n_x_orthogonal, n_y_orthogonal) columns of rank.
    for q, (kp, kx, ky) in [
        (2, (1, 0, 0)),
        (3, (1, 1, 1)),
        (4, (2, 1, 1)),
        (6, (2, 2, 2)),
        (6, (2, 1, 2)),
    ]:
        rng = np.random.default_rng(70 + q + kp)
        X, _y, scores = spectra(70 + q, 55, 24, k=6)
        Y = scores @ rng.normal(size=(6, q)) + 0.05 * rng.normal(size=(55, q))
        Xc, Yc, Xt = X[:40], Y[:40], X[40:]
        params = {"n_predictive": kp, "n_x_orthogonal": kx, "n_y_orthogonal": ky}
        yield Case(
            method,
            "r-omicspls",
            "primary",
            "R OmicsPLS::o2m",
            f"24x{q}-n{kp}-nx{kx}-ny{ky}",
            lambda Xc=Xc, Yc=Yc, Xt=Xt, p=params: r_multiblock(
                Xc, Yc, Xt, kind="o2m", blocks=[24], ncomp=1, **p
            ),
            lambda p=params, Xc=Xc, Yc=Yc, Xt=Xt: native_predict(
                "O2PLS", p, Xc, Yc, Xt, blocks=False
            ),
            {"predictions": "predictions"},
            params,
            "n=n_predictive, nx=n_x_orthogonal, ny=n_y_orthogonal, stripped=TRUE; uncentred blocks "
            "as the native; predict(XorY='X')",
        )


def cases():
    yield from mb_pls_cases()
    yield from mb_pls_block_weight_cases()
    yield from rosa_cases()
    yield from sopls_cases()
    yield from o2pls_cases()
