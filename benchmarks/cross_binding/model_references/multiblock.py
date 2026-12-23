# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Multiblock regressions against their published implementations.

MB-PLS and the standardized SIMPLS profile: MBAnalysis::MBPLS and multiblock::mbpls. ROSA and SO-PLS: R multiblock::rosa and
multiblock::sopls. O2PLS: R OmicsPLS::o2m. Blocks are contiguous column ranges
with specified widths. The stock calls return predictions for the query rows.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    run_r,
    spectra,
)

BLOCKS = [8, 8, 8]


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


def mb_pls_cases():
    """Compare direct predictions with the loading and scaling options of each package."""
    for standardized, role, method in (
        (False, "MBPLS", "models.multiblock.mb_pls"),
        (True, "MBPLSStandardizedSIMPLS", "models.multiblock.mb_pls_standardized_simpls"),
    ):
        for sizes in (BLOCKS, [5, 8, 11]):
            for responses in (1, 2):
                X, Y, Xt = block_data(40 + responses, responses, sizes=sizes)
                for ncomp in (2, 3):
                    params = {"n_components": ncomp}
                    scenario = f"{'-'.join(map(str, sizes))}-q{responses}-k{ncomp}"
                    native = lambda r=role, p=params, X=X, Y=Y, Xt=Xt, b=sizes: native_predict(
                        r, p, X, Y, Xt, sizes=b
                    )
                    job = {"ncomp": ncomp, "blocks": sizes, "standardized": standardized}
                    compatible = (standardized and responses == 1) or (
                        not standardized and sizes == BLOCKS
                    )
                    yield Case(
                        method, "r-mbanalysis", "primary" if compatible else "probe",
                        "MBAnalysis::MBPLS", scenario,
                        lambda X=X, Y=Y, Xt=Xt, j=job: r_multiblock(
                            X, Y, Xt, kind="mbanalysis", **j
                        ),
                        native, {"predictions": "predictions"}, {**params, "blocks": sizes},
                        f"scale={standardized}, scale.block={standardized}, scale.Y=FALSE; "
                        "stock predict.MBPLS on held-out rows.",
                    )
                    if not standardized and sizes != BLOCKS:
                        options = {**params, "block_weighting": "none"}
                        yield Case(
                            method, "r-mbanalysis", "primary", "MBAnalysis::MBPLS",
                            scenario + "-no-block-weighting",
                            lambda X=X, Y=Y, Xt=Xt, j=job: r_multiblock(
                                X, Y, Xt, kind="mbanalysis", **j
                            ),
                            lambda X=X, Y=Y, Xt=Xt, b=sizes, p=options: native_predict(
                                "MBPLS", p, X, Y, Xt, sizes=b
                            ),
                            {"predictions": "predictions"}, {**options, "blocks": sizes},
                            "scale=scale.block=scale.Y=FALSE maps to block_weighting='none'.",
                        )
                    yield Case(
                        method, "r-multiblock-mbpls-stock", "secondary",
                        "multiblock::mbpls", scenario,
                        lambda X=X, Y=Y, Xt=Xt, j=job: r_multiblock(
                            X, Y, Xt, kind="mbpls", **j
                        ),
                        lambda r=role, p=params, X=X, Y=Y, Xt=Xt, b=sizes: native_predict(
                            r, dict(p, preset="multiblock_0_8_10"), X, Y, Xt, sizes=b
                        ),
                        {"predictions": "predictions"},
                        {**params, "blocks": sizes, "preset": "multiblock_0_8_10"},
                        f"scale={standardized}; blockScale='sqrtnvar'; stock predict.mbpls.",
                    )


def mb_pls_scaled_response_cases():
    """MB-PLS with scale_y against scale.Y=TRUE, on two responses in different units."""
    for role, method, options in (
        ("MBPLS", "models.multiblock.mb_pls", {"block_weighting": "none"}),
        (
            "MBPLSStandardizedSIMPLS",
            "models.multiblock.mb_pls_standardized_simpls",
            {"preset": "mbanalysis_2_1_1"},
        ),
    ):
        standardized = role == "MBPLSStandardizedSIMPLS"
        for sizes in (BLOCKS, [5, 8, 11]):
            X, Y, Xt = block_data(42, 2, sizes=sizes)
            Y = Y * [1.0, 100.0]
            for ncomp in (2, 3):
                params = {"n_components": ncomp, "scale_y": True, **options}
                job = {"ncomp": ncomp, "blocks": sizes, "standardized": standardized,
                       "scale_y": True}
                yield Case(
                    method, "r-mbanalysis", "primary", "MBAnalysis::MBPLS",
                    f"{'-'.join(map(str, sizes))}-q2-k{ncomp}-scale-y",
                    lambda X=X, Y=Y, Xt=Xt, j=job: r_multiblock(
                        X, Y, Xt, kind="mbanalysis", **j
                    ),
                    lambda r=role, p=params, X=X, Y=Y, Xt=Xt, b=sizes: native_predict(
                        r, p, X, Y, Xt, sizes=b
                    ),
                    {"predictions": "predictions"}, {**params, "blocks": sizes},
                    f"scale={standardized}, scale.block={standardized}, scale.Y=TRUE; "
                    "stock predict.MBPLS on held-out rows.",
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
        params = {"n_components": 3, "weight_rule": "canonical", "preset": "multiblock_0_8_10"}
        yield Case(
            method,
            "r-multiblock-rosa-cycled-means",
            "secondary",
            "multiblock::rosa(canonical = TRUE)",
            f"3x8-q{responses}-k3-distinct-means-stock",
            lambda X=X, Y=Y, Xt=Xt: r_multiblock(
                X, Y, Xt, kind="rosa", ncomp=3, blocks=BLOCKS, canonical=True
            ),
            lambda p=params, X=X, Y=Y, Xt=Xt: native_predict("ROSA", p, X, Y, Xt),
            {"predictions": "predictions"},
            params,
            "Both fits receive the same response matrix with distinct column means.",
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
                lambda X=X, Y=Y, Xt=Xt, p=params: native_predict(
                    "SOPLS", dict(p, preset="multiblock_0_8_10"), X, Y, Xt
                ),
                {"predictions": "predictions"},
                dict(params, preset="multiblock_0_8_10"),
                "predict.sopls pools active blocks when projecting held-out rows.",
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
                "SOPLS", {"n_components_per_block": [1, 2, 0], "preset": "multiblock_0_8_10"}, X, Y, Xt
            ),
            {"predictions": "calibration"},
            {"n_components_per_block": [1, 2, 0], "preset": "multiblock_0_8_10"},
            "Call stock predict.sopls with the original calibration rows.",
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
    yield from mb_pls_scaled_response_cases()
    yield from rosa_cases()
    yield from sopls_cases()
    yield from o2pls_cases()
