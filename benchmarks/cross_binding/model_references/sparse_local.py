# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Sparse, regularized and local PLS against their published implementations.

Group-sparse PLS: R sgPLS::gPLS (Liquet et al. 2016). Sparse PLS-DA: R
spls::splsda. Sparse SIMPLS: R spls::spls. Continuum regression: R JICO::continuum. LW-PLS: R
lwpls::lwpls_fit (Kim et al. 2011).
"""

from __future__ import annotations

from functools import partial

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, run_r, spectra

GROUPS = [4, 4, 4]


def sparse_data(seed: int, responses: int = 1, rows: int = 40, test: int = 15, widths=GROUPS):
    """Raw NIR-like spectra (offset 2, unit-free): gPLS standardizes X and Y itself (scale=TRUE)."""
    X, y, scores = spectra(seed, rows + test, sum(widths), k=4, noise=0.1)
    Y = y[:, None]
    if responses > 1:
        rng = np.random.default_rng(seed + 1000)
        extra = scores @ rng.normal(size=(scores.shape[1], responses - 1))
        Y = np.column_stack([Y, extra + 0.05 * rng.normal(size=extra.shape)])
    return X[:rows], Y[:rows], X[rows:]


def group_labels(widths=GROUPS):
    return [i for i, width in enumerate(widths) for _ in range(width)]


def r_gpls(X, Y, Xt, ncomp, keep, widths=GROUPS, mode="regression", scale=True):
    boundaries = list(np.cumsum(widths)[:-1])
    return run_r(
        "sparse_local_refs.R",
        {"X": X, "Y": Y, "Xt": Xt},
        {
            "kind": "gpls",
            "ncomp": ncomp,
            "keepX": list(keep),
            "ind_block_x": [int(b) for b in boundaries],
            "mode": mode,
            "scale": scale,
        },
    )


def native_group_sparse(X, Y, Xt, ncomp, keep, widths=GROUPS, mode="regression", scale=True):
    from n4m import roles

    model = roles.GroupSparsePLS(
        n_components=ncomp, keep_groups=list(keep), mode=mode, scale=scale
    ).fit(X, Y if Y.shape[1] > 1 else Y.ravel(), feature_groups=group_labels(widths))
    return {"predictions": np.asarray(model.predict(Xt), dtype=float).ravel()}


def group_sparse_cases():
    """Group PLS against sgPLS::gPLS 1.8.1 and predict.gPLS (Liquet et al. 2016)."""
    method = "models.sparse.group_sparse_pls"
    unequal = [2, 5, 2, 3]
    grid = (
        # (label, responses, ncomp, keepX per component, widths, mode, scale)
        ("all-groups-k1", 1, 1, (3,), GROUPS, "regression", True),
        ("all-groups-k3-q2", 2, 3, (3, 3, 3), GROUPS, "regression", True),
        ("keep21", 1, 2, (2, 1), GROUPS, "regression", True),
        ("keep21-q2", 2, 2, (2, 1), GROUPS, "regression", True),
        ("keep321-unequal", 1, 3, (3, 2, 1), unequal, "regression", True),
        ("keep321-unequal-q3", 3, 3, (3, 2, 1), unequal, "regression", True),
        ("keep12-canonical-q2", 2, 2, (1, 2), GROUPS, "canonical", True),
    )
    for seed in (101, 102):
        for label, responses, ncomp, keep, widths, mode, scale in grid:
            X, Y, Xt = sparse_data(seed, responses, widths=widths)
            native_keep = [0 if k == len(widths) else k for k in keep]
            yield Case(
                method,
                "r-sgpls-stock-predict",
                "primary",
                f"R sgPLS::gPLS (keepX = {list(keep)}, mode = {mode}, scale = {scale})",
                f"{sum(widths)}x{len(widths)}g-seed{seed}-{label}",
                lambda X=X, Y=Y, Xt=Xt, k=ncomp, m=keep, w=widths, md=mode, sc=scale: r_gpls(
                    X, Y, Xt, k, m, w, md, sc
                ),
                lambda X=X, Y=Y, Xt=Xt, k=ncomp, m=native_keep, w=widths, md=mode, sc=scale: (
                    native_group_sparse(X, Y, Xt, k, m, w, md, sc)
                ),
                {"predictions": "predictions"},
                {"n_components": ncomp, "keep_groups": native_keep, "mode": mode, "scale": scale},
                "n_components=ncomp; keep_groups=keepX (0 = every group); feature_groups = "
                "ind.block.x runs; scale=TRUE; mode, max_iter=500 and tol=1e-6 as gPLS",
            )


def class_data(
    seed: int, classes: int, rows: int = 60, test: int = 20, features: int = 20
):
    """Standardized spectra whose class shifts a few bands; the caller standardizes upstream."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes, size=rows + test)
    X, _y, _ = spectra(seed, rows + test, features, k=4, noise=0.2)
    X = X + 0.35 * np.outer(labels, rng.normal(size=features))
    mean, sd = X[:rows].mean(axis=0), X[:rows].std(axis=0, ddof=1)
    X = (X - mean) / sd
    return X[:rows], labels[:rows].astype(float), X[rows:]


def native_sparse_pls_da(X, labels, Xt, ncomp, eta):
    from n4m import roles

    model = roles.SparsePLSDA(
        n_components=ncomp, sparsity_lambda=eta, classifier="lda"
    ).fit(X, labels.astype(int))
    basis = np.vstack((np.zeros(X.shape[1]), np.eye(X.shape[1])))
    decision = model.decision_function(basis)
    support = np.any(np.abs(decision[1:] - decision[0]) > 1e-12, axis=1)
    predicted = model.predict(Xt)
    restored = roles.NativeEstimator.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(restored.predict(Xt), predicted)
    return {
        "classes": np.asarray(predicted, dtype=float).ravel(),
        "selected": support,
    }


def sparse_pls_da_cases():
    """Compare the public class predictions, including the effect of the LDA head."""
    method = "models.sparse.sparse_pls_da"
    for seed, classes in ((111, 3), (112, 4), (113, 2)):
        X, labels, Xt = class_data(seed, classes)
        for ncomp, eta in ((2, 0.5), (3, 0.7), (1, 0.3)):
            params = {
                "n_components": ncomp,
                "sparsity_lambda": eta,
                "classifier": "lda",
            }
            yield Case(
                method, "r-spls-splsda-stock", "primary", "spls::splsda",
                f"60x20-c{classes}-seed{seed}-k{ncomp}-eta{eta}",
                lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta: run_r(
                    "sparse_local_refs.R", {"X": X, "labels": labels + 1.0, "Xt": Xt},
                    {"kind": "splsda", "K": k, "eta": e},
                ),
                lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta: (
                    native_sparse_pls_da(X, labels, Xt, k, e)
                ),
                {"selected": "selected", "classes": "classes"}, params,
                "K=n_components, eta=sparsity_lambda, centered unit-variance calibration X; "
                "select=simpls and classifier=lda, with empirical class priors.",
            )


def sparse_simpls_cases():
    """Sparse SIMPLS against spls::spls over its threshold and its two scaling options.

    ``n4m.roles`` always scales X and Y. The other three combinations are
    settings of the C configuration, which ``pls4all`` passes.
    """
    for responses, ncomp, eta, scale_x, scale_y in (
        (1, 1, 0.0, True, True),
        (1, 2, 0.4, True, True),
        (2, 3, 0.7, True, True),
        (2, 2, 0.4, True, False),
        (2, 2, 0.4, False, True),
        (2, 3, 0.7, False, False),
    ):
        X, Y, Xt = sparse_data(120 + responses, responses, widths=[8, 8, 8])
        X, Xt = X * np.linspace(0.5, 4, 24), Xt * np.linspace(0.5, 4, 24)
        Y = Y * [1.0, 5.0][:responses]
        params = {"n_components": ncomp, "sparsity_lambda": eta}
        if scale_x and scale_y:

            def native(params=params, X=X, Y=Y, Xt=Xt):
                from n4m import roles

                model = roles.SparseSIMPLS(**params).fit(X, Y)
                return {"predictions": np.reshape(model.predict(Xt), (len(Xt), -1))}

        else:
            params |= {"scale_x": scale_x, "scale_y": scale_y}

            def native(params=params, X=X, Y=Y, Xt=Xt):
                from pls4all.sklearn import SparsePLSRegression

                model = SparsePLSRegression(**params).fit(X, Y)
                return {"predictions": np.reshape(model.predict(Xt), (len(Xt), -1))}

        yield Case(
            "models.sparse.sparse_simpls", "r-r-spls-spls-with-simpls", "primary",
            "spls::spls",
            f"40x24-q{responses}-k{ncomp}-eta{eta}-scale-x{int(scale_x)}-y{int(scale_y)}",
            lambda X=X, Y=Y, Xt=Xt, k=ncomp, e=eta, sx=scale_x, sy=scale_y: run_r(
                "sparse_local_refs.R", {"X": X, "Y": Y, "Xt": Xt},
                {"kind": "spls", "K": k, "eta": e, "scale_x": sx, "scale_y": sy},
            ),
            native, {"predictions": "predictions"}, params,
            "K=n_components, eta=sparsity_lambda, scale.x=scale_x, scale.y=scale_y; "
            "select=pls2 and fit=simpls, the defaults of the package.",
        )


def robust_pls_cases():
    """Compare PRM's returned coefficient vector on unscaled calibration inputs."""
    from n4m.roles import RobustPLS

    for seed in (8111, 8112, 8113):
        X, y, _ = spectra(seed, 50, 10, k=3, noise=0.25)
        y[::11] += 3
        for name, preset, ncomp in (
            ("", "chemometrics_1_4_4", 1),
            ("", "chemometrics_1_4_4", 2),
            ("-l1m", "chemometrics_1_4_4_l1m", 2),
            ("-l1m", "chemometrics_1_4_4_l1m", 3),
            ("-l1m-own-medians", "none", 1),
            ("-l1m-own-medians", "none", 2),
            ("-l1m-own-medians", "none", 3),
        ):
            params = {
                "n_components": ncomp, "huber_k": 4.0, "max_irls_iter": 30,
                "preset": preset,
            }
            job = {"kind": "prm", "ncomp": ncomp, "fairct": 4}
            if name:
                job["recycled"] = preset != "none"

            def fit(X=X, y=y, p=params):
                result = RobustPLS(**p).fit(X, y).fit_result_
                return {"coefficients": result["coefficients"].ravel()}

            yield Case(
                "models.regularized.robust_pls",
                f"r-chemometrics-prm{name or '-coefficients'}", "secondary" if name else "primary",
                "chemometrics::prm", f"50x10-seed{seed}-k{ncomp}",
                lambda X=X, y=y, job=job: run_r(
                    "sparse_local_refs.R", {"X": X, "Xt": X, "y": y}, job
                ),
                fit, {"coefficients": "coefficients"}, params,
                f"a=n_components; fairct=huber_k; opt='{'l1m' if name else 'median'}', "
                "usesvd=FALSE. "
                "Compare coefficients on raw X and one response with scale_x=scale_y=FALSE."
                + (" prm_l1m.R states the changes to the stock function." if name else ""),
            )


def lwpls_data(seed: int, rows: int = 50, test: int = 15, features: int = 12):
    X, y, _ = spectra(seed, rows + test, features, k=4, noise=0.3)
    return X[:rows], y[:rows], X[rows:]


def native_lwpls(X, y, Xt, ncomp, neighbors):
    from n4m import roles

    model = roles.LWPLS(n_components=ncomp, n_neighbors=neighbors, lambda_in_similarity=0.0).fit(X, y)
    return {"predictions": np.asarray(model.predict(Xt), dtype=float).ravel()}


def lw_pls_cases():
    method = "models.local.lw_pls"
    for seed in (131, 132):
        X, y, Xt = lwpls_data(seed)
        for ncomp, neighbors in ((1, 4), (2, 10), (3, 24)):
            localization = max(1.0, neighbors / 2)
            yield Case(
                method,
                "r-lwpls",
                "primary",
                "R lwpls::lwpls_fit (Euclidean, all calibration rows)",
                f"50x12-seed{seed}-k{ncomp}-nn{neighbors}",
                lambda X=X, y=y, Xt=Xt, k=ncomp, loc=localization: run_r(
                    "sparse_local_refs.R",
                    {"X": X, "y": y, "Xt": Xt},
                    {
                        "kind": "lwpls",
                        "num_comp": k,
                        "localization": loc,
                        "neighbors": None,
                    },
                ),
                lambda X=X, y=y, Xt=Xt, k=ncomp, n=neighbors: native_lwpls(
                    X, y, Xt, k, n
                ),
                {"predictions": "predictions"},
                {"n_components": ncomp, "n_neighbors": neighbors, "mode": "weighted",
                 "lambda_in_similarity": 0.0},
                "num_comp=n_components; localization=max(1, n_neighbors / 2) (the native kernel "
                "bandwidth lambda); neighbors=NULL (every calibration row, the weighted mode); "
                "similarity='euclidean'; scale=FALSE; robust=FALSE; sparsity=0",
            )


def cases():
    yield from group_sparse_cases()
    yield from sparse_pls_da_cases()
    yield from sparse_simpls_cases()
    yield from robust_pls_cases()
    yield from lw_pls_cases()
    yield from recursive_cases()


def recursive_cases():
    for seed, ncomp in ((22, 1), (23, 3)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(36, 8))
        y = x[:, :2] + rng.normal(size=(36, 2)) * 0.1
        query = rng.normal(size=(7, 8))
        reference = partial(
            run_r,
            "sparse_local_refs.R",
            {"X": x, "Y": y, "Xt": query},
            {"kind": "batch_simpls", "ncomp": ncomp},
        )
        for width, role in ((36, "secondary"), (18, "variant")):
            params = {
                "n_components": ncomp,
                "window_size": width,
                "scale_x": False,
                "scale_y": False,
            }

            def native(params=params, x=x, y=y, query=query):
                from n4m import roles

                result = roles.RecursivePLS(**params).fit(x, y).predict(query)
                return {"predictions": result}

            yield Case(
                "models.specialized.recursive",
                "r-pls-plsr",
                role,
                "pls::plsr(method='simpls')",
                f"36x8-q2-seed{seed}-k{ncomp}-window{width}",
                reference,
                native,
                {"predictions": "predictions"},
                params,
                "Fit SIMPLS in R on all 36 rows; a native full-width retained window fits the same partition.",
            )
