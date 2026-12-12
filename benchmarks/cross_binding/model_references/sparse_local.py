# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Sparse, regularized and local PLS against their published implementations.

Group-sparse PLS: R sgPLS::gPLS (Liquet et al. 2016). Sparse PLS-DA: R
spls::splsda and spls::spls. Continuum regression: R JICO::continuum. LW-PLS: R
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
        ("keep22-centred", 1, 2, (2, 2), GROUPS, "regression", False),
        ("keep21-centred-q2", 2, 2, (2, 1), GROUPS, "regression", False),
    )
    for seed in (101, 102):
        for label, responses, ncomp, keep, widths, mode, scale in grid:
            X, Y, Xt = sparse_data(seed, responses, widths=widths)
            native_keep = [0 if k == len(widths) else k for k in keep]
            centred_note = (
                "; scale=FALSE: gPLS fits the centred data and the harness applies the "
                "predict.gPLS formula with unit scales (predict.gPLS itself requires scale=TRUE)"
                if not scale
                else ""
            )
            yield Case(
                method,
                "r-sgpls",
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
                "ind.block.x runs; mode, scale, max_iter=500 and tol=1e-6 as gPLS" + centred_note,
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


def native_sparse_pls_da(X, labels, Xt, ncomp, eta, select="simpls"):
    from n4m import roles

    model = roles.SparsePLSDA(n_components=ncomp, sparsity_lambda=eta, select=select).fit(
        X, labels.astype(int)
    )
    scores = np.asarray(model.decision_function(Xt), dtype=float)
    return {
        "scores": scores.reshape(len(Xt), -1),
        "classes": np.asarray(model.predict(Xt)).astype(float).ravel(),
    }


def sparse_pls_da_cases():
    method = "models.sparse.sparse_pls_da"
    for seed, classes in ((111, 3), (112, 4), (113, 2)):
        X, labels, Xt = class_data(seed, classes)
        for ncomp, eta in ((2, 0.5), (3, 0.7), (1, 0.3)):
            params = {"n_components": ncomp, "sparsity_lambda": eta}
            for reference_id, role, rule, implementation, note in (
                (
                    "r-spls",
                    "primary",
                    "splsda",
                    "R spls::splsda (select='simpls' is fixed by the function)",
                    (
                        "x standardized by the caller (scale.x=TRUE is then the identity); the decision "
                        "scores are predict.spls of the sparse PLS fit stored in the splsda object "
                        "(its LDA head is not part of the native)"
                    ),
                ),
                (
                    "r-spls-spls",
                    "secondary",
                    "pls2",
                    "R spls::spls (select='pls2', fit='simpls') on the one-hot response",
                    (
                        "one-hot response (two classes: the second level) coded by the caller; "
                        "scale.x=TRUE on standardized x, scale.y=FALSE; native select='pls2' "
                        "explicitly deflates the response in the outer search"
                    ),
                ),
            ):
                yield Case(
                    method,
                    reference_id,
                    role,
                    implementation,
                    f"60x20-c{classes}-seed{seed}-k{ncomp}-eta{eta}",
                    lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta, r=rule: run_r(
                        "sparse_local_refs.R",
                        {"X": X, "labels": labels + 1.0, "Xt": Xt},
                        {"kind": "splsda", "K": k, "eta": e, "select": r},
                    ),
                    lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta, c=classes, r=rule: (
                        _two_class_column(
                            native_sparse_pls_da(X, labels, Xt, k, e, "pls2" if r == "pls2" else "simpls"),
                            c,
                        )
                    ),
                    {"scores": "scores"},
                    {**params, "select": "pls2" if rule == "pls2" else "simpls"},
                    "n_components=K; sparsity_lambda=eta; kappa=0.5, eps=1e-4, maxstep=100 are the "
                    "stock spls defaults the native fixes; " + note,
                )


def _two_class_column(result, classes):
    """spls codes two classes by one column (the second level); the native keeps one per class."""
    if classes == 2:
        return {**result, "scores": result["scores"][:, -1:]}
    return result


def native_continuum(X, y, Xt, ncomp, alpha):
    from n4m import roles

    model = roles.ContinuumRegression(
        n_components=ncomp, alpha=alpha, root_stop="jico_0_1"
    ).fit(X, y)
    return {"predictions": np.asarray(model.predict(Xt), dtype=float).ravel()}


def continuum_cases():
    """Stone-Brooks continuum regression against JICO::continuum (gam = alpha / (1 - alpha))."""
    method = "models.regularized.continuum_regression"
    for seed in (121, 122, 123):
        X, y, _ = spectra(seed, 60, 8, k=4, noise=0.3)
        X, Xt, y = X[:45], X[45:], y[:45]
        for alpha in (0.5, 0.0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9):
            gam = alpha / (1.0 - alpha)
            for ncomp in (1, 2, 3, 4):
                yield Case(
                    method,
                    "r-jico",
                    "primary",
                    "JICO::continuum",
                    f"45x8-seed{seed}-alpha{alpha}-k{ncomp}",
                    lambda X=X, y=y, Xt=Xt, g=gam, k=ncomp: run_r(
                        "sparse_local_refs.R",
                        {"X": X, "y": y, "Xt": Xt},
                        {"kind": "jico", "gam": g, "om": k},
                    ),
                    lambda X=X, y=y, Xt=Xt, k=ncomp, a=alpha: native_continuum(
                        X, y, Xt, k, a
                    ),
                    {"predictions": "predictions"},
                    {"n_components": ncomp, "alpha": alpha, "root_stop": "jico_0_1"},
                    "n_components=om; gam=alpha/(1-alpha); lambda=0; X and y centred by the "
                    "caller, coefficients from JICO's C2beta on the weights C",
                )


def lwpls_data(seed: int, rows: int = 50, test: int = 15, features: int = 12):
    X, y, _ = spectra(seed, rows + test, features, k=4, noise=0.3)
    return X[:rows], y[:rows], X[rows:]


def native_lwpls(X, y, Xt, ncomp, neighbors, mode="weighted"):
    from n4m import roles

    model = roles.LWPLS(n_components=ncomp, n_neighbors=neighbors, mode=mode).fit(X, y)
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
                {"n_components": ncomp, "n_neighbors": neighbors, "mode": "weighted"},
                "num_comp=n_components; localization=max(1, n_neighbors / 2) (the native kernel "
                "bandwidth lambda); neighbors=NULL (every calibration row, the weighted mode); "
                "similarity='euclidean'; scale=FALSE; robust=FALSE; sparsity=0",
            )


def cases():
    yield from group_sparse_cases()
    yield from sparse_pls_da_cases()
    yield from continuum_cases()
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
