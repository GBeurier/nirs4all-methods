# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Sparse, regularized and local PLS against their published implementations.

Group-sparse PLS: R sgPLS::gPLS (Liquet et al. 2016). Sparse PLS-DA: R
spls::splsda and spls::spls. Continuum regression: R JICO::continuum. LW-PLS: R
lwpls::lwpls_fit (Kim et al. 2011).
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, run_r, spectra

GROUPS = [4, 4, 4]


def sparse_data(seed: int, rows: int = 40, test: int = 15, widths=GROUPS):
    """Standardized fixtures (ddof=1): the group penalty has the units of the scaled problem.

    sgPLS::gPLS standardizes internally (scale=TRUE; predict.gPLS fails with scale=FALSE),
    the native centres only, so the caller standardizes upstream and both see the same
    matrix: gPLS's own standardization is then the identity.
    """
    X, y, _ = spectra(seed, rows + test, sum(widths), k=4)
    x_mean, x_sd = X[:rows].mean(axis=0), X[:rows].std(axis=0, ddof=1)
    y_mean, y_sd = y[:rows].mean(), y[:rows].std(ddof=1)
    X = (X - x_mean) / x_sd
    y = (y - y_mean) / y_sd
    return X[:rows], y[:rows], X[rows:]


def group_labels(widths=GROUPS):
    return [i for i, width in enumerate(widths) for _ in range(width)]


def r_gpls(X, y, Xt, ncomp, keep, widths=GROUPS):
    boundaries = list(np.cumsum(widths)[:-1])
    return run_r(
        "sparse_local_refs.R",
        {"X": X, "y": y, "Xt": Xt},
        {
            "kind": "gpls",
            "ncomp": ncomp,
            "keepX": [keep] * ncomp,
            "ind_block_x": [int(b) for b in boundaries],
            "scale": True,
        },
    )


def native_group_sparse(X, y, Xt, ncomp, group_lambda):
    from n4m import roles

    model = roles.GroupSparsePLS(n_components=ncomp, group_lambda=group_lambda).fit(
        X, y, feature_groups=group_labels()
    )
    return {"predictions": np.asarray(model.predict(Xt), dtype=float).ravel()}


def group_sparse_cases():
    method = "models.sparse.group_sparse_pls"
    for seed in (101, 102):
        X, y, Xt = sparse_data(seed)
        for ncomp in (1, 2, 3):
            # Unpenalised endpoint: every group kept and no shrinkage, both are PLS regression.
            yield Case(
                method,
                "r-sgpls",
                "secondary",
                "R sgPLS::gPLS (keepX = all groups)",
                f"3x4-seed{seed}-k{ncomp}-all-groups",
                lambda X=X, y=y, Xt=Xt, k=ncomp: r_gpls(X, y, Xt, k, keep=len(GROUPS)),
                lambda X=X, y=y, Xt=Xt, k=ncomp: native_group_sparse(X, y, Xt, k, 0.0),
                {"predictions": "predictions"},
                {"n_components": ncomp, "group_lambda": 0.0},
                "n_components=ncomp=gPLS ncomp; group_lambda=0 against keepX=number of groups "
                "(no group removed); mode='regression'; scale=TRUE on inputs the caller already "
                "standardized (identity), the native fits the same standardized matrix",
            )
        for ncomp, keep, lam in ((2, 2, 0.05), (2, 1, 0.2), (3, 2, 0.1)):
            yield Case(
                method,
                "r-sgpls",
                "secondary",
                f"R sgPLS::gPLS (keepX = {keep} groups per component)",
                f"3x4-seed{seed}-k{ncomp}-keep{keep}-lambda{lam}",
                lambda X=X, y=y, Xt=Xt, k=ncomp, m=keep: r_gpls(X, y, Xt, k, keep=m),
                lambda X=X, y=y, Xt=Xt, k=ncomp, g=lam: native_group_sparse(
                    X, y, Xt, k, g
                ),
                {"predictions": "predictions"},
                {"n_components": ncomp, "group_lambda": lam},
                "n_components=ncomp; keepX=number of retained groups per component has no "
                "counterpart in the native group_lambda (a proximal threshold on the final "
                "coefficients)",
                domain_note="gPLS selects groups inside every latent loading, the native shrinks "
                "the coefficient groups of a finished SIMPLS fit (docs/methods/group_sparse_pls.md): "
                "the sparse regime is outside the common domain",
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

    model = roles.SparsePLSDA(n_components=ncomp, sparsity_lambda=eta).fit(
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
        for ncomp, eta in ((1, 0.3), (2, 0.5), (3, 0.7)):
            params = {"n_components": ncomp, "sparsity_lambda": eta}
            for reference_id, rule, implementation, note in (
                (
                    "r-spls",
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
                    "pls2",
                    "R spls::spls (select='pls2', fit='simpls') on the one-hot response",
                    (
                        "one-hot response (two classes: the second level) coded by the caller; "
                        "scale.x=TRUE on standardized x, scale.y=FALSE"
                    ),
                ),
            ):
                splsda = rule == "splsda"
                yield Case(
                    method,
                    reference_id,
                    "secondary",
                    implementation,
                    f"60x20-c{classes}-seed{seed}-k{ncomp}-eta{eta}",
                    lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta, r=rule: run_r(
                        "sparse_local_refs.R",
                        {"X": X, "labels": labels + 1.0, "Xt": Xt},
                        {"kind": "splsda", "K": k, "eta": e, "select": r},
                    ),
                    lambda X=X, labels=labels, Xt=Xt, k=ncomp, e=eta, c=classes: (
                        _two_class_column(native_sparse_pls_da(X, labels, Xt, k, e), c)
                    ),
                    {"scores": "scores"},
                    params,
                    "n_components=K; sparsity_lambda=eta; kappa=0.5, eps=1e-4, maxstep=100 are the "
                    "stock spls defaults the native fixes; " + note,
                    domain_note=(
                        "splsda deflates with select='simpls', the native with the spls default "
                        "select='pls2': the two agree for one component only"
                        if splsda and ncomp > 1
                        else ""
                    ),
                )


def _two_class_column(result, classes):
    """spls codes two classes by one column (the second level); the native keeps one per class."""
    if classes == 2:
        return {**result, "scores": result["scores"][:, -1:]}
    return result


def native_continuum(X, y, Xt, ncomp, tau):
    from n4m import roles

    model = roles.ContinuumRegression(n_components=ncomp, tau=tau).fit(X, y)
    return {"predictions": np.asarray(model.predict(Xt), dtype=float).ravel()}


def continuum_cases():
    method = "models.regularized.continuum_regression"
    for seed in (121, 122):
        X, y, _ = spectra(seed, 60, 8, k=4, noise=0.3)
        X, Xt, y = X[:45], X[45:], y[:45]
        for tau, gam, domain in (
            (0.5, 1.0, ""),
            (
                0.25,
                1.0,
                (
                    "JICO's weights S^(-1/2)(gamma rho I + (1 - gamma) S)^(-1) s and the native "
                    "S^(-tau) s coincide at tau = 0.5, gamma = 1 only: no gamma reproduces another "
                    "tau (best 0.04 to 0.5 apart on this fixture)"
                ),
            ),
            (
                1.0,
                0.5,
                (
                    "same: no gamma reproduces tau = 1 (the JICO ordinary least squares limit "
                    "gamma = 0 uses S^(-3/2) s)"
                ),
            ),
        ):
            for ncomp in (1, 2, 3):
                yield Case(
                    method,
                    "r-jico",
                    "secondary",
                    f"R JICO::continuum (lambda = 0, gamma = {gam})",
                    f"45x8-seed{seed}-tau{tau}-k{ncomp}",
                    lambda X=X, y=y, Xt=Xt, g=gam, k=ncomp: run_r(
                        "sparse_local_refs.R",
                        {"X": X, "y": y, "Xt": Xt},
                        {"kind": "jico", "gam": g, "om": k},
                    ),
                    lambda X=X, y=y, Xt=Xt, k=ncomp, t=tau: native_continuum(
                        X, y, Xt, k, t
                    ),
                    {"predictions": "predictions"},
                    {"n_components": ncomp, "tau": tau},
                    "n_components=om; lambda=0; gamma=1 at the one shared point tau=0.5 (no "
                    "other tau has a gamma); latent weights fit$a; the response is regressed on "
                    "the latent scores by least squares, as JICO returns weights only",
                    domain_note=domain,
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
                "secondary",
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
