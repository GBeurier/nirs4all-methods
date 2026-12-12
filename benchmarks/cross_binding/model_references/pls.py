# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""PLS and PCR regression against R pls (primary of PCR and PLS regression),
scikit-learn, ikpls and mixOmics (secondaries).

Held-out predictions and (where the score definition is shared) the held-out
latent scores of the native fit are compared elementwise with the reference
fitted on the same calibration rows.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    SkipCell,
    py_version,
    run_r,
    spectra,
)

# (id, rows, columns, latent rank of the data, responses, components)
SCENARIOS = [
    ("tall-pls1", 60, 10, 4, 1, 3),
    ("wide-pls1", 25, 40, 5, 1, 4),
    ("tall-pls2", 50, 15, 4, 3, 3),
]


def data(seed: int, rows: int, cols: int, rank: int, responses: int):
    X, y, scores = spectra(seed, rows + 15, cols, k=rank)
    rng = np.random.default_rng(seed + 1)
    columns = [y] + [
        scores @ rng.normal(size=rank) + 0.05 * rng.normal(size=rows + 15)
        for _ in range(responses - 1)
    ]
    Y = np.column_stack(columns)
    return X[:rows], Y[:rows], X[rows:]


def native_fit(role: str, params: dict, X, Y, Xt, scores: bool = True) -> dict:
    from n4m import roles

    model = getattr(roles, role)(**params).fit(X, Y if Y.shape[1] > 1 else Y.ravel())
    out = {
        "predictions": np.asarray(model.predict(Xt), dtype=float).reshape(len(Xt), -1)
    }
    if scores:
        out["scores"] = np.asarray(model.transform(Xt), dtype=float)
    return out


def r_pls(fun: str, method: str | None, X, Y, Xt, ncomp, scale_x, scale_y):
    return run_r(
        "pls_models.R",
        {"X": X, "Y": Y, "Xt": Xt},
        {
            "fun": fun,
            "method": method,
            "ncomp": ncomp,
            "scale_x": scale_x,
            "scale_y": scale_y,
        },
    )


def sklearn_pls(X, Y, Xt, ncomp, scale, tight=True):
    from sklearn.cross_decomposition import PLSRegression

    # The default tol 1e-6 and max_iter 500 stop the PLS2 power iteration early.
    extra = {"tol": 1e-30, "max_iter": 100000} if tight else {}
    model = PLSRegression(n_components=ncomp, scale=scale, **extra).fit(X, Y)
    return {
        "outputs": {"predictions": np.asarray(model.predict(Xt)).reshape(len(Xt), -1)},
        "versions": {"scikit-learn": py_version("scikit-learn")},
    }


def ikpls_pls(X, Y, Xt, ncomp, scale_x, scale_y, algorithm=1):
    from ikpls.numpy import PLS

    model = PLS(
        algorithm=algorithm,
        center_X=True,
        center_Y=True,
        scale_X=scale_x,
        scale_Y=scale_y,
    )
    model.fit(X, Y, A=ncomp)
    stable = getattr(model, "max_stable_components", None)
    if stable is not None and stable < ncomp:
        raise SkipCell(f"ikpls kept {stable} numerically stable components of {ncomp}")
    return {
        "outputs": {
            "predictions": np.asarray(model.predict(Xt)[ncomp - 1]).reshape(len(Xt), -1)
        },
        "versions": {"ikpls": py_version("ikpls"), "algorithm": str(algorithm)},
    }


def mixomics_pls(X, Y, Xt, ncomp, scale):
    return run_r(
        "mixomics_pls.R", {"X": X, "Y": Y, "Xt": Xt}, {"ncomp": ncomp, "scale": scale}
    )


# Native solver -> pls::plsr method. svd, power and randomized_svd have no
# counterpart in pls: they are outside the primary reference's domain.
PLSR_METHOD = {
    "simpls": "simpls",
    "nipals": "oscorespls",
    "orthogonal_scores": "oscorespls",
    "kernel_algorithm": "kernelpls",
    "wide_kernel": "widekernelpls",
}
SCORE_SOLVERS = {
    "simpls",
    "nipals",
    "orthogonal_scores",
}  # kernelpls normalises scores otherwise


def pcr_cases():
    method = "models.pls.pcr"
    for sid, rows, cols, rank, responses, ncomp in SCENARIOS:
        X, Y, Xt = data(10, rows, cols, rank, responses)
        for scale_x in (False, True):
            params = {
                "n_components": ncomp,
                "center_x": True,
                "scale_x": scale_x,
                "center_y": True,
                "scale_y": False,
            }
            scenario = f"{sid}-k{ncomp}-scale_x={scale_x}"
            native = lambda p=params, X=X, Y=Y, Xt=Xt: native_fit("PCR", p, X, Y, Xt)
            yield Case(
                method,
                "r-pls-pcr",
                "primary",
                "R pls::pcr",
                scenario,
                lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=scale_x: r_pls(
                    "pcr", None, X, Y, Xt, k, s, False
                ),
                native,
                {"predictions": "predictions", "scores": "scores"},
                params,
                "n_components=ncomp, scale_x=scale (sd), center_x=center=TRUE; scale_y=FALSE "
                "(pls::pcr has no response scaling)",
                ("scores",),
            )
            yield Case(
                method,
                "python-sklearn-pipeline-pipeline",
                "secondary",
                "sklearn Pipeline(StandardScaler, PCA(svd_solver='full'), LinearRegression)",
                scenario,
                lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=scale_x: sklearn_pcr(X, Y, Xt, k, s),
                native,
                {"predictions": "predictions"},
                params,
                "StandardScaler(with_std=scale_x); PCA(n_components, svd_solver='full'); OLS",
            )


def sklearn_pcr(X, Y, Xt, ncomp, scale_x):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(with_std=scale_x),
        PCA(n_components=ncomp, svd_solver="full"),
        LinearRegression(),
    ).fit(X, Y)
    return {
        "outputs": {"predictions": np.asarray(model.predict(Xt)).reshape(len(Xt), -1)},
        "versions": {"scikit-learn": py_version("scikit-learn")},
    }


def pls_regression_cases():
    method = "models.pls.pls_regression"
    for sid, rows, cols, rank, responses, ncomp in SCENARIOS:
        X, Y, Xt = data(20, rows, cols, rank, responses)
        for solver, r_method in PLSR_METHOD.items():
            if solver == "wide_kernel" and rows >= cols:
                continue
            for scale_x, scale_y in ((False, False), (True, True), (True, False)):
                params = {
                    "n_components": ncomp,
                    "solver": solver,
                    "center_x": True,
                    "scale_x": scale_x,
                    "center_y": True,
                    "scale_y": scale_y,
                }
                scenario = (
                    f"{sid}-k{ncomp}-{solver}-sx={int(scale_x)}-sy={int(scale_y)}"
                )
                native = lambda p=params, X=X, Y=Y, Xt=Xt, s=solver in SCORE_SOLVERS: (
                    native_fit("PLSRegression", p, X, Y, Xt, scores=s)
                )
                keys = {"predictions": "predictions"}
                if solver in SCORE_SOLVERS:
                    keys["scores"] = "scores"
                yield Case(
                    method,
                    "r-pls-plsr",
                    "primary",
                    f"R pls::plsr(method='{r_method}')",
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, k=ncomp, m=r_method, sx=scale_x, sy=scale_y: (
                        r_pls("plsr", m, X, Y, Xt, k, sx, sy)
                    ),
                    native,
                    keys,
                    params,
                    f"solver={solver} -> method='{r_method}'; n_components=ncomp; scale_x=scale (sd); "
                    "scale_y: responses divided by their sd before the fit and multiplied back "
                    "(pls::plsr scales X only); oscorespls: tol=eps^2 and maxit=1e5 (its default "
                    "tol=sqrt(eps) limits PLS2 agreement to about 1e-10)",
                    ("scores",),
                )
                if solver != "nipals":
                    continue
                if scale_x == scale_y and responses > 1:
                    yield Case(
                        method,
                        "python-sklearn-cross-decomposition-plsregression",
                        "secondary",
                        "sklearn.cross_decomposition.PLSRegression(scale=scale_x), default tol and max_iter",
                        scenario + "-default-convergence",
                        lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=scale_x: sklearn_pls(
                            X, Y, Xt, k, s, tight=False
                        ),
                        native,
                        {"predictions": "predictions"},
                        params,
                        "as the tightened cell, but tol=1e-6 and max_iter=500 (scikit-learn defaults) "
                        "stop the PLS2 power iteration early",
                    )
                if scale_x == scale_y:
                    yield Case(
                        method,
                        "python-sklearn-cross-decomposition-plsregression",
                        "secondary",
                        "sklearn.cross_decomposition.PLSRegression(scale=scale_x)",
                        scenario,
                        lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=scale_x: sklearn_pls(
                            X, Y, Xt, k, s
                        ),
                        native,
                        {"predictions": "predictions"},
                        params,
                        "scale=scale_x=scale_y (scikit-learn scales X and Y together); NIPALS; "
                        "tol=1e-30 and max_iter=100000 so the PLS2 iteration converges to machine precision",
                    )
                    yield Case(
                        method,
                        "r-mixomics-pls",
                        "secondary",
                        "R mixOmics::pls(mode='regression')",
                        scenario,
                        lambda X=X, Y=Y, Xt=Xt, k=ncomp, s=scale_x: mixomics_pls(
                            X, Y, Xt, k, s
                        ),
                        native,
                        {"predictions": "predictions"},
                        params,
                        "scale=scale_x=scale_y (mixOmics scales X and Y together)",
                    )
                yield Case(
                    method,
                    "python-ikpls",
                    "secondary",
                    "ikpls.numpy.PLS(algorithm=1)",
                    scenario,
                    lambda X=X, Y=Y, Xt=Xt, k=ncomp, sx=scale_x, sy=scale_y: ikpls_pls(
                        X, Y, Xt, k, sx, sy
                    ),
                    native,
                    {"predictions": "predictions"},
                    params,
                    "scale_X=scale_x, scale_Y=scale_y, center_X=center_Y=True; algorithm 1",
                )


def pls_fit_simple_cases():
    """SimplePLS: SIMPLS on standardised X and Y (n4m declares one parameter)."""
    method = "models.pls.pls_fit_simple"
    for sid, rows, cols, rank, responses, ncomp in SCENARIOS:
        X, Y, Xt = data(30, rows, cols, rank, responses)
        params = {"n_components": ncomp}
        scenario = f"{sid}-k{ncomp}"
        native = lambda p=params, X=X, Y=Y, Xt=Xt: native_fit("SimplePLS", p, X, Y, Xt)
        mapping = "n_components=ncomp; centred and standardised X and Y (the native fixes both)"
        nipals = (
            (
                "NIPALS deflation differs from SIMPLS for several responses: the native is SIMPLS "
                "(it equals pls::plsr(method='simpls') on standardised X and Y)"
            )
            if responses > 1
            else ""
        )
        yield Case(
            method,
            "python-sklearn-cross-decomposition-plsregression",
            "primary",
            "sklearn.cross_decomposition.PLSRegression(scale=True)",
            scenario,
            lambda X=X, Y=Y, Xt=Xt, k=ncomp: sklearn_pls(X, Y, Xt, k, True),
            native,
            {"predictions": "predictions"},
            params,
            "scale=True; NIPALS deflation (equals SIMPLS for one response only)",
            domain_note=nipals,
        )
        yield Case(
            method,
            "python-ikpls",
            "secondary",
            "ikpls.numpy.PLS(algorithm=1)",
            scenario,
            lambda X=X, Y=Y, Xt=Xt, k=ncomp: ikpls_pls(X, Y, Xt, k, True, True),
            native,
            {"predictions": "predictions"},
            params,
            mapping,
            domain_note=nipals,
        )
        yield Case(
            method,
            "r-mixomics",
            "secondary",
            "R mixOmics::pls(mode='regression')",
            scenario,
            lambda X=X, Y=Y, Xt=Xt, k=ncomp: mixomics_pls(X, Y, Xt, k, True),
            native,
            {"predictions": "predictions"},
            params,
            mapping,
            domain_note=nipals,
        )
        yield Case(
            method,
            "r-pls",
            "secondary",
            "R pls::plsr(method='simpls')",
            scenario,
            lambda X=X, Y=Y, Xt=Xt, k=ncomp: r_pls(
                "plsr", "simpls", X, Y, Xt, k, True, True
            ),
            native,
            {"predictions": "predictions"},
            params,
            mapping,
        )


def cases():
    yield from pcr_cases()
    yield from pls_regression_cases()
    yield from pls_fit_simple_cases()
