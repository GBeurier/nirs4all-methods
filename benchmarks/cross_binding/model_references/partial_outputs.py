# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Partial-output primaries of the n4m-original methods.

Each method below has no published implementation of its complete output, but a
stock package computes some of its output fields, or all of them on a stated
parameter domain. Each case runs that package function unchanged on the same
inputs and compares the corresponding native fields at the equivalence budget
(atol 1e-12, rtol 1e-10). The R calls are in ``partial_outputs.R``. The
plsVarSel ST-PLS call and its recorded CV draws reuse ``record_plsvarsel.R``.

Fixtures: the selector lane's band design, ``common.spectra`` and the
``latent_reflectance`` NIR-like design of ``qualification_scenarios`` (in-repo
generators, no third-party data).
"""

from __future__ import annotations

import ctypes as ct
from functools import partial

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, run_r, spectra
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate


def reflectance(rows: int, columns: int, seed: int = 21):
    """Latent-reflectance NIR-like spectra: two Gaussian bands, offset 0.6, noise 0.005."""
    d = generate(
        Scenario("partial", "pls", rows, columns, 1, 2, "latent_reflectance", seed)
    )
    return d["x_train"], d["y_train"].ravel(), d["x_eval"]


def bands(seed: int = 100, rows: int = 40, columns: int = 30):
    from benchmarks.cross_binding.qualify_selector_published import band_data

    return band_data(seed, rows, columns)


def python_versions(*names: str) -> dict:
    from importlib.metadata import version

    return {name: version(name) for name in names}


def largest_positive(W, *others):
    """Make the largest |entry| of every column of W positive; apply the signs to the others."""
    W = np.atleast_2d(np.asarray(W, float).reshape(len(W), -1))
    signs = np.sign(W[np.abs(W).argmax(axis=0), np.arange(W.shape[1])])
    return [W * signs] + [
        np.asarray(o, float).reshape(-1, W.shape[1]) * signs for o in others
    ]


# ------------------------------------------------------------------ selection.st


def st_cases():
    """plsVarSel 0.10.0 stpls: CV PRESS over the grid and the fitted coefficients."""
    from benchmarks.cross_binding import qualify_selector_published as lane

    fixtures = (
        ("band-40x30-seed100", *bands()),
        ("reflectance-40x120-seed21", *reflectance(40, 120)[:2]),
    )
    for name, X, y in fixtures:
        for ncomp, shrink, segments in (
            (3, [0.1, 0.3, 0.5], 5),
            (5, [0.0, 0.2, 0.6, 0.9], 4),
        ):
            params = {"n_components": ncomp, "shrink": shrink, "n_segments": segments}
            shared: dict = {}

            def reference(X=X, y=y, params=params, shared=shared):
                out = lane.run_plsvarsel("st", X, y, params, 7)
                shared["draws"] = out["records"]
                ns = len(params["shrink"])
                press = np.asarray(
                    out["result"]["press"], float
                )  # (q=1, ncomp, ns) column-major
                ncomp_eff = press.size // ns
                coef = np.asarray(out["result"]["coef"], float).reshape(
                    (X.shape[1], 1, ncomp_eff, ns), order="F"
                )
                total = press.reshape(ns, ncomp_eff)
                # ST-PLS selection: the first minimum of PRESS with the component varying fastest.
                s, a = np.unravel_index(np.argmin(total), total.shape)
                beta = coef[:, 0, a, s]
                return {
                    "outputs": {
                        "cv_press": total,
                        "coefficients": beta[:, None],
                        "selected_indices": np.flatnonzero(beta != 0.0).astype(float),
                    },
                    "versions": out["versions"],
                }

            def native(X=X, y=y, params=params, shared=shared):
                from n4m import roles

                model = roles.ST(**params).fit(X, y, draws=shared["draws"])
                result = model.fit_result_
                return {
                    "cv_press": result["cv_press"],
                    "coefficients": result["coefficients"],
                    "selected_indices": np.sort(model.selected_indices_).astype(float),
                }

            yield Case(
                "selection.st",
                "r-plsvarsel-stpls",
                "primary",
                "plsVarSel::stpls (validation='CV') PRESS and coefficients",
                f"{name}-k{ncomp}-s{len(shrink)}-seg{segments}",
                reference,
                native,
                {key: key for key in ("cv_press", "coefficients", "selected_indices")},
                params,
                "ncomp=n_components, shrink and segments as given; the recorded cvsegments "
                "permutation is replayed through the draws fit input. The coefficients and "
                "support are those of stpls at the first PRESS minimum.",
            )


# ----------------------------------------------------------------- selection.wvc


def wvc_cases():
    """plsVarSel 0.10.0 WVC_pls without threshold: cumulative and final WVC scores, W, P and Q."""
    fixtures = (
        ("band-40x30-seed100", *bands()),
        ("reflectance-40x120-seed21", *reflectance(40, 120)[:2]),
    )
    for name, X, y in fixtures:
        for ncomp, normalize in ((1, False), (3, True), (5, False)):
            params = {"n_components": ncomp, "normalize": normalize, "top_k": 5}

            def reference(X=X, y=y, ncomp=ncomp, normalize=normalize):
                out = run_r(
                    "partial_outputs.R",
                    {"X": X, "y": y},
                    {"kind": "wvc", "ncomp": ncomp, "normalize": normalize},
                )
                o = out["outputs"]
                W, P, Q = largest_positive(
                    o["weights_w"], o["loadings_p"], o["y_loadings_q"]
                )
                return {
                    "outputs": {
                        "wvc_scores": o["wvc_scores"],
                        "final_scores": o["final_scores"],
                        "weights_w": W,
                        "loadings_p": P,
                        "y_loadings_q": Q,
                    },
                    "versions": out["versions"],
                }

            def native(X=X, y=y, params=params):
                from n4m import roles

                r = roles.WVC(**params).fit(X, y).fit_result_
                W, P, Q = largest_positive(
                    r["weights_w"], r["loadings_p"], r["y_loadings_q"]
                )
                return {
                    "wvc_scores": r["wvc_scores"],
                    "final_scores": np.ravel(r["final_scores"]),
                    "weights_w": W,
                    "loadings_p": P,
                    "y_loadings_q": Q,
                }

            yield Case(
                "selection.wvc",
                "r-plsvarsel-wvc-pls",
                "primary",
                "plsVarSel::WVC_pls (threshold=NULL)",
                f"{name}-k{ncomp}-normalize{int(normalize)}",
                reference,
                native,
                {
                    key: key
                    for key in (
                        "wvc_scores",
                        "final_scores",
                        "weights_w",
                        "loadings_p",
                        "y_loadings_q",
                    )
                },
                params,
                "ncomp and normalize as given, no threshold. Signs: the largest |W| entry of "
                "every component is made positive on both sides (P and Q follow W). The top_k "
                "ranking of the native selector is not part of the package output.",
            )


# ----------------------------------------------- models.regularized.continuum_regression


def continuum_cases():
    """JICO 0.1 continuum: the first Stone-Brooks direction (om = 1)."""
    fixtures = (
        ("spectra-45x8-seed121", *spectra(121, 45, 8, k=4, noise=0.3)[:2]),
        ("reflectance-40x60-seed21", *reflectance(40, 60)[:2]),
    )
    for name, X, y in fixtures:
        for alpha in (0.0, 0.25, 0.5, 0.75, 0.9):
            params = {"n_components": 1, "alpha": alpha, "preset": "jico_0_1"}

            def reference(X=X, y=y, alpha=alpha):
                Xc, yc = X - X.mean(axis=0), y - y.mean()
                out = run_r(
                    "partial_outputs.R",
                    {"X": Xc, "y": yc},
                    {"kind": "jico", "gam": alpha / (1.0 - alpha), "om": 1},
                )
                (c,) = largest_positive(out["outputs"]["directions"])
                return {"outputs": {"direction": c}, "versions": out["versions"]}

            def native(X=X, y=y, params=params):
                from n4m import roles

                beta = np.asarray(
                    roles.ContinuumRegression(**params)
                    .fit(X, y)
                    .fit_result_["coefficients"]
                )
                (c,) = largest_positive(beta / np.linalg.norm(beta))
                return {"direction": c}

            yield Case(
                "models.regularized.continuum_regression",
                "r-jico-continuum",
                "primary",
                "JICO::continuum (direction C, om=1)",
                f"{name}-alpha{alpha}",
                reference,
                native,
                {"direction": "direction"},
                params,
                "gam=alpha/(1-alpha), lambda=0, om=n_components=1, X and y centred by the caller "
                "(JICO does not centre). With one component the native coefficient vector is the "
                "direction times a scalar, so it is compared after unit normalization. The largest "
                "|entry| is made positive on both sides.",
            )


# ---------------------------------------------- preprocessing.derivatives.second_derivative


def second_derivative_cases():
    """prospectr 0.2.8 gapDer(m=2, w=1, s=1): the interior of the twice-applied gradient."""
    fixtures = (
        ("reflectance-40x120-seed21", reflectance(40, 120)[0]),
        ("spectra-30x64-seed7", spectra(7, 30, 64)[0]),
    )
    for name, X in fixtures:
        for delta in (1.0, 2.0):
            for edge_order in (1, 2):
                params = {"delta": delta, "edge_order": edge_order}

                def native(X=X, params=params):
                    from n4m import roles

                    return {
                        "interior": roles.SecondDerivative(**params).fit_transform(X)[
                            :, 2:-2
                        ]
                    }

                yield Case(
                    "preprocessing.derivatives.second_derivative",
                    "r-prospectr-gapder",
                    "primary",
                    "prospectr::gapDer(m=2, w=1, s=1)",
                    f"{name}-delta{delta}-edge{edge_order}",
                    partial(
                        run_r,
                        "partial_outputs.R",
                        {"X": X},
                        {"kind": "gapder", "delta": delta},
                    ),
                    native,
                    {"interior": "interior"},
                    params,
                    "Interior columns 2..p-3 (zero-based), where both gradient passes are central "
                    "differences: (x[j+2] - 2 x[j] + x[j-2]) / (4 delta^2), the gapDer m=2, w=1, s=1 "
                    "filter. The edge columns depend on edge_order and are outside this reference.",
                )


# ------------------------------------------------------- diagnostics.correlation_test


def _correlation_exact(x, y, method: int) -> np.ndarray:
    from n4m import Context
    from n4m._ffi import lib
    from n4m._types import Status

    out = np.empty(4)
    pointer = ct.POINTER(ct.c_double)
    x = np.ascontiguousarray(x, dtype=float)
    y = np.ascontiguousarray(y, dtype=float)
    with Context() as ctx:
        status = lib.n4m_stats_correlation_exact(
            ctx.handle,
            x.ctypes.data_as(pointer),
            y.ctypes.data_as(pointer),
            len(x),
            method,
            10_000_000,
            out.ctypes.data_as(pointer),
        )
    if status != Status.OK:
        raise RuntimeError(f"n4m_stats_correlation_exact returned {status}")
    return out


def correlation_cases():
    """SciPy pearsonr/spearmanr statistics and the exact permutation_test of |r|."""
    X, y, _ = reflectance(40, 120)
    Xb, yb = bands()
    fixtures = (
        ("tied-6", np.array([1.0, 1, 2, 2, 3, 3]), np.array([3.0, 1, 4, 1, 5, 5])),
        ("reflectance-ch30-n7", X[:7, 30], y[:7]),
        ("reflectance-ch60-n40", X[:, 60], y),
        ("band-ch7-n40", Xb[:, 7], yb),
    )
    for name, x, v in fixtures:
        for code, label in enumerate(("pearson", "spearman")):
            exact = len(x) <= 7

            def reference(x=x, v=v, label=label, exact=exact):
                from scipy import stats

                statistic = stats.pearsonr if label == "pearson" else stats.spearmanr
                outputs = {"coefficient": statistic(x, v).statistic}
                if exact:
                    # The documented paired-sample form permutes one sample (n! orderings);
                    # alternative='greater' on |r| is the inclusive absolute tail.
                    test = stats.permutation_test(
                        (x,),
                        lambda a: abs(statistic(a, v).statistic),
                        permutation_type="pairings",
                        n_resamples=np.inf,
                        alternative="greater",
                    )
                    outputs["exact_p_value"] = test.pvalue
                    outputs["max_statistic"] = test.null_distribution.max()
                return {"outputs": outputs, "versions": python_versions("scipy")}

            def native(x=x, v=v, label=label, code=code, exact=exact):
                from n4m import roles

                result = roles.CorrelationTest(method=label, n_permutations=0).run(
                    x[:, None], v
                )
                out = {"coefficient": result["coefficient"]}
                if exact:
                    e = _correlation_exact(x, v, code)
                    out["exact_p_value"], out["max_statistic"] = e[1], e[3]
                return out

            keys = (
                ("coefficient", "exact_p_value", "max_statistic")
                if exact
                else ("coefficient",)
            )
            yield Case(
                "diagnostics.correlation_test",
                "python-scipy-correlation-statistics",
                "primary",
                "scipy.stats.pearsonr/spearmanr statistic and permutation_test exact |r| tail",
                f"{name}-{label}",
                reference,
                native,
                {key: key for key in keys},
                {"method": label, "n": len(x)},
                "Coefficient: the statistic field. Exact p-value: n4m_stats_correlation_exact "
                "against permutation_test((x,), |r(x, y)|, permutation_type='pairings', "
                "n_resamples=inf, alternative='greater'); both enumerate equally likely "
                "arrangements, so the fractions agree. The seeded Monte Carlo p-value has no "
                "published counterpart with the same draws.",
            )


# ------------------------------------------------------- diagnostics.pls_diagnostics


def pls_diagnostics_cases():
    """mdatools pls/predict.pls Q and T2 on NIR-like reflectance (the stock checks use common.spectra)."""
    X, y, Xt = reflectance(40, 120)
    for label, ncomp, scale, holdout in (
        ("centered-nc2", 2, False, False),
        ("standardized-nc3-holdout", 3, True, True),
    ):
        params = {
            "n_components": ncomp,
            "center_x": True,
            "scale_x": scale,
            "center_y": True,
            "scale_y": scale,
        }

        def native(params=params, holdout=holdout):
            from n4m import roles

            return roles.PLSDiagnostics(**params).run(
                X, y, X_target=Xt if holdout else None
            )

        arrays = {"X": X, "y": y, **({"Xt": Xt} if holdout else {})}
        yield Case(
            "diagnostics.pls_diagnostics",
            "r-mdatools-pls-distances",
            "primary",
            "mdatools::pls and predict.pls (direct Q and T2)",
            f"reflectance-40x120-seed21-{label}",
            partial(
                run_r,
                "mdatools_pls.R",
                arrays,
                {
                    "mode": "diagnostics",
                    "n_components": ncomp,
                    "center": True,
                    "scale": scale,
                },
            ),
            native,
            {"q": "q", "t2": "t2"},
            params,
            "SIMPLS, ncomp=n_components, center=TRUE, scale as scale_x=scale_y. Package Q and "
            "T2 at ncomp of the calibration or monitored rows.",
        )


# ---------------------------------------------------- diagnostics.approximate_press


def approximate_press_cases():
    """pls::plsr(validation='LOO', method='simpls') PRESS per rank, one response."""
    X, y, _ = reflectance(40, 60)
    Xb, yb = bands()
    for name, x, v, k in (
        ("reflectance-40x60-seed21", X, y, 4),
        ("band-40x30-seed100", Xb, yb, 3),
    ):
        params = {"max_components": k}

        def native(x=x, v=v, params=params):
            from n4m import roles

            return {
                "press_per_component": roles.ApproximatePress(**params)
                .run(x, v)["press_per_component"]
                .ravel()
            }

        yield Case(
            "diagnostics.approximate_press",
            "r-pls-simpls-loo",
            "primary",
            "pls::plsr(validation='LOO', method='simpls')",
            f"{name}-k{k}",
            partial(run_r, "press.R", {"X": x, "Y": v}, {"n_components": k}),
            native,
            {"press_per_component": "press_per_component"},
            params,
            "Unscaled SIMPLS with fold-local centering, one response: PRESS per rank 1..k.",
        )


# ------------------------------------------------------------- filters.correlation


def correlation_filter_cases():
    """scikit-learn SelectKBest(f_regression, k): the top-k mode of the absolute-correlation filter."""
    for name, X, y in (
        ("reflectance-40x120-seed21", *reflectance(40, 120)[:2]),
        ("band-40x30-seed100", *bands()),
    ):
        for k in (1, 5, 17):
            params = {"top_k": k}

            def reference(X=X, y=y, k=k):
                from sklearn.feature_selection import SelectKBest, f_regression

                support = (
                    SelectKBest(f_regression, k=k).fit(X, y).get_support(indices=True)
                )
                return {
                    "outputs": {"selected_indices": support.astype(float)},
                    "versions": python_versions("scikit-learn"),
                }

            def native(X=X, y=y, params=params):
                from n4m import roles

                return {
                    "selected_indices": np.sort(
                        roles.CorrelationFilter(**params).fit(X, y).selected_indices_
                    ).astype(float)
                }

            yield Case(
                "filters.correlation",
                "python-sklearn-selectkbest-f-regression",
                "primary",
                "sklearn.feature_selection.SelectKBest(f_regression)",
                f"{name}-top{k}",
                reference,
                native,
                {"selected_indices": "selected_indices"},
                params,
                "threshold=0 and top_k=k. f_regression's F = r^2 (n-2) / (1-r^2) is increasing in "
                "|r|, so the k largest F are the k largest |r|. Supports are compared as sorted sets.",
            )


# ------------------------------------------------- utilities.finite_column_quantiles


def finite_quantile_cases():
    """numpy.nanquantile(method='linear') (Hyndman-Fan type 7) on data with NaN and no infinities."""
    probabilities = [0.0, 0.05, 0.25, 0.5, 0.9, 1.0]
    for name, X in (
        ("reflectance-40x120-seed21", reflectance(40, 120)[0]),
        ("band-40x30-seed100", bands()[0]),
    ):
        X = X.copy()
        X[np.random.default_rng(5).random(X.shape) < 0.1] = np.nan

        def reference(X=X):
            return {
                "outputs": {
                    "quantiles": np.nanquantile(
                        X, probabilities, axis=0, method="linear"
                    ),
                    "finite_counts": np.count_nonzero(~np.isnan(X), axis=0).astype(
                        float
                    ),
                },
                "versions": python_versions("numpy"),
            }

        def native(X=X):
            from n4m import roles

            r = roles.FiniteColumnQuantiles(probabilities=probabilities).run(X)
            return {
                "quantiles": r["quantiles"],
                "finite_counts": np.asarray(r["finite_counts"], float),
            }

        yield Case(
            "utilities.finite_column_quantiles",
            "python-numpy-nanquantile",
            "primary",
            "numpy.nanquantile(method='linear')",
            f"{name}-nan10pct",
            reference,
            native,
            {"quantiles": "quantiles", "finite_counts": "finite_counts"},
            {"probabilities": probabilities},
            "Missing values are NaN only (no infinities), where 'finite' and 'not NaN' coincide. "
            "finite_counts is the number of non-NaN values per column.",
        )


# ------------------------------------------------------------- diagnostics.pca_monitor


def pca_monitor_cases():
    """mdatools pca/predict.pca: monitored-row T2 and Q and the eigenvalues at k components."""
    X, _, Xt = reflectance(40, 120)
    Xb = bands(100, 50, 30)[0]
    for name, ref, mon, k in (
        ("reflectance-40x120-seed21", X, Xt, 2),
        ("reflectance-40x120-seed21", X, Xt, 3),
        ("band-50x30-seed100-first40", Xb[:40], Xb[40:], 3),
    ):
        params = {"max_components": k}

        def native(ref=ref, mon=mon, params=params, k=k):
            from n4m import roles

            r = roles.PCAMonitor(**params).run(ref, X_target=mon)
            if r["effective_components"] != k:
                raise RuntimeError(
                    f"effective components {r['effective_components']} != {k}"
                )
            return {
                f: np.ravel(r[f])
                for f in ("monitored_t2", "monitored_q", "eigenvalues")
            }

        yield Case(
            "diagnostics.pca_monitor",
            "r-mdatools-pca",
            "primary",
            "mdatools::pca and predict.pca (T2, Q, eigenvalues)",
            f"{name}-k{k}",
            partial(
                run_r,
                "partial_outputs.R",
                {"X": ref, "Xt": mon},
                {"kind": "pca_monitor", "ncomp": k},
            ),
            native,
            {f: f for f in ("monitored_t2", "monitored_q", "eigenvalues")},
            params,
            "ncomp = effective components (all max_components resolved). Out-of-fold limits, "
            "counts and centroid statistics are outside this reference.",
        )


# ----------------------------------------------------------- utilities.transfer_metrics


def transfer_metrics_cases():
    """FactoMineR coeffRV (linear CKA) and scikit-learn PCA explained-variance ratios."""
    pairs = (
        (
            "reflectance-40x120-seeds21-22",
            reflectance(40, 120, 21)[0],
            reflectance(40, 120, 22)[0],
        ),
        ("band-40x30-seeds100-101", bands(100)[0], bands(101)[0]),
    )
    for name, S, T in pairs:
        params = {"n_components": 3, "k_neighbors": 3, "seed": 1, "paired": True}

        def native(S=S, T=T, params=params):
            from n4m import roles

            return roles.TransferMetrics(**params).run(S, X_target=T)

        yield Case(
            "utilities.transfer_metrics",
            "r-factominer-coeffrv",
            "primary",
            "FactoMineR::coeffRV",
            name,
            partial(run_r, "partial_outputs.R", {"X": S, "Z": T}, {"kind": "coeffrv"}),
            native,
            {"cka_similarity": "cka_similarity"},
            params,
            "paired=true. Linear CKA of the centred representations equals the RV coefficient "
            "of the column-centred configurations (Kornblith et al. 2019).",
        )

        def evr(S=S, T=T):
            from sklearn.decomposition import PCA

            return {
                "outputs": {
                    "evr_source": PCA(3).fit(S).explained_variance_ratio_.sum(),
                    "evr_target": PCA(3).fit(T).explained_variance_ratio_.sum(),
                },
                "versions": python_versions("scikit-learn"),
            }

        yield Case(
            "utilities.transfer_metrics",
            "python-sklearn-pca-evr",
            "secondary",
            "sklearn.decomposition.PCA explained_variance_ratio_",
            name,
            evr,
            native,
            {"evr_source": "evr_source", "evr_target": "evr_target"},
            params,
            "Sum of the first n_components explained-variance ratios of each domain's own PCA.",
        )


# ----------------------------------------------------------- models.specialized.recursive


def recursive_cases():
    """pls::plsr(method='simpls', scale=FALSE) on the final window: the estimator's predictions."""
    X, y, Xt = reflectance(40, 120)
    Xs, ys, _ = spectra(31, 50, 20)
    for name, x, v, xt in (
        ("reflectance-40x120-seed21", X, y, Xt),
        ("spectra-35x20-seed31", Xs[:35], ys[:35], Xs[35:]),
    ):
        for window in (len(x), 25):
            params = {
                "n_components": 2,
                "window_size": window,
                "scale_x": False,
                "scale_y": False,
            }

            def native(x=x, v=v, xt=xt, params=params):
                from n4m import roles

                return {
                    "predictions": roles.RecursivePLS(**params).fit(x, v).predict(xt)
                }

            yield Case(
                "models.specialized.recursive",
                "r-pls-simpls-window",
                "secondary",
                "pls::plsr(method='simpls', scale=FALSE) on the final window",
                f"{name}-window{window}",
                partial(
                    run_r,
                    "partial_outputs.R",
                    {"X": x[-window:], "y": v[-window:], "Xt": xt},
                    {"kind": "plsr", "ncomp": 2},
                ),
                native,
                {"predictions": "predictions"},
                params,
                "The estimator fit on the last window_size calibration rows with scale_x = scale_y "
                "= false. The chronological per-row update procedure is outside this reference.",
            )


# ------------------------------------------------------- preprocessing.scatter.weighted_snv


def weighted_snv_cases():
    """prospectr standardNormalVariate: the uniform-weight, ddof=1 subdomain."""
    for name, X in (
        ("reflectance-40x120-seed21", reflectance(40, 120)[0]),
        ("spectra-30x64-seed7", spectra(7, 30, 64)[0]),
    ):
        params = {"weights": [1.0] * X.shape[1], "ddof": 1}

        def native(X=X, params=params):
            from n4m import roles

            return {"transformed": roles.WeightedSNV(**params).fit_transform(X)}

        yield Case(
            "preprocessing.scatter.weighted_snv",
            "r-prospectr-snv",
            "secondary",
            "prospectr::standardNormalVariate",
            f"{name}-uniform-ddof1",
            partial(run_r, "partial_outputs.R", {"X": X}, {"kind": "snv"}),
            native,
            {"transformed": "transformed"},
            {"ddof": 1, "weights": "uniform"},
            "Equal weights and ddof=1: the weighted row mean and variance reduce to the row mean "
            "and the n-1 sample variance. Rows have variance above eps.",
        )


def degenerate_pls_cases():
    """Ridge PLS at ridge_lambda=0 and one full-rate boosting stage reduce to stock SIMPLS.

    Like the recursive final window and uniform-weight SNV, these settings reduce the method to
    a plain published call: secondary references, without a verdict on the method.
    """
    X, y, Xt = reflectance(40, 120)
    Xs, ys, _ = spectra(31, 50, 20)
    variants = (
        (
            "models.regularized.ridge_pls",
            "r-pls-simpls-ridge-zero",
            "ridge-lambda0-unscaled",
            lambda k: {
                "n_components": k,
                "ridge_lambda": 0.0,
                "scale_x": False,
                "scale_y": False,
            },
            "RidgePLS",
            "ridge_lambda=0 with scale_x=scale_y=false appends zero rows, which leave X'X and "
            + "X'y unchanged: the fit is centred unscaled SIMPLS.",
        ),
        (
            "models.ensembles.boosting_pls",
            "r-pls-simpls-single-stage",
            "one-stage-rate1",
            lambda k: {"n_components": k, "n_estimators": 1, "learning_rate": 1.0},
            "BoostingPLS",
            "One stage at learning_rate=1 fits SIMPLS to the centred response once.",
        ),
    )
    for method, ref_id, label, make, role, note in variants:
        for name, x, v, xt in (
            ("reflectance-40x120-seed21", X, y, Xt),
            ("spectra-35x20-seed31", Xs[:35], ys[:35], Xs[35:]),
        ):
            for k in (2, 3):
                params = make(k)

                def native(x=x, v=v, xt=xt, params=params, role=role):
                    from n4m import roles

                    return {
                        "predictions": getattr(roles, role)(**params)
                        .fit(x, v)
                        .predict(xt)
                    }

                yield Case(
                    method,
                    ref_id,
                    "secondary",
                    "pls::plsr(method='simpls', scale=FALSE)",
                    f"{name}-{label}-k{k}",
                    partial(
                        run_r,
                        "partial_outputs.R",
                        {"X": x, "y": v, "Xt": xt},
                        {"kind": "plsr", "ncomp": k},
                    ),
                    native,
                    {"predictions": "predictions"},
                    params,
                    note,
                )


FAMILIES = (
    st_cases,
    wvc_cases,
    continuum_cases,
    second_derivative_cases,
    correlation_cases,
    pls_diagnostics_cases,
    approximate_press_cases,
    correlation_filter_cases,
    finite_quantile_cases,
    pca_monitor_cases,
    transfer_metrics_cases,
    recursive_cases,
    weighted_snv_cases,
    degenerate_pls_cases,
)


def cases():
    for family in FAMILIES:
        yield from family()
