# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Diagnostics against their published implementations.

PLS diagnostics and monitoring: R mdatools::pls. Variance components and mixed
effects: R lme4::lmer (REML and ML). Local outlier factor: R dbscan::lof.
HDBSCAN: the Python hdbscan package. Linear SHAP: shap.LinearExplainer, the
authors' implementation, which is the primary of diagnostics.explain.linear_shap.

Every reference is called with the parameters of the native call; the mapping is
recorded in each cell. Native calls go through ``n4m.roles`` (and the
``n4m.component_analysis`` / ``n4m.explain`` bindings) on libn4m.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    REPO,
    Case,
    SkipCell,
    py_version,
    run_r,
    spectra,
)

# --------------------------------------------------------------- PLS (mdatools)

MDATOOLS = "mdatools::pls"
PLS_MAPPING = (
    "mdatools::pls(ncomp = n_components, center = center, scale = scale, "
    "method = 'simpls', cv = NULL); the native call uses center_x = center_y = "
    "center and scale_x = scale_y = scale (the native defaults standardize, "
    "mdatools standardizes only when scale = TRUE). "
    "DModX is not an mdatools output: it is computed from the package Q as "
    "sqrt(Q (n - a - 1) / sum(Q)), the native definition with its reference "
    "residual scale taken from the calibration rows."
)


def pls_data(seed: int = 5, rows: int = 40, columns: int = 12):
    X, y, _ = spectra(seed, rows, columns, k=3)
    return X, y


def monitored_rows(columns: int = 12):
    """Fifteen rows of a second draw, the first four moved off the calibration subspace."""
    X, _, _ = spectra(6, 15, columns, k=3)
    X = X.copy()
    X[:4] += 0.8 * np.sin(np.linspace(0, 6, columns))
    return X


def pls_preprocessing(center: bool, scale: bool) -> dict:
    return {
        "center_x": center,
        "scale_x": scale,
        "center_y": center,
        "scale_y": scale,
    }


def pls_diagnostics_case(
    scenario, n_components, center, scale, keys, domain_note="", *, holdout=False
) -> Case:
    X, y = pls_data()
    Xt = monitored_rows() if holdout else None
    params = {"n_components": n_components, **pls_preprocessing(center, scale)}

    def native():
        from n4m import roles
        from pls4all import Algorithm, Config, Context, Deflation, Model, Solver
        from pls4all._methods import pls_diagnostics_compute

        if Xt is None:
            return roles.PLSDiagnostics(**params).run(X, y)
        with Context() as ctx, Config() as cfg:
            cfg.algorithm = Algorithm.PLS_REGRESSION
            cfg.deflation = Deflation.REGRESSION
            cfg.solver = Solver.SIMPLS
            cfg.store_scores = True
            for key, value in params.items():
                setattr(cfg, key, value)
            with Model.fit(ctx, cfg, X, y) as fitted:
                result = pls_diagnostics_compute(ctx, fitted, Xt, X_reference=X)
                try:
                    return {key: result.matrix(key).ravel() for key in keys}
                finally:
                    result.close()

    return Case(
        method="diagnostics.pls_diagnostics",
        reference_id="r-mdatools-pls-diagnostic" if center else "r-mdatools",
        role="primary" if center else "secondary",
        implementation="mdatools::pls and predict.pls (PLS diagnostics)" if center else MDATOOLS,
        scenario=scenario,
        reference=lambda: run_r(
            "mdatools_pls.R",
            {"X": X, "y": y, **({"Xt": Xt} if holdout else {})},
            {
                "mode": "diagnostics",
                "n_components": n_components,
                "center": center,
                "scale": scale,
            },
        ),
        native=native,
        compare_keys=keys,
        parameters={**params, "shape": list(X.shape)},
        mapping=PLS_MAPPING,
        domain_note=domain_note,
    )


STOCK_T2 = (
    "Stock mdatools T2 normalizes each score by the PLS score eigenvalue (mean "
    "square of the scores); the native diagnostic uses the centered sample "
    "variance. The two agree only when the scores have zero mean."
)


def pls_diagnostics_cases():
    stat = {"q": "q", "dmodx": "dmodx", "t2": "t2"}
    yield pls_diagnostics_case("centered-nc2", 2, True, False, stat)
    yield pls_diagnostics_case("centered-nc1", 1, True, False, stat)
    yield pls_diagnostics_case("standardized-nc3", 3, True, True, stat)
    yield pls_diagnostics_case("centered-nc2-holdout", 2, True, False, stat, holdout=True)
    yield pls_diagnostics_case("standardized-nc3-holdout", 3, True, True, stat, holdout=True)
    yield pls_diagnostics_case(
        "uncentered-q-dmodx", 2, False, False, {"q": "q", "dmodx": "dmodx"}
    )
    yield pls_diagnostics_case(
        "uncentered-stock-t2", 2, False, False, {"t2": "t2"}, STOCK_T2
    )


def pls_monitoring_case(
    scenario, n_components, center, scale, keys, domain_note="", *, alpha=0.05,
    shifted_design=False,
) -> Case:
    if shifted_design:
        # New rows from the same population and two controlled shifts. One
        # follows a calibration direction and one lies outside the signal space.
        all_x, all_y = pls_data(rows=68, columns=16)
        X, y = all_x[:56], all_y[:56]
        Xt = all_x[56:].copy()
        directions = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[2]
        Xt[0] += 7 * directions[0]
        Xt[1] += 3 * directions[-1]
    else:
        X, y = pls_data()
        Xt = monitored_rows()
    primary = center and not domain_note
    params = {
        "n_components": n_components,
        "alpha": alpha,
        **pls_preprocessing(center, scale),
    }

    def native():
        from n4m import roles

        return roles.PLSMonitoring(**params).run(X, y, X_target=Xt)

    return Case(
        method="diagnostics.pls_monitoring",
        reference_id="r-mdatools-pls-empirical" if primary else "r-mdatools",
        role="primary" if primary else "secondary",
        implementation="mdatools::pls and predict.pls (empirical PLS limits)" if primary else MDATOOLS,
        scenario=scenario,
        reference=lambda: run_r(
            "mdatools_pls.R",
            {"X": X, "y": y, "Xt": Xt},
            {
                "mode": "monitoring",
                "n_components": n_components,
                "alpha": alpha,
                "center": center,
                "scale": scale,
            },
        ),
        native=native,
        compare_keys=keys,
        parameters={**params, "shape": list(X.shape), "monitored": list(Xt.shape)},
        mapping=(
            PLS_MAPPING.split(" DModX")[0]
            + " T2 and Q of the calibration rows come from the package model and "
            "those of the monitored rows from predict(model, Xt)$xdecomp. The "
            "native control limit is the empirical type-7 (1 - alpha) quantile of "
            "the reference statistics: it is applied by stats::quantile to the "
            "mdatools reference statistics, because the package limits are "
            "moment-based (lim.type = 'ddmoments'); those are compared in the "
            "stock-limits cell."
        ),
        domain_note=domain_note,
    )


STOCK_LIMITS = (
    "mdatools derives its control limits from the moments of the reference "
    "statistics (data-driven moments, Extremes limits); the native method uses "
    "the empirical (1 - alpha) sample quantile. They are different definitions."
)


def pls_monitoring_cases():
    statistics = {
        "t2": "t2",
        "q": "q",
        "t2_reference": "t2_reference",
        "q_reference": "q_reference",
        "t2_threshold": "t2_threshold",
        "q_threshold": "q_threshold",
        "t2_alarms": "t2_alarms",
        "q_alarms": "q_alarms",
        "any_alarms": "any_alarms",
    }
    yield pls_monitoring_case("centered-nc2", 2, True, False, statistics)
    yield pls_monitoring_case("standardized-nc3", 3, True, True, statistics)
    yield pls_monitoring_case(
        "holdout-leverage-and-residual-nc1", 1, True, False, statistics,
        alpha=0.10, shifted_design=True,
    )
    yield pls_monitoring_case(
        "holdout-leverage-and-residual-nc3", 3, True, True, statistics,
        alpha=0.01, shifted_design=True,
    )
    yield pls_monitoring_case(
        "stock-limits",
        2,
        True,
        False,
        {"t2_threshold_stock": "t2_threshold", "q_threshold_stock": "q_threshold"},
        STOCK_LIMITS,
    )
    yield pls_monitoring_case(
        "uncentered-q",
        2,
        False,
        False,
        {"q": "q", "q_reference": "q_reference"},
    )
    yield pls_monitoring_case(
        "uncentered-stock-t2",
        2,
        False,
        False,
        {"t2": "t2", "t2_reference": "t2_reference"},
        STOCK_T2,
    )


# ------------------------------------------------------------- lme4 (REML / ML)

LME4_OPTIMIZER = (
    "lme4::lmer(control = lmerControl(optimizer = 'bobyqa', "
    "optCtrl = list(rhoend = 1e-12, maxfun = 1e7)))"
)
LME4_FLOOR = (
    "lme4 maximizes the profiled criterion numerically; the criterion is flat at "
    "its optimum, so the variance estimates stop about 1e-9 (balanced one-way "
    "design) to 1e-7 (several fixed effects, unbalanced) relative from the optimum "
    "that the native method locates, while the log-likelihood agrees to 1e-15."
)


def one_way_data(sizes, seed, groups_sd=1.5, offset=10.0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    effect = rng.normal(size=len(sizes))[groups] * groups_sd
    return offset + effect + rng.normal(size=groups.size), groups


def variance_components_case(scenario, sizes, seed) -> Case:
    x, groups = one_way_data(sizes, seed)

    def native():
        from n4m import roles

        return roles.VarianceComponents().run(x.reshape(-1, 1), groups=groups)

    return Case(
        method="diagnostics.variance_components",
        reference_id="r-lme4-lmer",
        role="secondary",
        implementation="lme4::lmer",
        scenario=scenario,
        reference=lambda: run_r(
            "lme4_refs.R",
            {"y": x, "groups": groups},
            {"reml": True, "rhoend": 1e-12},
        ),
        native=native,
        compare_keys={
            "between": "between",
            "within": "within",
            "icc": "icc",
            "log_likelihood": "log_likelihood",
        },
        parameters={"group_sizes": list(sizes), "seed": seed},
        mapping=(
            "lmer(x ~ 1 + (1 | group), REML = TRUE) with " + LME4_OPTIMIZER + ": "
            "between = the group variance of VarCorr, within = sigma^2, "
            "icc = between / (between + within), log_likelihood = the REML "
            "logLik. Native: VarianceComponents() on the single feature column."
        ),
    )


def variance_components_cases():
    yield variance_components_case("balanced-8x5", [5] * 8, 3)
    yield variance_components_case("unbalanced-10", [2, 3, 5, 8, 1, 6, 4, 7, 9, 3], 4)


def mixed_effects_data(sizes=(3, 5, 7, 4, 6, 8, 5, 2, 9, 6), seed=3):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    rows = groups.size
    X = np.column_stack([np.ones(rows), rng.normal(size=rows), rng.normal(size=rows)])
    y = (
        X @ [1.0, 2.0, -0.5]
        + rng.normal(size=len(sizes))[groups] * 1.2
        + rng.normal(size=rows) * 0.7
    )
    return X, y, groups


def mixeff_library():
    """libn4m with the optional Gaussian mixed-effects backend (cargo build)."""
    path = os.environ.get(
        "N4M_MIXEFF_LIB", str(REPO / "build/analysis-all/cpp/src/libn4m.so")
    )
    if not os.path.exists(path):
        raise SkipCell("no libn4m built with N4M_WITH_MIXEFF=ON")
    return path


_MIXED_CALL = (
    "import json, sys\n"
    "import numpy as np\n"
    "import n4m.component_analysis as ca\n"
    "job = json.load(sys.stdin)\n"
    "r = ca.mixed_effects(np.array(job['X']), np.array(job['y']),\n"
    "                     np.array(job['groups']), **job['options'])\n"
    "json.dump(r, sys.stdout)\n"
)


def native_mixed_effects(X, y, groups, **options) -> dict:
    """Run n4m mixed_effects against the library that carries the backend."""
    library = mixeff_library()
    environment = dict(
        os.environ,
        N4M_LIB_PATH=library,
        PYTHONPATH=os.pathsep.join(
            [str(REPO / "bindings/python/src")]
            + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
        ),
    )
    completed = subprocess.run(
        [sys.executable, "-c", _MIXED_CALL],
        input=json.dumps(
            {
                "X": np.asarray(X).tolist(),
                "y": np.asarray(y).tolist(),
                "groups": np.asarray(groups).tolist(),
                "options": options,
            }
        ),
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"mixed_effects failed:\n{completed.stderr[-1200:]}")
    result = json.loads(completed.stdout)
    if result["state"] != "ready":
        raise SkipCell(f"mixed-effects backend unavailable: {result['reason']}")
    return {
        "beta": np.asarray(result["beta"], dtype=float),
        "standard_errors": np.asarray(result["standard_errors"], dtype=float),
        "covariance": np.asarray(result["covariance"], dtype=float),
        "variances": np.asarray(result["variances"], dtype=float),
        "log_likelihood": np.asarray(
            [result["diagnostics"]["log_likelihood"]], dtype=float
        ),
    }


def mixed_effects_case(scenario, reml) -> Case:
    X, y, groups = mixed_effects_data()
    options = {"reml": 1 if reml else 0, "tolerance": 1e-15, "max_evaluations": 100000}
    return Case(
        method="model_selection.mixed_effects",
        reference_id="r-lme4-lmer-single-intercept",
        role="secondary",
        implementation="lme4::lmer",
        scenario=scenario,
        reference=lambda: run_r(
            "lme4_refs.R",
            {"y": y, "groups": groups, "X": X},
            {"reml": reml, "rhoend": 1e-12},
        ),
        native=lambda: native_mixed_effects(X, y, groups, **options),
        compare_keys={
            "beta": "beta",
            "standard_errors": "standard_errors",
            "covariance": "covariance",
            "variances": "variances",
            "log_likelihood": "log_likelihood",
        },
        parameters={
            "reml": reml,
            "rows": int(y.size),
            "groups": int(groups.max() + 1),
            "native_options": options,
        },
        mapping=(
            "lmer(y ~ 0 + x1 + x2 + x3 + (1 | group), REML = reml) with "
            + LME4_OPTIMIZER
            + "; native mixed_effects(X, y, groups, reml, tolerance = 1e-15, "
            "max_evaluations = 1e5) with the intercept in X. variances = "
            "(residual, group) = (sigma^2, VarCorr group); standard errors and "
            "covariance are sqrt(diag(vcov)) and vcov of the fixed effects "
            "(conditional on the variance estimates). The native call runs on a "
            "libn4m built with the optional Rust mixed-effects backend "
            "(build/analysis-all), the default dev-release build has none."
        ),
    )


def lme4_cases():
    yield from variance_components_cases()
    yield mixed_effects_case("reml-3-fixed-10-groups", True)
    yield mixed_effects_case("ml-3-fixed-10-groups", False)


# ------------------------------------------------------------- dbscan::lof


LOF_TIES = (
    "With tied k-distances (every row of a lattice has several equidistant "
    "neighbors) dbscan::lof and the native fixed-k neighborhood give different "
    "factors."
)


def local_density_case(
    scenario, seed, columns, neighbors, rows=80, lattice=False
) -> Case:
    if lattice:
        X = np.array([[i, j] for i in range(9) for j in range(9)], dtype=float)
    else:
        X, _, _ = spectra(seed, rows, columns, k=3, noise=0.3)

    def native():
        from n4m import roles

        out = roles.LocalDensity(n_neighbors=neighbors).run(X)
        return {"lof": np.asarray(out["lof_values"], dtype=float).ravel()}

    return Case(
        method="diagnostics.local_density",
        reference_id="r-dbscan-lof",
        role="secondary",
        implementation="dbscan::lof",
        scenario=scenario,
        reference=lambda: run_r("dbscan_lof.R", {"X": X}, {"n_neighbors": neighbors}),
        native=native,
        compare_keys={"lof": "lof"},
        parameters={
            "shape": list(X.shape),
            "n_neighbors": neighbors,
            "mode": "training",
        },
        domain_note=LOF_TIES if lattice else "",
        mapping=(
            "dbscan::lof(X, minPts = n_neighbors + 1): dbscan counts the point "
            "itself in minPts, the native n_neighbors excludes it. Native: "
            "LocalDensity(mode = 'training', n_neighbors) lof_values."
        ),
    )


def local_density_cases():
    yield local_density_case("p6-k10", 5, 6, 10)
    yield local_density_case("p3-k5", 8, 3, 5)
    yield local_density_case("p10-k20", 2, 10, 20)
    yield local_density_case("lattice-tied-distances", 0, 2, 5, lattice=True)


# ---------------------------------------------------------------- hdbscan


def hdbscan_data(name: str, seed: int = 20261212):
    rng = np.random.default_rng(seed)
    if name == "separated-blobs":
        return np.vstack(
            [rng.normal(c, 0.4, (40, 2)) for c in ([0, 0], [6, 0], [0, 6])]
        )
    if name == "varying-density":
        return np.vstack(
            [
                rng.normal([0, 0], 0.25, (60, 2)),
                rng.normal([5, 5], 1.6, (40, 2)),
                rng.uniform(-3, 9, (10, 2)),
            ]
        )
    if name == "pure-noise":
        return rng.uniform(-1, 1, (100, 3))
    if name == "continuum":
        t = rng.uniform(0, 1, 120)
        return np.c_[t, t**2] + rng.normal(0, 0.01, (120, 2))
    grid = np.round(rng.normal(0, 1.5, (70, 2)))
    return np.vstack([grid, np.repeat(grid[:4], 5, axis=0)])


class HdbscanPair:
    """Both fits on the same rows; the native cluster ids are renamed to the reference's."""

    def __init__(self, name, min_cluster_size, min_samples, selection, single):
        self.name = name
        self.settings = (min_cluster_size, min_samples, selection, single)
        self._cells = None

    def _fit(self):
        if self._cells is not None:
            return self._cells
        import hdbscan
        from n4m import roles

        X = hdbscan_data(self.name)
        size, samples, selection, single = self.settings
        reference = hdbscan.HDBSCAN(
            min_cluster_size=size,
            min_samples=samples - 1,
            cluster_selection_method=selection,
            allow_single_cluster=single,
            metric="euclidean",
            algorithm="generic",
        ).fit(X)
        native = roles.Hdbscan(
            min_cluster_size=size,
            min_samples=samples,
            selection_method=selection,
            allow_single_cluster=single,
        ).run(X)
        rows = X.shape[0]
        raw = reference.condensed_tree_.to_numpy()
        nodes = int(raw["parent"].max()) - rows + 1
        parent = np.full(nodes, -1.0)
        size_of = np.full(nodes, float(rows))
        birth = np.zeros(nodes)
        for row in raw[raw["child_size"] > 1]:
            parent[int(row["child"]) - rows] = int(row["parent"]) - rows
            size_of[int(row["child"]) - rows] = row["child_size"]
            birth[int(row["child"]) - rows] = row["lambda_val"]
        death = np.array(
            [raw["lambda_val"][raw["parent"] == rows + n].max() for n in range(nodes)]
        )
        clusters = int(reference.labels_.max()) + 1
        labels = np.asarray(native["labels"], dtype=float)
        persistence = np.asarray(native["persistence"], dtype=float).ravel()
        rename = {}
        for got, want in zip(labels, reference.labels_, strict=True):
            if got >= 0 and want >= 0:
                rename.setdefault(int(got), int(want))
        if (
            len(rename) == clusters == int(native["n_clusters"])
            and len(set(rename.values())) == clusters
        ):
            labels = np.array([-1 if g < 0 else rename[int(g)] for g in labels], float)
            ordered = np.empty(clusters)
            for got, want in rename.items():
                ordered[want] = persistence[got]
            persistence = ordered
        self._cells = (
            {
                "outputs": {
                    "labels": reference.labels_.astype(float),
                    "n_clusters": np.asarray([clusters], dtype=float),
                    "membership": reference.probabilities_,
                    "outlier_scores": reference.outlier_scores_,
                    "persistence": reference.cluster_persistence_,
                    "tree_parent": parent,
                    "tree_size": size_of,
                    "tree_lambda_birth": birth,
                    "tree_lambda_death": death,
                },
                "versions": {"hdbscan": py_version("hdbscan")},
            },
            {
                "labels": labels,
                "n_clusters": np.asarray([native["n_clusters"]], dtype=float).ravel(),
                "membership": np.asarray(native["membership"], dtype=float).ravel(),
                "outlier_scores": np.asarray(
                    native["outlier_scores"], dtype=float
                ).ravel(),
                "persistence": persistence,
                "tree_parent": np.asarray(native["tree_parent"], dtype=float),
                "tree_size": np.asarray(native["tree_size"], dtype=float),
                "tree_lambda_birth": np.asarray(
                    native["tree_lambda_birth"], dtype=float
                ).ravel(),
                "tree_lambda_death": np.asarray(
                    native["tree_lambda_death"], dtype=float
                ).ravel(),
            },
        )
        return self._cells


HDBSCAN_TIES = (
    "Equal mutual-reachability weights (pure noise, a continuum, duplicated rows) "
    "make the minimum spanning tree, hence the hierarchy, depend on the order in "
    "which the implementation resolves ties; hdbscan and the native method resolve "
    "them differently."
)


def hdbscan_case(scenario, name, size, samples, selection="eom", single=False, note=""):
    pair = HdbscanPair(name, size, samples, selection, single)
    keys = {
        key: key
        for key in (
            "labels",
            "n_clusters",
            "membership",
            "outlier_scores",
            "persistence",
            "tree_parent",
            "tree_size",
            "tree_lambda_birth",
            "tree_lambda_death",
        )
    }
    return Case(
        method="diagnostics.hdbscan",
        reference_id="python-hdbscan",
        role="secondary",
        implementation="hdbscan.HDBSCAN",
        scenario=scenario,
        reference=lambda: pair._fit()[0],
        native=lambda: pair._fit()[1],
        compare_keys=keys,
        parameters={
            "data": name,
            "min_cluster_size": size,
            "min_samples": samples,
            "selection_method": selection,
            "allow_single_cluster": single,
        },
        mapping=(
            "hdbscan.HDBSCAN(min_cluster_size, min_samples = native min_samples - 1, "
            "cluster_selection_method, allow_single_cluster, metric = 'euclidean', "
            "algorithm = 'generic'): the native min_samples counts the point itself "
            "in the core distance, the hdbscan parameter does not. The generic "
            "algorithm is the exact all-pairs minimum spanning tree; the default "
            "'best' (Boruvka KD-tree) gives a different partition from the native "
            "method on all three tie-free cells, and 'prims_kdtree' on two. "
            "Reference outputs: "
            "labels_, probabilities_, outlier_scores_, cluster_persistence_ and the "
            "cluster rows of condensed_tree_ (parent, size, birth and death "
            "lambda); native cluster ids are renamed to the reference ids through "
            "the one-to-one correspondence of the labels."
        ),
        domain_note=note,
    )


def hdbscan_cases():
    yield hdbscan_case("separated-blobs", "separated-blobs", 10, 10)
    yield hdbscan_case("varying-density", "varying-density", 8, 5)
    yield hdbscan_case("varying-density-leaf", "varying-density", 8, 5, "leaf")
    yield hdbscan_case("pure-noise", "pure-noise", 10, 10, note=HDBSCAN_TIES)
    yield hdbscan_case("continuum", "continuum", 10, 5, note=HDBSCAN_TIES)
    yield hdbscan_case("duplicated-rows", "duplicates", 5, 3, note=HDBSCAN_TIES)


# ----------------------------------------------------------- shap.LinearExplainer

SHAP_ID = "python-shap-linearexplainer"
SHAP = "shap.LinearExplainer"


def shap_data(outputs: int, seed: int = 7, background: int = 50, rows: int = 12):
    rng = np.random.default_rng(seed)
    p = 6
    return (
        rng.normal(size=(background, p)) + 1,
        rng.normal(size=(rows, p)) + 0.5,
        rng.normal(size=(p, outputs)),
        rng.normal(size=outputs),
    )


def linear_shap_case(scenario, outputs, source, perturbation, note="") -> Case:
    background, X, coef, intercept = shap_data(outputs)
    if source == "ridge":
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(11)
        model = Ridge(alpha=0.3).fit(
            background, rng.normal(size=(len(background), outputs))
        )
        coef, intercept = model.coef_.T, model.intercept_

    def reference():
        import shap

        # The interventional estimator is the default; the keyword that selects
        # it is deprecated, so only the other estimator is requested by name.
        options = (
            {}
            if perturbation == "interventional"
            else {"feature_perturbation": perturbation}
        )

        if source == "ridge":
            explainer = shap.LinearExplainer(model, background, **options)
        else:
            # shap takes the coefficients as (n_outputs, n_features), or (n_features,).
            weights = coef.T if outputs > 1 else coef.ravel()
            offset = intercept if outputs > 1 else float(intercept[0])
            explainer = shap.LinearExplainer((weights, offset), background, **options)
        values = np.asarray(explainer.shap_values(X), dtype=float)
        base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
        values = values.reshape(X.shape[0], X.shape[1], outputs)
        return {
            "outputs": {
                "attributions": values,
                "expected": np.tile(base, (X.shape[0], 1)),
                "predictions": values.sum(axis=1) + base,
            },
            "versions": {"shap": py_version("shap")},
        }

    def native():
        from n4m import explain

        result = explain.linear_shap(
            X, coef, reference=background.mean(axis=0), intercept=intercept
        )
        return {
            "attributions": np.asarray(result.attributions, dtype=float),
            "expected": np.asarray(result.expected, dtype=float),
            "predictions": np.asarray(result.predictions, dtype=float),
        }

    return Case(
        method="diagnostics.explain.linear_shap",
        reference_id=SHAP_ID,
        role="primary",
        implementation=SHAP,
        scenario=scenario,
        reference=reference,
        native=native,
        compare_keys={
            "attributions": "attributions",
            "expected": "expected",
            "predictions": "predictions",
        },
        parameters={
            "outputs": outputs,
            "source": source,
            "feature_perturbation": perturbation,
            "background_rows": int(background.shape[0]),
            "rows": int(X.shape[0]),
        },
        mapping=(
            "shap.LinearExplainer((coefficients, intercept), background, "
            "feature_perturbation = 'interventional'): the native reference is "
            "the column mean of the background rows and the native baseline is "
            "the expected value coef . mean + intercept for every row; the "
            "predictions are the additive reconstruction sum(shap_values) + "
            "expected_value. Several outputs: shap takes the coefficients "
            "transposed, (n_outputs, n_features)."
        ),
        domain_note=note,
    )


CORRELATED = (
    "feature_perturbation = 'correlation_dependent' conditions the background "
    "distribution on the explained features through its covariance; the native "
    "method is the interventional (independent features) linear SHAP."
)


def linear_shap_cases():
    yield linear_shap_case("single-output", 1, "coefficients", "interventional")
    yield linear_shap_case("three-outputs", 3, "coefficients", "interventional")
    yield linear_shap_case("sklearn-ridge-model", 3, "ridge", "interventional")
    yield linear_shap_case(
        "correlation-dependent", 1, "coefficients", "correlation_dependent", CORRELATED
    )


def cases():
    yield from pls_diagnostics_cases()
    yield from pls_monitoring_cases()
    yield from lme4_cases()
    yield from local_density_cases()
    yield from hdbscan_cases()
    yield from linear_shap_cases()
