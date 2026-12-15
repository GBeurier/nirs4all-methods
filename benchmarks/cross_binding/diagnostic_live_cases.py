"""Versioned reference calculations for direct diagnostic C ABI profiles."""

import json
import os
import subprocess
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from itertools import combinations, pairwise, product
from math import factorial, prod
from pathlib import Path

import numpy as np

RELATIVE_GAIN = "model_selection.relative_gain"
RANKING = "model_selection.ranking"
VARIANCE = "diagnostics.variance_components"
RELATIVE_GAIN_REFERENCE_PACKAGES = {"numpy": "1.26.4", "statsmodels": "0.14.6"}
RANKING_REFERENCE_PACKAGES = {"numpy": "1.26.4", "scipy": "1.11.4"}
RANKING_REFERENCE = "scipy.stats.rankdata + scipy.stats.friedmanchisquare"
RELATIVE_GAIN_REFERENCE = "statsmodels.stats.meta_analysis.combine_effects(method_re='dl') and NumPy paired gains"
SO_PLS = "models.multiblock.so_pls"
# Labels of the two SO-PLS reference functions below. The SDK observation driver runs the same functions, so its
# sealed reference rows carry these identities (stage_spectral_sdk_preview.OBSERVATION_REFERENCES).
SO_PLS_R_CALIBRATION = "R multiblock::sopls fitted values at the full calibration component slice"
SO_PLS_R_PREDICT = "multiblock::predict.sopls"
SO_PLS_R_PREDICT_OPERATOR = "multiblock.predict.sopls"
SO_PLS_HOLDOUT_CONTROL = (
    "Independent rank-one sequential block score projection through training-only orthogonalization"
)
MISSING_NIPALS = "models.specialized.missing_aware_nipals"

REFERENCE_SOURCES = {
    "diagnostics.pca_monitor": "parity/generators/domain_shift_v1.py",
    "diagnostics.permanova": "parity/generators/permanova_v1.py",
    "diagnostics.permdisp": "parity/generators/permanova_v1.py",
}


def diagnostic_reference_identity(method: str, symbol: str, versions: dict) -> dict:
    """Name the stock functions used by the measured diagnostic scope."""
    language = "Python"
    display_symbol = symbol
    if method == RANKING and symbol == RANKING_REFERENCE:
        name, scope = "SciPy", "Average ranks and the Friedman test on complete blocks"
        calls = (
            ("scipy", "scipy.stats.rankdata"),
            ("numpy", "numpy.mean"),
            ("scipy", "scipy.stats.friedmanchisquare"),
        )
    elif method == RELATIVE_GAIN and symbol == RELATIVE_GAIN_REFERENCE:
        name, scope = "Statsmodels", "Paired relative loss gains and DerSimonian–Laird pooling"
        calls = (
            ("numpy", "numpy.subtract"),
            ("numpy", "numpy.divide"),
            ("numpy", "numpy.mean"),
            ("numpy", "numpy.std"),
            ("statsmodels", "statsmodels.stats.meta_analysis.combine_effects(method_re='dl')"),
        )
    elif method == "models.heads.pls_cox" and symbol == "R survival::coxph Breslow on orthogonal PLS scores":
        language = "R"
        name, scope = "pls + survival", "Held-out linear risk from two PLS components and Breslow risk sets"
        calls = (
            ("survival", "survival::coxph"),
            ("pls", "pls::oscorespls.fit"),
            ("survival", "survival::coxph"),
        )
    elif method == "diagnostics.hdbscan":
        from benchmarks.cross_binding.hdbscan_reference_evidence import REFERENCE

        if symbol not in {REFERENCE, "scikit-learn stable minimum spanning tree and hdbscan condensed tree"}:
            return {}
        name, display_symbol = "scikit-learn + hdbscan", "Stable linkage and condensed tree"
        scope = "Stable Euclidean single linkage, cluster selection and outlier scores on the same tree"
        sklearn_module = "sklearn.cluster._hdbscan.hdbscan"
        hdbscan_module = "hdbscan._hdbscan_tree"
        calls = (
            ("scikit-learn", f"{sklearn_module}.mst_from_data_matrix"),
            ("numpy", "numpy.argsort(kind='stable')"),
            ("scikit-learn", f"{sklearn_module}.make_single_linkage"),
            ("scikit-learn", f"{sklearn_module}.tree_to_labels"),
            ("hdbscan", f"{hdbscan_module}.condense_tree"),
            ("hdbscan", f"{hdbscan_module}.compute_stability"),
            ("hdbscan", f"{hdbscan_module}.get_clusters"),
            ("hdbscan", f"{hdbscan_module}.outlier_scores"),
        )
    elif method in {"model_selection.fanova", "model_selection.mixed_effects"}:
        from benchmarks.cross_binding.diagnostics_live_evidence import ANALYSIS, FANOVA

        if method == FANOVA and symbol == ANALYSIS["fanova"][3]:
            name, display_symbol = "fanova", "fanova.fANOVA"
            scope = "Forest fit and variance integration on the declared complete factorial designs"
            calls = (
                ("ConfigSpace", "ConfigSpace.ConfigurationSpace"),
                ("fanova", "fanova.fanova.fANOVA"),
                ("pyrfr", "pyrfr.regression.fanova_forest.fit"),
                ("fanova", "fanova.fanova.fANOVA.quantify_importance"),
                ("pyrfr", "pyrfr.regression.fanova_forest.predict"),
            )
        elif method != FANOVA and symbol == ANALYSIS["mixed"][3]:
            language = "R"
            name, display_symbol = "lme4 + NumPy", "lme4::lmer (bobyqa)"
            scope = "Crossed and nested random-intercept likelihood and conditional GLS covariance"
            calls = (
                ("lme4", "lme4::lmer"),
                ("numpy", "numpy.linalg.solve"),
                ("numpy", "numpy.linalg.inv"),
            )
        else:
            return {}
    else:
        return {}
    packages = dict.fromkeys(package for package, _ in calls)
    if not all(isinstance(versions.get(package), str) and versions[package] for package in packages):
        return {}
    return {
        "name": name, "implementationName": name, "symbol": display_symbol,
        "version": ", ".join(f"{package} {versions[package]}" for package in packages),
        "composition": {
            "scope": scope,
            "components": [
                {"language": "R" if package == "lme4" else ("Python" if package == "numpy" else language), "package": package, "version": versions[package], "callable": call}
                for package, call in calls
            ],
        },
    }


def reference_source_digests(repo, methods):
    return {
        path: sha256((repo / path).read_bytes()).hexdigest()
        for method, path in REFERENCE_SOURCES.items()
        if method in methods
    }


def correlation_summary(x, y, observed, permutations):
    cutoff = abs(observed) - np.sqrt(np.finfo(np.float64).eps)
    exceed = np.count_nonzero(np.abs(permutations) >= cutoff)
    counts = [np.unique(v, return_counts=True)[1] for v in (x, y)]
    bounds = [factorial(len(x)) // prod(map(factorial, sizes)) for sizes in counts]
    draws = len(permutations)
    return np.array([[observed, *map(len, counts), np.log10(min(bounds)),
                      (1 + exceed) / (1 + draws), exceed, draws]])


def correlation_timing_reference(x, y, options):
    """Compute only the coefficients needed by the declared permutation test."""
    from scipy.stats import rankdata

    if options["method"] == "spearman":
        x, y = rankdata(x, method="average"), rankdata(y, method="average")

    def normalized(values):
        centered = values - values.mean()
        scale = np.max(np.abs(centered))
        return centered / (scale * np.linalg.norm(centered / scale, axis=0))

    a, b = normalized(x), normalized(y)
    rng = np.random.default_rng(options["seed"])
    permuted = rng.permuted(np.broadcast_to(b, (options["permutations"], b.size)), axis=1)
    # Permuting the standardized vector preserves its centering and length.
    observed = np.sum(a * b).clip(-1, 1)
    return correlation_summary(x, y, observed, permuted @ a)


def cases(make_case):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from scipy.stats import (
        chi2,
        f,
        norm,
        pearsonr,
        rankdata,
    )
    from sklearn.metrics import (
        adjusted_rand_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    def case(
        method,
        variant,
        x,
        symbol,
        reference,
        params=None,
        *,
        target=None,
        seed=413,
        rtol=0,
        atol=0,
        packages=("numpy",),
    ):
        return make_case(
            method if method.startswith("utilities.") else f"diagnostics.{method}",
            variant,
            x,
            symbol,
            packages,
            reference,
            params or {},
            target=target,
            seed=seed,
            rtol=rtol,
            atol=atol,
        )

    local_ranking = all(version(name) == pin for name, pin in RANKING_REFERENCE_PACKAGES.items())
    ranking = complete_block_ranking if local_ranking else external_ranking_reference
    for seed, blocks, candidates, tied in ((537, 11, 3, False), (549, 27, 5, True), (557, 43, 7, True)):
        rng = np.random.default_rng(seed)
        scores = rng.standard_t(5, (blocks, candidates)) + np.linspace(-1, 1, candidates)
        if tied:
            scores = np.rint(scores)

        yield make_case(
            RANKING, f"complete-{blocks}x{candidates}", scores,
            RANKING_REFERENCE, tuple(RANKING_REFERENCE_PACKAGES),
            lambda scores=scores: ranking(scores), {}, seed=seed, rtol=0, atol=1e-12,
            external_reference=not local_ranking,
        )

    for seed, groups, repeats, bands in ((811, 6, 4, 3), (821, 8, 7, 9), (829, 13, 3, 5)):
        rng = np.random.default_rng(seed)
        group_means = np.linspace(-4, 4, groups)[:, None] * np.geomspace(0.25, 4, bands)
        deviations = rng.normal(scale=0.1, size=(groups, repeats, bands))
        grouped = group_means[:, None, :] + deviations
        spectra = grouped.reshape(groups * repeats, bands)
        codes = np.repeat(np.arange(groups), repeats).tolist()

        def variance_reference(grouped=grouped, groups=groups, repeats=repeats):
            mean = grouped.mean(axis=1)
            df = groups * (repeats - 1)
            ssw = np.square(grouped - mean[:, None, :]).sum(axis=(0, 1))
            within = ssw / df
            between = (repeats * mean.var(axis=0, ddof=1) - within) / repeats
            icc = between / (between + within)
            low, high = (np.sqrt(ssw / chi2.ppf(probability, df)) for probability in (0.975, 0.025))
            return np.column_stack((between, within, icc, low, high))

        yield case(
            "variance_components", f"balanced-{groups}x{repeats}x{bands}", spectra,
            "NumPy one-way balanced REML + scipy.stats.chi2.ppf", variance_reference,
            {"groups": codes}, seed=seed, rtol=1e-11, atol=1e-12, packages=("numpy", "scipy"),
        )

    def adjusted_probabilities(p, method):
        order = np.argsort(p)
        ranks = np.arange(1, len(p) + 1)
        if method == "bh_adjust":
            expected = np.minimum.accumulate((len(p) * p[order] / ranks)[::-1])[::-1]
        else:
            expected = np.maximum.accumulate((len(p) + 1 - ranks) * p[order])
        return np.minimum(expected[np.argsort(order)], 1).reshape(-1, 1)

    for p_values in (
        [0.04, 0.01, 0.03, 0.005, 0.0, 1.0, 0.01],
        [0.88, 0.012, 0.08, 0.7, 0.012, 0.999],
    ):
        p = np.array(p_values)
        for method, tolerance in (("bh_adjust", 1e-16), ("holm_adjust", 1e-15)):
            yield case(
                method,
                f"unsorted-{len(p)}",
                p[:, None],
                "NumPy sort and monotone cumulative adjustment",
                lambda p=p, method=method: adjusted_probabilities(p, method),
                atol=tolerance,
            )

    for b in ([-1, 2**63 - 1, -1, 2**63 - 1], [2**63 - 1, 2**63 - 1, -1, -1]):
        a = [-(2**63), -(2**63), 9, 9]
        variant = "crossing" if b[0] != b[1] else "aligned"
        yield case(
            "adjusted_rand_index",
            variant,
            np.arange(4, dtype=float)[:, None],
            "sklearn.metrics.adjusted_rand_score after dense relabeling",
            lambda b=b: np.array(
                [[adjusted_rand_score([0, 0, 1, 1], np.unique(b, return_inverse=True)[1])]]
            ),
            {"labels_a": a, "labels_b": b},
            packages=("scikit-learn",),
        )

    def jaccard(a, b, na, nb):
        left = [set(np.flatnonzero(a == group)) for group in range(na)]
        right = [set(np.flatnonzero(b == group)) for group in range(nb)]
        scores = [
            len(x & y) / len(x | y) if x | y else -1 for x, y in product(left, right)
        ]
        counts = [len(x & y) for x, y in product(left, right)]
        return np.array(
            [scores + counts + list(map(len, left)) + list(map(len, right))]
        )

    for na, nb in ((2, 3), (3, 3)):
        a = np.array([0, 0, 1, 1, -1, -3])
        b = np.array([0, 1, 1, -1, 1, -2])
        yield case(
            "cluster_jaccard_matrix",
            f"clusters-{na}-{nb}",
            np.arange(len(a), dtype=float)[:, None],
            "Python set intersections and unions, with -1 for undefined scores",
            lambda a=a, b=b, na=na, nb=nb: jaccard(a, b, na, nb),
            {
                "labels_a": a.tolist(),
                "labels_b": b.tolist(),
                "clusters_a": na,
                "clusters_b": nb,
            },
        )

    def correlation(x, y, options):
        if options["method"] == "spearman":
            x, y = rankdata(x, method="average"), rankdata(y, method="average")
        rng = np.random.default_rng(options["seed"])
        draws = options["permutations"]
        # Permute each row independently, in the same PCG64 order as repeated
        # permutation calls. Batch the observed coefficient and all draws.
        batch = np.empty((1 + draws, y.size), dtype=y.dtype)
        batch[0] = y
        batch[1:] = rng.permuted(np.broadcast_to(y, batch[1:].shape), axis=1)
        correlations = pearsonr(x, batch, axis=1).statistic
        return correlation_summary(x, y, correlations[0], correlations[1:])

    for name in ("pearson", "spearman"):
        for permutations, y in (
            (31, np.array([3.0, 1.0, 4.0, 1.0, 5.0, 5.0])),
            (73, np.array([5.0, 4.0, 3.0, 3.0, 1.0, 2.0])),
        ):
            x = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
            params = {"method": name, "permutations": permutations, "seed": 193}
            yield case(
                "correlation_test",
                f"{name}-{permutations}",
                x[:, None],
                "scipy.stats.pearsonr on raw or average-ranked values; NumPy PCG64 permutations",
                lambda x=x, y=y, params=params: correlation(x, y, params),
                params,
                target=y,
                seed=193,
                packages=("numpy", "scipy"),
                atol=1e-14,
            )

    rng = np.random.default_rng(413)
    for count, width, scale in (
        (72, 5, 1e-12),
        (21, 21, 1.0),
        (11, 48, 1e12),
    ):
        x = (rng.standard_t(4, size=(count, width)) + 2.0) * scale
        codes = rng.permutation(np.arange(count) % 4)

        def summarize(x, codes):
            means = np.stack([x[codes == group].mean(axis=0) for group in range(4)])
            return np.column_stack((means, np.bincount(codes)))

        yield case(
            "group_means",
            f"{count}x{width}-scale-{scale}",
            x,
            "NumPy group means and bincount",
            lambda x=x, codes=codes: summarize(x, codes),
            {"codes": codes.tolist(), "n_groups": 4},
            rtol=2e-13,
            atol=8e-15 * scale,
        )

    for maximize, rectangular in product((False, True), repeat=2):
        missing = -np.inf if maximize else np.inf
        cost = np.array([[5, 1, missing], [0, 9, 2]])
        if not rectangular:
            cost = cost.T.copy()
        yield case(
            "linear_sum_assignment",
            f"{cost.shape[0]}x{cost.shape[1]}-maximize-{maximize}",
            cost,
            "scipy.optimize.linear_sum_assignment",
            lambda cost=cost, maximize=maximize: np.column_stack(
                linear_sum_assignment(cost, maximize=maximize)
            ),
            {"maximize": maximize},
            packages=("scipy",),
        )

    def energy(x, codes, n_groups, draws, seed):
        distances = cdist(x, x)
        groups = range(n_groups)
        counts = np.bincount(codes)
        rng = np.random.default_rng(seed)

        def evaluate(labels):
            m = np.array(
                [
                    [
                        distances[np.ix_(labels == left, labels == right)].mean()
                        for right in groups
                    ]
                    for left in groups
                ]
            )
            diagonal = m.diagonal()
            e = 2 * m - diagonal[:, None] - diagonal
            statistic = sum(
                counts[i] * counts[j] / (counts[i] + counts[j]) * e[i, j]
                for i, j in combinations(groups, 2)
            )
            return m, e, statistic

        m, e, observed = evaluate(codes)
        cutoff = observed - np.sqrt(np.finfo(float).eps) * abs(observed)
        exceeds = sum(
            evaluate(rng.permutation(codes))[2] >= cutoff for _ in range(draws)
        )
        arrangements = factorial(len(x)) // prod(map(factorial, counts))
        return np.r_[
            e.ravel(),
            m.ravel(),
            observed,
            np.log10(arrangements),
            (1 + exceeds) / (1 + draws),
            exceeds,
            draws,
        ][None, :]

    for seed, sizes, features, shift in (
        (342, [7, 11], 1, 0.3),
        (518, [8, 11, 6], 4, 1.0),
        (619, [6, 9], 7, 2.0),
    ):
        rng = np.random.default_rng(seed)
        codes = np.repeat(np.arange(len(sizes)), sizes)
        x = rng.normal(size=(len(codes), features)) + shift * codes[:, None]
        yield case(
            "energy_distance",
            f"{features}-features-seed-{seed}",
            x,
            "SciPy Euclidean distances, NumPy group V-statistics and seeded permutations",
            lambda x=x, codes=codes, sizes=sizes, seed=seed: energy(
                x, codes, len(sizes), 149, seed
            ),
            {
                "codes": codes.tolist(),
                "n_groups": len(sizes),
                "permutations": 149,
                "seed": seed,
            },
            atol=1e-11,
            packages=("numpy", "scipy"),
            seed=seed,
        )

    def pca_score(x, components, alpha, hotelling):
        centered = x - x.mean(axis=0)
        u, singular, vt = np.linalg.svd(centered, full_matrices=False)
        rows = len(x)
        if hotelling:
            scores = (rows - 1) * np.sum(u[:, :components] ** 2, axis=1)
            limit = components * (rows**2 - 1) / (rows * (rows - components))
            limit *= f.isf(alpha, components, rows - components)
        else:
            basis = vt[:components]
            scores = np.sum((centered - centered @ basis.T @ basis) ** 2, axis=1)
            eig = singular[components:] ** 2 / (rows - 1)
            t1, t2, t3 = (np.sum(eig**k) for k in (1, 2, 3))
            h = 1 - 2 * t1 * t3 / (3 * t2**2)
            correction = norm.isf(alpha) * np.sqrt(2 * t2) / t1 + (h - 1) * t2 / t1**2
            limit = t1 * np.exp(correction) if h == 0 else t1 * (1 + h * correction) ** (1 / h)
        return np.r_[scores, limit][None, :]

    for hotelling, configurations in (
        (True, [(715, 26, 7, 2, 0.05), (826, 13, 19, 3, 0.1), (937, 32, 4, 1, 0.01)]),
        (False, [(712, 35, 7, 2, 0.1), (824, 12, 16, 3, 0.12), (936, 32, 4, 1, 0.05)]),
    ):
        for seed, rows, columns, components, alpha in configurations:
            x = np.random.default_rng(seed).normal(size=(rows, columns)) * np.linspace(
                0.5, 3, columns
            )
            yield case(
                "utilities.hotelling_t2" if hotelling else "utilities.q_residuals",
                f"{rows}x{columns}-rank-{components}",
                x,
                "NumPy SVD and scipy.stats.f.isf"
                if hotelling
                else "NumPy SVD and Jackson–Mudholkar normal quantile",
                lambda x=x, components=components, alpha=alpha, hotelling=hotelling: (
                    pca_score(x, components, alpha, hotelling)
                ),
                {"n_components": components, "alpha": alpha},
                atol=1e-10 if hotelling else 1e-9,
                packages=("numpy", "scipy"),
                seed=seed,
            )

    def nirs(y, prediction):
        error = prediction - y
        dispersion = error.std(ddof=1)
        rmse = np.sqrt(mean_squared_error(y, prediction))
        q1, q3 = np.quantile(y, [0.25, 0.75])
        return np.array(
            [
                [
                    rmse,
                    mean_absolute_error(y, prediction),
                    error.mean(),
                    dispersion,
                    y.std(ddof=1) / dispersion if dispersion else -1,
                    (q3 - q1) / rmse if rmse else -1,
                    r2_score(y, prediction),
                    rmse / y.mean(),
                ]
            ]
        )

    for seed, rows, kind in (
        (614, 11, "biased"),
        (615, 38, "heteroscedastic"),
        (616, 23, "perfect"),
    ):
        rng = np.random.default_rng(seed)
        truth = rng.lognormal(mean=1.2, sigma=0.5, size=rows)
        if kind == "biased":
            prediction = truth + rng.normal(0.7, 0.9, rows)
        elif kind == "heteroscedastic":
            prediction = truth + truth * rng.normal(size=rows)
        else:
            prediction = truth.copy()
        yield case(
            "regression_metrics",
            kind,
            truth[:, None],
            "scikit-learn regression metrics and NumPy moments",
            lambda truth=truth, prediction=prediction: nirs(truth, prediction),
            target=prediction,
            atol=1e-12,
            packages=("numpy", "scikit-learn"),
            seed=seed,
        )

    def scores(y, forecast):
        return np.array(
            [
                [
                    np.sqrt(mean_squared_error(y, forecast)),
                    mean_absolute_error(y, forecast),
                    r2_score(y, forecast, force_finite=False),
                    0,
                ]
            ]
        )

    for count, scale in ((3, 1e-12), (64, 1.0), (257, 1e12)):
        y = scale * rng.normal(size=count)
        forecast = y + scale * rng.normal(scale=0.25, size=count)
        yield case(
            "regression_scores",
            f"n-{count}-scale-{scale}",
            y[:, None],
            "sklearn.metrics RMSE, MAE and unmodified R²",
            lambda y=y, forecast=forecast: scores(y, forecast),
            target=forecast,
            packages=("scikit-learn",),
            rtol=2e-13,
        )

    rng = np.random.default_rng(44)
    design = rng.standard_normal((28, 10))
    observed = design[:, 0] - 0.5 * design[:, 2] + 0.05 * rng.standard_normal(28)
    paired = np.column_stack((observed, 0.5 * observed + 0.1))

    for variant, indices in (
        ("all", None),
        ("noncontiguous", [0, 3, 4, 9, 10]),
    ):

        def moments(indices=indices):
            x = design if indices is None else design[indices]
            y = paired if indices is None else paired[indices]
            xc = x - x.mean(axis=0)
            yc = y - y.mean(axis=0)
            results = {
                "n_samples": len(x),
                "n_features": x.shape[1],
                "n_targets": y.shape[1],
                "x_sum": x.sum(axis=0),
                "y_sum": y.sum(axis=0),
                "xtx": x.T @ x,
                "xty": x.T @ y,
                "yty": y.T @ y,
                "x_mean": x.mean(axis=0),
                "y_mean": y.mean(axis=0),
                "cxx": xc.T @ xc,
                "cxy": xc.T @ yc,
                "cyy": yc.T @ yc,
            }
            return pack_moments(results)

        yield case(
            "utilities.moments",
            variant,
            design,
            "NumPy raw and centered cross-products",
            moments,
            {"row_indices": indices} if indices is not None else {},
            target=paired,
            seed=44,
            rtol=1e-12,
            atol=1e-12,
        )

    folds = np.arange(len(design)) % 4

    def ridge_scores(penalties):
        scores = []
        for penalty in penalties:
            squared = []
            for fold in np.unique(folds):
                held_out = folds == fold
                local_x, local_y = design[~held_out], observed[~held_out]
                coef = np.linalg.solve(
                    local_x.T @ local_x + penalty * np.eye(design.shape[1]),
                    local_x.T @ local_y,
                )
                squared.extend((observed[held_out] - design[held_out] @ coef) ** 2)
            scores.append(np.sqrt(np.mean(squared)))
        return np.array([scores])

    for score_only, penalties in (
        (False, [0.001, 0.01, 0.1, 1.0, 10.0]),
        (True, [0.1]),
    ):
        yield case(
            "utilities.sweep",
            "single-score-only" if score_only else "four-fold-grid",
            design,
            "NumPy fold-local ridge systems and pooled held-out squared errors",
            lambda penalties=penalties: ridge_scores(penalties),
            {
                "fold_ids": folds.tolist(),
                "ridge_lambdas": penalties,
                "score_only": score_only,
            },
            target=observed,
            seed=44,
            rtol=1e-8,
            atol=1e-10,
        )

    for seed, offsets, presence in (
        (71, [0, 2, 2, 7, 9], [1, 0, 1, 1]),
        (73, [0, 1, 3, 7, 7, 9], [1, 1, 1, 0, 1]),
    ):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(9, 3))
        time = np.array([0.0, 0.25, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0, 9.0])

        def ragged(x=x, offsets=offsets, presence=presence, time=time):
            output = np.zeros((len(presence), 4 * x.shape[1] + 3))
            for i, (start, end) in enumerate(pairwise(offsets)):
                if presence[i]:
                    rows = x[start:end]
                    output[i, :-3] = np.column_stack(
                        [rows.mean(0), rows.std(0), rows.min(0), rows.max(0)]
                    ).ravel()
                    output[i, -3:] = [end - start, time[end - 1] - time[start], 1]
            return np.r_[output.ravel(), presence][None, :]

        yield case(
            "utilities.ragged_summary",
            f"irregular-time-seed-{seed}",
            x,
            "NumPy per-series population moments and endpoint durations",
            ragged,
            {
                "offsets": offsets,
                "presence": presence,
                "time_coordinates": time.tolist(),
                "missing_policy": "zero_with_indicator",
            },
            seed=seed,
            rtol=1e-14,
            atol=1e-14,
        )

    def transfer(source, target, components):
        def subspace(x):
            _, singular, directions = np.linalg.svd(
                x - x.mean(axis=0), full_matrices=False
            )
            explained = np.sum(singular[:components] ** 2) / np.sum(singular**2)
            return directions[:components], explained

        src, evr_source = subspace(source)
        dst, evr_target = subspace(target)
        cosines = np.linalg.svd(src @ dst.T, compute_uv=False)
        distance = np.linalg.norm(np.arccos(np.clip(cosines, 0, 1)))
        return np.array([[distance, evr_source, evr_target, 1, 1, 1, 0]])

    for seed, rows, scales, components in (
        (42, 30, [4, 3, 2, 1], 2),
        (43, 41, [5, 4, 3, 2, 1], 2),
    ):
        source = np.random.default_rng(seed).normal(size=(rows, len(scales))) * scales
        target = np.ascontiguousarray(source[:, ::-1])
        yield make_case(
            "utilities.transfer_metrics",
            f"reverse-features-seed-{seed}",
            source,
            "NumPy SVD principal angles and isometric score identities",
            ("numpy",),
            lambda source=source, target=target, components=components: transfer(
                source, target, components
            ),
            {"n_components": components, "k_neighbors": 3, "seed": 3, "paired": True},
            target_domain=target,
            seed=seed,
            rtol=0,
            atol=1e-12,
        )

    from fractions import Fraction

    from parity.generators.domain_shift_v1 import monitor_values
    from parity.generators.permanova_v1 import (
        PERMUTATIONS,
        decompose,
        freedman_lane,
        log10_distinct,
        permanova_counts,
        permdisp_reference,
    )

    def pca_monitor(train, monitored, components, folds):
        result = monitor_values(
            train, monitored, components, folds, Fraction(1, 10)
        )
        fields = (
            "eigenvalues",
            "reference_t2",
            "reference_q",
            "monitored_t2",
            "monitored_q",
            "out",
        )
        values = [value for name in fields for value in result[name]]
        return np.r_[values, result["counts"], result["effective_k"]][None, :]

    for seed, rows, cols, components, folds in (
        (742, 30, 7, 3, 5),
        (949, 15, 20, 2, 4),
        (236, 36, 3, 3, 6),
    ):
        rng = np.random.default_rng(seed)
        train = rng.normal(size=(rows, cols)) * np.linspace(0.5, 2, cols)
        monitored = rng.normal(size=(10, cols)) + np.linspace(0.1, 1, cols)
        yield make_case(
            "diagnostics.pca_monitor",
            f"{rows}x{cols}-folds-{folds}",
            train,
            "NumPy SVD and Fraction exact centering",
            ("numpy",),
            lambda train=train, monitored=monitored, components=components, folds=folds: (
                pca_monitor(train, monitored, components, folds)
            ),
            {"max_components": components, "n_folds": folds, "alpha": 0.1},
            target_domain=monitored,
            seed=seed,
            rtol=0,
            atol=1e-10,
        )

    def permanova(x, codes, strata, scheme, seed):
        if scheme == "freedman_lane":
            expected = freedman_lane(x, codes, [strata], seed)
            distinct = log10_distinct(np.arange(len(x)), np.zeros(len(x)))
            exceed = expected["b"]
            fields = ("ss_total", "ss_reduced", "ss_term", "ss_residual")
            dimensions = [expected["rank_reduced"]]
        else:
            grouping = (
                strata if scheme == "stratified" else np.zeros(len(x), dtype=np.int64)
            )
            expected = decompose(x, codes, grouping)
            distinct = log10_distinct(codes, grouping)
            exceed = permanova_counts(x, codes, grouping, seed)
            fields = ("ss_total", "ss_strata", "ss_term", "ss_residual")
            dimensions = [len(set(codes)), len(set(grouping))]
        return np.r_[
            [expected[field] for field in fields],
            expected["pseudo_f"],
            expected["df_term"],
            expected["df_residual"],
            dimensions,
            distinct,
            (1 + exceed) / (1 + PERMUTATIONS),
            exceed,
            PERMUTATIONS,
        ][None, :]

    for seed, rows, cols, scheme in (
        (145, 18, 3, "unrestricted"),
        (246, 30, 7, "stratified"),
        (367, 24, 4, "freedman_lane"),
    ):
        rng = np.random.default_rng(seed)
        codes = np.arange(rows) % 3
        strata = np.repeat(np.arange(3), rows // 3)
        x = rng.normal(size=(rows, cols)) + 0.3 * codes[:, None]
        x += np.linspace(-1, 1, cols) * strata[:, None]
        yield case(
            "permanova",
            scheme,
            x,
            "NumPy least squares and PCG64 permutations",
            lambda x=x, codes=codes, strata=strata, scheme=scheme, seed=seed: permanova(
                x, codes, strata, scheme, seed
            ),
            {
                "scheme": scheme,
                "codes": codes.tolist(),
                "strata": strata.tolist() if scheme != "unrestricted" else [],
                "permutations": PERMUTATIONS,
                "seed": seed,
            },
            atol=1e-12,
            seed=seed,
        )

    def permdisp(x, groups, seed):
        result = permdisp_reference(x, groups, seed)
        exceed = result["b"]
        return np.r_[
            result["distances"],
            result["group_mean_distances"],
            result["f"],
            result["df1"],
            result["df2"],
            len(set(groups)),
            result["log10_distinct"],
            (1 + exceed) / (1 + PERMUTATIONS),
            exceed,
            PERMUTATIONS,
        ][None, :]

    for seed, sizes, cols in (
        (387, [6, 9], 3),
        (478, [5, 6, 8], 7),
        (586, [21, 13, 9], 4),
    ):
        groups = np.repeat(np.arange(len(sizes)), sizes)
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(len(groups), cols)) * (0.5 + groups[:, None] * 0.5)
        x += groups[:, None]
        yield case(
            "permdisp",
            f"{len(groups)}x{cols}-groups-{len(sizes)}",
            x,
            "NumPy centroid distances and residual permutation; SciPy one-way ANOVA",
            lambda x=x, groups=groups, seed=seed: permdisp(x, groups, seed),
            {"codes": groups.tolist(), "permutations": PERMUTATIONS, "seed": seed},
            atol=1e-12,
            packages=("numpy", "scipy"),
            seed=seed,
        )

    for categorical in (False, True):
        labels = [0, 0, 1, 1]
        y = np.array([0, 0, 1, 1] if categorical else [0, 1, 2, 3], dtype=float)
        expected = np.array([[6, 1 / 3, 1 / 3, 1 if categorical else 4 / 5]])
        yield case(
            "factor_association_exact",
            "categorical" if categorical else "continuous",
            np.arange(len(y), dtype=float)[:, None],
            "Closed-form enumeration of six balanced factor allocations",
            lambda expected=expected: expected,
            {"groups": labels, "categorical": categorical, "max_arrangements": 6},
            target=y,
            atol=1e-14,
        )

    from sklearn.neighbors import LocalOutlierFactor

    rng = np.random.default_rng(93)
    lof_train = rng.normal(size=(40, 4))
    lof_query = rng.normal(size=(7, 4)) * 3

    def lof(novelty):
        model = LocalOutlierFactor(n_neighbors=7, novelty=novelty).fit(lof_train)
        scores = (
            -model.score_samples(lof_query)
            if novelty
            else -model.negative_outlier_factor_
        )
        return np.r_[np.zeros(len(scores)), scores, 7][None, :]

    for novelty in (False, True):
        yield make_case(
            "diagnostics.local_density",
            "novelty" if novelty else "training",
            lof_query if novelty else lof_train,
            "sklearn.neighbors.LocalOutlierFactor",
            ("scikit-learn",),
            lambda novelty=novelty: lof(novelty),
            {
                "n_neighbors": 7,
                "mode": "novelty" if novelty else "training",
                "preset": "sklearn",
            },
            target_domain=lof_train if novelty else None,
            seed=93,
            rtol=1e-9,
            atol=1e-9,
        )
    identical = np.ones((5, 3))

    def zero_reachability():
        model = LocalOutlierFactor(n_neighbors=len(identical) - 1).fit(identical)
        distances, _ = model.kneighbors()
        if np.any(distances):
            raise ValueError("The zero-reachability fixture has nonzero neighbor distances")
        # The sklearn preset defines finite densities with its 1e-10 offset.
        return np.r_[np.zeros(len(identical)), -model.negative_outlier_factor_, model.n_neighbors_][None, :]

    yield case(
        "local_density",
        "identical-unavailable",
        identical,
        "sklearn.neighbors.LocalOutlierFactor with zero-reachability check",
        zero_reachability,
        {"preset": "sklearn"},
        packages=("scikit-learn",),
    )

    def noise_proxy(x):
        second = np.diff(x, n=2, axis=1)
        mad = np.median(
            np.abs(second - np.median(second, axis=1, keepdims=True)), axis=1
        )
        sigma = mad * 1.4826 / np.sqrt(6)
        ratio = np.mean(np.abs(x)) / np.median(sigma)
        return np.r_[sigma, np.median(sigma), ratio, 20 * np.log10(ratio)][None, :]

    def spectral_events(x):
        def event_counts(differences):
            centers = np.median(differences, axis=1, keepdims=True)
            deviation = np.abs(differences - centers)
            scales = 1.4826 * np.median(deviation, axis=1)
            fallback = np.std(differences, axis=1, ddof=1)
            scales = np.where(scales > 0, scales, fallback)
            return np.count_nonzero(deviation > 8 * scales[:, None], axis=1)

        first, second = np.diff(x, axis=1), np.diff(x, n=2, axis=1)
        jumps, spikes = event_counts(first), event_counts(second)
        return np.r_[
            jumps,
            spikes,
            jumps.sum(),
            spikes.sum(),
            jumps.sum() / first.size,
            spikes.sum() / second.size,
            np.full(len(x), 5),
        ][None, :]

    for seed, rows, cols in ((39, 10, 60), (45, 7, 41)):
        x = 2 + np.random.default_rng(seed).normal(0, 0.02, (rows, cols))
        yield case(
            "spectral_noise_proxy",
            f"{rows}x{cols}",
            x,
            "NumPy second differences and Gaussian MAD normalization",
            lambda x=x: noise_proxy(x),
            seed=seed,
            rtol=1e-13,
        )
    for seed, rows, cols in ((29, 4, 256), (49, 6, 145)):
        x = np.random.default_rng(seed).normal(0, 0.01, (rows, cols))
        x[0, cols // 3] += 8
        x[1, cols // 3 :] += 3
        yield case(
            "spectral_events_qc",
            f"{rows}x{cols}",
            x,
            "NumPy differences and independent robust event counting",
            lambda x=x: spectral_events(x),
            seed=seed,
            atol=2e-15,
        )

    rng = np.random.default_rng(12)
    pca_train = rng.normal(size=(20, 8))
    pca_query = rng.normal(size=(5, 8))

    def frozen_pca(query):
        offset = pca_train.mean(axis=0)
        _, singular, directions = np.linalg.svd(pca_train - offset, full_matrices=False)
        axes = directions[:3]
        eigenvalues = singular[:3] ** 2 / (len(pca_train) - 1)
        scores = (query - offset) @ axes.T
        q = np.sum((query - offset - scores @ axes) ** 2, axis=1)
        t2 = np.sum(scores**2 / eigenvalues, axis=1)
        return np.r_[eigenvalues, q, t2, 6][None, :]

    for variant, query in (
        ("heldout", pca_query),
        ("translated-and-scaled", 100 * pca_query + 7),
    ):
        yield make_case(
            "diagnostics.pca_reference_qc",
            variant,
            query,
            "NumPy training-only SVD and held-out projection and reconstruction",
            ("numpy",),
            lambda query=query: frozen_pca(query),
            {"n_components": 3},
            target_domain=pca_train,
            seed=12,
            rtol=1e-10,
            atol=0,
        )

    def population_events(x, mask, axis):
        output = []
        n, p = x.shape
        for order in (1, 2):
            derivative = np.diff(x, n=order, axis=1)
            if axis is not None:
                slope = np.diff(x, axis=1) / np.diff(axis)
                derivative = (
                    slope
                    if order == 1
                    else 2 * np.diff(slope, axis=1) / (axis[2:] - axis[:-2])
                )
            defined = np.ones((n, p - order), dtype=bool)
            for offset in range(order + 1):
                defined &= mask[:, offset : p - order + offset]
            center = np.zeros(p - order)
            scale = np.full(p - order, np.nan)
            for column in range(p - order):
                valid = derivative[defined[:, column], column]
                if len(valid) >= 5:
                    center[column] = np.median(valid)
                    scale[column] = 1.4826 * np.median(np.abs(valid - center[column]))
            evaluated = np.isfinite(scale)
            floor = np.median(scale[evaluated])
            events = (
                defined
                & evaluated
                & (
                    np.abs(derivative - center)
                    > 8 * np.maximum(np.nan_to_num(scale), floor)
                )
            )
            support = (defined & evaluated).sum(axis=1)
            row_counts = events.sum(axis=1)
            per_band = np.r_[0, events.sum(axis=0), np.zeros(order - 1)]
            band_support = np.r_[
                0, (defined & evaluated).sum(axis=0), np.zeros(order - 1)
            ]
            output.extend(
                (
                    support,
                    per_band,
                    band_support,
                    row_counts[support > 0],
                    row_counts[support > 0] / support[support > 0],
                    [row_counts.sum(), support.sum(), row_counts.sum() / support.sum()],
                )
            )
        return np.concatenate(output)[None, :]

    for physical in (False, True):
        rng = np.random.default_rng(1118)
        x = np.cumsum(rng.normal(size=(30, 60)), axis=1)
        x[[3, 9], [20, 41]] += 40
        x[17, 30:] += 25
        mask = rng.random(x.shape) > 0.05
        mask[:-4, 50] = False
        x[~mask] = 0.0
        axis = np.geomspace(2500, 900, x.shape[1]) if physical else None
        options = {"valid_mask": mask.ravel().astype(int).tolist()}
        if axis is not None:
            options.update({"axis_basis": "physical", "axis_values": axis.tolist()})
        yield case(
            "spectral_population_events_qc",
            "physical" if physical else "index",
            x,
            "NumPy adjacent derivatives and independent masked population MAD",
            lambda x=x, mask=mask, axis=axis: population_events(x, mask, axis),
            options,
            seed=1118,
            atol=1e-14,
        )

    def reference_qc(query, reference):
        coefficient = np.linalg.lstsq(
            np.column_stack((np.ones(len(reference)), reference)), query.T, rcond=None
        )[0]
        offset, gain = coefficient
        rms = np.sqrt(np.mean((query - reference) ** 2, axis=1))
        residual = query - offset[:, None] - gain[:, None] * reference
        residual_rms = np.sqrt(np.mean(residual**2, axis=1))
        angle = np.arccos(
            np.clip(
                query
                @ reference
                / (np.linalg.norm(query, axis=1) * np.linalg.norm(reference)),
                -1,
                1,
            )
        )
        return np.r_[
            rms,
            offset,
            gain,
            residual_rms,
            angle,
            np.quantile(rms, 0.95),
            np.quantile(np.abs(offset), 0.95),
        ][None, :]

    for seed, cols in ((261, 7), (279, 13)):
        rng = np.random.default_rng(seed)
        ref = rng.uniform(0.1, 3.7, cols)
        query = np.array([0.6, 1.2, 1.7, 2.4])[:, None] * ref
        query += rng.normal(loc=0.3, scale=0.4, size=(len(query), cols))
        yield make_case(
            "diagnostics.spectral_reference_qc",
            f"supplied-{cols}-bands",
            query,
            "NumPy least squares, quantiles and spectral angle",
            ("numpy",),
            lambda query=query, ref=ref: reference_qc(query, ref),
            {"reference_mode": "supplied"},
            target_domain=ref[None, :],
            seed=seed,
            rtol=0,
            atol=1e-14,
        )

    def shap(query, background, coefficients, intercept, groups):
        reference = background.mean(axis=0)
        phi = (query - reference)[:, :, None] * coefficients[None, :, :]
        if groups:
            phi = np.stack(
                [
                    phi[:, np.array(groups) == g].sum(axis=1)
                    for g in sorted(set(groups))
                ],
                axis=1,
            )
        expected = np.tile(reference @ coefficients + intercept, (len(query), 1))
        predicted = query @ coefficients + intercept
        return np.r_[phi.ravel(), expected.ravel(), predicted.ravel()][None, :]

    for seed, n_outputs, groups in ((3, 1, []), (8, 2, [0, 0, 1, 2, 2, 3])):
        rng = np.random.default_rng(seed)
        query = rng.normal(size=(4, 6))
        background = rng.laplace(size=(7, 6))
        coefficients = rng.normal(size=(query.shape[1], n_outputs))
        intercept = rng.normal(size=n_outputs)
        yield make_case(
            "diagnostics.explain.linear_shap",
            "grouped-two-output" if groups else "per-feature",
            query,
            "Independent affine contributions from background column means",
            ("numpy",),
            lambda query=query, background=background, coefficients=coefficients, intercept=intercept, groups=groups: (
                shap(query, background, coefficients, intercept, groups)
            ),
            {
                "intercept": intercept.tolist(),
                "feature_group": groups,
                "n_groups": len(set(groups)) if groups else query.shape[1],
            },
            target=coefficients,
            target_domain=background,
            seed=seed,
            rtol=0,
            atol=1e-12,
        )

    for pair in ((5.0, 8.0), (-7.0, 1.5)):
        y = np.array(pair)
        def singleton_press(y=y):
            # Each leave-one-out fit has one row and no estimable latent direction.
            difference = y[1] - y[0]
            return np.array([[2 * difference**2, abs(difference), 1]])
        yield case(
            "approximate_press",
            f"two-observations-{pair[0]}",
            np.array([[1.0], [3.0]]),
            "Analytic leave-one-out training means with a singleton fit",
            singleton_press,
            {"max_components": 1},
            target=y,
            atol=1e-12,
        )

    def one_se(fold_rmse):
        means = fold_rmse.mean(axis=1)
        best = means.argmin()
        se = fold_rmse[best].std(ddof=1) / np.sqrt(fold_rmse.shape[1])
        threshold = means[best] + se
        selected = np.flatnonzero(means <= threshold)[0]
        return np.r_[means, best + 1, selected + 1, se, threshold][None, :]

    for variant, scores in (
        (
            "earlier-within-one-se",
            [
                [0.56, 0.61, 0.60, 0.59],
                [0.42, 0.62, 0.51, 0.66],
                [0.55, 0.56, 0.65, 0.57],
                [0.52, 0.55, 0.68, 0.59],
            ],
        ),
        (
            "best-means-tied",
            [[0.69, 0.75, 0.91], [0.43, 0.57, 0.79], [0.43, 0.57, 0.79]],
        ),
    ):
        fold_rmse = np.array(scores)
        yield case(
            "model_selection",
            variant,
            fold_rmse,
            "NumPy fold means and sample standard error at the first optimum",
            lambda fold_rmse=fold_rmse: one_se(fold_rmse),
            atol=1e-14,
        )

    def pls_phase_one(x, y, centered):
        offset = x.mean(axis=0) if centered else np.zeros(x.shape[1])
        scaled = x - offset
        response = y - y.mean() if centered else y
        direction = scaled.T @ response
        direction /= np.linalg.norm(direction)
        scores = scaled @ direction
        loadings = scaled.T @ scores / (scores @ scores)
        return offset, direction, loadings, scores.var(ddof=1)

    def evaluate_pls(x, model):
        offset, direction, loadings, variance = model
        scaled = x - offset
        scores = scaled @ direction
        q = np.sum((scaled - scores[:, None] * loadings) ** 2, axis=1)
        return scores**2 / variance, q

    for seed, rows, features, centered in ((314, 18, 5, True), (332, 24, 4, False)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(rows, features)) * np.geomspace(0.5, 2, features) + 1
        y = 0.8 * x[:, 0] - 0.55 * x[:, 1] + rng.normal(0, 0.15, rows)
        monitored = rng.normal(size=(7, features)) * np.linspace(0.5, 3, 7)[:, None] + 1
        params = {
            "n_components": 1,
            "center_x": centered,
            "scale_x": False,
            "center_y": centered,
            "scale_y": False,
        }

        def pls_diagnostics(x=x, y=y, centered=centered):
            t2, q = evaluate_pls(x, pls_phase_one(x, y, centered))
            dmodx = np.sqrt(q * (len(x) - 2) / q.sum())
            return np.r_[t2, q, dmodx, 1, 1, x.shape[1], 0][None, :]

        def pls_monitoring(x=x, y=y, monitored=monitored, centered=centered):
            model = pls_phase_one(x, y, centered)
            t2_ref, q_ref = evaluate_pls(x, model)
            t2, q = evaluate_pls(monitored, model)
            t2_limit = np.quantile(t2_ref, 0.9)
            q_limit = np.quantile(q_ref, 0.9)
            t2_alarm = t2 > t2_limit
            q_alarm = q > q_limit
            return np.r_[
                t2,
                q,
                t2_ref,
                q_ref,
                t2_alarm,
                q_alarm,
                t2_alarm | q_alarm,
                t2_limit,
                q_limit,
                0.1,
            ][None, :]

        yield case(
            "pls_diagnostics",
            f"rank-one-seed-{seed}",
            x,
            "Independent rank-one PLS direction, projection and normalized residual geometry",
            pls_diagnostics,
            params,
            target=y,
            seed=seed,
            rtol=2e-12,
            atol=2e-12,
        )
        yield make_case(
            "diagnostics.pls_monitoring",
            f"rank-one-seed-{seed}",
            x,
            "Independent rank-one PLS geometry and empirical phase-one quantiles",
            ("numpy",),
            pls_monitoring,
            {**params, "alpha": 0.1},
            target=y,
            target_domain=monitored,
            seed=seed,
            rtol=2e-12,
            atol=2e-12,
        )

    for count, distribution in product((7, 37, 128), ("normal", "student")):
        rng = np.random.default_rng(763)
        baseline = np.exp(rng.uniform(-14, 14, size=count))
        draws = (
            rng.normal(size=count)
            if distribution == "normal"
            else rng.standard_t(3, size=count)
        )
        candidate = baseline * np.exp(0.45 * draws)
        variances = np.exp(rng.uniform(-8, -5, size=count))
        data = np.column_stack((baseline, candidate, variances))
        yield make_case(
            RELATIVE_GAIN,
            f"{distribution}-{count}-pairs",
            data,
            RELATIVE_GAIN_REFERENCE,
            tuple(RELATIVE_GAIN_REFERENCE_PACKAGES),
            lambda data=data: relative_gain_reference(data),
            {},
            seed=763,
            rtol=1e-12,
            atol=1e-14,
            external_reference=True,
        )

    for seed, widths in ((143, [4, 3]), (191, [3, 5, 2])):
        rng = np.random.default_rng(seed)
        latent = rng.normal(size=(49, 1))
        blocks = [
            rng.normal(size=(49, width)) + latent * rng.normal(size=width) + j
            for j, width in enumerate(widths)
        ]
        x = np.concatenate(blocks, axis=1)
        y = 0.7 * blocks[0][:, 0] - 0.5 * blocks[-1][:, -1] + rng.normal(0, 0.2, len(x))
        train, query = x[:38], x[38:]
        y_train = y[:38]
        params = {"blocks": widths, "n_components_per_block": [1] * len(widths)}
        yield make_case(
            SO_PLS,
            f"R-calibration-{len(widths)}-blocks",
            train,
            SO_PLS_R_CALIBRATION,
            (),
            lambda train=train, y_train=y_train, widths=widths: sopls_r_calibration(
                train, y_train, widths
            ),
            params,
            target=y_train,
            seed=seed,
            rtol=0,
            atol=1e-10,
            language="R",
        )
        yield make_case(
            SO_PLS,
            f"NumPy-holdout-{len(widths)}-blocks",
            train,
            SO_PLS_HOLDOUT_CONTROL,
            ("numpy",),
            lambda train=train, query=query, y_train=y_train, widths=widths: (
                sopls_holdout(train, y_train, query, widths)
            ),
            params,
            target=y_train,
            evaluation=query,
            seed=seed,
            rtol=0,
            atol=1e-10,
        )

    def missing_aware(train, target, query):
        def observed_means(values):
            observed = np.isfinite(values)
            counts = observed.sum(axis=0)
            sums = np.where(observed, values, 0).sum(axis=0)
            return np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)

        # Complete-response PLS1. Each row's latent score solves a scalar
        # least-squares problem using only the observed predictors.
        keep = np.isfinite(target).all(axis=1)
        x_mean = observed_means(train[keep])
        y_mean = target[keep].mean(axis=0)
        centered_x = np.where(np.isfinite(train), train - x_mean, 0)
        centered_y = target[keep] - y_mean
        direction = centered_x[keep].T @ centered_y
        scores = np.array([
            np.linalg.lstsq(direction[valid], row[valid], rcond=None)[0][0]
            for row, valid in zip(centered_x[keep], np.isfinite(train[keep]), strict=True)
        ])
        projected = scores @ centered_x[keep] @ direction
        coefficients = (
            direction * (scores @ centered_y) / projected if projected[0] else np.zeros_like(direction)
        )
        calibration = centered_x @ coefficients + y_mean
        heldout = (
            np.where(np.isfinite(query), query - x_mean, 0) @ coefficients + y_mean
        )
        return np.r_[
            calibration.ravel(), coefficients.ravel(), x_mean, y_mean, heldout.ravel()
        ][None, :]

    for seed, rows, columns, variant in (
        (613, 24, 5, "partially-missing"),
        (681, 13, 19, "wide-with-unobserved-column"),
        (705, 9, 7, "all-calibration-features-absent"),
        (749, 15, 4, "two-observed-calibration-targets"),
    ):
        rng = np.random.default_rng(seed)
        train = rng.normal(size=(rows, columns)) * np.linspace(0.5, 2, columns) + 2.0
        y = 0.8 * train[:, [0]] - 0.3 * train[:, [1]] + rng.normal(0, 0.1, (rows, 1))
        query = rng.laplace(size=(8, columns)) + 6
        train[rng.random(train.shape) < 0.24] = np.nan
        query[rng.random(query.shape) < 0.30] = np.nan
        query[0] = np.nan
        y[[2, 6]] = np.nan
        if variant == "wide-with-unobserved-column":
            train[:, -1] = np.nan
        if variant == "all-calibration-features-absent":
            train[:] = np.nan
        if variant == "two-observed-calibration-targets":
            y[2:] = np.nan  # minimum admissible calibration, absent targets tested separately
        yield make_case(
            MISSING_NIPALS,
            variant,
            train,
            "NumPy complete-response rank-one PLS with observed-entry score regression",
            ("numpy",),
            lambda train=train, y=y, query=query: missing_aware(train, y, query),
            {"n_components": 1},
            target=y,
            evaluation=query,
            seed=seed,
            rtol=2e-12,
            atol=2e-12,
            description="Dedicated training outputs and public estimator predictions on incomplete held-out rows. "
            "Native refusals checked for pre-fit prediction, absent targets, mismatched target rows, and wrong feature width.",
        )


def sopls_holdout(train, y, query, widths):
    residual = y - y.mean()
    predicted = np.full(len(query), y.mean())
    train_scores = []
    query_scores = []
    partitions = np.cumsum(widths)[:-1]
    for calibration, heldout in zip(
        np.split(train, partitions, axis=1),
        np.split(query, partitions, axis=1),
        strict=True,
    ):
        offset = calibration.mean(axis=0)
        x_block = calibration - offset
        q_block = heldout - offset
        if train_scores:
            train_basis = np.column_stack(train_scores)
            query_basis = np.column_stack(query_scores)
            projection = np.linalg.lstsq(train_basis, x_block, rcond=None)[0]
            x_block -= train_basis @ projection
            q_block -= query_basis @ projection
        direction = x_block.T @ residual
        direction /= np.linalg.norm(direction)
        score = x_block @ direction
        projected = q_block @ direction
        loading = score @ residual / (score @ score)
        residual -= score * loading
        predicted += projected * loading
        train_scores.append(score)
        query_scores.append(projected)
    return predicted[:, None]


def complete_block_ranking(scores: np.ndarray) -> np.ndarray:
    """Return average ranks and the Friedman statistic and p-value."""
    from scipy.stats import friedmanchisquare, rankdata

    test = friedmanchisquare(*scores.T)
    return np.r_[rankdata(scores, axis=1).mean(axis=0), test.statistic, test.pvalue][None, :]


_RANKING_REFERENCE_SCRIPT = """
from importlib.metadata import version
import json
import platform
import sys

import numpy as np
from benchmarks.cross_binding.diagnostic_live_cases import complete_block_ranking, RANKING_REFERENCE_PACKAGES

print(json.dumps({"Python": platform.python_version(), **{name: version(name) for name in RANKING_REFERENCE_PACKAGES}}))
np.savetxt(sys.stdout, complete_block_ranking(np.loadtxt(sys.stdin, delimiter=",", ndmin=2)), delimiter=",")
"""


def external_ranking_reference(scores: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """Use the locked SciPy environment when the host uses a different version."""
    interpreter = os.environ.get("N4M_SCIPY_FITPACK_PYTHON")
    if not interpreter:
        raise RuntimeError(
            "Set N4M_SCIPY_FITPACK_PYTHON to the NumPy 1.26.4 and SciPy 1.11.4 reference environment"
        )
    stream = StringIO()
    np.savetxt(stream, scores, delimiter=",")
    completed = subprocess.run(
        [interpreter, "-c", _RANKING_REFERENCE_SCRIPT],
        cwd=Path(__file__).resolve().parents[2],
        env={name: value for name, value in os.environ.items() if name != "PYTHONPATH"},
        input=stream.getvalue(),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    header, *values = completed.stdout.splitlines()
    versions = json.loads(header)
    if {name: versions[name] for name in RANKING_REFERENCE_PACKAGES} != RANKING_REFERENCE_PACKAGES:
        raise ValueError(f"Unexpected ranking reference environment: {versions}")
    return np.loadtxt(values, delimiter=",", ndmin=2), versions


def relative_gain_array(data: np.ndarray) -> np.ndarray:
    """Evaluate the stock Statsmodels reference on the supplied study rows."""
    from statsmodels.stats.meta_analysis import combine_effects

    baseline, candidate, variances = data.T
    gains = (baseline - candidate) / baseline
    result = combine_effects(gains, variances, method_re="dl")
    if result.tau2 <= 0:
        raise ValueError("This profile requires a positive between-study variance")
    return np.array([[len(gains), gains.mean(), gains.std(ddof=1), result.mean_effect_re,
                      result.sd_eff_w_re, result.tau2, result.q, result.i2]])


_RELATIVE_GAIN_SCRIPT = """
from importlib.metadata import version
import json
import platform
import sys
import numpy as np
from benchmarks.cross_binding.diagnostic_live_cases import relative_gain_array

values = relative_gain_array(np.loadtxt(sys.stdin, delimiter=",", ndmin=2))
print(json.dumps({
    "Python": platform.python_version(),
    "numpy": version("numpy"),
    "statsmodels": version("statsmodels"),
}))
np.savetxt(sys.stdout, values, delimiter=",")
"""


def relative_gain_reference(data):
    interpreter = (
        os.environ.get("N4M_STATSMODELS_PYTHON")
        or os.environ.get("N4M_SCIPY_FITPACK_PYTHON")
        or sys.executable
    )
    input_stream = StringIO()
    np.savetxt(input_stream, data, delimiter=",")
    completed = subprocess.run(
        [interpreter, "-c", _RELATIVE_GAIN_SCRIPT],
        cwd=Path(__file__).resolve().parents[2],
        input=input_stream.getvalue(),
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or f"exit status {completed.returncode}"
        raise RuntimeError(f"Statsmodels relative-gain reference failed under {interpreter}\n{detail}")
    header, *values = completed.stdout.splitlines()
    versions = json.loads(header)
    if {
        name: versions[name] for name in RELATIVE_GAIN_REFERENCE_PACKAGES
    } != RELATIVE_GAIN_REFERENCE_PACKAGES:
        raise ValueError(f"Unexpected relative-gain reference environment: {versions}")
    return np.loadtxt(values, delimiter=",", ndmin=2), versions


_R_SOPLS_FIT = r"""
suppressPackageStartupMessages(library(multiblock))
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(args[[1]], header = FALSE))
y <- as.matrix(read.csv(args[[2]], header = FALSE))
widths <- as.integer(strsplit(args[[3]], ",", fixed = TRUE)[[1]])
components <- as.integer(strsplit(args[[4]], ",", fixed = TRUE)[[1]])
names <- paste0("block", seq_along(widths))
limits <- c(0, cumsum(widths))
block_frame <- function(matrix, response) {
    frame <- data.frame(row.names = seq_len(nrow(matrix)))
    frame$Y <- I(response)
    for (i in seq_along(widths)) {
        frame[[names[[i]]]] <- I(matrix[, (limits[[i]] + 1):limits[[i + 1]], drop = FALSE])
    }
    frame
}
formula <- reformulate(names, response = "Y")
dataset <- block_frame(x, y)
started <- proc.time()[["elapsed"]]
fit <- sopls(formula, ncomp = components, data = dataset, validation = "none")
component_slice <- function(values) {
    slice <- which(dimnames(values)[[3]] == paste(components, collapse = ","))
    stopifnot(length(slice) == 1)
    matrix(values[, , slice], nrow = dim(values)[[1]], ncol = dim(values)[[2]])
}
emit <- function(values) {
    write.table(values, row.names = FALSE, col.names = FALSE, sep = ",")
}
cat(as.character(getRversion()), as.character(packageVersion("multiblock")), "\n")
"""

_R_SOPLS_PREDICT = r"""
query <- as.matrix(read.csv(args[[5]], header = FALSE))
response <- matrix(0, nrow(query), ncol(y))
heldout <- component_slice(predict(fit, newdata = block_frame(query, response), ncomp = components))
if (length(args) == 6L && identical(args[[6L]], "timing")) {
    cat(format(1000 * (proc.time()[["elapsed"]] - started), digits = 17), "\n")
}
changed <- component_slice(predict(fit, newdata = block_frame(query, response + 1000), ncomp = components))
stopifnot(identical(heldout, changed))
emit(heldout)
emit(component_slice(predict(fit, newdata = dataset, ncomp = components)))
emit(component_slice(fit$fitted))
"""


def _sopls_r_run(train, y, widths, components, query=None, *, measure=False):
    with tempfile.TemporaryDirectory() as work:
        x_path = Path(work) / "x.csv"
        y_path = Path(work) / "y.csv"
        np.savetxt(x_path, train, delimiter=",")
        np.savetxt(y_path, y, delimiter=",")
        tail = "emit(component_slice(fit$fitted))"
        extra = []
        if query is not None:
            query_path = Path(work) / "query.csv"
            np.savetxt(query_path, query, delimiter=",")
            tail, extra = _R_SOPLS_PREDICT, [str(query_path)]
            if measure:
                extra.append("timing")
        completed = subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                _R_SOPLS_FIT + tail,
                str(x_path),
                str(y_path),
                ",".join(map(str, widths)),
                ",".join(map(str, components)),
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    if completed.returncode:
        raise RuntimeError(f"R multiblock SO-PLS failed\n{completed.stderr.strip()}")
    header, *values = completed.stdout.splitlines()
    runtime, package = header.split()
    if (runtime, package) != ("4.3.3", "0.8.10"):
        raise ValueError(f"Unexpected R SO-PLS environment: {header}")
    timing = {"milliseconds": float(values.pop(0))} if measure else {}
    return np.loadtxt(values, delimiter=",", ndmin=2), {
        "R": runtime,
        "multiblock": package,
        **timing,
    }


def sopls_r_calibration(train, y, widths):
    return _sopls_r_run(train, y, widths, [1] * len(widths))


def sopls_r_predict(train, y, widths, query, components, *, measure=False):
    """Return held-out and same-fit calibration predictions from the stock S3 method."""
    values, versions = _sopls_r_run(train, y, widths, components, query, measure=measure)
    if values.shape != (len(query) + 2 * len(train), y.shape[1]):
        raise ValueError("R SO-PLS returned unexpected held-out or calibration dimensions")
    heldout, predict_train, fitted_train = np.split(values, [len(query), len(query) + len(train)])
    return heldout, predict_train, fitted_train, versions


def pack_moments(result):
    fields = (
        "n_samples",
        "n_features",
        "n_targets",
        "x_sum",
        "y_sum",
        "xtx",
        "xty",
        "yty",
        "x_mean",
        "y_mean",
        "cxx",
        "cxy",
        "cyy",
    )
    return np.concatenate([np.asarray(result[name]).ravel() for name in fields])[
        None, :
    ]


def binding(method, x, target, params, target_domain=None, evaluation=None):
    from n4m.metrics import diagnostics

    if method == RANKING:
        from n4m.ranking import rank

        result = rank(x)
        inference = result["inference"]
        return np.array([[
            *(candidate["average_rank"] for candidate in result["candidates"]),
            inference["friedman_statistic"], inference["friedman_p_value"],
        ]])
    if method == VARIANCE:
        groups = params["groups"]
        fit = diagnostics.variance_components(x, groups)
        intervals = diagnostics.variance_component_intervals(x, groups)
        return np.column_stack((fit.between, fit.within, fit.icc, intervals.within_sd))
    if method == MISSING_NIPALS:
        from n4m.roles import MissingAwareNIPALS
        from pls4all import Config, Context, missing_aware_nipals_fit

        estimator = MissingAwareNIPALS(**params).fit(x, target)
        with Context() as context, Config() as config:
            config.n_components = params["n_components"]
            with missing_aware_nipals_fit(context, config, x, target) as result:
                calibration = result.matrix("predictions").ravel().copy()
                coefficients = result.matrix("coefficients").ravel().copy()
                x_mean = result.matrix("x_mean").ravel().copy()
                y_mean = result.matrix("y_mean").ravel().copy()
        return np.r_[
            calibration,
            coefficients,
            x_mean,
            y_mean,
            estimator.predict(evaluation).ravel(),
        ][None, :]
    if method == RELATIVE_GAIN:
        from n4m.ranking import paired_relative_gain

        result = paired_relative_gain(x[:, 0], x[:, 1], variances=x[:, 2])
        keys = (
            "n",
            "mean_gain",
            "sample_sd",
            "pooled_gain",
            "standard_error",
            "tau_squared",
            "q",
            "i_squared",
        )
        return np.array([[result[key] for key in keys]])
    if method == SO_PLS:
        from n4m.roles import SOPLS

        model = SOPLS(n_components_per_block=params["n_components_per_block"])
        return np.asarray(
            model.fit(x, target, blocks=params["blocks"]).predict(evaluation)
        ).reshape(len(evaluation), -1)
    if method == "utilities.moments":
        from n4m.lowlevel.moments import moments

        return pack_moments(moments(x, target, **params))
    if method == "utilities.sweep":
        from n4m.model_selection.sweep import sweep_run

        result = sweep_run(
            x,
            target,
            cv=4,
            pls_components=[],
            heads=("ridge",),
            center_x=False,
            center_y=False,
            scale_x=False,
            scale_y=False,
            **params,
        )
        return result["candidate_scores"][:, 3][None, :]
    if method == "utilities.ragged_summary":
        from n4m.roles import RaggedSummary

        result = RaggedSummary(**params).run(x)
        return np.r_[result["features"].ravel(), result["presence"]][None, :]
    if method == "utilities.transfer_metrics":
        from n4m.roles import TransferMetrics

        result = TransferMetrics(**params).run(x, X_target=target_domain)
        fields = (
            "grassmann_distance",
            "evr_source",
            "evr_target",
            "cka_similarity",
            "rv_coefficient",
            "trustworthiness",
            "procrustes_disparity",
        )
        return np.array([[result[name] for name in fields]])
    if method == "diagnostics.explain.linear_shap":
        from n4m.explain import linear_shap

        result = linear_shap(
            x,
            target,
            reference=target_domain.mean(axis=0),
            intercept=params["intercept"],
            feature_group=params["feature_group"] or None,
        )
        return np.r_[
            result.attributions.ravel(),
            result.expected.ravel(),
            result.predictions.ravel(),
        ][None, :]
    if method == "diagnostics.factor_association_exact":
        return np.array(
            [
                diagnostics.factor_association_exact(
                    params["groups"],
                    target,
                    categorical=params["categorical"],
                    max_arrangements=params["max_arrangements"],
                )
            ]
        )
    if method in (
        "diagnostics.local_density",
        "diagnostics.pca_reference_qc",
        "diagnostics.spectral_events_qc",
        "diagnostics.spectral_noise_proxy",
        "diagnostics.spectral_population_events_qc",
        "diagnostics.spectral_reference_qc",
        "diagnostics.approximate_press",
        "diagnostics.model_selection",
        "diagnostics.pls_diagnostics",
        "diagnostics.pls_monitoring",
    ):
        from n4m.roles import method_class

        extra = {} if target_domain is None else {"X_target": target_domain}
        result = method_class(method)(**params).run(x, target, **extra)
        if method == "diagnostics.local_density":
            fields = ["lof_status"]
            if np.any(np.asarray(result["lof_status"]) == 0):
                fields.extend(("lof_values", "effective_neighbors"))
        elif method == "diagnostics.pca_reference_qc":
            fields = (
                "eigenvalues",
                "pca_q_values",
                "pca_t2_values",
                "exact_full_moments_status",
            )
        elif method == "diagnostics.spectral_events_qc":
            fields = (
                "jump_count_values",
                "spike_count_values",
                "global_jump_count",
                "global_spike_count",
                "global_jump_fraction",
                "global_spike_fraction",
                "declared_clip_count_status",
            )
        elif method == "diagnostics.spectral_population_events_qc":
            fields = tuple(
                field
                for kind in ("jump", "spike")
                for field in (
                    f"{kind}_eligible_counts",
                    f"{kind}_band_counts",
                    f"{kind}_band_evaluated",
                    f"{kind}_count_values",
                    f"{kind}_fraction_values",
                    f"global_{kind}_count",
                    f"global_{kind}_eligible",
                    f"global_{kind}_fraction",
                )
            )
        elif method == "diagnostics.spectral_reference_qc":
            fields = (
                "rms_values",
                "affine_offset_values",
                "affine_gain_values",
                "affine_residual_rms_values",
                "sam_values",
                "rms_p95",
                "affine_abs_offset_p95",
            )
        elif method == "diagnostics.approximate_press":
            fields = (
                "press_per_component",
                "rmse_per_component",
                "selected_n_components",
            )
        elif method == "diagnostics.model_selection":
            fields = (
                "mean_rmse_per_component",
                "best_n_components",
                "one_se_n_components",
                "one_se_standard_error",
                "one_se_threshold",
            )
        elif method == "diagnostics.pls_diagnostics":
            fields = (
                "t2",
                "q",
                "dmodx",
                "n_components",
                "n_latent_directions",
                "n_features",
                "dmodx_reference_degenerate",
            )
        elif method == "diagnostics.pls_monitoring":
            fields = (
                "t2",
                "q",
                "t2_reference",
                "q_reference",
                "t2_alarms",
                "q_alarms",
                "any_alarms",
                "t2_threshold",
                "q_threshold",
                "alpha",
            )
        else:
            fields = (
                "noise_sigma_values",
                "global_noise_sigma",
                "global_signal_noise_ratio",
                "global_signal_noise_db",
            )
        return np.concatenate([np.asarray(result[field]).ravel() for field in fields])[
            None, :
        ]
    if method == "diagnostics.adjusted_rand_index":
        return np.array(
            [[diagnostics.adjusted_rand_index(params["labels_a"], params["labels_b"])]]
        )
    if method == "diagnostics.bh_adjust":
        return diagnostics.bh_adjust(x[:, 0])[:, None]
    if method == "diagnostics.holm_adjust":
        return diagnostics.holm_adjust(x[:, 0])[:, None]
    if method == "diagnostics.cluster_jaccard_matrix":
        scores, counts, sizes_a, sizes_b = diagnostics.cluster_jaccard_matrix(
            params["labels_a"],
            params["labels_b"],
            params["clusters_a"],
            params["clusters_b"],
        )
        return np.concatenate(
            (
                np.where(np.isnan(scores), -1, scores).ravel(),
                counts.ravel(),
                sizes_a,
                sizes_b,
            )
        )[None, :]
    if method == "diagnostics.correlation_test":
        return np.array([diagnostics.correlation_test(x[:, 0], target, **params)])
    if method == "diagnostics.group_means":
        return np.column_stack(
            diagnostics.group_means(x, params["codes"], params["n_groups"])
        )
    if method == "diagnostics.linear_sum_assignment":
        padded = np.empty((x.shape[0], 2 * x.shape[1]))
        padded[:, ::2] = x
        return np.column_stack(
            diagnostics.linear_sum_assignment(
                padded[:, ::2], maximize=params["maximize"]
            )
        )
    if method == "diagnostics.pca_monitor":
        result = diagnostics.pca_monitor(x, target_domain, **params)
        return np.r_[
            result.eigenvalues,
            result.reference_t2,
            result.reference_q,
            result.monitored_t2,
            result.monitored_q,
            result.t2_limit,
            result.q_limit,
            result.reference_variance,
            result.monitored_variance,
            result.centroid_distance,
            result.above_counts,
            result.undetermined_counts,
            result.effective_components,
        ][None, :]
    if method == "diagnostics.permanova":
        kwargs = {"permutations": params["permutations"], "seed": params["seed"]}
        if params["scheme"] == "freedman_lane":
            kwargs["conditions"] = np.asarray(params["strata"])[:, None]
        elif params["scheme"] == "stratified":
            kwargs["strata"] = params["strata"]
        result = diagnostics.permanova(x, params["codes"], **kwargs)
        dimensions = (
            [result.reduced_rank]
            if result.reduced_rank is not None
            else [result.n_term_levels, result.n_strata]
        )
        return np.r_[
            np.ldexp(np.asarray(result[:4]), result.ss_exponent),
            result.pseudo_f,
            result.df_term,
            result.df_residual,
            dimensions,
            result.log10_permutation_bound,
            result.p_value,
            result.exceedances,
            result.permutations_executed,
        ][None, :]
    if method == "diagnostics.permdisp":
        result = diagnostics.permdisp(
            x, params["codes"], permutations=params["permutations"], seed=params["seed"]
        )
        return np.r_[
            np.ldexp(result.distances, result.distance_exponent),
            np.ldexp(result.group_mean_distances, result.distance_exponent),
            result.f,
            result.df_between,
            result.df_within,
            len(result.group_mean_distances),
            result.log10_permutation_bound,
            result.p_value,
            result.exceedances,
            result.permutations_executed,
        ][None, :]
    if method == "diagnostics.energy_distance":
        result = diagnostics.energy_distance(
            x,
            params["codes"],
            params["n_groups"],
            permutations=params["permutations"],
            seed=params["seed"],
        )
        return np.r_[
            result.energy.ravel(),
            result.mean_distances.ravel(),
            result.statistic,
            result.log10_permutation_bound,
            result.p_value,
            result.exceedances,
            result.permutations_executed,
        ][None, :]
    if method in ("utilities.hotelling_t2", "utilities.q_residuals"):
        from n4m.outlier_detection import hotelling_t2, q_residuals

        evaluate = hotelling_t2 if method == "utilities.hotelling_t2" else q_residuals
        scores, limit = evaluate(x, **params)
        return np.r_[scores, limit][None, :]
    if method == "diagnostics.regression_metrics":
        from n4m.metrics.scoring import nirs_metrics

        result = nirs_metrics(x[:, 0], target)
        result[4:6] = np.where(np.isposinf(result[4:6]), -1, result[4:6])
        return result[None, :]
    if method == "diagnostics.regression_scores":
        return np.array([diagnostics.regression_scores(x[:, 0], target)])
    raise ValueError(f"No diagnostic binding profile for {method}")
