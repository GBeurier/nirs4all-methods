"""Versioned reference calculations for direct diagnostic C ABI profiles."""

from itertools import product
from math import factorial, prod

import numpy as np


def cases(make_case):
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import pearsonr, spearmanr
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
            f"diagnostics.{method}",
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

    for p_values in (
        [0.04, 0.01, 0.03, 0.005, 0.0, 1.0, 0.01],
        [0.88, 0.012, 0.08, 0.7, 0.012, 0.999],
    ):
        p = np.array(p_values)
        order = np.argsort(p)
        ranks = np.arange(1, len(p) + 1)
        bh = np.minimum.accumulate((len(p) * p[order] / ranks)[::-1])[::-1]
        holm = np.maximum.accumulate((len(p) + 1 - ranks) * p[order])
        for method, expected, tolerance in (
            ("bh_adjust", bh, 1e-16),
            ("holm_adjust", holm, 1e-15),
        ):
            adjusted = np.minimum(expected[np.argsort(order)], 1).reshape(-1, 1)
            yield case(
                method,
                f"unsorted-{len(p)}",
                p[:, None],
                "NumPy sort and monotone cumulative adjustment",
                lambda adjusted=adjusted: adjusted,
                atol=tolerance,
            )

    for b in ([-1, 2**63 - 1, -1, 2**63 - 1], [2**63 - 1, 2**63 - 1, -1, -1]):
        a = [-(2**63), -(2**63), 9, 9]
        expected = adjusted_rand_score(
            [0, 0, 1, 1], np.unique(b, return_inverse=True)[1]
        )
        variant = "crossing" if b[0] != b[1] else "aligned"
        yield case(
            "adjusted_rand_index",
            variant,
            np.arange(4, dtype=float)[:, None],
            "sklearn.metrics.adjusted_rand_score after dense relabeling",
            lambda expected=expected: np.array([[expected]]),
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

    def correlation(x, y, oracle, options):
        rng = np.random.default_rng(options["seed"])
        observed = oracle(x, y).statistic
        cutoff = abs(observed) - np.sqrt(np.finfo(np.float64).eps)
        draws = options["permutations"]
        exceed = sum(
            abs(oracle(x, rng.permutation(y)).statistic) >= cutoff for _ in range(draws)
        )
        multiplicities = [np.unique(v, return_counts=True)[1] for v in (x, y)]
        bounds = [
            factorial(len(x)) // prod(map(factorial, counts))
            for counts in multiplicities
        ]
        return np.array(
            [
                [
                    observed,
                    *map(len, multiplicities),
                    np.log10(min(bounds)),
                    (1 + exceed) / (1 + draws),
                    exceed,
                    draws,
                ]
            ]
        )

    for name, oracle in (("pearson", pearsonr), ("spearman", spearmanr)):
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
                f"scipy.stats.{oracle.__name__} and NumPy PCG64 permutations",
                lambda x=x, y=y, oracle=oracle, params=params: correlation(
                    x, y, oracle, params
                ),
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


def binding(method, x, target, params):
    from n4m.metrics import diagnostics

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
    if method == "diagnostics.regression_scores":
        return np.array([diagnostics.regression_scores(x[:, 0], target)])
    raise ValueError(f"No diagnostic binding profile for {method}")
