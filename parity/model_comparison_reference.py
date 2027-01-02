"""Independent comparison cases. SciPy 1.17.1 and scikit-posthocs 0.20.0."""

from __future__ import annotations

import numpy as np
from scipy import stats

# Demsar (JMLR 2006), Table 6, published ranks. Negate so that rank 1 is best.
DEMSAR = -np.array(
    [
        [4, 3, 2, 1],
        [1, 2, 3, 4],
        [4, 1, 2, 3],
        [4, 1, 3, 2],
        [4, 2, 3, 1],
        [1, 2.5, 4, 2.5],
        [3, 2, 4, 1],
        [2.5, 2.5, 4, 1],
        [4, 3, 2, 1],
        [2.5] * 4,
        [4, 2.5, 1, 2.5],
        [3, 2, 4, 1],
        [4, 1, 2, 3],
        [3, 1, 4, 2],
    ]
)


def cases():
    x = np.array(
        [[3, 5], [2, 1], [1, 4], [5, 1], [1, 6], [8, 2], [8, 1], [11, 3]], float
    )
    yield x, {}
    yield x, {"test": "corrected_t", "test_train_ratio": 0.25}
    yield x, {"test": "wilcoxon"}
    tied = x.copy()
    tied[:2] = [[2, 2], [2, 5]]
    for zero in ("wilcox", "pratt", "zsplit"):
        yield tied, {"test": "wilcoxon", "zero_method": zero}
        yield (
            np.tile(tied, (3, 1)),
            {"test": "wilcoxon", "zero_method": zero, "correction": True},
        )
    for method in ("exact", "mid_p", "corrected", "uncorrected"):
        yield (
            np.array([[0, 1]] * 3 + [[1, 0]] * 10 + [[0, 0], [1, 1]], float),
            {"test": "mcnemar", "mcnemar_method": method},
        )
    yield DEMSAR, {"test": "friedman", "posthoc": "nemenyi"}
    yield DEMSAR, {"test": "friedman", "posthoc": "holm"}
    yield DEMSAR, {"test": "friedman", "posthoc": "holm", "control": 0}


def reference(x: np.ndarray, params: dict) -> dict:
    name = params.get("test", "paired_t")
    n, k = x.shape
    if name == "friedman":
        chi, p = stats.friedmanchisquare(*x.T)
        f = (n - 1) * chi / (n * (k - 1) - chi)
        ranks = stats.rankdata(x, axis=1).mean(0)
        pairs = np.array(
            [
                (i, j)
                for i in range(k)
                for j in range(i + 1, k)
                if "control" not in params or params["control"] in (i, j)
            ]
        )
        if params["posthoc"] == "nemenyi":
            import scikit_posthocs as sp

            adj = sp.posthoc_nemenyi_friedman(x).to_numpy()[tuple(pairs.T)]
        else:
            from statsmodels.stats.multitest import multipletests

            z = np.abs(np.diff(ranks[pairs], axis=1)).ravel() / np.sqrt(
                k * (k + 1) / (6 * n)
            )
            adj = multipletests(2 * stats.norm.sf(z), method="holm")[1]
        return {
            "statistic": chi,
            "p_value": p,
            "average_ranks": ranks[None],
            "iman_davenport": f,
            "iman_davenport_p_value": stats.f.sf(f, k - 1, (k - 1) * (n - 1)),
            "pairs": pairs,
            "adjusted_p_values": adj[:, None],
        }
    a, b = x.T
    if name == "wilcoxon":
        t, p = stats.wilcoxon(a, b, **{k: v for k, v in params.items() if k != "test"})
    elif name == "paired_t":
        t, p = stats.ttest_rel(a, b)
    elif name == "corrected_t":
        t = stats.ttest_rel(a, b).statistic / np.sqrt(
            1 + n * params["test_train_ratio"]
        )
        p = 2 * stats.t.sf(abs(t), n - 1)
    else:
        lo, hi = sorted([int(sum(a > b)), int(sum(a < b))])
        method = params["mcnemar_method"]
        if method in ("exact", "mid_p"):
            t = lo
            p = stats.binomtest(lo, lo + hi).pvalue
            if method == "mid_p":
                # Fagerland et al. (2013), equations 5 and 6.
                p -= stats.binom.pmf(lo, lo + hi, 0.5) * (0.5 if lo == hi else 1)
        else:
            from statsmodels.stats.contingency_tables import mcnemar

            result = mcnemar(
                [[1, lo], [hi, 1]], exact=False, correction=method == "corrected"
            )
            t, p = result.statistic, result.pvalue
    return {"statistic": t, "p_value": p}
