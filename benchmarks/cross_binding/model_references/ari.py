# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare Hubert–Arabie ARI and the scikit-learn trivial-partition extension."""

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, py_version


def ari_case(scenario, a, b, compatibility, trivial=False):
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    options = {"trivial_partition": "perfect_match"} if compatibility else {}

    def reference():
        version = py_version("scikit-learn")
        from sklearn.metrics import adjusted_rand_score

        # Relabel only to remove integer magnitude from the package's domain.
        score = adjusted_rand_score(
            np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
        )
        return {"outputs": {"ari": score}, "versions": {"scikit-learn": version}}

    def native():
        from n4m import roles

        return roles.AdjustedRandIndex(**options).run(
            np.zeros((len(a), 1)), labels=a, groups=b
        )

    default_on_trivial = trivial and not compatibility
    return Case(
        "diagnostics.adjusted_rand_index",
        "python-sklearn-adjusted-rand-trivial-default-control"
        if default_on_trivial else "python-sklearn-metrics-adjusted-rand-score-after-dense-relab",
        "secondary" if default_on_trivial else "primary",
        "sklearn.metrics.adjusted_rand_score (native default on identical trivial partitions)"
        if default_on_trivial else "sklearn.metrics.adjusted_rand_score after dense relabeling",
        f"{scenario}-{'perfect-match' if compatibility else 'default'}",
        reference,
        native,
        {"ari": "ari"},
        options,
        "Independent dense relabeling of each partition; match the scikit-learn convention "
        "by setting trivial_partition='perfect_match' for pair-degenerate partitions.",
        domain_note=(
            "The default returns NaN for the undefined adjusted denominator."
            if trivial and not compatibility
            else ""
        ),
    )


def cases():
    cases = (
        ("crossing", [-1, -1, 2**63 - 1, 2**63 - 1], [4, -(2**63), 4, -(2**63)], False),
        ("perfect", [0, 0, 1, 2, 1], [2, 2, 5, 6, 5], False),
        ("different", [0, 0, 0], [1, 2, 3], False),
        ("single-cluster", [0, 0, 0, 0], [7, 7, 7, 7], True),
        ("singletons", [1, 2, 3, 4], [4, 3, 1, 2], True),
        ("one-row", [0], [7], True),
    )
    for scenario, a, b, trivial in cases:
        for compatibility in (False, True):
            yield ari_case(scenario, a, b, compatibility, trivial)
