# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Benjamini-Hochberg and Holm adjustments against stats::p.adjust (primary) and
statsmodels.multipletests (secondary)."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import Case, py_version, run_r

METHODS = {
    "diagnostics.bh_adjust": ("BhAdjust", "BH", "fdr_bh"),
    "diagnostics.holm_adjust": ("HolmAdjust", "holm", "holm"),
}


def p_values():
    rng = np.random.default_rng(12)
    ties = np.array([0.04, 0.01, 0.04, 0.5, 0.01, 0.2, 1.0, 0.2])
    mixed = np.concatenate([rng.uniform(0, 1e-3, 40), rng.uniform(0, 1, 160)])
    yield "ties-and-bounds-n8", ties
    yield "single", np.array([0.3])
    yield "uniform-n500", rng.uniform(0, 1, 500)
    yield "small-and-large-n200", mixed
    yield "tiny-p-values-n6", np.array([1e-300, 3e-17, 2e-9, 0.049, 0.5, 1.0])
    yield "with-zero-n5", np.array([0.0, 0.02, 0.02, 0.8, 0.4])


def native(role: str, p: np.ndarray) -> dict:
    from n4m import roles

    out = getattr(roles, role)().run(p.reshape(-1, 1))["adjusted"]
    return {"adjusted": np.asarray(out, dtype=float).reshape(-1)}


def cases():
    for method, (role, r_method, sm_method) in METHODS.items():
        for scenario, p in p_values():
            mapping = f"method='{r_method}'; no other parameter"
            yield Case(
                method,
                f"r-stats-p-adjust-method-{r_method.lower()}",
                "primary",
                f"R stats::p.adjust(method = '{r_method}')",
                scenario,
                lambda p=p, m=r_method: run_r("p_adjust.R", {"p": p}, {"method": m}),
                lambda p=p, r=role: native(r, p),
                {"adjusted": "adjusted"},
                {"method": r_method},
                mapping,
            )
            yield Case(
                method,
                f"python-statsmodels-multipletests-{sm_method.replace('_', '-')}",
                "secondary",
                f"statsmodels.stats.multitest.multipletests(method='{sm_method}')",
                scenario,
                lambda p=p, m=sm_method: _statsmodels(p, m),
                lambda p=p, r=role: native(r, p),
                {"adjusted": "adjusted"},
                {"method": sm_method},
                f"method='{sm_method}'; alpha irrelevant to adjusted p-values",
            )


def _statsmodels(p: np.ndarray, method: str) -> dict:
    version = py_version("statsmodels")
    from statsmodels.stats.multitest import multipletests

    adjusted = multipletests(p, alpha=0.05, method=method)[1]
    return {
        "outputs": {"adjusted": adjusted},
        "versions": {"statsmodels": version},
    }
