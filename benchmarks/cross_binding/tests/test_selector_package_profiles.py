# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live package-to-native comparisons of explicit selector profiles."""

from __future__ import annotations

import json

import numpy as np
import pytest

from benchmarks.cross_binding.published_references.runtime import ATOL, RTOL
from benchmarks.cross_binding.selector_references.package_profiles import (
    PackageUnavailable,
    draws_from_run,
    run_auswahl,
    run_carsalgo,
)

METHODS = {
    "spa": {"top_k": 3, "cv": 4},
    "vip_spa": {"top_k": 2, "cv": 4},
    "cars": {"top_k": 3, "n_folds": 4, "n_cars_runs": 4, "n_sample_runs": 8},
    "random_frog": {
        "top_k": 3,
        "cv": 4,
        "n_iterations": 45,
        "initial_size": 5,
    },
    "irf": {
        "n_intervals_to_select": 2,
        "window_size": 3,
        "cv": 4,
        "n_iterations": 45,
        "initial_intervals": 5,
    },
    "vissa": {
        "top_k": 3,
        "n_folds": 4,
        "n_submodels": 28,
        "ratio": 0.2,
        "max_iter": 5,
    },
    "carsalgo": {"n_folds": 4, "max_iter": 7, "n_monte_carlo": 5},
}


def design(case: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5351 + case)
    n, p = [(37, 14), (44, 16), (53, 26), (61, 43)][case]
    x = rng.normal(size=(n, p)) + 0.35 * rng.normal(size=(n, 1))
    x *= np.linspace(0.7, 2.3, p)
    y = 2.5 * x[:, 2] - 1.7 * x[:, 7] + 1.3 * x[:, 9] + rng.normal(0, 0.55, n)
    return x, y.reshape(-1, 1)


def parameters(method: str, case: int) -> dict:
    options = {"n_components": case % 3 + 1, **METHODS[method]}
    if method in {"spa", "vip_spa"}:
        options.update(preset="auswahl_0_9", scale=case % 2 == 0)
    else:
        options["seed"] = 401 + case
        if method == "carsalgo":
            options["preset"] = "carsalgo_0_5"
        elif case % 2 == 0:
            options["preset"] = "auswahl_0_9"
        else:
            options.update(
                procedure={
                    "cars": "independent_fixed_size_chains",
                    "irf": "mse_chain",
                    "random_frog": "mse_chain",
                    "vissa": "frequency_top_k",
                }[method],
                pretreatment="center",
            )
            if method == "random_frog":
                options["coefficient_order"] = "position"
            if method == "irf":
                options["interval_output"] = "greedy_disjoint"
    return options


# The pinned package uses an unstable argsort. Its selected members of a
# cutoff tie can depend on the NumPy build and available CPU instruction set.
CUTOFF_TIE_CASES = {("random_frog", 2), ("vissa", 2), ("vissa", 3)}


def compare_case(method: str, case: int) -> dict:
    from n4m.roles import method_class

    x, y = design(case)
    options = parameters(method, case)
    if method == "carsalgo":
        reference = run_carsalgo(x, y, options)
        method_id = "selection.cars"
    else:
        reference = run_auswahl(method, x, y, options)
        method_id = f"selection.{method}"
    draws = draws_from_run(reference)
    cls = method_class(method_id)
    fit = cls(**options).fit(x, y, **({"draws": draws} if draws else {}))
    got = {"selected_indices": fit.selected_indices_, **fit.fit_result_}
    statistics = {}
    support_equal = True
    symmetric_difference = []
    for key, expected in reference.outputs.items():
        if key.startswith("draw_"):
            continue
        a, b = np.ravel(got[key]), np.ravel(expected)
        if a.shape != b.shape:
            raise AssertionError(f"{method} {case} {key} shape {a.shape} vs {b.shape}")
        if key == "selected_indices":
            support_equal = bool(np.array_equal(a, b))
            symmetric_difference = np.setxor1d(a, b).astype(int).tolist()
            if (method, case) not in CUTOFF_TIE_CASES:
                np.testing.assert_array_equal(a, b)
            else:
                frequencies = reference.outputs["frequencies"].ravel()
                cutoff = np.sort(frequencies)[-len(a)]
                assert np.count_nonzero(frequencies == cutoff) > 1
                assert all(frequencies[j] == cutoff for j in symmetric_difference)
                assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
                assert set(np.flatnonzero(frequencies > cutoff)) <= set(a) & set(b)
            if not support_equal:
                continue
        else:
            np.testing.assert_allclose(a, b, atol=ATOL, rtol=RTOL)
        absolute = np.abs(a - b)
        relative = np.divide(
            absolute, np.abs(b), out=np.zeros_like(absolute), where=b != 0
        )
        statistics[key] = [float(absolute.max()), float(relative.max())]

    derived_statistics = {}
    derived = reference.notes.get("derived", {}) if method != "carsalgo" else {}
    for key, value in derived.items():
        a, b = np.ravel(got[key]), np.ravel(value)
        np.testing.assert_allclose(a, b, atol=ATOL, rtol=RTOL)
        absolute = np.abs(a - b)
        relative = np.divide(
            absolute, np.abs(b), out=np.zeros_like(absolute), where=b != 0
        )
        derived_statistics[key] = [float(absolute.max()), float(relative.max())]

    restored = cls.from_n4me(fit.to_n4me())
    np.testing.assert_array_equal(restored.selected_indices_, fit.selected_indices_)
    np.testing.assert_array_equal(fit.transform(x), x[:, fit.selected_indices_])
    if draws:
        first = cls(**options).fit(x, y)
        again = cls(**options).fit(x, y)
        assert first.to_n4me() == again.to_n4me()
    return {
        "method": method,
        "case": case,
        "shape": x.shape,
        "params": options,
        "draw_calls": len(draws),
        "native_selected": fit.selected_indices_.tolist(),
        "reference_selected": reference.outputs["selected_indices"]
        .ravel()
        .astype(int)
        .tolist(),
        "support_status": "exact" if support_equal else "known-divergence",
        "support_symmetric_difference": symmetric_difference,
        "max_abs_rel_by_field": statistics,
        "derived_max_abs_rel_by_field": derived_statistics,
        "versions": reference.versions,
    }


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", range(4))
def test_package_selector_profile(method, case):
    try:
        evidence = compare_case(method, case)
    except (PackageUnavailable, ModuleNotFoundError, FileNotFoundError) as exc:
        pytest.skip(str(exc))
    print(json.dumps(evidence))
