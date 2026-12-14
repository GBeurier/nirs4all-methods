# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

from pathlib import Path

import numpy as np
import pytest
from n4m.roles import method_class

from benchmarks.cross_binding.selector_references.recorded_r_selector import (
    ReferenceUnavailable,
    run,
)


@pytest.mark.parametrize(
    ("seed", "pop", "generations", "ratio"),
    [(271, 8, 4, 2), (955, 14, 5, 4), (70, 10, 4, 7), (1, 9, 4, 5)],
)
def test_ga_plsvarsel_live_reference(
    tmp_path: Path, seed: int, pop: int, generations: int, ratio: int
) -> None:
    rng = np.random.default_rng(5155)
    x = rng.normal(size=(44, 8))
    y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
    options = {"GA.threshold": ratio, "iters": generations, "popSize": pop}
    try:
        reference = run("ga_plsvarsel", "plsVarSel", x, y, options, seed, tmp_path)
    except ReferenceUnavailable as error:
        pytest.skip(str(error))
    cls = method_class("selection.ga")
    fitted = cls(
        procedure="elitist_binary",
        binary_population_size=pop,
        generations=generations,
        zero_to_one_ratio=ratio,
        retain_mutated_fitness=True,
    ).fit(x, y, draws=reference["draws"])
    result = fitted.fit_result_
    np.testing.assert_array_equal(
        result["population_by_generation"], reference["population"]
    )
    actual = result["fitness_by_generation"]
    expected = np.asarray(reference["fitness"])
    error = np.abs(actual - expected)
    print(
        f"GA {seed}/{pop}/{generations}/{ratio} {error.max():.17g} "
        f"{np.max(error / np.maximum(np.abs(expected), 1e-300)):.17g} "
        f"{reference['returned_support']} {reference['best_fitness_support']}"
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(
        fitted.selected_indices_, reference["best_fitness_support"]
    )
    if seed == 1:
        assert reference["returned_support"] == [0, 1, 4, 6]
        assert reference["best_fitness_support"] == [0, 1, 4]
