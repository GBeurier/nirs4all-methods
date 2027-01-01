# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Alarm rates, sampler behaviour and refusals of the diagnostic methods."""

import numpy as np
import pytest

from n4m import N4MError
from n4m.model_selection.optimizer import Direction, Optimizer, Sampler, SearchSpace
from n4m.roles import HighLeverageFilter, Permdisp, PLSMonitoring


def best(sampler, objective, size, seed, unit=1.0, trials=60):
    space = SearchSpace()
    for i in range(size):
        space = space.add_float(f"x{i}", 0, 1)
    search = Optimizer(space, sampler=sampler, direction=Direction.MINIMIZE, seed=seed)
    values = []
    for _ in range(trials):
        trial = search.ask()
        values.append(objective(np.array([trial.get_float(f"x{i}") for i in range(size)])))
        search.tell(trial.id, unit * values[-1])
    return min(values)


def sphere(u):
    return float(((u - 0.37) ** 2).sum())


def branin(u):
    a, b = 15 * u[0] - 5, 15 * u[1]
    bowl = (b - 5.1 / (4 * np.pi**2) * a * a + 5 / np.pi * a - 6) ** 2
    return bowl + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 9.602113


@pytest.mark.parametrize(("objective", "size"), [(sphere, 2), (sphere, 5), (branin, 2)])
def test_tpe_is_better_than_random_search(objective, size):
    median = {
        sampler: np.median([best(sampler, objective, size, seed) for seed in range(15)])
        for sampler in (Sampler.RANDOM, Sampler.TPE)
    }
    assert median[Sampler.TPE] < 0.6 * median[Sampler.RANDOM]


def test_gp_trials_do_not_depend_on_the_unit_of_the_score():
    found = [best(Sampler.GP_EI, sphere, 2, 4, unit, 30) for unit in (1.0, 2.0**-30, 2.0**30)]
    assert found[1] == pytest.approx(found[0], rel=1e-9)
    assert found[2] == pytest.approx(found[0], rel=1e-9)


def test_log_integers_give_the_end_values_their_whole_interval():
    search = Optimizer(SearchSpace().add_int("k", 1, 8, log=True), sampler=Sampler.RANDOM, seed=0)
    drawn = []
    for _ in range(4000):
        trial = search.ask()
        drawn.append(trial.get_int("k"))
        search.tell(trial.id, 0.0)
    expected = np.diff(np.log(np.arange(0.5, 9.0))) / np.log(8.5 / 0.5)
    np.testing.assert_allclose(np.bincount(drawn)[1:] / 4000, expected, atol=0.03)


@pytest.mark.parametrize("limit_type", ["ddmoments", "ddrobust"])
def test_data_driven_limits_keep_their_level(limit_type):
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(3, 40))

    def draw(n):
        scores = rng.normal(size=(n, 3))
        x = scores @ weights + 0.5 * rng.normal(size=(n, 40))
        return x, scores @ [1, 0.5, 0.2] + 0.1 * rng.normal(size=n)

    rates = []
    for _ in range(5):
        (x, y), (new, _) = draw(2000), draw(2000)
        result = PLSMonitoring(n_components=3, limit_type=limit_type, alpha=0.05).run(x, y, X_target=new)
        joint = np.ravel(result["t2"]) / result["t2_threshold"] + np.ravel(result["q"]) / result["q_threshold"]
        np.testing.assert_array_equal(np.ravel(result["any_alarms"]) != 0, joint > 1)
        rates.append(np.mean(result["any_alarms"]))
    assert 0.04 < np.mean(rates) < 0.07


def test_permdisp_keeps_its_level_with_unequal_groups():
    rng = np.random.default_rng(0)
    groups = np.repeat([0, 1], [4, 20])
    data = [rng.normal(size=(24, 50)) for _ in range(150)]
    rates = [
        np.mean([Permdisp(n_permutations=199, **options).run(x, groups=groups)["p_value"] <= 0.05 for x in data])
        for options in ({}, {"preset": "vegan_2_7_3"})
    ]
    assert rates[0] < 0.15 < 0.35 < rates[1]


def test_leverage_of_wide_data_needs_a_number_of_components():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 200)) + 0.01 * rng.normal(size=(30, 200))
    x[0] *= 10
    with pytest.raises(N4MError, match="give n_components"):
        HighLeverageFilter().fit(x)
    assert not HighLeverageFilter(n_components=3).fit(x).get_mask(x)[0]
