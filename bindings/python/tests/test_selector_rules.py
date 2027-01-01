# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Selections do not depend on units, on constant columns or on the last columns left."""

import numpy as np
import pytest

from n4m import N4MError, roles

INFORMATIVE = [5, 12, 20]


def data(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((60, 30))
    return x, x[:, INFORMATIVE] @ [3, 2, -2.5] + 0.3 * rng.standard_normal(60)


def selected(role, x, y):
    return sorted(int(j) for j in role.fit(x, y).selected_indices_)


AUTOSCALED = {
    "IPW": {},
    "CARS": {"pretreatment": "autoscaling"},
    "IRF": {
        "pretreatment": "autoscaling",
        "window_size": 1,
        "initial_intervals": 5,
        "n_iterations": 100,
    },
    "IRIV": {"pretreatment": "autoscaling"},
    "SCARS": {"pretreatment": "autoscaling"},
}


@pytest.mark.parametrize("name", AUTOSCALED)
def test_autoscaled_selection_ignores_the_unit_of_a_column(name):
    for seed in range(4):
        x, y = data(seed)
        other = x * np.where(np.arange(30) == 12, 2.0**-7, 1.0)
        role = getattr(roles, name)(**AUTOSCALED[name])
        assert selected(role, x, y) == selected(role, other, y)


def test_package_rule_of_ipw_weighs_a_column_by_its_spread():
    x, y = data()
    x[:, 12] *= 0.1
    assert 12 in selected(roles.IPW(), x, y)
    assert 12 not in selected(roles.IPW(preset="plsvarsel"), x, y)


@pytest.mark.parametrize(
    "role",
    [
        roles.SCARS(),
        roles.CARS(pretreatment="autoscaling"),
        roles.Stability(pretreatment="autoscaling", top_k=3),
        roles.RandomFrog(pretreatment="autoscaling", top_k=3),
    ],
    ids=lambda role: type(role).__name__,
)
@pytest.mark.parametrize("constant", [0.0, 2.0, 0.1, 1e6 / 3])
def test_a_constant_column_is_never_selected(role, constant):
    x, y = data()
    x[:, 3] = constant
    assert selected(role, x, y) == INFORMATIVE


@pytest.mark.parametrize("constant", [0.0, 2.0, 0.1, 1e6 / 3])
def test_ipw_refuses_every_constant_column(constant):
    x, y = data()
    x[:, 3] = constant
    with pytest.raises(N4MError, match="every column of X to vary"):
        roles.IPW().fit(x, y)


def test_iriv_ends_its_rounds_when_few_variables_are_left():
    for seed in range(10):
        assert set(INFORMATIVE) <= set(selected(roles.IRIV(n_components=2), *data(seed)))


@pytest.mark.parametrize("name", ["EMCUVE", "PSO", "SPA", "UVE", "GA"])
def test_a_constant_response_selects_nothing(name):
    x, _ = data()
    with pytest.raises(N4MError, match="response with nonzero variance"):
        getattr(roles, name)().fit(x, np.full(60, 2.0))
