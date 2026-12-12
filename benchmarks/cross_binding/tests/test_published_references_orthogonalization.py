"""The native OSC against pyopls (O-PLS) and the native EPO against rchemo::eposvd and pycaltransfer."""

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import orthogonalization as ortho
from benchmarks.cross_binding.published_references import runtime
from benchmarks.cross_binding.published_references.scenarios import scenario_data

pytest.importorskip("n4m")


@pytest.mark.parametrize(
    "scenario", ["pls-normal-wide-v1", "pls-reflectance-wide-v1", "pcr-heavy-square-v1"]
)
@pytest.mark.parametrize("n_components", [1, 2])
def test_osc_matches_pyopls(scenario, n_components):
    pytest.importorskip("pyopls")
    from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS

    if scenario not in {item.id for item in ANCHOR_SCENARIOS}:
        pytest.skip(f"{scenario} is not an anchor scenario")
    fit, evaluate = scenario_data(scenario)
    y = fit[:, :3].sum(axis=1) + np.random.default_rng(1).normal(0, 0.1, len(fit))
    native = ortho.native_osc(fit, y, evaluate, n_components=n_components)
    assert runtime.compare(
        native, ortho.osc_pyopls(fit, y, evaluate, n_components=n_components)
    ).within_budget


def test_osc_without_scaling_does_not_centre_while_pyopls_does():
    pytest.importorskip("pyopls")
    from pyopls import OPLS

    fit, evaluate = scenario_data("pls-reflectance-wide-v1")
    y = fit[:, :3].sum(axis=1) + np.random.default_rng(1).normal(0, 0.1, len(fit))
    native = ortho.native_osc(fit, y, evaluate, n_components=1, scale=False)
    model = OPLS(n_components=1, scale=False).fit(fit, y)
    assert (
        runtime.compare(native, model.transform(evaluate) + model.x_mean_).max_abs
        > 1e-3
    )


def _differences(seed, samples=12, conditions=4, features=30):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(samples), conditions)
    nuisance = np.sin(np.linspace(0, 3, features))
    x = rng.normal(size=(samples * conditions, features)) + 3 * np.outer(
        rng.uniform(-1, 1, len(groups)), nuisance
    )
    return x, groups, rng.normal(size=(6, features)) + 1.0


@pytest.mark.skipif(
    not runtime.r_package_available("rchemo", "jsonlite"),
    reason="R package rchemo is absent",
)
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("n_components", [1, 2, 3])
def test_epo_matches_rchemo_eposvd(scale, n_components):
    x, groups, evaluate = _differences(9)
    native = ortho.native_epo(
        x, groups, evaluate, n_components=n_components, scale=scale
    )
    reference, _ = ortho.epo_rchemo(
        x, groups, evaluate, n_components=n_components, scale=scale
    )
    assert runtime.compare(native, reference).within_budget


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("n_components", [1, 2])
def test_epo_matches_pycaltransfer(scale, n_components):
    pytest.importorskip("pycaltransfer")
    x, groups, evaluate = _differences(10)
    native = ortho.native_epo(
        x, groups, evaluate, n_components=n_components, scale=scale
    )
    assert runtime.compare(
        native,
        ortho.epo_pycaltransfer(
            x, groups, evaluate, n_components=n_components, scale=scale
        ),
    ).within_budget
