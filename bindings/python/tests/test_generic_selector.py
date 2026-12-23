"""Portable generic n4m selector dispatch through the native selector roles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import numpy as np
import pytest
from n4m.feature_selection import SELECTOR_METHODS, Selector
from n4m.feature_selection._legacy_generated import LEGACY_SELECTORS

CASES = {
    "spa_select": {"m_max": 5},
    "wvc_select": {"top_k": 5, "normalize": False},
    "stability_select": {"top_k": 5, "n_runs": 50, "seed": 7},
    "interval_select": {"interval_width": 3, "step": 1},
    "cars_select": {"n_folds": 3, "n_runs": 5, "seed": 7},
    "uve_select": {"noise_features": 12, "noise_seed": 7},
    "random_frog_select": {
        "n_iterations": 50,
        "initial_size": 4,
        "top_k": 5,
        "seed": 7,
    },
    "scars_select": {"n_folds": 3, "n_loops": 5, "n_monte_carlo": 10, "seed": 7},
    "ga_select": {
        "population_size": 8,
        "max_variables": 10,
        "backward_frequency": 10,
        "n_runs": 2,
        "max_components": 3,
        "n_evaluations": 20,
        "seed": 7,
    },
    "pso_select": {"n_swarm": 8, "n_iterations": 5, "seed": 7},
    "vissa_select": {"n_folds": 3, "n_submodels": 50, "ratio": 0.2, "seed": 7},
    "shaving_select": {"method": 1, "prop": 0.3, "min_left": 3.0, "n_segments": 4, "seed": 7},
    "bve_select": {"ratio": 0.75, "seed": 7},
    "t2_select": {"alpha_thresholds": [0.1, 0.3, 0.5], "ratio": 0.75, "seed": 7},
    "wvc_threshold_select": {"normalize": True, "threshold": 0.3},
    "emcuve_select": {
        "noise_features": 12,
        "noise_seed": 7,
        "n_ensembles": 3,
        "vote_threshold": 0.5,
    },
    "randomization_select": {
        "n_permutations": 100,
        "randomization_seed": 7,
        "alpha": 0.5,
    },
    "bipls_select": {"n_intervals": 4, "min_intervals": 1},
    "sipls_select": {"interval_width": 3, "combination_size": 2},
    "rep_select": {"n_repeats": 2, "seed": 7},
    "ipw_select": {"n_iterations": 3, "seed": 7},
    "st_select": {"shrink": [0.1, 0.5], "n_segments": 4, "seed": 7},
    "iriv_select": {"n_folds": 7, "seed": 7},
    "irf_select": {
        "n_iterations": 8,
        "window_size": 3,
        "initial_intervals": 3,
        "seed": 7,
    },
    "vip_spa_select": {"vip_threshold": 1.0},
}


@pytest.fixture(scope="module")
def samples() -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    return X, y


@pytest.mark.parametrize("method", sorted(CASES))
def test_generic_selector_native_fit_and_replay(
    method: str, samples: tuple[np.ndarray, np.ndarray]
) -> None:
    assert set(SELECTOR_METHODS) == set(CASES)
    X, y = samples
    selector = Selector(method, n_components=2, method_params=CASES[method]).fit(
        X[:28], y[:28]
    )
    indices = selector.selected_indices_
    assert indices.dtype == np.int64 and indices.ndim == 1
    assert indices.size > 0 and len(set(indices.tolist())) == indices.size
    assert np.all((0 <= indices) & (indices < X.shape[1]))
    np.testing.assert_allclose(
        selector.transform(X[28:]), X[28:, np.sort(indices)], rtol=0, atol=0
    )
    repeat = Selector(method, n_components=2, method_params=CASES[method]).fit(
        X[:28], y[:28]
    )
    np.testing.assert_array_equal(repeat.selected_indices_, indices)



def test_catalog_wvc_threshold_uses_the_manifest_role(samples):
    from n4m import roles

    x, y = samples
    params = {"n_components": 1, "threshold": 0.3, "normalize": False}
    expected = roles.method_class("selection.wvc_threshold")(**params).fit(x, y)
    selector = Selector("selection.wvc_threshold", method_params=params).fit(x, y)
    np.testing.assert_array_equal(selector.selected_indices_, expected.selected_indices_)
    np.testing.assert_array_equal(selector.transform(x), expected.transform(x))


SEEDED = {
    name: next(key for key in arguments if key.endswith("seed"))
    for name, (_, arguments, *_) in LEGACY_SELECTORS.items()
    if any(key.endswith("seed") for key in arguments)
}


@pytest.mark.parametrize("method", sorted(SEEDED))
def test_default_seed_is_zero_and_equals_the_role(method, samples):
    from n4m import roles

    x, y = samples[0][:28], samples[1][:28]
    seed = SEEDED[method]
    params = {key: value for key, value in CASES[method].items() if key != seed}
    unseeded = Selector(method, n_components=2, method_params=params)
    zero = Selector(method, n_components=2, method_params={**params, seed: 0})
    method_id, role_params = unseeded._arguments(x.shape[0])
    assert LEGACY_SELECTORS[method][1][seed] not in role_params
    role = roles.method_class(method_id)(**role_params).fit(x, y)
    unseeded.fit(x, y)
    zero.fit(x, y)
    for other in (zero, role):
        np.testing.assert_array_equal(unseeded.selected_indices_, other.selected_indices_)


def test_every_catalog_selector_routes_all_manifest_parameter_names():
    from n4m import roles

    for method in roles.manifest()["methods"]:
        if "selector" not in method["roles"]:
            continue
        method_id = method["method_id"]
        params = dict.fromkeys(param["name"] for param in method["params"])
        resolved = Selector(method_id, method_params=params)._arguments(10)
        assert resolved == (method_id, params)


def test_portable_names_resolve_to_catalog_roles(samples):
    from n4m import roles

    x, y = samples
    # Enum arguments accept the historical integer code (choice position).
    legacy = Selector(
        "cars_select",
        n_components=3,
        method_params={**CASES["cars_select"], "pretreatment": 1},
    ).fit(x, y)
    role = roles.method_class("selection.cars")(
        n_components=3, n_folds=3, n_runs=5, seed=7, pretreatment="autoscaling"
    ).fit(x, y)
    np.testing.assert_array_equal(legacy.selected_indices_, role.selected_indices_)
    # Without n_components a portable name keeps the historical 2; an
    # internal-CV plan becomes min(3, n // 2) contiguous folds.
    interval = Selector("interval_select", method_params={"step": 2})
    assert interval._arguments(5) == (
        "selection.interval_select",
        {"interval_step": 2, "n_components": 2, "cv": 2},
    )
    assert LEGACY_SELECTORS["iriv_select"][0] == "selection.iriv"



@pytest.mark.parametrize(("method", "params", "inactive"), [
    ("selection.spa", {"top_k": 3}, "top_k"),
    ("selection.spa", {"procedure": "fixed_length_pls", "elimination": False}, "elimination"),
    ("selection.vip_spa", {"cv": 3}, "cv"),
    ("selection.vip_spa", {"procedure": "fixed_length_pls", "m_min": 2}, "m_min"),
    ("selection.cars", {"procedure": "replicate_path", "pretreatment": "autoscaling"}, "pretreatment"),
])
def test_catalog_profile_rejects_explicit_nondefault_inactive_params(method, params, inactive, samples):
    from n4m import roles
    from n4m._errors import N4MError

    profile = next(p["active_when"] for m in roles.manifest()["methods"] if m["method_id"] == method
                   for p in m["params"] if p["name"] == inactive)
    assert params.get(profile["parameter"]) not in profile["values"]
    with pytest.raises(N4MError, match=rf"'{inactive}' is inactive"):
        Selector(method, method_params=params).fit(*samples)


@pytest.mark.parametrize("method", ["selection.spa", "selection.vip_spa"])
def test_catalog_spa_requires_active_validation_fold_for_fold_ids(method, samples):
    from n4m._errors import N4MError

    x, y = samples
    with pytest.raises(N4MError, match="fold_ids is inactive"):
        Selector(method).fit(x, y, fold_ids=np.arange(x.shape[0]) % 3)

@pytest.mark.parametrize(
    "method,params,pattern",
    [
        ("ridge", {}, "unsupported"),
        ("spa_select", {"m_min": 0}, "m_min"),
        ("wvc_select", {}, "requires explicit top_k"),
        ("cars_select", {"seed": 7, "pretreatment": 2}, "integer code"),
        ("wvc_select", {"top_k": 2, "normalize": 1}, "boolean"),
        ("spa_select", {"autoscaling": 1}, "boolean"),
        ("spa_select", {"m_max": 2, "unknown": 1}, "unsupported"),
    ],
)
def test_generic_selector_refuses_nonportable_params(
    method: str,
    params: dict[str, object],
    pattern: str,
    samples: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = samples
    with pytest.raises(ValueError, match=pattern):
        Selector(method, method_params=params).fit(X[:28], y[:28])


@pytest.mark.parametrize(
    "n_train,n_components,cases",
    [
        (28, 2, CASES),
        (
            4,
            1,
            {
                "interval_select": CASES["interval_select"],
                "stability_select": {"top_k": 3, "n_runs": 50, "seed": 7},
            },
        ),
        (
            5,
            1,
            {
                "interval_select": CASES["interval_select"],
                "stability_select": {"top_k": 3, "n_runs": 50, "seed": 7},
            },
        ),
    ],
)
def test_generic_selector_matches_independent_r_native_dispatcher(
    samples: tuple[np.ndarray, np.ndarray],
    n_train: int,
    n_components: int,
    cases: dict[str, dict[str, object]],
) -> None:
    r_libs = os.environ.get("N4M_R_LIBS")
    rscript = os.environ.get("N4M_RSCRIPT") or shutil.which("Rscript")
    if not r_libs or not rscript:
        pytest.skip(
            "set N4M_R_LIBS and provide Rscript for cross-binding selector parity"
        )
    X, y = samples
    request = {
        "X": X[:n_train].tolist(),
        "heldout": X[n_train:].tolist(),
        "y": y[:n_train].tolist(),
        "cases": cases,
        "n_components": n_components,
    }
    script = r"""
request <- jsonlite::fromJSON(paste(readLines("stdin", warn = FALSE), collapse = ""),
                              simplifyVector = FALSE)
X <- do.call(rbind, lapply(request$X, function(row) as.numeric(unlist(row))))
heldout <- do.call(rbind, lapply(request$heldout,
                                function(row) as.numeric(unlist(row))))
y <- as.numeric(unlist(request$y))
output <- lapply(names(request$cases), function(method) {
  params <- lapply(request$cases[[method]], function(value)
    if (is.list(value)) as.numeric(unlist(value)) else value)
  indices <- n4m::n4m_method(method, X, y, request$n_components,
                             params = params)$selected_indices
  list(selected_indices = unname(as.list(as.integer(indices) - 1L)),
       heldout = unname(lapply(seq_len(nrow(heldout)), function(i)
         unname(as.list(heldout[i, sort(indices)])))))
})
names(output) <- names(request$cases)
cat(as.character(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17L)))
"""
    env = {**os.environ, "R_LIBS": r_libs}
    result = subprocess.run(
        [rscript, "--vanilla", "-e", script],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    reference = json.loads(result.stdout)
    for method, params in cases.items():
        selector = Selector(
            method, n_components=n_components, method_params=params
        ).fit(X[:n_train], y[:n_train])
        np.testing.assert_array_equal(
            selector.selected_indices_,
            reference[method]["selected_indices"],
            err_msg=f"R/Python n4m selected_indices differ for {method}",
        )
        np.testing.assert_allclose(
            selector.transform(X[n_train:]),
            reference[method]["heldout"],
            rtol=0,
            atol=0,
            err_msg=f"R/Python heldout projection differs for {method}",
        )


@pytest.mark.parametrize("options", [{"procedure": "mse_chain"}, {"interval_output": "greedy_disjoint"}])
def test_irf_refuses_mismatched_interval_rule(options, samples):
    from n4m import roles
    from n4m._errors import N4MError

    with pytest.raises(N4MError, match="IRF requires best_prefix_union"):
        roles.method_class("selection.irf")(**options).fit(*samples)
