# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Defaults of the AOM roles: the settings of the AOM paper (arXiv 2605.13587).

The compact bank of nine operators, at most 15 components, five folds, centred
and never scaled spectra. AOMChainRidgePLS screens one chain instead of the grid.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.model_selection import aom_search
from sklearn.cross_decomposition import PLSRegression

UP_TO_15 = tuple(range(1, 16))
COMPACT = {
    "op_kinds": (0, 8, 8, 9, 9, 9, 7, 7, 15),
    "param_offsets": (0, 0, 2, 4, 7, 10, 13, 14, 15, 16),
    "op_params": (11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1),
}
PAPER = {
    "AOMPLS": {**COMPACT, "max_components": 15, "cv": 5},
    "POPPLS": {**COMPACT, "max_components": 15, "cv": 5},
    "AOMChainRidgePLS": {
        "pls_components": UP_TO_15,
        "cv": 5,
        "policy": "single",
        "screen_rank": 200,
    },
    "AOMPLSSuperblock": {"pls_components": UP_TO_15, "cv": 5},
    "AOMRidgePLSSuperblock": {"pls_components": UP_TO_15, "cv": 5},
}
SELECTORS = ("AOMPLS", "POPPLS")
LISTS = ("AOMChainRidgePLS", "AOMPLSSuperblock", "AOMRidgePLSSuperblock")
FIXTURE = (
    Path(__file__).resolve().parents[3] / "parity/fixtures/estimator_roles_n4me.json"
)


def spectra(rows, columns=40, bands=8, noise=2e-3, seed=11):
    rng = np.random.default_rng(seed)
    axis, centres = np.linspace(0, 1, columns), np.linspace(0.05, 0.95, bands)
    pure = np.exp(-(((axis - centres[:, None]) / 0.1) ** 2))
    amounts = rng.random((rows, bands))
    x = amounts @ pure + noise * rng.normal(size=(rows, columns))
    return x, amounts @ np.arange(1.0, bands + 1) + 0.01 * rng.normal(size=rows)


@pytest.mark.parametrize("name", PAPER)
def test_default_is_the_paper_setting(name):
    x, y = spectra(45)
    default = getattr(roles, name)()
    params = default.get_params()
    for key, value in PAPER[name].items():
        assert params[key] == value
    assert not {"scale_x", "scale_y"} & set(params)
    explicit = getattr(roles, name)(**PAPER[name]).fit(x, y)
    np.testing.assert_array_equal(default.fit(x, y).predict(x), explicit.predict(x))


@pytest.mark.parametrize("name", SELECTORS)
@pytest.mark.parametrize("rows", [45, 17, 6])
def test_class_function_and_role_have_the_same_defaults(name, rows):
    x, y = spectra(rows)
    role = getattr(roles, name)().fit(x, y)
    expected = role.predict(x)
    model = getattr(aom_search, name + "Regressor")().fit(x, y)
    np.testing.assert_allclose(model.predict(x), expected, rtol=1e-12, atol=1e-12)
    function = {"AOMPLS": aom_search.aom_global_select, "POPPLS": aom_search.pop_pls}
    result = function[name](x, y)
    np.testing.assert_allclose(
        np.ravel(result["predictions"]), expected, rtol=1e-10, atol=1e-10
    )
    assert tuple(result["operator_kinds"]) == COMPACT["op_kinds"]
    with pytest.raises(TypeError):
        getattr(aom_search, name + "Regressor")(scale_x=False)


@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("rank", [8, 3], ids=["full rank", "rank three"])
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("AOMPLSSuperblock", {}),
        ("AOMRidgePLSSuperblock", {"ridge_lambdas": (0.0, 1.0)}),
        ("AOMChainRidgePLS", {"ridge_lambdas": (0.0, 1.0), "policy": "grid"}),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_counts_of_one_fit_equal_single_fits(name, options, rank, targets):
    """A list of counts takes the smaller ones from the fit of the largest."""
    x, y = spectra(30, 24, rank, 2e-3 if rank == 8 else 0.0)
    y = np.column_stack([y, x[:, 3]])[:, :targets]
    cls = getattr(roles, name)
    counts = (5, 1, 9, 3) if rank == 8 else (3, 1, 2)
    fit = cls(pls_components=counts, **options).fit(x, y).fit_result_
    scores = fit["candidate_scores"]
    components = scores[:, 2 if name == "AOMChainRidgePLS" else 1]
    for count in counts:
        single = cls(pls_components=(count,), **options).fit(x, y).fit_result_
        np.testing.assert_array_equal(
            scores[components == count, -1], single["candidate_scores"][:, -1]
        )
        if count == fit["selected_n_components"]:
            for key in ("oof_predictions", "input_coefficients"):
                np.testing.assert_array_equal(fit[key], single[key])


def operator_matrix(kind, params, columns):
    """The linear operators used below, written out with NumPy."""
    if kind == 0:
        return np.eye(columns)
    if kind == 7:  # detrending of the given degree
        basis = np.linalg.qr(
            np.vander(np.linspace(-1, 1, columns), int(params[0]) + 1)
        )[0]
        return np.eye(columns) - basis @ basis.T
    assert kind == 15  # central difference, zero outside the spectrum
    half = np.full(columns - 1, 0.5)
    return np.diag(half, -1) - np.diag(half, 1)


def test_default_of_aom_pls_matches_scikit_learn():
    """Enumerate operators and 1 to 15 components on the five default folds."""
    x, y = spectra(45)
    rows, columns = x.shape
    bank = {"op_kinds": [0, 7, 15], "param_offsets": [0, 0, 1, 2], "op_params": [1, 1]}
    model = roles.AOMPLS(**bank).fit(x, y)
    folds = np.arange(rows) * 5 // rows
    views = [
        x @ operator_matrix(kind, params, columns)
        for kind, params in ((0, ()), (7, (1,)), (15, (1,)))
    ]
    curves = np.zeros((3, 15))
    for row, view in enumerate(views):
        for count in UP_TO_15:
            errors = []
            for fold in range(5):
                held = folds == fold
                pls = PLSRegression(count, scale=False).fit(view[~held], y[~held])
                residual = pls.predict(view[held]).ravel() - y[held]
                errors.append(np.sqrt(np.mean(residual**2)))
            curves[row, count - 1] = np.mean(errors)
    best, count = np.unravel_index(curves.argmin(), curves.shape)
    result = model.fit_result_
    np.testing.assert_allclose(result["rmse_curves"], curves, rtol=1e-7)
    assert result["selected_operator_index"] == best
    assert result["selected_n_components"] == count + 1 > 3
    expected = PLSRegression(count + 1, scale=False).fit(views[best], y)
    np.testing.assert_allclose(
        model.predict(x), expected.predict(views[best]).ravel(), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("name", PAPER)
@pytest.mark.parametrize(
    ("rows", "columns", "bands", "noise"),
    [(6, 40, 8, 2e-3), (40, 4, 3, 2e-3), (60, 40, 3, 0.0)],
    ids=["six rows", "four columns", "rank three"],
)
def test_default_fits_when_15_components_are_impossible(
    name, rows, columns, bands, noise
):
    x, y = spectra(rows, columns, bands, noise)
    model = getattr(roles, name)().fit(x, y)
    assert np.isfinite(model.predict(x)).all()
    limit = min(rows - int(np.ceil(rows / 5)) - 1, columns)
    assert 1 <= model.fit_result_["selected_n_components"] <= limit


@pytest.mark.parametrize("name", SELECTORS)
def test_max_components_is_an_upper_limit(name):
    x, y = spectra(17)
    cls = getattr(roles, name)
    # The smallest of the five training folds has 13 rows.
    expected = cls(max_components=12).fit(x, y).predict(x)
    np.testing.assert_array_equal(
        cls(max_components=500).fit(x, y).predict(x), expected
    )


@pytest.mark.parametrize("name", LISTS)
def test_a_chosen_list_with_an_impossible_count_is_refused(name):
    x, y = spectra(6)
    with pytest.raises(Exception, match="PLS components must be in"):
        getattr(roles, name)(pls_components=(1, 5)).fit(x, y)


def test_chain_state_of_release_1_10_keeps_the_grid():
    """Those states omit the policy, whose default was then the grid."""
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    method_id = "aom_pop.aom_chain_ridge_pls"
    case = next(c for c in doc["cases"] if c["method_id"] == method_id)
    payload = base64.b64decode(case["n4me_base64"])
    assert b"policy" not in payload
    model = roles.NativeEstimator.from_n4me(payload)
    assert model.get_params()["policy"] == "grid"
    assert b"policy" not in model.to_n4me()
    x, y = spectra(30, 24)
    for options in ({}, {"screen_rank": 0}, {"policy": "hard"}, {"policy": "grid"}):
        fitted = roles.AOMChainRidgePLS(**options).fit(x, y)
        back = roles.NativeEstimator.from_n4me(fitted.to_n4me())
        for key in ("policy", "screen_rank"):
            assert back.get_params()[key] == fitted.get_params()[key]
        np.testing.assert_array_equal(back.predict(x), fitted.predict(x))


@pytest.mark.parametrize("name", SELECTORS)
def test_state_of_release_1_10_still_predicts(name):
    """Those states store scale_x and scale_y, which never had an effect."""
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    method_id = f"aom_pop.{name[:3].lower()}_pls"
    case = next(c for c in doc["cases"] if c["method_id"] == method_id)
    payload = base64.b64decode(case["n4me_base64"])
    assert b"scale_x" in payload and b"scale_y" in payload
    model = roles.NativeEstimator.from_n4me(payload)
    np.testing.assert_allclose(
        model.predict(np.asarray(doc["x_test"])), case["predict"], rtol=1e-9, atol=1e-9
    )
    assert b"scale_" not in model.to_n4me()
    with pytest.raises(TypeError):
        getattr(roles, name)(scale_x=True)
