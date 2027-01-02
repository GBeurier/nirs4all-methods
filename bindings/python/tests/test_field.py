"""Correlated residuals of field trials against the covariance of the plots."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import MixedModel
from numpy.testing import assert_allclose


@pytest.fixture(scope="module")
def trial() -> dict:
    """A field of 9 by 12 plots, with holes, a skipped column and a lost yield."""
    rng = np.random.default_rng(2)
    column, row = (v.ravel() for v in np.indices((9, 12)))
    column = column + 1 + 2 * (column > 4)
    R = 0.6 ** abs(np.subtract.outer(column, column))
    R *= 0.4 ** abs(np.subtract.outer(row, row))
    keep = np.sort(rng.permutation(108)[:95])
    g = rng.integers(14, size=108)
    y = 10 + np.linalg.cholesky(R) @ rng.normal(size=108) + rng.normal(size=14)[g]
    y[keep[7]] = np.nan
    return {
        "y": y[keep],
        "x": rng.normal(size=108)[keep],
        "g": g[keep].astype(str),
        "column": column[keep].astype(str),
        "row": (row[keep] + 1).astype(str),
        "trial": np.where(column[keep] < 5, "A", "B"),
    }


def fit(data: dict, residual: str, random: str = "g", **options) -> MixedModel:
    model = MixedModel(fixed="y ~ x", random=random, residual=residual, **options)
    return model.fit(data=data)


def dense(data: dict, V: np.ndarray) -> float:
    """Restricted likelihood from the covariance of the plots with a yield."""
    ok = np.isfinite(data["y"])
    V, y = V[np.ix_(ok, ok)], data["y"][ok]
    X = np.c_[np.ones(ok.sum()), data["x"][ok]]
    P = np.linalg.inv(V)
    XPX = X.T @ P @ X
    e = y - X @ np.linalg.solve(XPX, X.T @ P @ y)
    logdet = np.linalg.slogdet(V)[1] + np.linalg.slogdet(XPX)[1]
    return -0.5 * ((ok.sum() - 2) * np.log(2 * np.pi) + logdet + e @ P @ e)


def covariance(data: dict, genetic: float, parts: dict) -> np.ndarray:
    """Variance, column and row correlation by trial."""
    c, r = (data[k].astype(int) for k in ("column", "row"))
    V = genetic * (data["g"][:, None] == data["g"])
    for name, (scale, one, two) in parts.items():
        here = (data["trial"] == name) | (name == "")
        between = one ** abs(np.subtract.outer(c, c)) * two ** abs(
            np.subtract.outer(r, r)
        )
        V = V + scale * between * np.outer(here, here)
    return V


def test_likelihood_of_the_plots(trial: dict) -> None:
    out = fit(trial, "~ ar1(column):ar1(row)").fit_result_
    assert out["variance_names"] == [
        "g",
        "column:row!R",
        "column:row!column!cor",
        "column:row!row!cor",
    ]
    v = out["variance"].ravel()
    best = dense(trial, covariance(trial, v[0], {"": v[1:]}))
    assert_allclose(out["likelihood"], best, rtol=1e-10)
    for k in range(4):
        for step in (-0.02, 0.02):
            w = v.copy()
            w[k] += step
            assert dense(trial, covariance(trial, w[0], {"": w[1:]})) < best


def test_one_field_by_trial(trial: dict) -> None:
    out = fit(trial, "~ dsum(~ ar1(column):ar1(row) | trial)").fit_result_
    same = fit(trial, "~ at(trial):ar1(column):ar1(row)").fit_result_
    names = ["R", "column!cor", "row!cor"]
    assert out["variance_names"][1:] == [f"trial_{t}!{n}" for t in "AB" for n in names]
    assert_allclose(out["variance"], same["variance"], rtol=0, atol=0)
    v = out["variance"].ravel()
    V = covariance(trial, v[0], {"A": v[1:4], "B": v[4:]})
    assert_allclose(out["likelihood"], dense(trial, V), rtol=1e-10)
    assert set(out["variogram_trial"]) == {"A", "B"}


def test_one_structure_by_trial(trial: dict) -> None:
    """Every way ASReml has of giving trials different structures."""
    one, two = "ar1(column):ar1(row)", "id(column):ar1(row)"
    out = fit(
        trial, f"~ dsum(~ {one} + {two} | trial, levels = list(c(1), c(2)))"
    ).fit_result_
    v = out["variance"].ravel()
    V = covariance(trial, v[0], {"A": v[1:4], "B": [v[4], 0, v[5]]})
    assert_allclose(out["likelihood"], dense(trial, V), rtol=1e-10)
    for residual in (
        f"~ dsum(~ {one} | trial, levels = 1) + dsum(~ {two} | trial, levels = 2)",
        f"~ dsum(~ {two} + {one} | trial, levels = list('B', 'A'))",
        f"~ at(trial, 'A'):{one} + at(trial, 'B'):{two}",
    ):
        same = fit(trial, residual).fit_result_
        assert same["variance_names"] == out["variance_names"]
        assert_allclose(same["variance"], out["variance"], rtol=0, atol=0)
    # A trial without a map of its plots.
    lost = {**trial, "column": np.where(trial["trial"] == "B", "1", trial["column"])}
    lost = fit(lost, f"~ dsum(~ {one} + units | trial, levels = list('A', 'B'))")
    v = lost.fit_result_["variance"].ravel()
    V = covariance(trial, v[0], {"A": v[1:4]}) + np.diag(v[4] * (trial["trial"] == "B"))
    assert_allclose(lost.fit_result_["likelihood"], dense(trial, V), rtol=1e-10)
    assert set(lost.fit_result_["variogram_trial"]) == {"A"}


def test_variance_on_an_axis_by_trial(trial: dict) -> None:
    usual = fit(trial, "~ dsum(~ ar1(column):ar1(row) | trial)").fit_result_
    model = fit(trial, "~ dsum(~ ar1v(column):ar1(row) | trial)")
    out = model.fit_result_
    names = ["R", "column!cor", "column!var", "row!cor"]
    assert out["variance_names"][1:] == [f"trial_{t}!{n}" for t in "AB" for n in names]
    v, w = out["variance"].ravel(), usual["variance"].ravel()
    assert_allclose(v[[1, 5]], 1, rtol=0)
    assert_allclose(v[[0, 3, 2, 4, 7, 6, 8]], w, rtol=1e-5)
    again = MixedModel.from_n4me(model.to_n4me())
    for m in (model, again):
        ratio = m.query("vpredict", formula="ratio ~ V8 / (V4 * V6)")
        assert_allclose(ratio["estimate"], v[7] / v[3], rtol=1e-12)
        assert ratio["gradient"].ravel()[[1, 5]].tolist() == [0, 0]
    held = fit(trial, "~ dsum(~ ar1v(column):ar1(row) | trial)", lower=v, upper=v)
    assert_allclose(held.fit_result_["likelihood"], out["likelihood"], rtol=1e-12)


@pytest.mark.parametrize(
    ("residual", "names", "order"),
    [
        (
            "~ ar1v(column):ar1(row)",
            ["R", "column!cor", "column!var", "row!cor"],
            [1, 0, 2],
        ),
        (
            "~ ar1(column):ar1v(row)",
            ["R", "column!cor", "row!cor", "row!var"],
            [2, 0, 1],
        ),
    ],
)
def test_variance_on_an_axis(
    trial: dict, residual: str, names: list, order: list
) -> None:
    """The same model, with the residual scale at one and the variance on an axis."""
    usual = fit(trial, "~ ar1(column):ar1(row)").fit_result_
    model = fit(trial, residual)
    out = model.fit_result_
    assert out["variance_names"][1:] == [f"column:row!{n}" for n in names]
    v = out["variance"].ravel()
    assert v[1] == 1 and np.isnan(out["variance_se"].ravel()[1])
    assert_allclose(v[2:][order], usual["variance"].ravel()[1:], rtol=1e-5)
    place = 2 + order[0]
    total = model.query("vpredict", formula=f"total ~ V1 + V{place + 1}")
    assert_allclose(total["estimate"], v[0] + v[place], rtol=1e-12)


def test_axes_as_numbers(trial: dict) -> None:
    usual = fit(trial, "~ ar1(column):ar1(row)").fit_result_
    data = {k: trial[k].astype(float) * 3 if k == "row" else trial[k] for k in trial}
    out = fit(data, "~ ar1(column):ar1(row)").fit_result_
    assert_allclose(out["likelihood"], usual["likelihood"], rtol=1e-12)
    a, b = (f["variance"].ravel()[3] for f in (out, usual))
    assert_allclose(a**3, b, rtol=1e-6)


def test_independent_lines(trial: dict) -> None:
    out = fit(trial, "~ id(column):ar1(row)").fit_result_
    assert set(out["variogram_lag"][:, 0]) == set(range(11))
    v = out["variance"].ravel()
    c, r = (trial[k].astype(int) for k in ("column", "row"))
    R = v[2] ** abs(np.subtract.outer(r, r)) * (c[:, None] == c)
    V = v[0] * (trial["g"][:, None] == trial["g"]) + v[1] * R
    assert_allclose(out["likelihood"], dense(trial, V), rtol=1e-10)

    named = {**trial, "column": np.char.add("c", trial["column"])}
    same = fit(named, "~ id(column):ar1(row)").fit_result_
    assert_allclose(same["likelihood"], out["likelihood"], rtol=1e-12)
    assert set(same["variogram_lag"][:, 0]) == {0}


def test_start_and_bounds(trial: dict) -> None:
    usual = fit(trial, "~ ar1(column):ar1(row)").fit_result_
    started = fit(trial, "~ ar1v(column, init=c(0.3, 2)):ar1(row, init=0.2)")
    assert_allclose(started.fit_result_["likelihood"], usual["likelihood"], rtol=1e-10)
    held = fit(trial, "~ ar1(column):ar1(row, init=c(F=0.5))").fit_result_
    assert held["variance"].ravel()[3] == 0.5


@pytest.mark.parametrize(
    "random", ["us(trial):g", "diag(trial):g", "corh(trial):g", "fa(trial, 1):g"]
)
def test_genotypes_by_trial(random: str) -> None:
    """Covariances between trials beside one field for each trial."""
    rng = np.random.default_rng(12)
    column, row = (v.ravel() for v in np.indices((8, 9)))
    R = 0.3 ** abs(np.subtract.outer(column, column))
    R *= 0.7 ** abs(np.subtract.outer(row, row))
    names = np.array(["A", "B", "C"]).repeat(72)
    g = np.concatenate([rng.permutation(np.arange(72) % 24) for _ in range(3)])
    load = np.array([1, 0.8, 1.3])
    u = np.outer(rng.normal(size=24), load) + 0.5 * rng.normal(size=(24, 3))
    place = np.arange(3).repeat(72)
    plots = (np.linalg.cholesky(R) @ rng.normal(size=(72, 3))).T.ravel()
    data = {
        "y": u[g, place] + place + plots,
        "x": rng.normal(size=216),
        "g": np.char.zfill(g.astype(str), 2),
        "column": np.tile(column, 3).astype(str),
        "row": np.tile(row, 3).astype(str),
        "trial": names,
    }
    residual = "~ dsum(~ ar1(column):ar1(row) | trial)"
    model = fit(data, residual, random)
    out = model.fit_result_
    v = out["variance"].ravel()[-9:].reshape(3, 3)
    V = covariance(data, 0, dict(zip("ABC", v)))
    if random.startswith("diag"):
        between = np.diag(out["variance"].ravel()[:3])
    else:
        between = np.asarray(out["covariance"])
    V += between[np.ix_(place, place)] * np.equal.outer(g, g)
    assert_allclose(out["likelihood"], dense(data, V), rtol=1e-10)
    # The same predictions from the definition.
    X = np.c_[np.ones(216), data["x"]]
    P = np.linalg.inv(V)
    e = data["y"] - X @ np.linalg.solve(X.T @ P @ X, X.T @ P @ data["y"])
    cross = between[:, place, None] * np.equal.outer(g, range(24))
    blup = np.einsum("tig,i->tg", cross, P @ e)
    assert_allclose(out["blup"].ravel(), blup.ravel(), atol=1e-8)
    again = MixedModel.from_n4me(model.to_n4me())
    a, b = (m.query("predict", classify="trial:g") for m in (model, again))
    for name in ("mean", "std_error"):
        assert_allclose(a[name], b[name], rtol=0, atol=0)


def test_residuals_and_variogram(trial: dict) -> None:
    model = fit(trial, "~ ar1(column):ar1(row)")
    out = model.fit_result_
    blup = dict(zip(out["random_names"], out["blup"].ravel()))
    mean = out["blue"].ravel() @ np.c_[np.ones(95), trial["x"]].T
    e = trial["y"] - mean - [blup[f"g!g_{g}"] for g in trial["g"]]
    assert_allclose(out["residuals"].ravel(), e, atol=1e-10)
    c, r = (trial[k].astype(int) for k in ("column", "row"))
    half = np.subtract.outer(e, e) ** 2 / 2
    assert out["variogram_axes"] == ["column", "row"]
    table = zip(
        *out["variogram_lag"].T, out["variogram_pairs"], out["variogram"].ravel()
    )
    pairs = 0
    for i, j, count, value in table:
        at = (abs(np.subtract.outer(c, c)) == i) & (abs(np.subtract.outer(r, r)) == j)
        at &= np.isfinite(half) & (np.arange(95)[:, None] > np.arange(95))
        assert at.sum() == count
        assert_allclose(value, half[at].mean(), rtol=1e-9)
        pairs += count
    assert pairs == 94 * 93 / 2
    again = MixedModel.from_n4me(model.to_n4me())
    assert "residuals" not in again.fit_result_
    assert_allclose(again.fit_result_["variogram"], out["variogram"], rtol=0, atol=0)
    a, b = (m.query("predict", classify="g") for m in (model, again))
    for name in ("mean", "pev", "sed", "reliability"):
        assert_allclose(a[name], b[name], rtol=0, atol=0)


def test_plot_errors_beside_the_field(trial: dict) -> None:
    out = fit(trial, "~ ar1(column):ar1(row)", "g + units").fit_result_
    v = out["variance"].ravel()
    V = covariance(trial, v[0], {"": v[2:]}) + v[1] * np.eye(95)
    assert_allclose(out["likelihood"], dense(trial, V), rtol=1e-8)
    assert out["likelihood"] == np.nanmax(out["start_likelihoods"])


def test_best_of_several_maxima() -> None:
    """A curved ridge, where average information steps with halving stop too soon."""
    rng = np.random.default_rng(58)
    row, column = (v.ravel() for v in np.indices((10, 7)))
    V = 0.9 ** abs(np.subtract.outer(row, row)) * 0.3 ** abs(
        np.subtract.outer(column, column)
    )
    data = {"row": row.astype(str), "column": column.astype(str)}
    for _ in range(10):
        y = np.linalg.cholesky(V) @ rng.normal(size=70) + 0.7 * rng.normal(size=70)
        fits = [
            MixedModel(random="units", residual="ar1(row):ar1(column)", **start)
            .fit(y=y, data=data)
            .fit_result_["likelihood"]
            for start in (
                {},
                {"start": [0.5, 1, 0.9, 0.3]},
                {"start": [0.1, 1, 0.5, 0.5]},
            )
        ]
        assert fits[0] > max(fits) - 1e-6


def series(y, t=None, **options) -> MixedModel:
    """One line of plots with an intercept."""
    data = {"t": np.arange(len(y)) if t is None else t}
    return MixedModel(residual="ar1(t)", **options).fit(y=np.asarray(y), data=data)


def test_factor_and_uncertainty_of_the_maximum() -> None:
    """The prediction errors are those of the correlation that is returned."""
    x = np.array([1, 0.0004, 1])
    data = {"t": np.arange(3), "x": x}
    for start in (0, 0.5):
        bounds = {"lower": [1, -0.9999], "upper": [1, 0.9999], "start": [1, start]}
        model = MixedModel(fixed="~0+x", residual="ar1(t)", **bounds)
        model.fit(y=np.array([0.5, 5e-11, -0.5]), data=data)
        rho = model.fit_result_["variance"][1, 0]
        assert_allclose(model.fit_result_["likelihood"], -2.337594183694, atol=1e-9)
        R = rho ** abs(np.subtract.outer(np.arange(3), np.arange(3)))
        pev = model.query("predict", covariates={"x": [1.0]})["pev"][0, 0]
        assert_allclose(pev, 1 / (x @ np.linalg.solve(R, x)), rtol=1e-9)


def test_start_at_a_minimum() -> None:
    y = np.r_[1, -1, np.zeros(6)] * np.sqrt(7 / 8)
    bounds = {"lower": [1, -0.9999], "upper": [1, 0.9999]}
    out = series(y, start=[1, 0], **bounds).fit_result_
    held = [1, 0]
    at_zero = series(y, lower=held, upper=held).fit_result_["likelihood"]
    assert out["likelihood"] > at_zero + 0.1


def test_error_of_a_negative_correlation() -> None:
    model = series(np.random.default_rng(3).normal(size=12))
    out = model.fit_result_
    assert out["variance"][1, 0] < -0.2
    errors = np.sqrt(np.diag(np.linalg.inv(out["ai"])))
    assert_allclose(out["variance_se"].ravel(), errors, rtol=1e-8)
    share = model.query("vpredict", formula="corr ~ V2")
    assert_allclose(share["se"], errors[1], rtol=1e-8)


@pytest.mark.parametrize("unit", [1, 1e-6, 100])
def test_flat_likelihood(unit: float) -> None:
    """Correlation near zero beside plot errors, in any order and unit."""
    y, t = np.random.default_rng(67).normal(size=24), np.arange(24)
    for k in (t, t[::-1]):
        out = series(y[k] * unit, k, random="units").fit_result_
        likelihood = out["likelihood"] + 23 * np.log(unit)
        assert_allclose(likelihood, -33.43216, atol=3e-5)


def test_negative_field_beside_plot_errors() -> None:
    row, column = (v.ravel() for v in np.indices((6, 6)))
    V = (-0.6) ** abs(np.subtract.outer(row, row)) * 0.6 ** abs(
        np.subtract.outer(column, column)
    )
    data = {"row": row, "column": column}
    for seed in range(10):
        rng = np.random.default_rng(seed)
        y = np.linalg.cholesky(V) @ rng.normal(size=36) + rng.normal(size=36)
        default, other = (
            MixedModel(random="units", residual="ar1(row):ar1(column)", **start)
            .fit(y=y, data=data)
            .fit_result_["likelihood"]
            for start in ({}, {"start": [0.5, 1, -0.6, 0.6]})
        )
        assert default > other - 1e-5


def test_wide_spacing() -> None:
    """Plots 13 positions apart have the correlation of neighbours to the 13th power."""
    y = np.random.default_rng(42).normal(size=20)
    near = series(y).fit_result_
    far = series(y, 13 * np.arange(20), start=[1, -0.9]).fit_result_
    assert_allclose(far["likelihood"], near["likelihood"], rtol=1e-10)
    assert_allclose(far["variance"][1, 0] ** 13, near["variance"][1, 0], atol=1e-6)


def test_init_outside_the_bounds() -> None:
    y = np.random.default_rng(42).normal(size=20)
    with pytest.raises(N4MError, match="init is outside lower and upper"):
        MixedModel(
            residual="ar1(t, init=c(F=-.25))", lower=[1, 0.1], upper=[1, 0.1]
        ).fit(y=y, data={"t": np.arange(20)})


def test_different_axes_by_trial(trial: dict) -> None:
    """Names without order in B do not disturb the numbers of A, and the fit is saved."""
    form = "~ at(trial, 'A'):ar1(column):ar1(row) + at(trial, 'B'):id(column):ar1(row)"
    plain = fit(trial, form).fit_result_["likelihood"]
    names = np.where(
        trial["trial"] == "B", np.char.add("X", trial["column"]), trial["column"]
    )
    named = fit({**trial, "column": names}, form).fit_result_["likelihood"]
    assert_allclose(named, plain, rtol=1e-12)
    model = fit(trial, "~ at(trial, 'A'):ar1(column):ar1(row) + at(trial, 'B'):units")
    again = MixedModel.from_n4me(model.to_n4me())
    axes = ["column", "row", "units"]
    assert again.fit_result_["variogram_axes"] == axes


def test_known_levels_of_a_relationship(trial: dict) -> None:
    """A dense relationship and its inverse give the same predictions."""
    names = sorted(set(trial["g"]))
    n = len(names)
    K = 0.35 ** abs(np.subtract.outer(np.arange(n), np.arange(n)))
    P = np.linalg.inv(K)
    i, j = np.nonzero(np.tril(abs(P) > 1e-12))
    means = []
    for given in (
        {"kernels": {"A": (names, K)}},
        {"precisions": {"A": (names, np.c_[i, j, P[i, j]])}},
    ):
        model = MixedModel(
            fixed="y ~ x", random="vm(g, A):idv(trial)", residual="ar1(column):ar1(row)"
        ).fit(data=trial, **given)
        means.append(model.query("predict", classify="g:trial")["mean"])
    assert_allclose(means[0], means[1], atol=1e-6)


def test_plain_residual_formulas(trial: dict) -> None:
    fits = [
        fit(trial, form).fit_result_["likelihood"]
        for form in ("~ units", "~ (units)", "~ 0 + units", "~ 1 + units")
    ]
    assert_allclose(fits, fits[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("residual", "message"),
    [
        ("~ ar1(row)", "rows 1 and .* same position of row"),
        ("~ ar1(column):units", "expected id or ar1"),
        ("~ ar1(column):ar1(row):id(g)", "one or two axes"),
        ("~ ar1v(column):ar1v(row)", "already has a variance"),
        ("~ dsum(~ ar1v(column):ar1v(row) | trial)", "already has a variance"),
        ("~ dsum(~ ar1(column):ar1(row) | trial, levels = 1)", "no .* structure for B"),
        (
            "~ dsum(~ ar1(column):ar1(row) + units | trial, levels = list(1, c(1, 2)))",
            "two residual structures for A",
        ),
        ("~ dsum(~ ar1(column):ar1(row) + units | trial)", "give the levels of each"),
        ("~ dsum(~ units | trial, outer = column)", "dsum with outer.*not available"),
        ("~ ar1(column) + ar1(row)", "one residual structure, or one for each trial"),
        ("~ ar1(trial):ar1(row)", "trial needs whole numbers"),
        ("~ ar1(column, init=c(0.1, 1)):ar1(row)", "one initial value"),
        ("~ ar1v(6):ar1(12)", "expected a column of positions"),
    ],
)
def test_refusals(trial: dict, residual: str, message: str) -> None:
    with pytest.raises(N4MError, match=message):
        fit(trial, residual)


def test_unsupported_combinations(trial: dict) -> None:
    field = "~ ar1(column):ar1(row)"
    with pytest.raises(N4MError, match="residual formula only"):
        fit(trial, "~ units", "ar1(column):row")
    with pytest.raises(N4MError, match="REML only"):
        fit(trial, field, reml=False)
    first = {k: v[trial["column"] == "1"] for k, v in trial.items()}
    with pytest.raises(N4MError, match="column has a single position, use id"):
        fit(first, field)
    model = MixedModel(fixed="y ~ x", random="g", residual=field)
    with pytest.raises(N4MError, match="sample_weight"):
        model.fit(data=trial, sample_weight=np.ones(95))


def rows_of_trials(seed: int, size: int = 16, levels: int = 8) -> dict:
    """Two trials of one row each, some genotypes of a family."""
    rng = np.random.default_rng(seed)
    g = np.concatenate([rng.permutation(size) % levels for _ in range(2)])
    y = rng.normal(size=2 * size) + 0.5 * rng.normal(size=levels)[g]
    return {
        "y": y,
        "g": np.char.zfill(g.astype(str), 2),
        "trial": np.repeat(["A", "B"], size),
        "row": np.tile(np.arange(size), 2).astype(str),
    }


@pytest.mark.parametrize(
    ("residual", "seeds"),
    [("units", range(40)), ("~ dsum(~ ar1(row) | trial)", (11, 21, 22, 24))],
)
def test_no_maximum_at_a_variance_of_zero(residual: str, seeds: list[int]) -> None:
    """Beside zero the likelihood grows with the standard deviation, unseen by the score."""
    for seed in seeds:
        data = rows_of_trials(seed)
        model = {"fixed": "y ~ trial", "random": "corh(trial):g", "residual": residual}
        out = MixedModel(**model).fit(data=data).fit_result_
        variance = out["variance"].ravel()
        for start in ([0.9, 0.3, 0.3], [0.9, 0.05, 0.8], [-0.9, 0.3, 0.3]):
            again = MixedModel(**model, start=[*start, *variance[3:]])
            assert (
                again.fit(data=data).fit_result_["likelihood"]
                < out["likelihood"] + 1e-5
            )


def test_covariance_that_reaches_zero() -> None:
    """Rounding of a matrix of zeros does not end the search of the field."""
    data = rows_of_trials(57)
    model = {"fixed": "y ~ trial", "random": "us(trial):g"}
    model |= {"residual": "~ dsum(~ ar1(row) | trial)"}
    out = MixedModel(**model).fit(data=data).fit_result_
    assert_allclose(np.asarray(out["covariance"]), 0, atol=1e-6)
    assert_allclose(out["score"].ravel()[3:], 0, atol=1e-4)


def test_rows_without_direct_neighbours() -> None:
    """At a correlation of zero the score vanishes, maximum or not."""
    data = {
        "y": np.sin(np.arange(36) / 2),
        "g": (np.arange(36) % 6).astype(str),
        "trial": np.repeat(["A", "B"], 18),
        "row": (2 * np.arange(36)).astype(str),
    }
    held = [0.12, 0.01, 0.12, 0.5]
    for init in (0, 0.6):
        model = MixedModel(
            fixed="y ~ trial",
            random="us(trial):g",
            residual=f"~ ar1(row, init = {init})",
            lower=[*held, -0.9999],
            upper=[*held, 0.9999],
        )
        out = model.fit(data=data).fit_result_
        assert_allclose(abs(out["variance"].ravel()[-1]), 0.925, atol=2e-3)


def test_intercept_and_slope_beside_a_field() -> None:
    """The same predictions from any origin of the covariate."""
    rng = np.random.default_rng(42)
    g, x = rng.integers(10, size=80), rng.normal(4, 1.3, 80)
    b = rng.normal(size=(10, 2))
    y = b[g, 0] + x * b[g, 1] + rng.normal(size=80)
    data = {"g": g.astype(str), "row": np.arange(80).astype(str), "y": y}
    answers = []
    for shift in (0, 20):
        model = MixedModel(
            fixed="y ~ x",
            random="str(~ g + g:x, ~ us(2):id(g))",
            residual="~ ar1(row)",
        ).fit(data={**data, "x": x + shift})
        out = model.fit_result_
        rows = {"factors": {"g": list("0123")}, "covariates": {"x": [shift + 5.0] * 4}}
        answers.append(model.query("predict", **rows)["mean"].ravel())
        u = dict(zip(out["random_names"], out["blup"].ravel()))
        first, slope = (
            [v for k, v in u.items() if k.endswith("!g_0")][j] for j in (0, 1)
        )
        line = out["blue"].ravel() @ [1, shift + 5] + first + (shift + 5) * slope
        assert_allclose(answers[-1][0], line, rtol=1e-9)
    assert_allclose(answers[1], answers[0], rtol=1e-6)


def test_order_of_the_trials() -> None:
    """Several maxima of a factor analytic model, the same one in any order."""
    for seed in range(12):
        data = rows_of_trials(seed, 24)
        data["trial"] = np.repeat(["A", "B", "C"], 16)
        found = []
        for names in ("ABC", "CAB"):
            own = dict(zip("ABC", names))
            renamed = {**data, "trial": np.array([own[t] for t in data["trial"]])}
            model = MixedModel(fixed="y ~ trial", random="fa(trial):g")
            found.append(model.fit(data=renamed).fit_result_["likelihood"])
        assert_allclose(found[1], found[0], rtol=1e-8)


def test_five_starts_can_be_saved() -> None:
    data = rows_of_trials(1, 20)
    data["column"] = np.tile(np.arange(20) // 5, 2).astype(str)
    data["row"] = np.tile(np.arange(20) % 5, 2).astype(str)
    model = MixedModel(
        fixed="y ~ trial",
        random="us(trial):g + units",
        residual="~ dsum(~ ar1(column):ar1(row) | trial)",
    ).fit(data=data)
    assert model.fit_result_["start_likelihoods"].size == 5
    again = MixedModel.from_n4me(model.to_n4me())
    assert again.fit_result_["likelihood"] == model.fit_result_["likelihood"]
