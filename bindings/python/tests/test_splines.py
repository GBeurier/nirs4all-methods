"""Cubic smoothing splines against their definition and a published analysis."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import MixedModel
from numpy.testing import assert_allclose

AGE = [118.0, 484, 664, 1004, 1231, 1372, 1582]
ORANGE = {  # trunk circumference of five trees, Draper and Smith (1998)
    "x": np.tile(AGE, 5),
    "Tree": np.repeat(list("12345"), 7),
    "Season": np.tile(list("1122121"), 5),
    "circ": np.array(
        [30, 58, 87, 115, 120, 142, 145, 33, 69, 111, 156, 172, 203, 203]
        + [30, 51, 75, 108, 115, 139, 140, 32, 62, 112, 167, 179, 209, 214]
        + [30, 49, 81, 125, 142, 174, 177.0]
    ),
}


def penalty(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Covariance of the random part, from the integral that defines it.

    The curve interpolates its values at the knots. Their covariance is
    Q (Q'Q)^-1 R (Q'Q)^-1 Q', with R the integral of products of hat functions.
    """
    from scipy.interpolate import CubicSpline

    k = (knots - knots[0]) * 9 / (knots[-1] - knots[0])
    h, m = np.diff(k), len(k)
    Q, R = np.zeros((m, m - 2)), np.zeros((m - 2, m - 2))
    for j in range(m - 2):
        Q[j : j + 3, j] = 1 / h[j], -1 / h[j] - 1 / h[j + 1], 1 / h[j + 1]
        R[j, j] = (h[j] + h[j + 1]) / 3
        if j:
            R[j, j - 1] = R[j - 1, j] = h[j] / 6
    B = Q @ np.linalg.inv(Q.T @ Q)
    curve = CubicSpline(knots, np.eye(m), bc_type="natural")(x)
    return curve @ B @ R @ B.T @ curve.T


def restricted(y: np.ndarray, X: np.ndarray, V: np.ndarray) -> float:
    P = np.linalg.inv(V)
    M = X.T @ P @ X
    r = y - X @ np.linalg.solve(M, X.T @ P @ y)
    logs = np.linalg.slogdet(V)[1] + np.linalg.slogdet(M)[1]
    return -0.5 * (
        (len(y) - X.shape[1]) * np.log(2 * np.pi) + logs + r @ np.linalg.solve(V, r)
    )


@pytest.mark.parametrize(
    ("fixed", "random", "printed"),
    [
        ("x", "Tree + x:Tree + spl(x) + spl(x):Tree", -97.78),
        ("x", "Tree + x:Tree + spl(x) + spl(x):Tree + dev(x)", -94.07),
        ("x + Season", "Tree + x:Tree + spl(x) + spl(x):Tree + dev(x)", -87.95),
        ("x + Season", "Tree + x:Tree + spl(x)", -91.22),
        ("x + Season", "Tree + x:Tree + spl(x):Tree", -90.18),
        (
            "x + Season",
            "str(~Tree + x:Tree, ~us(2):id(Tree)) + spl(x) + spl(x):Tree",
            -87.43,
        ),
        (
            "x + Season",
            "str(~Tree + x:Tree, ~diag(2):id(5)) + spl(x):id(Tree)",
            -90.18,
        ),
    ],
)
def test_published_orange_trees(fixed: str, random: str, printed: float) -> None:
    """Table 7.12 of the ASReml-R 4.2 manual leaves out the constant."""
    fit = MixedModel(fixed="circ ~ " + fixed, random=random).fit(data=ORANGE)
    lost = 35 - (3 if "Season" in fixed else 2)
    value = fit.fit_result_["likelihood"] + lost / 2 * np.log(2 * np.pi)
    assert_allclose(value, printed, atol=6e-3)


def test_published_predictions_of_one_tree() -> None:
    held = [0.09102007 * 49.15204735, 49.15204735]
    data = {"x": AGE, "y": ORANGE["circ"][:7]}
    fit = MixedModel(fixed="y ~ x", random="spl(x)", lower=held, upper=held)
    table = fit.fit(data=data).query(
        "predict", classify="x", covariates={"x": [150.0, 300, 1350]}
    )
    # Interpolated ages follow the same curve as the observed ones.
    K = penalty(np.array([*AGE, 150, 300, 1350]), np.array(AGE)) * held[0]
    V, X = K[:7, :7] + held[1] * np.eye(7), np.c_[np.ones(7), AGE]
    P = np.linalg.inv(V)
    C = np.linalg.inv(X.T @ P @ X)
    b = C @ X.T @ P @ data["y"]
    at = np.c_[np.ones(3), [150.0, 300, 1350]]
    pull = K[7:, :7] @ P
    gap = at - pull @ X
    variance = np.diag(K[7:, 7:] - pull @ K[:7, 7:] + gap @ C @ gap.T)
    assert_allclose(
        table["mean"].ravel(), at @ b + pull @ (data["y"] - X @ b), rtol=1e-9
    )
    assert_allclose(table["std_error"].ravel(), np.sqrt(variance), rtol=1e-9)


@pytest.fixture(scope="module")
def trials() -> dict:
    rng = np.random.default_rng(1)
    t, c, r = (v.ravel() for v in np.indices((3, 6, 14)))
    g = np.concatenate([rng.permutation(84) % 20 for _ in range(3)])
    y = t + np.sin(r / 3) * (t + 1) + rng.normal(size=20)[g] + rng.normal(size=252)
    return {
        "y": y,
        "t": np.array([f"T{i}" for i in t]),
        "c": c.astype(str),
        "r": r.astype(str),
        "g": np.array([f"g{i:02d}" for i in g]),
        "x": r.astype(float),
    }


@pytest.mark.parametrize("field", [False, True])
def test_curve_of_each_trial(trials: dict, field: bool) -> None:
    """at(trial):spl(x) beside other covariances and correlated plots."""
    residual = "~dsum(~ar1(c):ar1(r) | t)" if field else "units"
    random = "at(t):spl(x) + " + ("g + units" if field else "us(t):g")
    fit = MixedModel(fixed="y ~ t*x", random=random, residual=residual)
    out = fit.fit(data=trials).fit_result_
    v = dict(zip(out["variance_names"], out["variance"].ravel(), strict=True))
    t = np.array([int(name[1]) for name in trials["t"]])
    x, same = trials["x"], np.equal.outer(trials["g"], trials["g"])
    part = np.array([v[f"at(t, T{i}):spl(x)"] for i in range(3)])
    V = penalty(x, np.unique(x)) * np.equal.outer(t, t) * part[t]
    if field:
        V = V + same * v["g"] + v["units"] * np.eye(252)
        for i in range(3):
            block = v[f"t_T{i}!R"] * np.equal.outer(t, t) * (t == i)
            for axis in "cr":
                place = trials[axis].astype(int)
                gap = abs(np.subtract.outer(place, place))
                block = block * v[f"t_T{i}!{axis}!cor"] ** gap
            V = V + block
    else:
        G = np.array(
            [
                [v[f"t:g!t_T{max(i, j)}:T{min(i, j)}"] for i in range(3)]
                for j in range(3)
            ]
        )
        V = V + same * G[np.ix_(t, t)] + v["units!R"] * np.eye(252)
    X = np.eye(3)[t]
    X = np.c_[X, X * x[:, None]]
    assert_allclose(out["likelihood"], restricted(trials["y"], X, V), atol=1e-7)


def test_reload_and_extrapolation(trials: dict) -> None:
    """A saved model keeps the knots. The curve is straight beyond them."""
    model = MixedModel(fixed="y ~ t + x", random="g + spl(x) + dev(x)")
    fit = model.fit(data=trials)
    again = MixedModel.from_n4me(fit.to_n4me(allow_training_rows=True))
    asked = {"classify": "x", "covariates": {"x": [-4.0, -2, 0, 2.5, 13, 15, 17]}}
    here, there = (m.query("predict", **asked) for m in (fit, again))
    assert_allclose(there["mean"], here["mean"], rtol=0)
    assert_allclose(there["std_error"], here["std_error"], rtol=0)
    smooth = MixedModel(fixed="y ~ t + x", random="g + spl(x)").fit(data=trials)
    mean = smooth.query("predict", **asked)["mean"].ravel()
    assert_allclose(mean[0] - mean[1], mean[1] - mean[2], rtol=1e-9)
    assert_allclose(mean[6] - mean[5], mean[5] - mean[4], rtol=1e-9)


def test_choice_of_the_knots(trials: dict) -> None:
    """Few values are the knots themselves, many give equally spaced ones."""
    x = trials["x"]
    X = np.c_[np.eye(3)[[int(name[1]) for name in trials["t"]]], x]
    given = {"covariates": {"knot.points.x": np.array([0.0, 3, 4, 9, 13])}}
    for random, knots, more in [
        ("spl(x)", np.unique(x), {}),
        ("spl(x, 6)", np.linspace(0, 13, 6), {}),
        ("spl(x)", given["covariates"]["knot.points.x"], given),
    ]:
        model = MixedModel(fixed="y ~ t + x", random=random)
        out = model.fit(data=trials, **more).fit_result_
        v = out["variance"].ravel()
        V = v[0] * penalty(x, knots) + v[1] * np.eye(len(x))
        value = restricted(trials["y"], X, V)
        assert_allclose(out["likelihood"], value, atol=1e-7)


def test_units_of_the_covariate_do_not_matter(trials: dict) -> None:
    model = MixedModel(fixed="y ~ t + x", random="spl(x) + spl(x):g")
    one = model.fit(data=trials).fit_result_
    other = {**trials, "x": trials["x"] * 1e-4 + 3}
    two = model.fit(data=other).fit_result_
    # Only the scale of the fixed slope enters the restricted likelihood.
    assert_allclose(two["likelihood"] - one["likelihood"], np.log(1e4), atol=1e-6)
    assert_allclose(two["variance"], one["variance"], rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize(
    ("fixed", "random", "message"),
    [
        ("y ~ spl(x)", "g", "random formula"),
        ("y ~ x", "spl(x, 2)", "3 knots"),
        ("y ~ t", "spl(t)", "numeric"),
        ("y ~ x", "us(t):spl(x)", "numeric basis"),
    ],
)
def test_refusals(trials: dict, fixed: str, random: str, message: str) -> None:
    with pytest.raises(N4MError, match=message):
        MixedModel(fixed=fixed, random=random).fit(data=trials)
