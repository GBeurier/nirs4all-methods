"""Mixed models with the sparse inverse of a pedigree against the full relationship."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import MixedModel, Pedigree
from numpy.testing import assert_allclose


@pytest.fixture(scope="module")
def herd() -> dict:
    rng = np.random.default_rng(4)
    animals = [f"a{i:03d}" for i in range(150)]
    mother = ["0"] * 20 + [animals[rng.integers(i // 2, i)] for i in range(20, 150)]
    father = ["0"] * 20 + [animals[rng.integers(i // 3)] for i in range(20, 150)]
    tree = Pedigree(inverse=True).run(
        factors={"id": animals, "mother": mother, "father": father}
    )
    u = np.linalg.cholesky(tree["relationship"]) @ rng.normal(size=150)
    i = rng.integers(30, 150, 320)
    pen, x = rng.integers(8, size=320), rng.normal(size=320)
    y = 50 + 2 * x + 3 * u[i] + rng.normal(size=8)[pen] + 2 * rng.normal(size=320)
    y[5] = np.nan
    data = {"y": y, "x": x, "animal": np.array(animals)[i], "pen": pen.astype(str)}
    return {"tree": tree, "data": data, "weight": rng.uniform(0.5, 2, 320)}


def both(herd: dict, random: str, **options) -> tuple[MixedModel, MixedModel]:
    tree, fits = herd["tree"], []
    for inputs in (
        {"kernels": {"A": (tree["ids"], tree["relationship"])}},
        {"precisions": {"A": (tree["ids"], tree["inverse"])}},
    ):
        model = MixedModel(fixed="y ~ x", random=random, **options)
        fits.append(
            model.fit(data=herd["data"], sample_weight=herd["weight"], **inputs)
        )
    return tuple(fits)


@pytest.mark.parametrize(
    ("random", "options"),
    [
        ("vm(animal, A)", {}),
        ("vm(animal, A) + ide(animal) + pen", {}),
        ("vm(animal, A) + pen", {"residual": "~ dsum(~ units | pen)"}),
        ("vm(animal, A):idv(pen)", {}),
        ("vm(animal, A) + diag(pen):id(animal)", {}),
        ("vm(animal, A)", {"reml": False}),
        ("us(pol(x)):vm(animal, A)", {}),
    ],
)
def test_same_as_the_relationship(herd: dict, random: str, options: dict) -> None:
    dense, sparse = both(herd, random, **options)
    a, b = dense.fit_result_, sparse.fit_result_
    assert a["variance_names"] == b["variance_names"]
    assert a["random_names"] == b["random_names"]
    assert_allclose(b["likelihood"], a["likelihood"], rtol=1e-10)
    for name in ("variance", "variance_se", "blue", "blup"):
        assert_allclose(b[name], a[name], rtol=1e-4, atol=1e-4)
    for classify in ("animal", "pen"):
        if classify in random:
            a, b = (f.query("predict", classify=classify) for f in (dense, sparse))
            assert a["levels"] == b["levels"]
            for name in ("mean", "std_error", "reliability", "sed"):
                assert_allclose(b[name], a[name], rtol=1e-4, atol=1e-4)


@pytest.fixture(scope="module")
def records(herd: dict) -> dict:
    """Two traits with lost values, and one trait measured at five places."""
    rng, tree = np.random.default_rng(9), herd["tree"]
    root = np.linalg.cholesky(tree["relationship"])
    u = root @ rng.normal(size=(150, 2)) @ np.linalg.cholesky([[3, 1.5], [1.5, 2]]).T
    i = rng.integers(150, size=300)
    y = u[i] + rng.normal(size=(300, 2)) @ [[2, -0.5], [0, 1.7]] + [10, 20]
    y[3, 0] = y[7, 1] = np.nan
    y[9] = np.nan
    place, j = rng.integers(5, size=400), rng.integers(150, size=400)
    shared = np.outer(root @ rng.normal(size=150), [1, 1.5, 0.7, 1.2, -0.5])
    value = (shared + 0.5 * root @ rng.normal(size=(150, 5)))[j, place]
    names = np.array(tree["ids"])
    return {
        "traits": {
            "y1": y[:, 0],
            "y2": 1000 * y[:, 1],
            "animal": names[i],
            "pen": rng.integers(6, size=300).astype(str),
        },
        "places": {
            "y": 2 * value + place + rng.normal(size=400) * (1 + place / 4),
            "animal": names[j],
            "place": place.astype(str),
            "x": rng.normal(size=400),
        },
    }


@pytest.mark.parametrize(
    ("random", "residual"),
    [
        ("us(trait):vm(animal, A)", "~ units:us(trait)"),
        ("diag(trait):vm(animal, A)", "~ units:us(trait)"),
        ("corgh(trait):vm(animal, A) + us(trait):id(pen)", "~ units:us(trait)"),
        ("us(place):vm(animal, A)", "~ units"),
        ("fa(place, 1):vm(animal, A)", "~ dsum(~ units | place)"),
        ("rr(place, 1):vm(animal, A)", "~ units"),
        ("corg(place):vm(animal, A)", "~ units"),
        ("us(pol(x)):vm(animal, A)", "~ units"),
    ],
)
def test_several_traits_or_places(
    herd: dict, records: dict, random: str, residual: str
) -> None:
    tree, traits = herd["tree"], "trait" in random
    data = records["traits" if traits else "places"]
    fixed = "cbind(y1, y2) ~ trait" if traits else "y ~ place"
    fits = [
        MixedModel(fixed=fixed, random=random, residual=residual).fit(
            data=data, **inputs
        )
        for inputs in (
            {"kernels": {"A": (tree["ids"], tree["relationship"])}},
            {"precisions": {"A": (tree["ids"], tree["inverse"])}},
        )
    ]
    a, b = (f.fit_result_ for f in fits)
    assert b["solver"] == ["Sparse"]
    for name in ("variance_names", "random_names", "fixed_names"):
        assert a[name] == b[name]
    assert_allclose(b["likelihood"], a["likelihood"], rtol=1e-9)
    for name in ("variance", "variance_se", "blue", "blup"):
        size = np.nanmax(abs(a[name]))
        assert_allclose(b[name] / size, a[name] / size, rtol=0, atol=2e-5)
    again = MixedModel.from_n4me(fits[1].to_n4me(allow_training_rows=True))
    classify = "trait:animal" if traits else "animal"
    a, b, c = (f.query("predict", classify=classify) for f in (*fits, again))
    for name in ("mean", "std_error"):
        assert_allclose(b[name], a[name], rtol=2e-5, atol=2e-5 * np.nanmax(a[name]))
        assert_allclose(c[name], b[name], rtol=0, atol=0)


def test_save_and_reload(herd: dict) -> None:
    sparse = both(herd, "vm(animal, A) + pen")[1]
    assert sparse.fit_result_["solver"] == ["Sparse"]
    again = MixedModel.from_n4me(sparse.to_n4me(allow_training_rows=True))
    rows = {"factors": {"animal": ["a000", "a149"], "pen": ["3", "new"]}}
    rows["covariates"] = {"x": [0.0, 1.0]}
    a, b = (f.query("predict", **rows) for f in (sparse, again))
    for name in ("mean", "pev", "reliability", "unseen"):
        assert_allclose(b[name], a[name], rtol=0, atol=0)
    assert list(a["unseen"].ravel()) == [0, 1]


def test_many_rows_together(herd: dict) -> None:
    """A large table uses the entries of the inverse, a small one solves each row."""
    rng = np.random.default_rng(5)
    fit = both(herd, "vm(animal, A) + ide(animal) + pen")[1]
    factors = {
        "animal": rng.choice(herd["tree"]["ids"], 400),
        "pen": rng.choice(["0", "3", "new", "other"], 400),
    }
    x = rng.normal(size=400) * 10
    every = fit.query("predict", factors=factors, covariates={"x": x})
    for start in range(0, 400, 100):
        part = slice(start, start + 100)
        few = fit.query(
            "predict",
            factors={k: v[part] for k, v in factors.items()},
            covariates={"x": x[part]},
        )
        for name in ("mean", "std_error", "pev", "reliability", "unseen"):
            assert_allclose(every[name][part], few[name], rtol=1e-9, atol=1e-12)


def test_refusals(herd: dict) -> None:
    tree, sparse = herd["tree"], both(herd, "vm(animal, A)")[1]
    with pytest.raises(N4MError, match="unseen level calf of animal"):
        sparse.query("predict", factors={"animal": ["calf"]}, covariates={"x": [0.0]})
    model = MixedModel(fixed="y ~ x", random="vm(animal, A)")
    ids, entries = tree["ids"], tree["inverse"]
    for changed, message in [
        (np.vstack([entries, entries[:1]]), "gives one pair twice"),
        (entries + [1, 0, 0], "does not point to one of its ids"),
        (entries * [1, 1, -1], "invalid kernel"),
    ]:
        with pytest.raises(N4MError, match=message):
            model.fit(data=herd["data"], precisions={"A": (ids, changed)})
    with pytest.raises(N4MError, match="missing kernel row"):
        model.fit(data=herd["data"], precisions={"A": (ids[:5], entries[:5])})
    with pytest.raises(N4MError, match="over memory_limit"):
        MixedModel(fixed="y ~ x", random="vm(animal, A)", memory_limit=1000).fit(
            data=herd["data"], precisions={"A": (ids, entries)}
        )


def test_scipy_matrix(herd: dict) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    ids, (i, j, v) = herd["tree"]["ids"], herd["tree"]["inverse"].T
    lower = sparse.coo_array((v, (i.astype(int), j.astype(int))), (150, 150))
    full = lower + sparse.tril(lower, -1).T
    fits = [
        MixedModel(fixed="y ~ x", random="vm(animal, A)").fit(
            data=herd["data"], precisions={"A": (ids, P)}
        )
        for P in (full.tocsc(), herd["tree"]["inverse"])
    ]
    a, b = (f.fit_result_["variance"] for f in fits)
    assert_allclose(a, b, rtol=1e-12)


def small(y, ids="aabbcc", inverse=None, dense=False, **options) -> MixedModel:
    """An intercept, one animal effect and repeated records."""
    levels = sorted(set(ids))
    inverse = np.eye(len(levels)) if inverse is None else inverse
    i, j = np.nonzero(np.tril(inverse))
    given = (
        {"kernels": {"A": (levels, np.linalg.inv(inverse))}}
        if dense
        else {"precisions": {"A": (levels, np.column_stack([i, j, inverse[i, j]]))}}
    )
    return MixedModel(random="vm(i, A)", **options).fit(
        y=np.array(y, float), data={"i": np.array(list(ids))}, **given
    )


Y = np.array([1.0, 2, 4, 5, 8, 9])


@pytest.mark.parametrize("dense", [False, True])
def test_highest_of_two_maxima(dense: bool) -> None:
    """The likelihood has a lower maximum without animal variance."""
    A = np.diag([1.0, 1, 1, 1.5])
    A[2, 3] = A[3, 2] = 1
    y = [0.35, 0.49, -0.52, 1.88, 0.42, 0.53]
    fit = small(y, "abcdab", np.linalg.inv(A), dense)
    # Independent profile over the variance ratio of five error contrasts.
    assert_allclose(fit.fit_result_["likelihood"], -3.6650808009849, rtol=1e-9)
    assert_allclose(
        fit.fit_result_["variance"].ravel(), [4.0393615, 0.0016275244], rtol=1e-6
    )


@pytest.mark.parametrize("dense", [False, True])
def test_identifiable_or_refused(dense: bool) -> None:
    # Mean squares of 9 between and 0.5 within two animals of two records.
    fit = small([1, 2, 4, 5], "aabb", dense=dense)
    assert_allclose(fit.fit_result_["variance"].ravel(), [4.25, 0.5], rtol=1e-6)
    with pytest.raises(N4MError, match="not identifiable"):
        small(Y, dense=dense, fixed="i", lower=[0, 1], upper=[100, 1], start=[2, 1])


def test_variance_of_zero_in_any_unit() -> None:
    for dense in (False, True):
        fit = small(Y * 1e12, dense=dense, lower=[0, 1], upper=[0, 1])
        assert_allclose(fit.fit_result_["likelihood"], -61 / 24 * 1e25, rtol=1e-12)
        assert_allclose(fit.fit_result_["score"][0], 148 / 3 * 1e24, rtol=1e-12)
        assert_allclose(fit.query("predict", classify="i")["pev"], 1 / 6, rtol=1e-12)


@pytest.mark.parametrize("dense", [False, True])
def test_small_differences_keep_their_digits(dense: bool) -> None:
    y = 1e16 + np.array([0.0, 2, 4, 6, 8, 12])
    shifted = small(y, dense=dense, lower=[1, 4], upper=[1, 4])
    out = shifted.query("contrast", classify="i")
    assert_allclose(out["differences"][0], [0, -4 / 3, -3], rtol=1e-12)
    tiny = small(Y, dense=dense, lower=[1e-18, 1], upper=[1e-18, 1])
    sed = tiny.query("contrast", classify="i")["sed"]
    assert_allclose(sed[0, 1], np.sqrt(2e-18), rtol=1e-12)


def test_same_error_alone_and_together() -> None:
    fit = small(Y, lower=[1e10, 1], upper=[1e10, 1])
    for rows in (1, 200):
        pev = fit.query("predict", factors={"i": ["a"] * rows})["pev"]
        assert_allclose(pev, 0.5, rtol=1e-9)


@pytest.mark.parametrize("reml", [False, True])
def test_singular_inverse(reml: bool) -> None:
    fixed = {"lower": [1, 1], "upper": [1, 1], "reml": reml}
    for inverse in (np.ones((2, 2)), np.full((2, 2), 2.0)):
        with pytest.raises(N4MError, match="positive definite"):
            small([1, 2, 4, 5], "aabb", inverse, **fixed)


def test_sparse_matrix_by_either_triangle() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    P = np.eye(3)
    P[0, 1] = P[1, 0] = 0.8

    def fit(matrix) -> float:
        model = MixedModel(random="vm(i, A)", lower=[1, 0.5], upper=[1, 0.5])
        data = {"i": np.array(list("aabbcc"))}
        model.fit(y=Y, data=data, precisions={"A": (list("abc"), matrix)})
        return model.fit_result_["likelihood"]

    expected = small(Y, inverse=P, dense=True, lower=[1, 0.5], upper=[1, 0.5])
    for part in (P, np.tril(P), np.triu(P)):
        assert_allclose(
            fit(sparse.csr_array(part)), expected.fit_result_["likelihood"], rtol=1e-12
        )
    for wrong, message in (
        (np.triu(P) + np.tril(P, -1) / 2, "symmetric"),
        (P[:2], "square"),
    ):
        with pytest.raises(ValueError, match=message):
            fit(sparse.csr_array(wrong))


def test_memory_limit_before_the_work(herd: dict) -> None:
    for reml in (False, True):
        with pytest.raises(N4MError, match="memory_limit"):
            both(herd, "vm(animal, A)", reml=reml, memory_limit=50_000)


def test_traits_in_very_different_units(herd: dict, records: dict) -> None:
    """Grams beside tonnes, with a mean and a contrast as fixed effects."""
    tree, model = herd["tree"], {"fixed": "cbind(y1, y2) ~ trait"}
    model |= {"random": "us(trait):vm(animal, A)", "residual": "units:us(trait)"}
    inputs = {"precisions": {"A": (tree["ids"], tree["inverse"])}}
    fits = []
    for unit in (1, 1e4):
        data = {**records["traits"], "y2": records["traits"]["y2"] * unit}
        fit = MixedModel(**model).fit(data=data, **inputs)
        table = fit.query("predict", classify="trait:animal")
        scale = np.where([name.startswith("y2") for name in table["levels"]], unit, 1)
        error = table["std_error"].ravel() / scale
        fits.append((fit.fit_result_["likelihood"], error, table["reliability"]))
    lost = np.isfinite(records["traits"]["y2"]).sum() - 1
    assert_allclose(fits[1][0] + lost * np.log(1e4), fits[0][0], atol=1e-5)
    assert_allclose(fits[1][1], fits[0][1], rtol=1e-6)
    assert_allclose(fits[1][2], fits[0][2], rtol=1e-6)


def test_reliability_without_genetic_variance(herd: dict, records: dict) -> None:
    """A place where the animals do not differ has no reliability."""
    tree, held = herd["tree"], [0, 0, 1, 0.75]
    data = records["places"]
    data = {**data, "place": np.where(data["place"] == data["place"][0], "0", "1")}
    for inputs in (
        {"kernels": {"A": (tree["ids"], tree["relationship"])}},
        {"precisions": {"A": (tree["ids"], tree["inverse"])}},
    ):
        model = MixedModel(
            fixed="y ~ place",
            random="us(place):vm(animal, A)",
            lower=held,
            upper=held,
        )
        table = model.fit(data=data, **inputs).query("predict", classify="place:animal")
        none = np.array([name.startswith("0") for name in table["levels"]])
        assert np.isnan(table["reliability"].ravel()[none]).all()
        assert np.isfinite(table["reliability"].ravel()[~none]).all()


def test_levels_that_a_relationship_adds(herd: dict, records: dict) -> None:
    """An earlier term on the same factor has the animals without records too."""
    tree, found = herd["tree"], []
    for random in (
        "animal + us(place):vm(animal, A)",
        "us(place):vm(animal, A) + animal",
    ):
        model = MixedModel(fixed="y ~ place", random=random).fit(
            data=records["places"],
            precisions={"A": (tree["ids"], tree["inverse"])},
        )
        again = MixedModel.from_n4me(model.to_n4me(allow_training_rows=True))
        table = again.query("predict", classify="animal")
        found.append(dict(zip(table["levels"], table["mean"].ravel())))
    assert len(found[0]) == 150
    for name, value in found[0].items():
        assert_allclose(found[1][name], value, rtol=1e-6)


def test_memory_of_many_trials() -> None:
    """A thousand residual variances, and a limit that holds before the products."""
    rng = np.random.default_rng(3)
    size = 1000
    trial = np.repeat(np.arange(size), 4)
    data = {
        "y": rng.normal(size=4 * size),
        "g": rng.integers(10, size=4 * size).astype(str),
        "place": (trial % 2).astype(str),
        "trial": trial.astype(str),
    }
    held = np.r_[1, 0.2, 1, np.ones(size)]
    inputs = {"data": data, "precisions": {"A": (list("0123456789"), EYE)}}
    model = {"fixed": "y ~ place", "random": "us(place):vm(g, A)"}
    model |= {"residual": "~ dsum(~ units | trial)", "lower": held, "upper": held}
    out = MixedModel(**model).fit(**inputs).fit_result_
    assert out["required_bytes"] < 300e6
    with pytest.raises(N4MError, match="over memory_limit"):
        MixedModel(**model, memory_limit=1_000_000).fit(**inputs)


EYE = np.c_[np.arange(10), np.arange(10), np.ones(10)]
