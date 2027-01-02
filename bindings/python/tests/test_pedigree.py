"""Pedigree and single-step relationships against enumerated genes and dense algebra."""

from itertools import product

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import MixedModel, Pedigree, SingleStep
from numpy.testing import assert_allclose, assert_array_equal


def close(actual: np.ndarray, expected: np.ndarray) -> None:
    assert_allclose(actual, expected, rtol=0, atol=1e-12)


def run(rows: list[tuple], **options) -> dict:
    """Rows are (id, mother, father) or (id, mother, father, selfed generations)."""
    ids, mother, father = ([r[k] for r in rows] for k in range(3))
    inputs = {"factors": {"id": ids, "mother": mother, "father": father}}
    if any(len(r) > 3 for r in rows):
        selfed = np.array([r[3] if len(r) > 3 else 0 for r in rows], float)
        inputs["covariates"] = {"selfed": selfed}
    return Pedigree(**options).run(**inputs)


def genes(steps: list[tuple[str, str, str]], names: list[str]) -> np.ndarray:
    """Average identity of two genes over every possible transmission.

    A step names an individual and its parents, or "double" as father for a
    doubled gamete of the mother.
    """
    founders = (
        {p for _, m, f in steps for p in (m, f)} - {s[0] for s in steps} - {"double"}
    )
    label = {name: (2 * k, 2 * k + 1) for k, name in enumerate(sorted(founders))}
    draws = [2 if f != "double" else 1 for _, _, f in steps]
    total = np.zeros((len(names), len(names)))
    for bits in product((0, 1), repeat=sum(draws)):
        pair = dict(label)
        bits = iter(bits)
        for name, mother, father in steps:
            first = pair[mother][next(bits)]
            pair[name] = (
                first,
                first if father == "double" else pair[father][next(bits)],
            )
        alleles = np.array([pair[name] for name in names])
        total += (alleles[:, None, :, None] == alleles[None, :, None, :]).sum(
            (2, 3)
        ) / 2
    return total / 2 ** sum(draws)


def test_identity_by_descent() -> None:
    rows = [
        ("line", "back", "half", np.inf),
        ("half", "f1", "c"),
        ("a", "0", "NA"),
        ("f1", "a", "b"),
        ("back", "f1", "a", 1),
        ("self", "f1", "f1"),
    ]
    out = run(rows)
    assert out["ids"] == ["line", "half", "a", "f1", "back", "self", "c", "b"]
    steps = [
        ("f1", "a", "b"),
        ("half", "f1", "c"),
        ("cross", "f1", "a"),
        ("back", "cross", "cross"),
        ("self", "f1", "f1"),
        ("plant", "back", "half"),
        ("line", "plant", "double"),
    ]
    expected = genes(steps, out["ids"])
    close(out["relationship"], expected)
    close(out["inbreeding"][:, 0], np.diag(expected) - 1)
    # Any order of the rows gives the same relationships.
    again = run(rows[::-1])
    order = [again["ids"].index(k) for k in out["ids"]]
    assert_array_equal(again["relationship"][np.ix_(order, order)], out["relationship"])


def test_selfing_and_founders() -> None:
    generations = [run([("x", "a", "b", n)])["inbreeding"][0, 0] for n in range(4)]
    close(generations, [0, 0.5, 0.75, 0.875])
    out = run([("a", "0", "0"), ("b", "0", "0", 1), ("x", "a", "b")], inbreeding=0.2)
    close(out["inbreeding"][:, 0], [0.2, 0.6, 0])
    # A known mother is the father too with probability s.
    s = 0.3
    rows = [("a", "0", "0"), ("x", "a", "0"), ("y", "x", "0")]
    selfed = run([("x", "a", "a"), ("o", "a", "p")])["relationship"]
    out = run(rows, selfing=s)
    A = out["relationship"]
    close(A[0, 1], s * 1 + (1 - s) * 0.5)
    close(A[1, 1], s * selfed[0, 0] + (1 - s) * selfed[1, 1])
    close(A[2, 2], 1 + s * A[1, 1] / 2)
    close(A[2, :2], (1 + s) / 2 * A[1, :2])
    dams = [
        ("s", "0", "0"),
        ("t", "0", "0"),
        ("d", "s", "0"),
        ("x", "t", "d"),
        ("z", "s", "0"),
    ]
    sires = [("s", "0", "0"), ("t", "0", "0"), ("x", "s", "t"), ("z", "s", "0")]
    full = run([*dams[:4], ("e", "s", "0"), ("z", "0", "e")])
    keep = [full["ids"].index(k) for k in "stxz"]
    part = run(sires, maternal_grandsire=True)
    close(part["relationship"], full["relationship"][np.ix_(keep, keep)])


def random_pedigree(rng: np.random.Generator, n: int) -> list[tuple]:
    rows = [(f"i{i}", "0", "0") for i in range(6)]
    for i in range(6, n):
        mother, father = (f"i{k}" for k in rng.integers(i, size=2))
        rows.append((f"i{i}", mother, father if i % 5 else "0", i % 3))
    return rows


def test_inverse() -> None:
    rng = np.random.default_rng(2)
    out = run(random_pedigree(rng, 60), selfing=0.1, inverse=True)
    inverse = np.zeros((60, 60))
    i, j, entries = out["inverse"].T
    inverse[i.astype(int), j.astype(int)] = entries
    assert_array_equal(inverse, np.tril(inverse))
    inverse += np.tril(inverse, -1).T
    assert_allclose(inverse @ out["relationship"], np.eye(60), atol=1e-10)
    clone = [("l", "a", "b", np.inf), ("same", "l", "l")]
    close(run(clone)["mendelian"][1], 0)
    with pytest.raises(N4MError, match="same is genetically identical"):
        run(clone, inverse=True)


def test_inverse_without_the_relationship() -> None:
    rng = np.random.default_rng(3)
    grandsire = [(i, m, f) for i, m, f, *_ in random_pedigree(rng, 80)]
    for rows, options in [
        (random_pedigree(rng, 200), {"selfing": 0.1, "inbreeding": 0.2}),
        (random_pedigree(rng, 200)[::-1], {}),
        (grandsire, {"maternal_grandsire": True}),
    ]:
        full = run(rows, inverse=True, **options)
        out = run(rows, inverse=True, relationship=False, **options)
        assert "relationship" not in out and out["ids"] == full["ids"]
        for name in ("inbreeding", "mendelian", "inverse"):
            assert_allclose(out[name], full[name], rtol=1e-11, atol=1e-13)
    with pytest.raises(N4MError, match="relationship, inverse or both"):
        run(rows, relationship=False)


def test_old_inbred_lines() -> None:
    """Small differences between almost homozygous lines survive."""
    out = run([("x", "0", "0", 48), ("y", "x", "x")], inverse=True)
    close(out["mendelian"][1, 0] * 2.0**49, 1)
    close(out["inverse"][-1, 2] / 2.0**49, 1)
    # The doubled haploid, its offspring b and their cross c: the parts of the
    # entry (b, a) cancel and leave no zero in the sparse result.
    rows = [("a", "0", "0", np.inf), ("b", "a", "0"), ("c", "a", "b")]
    out = run(rows, inverse=True)
    pairs = set(map(tuple, out["inverse"][:, :2]))
    assert pairs == {(0, 0), (1, 1), (2, 0), (2, 1), (2, 2)}


def test_groups() -> None:
    rows = [("g1", "0", "0"), ("g2", "0", "0"), ("a", "g1", "g1"), ("b", "g1", "g2")]
    rows += [("x", "a", "b"), ("y", "x", "g2")]
    out = run(rows, groups=2)
    assert out["groups"] == ["g1", "g2"]
    assert out["ids"] == ["a", "b", "x", "y"]
    close(out["contributions"], [[1, 0], [0.5, 0.5], [0.75, 0.25], [0.375, 0.625]])
    plain = [
        (i, *("0" if p[0] == "g" else p for p in parents)) for i, *parents in rows[2:]
    ]
    close(out["relationship"], run(plain)["relationship"])
    with pytest.raises(N4MError, match="invalid pedigree at x"):
        run([*rows[:3], ("x", "a", "0")], groups=2)


def test_pedigree_refused() -> None:
    with pytest.raises(N4MError, match="invalid pedigree at b"):
        run([("a", "0", "0"), ("b", "c", "a"), ("c", "b", "a")])
    with pytest.raises(N4MError, match="duplicate id a"):
        run([("a", "0", "0"), ("a", "0", "0")])
    with pytest.raises(N4MError, match="selfed"):
        run([("a", "0", "0", -1)])


@pytest.mark.parametrize("tau, omega", [(1, 1), (1.4, 0.7)])
def test_single_step(tau: float, omega: float) -> None:
    rng = np.random.default_rng(4)
    tree = run(random_pedigree(rng, 30))
    A, ids = tree["relationship"], np.array(tree["ids"])
    k = np.array([20, 7, 11, 29, 3, 14, 25])
    M = rng.normal(size=(7, 20))
    G = M @ M.T / 20
    out = SingleStep(weight=0.1, tau=tau, omega=omega).run(
        kernels={"A": (ids, A), "G": (ids[k], G)}
    )
    A22 = A[np.ix_(k, k)]
    spread = [np.trace(K) / 7 - K.mean() for K in (A22, G)]
    slope = spread[0] / spread[1]
    joint = 0.9 * (A22.mean() + slope * (G - G.mean())) + 0.1 * A22
    change = np.zeros_like(A)
    change[np.ix_(k, k)] = tau * np.linalg.inv(joint) - omega * np.linalg.inv(A22)
    H = np.linalg.inv(np.linalg.inv(A) + change)
    assert_allclose(out["relationship"], H, atol=1e-10)
    assert out["ids"] == list(ids)
    same = SingleStep(weight=0, align=False).run(
        kernels={"A": (ids, A), "G": (ids[k], A22)}
    )
    close(same["relationship"], A)


@pytest.mark.parametrize(("tau", "omega"), [(1, 1), (0.8, 0.6), (0, 0)])
def test_single_step_of_the_sparse_inverse(tau: float, omega: float) -> None:
    """The inverse of the combined relationship, which a mixed model takes as it is."""
    rng = np.random.default_rng(8)
    tree = run(random_pedigree(rng, 40), inverse=True)
    ids = np.array(tree["ids"])
    k = np.array([33, 7, 11, 29, 3, 14, 25])
    M = rng.normal(size=(7, 20))
    kernels = {"G": (ids[k], M @ M.T / 20)}
    method = SingleStep(weight=0.1, tau=tau, omega=omega)
    whole = method.run(kernels={"A": (ids, tree["relationship"]), **kernels})
    sparse = method.run(precisions={"A": (ids, tree["inverse"])}, kernels=kernels)
    assert sparse["ids"] == whole["ids"]
    assert "relationship" not in sparse
    i, j = sparse["inverse"][:, :2].astype(int).T
    assert np.all(np.diff(i * 40 + j) > 0)
    P = np.zeros((40, 40))
    P[i, j] = P[j, i] = sparse["inverse"][:, 2]
    assert_allclose(np.linalg.inv(P), whole["relationship"], atol=1e-10)
    g = ids[rng.integers(40, size=90)]
    y = rng.normal(size=90)
    means = [
        MixedModel(random="vm(g,H)", lower=[1, 0.5], upper=[1, 0.5])
        .fit(y=y, data={"g": g}, **inputs)
        .query("predict", classify="g")["mean"]
        for inputs in (
            {"kernels": {"H": (ids, whole["relationship"])}},
            {"precisions": {"H": (ids, sparse["inverse"])}},
        )
    ]
    assert_allclose(means[0], means[1], atol=1e-9)


def test_relationship_enters_a_mixed_model() -> None:
    out = run(
        [("a", "0", "0"), ("b", "0", "0"), ("x", "a", "b"), ("y", "a", "b", np.inf)]
    )
    g = np.array(list("abxy") * 4)
    y = np.random.default_rng(1).normal(size=16)
    fixed = [1.0, 0.5]
    model = MixedModel(random="vm(g,A)", lower=fixed, upper=fixed).fit(
        y=y, data={"g": g}, kernels={"A": (out["ids"], out["relationship"])}
    )
    Z = (g[:, None] == np.array(out["ids"])) * 1.0
    V = Z @ out["relationship"] @ Z.T + 0.5 * np.eye(16)
    one = np.ones(16)
    w = np.linalg.solve(V, one)
    mean = w @ y / w.sum()
    u = out["relationship"] @ Z.T @ np.linalg.solve(V, y - mean)
    found = model.query("predict", classify="g")
    assert_allclose(found["mean"].ravel(), mean + u, atol=1e-10)


def test_single_step_refused() -> None:
    A = np.eye(3)
    ids = list("abc")
    with pytest.raises(N4MError, match="d is not in A"):
        SingleStep().run(kernels={"A": (ids, A), "G": (["a", "d"], np.eye(2))})
    with pytest.raises(N4MError, match="singular"):
        SingleStep(align=False).run(
            kernels={"A": (ids, np.ones((3, 3))), "G": (ids[:2], np.eye(2))}
        )
    clones = run([("a", "0", "0", np.inf), ("b", "a", "a"), ("c", "0", "0")])
    with pytest.raises(N4MError, match="singular"):
        SingleStep().run(
            kernels={"A": (ids, clones["relationship"]), "G": (ids, np.eye(3))}
        )
    entries = np.array([[0.0, 0, 1], [1, 0, 2], [1, 1, 1], [2, 2, 1]])
    with pytest.raises(N4MError, match="sparse inverse A is not positive definite"):
        SingleStep().run(
            precisions={"A": (ids, entries)}, kernels={"G": (ids[:2], np.eye(2))}
        )
    # Alignment can take more from G than its smallest eigenvalue.
    G = np.array([[2.0, 4.0], [4.0, 10.0]]) / 3
    with pytest.raises(N4MError, match="not positive definite.*align"):
        SingleStep().run(kernels={"A": (ids, A), "G": (ids[:2], G)})
    pedigree = SingleStep(tau=0, omega=0, align=False).run(
        kernels={"A": (ids, A), "G": (ids[:2], G)}
    )
    close(pedigree["relationship"], A)
    with pytest.raises(N4MError, match="align"):
        SingleStep().run(kernels={"A": (ids, A), "G": (["a"], np.eye(1))})
