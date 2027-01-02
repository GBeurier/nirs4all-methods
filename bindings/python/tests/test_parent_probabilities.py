"""Parental dose probabilities against the sum over every combination of doses."""

from itertools import product

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import InbredParents, ParentProbabilities
from numpy.testing import assert_allclose, assert_array_equal


def transmission(x: int, a: int, b: int) -> float:
    """Probability of dose x, by listing the two alleles of each parent."""
    alleles = {0: (0, 0), 1: (0, 1), 2: (1, 1)}
    return np.mean([u + v == x for u in alleles[a] for v in alleles[b]])


def enumerate_doses(calls, mother, father, error, inbreeding) -> dict:
    parents = list(
        dict.fromkeys(k for pair in zip(mother, father, strict=True) for k in pair)
    )
    i, j = ([parents.index(k) for k in side] for side in (mother, father))
    states = list(product(range(3), repeat=len(parents)))
    probability = np.zeros((3, len(parents), calls.shape[1]))
    call_error = np.full(calls.shape, np.nan)
    likelihood = []
    for m, x in enumerate(calls.T):
        p = np.nanmean(x) / 2
        het = 2 * p * (1 - p) * (1 - inbreeding)
        prior = [1 - p - het / 2, het, p - het / 2]
        weights, wrong = [], []
        for doses in states:
            weight = np.prod([prior[g] for g in doses])
            errors = np.full(len(x), np.nan)
            for k in np.flatnonzero(~np.isnan(x)):
                t = transmission(x[k], doses[i[k]], doses[j[k]])
                mistake = error / 2 * (1 - t)
                errors[k] = mistake / (mistake + (1 - error) * t or 1)
                weight *= mistake + (1 - error) * t
            weights.append(weight)
            wrong.append(errors)
        total = np.sum(weights)
        likelihood.append(np.log(total))
        weights = np.array(weights) / total
        for g in range(3):
            probability[g, :, m] = weights @ (np.array(states) == g)
        call_error[:, m] = weights @ np.array(wrong)
    return {
        "parents": parents,
        "probability": probability,
        "call_error": call_error,
        "log_likelihood": likelihood,
    }


def compare(out: dict, expected: dict, tolerance: float = 1e-12) -> None:
    assert out["parents"] == expected["parents"]
    found = [out[f"probability_{g}"] for g in range(3)]
    assert_allclose(found, expected["probability"], rtol=0, atol=tolerance)
    assert_allclose(out["dose"], found[1] + 2 * found[2], atol=1e-15)
    assert_allclose(out["call_error"], expected["call_error"], rtol=0, atol=tolerance)


@pytest.mark.parametrize("error, inbreeding", [(0.01, 0), (0, 0.3), (0.2, 0.9)])
def test_enumeration(error: float, inbreeding: float) -> None:
    rng = np.random.default_rng(3)
    # A diallel with cycles, a self, and several plants of some crosses.
    mother = list("abcdaabeecf")
    father = list("bcdacabdeef")
    dose = dict(zip("abcdef", rng.integers(3, size=(6, 8)), strict=True))
    calls = np.array(
        [
            rng.binomial(1, dose[a] / 2) + rng.binomial(1, dose[b] / 2)
            for a, b in zip(mother, father, strict=True)
        ],
        float,
    )
    calls[rng.random(calls.shape) < 0.15] = np.nan
    out = ParentProbabilities(error=error, inbreeding=inbreeding).run(
        calls, factors={"mother": mother, "father": father}
    )
    expected = enumerate_doses(calls, mother, father, error, inbreeding)
    compare(out, expected)
    assert_allclose(
        out["log_likelihood"][:, 0], expected["log_likelihood"], rtol=0, atol=1e-11
    )
    assert not out["inconsistent"].any()


def test_propagation() -> None:
    rng = np.random.default_rng(5)
    # No cycle, so that the approximation is exact.
    mother, father = list("aabccd"), list("bcdefg")
    calls = rng.integers(3, size=(6, 10)).astype(float)
    f = {"mother": mother, "father": father}
    out = ParentProbabilities(approximate=True).run(calls, factors=f)
    compare(out, enumerate_doses(calls, mother, father, 0.01, 0), 1e-10)
    assert list(out["converged"]) == [1] * 10
    assert "log_likelihood" not in out


def test_factorial() -> None:
    """Heterozygous parents of a large factorial are recovered."""
    rng = np.random.default_rng(8)
    doses = rng.binomial(2, 0.4, (30, 40))
    i, j = np.indices((18, 12)).reshape(2, -1)
    j += 18
    calls = rng.binomial(1, doses[i] / 2) + rng.binomial(1, doses[j] / 2)
    f = {"mother": i.astype(str), "father": j.astype(str)}
    with pytest.raises(N4MError, match="limit is 12, set approximate"):
        ParentProbabilities().run(calls * 1.0, factors=f)
    out = ParentProbabilities(approximate=True).run(calls * 1.0, factors=f)
    assert all(out["converged"])
    order = np.array(out["parents"], int)
    # Two exact posteriors exist for a few loci, the rest is known.
    assert np.mean(np.abs(out["dose"] - doses[order]) < 0.1) > 0.97
    few = np.isin(j, range(18, 23))
    f = {k: v[few] for k, v in f.items()}
    exact = ParentProbabilities().run(calls[few] * 1.0, factors=f)
    near = ParentProbabilities(approximate=True).run(calls[few] * 1.0, factors=f)
    assert np.mean(np.abs(exact["dose"] - near["dose"])) < 0.05


def test_many_offspring() -> None:
    """Hundreds of parents crossed to one tester keep all probabilities."""
    rng = np.random.default_rng(6)
    n = 600
    x = rng.integers(3, size=(n, 1)).astype(float)
    f = {"mother": [f"m{i}" for i in range(n)], "father": ["t"] * n}
    out = ParentProbabilities().run(x, factors=f)
    # Given the tester, every mother has its own factor.
    p = x.mean() / 2
    prior = np.array([(1 - p) ** 2, 2 * p * (1 - p), p * p])
    t = np.array(
        [
            [[transmission(k, a, b) for b in range(3)] for a in range(3)]
            for k in range(3)
        ]
    )
    observe = 0.99 * t + 0.005 * (1 - t)
    own = np.einsum("a,kab->kb", prior, observe)[x[:, 0].astype(int)]
    log = np.log(prior) + np.log(own).sum(0)
    tester = np.exp(log - log.max())
    tester /= tester.sum()
    found = [out[f"probability_{g}"][out["parents"].index("t"), 0] for g in range(3)]
    assert_allclose(found, tester, atol=1e-11)
    total = log.max() + np.log(np.exp(log - log.max()).sum())
    assert_allclose(out["log_likelihood"][0, 0], total, rtol=1e-12)


def test_inbred_parents() -> None:
    """Without errors and heterozygosity the answer is the logical one."""
    rng = np.random.default_rng(1)
    mother, father = list("aabbcd"), list("xyxzyw")
    lines = dict(zip("abcdxyzw", 2 * rng.integers(2, size=(8, 30)), strict=True))
    calls = np.array(
        [(lines[a] + lines[b]) / 2 for a, b in zip(mother, father, strict=True)]
    )
    calls[0, :5] = 2 - calls[0, :5]
    calls[2, 3:9] = np.nan
    f = {"mother": mother, "father": father}
    logic = InbredParents().run(calls, factors=f)
    out = ParentProbabilities(error=0, inbreeding=1).run(calls, factors=f)
    assert_array_equal(out["inconsistent"], logic["inconsistent"])
    assert_array_equal(np.isnan(out["dose"]), logic["inconsistent"] == 1)
    known = logic["dose"] < 3
    assert_allclose(out["dose"][known], logic["dose"][known], atol=1e-14)
    known_ends = (out["dose"] == 0) | (out["dose"] == 2)
    open_ = (logic["ambiguous"] == 1) & known_ends
    # Only a marker with one allele everywhere is settled by its frequency.
    assert set(out["frequency"][np.nonzero(open_)[1], 0]) <= {0.0, 1.0}
    bad = np.isinf(out["log_likelihood"][:, 0])
    assert_array_equal(bad, logic["inconsistent"].any(0))


def test_extremes() -> None:
    f = {"mother": ["a"] * 5000, "father": ["b"] * 5000}
    calls = np.ones((5000, 2))
    calls[:, 1] = np.nan
    out = ParentProbabilities().run(calls, factors=f)
    # Thousands of heterozygous plants mean two opposite homozygous parents.
    assert_allclose(out["probability_0"][:, 0], 0.5, atol=1e-12)
    assert np.isnan(out["dose"][:, 1]).all() and np.isnan(out["frequency"][1, 0])
    with pytest.raises(N4MError, match="calls 0, 1, 2"):
        ParentProbabilities().run(calls + 0.5, factors=f)


@pytest.mark.parametrize("approximate", [False, True])
def test_order_of_plants(approximate: bool) -> None:
    """Opposite calls by the hundred cancel, in any order of the rows."""
    n = 400
    x = np.repeat([0.0, 2.0], n // 2)[:, None]
    f = {"mother": [f"m{i}" for i in range(n)], "father": ["t"] * n}
    model = ParentProbabilities(inbreeding=1, approximate=approximate)
    sorted_rows = model.run(x, factors=f)
    mixed = np.arange(n).reshape(2, -1).T.ravel()
    other = model.run(x[mixed], factors={k: np.array(v)[mixed] for k, v in f.items()})
    for out in (sorted_rows, other):
        assert_allclose(out["dose"][out["parents"].index("t"), 0], 1, atol=1e-10)
        assert not out["inconsistent"].any()
    assert_allclose(other["call_error"], sorted_rows["call_error"][mixed], atol=1e-10)
    if not approximate:
        # Two equally likely testers, each explaining one half of the calls.
        half = n / 2 * np.log(0.5 * 0.995 * 0.5 * 0.01)
        assert_allclose(
            [out["log_likelihood"][0, 0] for out in (sorted_rows, other)],
            half,
            rtol=1e-12,
        )


@pytest.mark.parametrize("approximate", [False, True])
def test_opposed_crosses(approximate: bool) -> None:
    n = 900
    f = {"mother": ["a"] * n + ["b"] * n, "father": ["b"] * n + ["c"] * n}
    x = np.repeat([0.0, 2.0], n)[:, None]
    out = ParentProbabilities(approximate=approximate).run(x, factors=f)
    # a and b show no allele, b and c only the allele: b must be heterozygous
    # and every second gamete of b an unlikely one.
    assert_allclose(out["dose"][:, 0], [0, 1, 2], atol=1e-12)
    if not approximate:
        likelihood = np.log(0.25 * 0.5 * 0.25) + 2 * n * np.log(0.99 / 2 + 0.005 / 2)
        assert_allclose(out["log_likelihood"][0, 0], likelihood, rtol=1e-12)


def test_limits_follow_the_calls() -> None:
    i, j = np.triu_indices(13, 1)
    f = {"mother": i.astype(str), "father": j.astype(str)}
    x = np.full((len(i), 1), np.nan)
    x[0] = 1
    out = ParentProbabilities().run(x, factors=f)
    pair = ParentProbabilities().run(x[:1], factors={"mother": ["0"], "father": ["1"]})
    assert_allclose(out["dose"][:2], pair["dose"], atol=1e-15)
    # Three inbred lines cannot all differ from each other.
    f = {"mother": list("abc"), "father": list("bca")}
    exact = ParentProbabilities(error=0, inbreeding=1).run(np.ones((3, 1)), factors=f)
    assert exact["inconsistent"].all()
    with pytest.raises(N4MError, match="approximate needs an error above 0"):
        ParentProbabilities(error=0, approximate=True).run(np.ones((3, 1)), factors=f)
