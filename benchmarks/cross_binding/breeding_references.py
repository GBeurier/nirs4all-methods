"""Small labelled trials and independent stock comparisons for the CLI campaign."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = (375, 376)
MIXED = ("r-lme4-mixed", "r-nlme-mixed", "r-sommer-mixed")
STRUCTURED = {
    "r-lme4-correlated",
    "r-nlme-network",
    "r-sommer-network",
    "numpy-mixed-network",
    "numpy-mixed-traits",
}
LIKELIHOOD = {
    "numpy-mixed-slopes",
    "numpy-mixed-network",
    "numpy-mixed-traits",
    "numpy-mixed-field",
}
PROFILES = {
    *STRUCTURED,
    *MIXED,
    "numpy-mixed-slopes",
    "r-sommer-animal",
    "r-nlme-field",
    "r-mgcv-spline",
    "numpy-mixed-field",
    "r-sommer-hybrid",
    "numpy-hybrid-dense",
    "r-sommer-diallel",
    "numpy-diallel-dense",
    "numpy-two-stage-joint",
    "python-inbred-enumeration",
    "numpy-parent-enumeration",
    "scipy-candidate-rank",
    "scipy-panel-jaccard",
    "r-aghmatrix-pedigree",
    "r-aghmatrix-singlestep",
}


def design(ref: str, seed: int) -> tuple[dict, dict, dict]:
    """Return constructor, fit/run and query arguments, including the factor dictionaries."""
    rng = np.random.default_rng(seed)
    second = seed == 376
    if ref in STRUCTURED:
        g, t, _ = np.indices((30 if ref.startswith("r-") else 7, 3, 4)).reshape(3, -1)
        n = len(g)
        u = rng.normal(size=(g.max() + 1, 3))
        y = t * 0.5 + u[g, 0] + 0.7 * u[g, t] + rng.normal(0, 0.65, n)
        data = {"g": g.astype(str), "trial": t.astype(str)}
        if ref == "r-lme4-correlated":
            x = rng.normal(size=n)
            data = {"g": g.astype(str), "x": x}
            y = u[g, 0] + x * (u[g, 1] + 0.3 * u[g, 0]) + rng.normal(size=n)
            return (
                {"fixed": "x", "random": "str(~g+g:x,~us(2):id(g))", "reml": second},
                {"y": y, "data": data},
                {"data": data},
            )
        if ref.startswith("r-"):
            kind = (
                ("corgh" if second else "corv")
                if ref == "r-nlme-network"
                else ("diag" if second else "us")
            )
            return (
                {"fixed": "trial", "random": f"{kind}(trial):g"},
                {"y": y, "data": data},
                {"classify": "g"},
            )
        if ref == "numpy-mixed-traits":
            data.update(a=y, b=0.4 * y + rng.normal(size=n))
            theta = [1.6, 0.4, 1.1, 0.7, -0.2, 0.9]
            return (
                {
                    "fixed": "cbind(a,b)~trait+trait:trial",
                    "random": "us(trait):g",
                    "residual": "units:us(trait)",
                    "lower": theta,
                    "upper": theta,
                    "reml": second,
                },
                {"data": data},
                {"classify": "g:trait"},
            )
        theta = [0.8, 0.4, 0.7, 1.3, -0.6, 0.2, 0.6]
        return (
            {
                "fixed": "trial",
                "random": "fa(trial,1):vm(g,K)",
                "lower": theta,
                "upper": theta,
                "reml": second,
            },
            {
                "y": y,
                "data": data,
                "kernels": {
                    "K": (
                        list("6543210"),
                        0.5 ** abs(np.subtract.outer(np.arange(7), np.arange(7))),
                    )
                },
                "sample_weight": rng.uniform(0.5, 2, n),
            },
            {"classify": "g:trial"},
        )
    if ref in MIXED:
        g, t, _ = np.indices((12, 3, 3)).reshape(3, -1)
        y = 2 + t / 2 + rng.normal(size=12)[g] + rng.normal(0, 0.6, len(g))
        keep = np.arange(len(g)) % 7 != 2 if second else slice(None)
        factors = {"block": g[keep].astype(str), "treatment": t[keep].astype(str)}
        return (
            {"fixed": "treatment", "random": "block"},
            {"y": y[keep], "factors": factors},
            {"classify": "treatment"},
        )
    if ref == "r-sommer-animal":
        # Three generations of 20, a third of the animals without records.
        n, pen = 60, rng.integers(6, size=150)
        parents = np.zeros((2, n), int) - 1
        entries = np.zeros((n, n))
        u = rng.normal(size=n)
        for k in range(n):
            row = np.zeros(n)
            row[k] = 1
            if k >= 20:
                # A sire from the first half, a dam from the second: no inbreeding
                # before the third generation, where the variance is still 1/2.
                first = 20 * (k // 20 - 1)
                parents[:, k] = first + rng.integers(10), first + 10 + rng.integers(10)
                row[parents[:, k]] = -0.5
                u[k] = u[parents[:, k]].mean() + np.sqrt(0.5) * u[k]
            entries += np.outer(row, row) * (1 if k < 20 else 2)
        i, j = np.nonzero(np.tril(entries))
        animal = rng.choice(np.arange(n)[np.arange(n) % 3 != second], 150)
        y = 5 + 1.5 * u[animal] + 0.5 * rng.normal(size=6)[pen] + rng.normal(size=150)
        ids = [f"a{k}" for k in range(n)]
        return (
            {"fixed": "x", "random": "vm(animal,A)+pen"},
            {
                "y": y,
                "data": {
                    "animal": [ids[k] for k in animal],
                    "pen": pen.astype(str),
                    "x": rng.normal(size=150),
                },
                "precisions": {"A": (ids, np.column_stack([i, j, entries[i, j]]))},
            },
            {"classify": "animal"},
        )
    if ref in {"r-nlme-field", "numpy-mixed-field"}:
        # Plots of a field in random order, with holes and a skipped row.
        stock = ref.startswith("r-")
        rho = (0.0, 0.6) if stock else (0.3, 0.7)
        column, row = np.indices((14, 20) if stock else (6, 9)).reshape(2, -1)
        row += 2 * (row > 4)
        root = np.linalg.cholesky(between(rho, column, row))
        n, x = len(row), rng.normal(size=len(row))
        y = 4 + x / 2 + root @ rng.normal(size=n)
        g = rng.integers(8, size=n)
        keep = rng.permutation(n)[: n - n // (9 if second else 20)]
        data = {
            "g": g.astype(str),
            "x": x,
            "column": (column + 1).astype(str),
            "row": (row + 1).astype(str),
        }
        data = {k: v[keep] for k, v in data.items()}
        params = {"fixed": "x", "residual": "id(column):ar1(row)"}
        if not stock:
            v = [0.8, 0.4, 1.5, *rho] if second else [0.8, 1.5, *rho]
            params = {
                "fixed": "x",
                "random": "g+units" if second else "g",
                "residual": "ar1(column):ar1(row)",
                "lower": v,
                "upper": v,
            }
        query = {"data": {**data}}
        return params, {"y": y[keep], "data": data}, query
    if ref == "r-mgcv-spline":
        # A range of 9 keeps the unit of the bending variance of mgcv.
        sites = np.linspace(0, 9, 12 if second else 10)
        x = np.repeat(sites, 8)[rng.permutation(8 * len(sites))]
        y = np.sin(x / 2) + x / 5 + rng.normal(0, 0.4, len(x))
        keep = rng.permutation(len(x))[: len(x) - 5]
        keep = np.r_[keep, [np.argmin(x), np.argmax(x)]]
        return (
            {"fixed": "x", "random": "spl(x)"},
            {"y": y[keep], "data": {"x": x[keep]}},
            {"data": {"x": np.linspace(0, 9, 31)}},
        )
    if ref == "numpy-mixed-slopes":
        g = np.arange(63 if second else 66) % 6
        x = rng.normal(size=g.size)
        k = 0.6 ** abs(np.subtract.outer(np.arange(6), np.arange(6)))
        v = [1.5, 0.7]
        data = {"g": g.astype(str), "x": x}
        return (
            {
                "fixed": "x",
                "random": "vm(g,K):x",
                "lower": v,
                "upper": v,
                "reml": second,
            },
            {
                "y": x * g + rng.normal(size=g.size),
                "data": data,
                "sample_weight": rng.uniform(0.5, 2, g.size),
                "kernels": {"K": (list("543210"), k[::-1, ::-1])},
            },
            {"data": data},
        )
    if ref in {"r-sommer-hybrid", "numpy-hybrid-dense"}:
        a, b = 2.0 * rng.binomial(1, 0.45, (2, 8, 30))
        i, j, r = np.indices((8, 7, 4)).reshape(3, -1)
        x = np.c_[a[i], b[j]]
        y = (
            2
            + a[i, 0]
            + b[j, 1]
            + (a[i, 2] - 1) * (b[j, 3] - 1)
            + rng.normal(0, 0.7, len(i))
        )
        held = (i == j) & (i < 3)
        train = ~held
        if second:
            train &= np.arange(len(i)) % 5 != 2
        test = held & (r == 0)
        factors = {
            "mother": np.char.add("m", i.astype(str)),
            "father": np.char.add("f", j.astype(str)),
        }
        params = {} if ref == "r-sommer-hybrid" else {"variance": [1.5, 0.7, 0.3, 1.0]}
        return (
            params,
            {
                "X": x[train],
                "y": y[train],
                "factors": {k: v[train] for k, v in factors.items()},
            },
            {"X": x[test], "factors": {k: v[test] for k, v in factors.items()}},
        )
    if ref in {"r-sommer-diallel", "numpy-diallel-dense"}:
        stock = ref.startswith("r-")
        # Few loci allow every gamete of a heterozygous parent to be listed.
        a = (
            2.0 * rng.binomial(1, 0.5, (8, 40))
            if stock
            else rng.binomial(2, 0.5, (5, 6)) * 1.0
        )
        i, j, _ = np.indices((len(a), len(a), 3)).reshape(3, -1)
        keep = (i != j) | (second and not stock)
        i, j = i[keep], j[keep]
        u, v = rng.normal(size=(2, len(a)))
        pair = rng.normal(size=(len(a), len(a)))
        y = 2 + u[i] + u[j] + 0.8 * (v[i] - v[j]) + 0.5 * (pair + pair.T)[i, j]
        y += rng.normal(0, 0.7, len(i))
        held = (i == 1) & (j == 0)
        test = np.flatnonzero(held)[:1]
        factors = {
            "mother": np.char.add("p", i.astype(str)),
            "father": np.char.add("p", j.astype(str)),
        }
        x = np.c_[a[i], a[j]]
        params = {"pools": "shared"}
        if not (stock and second):
            params["reciprocal"] = "general" if stock else "full"
        train = {
            "X": x[~held],
            "y": y[~held],
            "factors": {k: v[~held] for k, v in factors.items()},
        }
        if not stock:
            params |= {"parents": "any", "variance": [1.5, 0.7, 0.4, 0.3, 1.0]}
            if not second:
                train["covariates"] = {
                    "plants": rng.integers(1, 6, len(y))[~held] * 1.0
                }
        return (
            params,
            train,
            {"X": x[test], "factors": {k: v[test] for k, v in factors.items()}},
        )
    if ref == "numpy-two-stage-joint":
        markers = rng.binomial(2, 0.5, (8, 20)).astype(float)
        i, t, b = np.indices((8, 3, 3)).reshape(3, -1)
        if second:
            keep = np.arange(len(i)) % 5 != 2
            i, t, b = i[keep], t[keep], b[keep]
        f = {"genotype": i.astype(str), "trial": t.astype(str), "block": b.astype(str)}
        return (
            {"fixed": "~trial", "stage_variance": [0.6, 1.0], "variance": [1.4]},
            {
                "X": markers[i],
                "y": rng.normal(size=len(i)) + t + markers[i, 0],
                "sample_weight": rng.uniform(0.25, 2, len(i)),
                "factors": f,
            },
            {"X": markers[i], "factors": {"trial": f["trial"]}},
        )
    if ref == "python-inbred-enumeration":
        x = np.array([[0, 1, 0], [1, 1, 2], [2, 1, 0]], float)
        mother, father = "aab", "xyy"
        if second:
            x = np.vstack([x, [1, 1, 2], [2, 0, 1]])
            mother, father = "aabbc", "xyyxx"
        return (
            {},
            {"X": x, "factors": {"mother": list(mother), "father": list(father)}},
            {},
        )
    if ref == "numpy-parent-enumeration":
        mother, father = list("abcdaabee"), list("bcdacabde")
        doses = dict(zip("abcde", rng.integers(3, size=(5, 6)), strict=True))
        calls = np.array(
            [
                rng.binomial(1, doses[a] / 2) + rng.binomial(1, doses[b] / 2)
                for a, b in zip(mother, father, strict=True)
            ]
        )
        params = {"error": 0.05, "inbreeding": 0.5} if second else {}
        factors = {"mother": mother, "father": father}
        return params, {"X": calls.astype(float), "factors": factors}, {}
    if ref == "scipy-candidate-rank":
        x = np.array([1, 2, 2, 0, 3, 1.0])
        f = {"id": list("dbacfe"), "group": list("ababab" if second else "aaabbb")}
        return {"cutoff": 2 if second else 1}, {"X": x[:, None], "factors": f}, {}
    if ref == "scipy-panel-jaccard":
        choices = [np.r_[a, b] for a, b in product(np.eye(2), repeat=2)]
        panels = np.array([choices[0], choices[3 if second else 1]])
        draws = np.array(list(product(choices, repeat=2))).reshape(-1, 4)
        # Match by chromosome in one design and by frequency in the other.
        f = {
            "chromosome": list("aaaa" if second else "aabb"),
            "maf_bin": list("1122" if second else "1111"),
        }
        return {"exhaustive": True}, {"X": panels, "factors": f, "X_target": draws}, {}
    if ref.startswith("r-aghmatrix-"):
        # Six founders, then crosses that include selfs and backcrosses.
        n = 24
        parents = [("0", "0")] * 6
        for i in range(6, n):
            pair = rng.integers(i, size=2)
            parents.append(tuple(f"i{k}" for k in (pair if i % 5 else pair[[0, 0]])))
        if second:
            parents[9] = (parents[9][0], "0")
        ids = [f"i{i}" for i in range(n)]
        if ref.endswith("pedigree"):
            order = rng.permutation(n)
            rows = [(ids[i], *parents[i]) for i in order]
            factors = zip(
                ("id", "mother", "father"), zip(*rows, strict=True), strict=True
            )
            return {}, {"factors": {k: list(v) for k, v in factors}}, {}
        # Gene drop of many loci, so that neither relationship is singular.
        steps = [[None if p == "0" else int(p[1:]) for p in pair] for pair in parents]
        genes = np.empty((n, 2, 4000))
        for i, pair in enumerate(steps):
            for side, p in enumerate(pair):
                new = rng.normal(size=4000)
                pick = rng.integers(2, size=4000)
                genes[i, side] = new if p is None else genes[p, pick, np.arange(4000)]
        value = genes.sum(1)
        A = np.array([[kinship(steps, i, j) for j in range(n)] for i in range(n)])
        typed = rng.permutation(np.r_[0:6, 11:n:3])
        G = value[typed] @ value[typed].T / 4000
        weights = {"tau": 1.4, "omega": 0.7} if second else {}
        return (
            {"weight": 0.0, "align": False, **weights},
            {"kernels": {"A": (ids, 2 * A), "G": ([ids[i] for i in typed], G)}},
            {},
        )
    raise KeyError(ref)


def kinship(parents: list, i: int | None, j: int | None) -> float:
    """Probability that random genes of two individuals are identical by descent."""
    if i is None or j is None:
        return 0.0
    if i < j:
        i, j = j, i
    mother, father = parents[i]
    if i == j:
        return (1 + kinship(parents, mother, father)) / 2
    return (kinship(parents, mother, j) + kinship(parents, father, j)) / 2


def between(rho: tuple, column: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Correlation of plots, a power of the distance along each axis."""
    a, b = (abs(np.subtract.outer(v, v)) for v in (column, row))
    return np.power(rho[0], a) * np.power(rho[1], b)


def native(model: Any, ref: str, inputs: dict, query: dict) -> dict:
    if not query:
        out = model.run(**inputs)
        if ref.startswith("r-aghmatrix-"):
            return {"relationship": out["relationship"]}
        if ref == "python-inbred-enumeration":
            f = inputs["factors"]
            pairs = zip(f["mother"], f["father"], strict=True)
            parents = list(dict.fromkeys(v for pair in pairs for v in pair))
            idx = [out["parents"].index(p) for p in parents]
            return {k: out[k][idx] for k in ("dose", "ambiguous", "inconsistent")}
        if ref == "numpy-parent-enumeration":
            keys = [f"probability_{k}" for k in range(3)]
            return {k: out[k] for k in (*keys, "call_error", "log_likelihood")}
        if ref == "scipy-candidate-rank":
            ids = inputs["factors"]["id"]
            return {
                "rank": out["rank"],
                "order": out["order"],
                "selected": [ids.index(i) for i in out["selected"]],
            }
        return {k: out[k] for k in ("inclusion", "mean", "null_means", "upper_tail")}
    fit = model.fit(**inputs).fit_result_
    q = model.query("predict", **query)
    if ref in STRUCTURED and ref.startswith("r-"):
        result = {"variance": fit["variance"]}
        if ref == "r-lme4-correlated":
            df = len(inputs["y"]) - fit["rank"]
            result.update(mean=q["mean"], likelihood_per_df=fit["likelihood"] / df)
        return result
    if ref in MIXED:
        if q["levels"] != list(dict.fromkeys(inputs["factors"]["treatment"])):
            raise ValueError("Treatment order differs from the reference grid")
        result = {"variance": fit["variance"]}
        if ref != "r-sommer-mixed":
            result.update(
                mean=q["mean"],
                std_error=q["std_error"],
                likelihood_per_df=fit["likelihood"] / (len(inputs["y"]) - fit["rank"]),
            )
        return result
    if ref == "r-mgcv-spline":
        return {"variance": fit["variance"], **{k: q[k] for k in ("mean", "std_error")}}
    if ref == "r-nlme-field":
        df = len(inputs["y"]) - fit["rank"]
        return {
            "variance": fit["variance"],
            "mean": q["mean"],
            "std_error": q["std_error"],
            "likelihood_per_df": fit["likelihood"] / df,
        }
    if ref == "r-sommer-animal":
        ids = inputs["precisions"]["A"][0]
        names = [f"vm(animal, A)!animal_{k}" for k in ids]
        where = [fit["random_names"].index(k) for k in names]
        return {"variance": fit["variance"], "animal": fit["blup"][where]}
    if ref in {"r-sommer-hybrid", "r-sommer-diallel"}:
        return {"variance": fit["variance"], "mean": q["mean"]}
    result = {"mean": q["mean"], "pev": q["pev"]}
    if ref == "numpy-two-stage-joint":
        if fit["trials"] != list("012") or fit["mean_genotype"] != list("01234567") * 3:
            raise ValueError("Stage-one cell order differs from the reference grid")
        result.update(
            stage_means=fit["stage_means"],
            stage_se=np.sqrt(fit["stage_covariance"].diagonal()),
        )
    if ref in LIKELIHOOD:
        result["likelihood"] = fit["likelihood"]
    return result


def relationship(x: np.ndarray) -> np.ndarray:
    p = x.mean(axis=0) / 2
    z = x - 2 * p
    return z @ z.T / (2 * p @ (1 - p))


def diallel_covariance(p: dict, inputs: dict, query: dict) -> np.ndarray:
    """Covariance of the crosses from marker and marker-pair effects, with all gametes."""
    first, second = np.hsplit(np.vstack([inputs["X"], query["X"]]), 2)
    f, q = inputs["factors"], query["factors"]
    labels = [*f["mother"], *q["mother"], *f["father"], *q["father"]]
    parents = np.vstack([first, second])[np.unique(labels, return_index=True)[1]]
    freq = parents.mean(axis=0) / 2
    scale = np.sqrt(2 * freq @ (1 - freq))

    def features(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        a, b = (a - 2 * freq) / scale, (b - 2 * freq) / scale
        pair = np.einsum("ij,ik->ijk", a, b)
        swap = pair.transpose(0, 2, 1)
        flat = [
            (pair + sign * swap).reshape(len(a), -1) / np.sqrt(2) for sign in (1, -1)
        ]
        return [a + b, flat[0], a - b, flat[1]]

    def gametes(dose: np.ndarray) -> np.ndarray:
        return np.array(list(product(*[(0, 2) if x == 1 else (x,) for x in dose])))

    variance = p["variance"][:-1]
    g = sum(v * z @ z.T for v, z in zip(variance, features(first, second), strict=True))
    for r, count in enumerate(inputs.get("covariates", {}).get("plants", ())):
        a, b = gametes(first[r]), gametes(second[r])
        i, j = np.indices((len(a), len(b))).reshape(2, -1)
        for v, z in zip(variance, features(a[i], b[j]), strict=True):
            g[r, r] += v * z.var(axis=0).sum() / count
    return g


def dense(ref: str, p: dict, inputs: dict, query: dict) -> dict:
    """Full plot covariance and GLS, independent of the native reductions and stage solver."""
    if ref == "numpy-mixed-traits":
        y = np.column_stack([inputs["data"][key] for key in ("a", "b")]).ravel()
    else:
        y = np.asarray(inputs["y"])
    n = len(y)
    f = inputs.get("factors", {})
    out = {}
    if ref in {"numpy-mixed-network", "numpy-mixed-traits"}:
        i, t = (np.asarray(inputs["data"][key], int) for key in ("g", "trial"))
        if ref == "numpy-mixed-network":
            v = p["lower"]
            ids, k = inputs["kernels"]["K"]
            index = [ids.index(str(j)) for j in range(7)]
            prior = np.kron(
                np.asarray(k)[np.ix_(index, index)],
                np.diag(v[:3]) + np.outer(v[3:6], v[3:6]),
            )
            z = np.eye(21)[3 * i + t]
            noise = np.diag(v[-1] / np.asarray(inputs["sample_weight"]))
            d = np.vstack([np.eye(3)[t], np.tile(np.eye(3), (7, 1))])
        else:
            a, b, c, e, f12, h = p["lower"]
            prior = np.kron(np.eye(7), [[a, b], [b, c]])
            z = np.kron(np.eye(7)[i], np.eye(2))
            noise = np.kron(np.eye(len(i)), [[e, f12], [f12, h]])
            d = np.vstack(
                [np.kron(np.eye(3)[t], np.eye(2)), np.tile(np.eye(2), (7, 3)) / 3]
            )
        all_z = np.vstack([z, np.eye(len(prior))])
        g = all_z @ prior @ all_z.T
        test = slice(n, None)
    elif ref == "numpy-hybrid-dense":
        pools = np.hsplit(np.vstack([inputs["X"], query["X"]]), 2)
        grams = []
        for key, x in zip(("mother", "father"), pools, strict=True):
            _, first, index = np.unique(
                f[key] + query["factors"][key], return_index=True, return_inverse=True
            )
            grams.append(relationship(x[first])[np.ix_(index, index)])
        a, b, c, e = p["variance"]
        u, v = grams
        g = a * u + b * v + c * u * v
        d = np.ones((len(g), 1))
        noise = e * np.eye(n)
        test = slice(n, None)
    elif ref == "numpy-diallel-dense":
        g = diallel_covariance(p, inputs, query)
        d = np.ones((len(g), 1))
        noise = p["variance"][-1] * np.eye(n)
        test = slice(n, None)
    elif ref == "numpy-two-stage-joint":
        i, t, b = (np.asarray(f[k], int) for k in ("genotype", "trial", "block"))
        markers = np.asarray(inputs["X"])[np.unique(i, return_index=True)[1]]
        g = p["variance"][0] * relationship(markers)[np.ix_(i, i)]
        d = np.eye(3)[t]
        block, residual = p["stage_variance"]
        noise = np.diag(
            residual / np.asarray(inputs["sample_weight"])
        ) + block * np.equal.outer(3 * t + b, 3 * t + b)
        # Trial-major cell BLUEs and their sampling variances before stage two.
        cells = np.eye(24)[8 * t + i]
        w = np.linalg.solve(noise, cells)
        cov = np.linalg.inv(cells.T @ w)
        out.update(stage_means=cov @ w.T @ y, stage_se=np.sqrt(cov.diagonal()))
        test = slice(None)
    elif ref == "numpy-mixed-field":
        data = inputs["data"]
        *v, one, two = p["lower"]
        label = np.asarray(data["g"])
        same = label[:, None] == label
        field = between(
            (one, two), *(np.asarray(data[k], int) for k in ("column", "row"))
        )
        noise = v[-1] * field + (v[1] if len(v) == 3 else 0) * np.eye(n)
        g = v[0] * same
        d = np.c_[np.ones(n), data["x"]]
        test = slice(None)
    else:
        ids, k = inputs["kernels"]["K"]
        i = [ids.index(label) for label in inputs["data"]["g"]]
        x = inputs["data"]["x"]
        g = p["lower"][0] * np.asarray(k)[np.ix_(i, i)] * np.outer(x, x)
        noise = np.diag(p["lower"][1] / np.asarray(inputs["sample_weight"]))
        d = np.c_[np.ones(n), x]
        test = slice(None)
    v = g[:n, :n] + noise
    inv = np.linalg.inv(v)
    design = d[:n]
    cov = np.linalg.inv(design.T @ inv @ design)
    beta = cov @ design.T @ inv @ y
    z = inv @ (y - design @ beta)
    cross = g[test, :n]
    h = d[test] - cross @ inv @ design
    out.update(
        mean=d[test] @ beta + cross @ z,
        pev=np.diag(g[test, test] - cross @ inv @ cross.T + h @ cov @ h.T),
    )
    if ref in LIKELIHOOD:
        reml = p.get("reml", True)
        ll = (
            (n - design.shape[1] * reml) * np.log(2 * np.pi)
            + np.linalg.slogdet(v)[1]
            + y @ z
        )
        out["likelihood"] = -0.5 * (ll - reml * np.linalg.slogdet(cov)[1])
    return out


def parent_enumeration(
    p: dict, inputs: dict, frequency: np.ndarray | None = None
) -> dict:
    """Sum over every combination of parental doses, with the alleles listed."""
    x = np.asarray(inputs["X"]).astype(int)
    f = inputs["factors"]
    error, inbreeding = p.get("error", 0.01), p.get("inbreeding", 0)
    pairs = zip(f["mother"], f["father"], strict=True)
    parents = list(dict.fromkeys(v for pair in pairs for v in pair))
    i, j = ([parents.index(v) for v in f[side]] for side in ("mother", "father"))
    alleles = np.array([[0, 0], [0, 1], [1, 1]])
    sums = alleles[:, None, :, None] + alleles[None, :, None, :]
    transmit = np.array([(sums == k).mean((2, 3)) for k in range(3)])
    states = np.array(list(product(range(3), repeat=len(parents))))
    true = transmit[x[:, :, None], states[:, i].T[:, None], states[:, j].T[:, None]]
    wrong = error / 2 * (1 - true)
    if frequency is None:
        frequency = x.mean(0) / 2
    het = 2 * frequency * (1 - frequency) * (1 - inbreeding)
    prior = np.array([1 - frequency - het / 2, het, frequency - het / 2])
    joint = prior[states].prod(1).T * (wrong + (1 - error) * true).prod(0)
    total = joint.sum(1)
    joint /= total[:, None]
    out = {f"probability_{k}": (states == k).T @ joint.T * 1.0 for k in range(3)}
    out["call_error"] = np.einsum(
        "ijs,js->ij", wrong / (wrong + (1 - error) * true), joint
    )
    return out | {"log_likelihood": np.log(total)}


def python_stock(ref: str, p: dict, inputs: dict, query: dict) -> dict:
    if ref == "numpy-parent-enumeration":
        return parent_enumeration(p, inputs)
    if ref.startswith("numpy-"):
        return dense(ref, p, inputs, query)
    x = np.asarray(inputs["X"])
    f = inputs["factors"]
    if ref == "python-inbred-enumeration":
        pairs = list(zip(f["mother"], f["father"], strict=True))
        parents = list(dict.fromkeys(v for pair in pairs for v in pair))
        calls = np.array(list(product((0, 1), repeat=len(parents))))
        hybrids = np.array(
            [calls[:, parents.index(a)] + calls[:, parents.index(b)] for a, b in pairs]
        )
        dose = np.full((len(parents), x.shape[1]), 3)
        ambiguous = np.zeros_like(dose)
        inconsistent = np.zeros_like(dose)
        for j in range(x.shape[1]):
            feasible = calls[np.all(hybrids == x[:, j, None], axis=0)]
            if not len(feasible):
                inconsistent[:, j] = 1
            else:
                fixed = feasible.min(0) == feasible.max(0)
                dose[fixed, j] = 2 * feasible[0, fixed]
                ambiguous[:, j] = ~fixed
        return {"dose": dose, "ambiguous": ambiguous, "inconsistent": inconsistent}
    if ref == "scipy-candidate-rank":
        from scipy.stats import rankdata

        groups = np.asarray(f["group"])
        rank = np.empty(len(groups), int)
        for group in np.unique(groups):
            keep = groups == group
            rank[keep] = rankdata(-x[keep, 0], method="min")
        order = sorted(
            np.flatnonzero(rank <= p["cutoff"]).tolist(),
            key=lambda i: (groups[i], rank[i], f["id"][i]),
        )
        return {"rank": rank, "order": order, "selected": order}
    from scipy.spatial.distance import jaccard

    draws = np.asarray(inputs["X_target"]).reshape(-1, *x.shape)
    null = np.array([1 - jaccard(a, b) for a, b in draws])
    mean = 1 - jaccard(*x)
    return {
        "inclusion": x.mean(0),
        "mean": mean,
        "null_means": null,
        "upper_tail": np.mean(null >= mean),
    }


def encode(request: dict) -> str:
    """Use one lossless representation for the fixture digest and stock process."""
    return json.dumps(
        request, sort_keys=True, allow_nan=False, default=np.ndarray.tolist
    )


def stock(spec: dict, request: str) -> dict:
    if spec["language"] == "R":
        script = Path(__file__).resolve().parents[2] / "parity/genomic/campaign.R"
        cmd = [os.getenv("N4M_RSCRIPT", "Rscript"), "--vanilla", script]
    else:
        cmd = [os.getenv("CAMPAIGN_PARTIAL_PYTHON", sys.executable), __file__]
    result = subprocess.check_output(
        [*cmd, spec["id"], spec["version"]], input=request, text=True, timeout=60
    )
    return json.loads(result)


if __name__ == "__main__":
    from importlib.metadata import version

    ref, pin = sys.argv[1:]
    package = ref.partition("-")[0]
    observed = platform.python_version() if package == "python" else version(package)
    if observed != pin:
        raise ValueError(f"{package} {pin} required, found {observed}")
    print(encode(python_stock(ref, **json.load(sys.stdin))))
