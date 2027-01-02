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
PROFILES = {
    *MIXED,
    "numpy-mixed-slopes",
    "r-sommer-hybrid",
    "numpy-hybrid-dense",
    "numpy-two-stage-joint",
    "python-inbred-enumeration",
    "scipy-candidate-rank",
    "scipy-panel-jaccard",
}


def design(ref: str, seed: int) -> tuple[dict, dict, dict]:
    """Return constructor, fit/run and query arguments, including the factor dictionaries."""
    rng = np.random.default_rng(seed)
    second = seed == 376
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
    raise KeyError(ref)


def native(model: Any, ref: str, inputs: dict, query: dict) -> dict:
    if not query:
        out = model.run(**inputs)
        if ref == "python-inbred-enumeration":
            f = inputs["factors"]
            pairs = zip(f["mother"], f["father"], strict=True)
            parents = list(dict.fromkeys(v for pair in pairs for v in pair))
            idx = [out["parents"].index(p) for p in parents]
            return {k: out[k][idx] for k in ("dose", "ambiguous", "inconsistent")}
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
    if ref == "r-sommer-hybrid":
        return {"variance": fit["variance"], "mean": q["mean"]}
    result = {"mean": q["mean"], "pev": q["pev"]}
    if ref == "numpy-two-stage-joint":
        if fit["trials"] != list("012") or fit["mean_genotype"] != list("01234567") * 3:
            raise ValueError("Stage-one cell order differs from the reference grid")
        result.update(
            stage_means=fit["stage_means"],
            stage_se=np.sqrt(fit["stage_covariance"].diagonal()),
        )
    if ref == "numpy-mixed-slopes":
        result["likelihood"] = fit["likelihood"]
    return result


def relationship(x: np.ndarray) -> np.ndarray:
    p = x.mean(axis=0) / 2
    z = x - 2 * p
    return z @ z.T / (2 * p @ (1 - p))


def dense(ref: str, p: dict, inputs: dict, query: dict) -> dict:
    """Full plot covariance and GLS, independent of the native reductions and stage solver."""
    y = np.asarray(inputs["y"])
    n = len(y)
    f = inputs.get("factors", {})
    out = {}
    if ref == "numpy-hybrid-dense":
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
    if ref == "numpy-mixed-slopes":
        ll = (n - 2 * p["reml"]) * np.log(2 * np.pi) + np.linalg.slogdet(v)[1] + y @ z
        out["likelihood"] = -0.5 * (ll - p["reml"] * np.linalg.slogdet(cov)[1])
    return out


def python_stock(ref: str, p: dict, inputs: dict, query: dict) -> dict:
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
