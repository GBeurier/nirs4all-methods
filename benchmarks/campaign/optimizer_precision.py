# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent ML/REML score roots for the balanced synthetic and reflectance fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np


def _balanced(x, labels):
    ids, counts = np.unique(labels, return_counts=True)
    if np.ptp(counts):
        raise ValueError("unbalanced factor")
    sums = mp.matrix(
        [
            [
                mp.fsum(x[i, j] for i in np.flatnonzero(labels == level))
                for j in range(x.cols)
            ]
            for level in ids
        ]
    )
    return len(ids), int(counts[0]), sums.T * sums / int(counts[0])


def _strata(x, y, groups):
    """Spectral subspaces of commuting balanced random-intercept factors."""
    data = mp.matrix(np.column_stack([x, y]).tolist())
    n = len(y)
    _, _, mean = _balanced(data, np.zeros(n))
    ng, g, a = _balanced(data, groups[:, 0])
    nh, h, b = _balanced(data, groups[:, 1])
    _, cells = np.unique(groups, axis=0, return_counts=True)
    if np.ptp(cells):
        raise ValueError("unbalanced cells")
    if len(cells) == ng * nh:  # orthogonal contrasts of crossed factors
        yield n - ng - nh + 1, (1, 0, 0), data.T * data - a - b + mean
        yield ng - 1, (1, g, 0), a - mean
        yield nh - 1, (1, 0, h), b - mean
        yield 1, (1, g, h), mean
    elif len(cells) == nh:  # each child belongs to one parent
        yield n - nh, (1, 0, 0), data.T * data - b
        yield nh - ng, (1, 0, h), b - a
        yield ng, (1, g, h), a
    else:
        raise ValueError("noncommuting design")


def mixed_equations(x, y, groups, reml):
    """Build the balanced-design variance score at the active decimal precision."""
    blocks = list(_strata(x, y, groups))
    p = x.shape[1]

    def evaluate(v, beta=None):
        pieces = [(rank, coef, gram, mp.fdot(coef, v)) for rank, coef, gram in blocks]
        info = sum((gram / weight for _, _, gram, weight in pieces), mp.zeros(p + 1))
        cov = info[:p, :p] ** -1
        if beta is None:
            beta = cov * info[:p, p]
        contrast = mp.matrix([*beta, -1])
        score = mp.zeros(3, 1)
        for rank, coef, gram, weight in pieces:
            residual = (contrast.T * gram * contrast)[0]
            term = residual - rank * weight
            if reml:
                term += mp.fdot(cov, gram[:p, :p])
            score += mp.matrix(coef) * (term / (2 * weight**2))
        return score, beta, cov

    return evaluate


def mixed(x, op, arms):
    """Check a variance score root and the signs on any active constraints."""
    groups = np.column_stack([c["values"] for c in op["group_columns"]])
    evaluate = mixed_equations(x, op["response"]["y"], groups, op["reml"])
    p = x.shape[1]
    # Seed from the published fit, requiring stationarity in every free direction.
    start = arms[1]["variances"].tolist()
    d = 2 if start[2] == 0 else 3

    def fun(*free):
        return evaluate([*free, *([0] * (3 - d))])[0][:d, :]

    v = [*mp.findroot(fun, tuple(start[:d])), *([0] * (3 - d))]
    score, beta, cov = evaluate(v)
    # Strictly negative eigenvalues of the score Jacobian
    # distinguish a local maximum from a saddle.
    curvature = -mp.jacobian(fun, v[:d])
    if (
        min(v[:d]) <= 0
        or max(map(abs, score[:d, :])) > mp.eps ** mp.mpf("0.75")
        or (d < 3 and score[2] >= 0)
        or min(mp.eigsy(curvature, eigvals_only=True)) <= 0
    ):
        raise ValueError("uncertified score root")
    for label, arm in zip(("Methods", "lme4"), arms, strict=True):
        observed = arm["variances"].tolist()
        s = evaluate(observed, mp.matrix(arm["beta"].tolist()))[0]
        kkt = max(
            abs(t) if value else max(t, 0) for t, value in zip(s, observed, strict=True)
        )
        if mp.mp.dps == 80:
            print(label, "KKT infinity norm", float(kkt), "last score", float(s[2]))
    return dict(
        variances=np.array(v, float),
        beta=np.array(beta.tolist(), float).ravel(),
        covariance=np.array(cov.tolist(), float),
        standard_errors=np.array([mp.sqrt(cov[i, i]) for i in range(p)], float),
    )


def one_way(x, groups, arms):
    """Closed-form interior REML with exact residual chi-square limits."""
    labels = np.asarray(groups)
    n, p = x.shape
    data = mp.matrix(x.tolist())
    m, r, group = _balanced(data, labels)
    _, _, mean = _balanced(data, np.zeros(n))
    df = n - m
    ss = data.T * data - group
    ms = (group - mean) / (m - 1)

    def quantile(prob, initial):
        return mp.findroot(
            lambda q: mp.gammainc(df / 2, 0, q / 2, regularized=True) - mp.mpf(prob),
            initial,
        )

    # Wilson-Hilferty starting points keep both tail roots close as df varies.
    center, spread = 1 - 2 / (9 * df), 1.96 * (2 / (9 * df)) ** 0.5
    high = quantile("0.975", df * (center + spread) ** 3)
    low = quantile("0.025", df * (center - spread) ** 3)
    rows = []
    for j in range(p):
        within = ss[j, j] / df
        between = (ms[j, j] - within) / r
        if min(within, between) <= 0:
            raise ValueError("non-interior variance")
        rows.append(
            [
                within,
                between,
                between / (within + between),
                mp.sqrt(ss[j, j] / high),
                mp.sqrt(ss[j, j] / low),
            ]
        )
        if mp.mp.dps == 80:
            for label, arm in zip(("Methods", "VCA"), arms, strict=True):
                a, b = (
                    mp.mpf(arm[key][j])
                    for key in ("within_variance", "between_variance")
                )
                t = a + r * b
                e = (ss[j, j] / a - df) / (2 * a)
                g = (m - 1) * (ms[j, j] / t - 1) / (2 * t)
                print(
                    label,
                    "band",
                    j + 1,
                    "score infinity norm",
                    float(max(abs(e + g), abs(r * g))),
                )
    return dict(
        zip(
            (
                "within_variance",
                "between_variance",
                "icc",
                "within_sd_lower",
                "within_sd_upper",
            ),
            np.array(rows, float).T,
            strict=True,
        )
    )


def compare(sdk: Path, cli: Path | None = None) -> None:
    from measure import fixture
    from project_sdk import load
    from sdk_runner import matrix

    variance = "diagnostics.variance_components"
    regression = "model_selection.mixed_effects"
    lanes = [
        ("extra-s17b", variance, 2),
        ("extra-current-mixed", regression, 8),
    ]
    if cli:
        lanes.extend(
            [
                ("current-mixed", regression, 4),
                ("archived-diagnostics", regression, 4),
                ("s17b", variance, 3),
            ]
        )
    for label, method, expected_count in lanes:
        tasks = {
            item["key"]: item["request"]
            for item in load(sdk / "pairs" / (label + ".tasks"))
        }
        outputs = {item["key"]: item for item in load(sdk / "hosts" / (label + ".r"))}
        references = list(load(sdk / "pairs" / (label + ".references")))
        raw = sdk / "supplement" if label.startswith("extra-") else cli / "raw"
        cases = json.loads((raw / (label + ".json")).read_bytes())["cases"]
        count = 0
        for case in cases:
            if case["method"] != method:
                continue
            count += 1
            (ref,) = [
                r
                for r in references
                if r["fixture_sha256"] == case["fixture_sha256"]
                and r["scenario"] == case["scenario"]
            ]
            print(case["scenario"], case["fixture_sha256"])
            (step,) = ref["steps"]
            req = tasks[step["key"]]
            output = outputs[step["key"]]
            if step["operand_sha256"] != output["operand_sha256"]:
                raise ValueError("different operands")
            arms = [
                {
                    name: np.asarray(field["values"]).reshape(field["shape"])
                    for name, field in arm["output"]["fields"].items()
                }
                for role in ("native", "reference")
                for arm in case["runs"]["cli"]
                if arm["role"] == role
            ]
            for f in ref["output"]:
                np.testing.assert_array_equal(
                    arms[1][f["name"]].ravel(), np.ravel(f["values"])
                )
            observed = output["output"]
            for field in step["fields"]:
                name = field["name"]
                if name in {"within_sd_lower", "within_sd_upper"}:
                    continue
                actual = (
                    observed["diagnostics"][name]
                    if name == "log_likelihood"
                    else observed[field["source"]]
                )
                np.testing.assert_array_equal(
                    arms[0][name].ravel(), np.asarray(actual).ravel()
                )
            inputs = req["inputs"]
            x = matrix(inputs["X"])
            if "numerical" in req:
                op = req["numerical"]
                groups = np.column_stack([c["values"] for c in op["group_columns"]])
                if label != "archived-diagnostics" and (
                    fixture(x, op["response"]["y"], groups) != case["fixture_sha256"]
                    or op["reml"] != case["parameters"]["reml"]
                ):
                    raise ValueError("Mixed model fixture or likelihood changed")
                check, args = mixed, (x, op, arms)
            else:
                if (
                    fixture(x) != case["fixture_sha256"]
                    or inputs["groups"] != case["parameters"]["groups"]
                ):
                    raise ValueError("One-way fixture or group assignments changed")
                check, args = one_way, (x, inputs["groups"], arms)
            with mp.workdps(50):
                first = check(*args)
            with mp.workdps(80):
                exact = check(*args)
            for name, expected in exact.items():
                np.testing.assert_array_equal(first[name], expected)
                for side, arm in zip(("Methods", "stock"), arms, strict=True):
                    if (
                        arm[name].shape != expected.shape
                        or not np.isfinite(arm[name]).all()
                    ):
                        raise ValueError(f"{side} invalid {name}")
                    delta = np.abs(arm[name] - expected)
                    ratio = delta / (1e-12 + 1e-12 * np.abs(expected))
                    print(
                        side, name, "max error", delta.max(), "max ratio", ratio.max()
                    )
                    if side == "Methods" and not np.all(ratio <= 1):
                        raise ValueError("owner outside budget")

        if count != expected_count:
            raise ValueError(f"{label} missing optimizer controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--cli", type=Path)
    args = parser.parse_args()
    compare(args.sdk, args.cli)
