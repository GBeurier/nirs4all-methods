# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Regenerate deterministic crossed/nested Gaussian LMM development references.

Requires R with lme4 (``Rscript`` on PATH, or the R prefix in ``N4M_R_ENV``).
Run with --check-native only when the optional mixeff backend is built;
ordinary regeneration uses the independent reference.
"""

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess

import numpy as np

# lme4 lmer with bobyqa and a large evaluation budget: its variance components
# agree with an independent dense-likelihood optimum to about 5e-7 relative on
# these designs, where statsmodels MixedLM with L-BFGS stopped up to 7.8e-4 away
# while reporting convergence.
_LME4_SCRIPT = r"""
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
a <- fromJSON(file("stdin"))
X <- as.matrix(a$X); G <- as.matrix(a$groups)
df <- data.frame(y = a$y, g1 = factor(G[, 1]), g2 = factor(G[, 2]))
for (j in seq_len(ncol(X))) df[[paste0("x", j)]] <- X[, j]
fml <- as.formula(paste("y ~ 0 +", paste0("x", seq_len(ncol(X)), collapse = " + "),
                        "+ (1|g1) + (1|g2)"))
m <- lmer(fml, data = df, REML = a$reml,
          control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e6),
                                check.conv.singular = "ignore"))
vc <- as.data.frame(VarCorr(m))
cat(toJSON(list(beta = unname(fixef(m)),
                variances = c(sigma(m)^2, vc$vcov[vc$grp == "g1"], vc$vcov[vc$grp == "g2"]),
                log_likelihood = as.numeric(logLik(m)),
                versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                                lme4 = as.character(packageVersion("lme4")))),
           digits = NA, auto_unbox = TRUE))
"""


def _rscript() -> str:
    prefix = os.environ.get("N4M_R_ENV") or os.environ.get("PLS4ALL_R_ENV")
    if prefix:
        candidate = pathlib.Path(prefix) / "bin" / "Rscript"
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("Rscript")
    if not found:
        raise RuntimeError("The lme4 reference needs Rscript on PATH or N4M_R_ENV")
    return found


def design(kind):
    x = []
    y = []
    groups = []
    for g in range(6):
        for h in range(4):
            for r in range(4):
                i = len(y)
                a = r - 1.5
                b = [-1, 1, 1, -1][r]
                x.append([a, 1.0, b])
                ug = 1.1 * math.sin(g + 1)
                vh = (
                    0.5 * math.cos(h + 0.2)
                    if kind == "crossed"
                    else 0.4 * math.sin((g + 1) * (h + 1))
                )
                y.append(
                    2
                    + 0.75 * a
                    - 0.2 * b
                    + ug
                    + vh
                    + 0.18 * math.sin(i * 1.13)
                    + 0.04 * math.cos(i * 0.7)
                )
                groups.append([h, g] if kind == "crossed" else [g, g * 4 + h])
    return np.array(x), np.array(y), np.array(groups, dtype=np.int64)


def live_mixed_effects_reference(x, y, groups, reml):
    """Fit the independent Gaussian random-intercept reference (R lme4, bobyqa)."""
    payload = json.dumps(
        {
            "X": x.tolist(),
            "y": y.tolist(),
            "groups": groups.tolist(),
            "reml": bool(reml),
        }
    )
    out = subprocess.run(
        [_rscript(), "--vanilla", "-e", _LME4_SCRIPT],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    fit = json.loads(out.stdout)
    variances = np.asarray(fit["variances"], dtype=float)
    # Conditional plug-in GLS covariance from the fitted components (the
    # native contract), computed independently with NumPy.
    V = np.eye(len(y)) * variances[0]
    for variance, j in zip(variances[1:], range(2)):
        Z = (groups[:, j, None] == np.unique(groups[:, j])[None, :]).astype(float)
        V += variance * (Z @ Z.T)
    cov = np.linalg.inv(x.T @ np.linalg.solve(V, x))
    return {
        "beta": list(map(float, fit["beta"])),
        "variances": variances.tolist(),
        "covariance": cov.tolist(),
        "log_likelihood": float(fit["log_likelihood"]),
        "versions": fit["versions"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-native", action="store_true")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent
        / "fixtures/mixed_effects_reference_v1.json",
    )
    args = parser.parse_args()

    if args.check_native:
        from n4m.component_analysis import mixed_effects

    fixtures = []
    for kind in ("crossed", "nested"):
        x, y, groups = design(kind)
        for reml in (False, True):
            expected = live_mixed_effects_reference(x, y, groups, reml)
            if args.check_native:
                native = mixed_effects(
                    x, y, groups, reml=reml, tolerance=1e-10, max_evaluations=3000
                )
                assert native["state"] == "ready"
                np.testing.assert_allclose(
                    native["beta"], expected["beta"], rtol=1e-5, atol=1e-8
                )
                np.testing.assert_allclose(
                    native["variances"], expected["variances"], rtol=5e-5, atol=1e-8
                )
                np.testing.assert_allclose(
                    native["covariance"], expected["covariance"], rtol=5e-5, atol=1e-8
                )
                assert (
                    abs(
                        native["diagnostics"]["log_likelihood"]
                        - expected["log_likelihood"]
                    )
                    < 1e-6
                )
            fixtures.append(
                {
                    "name": kind + ("_reml" if reml else "_ml"),
                    "reml": reml,
                    "X": x.tolist(),
                    "y": y.tolist(),
                    "groups": groups.tolist(),
                    "expected": expected,
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "schema_version": "n4m.mixed-effects-reference/1",
                "reference": {
                    "package": "lme4",
                    "version": fixtures[0]["expected"]["versions"]["lme4"],
                    "R": fixtures[0]["expected"]["versions"]["R"],
                    "numpy": np.__version__,
                    "fit": "lmer(y ~ 0 + x1 + x2 + x3 + (1|g1) + (1|g2)), bobyqa, maxfun=1e6",
                    "covariance": "conditional plug-in GLS inverse(X.T solve(V,X)) from the lme4 components, computed with NumPy",
                },
                "cases": fixtures,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
