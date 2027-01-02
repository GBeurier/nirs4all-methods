"""Generate the coverage table directly from the native parser signatures."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/methods/write_mixed_model.md"
SOURCE = ROOT / "cpp/src/core/mixed/functions.inc"
CHECKS = {
    "vm": "Dense GLS, labelled inverse, kernel slopes and sparse pedigree inverse against sommer",
    "ide": "Companion to a labelled kernel",
    "lin": "Least squares on level numbers",
    "con": "Sum contrast design",
    "C": "Supplied contrast in R and Python",
    "and": "Least squares on summed columns",
    "mbf": "Keyed design, row Gram matrix and random slopes",
    "grp": "Numeric design and dense random regression",
    "cbind": "Incomplete traits against dense GLS",
    "trait": "Trait means, errors and printed component order",
    "str": "lme4 correlated slopes and origin invariance",
    "us": "Dense likelihood, singular REML optimum, sommer and nlme",
    "cor": "Dense covariance and score",
    "corv": "nlme compound symmetry and dense likelihood",
    "corh": "Dense covariance and score",
    "corg": "Dense covariance and score",
    "corgv": "Dense covariance and score",
    "corgh": "Dense likelihood and singular REML optimum",
    "fa": "Dense score, loadings and zero specific variance",
    "rr": "Dense score and rotated loadings",
    "units": "lme4, nlme and sommer",
    "id": "Identity incidence",
    "idv": "Analytic intercept model",
    "diag": "Trial slopes and separate polynomial variances",
    "idh": "Group incidence",
    "at": "Masked incidence and trial residuals",
    "dsum": "nlme varIdent, dense weighted ML and REML, and one field structure per trial",
    "ar1": "nlme corCAR1, covariance of the plots and published barley trial",
    "ar1v": "Same fit as ar1 and published barley trial",
    "pol": "Least squares and dense random regression",
    "leg": "Least squares and dense random regression",
    "spl": "Published orange tree and wheat field fits, definition of the curve",
    "dev": "Published orange tree and wheat field fits",
    "pow": "Quadratic least squares",
}


def render() -> str:
    lines = ["| Term | Support | Comparison |", "|---|---|---|"]
    for row in SOURCE.read_text().splitlines():
        if row.startswith("//") or not row:
            continue
        match = re.fullmatch(r'(MODEL|FIELD|LATER)\((\w+),"([^"]*)"(?:,"([^"]*)")?\)', row)
        if not match:
            raise ValueError(row)
        kind, name, args, detail = match.groups()
        signature = name + "(" + ", ".join(args.split()) + ")" if args else name
        status = (
            "Available for " + detail.lower()
            if kind != "LATER"
            else "Recognised, not available yet"
        )
        check = CHECKS.get(
            name, "Syntax and refusal" if kind == "LATER" else "No independent fit"
        )
        lines.append(f"| `{signature}` | {status} | {check} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    page = PAGE.read_text()
    start, end = "<!-- start mixed functions -->", "<!-- end mixed functions -->"
    output = (
        page.split(start)[0]
        + start
        + "\n\n"
        + render()
        + "\n\n"
        + end
        + page.split(end)[1]
    )
    if parser.parse_args().check:
        if page != output:
            raise SystemExit("Mixed function coverage is out of date")
    else:
        PAGE.write_text(output)
