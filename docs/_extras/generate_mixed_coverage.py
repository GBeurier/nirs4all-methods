"""Generate the coverage table directly from the native parser signatures."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/methods/write_mixed_model.md"
SOURCE = ROOT / "cpp/src/core/mixed/functions.inc"
CHECKS = {
    "vm": "Dense GLS and inverse alignment",
    "ide": "Companion to a labelled kernel",
    "lin": "Least squares on level numbers",
    "con": "Sum contrast design",
    "C": "Supplied contrast in R and Python",
    "and": "Least squares on summed columns",
    "mbf": "Keyed design and equivalent row Gram matrix",
    "grp": "Numeric design",
    "units": "lme4, nlme and sommer",
    "id": "Identity incidence",
    "idv": "Analytic intercept model",
    "diag": "Group incidence",
    "idh": "Group incidence",
    "at": "Masked incidence",
    "pol": "Quadratic least squares",
    "leg": "Quadratic least squares",
    "pow": "Quadratic least squares",
}


def render() -> str:
    lines = ["| Term | Support | Comparison |", "|---|---|---|"]
    for row in SOURCE.read_text().splitlines():
        if row.startswith("//") or not row:
            continue
        match = re.fullmatch(r'(MODEL|LATER)\((\w+),"([^"]*)"(?:,"([^"]*)")?\)', row)
        if not match:
            raise ValueError(row)
        kind, name, args, detail = match.groups()
        signature = name + "(" + ", ".join(args.split()) + ")" if args else name
        status = (
            "Available for " + detail.lower()
            if kind == "MODEL"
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
