"""Measure the authors' conventions separately from the stable airPLS control.

Compare the preset and a one-ULP penalty perturbation with the unchanged stock
observations. The comparison never qualifies a paper solution or changes its budget.
"""

import argparse
from pathlib import Path

import numpy as np
from n4m._errors import N4MError

from benchmarks.cross_binding.published_references import baselines
from benchmarks.cross_binding.published_references.scenarios import scenario_data
from parity.scripts.airpls_precision_diagnostic import LAM, SCENARIOS, _octave_outputs


def compare(receipt):
    """Report maximum corrected-spectrum errors or changes in solve status."""
    outputs = _octave_outputs(receipt)
    for key in (*SCENARIOS, "singular"):
        singular = key == "singular"
        wep, p = (0.0, 0.0) if singular else (0.1, 0.05)
        scenario = (
            "current-airpls-singular-cholesky"
            if singular
            else f"current-airpls-authors-m-lam-4000-{key}"
        )
        fit, query = scenario_data(SCENARIOS["tall" if singular else key])
        stock = outputs[scenario].reshape(len(query), -1)
        nearby = baselines.airpls_authors_matlab(
            query, lam=float(np.nextafter(LAM, np.inf)), itermax=51, wep=wep, p=p
        )
        shifted = (
            baselines.rows_solved(nearby)[:, None]
            if singular
            else nearby.outputs["corrected"]
        )
        results = []
        for row in query:
            try:
                result = baselines.native_baseline(
                    "AirPLS",
                    fit,
                    row[None, :],
                    lam=LAM,
                    max_iter=50,
                    tol=0.001,
                    edge_fraction=wep,
                    edge_weight=p,
                    preset="authors_m",
                )
            except N4MError as error:
                if not singular or "NUMERICAL_FAILURE" not in str(error):
                    raise
                results.append([0])
            else:
                results.append([1] if singular else result[0])
        for name, result in (
            ("authors_m", results),
            ("Octave lambda + 1 ULP", shifted),
        ):
            error = abs(np.asarray(result) - stock)
            print(
                key,
                name,
                "max",
                error.max(),
                "outside",
                np.count_nonzero(error > (1e-12 + 1e-10 * abs(stock))),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    compare(parser.parse_args().receipt)
