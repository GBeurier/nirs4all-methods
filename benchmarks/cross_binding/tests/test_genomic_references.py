"""Live comparison with the pinned GPL-3 packages, in a separate R process."""

import os
import shutil

import numpy as np
import pytest

from benchmarks.cross_binding.genomic_references import (
    PROFILES,
    design,
    operands,
    stock,
)


@pytest.mark.skipif(
    not shutil.which("Rscript"), reason="requires the genomic R reference environment"
)
@pytest.mark.parametrize(
    ("method", "seed"), [(m, s) for m, seeds in PROFILES.values() for s in seeds]
)
def test_genomic_reference(method: str, seed: int) -> None:
    from n4m.roles import method_class

    name = method.split(".")[-1]
    params, role, x, y, query = design(name, seed)
    inputs = operands(name)
    expected = stock(name, x, y, query, params, diagnostics=True, **inputs)
    fit = method_class(method)(**params).fit(x, y, **inputs)
    if role == "selected_indices":
        np.testing.assert_array_equal(fit.selected_indices_, expected)
    else:
        result = fit.fit_result_
        df = len(y) - int(params["reml"])
        likelihood_error = abs(result["likelihood"] - expected[-1]) / df
        variance = expected[len(query) : -1]
        variance_error = np.abs(result["variance"].ravel() - variance)
        print("likelihood per df", likelihood_error, "variance", variance_error.max())
        assert likelihood_error <= 1e-7
        assert np.all(variance_error <= 1e-5 * np.maximum(1, np.abs(variance)))
        expected = expected[: len(query)]
        actual = fit.predict(query).ravel()
        error = np.abs(expected - actual)
        print(
            method,
            seed,
            "max absolute",
            error.max(),
            "scaled",
            (error / np.maximum(1, np.abs(expected))).max(),
        )
        assert np.all(error <= 1e-5 * np.maximum(1, np.abs(expected)))
        expected = expected[:, None]
    if os.getenv("N4M_FAMILY_INPUTS") and seed == 375:
        from benchmarks.cross_binding.family_primaries import record

        record(method, expected)
