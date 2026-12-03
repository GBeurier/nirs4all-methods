"""Verify the R kernel PLS reference at exact RBF saturation."""

import shutil
import subprocess

import numpy as np
import pytest

from benchmarks.parity_timing.registry import get_method


def test_saturated_rbf_gram_exhausts_scalar_pls_after_one_component():
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable")
    dependencies = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            'quit(status=as.integer(!all(sapply(c("kernlab", "pls"), '
            'requireNamespace, quietly=TRUE))))',
        ],
        capture_output=True,
    )
    if dependencies.returncode:
        pytest.skip("R packages kernlab and pls unavailable")

    rng = np.random.default_rng(42)
    train = 1000.0 * rng.normal(size=(37, 10))
    target = rng.normal(size=(37, 1))
    distant = np.full((1, train.shape[1]), 1e5)
    method = get_method("kernel_pls_rbf")
    reference = method.r_reference(**method.cell_params)
    reference.fit(train, target)

    np.testing.assert_allclose(reference.predict(train), target, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(reference.predict(distant), target.mean(), rtol=0.0, atol=1e-12)
