# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent calibration split profiles through the public model selection API."""

import io
import shutil
import subprocess

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize("shape", [(40, 8), (20, 20), (9, 60)])
@pytest.mark.parametrize("distribution", ["normal", "student", "reflectance"])
def test_kennard_stone_against_prospectr(shape, distribution):
    rscript = shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript is required for the live prospectr comparison")
    rng = np.random.default_rng(413)
    n, p = shape
    if distribution == "normal":
        x = rng.normal(size=shape)
    elif distribution == "student":
        x = 0.01 * rng.standard_t(3, size=shape) + 500
    else:
        wavelength = np.linspace(0.0, 1.0, p)
        bands = np.exp(-((wavelength - np.array([[0.3], [0.7]])) / 0.15) ** 2)
        x = 0.6 - rng.uniform(0.01, 0.2, size=(n, 2)) @ bands
        x += rng.normal(0.0, 0.002, size=shape)
    stream = io.StringIO()
    np.savetxt(stream, x, delimiter=",")
    r_code = """
    if (!requireNamespace('prospectr', quietly = TRUE)) quit(status=2L)
    x <- as.matrix(read.csv(file('stdin'), header=FALSE))
    cat(paste(getRversion(), packageVersion('prospectr')), '\\n', sep='')
    for (count in c(3, nrow(x) - 2L)) {
      split <- prospectr::kenStone(x, k=count, metric='euclid', .center=FALSE, .scale=FALSE)
      cat(paste(split$model - 1L, collapse=' '), '\\n', sep='')
      cat(paste(split$test - 1L, collapse=' '), '\\n', sep='')
    }
    """
    comparison = subprocess.run([rscript, "--vanilla", "-e", r_code], input=stream.getvalue(),
                                text=True, capture_output=True, timeout=30, check=False)
    if comparison.returncode == 2:
        pytest.skip("Install the pinned prospectr package for live comparison")
    comparison.check_returncode()
    version, *results = comparison.stdout.splitlines()
    assert version == "4.3.3 0.2.8"
    for count, train_row, test_row in zip((3, n - 2), results[::2], results[1::2], strict=True):
        train, test = next(roles.KennardStone(n_train=count).split(x))
        expected_train = np.fromstring(train_row, sep=" ", dtype=np.int64)
        expected_test = np.fromstring(test_row, sep=" ", dtype=np.int64)
        # R lists the initial pair in descending order; Methods uses ascending order.
        expected_train[:2] = np.sort(expected_train[:2])
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)
