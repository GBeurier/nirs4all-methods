# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Held-out discriminant scores against independent indicator regressions."""

import os
import shutil
import subprocess

import numpy as np
import pytest
from n4m import roles


def test_ropls(tmp_path):
    """Compare complementary scores to a single binary indicator in ropls."""
    rscript = os.getenv("N4M_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript unavailable")
    rng = np.random.default_rng(152)
    x = rng.normal(size=(51, 9))
    z = rng.normal(size=(11, 9))
    y = (x[:, 0] + x[:, 1] > 0.1).astype(int)
    np.savetxt(tmp_path / "train", np.column_stack([y, x]))
    np.savetxt(tmp_path / "test", z)
    code = """
if (!requireNamespace("ropls", quietly=TRUE)) quit(status=42)
suppressPackageStartupMessages(library(ropls))
d <- as.matrix(read.table("train"))
z <- as.matrix(read.table("test"))
options(digits=17)
for (k in 0:1) {
  m <- ropls::opls(d[,-1], d[,1], predI=1L, orthoI=k, scaleC="standard",
                   crossvalI=7L, permI=0L, fig.pdfC="none", info.txtC="none", plotSubC="none")
  writeLines(sprintf("%.17g", as.numeric(predict(m, z))), paste0("out",k))
}
"""
    script = tmp_path / "indicator.R"
    script.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [rscript, "--vanilla", str(script)], cwd=tmp_path, check=False
    )
    if result.returncode == 42:
        pytest.skip("ropls unavailable")
    result.check_returncode()
    for k, model in enumerate(
        [roles.PLSDA(n_components=1), roles.OPLSDA(n_components=2)]
    ):
        model.fit(x, y)
        ref = np.loadtxt(tmp_path / f"out{k}")
        np.testing.assert_allclose(
            model.decision_function(z)[:, 1], ref, atol=1e-12, rtol=1e-10
        )
        np.testing.assert_array_equal(model.predict(z), ref > 0.5)
        if os.getenv("N4M_FAMILY_INPUTS"):
            from benchmarks.cross_binding.family_primaries import record

            record("models.classification.opls_da" if k else "models.classification.pls_da", ref)


@pytest.mark.parametrize("orthogonal", [False, True])
def test_multiclass_indicator_scores(orthogonal):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(45, 7))
    z = rng.normal(size=(11, 7))
    classes = np.array([-3, 5, 270])
    y = classes[np.argmax(x[:, :3], axis=1)]
    indicators = (y[:, None] == classes[None, :]).astype(float)
    if orthogonal:
        model = roles.OPLSDA(n_components=3, pls_components=2)
        ref = roles.OPLS(n_components=3, pls_components=2)
    else:
        model = roles.PLSDA(n_components=2)
        ref = roles.PLSRegression(n_components=2)
    model.fit(x, y)
    expected = ref.fit(x, indicators).predict(z)
    np.testing.assert_allclose(model.decision_function(z), expected, atol=1e-12)
    np.testing.assert_array_equal(model.predict(z), classes[expected.argmax(axis=1)])
    restored = type(model).from_n4me(model.to_n4me())
    np.testing.assert_array_equal(
        model.decision_function(z), restored.decision_function(z)
    )
    from scipy.special import softmax

    np.testing.assert_allclose(model.predict_proba(z), softmax(model.decision_function(z), axis=1))
    np.testing.assert_array_equal(model.predict_proba(z), restored.predict_proba(z))
