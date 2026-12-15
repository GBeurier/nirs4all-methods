"""PRM stability on the two ill-conditioned registry designs."""

import numpy as np
import pytest
from n4m._impl import native

from benchmarks.cross_binding.model_references.prm_control import _solve
from benchmarks.cross_binding.qualification_scenarios import generate
from benchmarks.cross_binding.synthetic_registry_campaign import DEFAULT_SEED, Case


@pytest.mark.parametrize("shape", ["square", "wide"])
def test_prm_residual_deflation(shape):
    from decimal import Decimal, localcontext

    inputs = generate(Case(shape, "latent_reflectance").scenario(DEFAULT_SEED))
    x, y = inputs["x_train"], inputs["y_train"]
    with localcontext() as ctx:
        ctx.prec = 50
        matrix = np.vectorize(Decimal.from_float)(np.column_stack((x, y)))
        expected, _ = _solve(matrix, 4)
    actual = native.robust_pls(x, y, n_components=4, huber_k=4.0, max_irls_iter=30)
    np.testing.assert_allclose(
        actual["coefficients"].ravel(), expected.astype(float), rtol=0, atol=1e-12
    )
