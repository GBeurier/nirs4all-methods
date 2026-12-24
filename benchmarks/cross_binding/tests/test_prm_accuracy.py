"""PRM stability on the two ill-conditioned registry designs."""

import numpy as np
import pytest
from n4m.roles import RobustPLS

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
    model = RobustPLS(
        n_components=4, huber_k=4.0, max_irls_iter=30, preset="chemometrics_1_4_4"
    )
    actual = model.fit(x, y).fit_result_
    np.testing.assert_allclose(
        actual["coefficients"].ravel(), expected.astype(float), rtol=0, atol=1e-12
    )


def test_prm_replay_reports_stable_estimates_but_classifies_before_rounding(monkeypatch):
    from math import hypot

    from benchmarks.cross_binding.method_verdict import BACKWARD_LIMIT
    from benchmarks.cross_binding.model_references.prm_control import control

    rng = np.random.default_rng(92)
    x = rng.normal(size=(12, 3))
    y = rng.normal(size=12)
    estimate, _ = _solve(np.column_stack((x, y)).astype(complex), 2)
    truth = estimate.real
    scale = hypot(*np.column_stack((x, y)).ravel())

    def replay(offset):
        # Model independent LAPACK reductions on either side of the strict bound.
        length = scale * BACKWARD_LIMIT * (1 + offset)
        monkeypatch.setattr(np.linalg, "lstsq", lambda *args, **kwargs: ([length],))
        return control(x, y, 2, truth, truth + 1e-6)

    accepted = replay(-1e-12)
    assert accepted == replay(-2e-12)
    rejected = replay(1e-12)
    assert rejected["backward"] == accepted["backward"]
    assert accepted["state"] == "faulty"
    assert rejected["state"] == "warning"
