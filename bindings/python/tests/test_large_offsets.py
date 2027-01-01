"""A large constant, a strong penalty or a repeated block costs no digits."""

import numpy as np
import pytest
from n4m import roles


def spectra():
    axis = np.linspace(0.0, 1.0, 512)
    rng = np.random.default_rng(7)
    peaks = sum(40 * np.exp(-(((axis - c) / 0.01) ** 2)) for c in rng.random(8))
    return np.round(80 * np.sin(3 * axis) + peaks, 3)[None]


@pytest.mark.parametrize("name", ["AsLS", "ArPLS", "IAsLS"])
@pytest.mark.parametrize("lam", [1e5, 1e9])
def test_penalized_baseline_ignores_a_constant(name, lam):
    x = spectra()
    method = getattr(roles, name)
    plain = method(lam=lam).fit_transform(x)
    shifted = method(lam=lam).fit_transform(x + 65536.0)
    np.testing.assert_allclose(shifted, plain, rtol=0, atol=1e-8 * np.abs(plain).max())


@pytest.mark.parametrize("name", ["AsLS", "ArPLS", "IAsLS", "AirPLS"])
def test_penalized_baseline_of_a_line_is_zero(name):
    # No penalty applies to a straight line, whatever its size.
    line = 60000.0 + 3.0 * np.arange(400.0)[None]
    residual = getattr(roles, name)(lam=1e9).fit_transform(line)
    np.testing.assert_allclose(residual, 0.0, atol=1e-8)


def test_onpls_with_nearly_identical_blocks():
    rng = np.random.default_rng(3)
    a, b = np.linalg.qr(rng.normal(size=(40, 2)) - 0.0)[0].T
    a, b = a - a.mean(), b - b.mean()
    step = 1e-7
    blocks = np.column_stack([a, a + step * b, a + 0.3 * b])
    fit = roles.OnPLS(n_unique_per_block=[0, 0, 0], preset="onpls_0_0_1").fit(blocks, blocks=[1, 1, 1])
    result = fit.fit_result_
    # One column per block: the two others span a and b and rebuild it exactly.
    for index in range(3):
        rebuilt = np.ravel(result[f"block_reconstruction_{index}"])
        np.testing.assert_allclose(rebuilt, blocks[:, index], atol=1e-7)
