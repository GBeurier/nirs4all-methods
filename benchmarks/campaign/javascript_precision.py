"""Check ml-pls predictions by least squares on the first two Krylov vectors."""

import mpmath as mp
import numpy as np
from extended import design, fixture, javascript_bundle, native, specifications, stock


def pls_control(x, y, digits):
    with mp.workdps(digits):

        def standardize(a):
            b = mp.matrix(a.tolist())
            mean = mp.matrix([[mp.fsum(b[:, i]) / b.rows for i in range(b.cols)]])
            centered = b - mp.ones(b.rows, 1) * mean
            sd = mp.diag(
                [mp.norm(centered[:, i]) / mp.sqrt(b.rows - 1) for i in range(b.cols)]
            )
            return centered * sd**-1, mean, sd

        X, _, _ = standardize(x)
        Y, mu, s = standardize(y)
        t = X * (X.T * Y)
        V = mp.matrix([[a, b] for a, b in zip(t, X * (X.T * t), strict=True)])
        pred = V * mp.lu_solve(V.T * V, V.T * Y) * s + mp.ones(X.rows, 1) * mu
        return np.array(pred.tolist(), dtype=float)


def main():
    m, s, _ = next(
        t for t in specifications() if t[1]["id"] == "js-ml-pls-pls-regression"
    )
    for seed in (403, 819):
        _, params, role, x, y, query = design("pls_regression", "ml-pls", seed)
        actual = native(m, role, params, x, y, query).reshape(-1, 1)
        expected = stock(
            s, "pls_regression", x, y, None, params, javascript_bundle(), None
        )
        for digits in [50, 80]:
            h = pls_control(x, y, digits)
            print(
                seed,
                fixture(x, y),
                digits,
                abs(h - actual).max(),
                abs(h - expected).max(),
            )
            np.testing.assert_allclose(h, actual, rtol=1e-12, atol=1e-12)
            assert np.max(abs(h - expected)) > 0.009


if __name__ == "__main__":
    main()
