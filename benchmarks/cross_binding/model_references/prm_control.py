# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent SIMPLS control for median-centred chemometrics::prm.

Use decimal arithmetic for the coefficients and differentiate the same
recurrence by complex steps, retaining the median ordering and stopping step.
The package recycles score medians in column-major order.
"""

from decimal import Decimal, localcontext
from math import hypot

import numpy as np

from benchmarks.cross_binding.method_verdict import conditioning_state


def _solve(data, components, *, calibration=False):
    def product(matrix, vector):
        # Keep complex-step differentiation independent of the BLAS kernel.
        return (matrix * vector).sum(axis=-1)

    def norm(a):
        return np.sqrt((a * a).sum(axis=-1))

    def fair(a):
        magnitude = abs(a) if a.dtype == object else a * np.sign(a.real)
        return 1 / (1 + magnitude / (4 * np.median(magnitude))) ** 2

    centered = data - np.median(data, axis=0)
    x, y = centered[:, :-1], centered[:, -1]
    weights = fair(norm(x)) * fair(y)
    previous = 100000
    for step in range(1, 30):
        root = np.sqrt(weights)
        design, target = x * root[:, None], y * root
        direction = product(design.T, target)
        scores, basis, rotation = [], [], []
        for j in range(components):
            score = product(design, direction)
            if j:
                u = np.asarray(scores)
                score -= product(u.T, product(u, score))
            length = norm(score)
            rotation.append(direction / length)
            score = score / length
            scores.append(score)
            loading = product(design.T, score)
            if j:
                v = np.asarray(basis)
                loading -= product(v.T, product(v, loading))
            loading = loading / norm(loading)
            basis.append(loading)
            direction = direction - loading * product(loading, direction)
        t = np.asarray(scores).T / root[:, None]
        gamma = product(np.asarray(scores), target)
        residual = y - product(t, gamma)
        delta = t - np.resize(np.median(t, axis=0), t.T.shape).T
        weights = fair(residual - np.median(residual)) * fair(norm(delta))
        current = norm(gamma)
        if abs(current - previous) / abs(current) <= 0.01:
            break
        previous = current
    coefficients = product(np.asarray(rotation).T, gamma)
    if calibration:
        fitted = product(data[:, :-1], coefficients)
        return fitted + np.median(data[:, -1] - fitted), step
    return coefficients, step


def control(x, y, components, native, reference, *, calibration=False):
    """Apply the owner conditioning rule to the full coefficient or calibration vector."""
    data = np.column_stack((x, y))
    with localcontext() as ctx:
        answers = []
        for precision in (50, 80):
            ctx.prec = precision
            result, count = _solve(
                np.vectorize(Decimal.from_float)(data),
                components,
                calibration=calibration,
            )
            answers.append(result.astype(float))
    if not np.array_equal(*answers):
        raise ValueError("Unresolved PRM precision")
    truth = answers[0]
    perturbed = data.astype(complex)
    jacobian = np.empty((truth.size, data.size))
    for i in range(data.size):
        perturbed.flat[i] += 1e-25j
        result, steps = _solve(perturbed, components, calibration=calibration)
        if steps != count:
            raise ValueError("PRM stopping step changed during differentiation")
        jacobian[:, i] = result.imag / 1e-25
        perturbed.flat[i] = data.flat[i]
    size, scale = hypot(*data.ravel()), hypot(*truth)
    kappa = np.linalg.norm(jacobian, 2) * size / scale
    error = native - truth
    backward = hypot(*np.linalg.lstsq(jacobian, error, rcond=None)[0]) / size
    forward = hypot(*error) / scale
    stock = hypot(*(reference - truth)) / scale
    # Decide at full precision on both producer and verifier. LAPACK kernels
    # differ in the last digits of the two Jacobian estimates, so publish
    # those diagnostics at ten significant figures for exact JSON replay.
    state = conditioning_state(kappa, backward, forward, stock)
    return {
        "kappa": float(f"{kappa:.10g}"),
        "backward": float(f"{backward:.10g}"),
        "native_error": forward,
        "reference_error": stock,
        "state": state,
    }
