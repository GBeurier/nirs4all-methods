# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Analytical controls that say which kernel PLS estimator an implementation computes.

Two different estimators carry the name "kernel PLS" for a scalar response and a centred Gram matrix ``Kc``:

* ``rosipal_trejo_pls1``: Rosipal and Trejo (2001), Table 1. The score is ``t = Kc u`` and ``Kc`` is deflated on both
  sides, ``Kc <- (I - t t') Kc (I - t t')``. It is ordinary PLS on the implicit feature matrix, so a linear kernel gives
  ordinary linear PLS. The independent R implementation ``bigPLSR::pls_fit(algorithm = "rkhs")`` computes it.
* ``gram_design_pls1``: ordinary PLS with the ``n x n`` matrix ``Kc`` itself as the design matrix, ``t = Kc w``. This is what
  ``pls::plsr(Y ~ Kc, method = "simpls")`` and the Methods ``kernel_pls`` estimator (SIMPLS on ``Kc``) compute; for a
  scalar response every ``plsr`` algorithm gives this fit. It is a different estimator: for one component
  its score is ``Kc^2 y`` where Rosipal and Trejo's is ``Kc y``.

The two can agree when ``Kc`` is (numerically) a multiple of a projector, for example a saturated RBF Gram matrix.
These controls are qualification evidence about the specification. They never serve as a reference implementation.
"""

import numpy as np

KERNELS = ("linear", "rbf", "polynomial", "sigmoid")


def gram(kernel, gamma, coef0, degree, left, right):
    """Kernel matrix with the Methods parameterization (``gamma`` scales the dot product or the squared distance)."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if kernel == "linear":
        return left @ right.T
    if kernel == "rbf":
        squared = (left * left).sum(1)[:, None] + (right * right).sum(1)[None, :] - 2.0 * left @ right.T
        return np.exp(-gamma * squared)
    if kernel == "polynomial":
        return (gamma * (left @ right.T) + coef0) ** degree
    if kernel == "sigmoid":
        return np.tanh(gamma * (left @ right.T) + coef0)
    raise ValueError(f"unknown kernel {kernel!r}")


def centered_grams(train_gram, cross_gram):
    """Centre the training Gram matrix and the evaluation-versus-training cross matrix on the training means."""
    n = train_gram.shape[0]
    means = np.full((n, n), 1.0 / n)
    cross_means = np.full((cross_gram.shape[0], n), 1.0 / n)
    centred = train_gram - means @ train_gram - train_gram @ means + means @ train_gram @ means
    cross = (cross_gram - cross_means @ train_gram - cross_gram @ means
             + cross_means @ train_gram @ means)
    return centred, cross


def _scalar_response(y):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError("the controls cover a scalar response (PLS1)")
    return y


def rosipal_trejo_pls1(centred, cross, y, components):
    """Rosipal and Trejo (2001) kernel PLS1 predictions on the evaluation rows (column vector)."""
    y = _scalar_response(y)
    mean = y.mean()
    response = y - mean
    n = len(response)
    deflated, residual = centred.copy(), response.copy()
    scores, targets = [], []
    for _ in range(components):
        u = residual / np.linalg.norm(residual)
        t = deflated @ u
        t = t / np.linalg.norm(t)
        scores.append(t)
        targets.append(u)
        projector = np.eye(n) - np.outer(t, t)
        deflated = projector @ deflated @ projector
        residual = residual - t * (t @ residual)
    scores, targets = np.stack(scores, 1), np.stack(targets, 1)
    dual = targets @ np.linalg.solve(scores.T @ centred @ targets, scores.T @ response)
    return (cross @ dual + mean).reshape(-1, 1)


def gram_design_pls1(centred, cross, y, components):
    """Ordinary NIPALS PLS1 with the centred Gram matrix as the design: ``pls::plsr(Y ~ Kc)`` predictions (column vector)."""
    y = _scalar_response(y)
    mean = y.mean()
    design, residual = centred.copy(), y - mean
    weights, loadings, coefficients = [], [], []
    for _ in range(components):
        w = design.T @ residual
        w = w / np.linalg.norm(w)
        t = design @ w
        norm = t @ t
        loading = design.T @ t / norm
        coefficient = residual @ t / norm
        design = design - np.outer(t, loading)
        residual = residual - coefficient * t
        weights.append(w)
        loadings.append(loading)
        coefficients.append(coefficient)
    weights, loadings = np.stack(weights, 1), np.stack(loadings, 1)
    beta = weights @ np.linalg.solve(loadings.T @ weights, np.asarray(coefficients))
    return (cross @ beta + mean).reshape(-1, 1)


def kernel_pls_predictions(kernel, gamma, coef0, degree, components, x_fit, y, x_eval):
    """Both controls on raw inputs: ``(rosipal_trejo, gram_design)`` predictions."""
    centred, cross = centered_grams(
        gram(kernel, gamma, coef0, degree, x_fit, x_fit), gram(kernel, gamma, coef0, degree, x_eval, x_fit)
    )
    return (rosipal_trejo_pls1(centred, cross, y, components),
            gram_design_pls1(centred, cross, y, components))
