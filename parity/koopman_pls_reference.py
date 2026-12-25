#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent Koopman PLS: the criterion written out with dense matrices.

For every component the autoregression of the score is the root of its normal
equation, found by a scan and Brent's method. n4m alternates between weight and
autoregression instead. Nothing is imported from ``n4m``.
"""

import numpy as np
from scipy.optimize import brentq

DYNAMICS = np.array([[0.94, -0.29, 0.0], [0.29, 0.94, 0.0], [0.0, 0.0, 0.9]])


def spectra(n, p, seed, drive=0.2, noise=0.5, targets=1):
    """Spectra and targets of a linear system of three states with random input."""
    rng = np.random.default_rng(seed)
    states = np.empty((n, 3))
    states[0] = rng.normal(size=3)
    for t in range(1, n):
        states[t] = DYNAMICS @ states[t - 1] + drive * rng.normal(size=3)
    x = states @ rng.normal(size=(3, p)) + noise * rng.normal(size=(n, p))
    y = states @ rng.normal(size=(3, targets)) + noise * rng.normal(size=(n, targets))
    return x, y


def time_pairs(series, time):
    """Rows of the same series that are one time step apart, by comparing all rows."""
    same = np.asarray(series)[:, None] == np.asarray(series)[None]
    step = np.asarray(time, float)[None] - np.asarray(time, float)[:, None]
    return np.nonzero(same & (np.abs(step - 1) < 1e-6))


def penalty(a, b, phi, weight):
    difference = b - phi * a
    return weight * difference.T @ difference


def fit(x, y, k, ratio, pairs, scale=True, feature_map=None):
    """Return predict(x_new, horizon), scores(x_new), the dynamics and the penalties."""
    now, later = pairs
    x_mean, y_mean = x.mean(0), y.mean(0)
    x_scale = x.std(0) if scale else np.ones(x.shape[1])
    y_scale = y.std(0) if scale else np.ones(y.shape[1])
    psi = feature_map or (lambda values: values)
    z = psi((x - x_mean) / x_scale)
    z_mean = z.mean(0)
    z = z - z_mean
    v = (y - y_mean) / y_scale
    weight = ratio * len(z) / (len(now) * np.sum(z**2))
    deflated, weights, loadings, scores, used = z.copy(), [], [], [], []
    for _ in range(k):
        s = deflated.T @ v
        a, b = deflated[now], deflated[later]
        if scores:
            past = np.array(scores).T[now]
            a = a - past @ np.linalg.lstsq(past, a, rcond=None)[0]
            b = b - past @ np.linalg.lstsq(past, b, rcond=None)[0]

        def best(phi, a=a, b=b, s=s):
            inverse = np.linalg.solve(
                np.eye(len(s)) + penalty(a, b, phi, weight), s
            )
            value, vectors = np.linalg.eigh(s.T @ inverse)
            w = inverse @ vectors[:, -1]
            return value[-1], w / np.linalg.norm(w)

        def excess(phi, a=a, b=b, best=best):
            w = best(phi)[1]
            return phi - (a @ w) @ (b @ w) / np.sum((a @ w) ** 2)

        grid = np.linspace(-1.5, 1.5, 121)
        value = [excess(phi) for phi in grid]
        roots = [
            brentq(excess, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-14)
            for i in range(len(grid) - 1)
            if value[i] < 0 <= value[i + 1]
        ]
        phi = max(roots, key=lambda root: best(root)[0])
        w = best(phi)[1]
        t = deflated @ w
        p = deflated.T @ t / (t @ t)
        deflated = deflated - np.outer(t, p)
        weights.append(w)
        loadings.append(p)
        scores.append(t)
        used.append(penalty(a, b, phi, weight))
    w, p, t = (np.array(m).T for m in (weights, loadings, scores))
    rotation = w @ np.linalg.inv(p.T @ w)
    coefficients = np.linalg.lstsq(t, v, rcond=None)[0] * y_scale
    dynamics = np.linalg.lstsq(t[now], t[later], rcond=None)[0].T

    def transform(new):
        return (psi((new - x_mean) / x_scale) - z_mean) @ rotation

    def predict(new, horizon=0):
        moved = transform(new) @ np.linalg.matrix_power(dynamics.T, horizon)
        return y_mean + moved @ coefficients

    return predict, transform, dynamics, used

