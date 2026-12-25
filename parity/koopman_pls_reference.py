#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent Koopman PLS from published packages.

scikit-learn 1.9.1 fits the PLS on the feature map, PyDMD 2025.8.1 fits the
dynamics of its scores and moves them forward. Nothing is imported from ``n4m``.
To write the stored fixture again:

    python parity/koopman_pls_reference.py
"""

import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler

FIXTURE = Path(__file__).parent / "fixtures/koopman_pls_v1.json"
# Two damped oscillating states and one that decays.
DYNAMICS = np.array([[0.94, -0.29, 0.0], [0.29, 0.94, 0.0], [0.0, 0.0, 0.9]])


def spectra(seed, rows, channels, targets=1, series=1, noise=0.01):
    """Reflectance of a linear system of three states, one block of rows per series."""
    rng = np.random.default_rng(seed)
    length = -(-rows // series)
    states = np.empty((series, length, 3))
    states[:, 0] = rng.normal(size=(series, 3))
    for t in range(1, length):
        step = states[:, t - 1] @ DYNAMICS.T
        states[:, t] = step + 0.2 * rng.normal(size=(series, 3))
    states = states.reshape(-1, 3)[:rows]
    axis = np.linspace(0, 1, channels)
    bands = np.exp(-(((axis - np.array([[0.2], [0.5], [0.75]])) / 0.1) ** 2))
    x = 0.5 + 0.05 * states @ bands
    x += 0.05 * noise * rng.normal(size=x.shape)
    y = 10 + states @ rng.normal(size=(3, targets))
    y += noise * rng.normal(size=y.shape)
    return x, y, np.arange(rows) // length, (np.arange(rows) % length).astype(float)


def time_pairs(rows, groups=None, time=None):
    """Rows of one series that are one step apart, by comparing every two rows."""
    groups = np.zeros(rows, int) if groups is None else np.asarray(groups)
    time = np.arange(rows) if time is None else np.asarray(time, float)
    step = time[None] - time[:, None]
    return np.nonzero((groups[:, None] == groups) & (np.abs(step - 1) < 1e-6))


def feature_map(kind, columns, params):
    if kind == "identity":
        return lambda z: z
    if kind == "polynomial":
        first = 1 if params.get("include_original", True) else 2
        powers = range(first, params.get("degree", 2) + 1)
        return lambda z: np.hstack([z**k for k in powers])
    width, gamma = params.get("n_random_features", 100), params.get("gamma", 0.0)
    gamma = gamma or 1 / columns
    sampler = RBFSampler(gamma=gamma, n_components=width).fit(np.zeros((1, columns)))
    # The draws of n4m: the PCG64 stream, for the weights and then the offsets.
    rng = np.random.default_rng(params.get("seed", 0))
    sampler.random_weights_ = np.sqrt(2 * gamma) * rng.normal(size=(columns, width))
    sampler.random_offset_ = rng.uniform(0, 2 * np.pi, width)
    return sampler.transform


def fit_predict(x, y, x_new, params, groups=None, time=None):
    """Scores and predictions of new rows, the dynamics and the number of pairs."""
    from pydmd import DMD

    y = np.asarray(y).reshape(len(y), -1)
    scale = params.get("standardize", True)
    x_scaler = StandardScaler(with_std=scale).fit(x)
    y_scaler = StandardScaler(with_std=scale).fit(y)
    psi = feature_map(params.get("feature_map", "identity"), x.shape[1], params)
    components = params.get("n_components", 2)
    pls = PLSRegression(components, scale=False, tol=1e-30, max_iter=100000)
    pls.fit(psi(x_scaler.transform(x)), y_scaler.transform(y))
    scores, moved = (pls.transform(psi(x_scaler.transform(v))) for v in (x, x_new))
    result = {"scores": moved}
    now, later = time_pairs(len(x), groups, time)
    result["n_pairs"] = len(now)
    if len(now) > components:
        dmd = DMD(svd_rank=-1).fit(X=scores[now].T, Y=scores[later].T)
        result["dynamics"] = dmd.predict(np.eye(components)).real
        for _ in range(params.get("horizon", 0)):
            moved = dmd.predict(moved.T).real.T
    result["predictions"] = y_scaler.inverse_transform(moved @ pls.y_loadings_.T)
    return result


# Name: seed, rows, held-out rows, channels, targets, series, parameters.
CASES = {
    "pls": (11, 60, 12, 30, 1, 1, {"n_components": 3}),
    "forecast": (12, 60, 12, 30, 1, 1, {"n_components": 3, "horizon": 4}),
    "series_two_targets": (13, 45, 9, 60, 2, 3, {"n_components": 3, "horizon": 1}),
    "unscaled": (14, 60, 12, 20, 1, 1, {"standardize": False, "horizon": 2}),
    "polynomial": (
        15, 60, 12, 20, 1, 2,
        {"n_components": 4, "feature_map": "polynomial", "degree": 3, "horizon": 2},
    ),
    "squares": (
        16, 60, 12, 20, 1, 1,
        {"feature_map": "polynomial", "include_original": False, "horizon": 1},
    ),
    "rbf": (17, 60, 12, 20, 1, 1, {"n_components": 3, "feature_map": "rbf", "horizon": 1}),
    "rbf_wide": (
        18, 45, 9, 20, 2, 3,
        {"n_components": 4, "feature_map": "rbf", "n_random_features": 300,
         "gamma": 0.02, "seed": 7, "horizon": 3},
    ),
}  # fmt: skip


def data(name):
    """Training rows in shuffled order with two of them lost, and held-out rows."""
    seed, rows, held_out, channels, targets, series, _ = CASES[name]
    x, y, groups, time = spectra(seed, rows + held_out, channels, targets, series)
    order = np.random.default_rng(seed).permutation(rows + held_out)
    train, new = order[: rows - 2], np.sort(order[rows:])
    return x[train], y[train], x[new], groups[train], time[train]


def main():
    versions = {k: importlib.metadata.version(k) for k in ("scikit-learn", "pydmd")}
    if versions != {"scikit-learn": "1.9.1", "pydmd": "2025.8.1"}:
        raise SystemExit(f"unexpected reference versions: {versions}")
    cases = {}
    for name in CASES:
        x, y, x_new, groups, time = data(name)
        inputs = {"X": x, "y": y, "X_new": x_new, "groups": groups, "time": time}
        expected = fit_predict(x, y, x_new, CASES[name][-1], groups, time)
        cases[name] = {
            "params": CASES[name][-1],
            **{k: np.asarray(v).tolist() for k, v in {**inputs, **expected}.items()},
        }
    FIXTURE.write_text(json.dumps({"versions": versions, "cases": cases}) + "\n")


if __name__ == "__main__":
    main()
