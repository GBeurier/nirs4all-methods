# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The choice of the preprocessing for a second instrument, from its documentation.

NumPy, SciPy and PyWavelets apply the default candidates of ``utilities.transfer_choice``,
measure the two instruments and search the chains. The score is the one written in
``n4m/domain_adaptation.h``. No n4m code is imported.

Run this file to write ``parity/fixtures/transfer_choice_v1.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pywt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, savgol_filter
from scipy.spatial.distance import cdist

FIXTURE = Path(__file__).parent / "fixtures" / "transfer_choice_v1.json"
WEIGHTS = {"centroid_weight": 0.4, "covariance_weight": 0.3, "spread_weight": 0.2, "evr_weight": 0.1}


def on_reference(train, x, degree):
    """Offset, polynomial baseline and slope of each row against the mean of the training rows."""
    channels = np.linspace(-1.0, 1.0, x.shape[1])
    design = np.column_stack([train.mean(0), *(channels**k for k in range(degree + 1))])
    fit = np.linalg.lstsq(design, x.T, rcond=None)[0]
    return ((x.T - design[:, 1:] @ fit[1:]) / fit[0]).T


def robust(x):
    centered = x - np.median(x, 1, keepdims=True)
    return centered / (1.4826 * np.median(np.abs(centered), 1, keepdims=True))


def slope(x):
    return np.gradient(x, axis=1, edge_order=2)


def savgol(window, deriv):
    return lambda train, x: savgol_filter(x, window, 3, deriv=deriv, mode="interp")


def wavelet(family):
    return lambda train, x: np.hstack(pywt.dwt(x, family, mode="periodization"))


# The order of the default candidates.
STEPS = [
    lambda train, x: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True),
    lambda train, x: robust(x),
    lambda train, x: on_reference(train, x, 0),
    lambda train, x: on_reference(train, x, 2),
    lambda train, x: x / x.sum(1, keepdims=True),
    lambda train, x: detrend(x, axis=1),
    lambda train, x: slope(x),
    lambda train, x: slope(slope(x)),
    savgol(11, 0),
    savgol(15, 0),
    savgol(11, 1),
    savgol(15, 1),
    savgol(11, 2),
    lambda train, x: gaussian_filter1d(x, 2.0, axis=1, order=1),
    lambda train, x: gaussian_filter1d(x, 2.0, axis=1, order=2),
    wavelet("haar"),
    wavelet("sym4"),
    wavelet("coif1"),
]


def projection(x, components):
    """PCA scores, and the share of the variance that they hold."""
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return u[:, :components] * s[:components], (s[:components] ** 2).sum() / (s**2).sum()


def measures(source, target, components):
    """The four measures of the score."""
    evr = projection(source, min(components, len(source)))[1]
    components = min(components, len(source), len(target))
    own, _ = projection(source, components)
    other, _ = projection(target, components)
    a, b = np.cov(own.T), np.cov(other.T)
    alike = np.linalg.norm(a @ b) ** 2 / (np.linalg.norm(a @ a) * np.linalg.norm(b @ b))
    both, _ = projection(np.vstack([source, target]), components)
    one, two = both[: len(source)], both[len(source) :]
    nearest = cdist(one, two)
    spread = np.linalg.norm(np.cov(one.T) - np.cov(two.T))
    spread += (nearest.min(0).mean() + nearest.min(1).mean()) / 2
    return {
        "centroid_distance": np.linalg.norm(one.mean(0) - two.mean(0)),
        "covariance_similarity": alike,
        "spread_distance": spread,
        "evr_source": evr,
    }


def score(own, raw, weights):
    def removed(name):
        return max(-1.0, min(1.0, (raw[name] - own[name]) / raw[name]))

    return (
        weights["centroid_weight"] * removed("centroid_distance")
        + weights["covariance_weight"] * own["covariance_similarity"]
        + weights["spread_weight"] * removed("spread_distance")
        + weights["evr_weight"] * min(own["evr_source"] / raw["evr_source"], 1.0)
    )


def choose(source, target, params):
    """Rank the chains: (steps, score, measures) from the best, and the candidates left out."""
    params = {"n_components": 10, "depth": 1, "keep": 5} | WEIGHTS | params
    raw = measures(source, target, params["n_components"])
    ranking, left_out = [], []

    def compare(steps):
        a, b = source, target
        for step in steps:
            a, b = STEPS[step](a, a), STEPS[step](a, b)
        own = measures(a, b, params["n_components"])
        ranking.append((steps, score(own, raw, params), own))

    for step in range(len(STEPS)):
        try:
            compare([step])
        except ValueError:
            left_out.append(step)
    compare([])
    ranking.sort(key=lambda ranked: -ranked[1])
    best = [steps[0] for steps, _, _ in ranking if steps][: params["keep"]]
    longest = [[step] for step in best]
    for _ in range(1, params["depth"]):
        longer = []
        for steps in longest:
            for step in best:
                if step not in steps:
                    try:
                        compare([*steps, step])
                        longer.append([*steps, step])
                    except ValueError:
                        pass
        longest = longer
    ranking.sort(key=lambda ranked: -ranked[1])
    return ranking, left_out, raw


def instruments(seed, channels):
    """Two sets of samples. The second instrument has its own gain, offset, slope and shift."""
    rng = np.random.default_rng(seed)

    def spectra(rows, shift):
        at = np.linspace(0.0, 1.0, channels)[None, :] + shift
        x = 0.3 + 0.2 * at + rng.normal(0.0, 0.002, (rows, channels))
        for center, width in ((0.2, 0.08), (0.45, 0.12), (0.7, 0.06), (0.85, 0.1)):
            x = x + rng.uniform(0.1, 0.9, (rows, 1)) * np.exp(-0.5 * ((at - center) / width) ** 2)
        return x * rng.uniform(0.9, 1.1, (rows, 1))

    return spectra(40, 0.0), 1.25 * spectra(30, 0.01) + 0.4 + 0.1 * np.linspace(0.0, 1.0, channels)


CASES = {
    "defaults": (1, 61, {}),
    "chains_of_three": (2, 61, {"depth": 3, "keep": 3, "n_components": 4}),
    "other_weights": (
        3,
        49,
        {"depth": 2, "centroid_weight": 0.1, "covariance_weight": 0.2, "spread_weight": 0.6, "evr_weight": 0.3},
    ),
    # The Savitzky-Golay windows of 11 and 15 channels are too wide.
    "narrow_spectra": (4, 9, {"n_components": 3, "keep": 2}),
    # The second instrument has fewer spectra than the components of the first.
    "three_spectra_of_the_second": (5, 61, {}),
}


def stored(name):
    seed, channels, params = CASES[name]
    source, target = (np.round(x, 6) for x in instruments(seed, channels))
    if name == "three_spectra_of_the_second":
        target = target[:3]
    ranking, left_out, raw = choose(source, target, params)
    scores = [value for _, value, _ in ranking]
    # The three orthogonal wavelets keep every distance, so their scores differ by rounding only. The first
    # chain and the candidates that make longer chains must not hang on that.
    alone = [value for steps, value, _ in ranking if len(steps) == 1]
    keep = params.get("keep", 5)
    assert scores[0] - scores[1] > 1e-7 and alone[keep - 1] - alone[keep] > 1e-7, name
    names = list(raw)
    return {
        "params": params,
        "source": source.tolist(),
        "target": target.tolist(),
        "scores": scores,
        "measure_names": names,
        "measures": [[own[n] for n in names] for _, _, own in ranking],
        "raw_measures": [raw[n] for n in names],
        "chain_steps": [step for steps, _, _ in ranking for step in steps],
        "chain_offsets": np.cumsum([0, *(len(steps) for steps, _, _ in ranking)]).tolist(),
        "left_out": left_out,
    }


if __name__ == "__main__":
    document = {"tolerance": 1e-9, "cases": {name: stored(name) for name in CASES}}
    text = json.dumps(document, separators=(",", ":")) + "\n"
    if "--check" in sys.argv:
        sys.exit(text != FIXTURE.read_text())
    FIXTURE.write_text(text)
