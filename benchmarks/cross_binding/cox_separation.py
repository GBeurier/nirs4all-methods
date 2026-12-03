"""Verify the independently measured direction for the PLS-Cox refusal cell."""

import numpy as np
from benchmarks.cross_binding.replay_evidence import read_output

SCENARIO = "pls_cox/synthetic-registry/wide-student-t-seed24570-v1"
MESSAGE = "PLS-Cox risk sets are strictly separated and the likelihood has no finite optimum"
STATUS = 8  # N4M_ERR_CONVERGENCE_FAILED
CERTIFICATE = "strict-cox-risk-set-order"
MINIMUM_MARGIN = 1e-10


def certificate_margin(x, times, events, components, direction):
    """Reconstruct the score subspace and check every nontrivial risk set."""
    from sklearn.cross_decomposition import PLSRegression

    times = np.asarray(times).ravel()
    events = np.asarray(events).ravel() > 0
    direction = np.asarray(direction).ravel()
    if direction.shape != times.shape:
        raise ValueError("the Cox certificate must have one score per sample")
    centered = direction - direction.mean()
    maximum = np.max(np.abs(centered))
    if not maximum > 0.0:
        raise ValueError("the Cox certificate direction must be nonconstant")
    centered /= maximum

    hazard = np.zeros_like(times)
    for event_time in np.unique(times[events]):
        risk = times >= event_time
        hazard[risk] += np.count_nonzero(events & (times == event_time)) / risk.sum()
    martingale = events.astype(np.float64) - hazard
    deviance_term = martingale.copy()
    deviance_term[events] += np.log(hazard[events])
    deviance = np.sign(martingale) * np.sqrt(np.maximum(0.0, -2.0 * deviance_term))

    scale = x.std(axis=0)
    standardized = (x - x.mean(axis=0)) / np.where(scale > 0.0, scale, 1.0)
    projection = PLSRegression(n_components=components, scale=False)
    scores = projection.fit_transform(standardized, deviance)[0]
    reconstructed = scores @ np.linalg.lstsq(scores, centered, rcond=None)[0]
    if not np.allclose(centered, reconstructed, rtol=0.0, atol=1e-10):
        raise ValueError("the Cox certificate does not lie in the reconstructed PLS score subspace")

    margins = []
    for i in np.flatnonzero(events):
        risk = times >= times[i]
        risk[i] = False
        if np.any(risk):
            margins.append(reconstructed[i] - np.max(reconstructed[risk]))
    if not margins or min(margins) <= MINIMUM_MARGIN:
        raise ValueError("the Cox certificate does not strictly order every nontrivial risk set")
    return float(min(margins))


def receipt_margin(root, cell):
    scenario = cell["scenario"]
    inputs = scenario["inputs"]
    x, times, events = (read_output(root, inputs[key]) for key in ("X", "sample_weights", "y_labels"))
    reference = cell["operands"][cell["canonical_reference"]]["output"]
    return certificate_margin(
        x, times, events, scenario["parameters"]["n_components"], read_output(root, reference)
    )
