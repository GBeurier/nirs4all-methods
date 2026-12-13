# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Domain of a qualification fixture: realistic NIRS spectra or other data.

The pass rule of a method (``method_verdict``) needs at least one realistic NIRS-domain
fixture among its scored primary fixtures. A spectral operand qualifies when it looks
like near-infrared spectra, measured on the fit partition:

* at least ``MIN_CHANNELS`` channels and ``MIN_ROWS`` rows, all finite;
* neighbouring channels move together across samples (median adjacent-channel
  correlation at least ``MIN_ADJACENT_CORRELATION``);
* each spectrum is smooth along the axis (median lag-one autocorrelation of the
  row-centred spectra at least ``MIN_ROW_AUTOCORRELATION``), which excludes
  low-rank matrices with random loadings;
* a few latent factors carry the variance (the first ``FACTORS`` principal
  components explain at least ``MIN_EXPLAINED`` of the column-centred variance).

The deterministic ``latent_reflectance`` designs of ``qualification_scenarios``
(``pls-reflectance-wide-v1``: 0.997, 0.996, 0.983) and smooth band spectra qualify;
Gaussian, Student-t and uniform matrices do not. Fixtures whose operands are derived
from such spectra (predictions, scores, labels) are declared by the case that builds
them, with ``derived=True``.
"""

from __future__ import annotations

import numpy as np

NIRS = "nirs"
OTHER = "other"
MIN_CHANNELS = 100
MIN_ROWS = 10
MIN_ADJACENT_CORRELATION = 0.9
MIN_ROW_AUTOCORRELATION = 0.9
FACTORS = 5
MIN_EXPLAINED = 0.95


def spectral_statistics(x):
    """Adjacent-channel correlation, row autocorrelation and explained variance of ``x``."""
    x = np.asarray(x, dtype=np.float64)
    centred = x - x.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.sqrt((centred**2).sum(axis=0))
        adjacent = (centred[:, :-1] * centred[:, 1:]).sum(axis=0) / (scale[:-1] * scale[1:])
        rows = x - x.mean(axis=1, keepdims=True)
        autocorrelation = (rows[:, :-1] * rows[:, 1:]).sum(axis=1) / (rows**2).sum(axis=1)
    energy = np.linalg.svd(centred, compute_uv=False) ** 2
    explained = energy[:FACTORS].sum() / energy.sum() if energy.sum() > 0 else 0.0
    return {
        "adjacent_correlation": float(np.nanmedian(adjacent)) if np.isfinite(adjacent).any() else 0.0,
        "row_autocorrelation": (
            float(np.nanmedian(autocorrelation)) if np.isfinite(autocorrelation).any() else 0.0
        ),
        "explained_variance": float(explained),
    }


def classify(x=None, *, derived=False):
    """``NIRS`` for a realistic NIRS-domain spectral operand (or a declared derivation)."""
    if derived:
        return NIRS
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < MIN_ROWS or x.shape[1] < MIN_CHANNELS or not np.isfinite(x).all():
        return OTHER
    stats = spectral_statistics(x)
    return NIRS if (
        stats["adjacent_correlation"] >= MIN_ADJACENT_CORRELATION
        and stats["row_autocorrelation"] >= MIN_ROW_AUTOCORRELATION
        and stats["explained_variance"] >= MIN_EXPLAINED
    ) else OTHER
