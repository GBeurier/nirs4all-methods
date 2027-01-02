# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Pinned FITPACK augmentation and its persistent timing worker."""

import json
import platform
import sys
from functools import partial
from importlib.metadata import version

import numpy as np

from benchmarks.cross_binding.paired_operator_timing import repeated_call

PACKAGES = {"numpy": "1.26.4", "scipy": "1.11.4"}


def spline_smoothing(x):
    from scipy.interpolate import UnivariateSpline

    channels = np.arange(x.shape[1])
    return np.stack(
        [
            UnivariateSpline(channels, row, k=3, s=1 / len(channels))(channels)
            for row in x
        ]
    )


def bounded_spline_smoothing(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Compare FITPACK smoothing within its budget and interpolation otherwise.

    Keep the raw out-of-domain curves in the receipt. The choice of smoothing
    factor depends only on the SciPy fit and the measured spectrum.
    """
    from scipy.interpolate import UnivariateSpline

    values = spline_smoothing(x)
    channels = np.arange(x.shape[1])
    limit = 1.01 / len(channels)
    rss = np.sum((values - x) ** 2, axis=1)
    retries = []
    for i in np.flatnonzero(rss > limit):
        retries.append(
            {"row": int(i), "rss": float(rss[i]), "curve": values[i].tolist()}
        )
        values[i] = UnivariateSpline(channels, x[i], k=3, s=0)(channels)
    return values, {"rss_limit": limit, "retry_s": 0, "retried_rows": retries}


def main():
    versions = {name: version(name) for name in PACKAGES}
    if versions != PACKAGES:
        raise ValueError(f"Unexpected spline reference runtime: {versions}")
    print(
        json.dumps({"identity": {"python": platform.python_version(), **versions}}),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        x = np.asarray(request["x"], dtype=np.float64)
        values, elapsed_ms = repeated_call(
            partial(spline_smoothing, x), request["repetitions"]
        )
        print(
            json.dumps({"values": values.tolist(), "operator_ms": elapsed_ms}),
            flush=True,
        )


if __name__ == "__main__":
    main()
