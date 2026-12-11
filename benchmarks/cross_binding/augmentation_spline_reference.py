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
