# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published alignment references: R dtw, the authors' COW (WarpingTB) and icoshift 3.0 under GNU Octave, pyicoshift."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.published_references import runtime, sources

DTW_R = "R dtw::dtw"
COW_AUTHORS = "Octave authors' cow.m (WarpingTB)"
ICOSHIFT_AUTHORS = "Octave authors' icoshift.m 3.0"
ICOSHIFT_PY = "Python pyicoshift"

# The native DTW is the unit-step ("symmetric1") alignment with an absolute-difference local cost.
DTW_MAPPING = {
    "reference": "target vector y",
    "cost": "|x - y| (dist.method Euclidean on scalars)",
    "steps": "symmetric1",
}
# The native COW uses cow.m's layout: segments of interval_size intervals sharing their boundary points.
COW_MAPPING = {
    "interval_size": "segment = interval_size + 1 points, boundaries shared",
    "max_shift": "slack",
}
ICOSHIFT_MAPPING = {
    "interval_size": "explicit interval list of that length (remainder as a last short interval)",
    "max_shift": "n",
    "edge filling": "options(2) = 1, previous point",
    "Octave": "octave_ifft/ifft.m returns MATLAB's real ifft of conjugate-symmetric input",
}
PYICOSHIFT_DIVERGENCE = (
    "pyicoshift 0.0.3 (end-exclusive intervals, fill 'adjacent') reproduces the authors' shifts on the full-length "
    "campaign intervals but leaves a shorter last interval unshifted and selects other shifts on smooth random-walk "
    "spectra (max abs difference 2.5 to 7.1)"
)


def native_alignment(
    role: str, reference: np.ndarray, evaluate: np.ndarray, **options
) -> np.ndarray:
    from n4m import roles

    estimator = getattr(roles, role)(reference=list(map(float, reference)), **options)
    return np.asarray(estimator.fit(evaluate).transform(evaluate))


def dtw_r(
    reference: np.ndarray, evaluate: np.ndarray, *, step_pattern: str = "symmetric1"
) -> runtime.Run:
    return runtime.run_r(
        "alignment",
        "dtw_path",
        {"reference": reference[None, :], "evaluate": evaluate},
        {"step_pattern": step_pattern},
    )


def cow_authors(
    reference: np.ndarray,
    evaluate: np.ndarray,
    *,
    segment: int,
    slack: int,
    power: int = 1,
) -> runtime.Run:
    """The authors' cow.m; ``segment`` counts points, so a native ``interval_size`` w is ``segment = w + 1``."""
    return runtime.run_octave(
        "cow_authors",
        "cow",
        {"reference": reference[None, :], "evaluate": evaluate},
        {"segment": segment, "slack": slack, "power": power},
        sources={"WarpingTB.zip": sources.locate("warping/WarpingTB.zip")},
    )


def icoshift_authors(
    reference: np.ndarray, evaluate: np.ndarray, *, interval: int, max_shift: int
) -> runtime.Run:
    return runtime.run_octave(
        "icoshift_authors",
        "icoshift",
        {"reference": reference[None, :], "evaluate": evaluate},
        {"interval": interval, "max_shift": max_shift, "fill": 1},
        sources={"icoshift3.zip": sources.locate("icoshift/icoshift3.zip")},
    )


def icoshift_python(
    reference: np.ndarray, evaluate: np.ndarray, *, interval: int, max_shift: int,
    whole: bool = False,
) -> np.ndarray:
    """pyicoshift (a Python port of the authors' MATLAB code) with explicit equal intervals and previous-point filling."""
    import logging

    from pyicoshift import Icoshift

    logging.disable(logging.CRITICAL)
    try:
        aligner = Icoshift()
        aligner.signals = [np.asarray(row, dtype=np.float64) for row in evaluate]
        aligner.target = np.asarray(reference, dtype=np.float64)
        width = evaluate.shape[1]
        # pyicoshift interval tuples are end-exclusive.
        if not whole:
            aligner.inter = [
                (lo, min(lo + interval, width)) for lo in range(0, width, interval)
            ]
        aligner.max_shift = int(width // 2 if whole else max_shift)
        aligner.fill_mode = "adjacent"
        aligner.run()
        return np.asarray(aligner.result, dtype=np.float64)
    finally:
        logging.disable(logging.NOTSET)
