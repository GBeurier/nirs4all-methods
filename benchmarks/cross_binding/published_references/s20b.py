# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stock calls for the reviewed preprocessing and splitter profiles."""

from unittest.mock import patch

import numpy as np

from benchmarks.cross_binding.conditioning_budget import EXACT_CHANNEL_LIMIT
from benchmarks.cross_binding.published_references import runtime, sources


def dtw_warp(reference, spectra):
    from dtaidistance import dtw

    return np.stack(
        [dtw.warp(row, reference, inner_dist="euclidean")[0] for row in spectra]
    )


def beads_baseline(spectra, **options):
    from pybaselines import Baseline

    model = Baseline()
    return np.stack(
        [model.beads(row, fit_parabola=True, **options)[0] for row in spectra]
    )


def beads_baseline_with_condition(spectra, **options):
    """Observe the normal matrices passed to stock pybaselines' linear solve."""
    from pybaselines import misc

    width = spectra.shape[1]
    if width > EXACT_CHANNEL_LIMIT:
        raise ValueError(
            f"BEADS exact condition measurement is unavailable at width {width}"
        )
    conditions = []
    solve_banded, spsolve = misc.solve_banded, misc.spsolve

    def observe_banded(bandwidths, bands, *args, **kwargs):
        lower, upper = bandwidths
        columns = np.arange(width)
        normal = np.zeros((width, width))
        for offset in range(-upper, lower + 1):
            j = columns[max(0, -offset) : min(width, width - offset)]
            normal[j + offset, j] = bands[upper + offset, j]
        conditions.append(float(np.linalg.cond(normal, p=2)))
        return solve_banded(bandwidths, bands, *args, **kwargs)

    def observe_sparse(normal, *args, **kwargs):
        conditions.append(float(np.linalg.cond(normal.toarray(), p=2)))
        return spsolve(normal, *args, **kwargs)

    hook, observer = (
        ("solve_banded", observe_banded)
        if misc._HAS_NUMBA
        else ("spsolve", observe_sparse)
    )
    with patch.object(misc, hook, observer):
        baseline = beads_baseline(spectra, **options)
    if not conditions:
        raise RuntimeError("The BEADS reference did not expose a normal-system solve")
    return baseline, max(conditions)


def grouped_epo(calibration, groups, query, n_components):
    from chemotools.projection import ExternalParameterOrthogonalization

    model = ExternalParameterOrthogonalization(n_components=n_components)
    return model.fit(calibration, X_external=calibration, sample_ids=groups).transform(
        query
    )


def absorbance_conversion(spectra, input_unit, output_unit):
    from chemotools.physics import IntensityConversion

    return IntensityConversion(
        input_unit=input_unit, output_unit=output_unit
    ).fit_transform(spectra)


def specproc_transfer(operation, source, target, query, *, radius=None):
    params = {} if radius is None else {"radius": radius}
    return runtime.run_r(
        "s20b_transfer",
        operation,
        {"source": source, "target": target, "evaluate": query},
        params,
    )


def spxy(x, y, n_train):
    run = runtime.run_octave(
        "spxy_ios",
        "spxy",
        {"x": x, "y": y},
        {"n_train": n_train},
        sources={"spxy.m": sources.locate("ios/spxy.m")},
    )
    return tuple(
        run.outputs[key].ravel().astype(np.int64) - 1 for key in ("train", "test")
    )
