# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Interval Random Frog against its primary, the authors' libPLS 1.95 ``irf.m``.

``irf.m`` (Yun et al. 2013, vendored in bindings/octave/libPLS_1.95) runs in
GNU Octave through ``octave/run_irf.m`` with its ``randperm``, ``randn`` and
``rand`` calls recorded; the records are replayed through the native ``draws``
fit input, as for the other libPLS selectors.
"""

from __future__ import annotations

from functools import partial

# irf.m reports the first ten ranked windows (top10) and fails below ten.
MIN_WINDOWS = 10
PRETREATMENT = ("center", "autoscaling")
PROFILES = (
    {
        "n_components": 3,
        "pretreatment": 0,
        "n_iterations": 40,
        "window_size": 5,
        "initial_intervals": 4,
    },
    {
        "n_components": 5,
        "pretreatment": 1,
        "n_iterations": 60,
        "window_size": 8,
        "initial_intervals": 6,
    },
)
TRACES = (
    ("probability", "probability"),
    ("RMSEP", "rmsecv_by_iteration"),
    ("nIntervals", "n_intervals_by_iteration"),
    ("Intervalsrank", "interval_rank"),
    ("RMSECV", "rmsecv_by_size"),
)


def run(lane, X, y, params, seed):
    out = lane.run_octave("run_irf", "irf", X, y, params, seed)
    out["result"]["selected"] = out["result"]["vsel"]
    out["versions"]["source"] = "libPLS 1.95 irf.m (Yun et al. 2013)"
    return out


def profile(base: dict, n_features: int) -> dict | None:
    """The profile fitted to the design: at least ten windows, or None."""
    width = min(base["window_size"], n_features - MIN_WINDOWS + 1)
    if width < 1:
        return None
    windows = n_features - width + 1
    return {
        **base,
        "window_size": width,
        "initial_intervals": min(base["initial_intervals"], windows),
    }


def cases(lane):
    """Two profiles per seeded band design with at least ten windows."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})
    for seed, shape in designs:
        for base in PROFILES:
            reference_params = profile(base, shape[1])
            if reference_params is None:
                continue
            params = {
                **reference_params,
                "pretreatment": PRETREATMENT[reference_params["pretreatment"]],
            }
            yield lane.Case(
                "selection.irf",
                "libPLS 1.95 irf (primary)",
                "IRF",
                params,
                reference_params,
                partial(run, lane),
                list(TRACES),
                seed,
                shape,
                uses_draws=False,
                deterministic=True,
                reference_id="gnu-octave-libpls-1-95-irf",
            )
