"""Canonical pls4all benchmark backend driven by parity_timing.MethodSpec."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from benchmarks.cross_binding.cox_separation import MESSAGE as COX_REFUSAL

from _common import (parse_args, time_runs_seeded, emit_record,
                       load_dataset, collect_versions, _safe_version)
from bench_registry_common import (adapted_params, benchmark_inputs,
                                   load_method)


def main():
    algo, csv_dir, n, p, nc, runs, seed_base, pred_path = parse_args()
    import pls4all
    from pls4all._ffi import lib

    method = load_method(algo)
    last_seed = None

    def fit_predict(seed: int) -> np.ndarray:
        nonlocal last_seed
        last_seed = seed
        X, y = load_dataset(csv_dir, n, p, seed)
        params = adapted_params(method, n, p, nc)
        Y, extras = benchmark_inputs(method, X, y, params, seed)
        with pls4all.Context() as ctx, pls4all.Config() as cfg:
            # Match the R/MATLAB dispatcher defaults (center_*=True,
            # scale_*=False) so cross-binding parity holds for classifier
            # methods. See bench_cpp.py for the full explanation.
            cfg.center_x = True
            cfg.scale_x = False
            cfg.center_y = True
            cfg.scale_y = False
            result = method.pls4all_fn(ctx, cfg, X, Y, **params, **extras)
            try:
                return np.asarray(result.matrix(method.prediction_key))
            finally:
                result.close()

    native_revision = lib.n4m_get_git_revision()
    native_library_sha256 = sha256(Path(lib._name).read_bytes()).hexdigest()
    versions = collect_versions("Python",
                                  pls4all=pls4all.__version__, libn4m=pls4all.version(),
                                  build=pls4all.build_info(),
                                  native_revision=native_revision.decode() if native_revision else None,
                                  native_library_sha256=native_library_sha256,
                                  numpy=_safe_version("numpy"),
                                  registry_method=algo)
    def cox_separation(error):
        return (algo == "pls_cox" and isinstance(error, pls4all.Pls4allError)
                and error.status == pls4all.Status.ERR_CONVERGENCE_FAILED
                and error.last_error == COX_REFUSAL)

    try:
        stats, last_preds = time_runs_seeded(
            fit_predict, runs, seed_base, auxiliary_refusal=cox_separation)
    except pls4all.Pls4allError as error:
        if not cox_separation(error) or last_seed != seed_base:
            raise
        versions["native_status"] = error.status
        print(json.dumps({"ok": False, "reason": error.last_error, "versions": versions,
                          "prediction_seed": seed_base}))
        return
    emit_record(stats, last_preds, pred_path, versions)


if __name__ == "__main__":
    main()
