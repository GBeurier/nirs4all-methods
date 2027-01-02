"""Device kernels of the moment sweep. They need an NVIDIA card, so this file is outside the suite of GitHub Actions.

    N4M_LIB_PATH=build/cuda-on/cpp/src/libn4m.so python -m pytest parity/cuda -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def test_cuda_pls_many_batched_precedes_parallel_and_legacy_overrides():
    root = Path(__file__).resolve().parents[2]
    cuda_lib = Path(os.environ["N4M_LIB_PATH"])

    code = r"""
import json
import os
import numpy as np
from n4m._impl import native as n4m

plan = n4m.moment_screen_backend_recommendation(
    96,
    16,
    head="pls",
    cuda_available=None,
    min_cuda_product=1,
    cuda_pls_min_device_features=1,
    cuda_pls_many_batched=True,
)
if not plan["loaded_cuda_available"]:
    raise SystemExit("N4M_LIB_PATH must name a cuda-on build on a machine with an NVIDIA card")

rng = np.random.default_rng(20260608)
X = rng.standard_normal((96, 16))
y = 0.7 * X[:, 0] - 0.25 * X[:, 5] + 0.05 * rng.standard_normal(X.shape[0])
folds = np.arange(X.shape[0], dtype=np.int32) % 4

def run_once():
    res = n4m.sweep_run(
        X,
        y,
        cv=4,
        fold_ids=folds,
        ridge_lambdas=(),
        pls_components=(1, 2),
        heads=("pls",),
        scale_x=False,
        score_only=True,
        cuda_pls_parallel_folds=True,
        cuda_pls_min_device_features=1,
        cuda_pls_many_batched=True,
    )
    return {
        "candidate_scores": np.asarray(res["candidate_scores"], dtype=float).tolist(),
        "selected_cv_rmse": float(res["selected_cv_rmse"]),
        "n_pls_moment_cv_fits": int(res["n_pls_moment_cv_fits"]),
        "n_pls_moment_cuda_device_cv_fits": int(
            res["n_pls_moment_cuda_device_cv_fits"]
        ),
        "n_pls_moment_cuda_parallel_fold_batches": int(
            res["n_pls_moment_cuda_parallel_fold_batches"]
        ),
        "n_pls_moment_cuda_parallel_fold_jobs": int(
            res["n_pls_moment_cuda_parallel_fold_jobs"]
        ),
        "n_pls_moment_cuda_many_batched_batches": int(
            res["n_pls_moment_cuda_many_batched_batches"]
        ),
        "n_pls_moment_cuda_many_batched_jobs": int(
            res["n_pls_moment_cuda_many_batched_jobs"]
        ),
    }

def run_full_once():
    res = n4m.sweep_run(
        X,
        y,
        cv=4,
        fold_ids=folds,
        ridge_lambdas=(),
        pls_components=(1, 2),
        heads=("pls",),
        scale_x=False,
        score_only=False,
        cuda_pls_parallel_folds=True,
        cuda_pls_min_device_features=1,
        cuda_pls_many_batched=True,
    )
    return {
        "candidate_scores": np.asarray(res["candidate_scores"], dtype=float).tolist(),
        "oof_predictions": np.asarray(res["oof_predictions"], dtype=float).tolist(),
        "predictions": np.asarray(res["predictions"], dtype=float).tolist(),
        "coefficients": np.asarray(res["coefficients"], dtype=float).tolist(),
        "intercept": np.asarray(res["intercept"], dtype=float).tolist(),
        "selected_cv_rmse": float(res["selected_cv_rmse"]),
        "n_pls_moment_cv_fits": int(res["n_pls_moment_cv_fits"]),
        "n_pls_moment_cuda_device_cv_fits": int(
            res["n_pls_moment_cuda_device_cv_fits"]
        ),
        "n_pls_moment_cuda_parallel_fold_batches": int(
            res["n_pls_moment_cuda_parallel_fold_batches"]
        ),
        "n_pls_moment_cuda_parallel_fold_jobs": int(
            res["n_pls_moment_cuda_parallel_fold_jobs"]
        ),
        "n_pls_moment_cuda_many_batched_batches": int(
            res["n_pls_moment_cuda_many_batched_batches"]
        ),
        "n_pls_moment_cuda_many_batched_jobs": int(
            res["n_pls_moment_cuda_many_batched_jobs"]
        ),
        "n_pls_moment_final_fits": int(res["n_pls_moment_final_fits"]),
        "n_pls_moment_cuda_device_final_fits": int(
            res["n_pls_moment_cuda_device_final_fits"]
        ),
        "n_pls_moment_host_final_fits": int(
            res["n_pls_moment_host_final_fits"]
        ),
    }

many_first = run_once()
os.environ["N4M_CUDA_PLS_MANY_LEGACY"] = "1"
legacy_override = run_once()
os.environ.pop("N4M_CUDA_PLS_MANY_LEGACY", None)

full_many = run_full_once()
os.environ["N4M_CUDA_PLS_MANY_LEGACY"] = "1"
full_legacy = run_full_once()
os.environ.pop("N4M_CUDA_PLS_MANY_LEGACY", None)

campaign_chains = [
    [("identity", ())],
    [("savgol_smooth", (5, 2))],
    [("finite_difference", (1,))],
    [("savgol_smooth", (5, 2)), ("finite_difference", (1,))],
]

def campaign_signature(report):
    rows = []
    for row in report["top_candidates"]:
        rows.append((
            int(row["chain_id"]),
            str(row["head"]),
            int(round(float(row["param"]))),
            float(row["cv_rmse"]),
        ))
    return sorted(rows)

def summarize_campaign(report):
    return {
        "signature": campaign_signature(report),
        "n_chunks": int(report["n_chunks"]),
        "n_chunk_score_calls": int(report["n_chunk_score_calls"]),
        "n_candidates": int(report["n_candidates"]),
        "n_pls_moment_cv_fits": int(report["n_pls_moment_cv_fits"]),
        "n_pls_moment_cuda_device_cv_fits": int(
            report["n_pls_moment_cuda_device_cv_fits"]
        ),
        "n_pls_moment_cuda_parallel_fold_batches": int(
            report["n_pls_moment_cuda_parallel_fold_batches"]
        ),
        "n_pls_moment_cuda_parallel_fold_jobs": int(
            report["n_pls_moment_cuda_parallel_fold_jobs"]
        ),
        "n_pls_moment_cuda_many_batched_batches": int(
            report["n_pls_moment_cuda_many_batched_batches"]
        ),
        "n_pls_moment_cuda_many_batched_jobs": int(
            report["n_pls_moment_cuda_many_batched_jobs"]
        ),
        "n_pls_moment_score_batch_calls": int(
            report["n_pls_moment_score_batch_calls"]
        ),
        "n_pls_moment_score_batch_jobs": int(
            report["n_pls_moment_score_batch_jobs"]
        ),
    }

def run_campaign():
    return n4m.aom_chain_score_campaign(
        X,
        y,
        chains=campaign_chains,
        cv=4,
        fold_ids=folds,
        ridge_lambdas=(),
        pls_components=(1, 2),
        heads=("pls",),
        scale_x=False,
        moment_policy="force_moments",
        pls_score_mode="cv",
        chain_chunk_size=2,
        top_k=8,
        cuda_pls_parallel_folds=True,
        cuda_pls_min_device_features=1,
        cuda_pls_many_batched=True,
    )

campaign_many = summarize_campaign(run_campaign())
os.environ["N4M_CUDA_PLS_MANY_LEGACY"] = "1"
campaign_legacy = summarize_campaign(run_campaign())
os.environ.pop("N4M_CUDA_PLS_MANY_LEGACY", None)

t = np.arange(24, dtype=np.float64)
X_bad = np.ascontiguousarray(
    np.column_stack([t, t + 1.0, 2.0 * t + 3.0]), dtype=np.float64
)
y_bad = 0.5 * X_bad[:, 0] - X_bad[:, 1]
folds_bad = np.arange(X_bad.shape[0], dtype=np.int32) % 2
recovered = n4m.aom_chain_sweep_run(
    X_bad,
    y_bad,
    [["identity"], ["identity"]],
    cv=2,
    fold_ids=folds_bad,
    ridge_lambdas=[],
    pls_components=[1, 2],
    heads=("pls",),
    scale_x=False,
    moment_policy="force_moments",
    score_only=True,
    cuda_pls_min_device_features=1,
    cuda_pls_many_batched=True,
)
single_sweep_recovered = n4m.sweep_run(
    X_bad,
    y_bad,
    cv=2,
    fold_ids=folds_bad,
    ridge_lambdas=[],
    pls_components=[1, 2],
    heads=("pls",),
    scale_x=False,
    score_only=True,
    cuda_pls_parallel_folds=True,
    cuda_pls_min_device_features=1,
)
single_cv_recovered = n4m.pls_cross_validate(
    X_bad,
    y_bad,
    cv=2,
    fold_ids=folds_bad,
    component_grid=[1, 2],
    score_only=True,
    cuda_pls_parallel_folds=True,
    cuda_pls_min_device_features=1,
)

def summarize_single(res):
    return {
        "candidate_scores": np.asarray(res["candidate_scores"], dtype=float).tolist(),
        "n_pls_moment_cv_fits": int(res["n_pls_moment_cv_fits"]),
        "n_pls_moment_host_cv_fits": int(
            res["n_pls_moment_host_cv_fits"]
        ),
        "n_pls_moment_cuda_device_cv_fits": int(
            res["n_pls_moment_cuda_device_cv_fits"]
        ),
        "n_pls_moment_cuda_parallel_fold_batches": int(
            res["n_pls_moment_cuda_parallel_fold_batches"]
        ),
        "n_pls_moment_cuda_parallel_fold_jobs": int(
            res["n_pls_moment_cuda_parallel_fold_jobs"]
        ),
        "n_pls_materialized_cv_fits": int(res["n_pls_materialized_cv_fits"]),
    }

print(json.dumps({
    "many_first": many_first,
    "legacy_override": legacy_override,
    "full_many": full_many,
    "full_legacy": full_legacy,
    "campaign_many": campaign_many,
    "campaign_legacy": campaign_legacy,
    "recovered": {
        "candidate_scores": np.asarray(
            recovered["candidate_scores"], dtype=float
        ).tolist(),
        "n_pls_moment_cv_fits": int(recovered["n_pls_moment_cv_fits"]),
        "n_pls_moment_host_cv_fits": int(
            recovered["n_pls_moment_host_cv_fits"]
        ),
        "n_pls_moment_cuda_device_cv_fits": int(
            recovered["n_pls_moment_cuda_device_cv_fits"]
        ),
        "n_pls_moment_score_batch_calls": int(
            recovered["n_pls_moment_score_batch_calls"]
        ),
        "n_pls_moment_score_batch_jobs": int(
            recovered["n_pls_moment_score_batch_jobs"]
        ),
        "n_pls_moment_cuda_many_batched_batches": int(
            recovered["n_pls_moment_cuda_many_batched_batches"]
        ),
        "n_pls_moment_cuda_many_batched_jobs": int(
            recovered["n_pls_moment_cuda_many_batched_jobs"]
        ),
    },
    "single_sweep_recovered": summarize_single(single_sweep_recovered),
    "single_cv_recovered": summarize_single(single_cv_recovered),
}))
"""

    env = os.environ.copy()
    env["N4M_LIB_PATH"] = str(cuda_lib)
    env["PYTHONPATH"] = str(root / "bindings/python/src")
    env.pop("N4M_CUDA_PLS_MANY_LEGACY", None)
    env.pop("N4M_CUDA_PLS_MANY_BATCHED", None)
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        text=True,
    )
    payload = json.loads(out)

    many_first = payload["many_first"]
    legacy_override = payload["legacy_override"]
    n_cv = many_first["n_pls_moment_cv_fits"]
    assert n_cv == 4
    assert many_first["n_pls_moment_cuda_device_cv_fits"] == n_cv
    assert many_first["n_pls_moment_cuda_parallel_fold_batches"] == 0
    assert many_first["n_pls_moment_cuda_parallel_fold_jobs"] == 0
    assert many_first["n_pls_moment_cuda_many_batched_batches"] == 1
    assert many_first["n_pls_moment_cuda_many_batched_jobs"] == n_cv

    assert legacy_override["n_pls_moment_cuda_device_cv_fits"] == n_cv
    assert legacy_override["n_pls_moment_cuda_parallel_fold_batches"] == 1
    assert legacy_override["n_pls_moment_cuda_parallel_fold_jobs"] == n_cv
    assert legacy_override["n_pls_moment_cuda_many_batched_batches"] == 0
    assert legacy_override["n_pls_moment_cuda_many_batched_jobs"] == 0
    np.testing.assert_allclose(
        legacy_override["candidate_scores"],
        many_first["candidate_scores"],
        rtol=1e-10,
        atol=1e-10,
    )
    assert legacy_override["selected_cv_rmse"] == pytest.approx(
        many_first["selected_cv_rmse"], rel=1e-10, abs=1e-10
    )

    full_many = payload["full_many"]
    full_legacy = payload["full_legacy"]
    n_cv = full_many["n_pls_moment_cv_fits"]
    assert n_cv == 4
    assert full_many["n_pls_moment_cuda_device_cv_fits"] == n_cv
    assert full_many["n_pls_moment_cuda_parallel_fold_batches"] == 0
    assert full_many["n_pls_moment_cuda_parallel_fold_jobs"] == 0
    assert full_many["n_pls_moment_cuda_many_batched_batches"] == 1
    assert full_many["n_pls_moment_cuda_many_batched_jobs"] == n_cv
    assert full_many["n_pls_moment_final_fits"] == 1
    assert full_many["n_pls_moment_cuda_device_final_fits"] == 1
    assert full_many["n_pls_moment_host_final_fits"] == 0

    assert full_legacy["n_pls_moment_cv_fits"] == n_cv
    assert full_legacy["n_pls_moment_cuda_device_cv_fits"] == n_cv
    assert full_legacy["n_pls_moment_cuda_parallel_fold_batches"] == 1
    assert full_legacy["n_pls_moment_cuda_parallel_fold_jobs"] == n_cv
    assert full_legacy["n_pls_moment_cuda_many_batched_batches"] == 0
    assert full_legacy["n_pls_moment_cuda_many_batched_jobs"] == 0
    assert full_legacy["n_pls_moment_final_fits"] == full_many[
        "n_pls_moment_final_fits"
    ]
    assert full_legacy["n_pls_moment_cuda_device_final_fits"] == full_many[
        "n_pls_moment_cuda_device_final_fits"
    ]
    assert full_legacy["n_pls_moment_host_final_fits"] == full_many[
        "n_pls_moment_host_final_fits"
    ]
    for key in (
        "candidate_scores",
        "oof_predictions",
        "predictions",
        "coefficients",
        "intercept",
    ):
        np.testing.assert_allclose(
            full_legacy[key],
            full_many[key],
            rtol=1e-10,
            atol=1e-10,
        )
    assert full_legacy["selected_cv_rmse"] == pytest.approx(
        full_many["selected_cv_rmse"], rel=1e-10, abs=1e-10
    )

    campaign_many = payload["campaign_many"]
    campaign_legacy = payload["campaign_legacy"]
    assert campaign_many["n_chunks"] == 2
    assert campaign_many["n_chunk_score_calls"] == 2
    assert campaign_many["n_candidates"] == 8
    assert campaign_many["n_pls_moment_score_batch_calls"] == 2
    assert campaign_many["n_pls_moment_score_batch_jobs"] == 16
    assert campaign_many["n_pls_moment_cv_fits"] == 16
    assert campaign_many["n_pls_moment_cuda_device_cv_fits"] == 16
    assert campaign_many["n_pls_moment_cuda_parallel_fold_batches"] == 0
    assert campaign_many["n_pls_moment_cuda_parallel_fold_jobs"] == 0
    assert campaign_many["n_pls_moment_cuda_many_batched_batches"] == 2
    assert campaign_many["n_pls_moment_cuda_many_batched_jobs"] == 16

    assert campaign_legacy["n_chunks"] == campaign_many["n_chunks"]
    assert campaign_legacy["n_chunk_score_calls"] == campaign_many[
        "n_chunk_score_calls"
    ]
    assert campaign_legacy["n_candidates"] == campaign_many["n_candidates"]
    assert campaign_legacy["n_pls_moment_score_batch_calls"] == campaign_many[
        "n_pls_moment_score_batch_calls"
    ]
    assert campaign_legacy["n_pls_moment_score_batch_jobs"] == campaign_many[
        "n_pls_moment_score_batch_jobs"
    ]
    assert campaign_legacy["n_pls_moment_cuda_device_cv_fits"] == campaign_many[
        "n_pls_moment_cuda_device_cv_fits"
    ]
    assert campaign_legacy["n_pls_moment_cuda_parallel_fold_batches"] == 2
    assert campaign_legacy["n_pls_moment_cuda_parallel_fold_jobs"] == 16
    assert campaign_legacy["n_pls_moment_cuda_many_batched_batches"] == 0
    assert campaign_legacy["n_pls_moment_cuda_many_batched_jobs"] == 0
    np.testing.assert_allclose(
        [row[3] for row in campaign_legacy["signature"]],
        [row[3] for row in campaign_many["signature"]],
        rtol=1e-10,
        atol=1e-10,
    )
    assert [row[:3] for row in campaign_legacy["signature"]] == [
        row[:3] for row in campaign_many["signature"]
    ]

    # A retry on degenerate data runs on the device too, whether it succeeds or not.
    recovered = payload["recovered"]
    recovered_scores = np.asarray(recovered["candidate_scores"], dtype=float)
    assert np.all(np.isfinite(recovered_scores[recovered_scores[:, 3] == 1.0, 4]))
    assert np.all(np.isinf(recovered_scores[recovered_scores[:, 3] == 2.0, 4]))
    assert recovered["n_pls_moment_score_batch_calls"] == 1
    assert recovered["n_pls_moment_score_batch_jobs"] == 4
    assert recovered["n_pls_moment_cuda_many_batched_batches"] == 1
    assert recovered["n_pls_moment_cuda_many_batched_jobs"] == 4
    assert recovered["n_pls_moment_cuda_device_cv_fits"] == 6
    assert recovered["n_pls_moment_host_cv_fits"] == 0
    assert recovered["n_pls_moment_cv_fits"] == 6

    single_sweep = payload["single_sweep_recovered"]
    single_cv = payload["single_cv_recovered"]
    for row in (single_sweep, single_cv):
        scores = np.asarray(row["candidate_scores"], dtype=float)
        assert np.isfinite(scores[0, 3])
        assert np.isinf(scores[1, 3])
        assert row["n_pls_moment_cv_fits"] == 3
        assert row["n_pls_moment_host_cv_fits"] == 0
        assert row["n_pls_moment_cuda_device_cv_fits"] == 3
        assert row["n_pls_moment_cuda_parallel_fold_batches"] == 1
        assert row["n_pls_moment_cuda_parallel_fold_jobs"] == 2
        assert row["n_pls_materialized_cv_fits"] == 0
    np.testing.assert_allclose(
        single_cv["candidate_scores"],
        single_sweep["candidate_scores"],
        rtol=1e-8,
        atol=1e-6,
    )
