"""Python wrappers for the universal method-result handle and the
per-method fit entry points exposed in n4m.h.

Each fit function returns a `MethodResult` object whose `.matrix(name)`,
`.vector(name)` and `.scalar(name)` accessors yield NumPy arrays /
scalars copied out of the C-owned storage. The underlying handle is
freed when the wrapper is closed or garbage-collected.
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from ._config import Config
from ._context import Context
from ._errors import Pls4allError
from ._ffi import MatrixView, lib
from ._model import _matrix_view, _as_float64_contiguous
from ._types import Status


def _check(status_int: int, ctx: Context | None = None) -> None:
    if status_int == Status.OK:
        return
    msg = None
    if ctx is not None:
        raw = lib.n4m_context_last_error(ctx.handle)
        if raw:
            msg = raw.decode("utf-8")
    raise Pls4allError(status_int, msg)


# ---- FFI signatures for the universal handle + fit entry points ----------

lib.n4m_method_result_destroy.restype = None
lib.n4m_method_result_destroy.argtypes = [ctypes.c_void_p]

lib.n4m_method_result_get_double_matrix.restype = ctypes.c_int
lib.n4m_method_result_get_double_matrix.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
]

lib.n4m_method_result_get_int_vector.restype = ctypes.c_int
lib.n4m_method_result_get_int_vector.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
    ctypes.POINTER(ctypes.c_int32),
]

lib.n4m_method_result_get_int64_vector.restype = ctypes.c_int
lib.n4m_method_result_get_int64_vector.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
    ctypes.POINTER(ctypes.c_int64),
]

lib.n4m_method_result_get_scalar.restype = ctypes.c_int
lib.n4m_method_result_get_scalar.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_double),
]

lib.n4m_estimators_sparse_simpls_fit.restype = ctypes.c_int
lib.n4m_estimators_sparse_simpls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_domain_adaptation_di_pls_fit.restype = ctypes.c_int
lib.n4m_domain_adaptation_di_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_recursive_pls_run.restype = ctypes.c_int
lib.n4m_estimators_recursive_pls_run.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_cppls_fit.restype = ctypes.c_int
lib.n4m_estimators_cppls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_weighted_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_weighted_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_robust_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_robust_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_ridge_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_ridge_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_ridge_fit.restype = ctypes.c_int
lib.n4m_estimators_ridge_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_continuum_regression_fit_v2.restype = ctypes.c_int
lib.n4m_estimators_continuum_regression_fit_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_ecr_fit.restype = ctypes.c_int
lib.n4m_estimators_ecr_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_n_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_n_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_kernel_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_kernel_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_o2pls_fit.restype = ctypes.c_int
lib.n4m_estimators_o2pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_metrics_approximate_press_compute.restype = ctypes.c_int
lib.n4m_metrics_approximate_press_compute.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_metrics_pls_diagnostics_compute.restype = ctypes.c_int
lib.n4m_metrics_pls_diagnostics_compute.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_sparse_pls_da_fit.restype = ctypes.c_int
lib.n4m_estimators_sparse_pls_da_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_group_sparse_pls_fit_v2.restype = ctypes.c_int
lib.n4m_estimators_group_sparse_pls_fit_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_fused_sparse_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_fused_sparse_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.c_double,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_domain_adaptation_pds_fit.restype = ctypes.c_int
lib.n4m_domain_adaptation_pds_fit.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_domain_adaptation_ds_fit.restype = ctypes.c_int
lib.n4m_domain_adaptation_ds_fit.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_mir_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_mir_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_missing_aware_nipals_fit.restype = ctypes.c_int
lib.n4m_estimators_missing_aware_nipals_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_pls_glm_fit.restype = ctypes.c_int
lib.n4m_estimators_pls_glm_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_ensemble_bagging_pls_fit.restype = ctypes.c_int
lib.n4m_ensemble_bagging_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_gpr_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_gpr_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_metrics_pls_monitoring_run.restype = ctypes.c_int
lib.n4m_metrics_pls_monitoring_run.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_double, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_metrics_one_se_rule_compute.restype = ctypes.c_int
lib.n4m_metrics_one_se_rule_compute.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_so_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_so_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.c_int32,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_on_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_on_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.c_int32,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_rosa_fit.restype = ctypes.c_int
lib.n4m_estimators_rosa_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.c_int32,
    ctypes.POINTER(MatrixView), ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_ensemble_boosting_pls_fit.restype = ctypes.c_int
lib.n4m_ensemble_boosting_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_double,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_ensemble_random_subspace_pls_fit.restype = ctypes.c_int
lib.n4m_ensemble_random_subspace_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_pls_qda_fit.restype = ctypes.c_int
lib.n4m_estimators_pls_qda_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_pls_cox_fit.restype = ctypes.c_int
lib.n4m_estimators_pls_cox_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

# ---- §17 fit shims (Phase 4r/4s/4p/4q/6a) -------------------------------

lib.n4m_estimators_mb_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_mb_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_lw_pls_fit.restype = ctypes.c_int
lib.n4m_estimators_lw_pls_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_pls_lda_fit.restype = ctypes.c_int
lib.n4m_estimators_pls_lda_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_estimators_pls_logistic_fit.restype = ctypes.c_int
lib.n4m_estimators_pls_logistic_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_model_selection_aom_preprocessing_fit.restype = ctypes.c_int
lib.n4m_model_selection_aom_preprocessing_fit.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(ctypes.c_void_p),
]

# ---- §18 selector shims (Phase 5 variable selection) --------------------

lib.n4m_feature_selection_variable_select_rank.restype = ctypes.c_int
lib.n4m_feature_selection_variable_select_rank.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_interval_select.restype = ctypes.c_int
lib.n4m_feature_selection_interval_select.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_stability_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_stability_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_uve_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_uve_select_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_spa_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_spa_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_cars_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_cars_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_random_frog_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_random_frog_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_scars_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_scars_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_ga_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_ga_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_pso_select.restype = ctypes.c_int
lib.n4m_feature_selection_pso_select.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_vissa_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_vissa_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_shaving_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_shaving_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_bve_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_bve_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_iriv_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_iriv_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_irf_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_irf_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_vip_spa_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_vip_spa_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_double,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_t2_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_t2_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
    ctypes.c_double, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_wvc_select.restype = ctypes.c_int
lib.n4m_feature_selection_wvc_select.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_wvc_threshold_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_wvc_threshold_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_emcuve_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_emcuve_select_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_uint64,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_randomization_select.restype = ctypes.c_int
lib.n4m_feature_selection_randomization_select.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32, ctypes.c_uint64, ctypes.c_double,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_bipls_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_bipls_select_v2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_sipls_select.restype = ctypes.c_int
lib.n4m_feature_selection_sipls_select.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_rep_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_rep_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_ipw_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_ipw_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_double,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]

lib.n4m_feature_selection_st_select_v2.restype = ctypes.c_int
lib.n4m_feature_selection_st_select_v2.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p),
]


class MethodResult:
    """A native method result, owned unless borrowed from a fitted estimator."""

    def __init__(self, handle: ctypes.c_void_p, *, borrowed: bool = False) -> None:
        self._h = handle
        self._borrowed = borrowed

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __copy__(self):
        raise TypeError("MethodResult is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("MethodResult is not copyable")

    def close(self) -> None:
        if self._h:
            if not self._borrowed:
                lib.n4m_method_result_destroy(self._h)
            self._h = ctypes.c_void_p(0)

    def to_affine_model(self, ctx: Context):
        """Copy a native affine result into a standalone predict-only Model."""
        from ._model import Model

        out = ctypes.c_void_p()
        _check(lib.n4m_model_from_method_result(
            ctx.handle, self._h, ctypes.byref(out)), ctx)
        return Model(out)

    def matrix(self, name: str) -> np.ndarray:
        data_ptr = ctypes.POINTER(ctypes.c_double)()
        rows = ctypes.c_int64(0)
        cols = ctypes.c_int64(0)
        _check(lib.n4m_method_result_get_double_matrix(
            self._h, name.encode("utf-8"),
            ctypes.byref(data_ptr), ctypes.byref(rows), ctypes.byref(cols),
        ))
        n = int(rows.value) * int(cols.value)
        if n == 0:
            return np.empty((int(rows.value), int(cols.value)),
                            dtype=np.float64)
        buf_type = ctypes.c_double * n
        buffer = buf_type.from_address(ctypes.addressof(data_ptr.contents))
        arr = np.frombuffer(buffer, dtype=np.float64, count=n)
        return np.array(arr.reshape(int(rows.value), int(cols.value)),
                        copy=True)

    def vector_int(self, name: str) -> np.ndarray:
        data_ptr = ctypes.POINTER(ctypes.c_int32)()
        size = ctypes.c_int32(0)
        _check(lib.n4m_method_result_get_int_vector(
            self._h, name.encode("utf-8"),
            ctypes.byref(data_ptr), ctypes.byref(size),
        ))
        n = int(size.value)
        if n == 0:
            return np.empty(0, dtype=np.int32)
        buf_type = ctypes.c_int32 * n
        buffer = buf_type.from_address(ctypes.addressof(data_ptr.contents))
        arr = np.frombuffer(buffer, dtype=np.int32, count=n)
        return np.array(arr, copy=True)

    def vector_int64(self, name: str) -> np.ndarray:
        data_ptr = ctypes.POINTER(ctypes.c_int64)()
        size = ctypes.c_int64(0)
        _check(lib.n4m_method_result_get_int64_vector(
            self._h, name.encode("utf-8"),
            ctypes.byref(data_ptr), ctypes.byref(size),
        ))
        n = int(size.value)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        buf_type = ctypes.c_int64 * n
        buffer = buf_type.from_address(ctypes.addressof(data_ptr.contents))
        arr = np.frombuffer(buffer, dtype=np.int64, count=n)
        return np.array(arr, copy=True)

    def scalar(self, name: str) -> float:
        out = ctypes.c_double(0.0)
        _check(lib.n4m_method_result_get_scalar(
            self._h, name.encode("utf-8"), ctypes.byref(out),
        ))
        return float(out.value)


def _resolve_handle(out: ctypes.c_void_p, ctx: Context, fn_name: str) -> MethodResult:
    if not out:
        raise Pls4allError(int(Status.ERR_INTERNAL),
                           f"{fn_name} returned a NULL handle")
    try:
        return MethodResult(out)
    except BaseException:
        lib.n4m_method_result_destroy(out)
        raise


def sparse_simpls_fit(ctx: Context, cfg: Config,
                       X: Any, Y: Any,
                       sparsity_lambda: float) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_sparse_simpls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(sparsity_lambda)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_sparse_simpls_fit")


def di_pls_fit(ctx: Context, cfg: Config,
                X_source: Any, Y_source: Any, X_target: Any,
                di_lambda: float) -> MethodResult:
    Xs = _as_float64_contiguous(X_source)
    Ys = _as_float64_contiguous(Y_source)
    Xt = _as_float64_contiguous(X_target)
    xs_view = _matrix_view(Xs)
    ys_view = _matrix_view(Ys)
    xt_view = _matrix_view(Xt)
    out = ctypes.c_void_p(0)
    status = lib.n4m_domain_adaptation_di_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(xs_view), ctypes.byref(ys_view), ctypes.byref(xt_view),
        ctypes.c_double(float(di_lambda)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_domain_adaptation_di_pls_fit")


def recursive_pls_run(ctx: Context, cfg: Config,
                       X: Any, Y: Any,
                       window_size: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_recursive_pls_run(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(window_size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_recursive_pls_run")


def cppls_fit(ctx: Context, cfg: Config,
               X: Any, Y: Any,
               gamma: float) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_cppls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(gamma)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_cppls_fit")


def weighted_pls_fit(ctx: Context, cfg: Config,
                      X: Any, Y: Any,
                      sample_weights: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    w_arr = np.ascontiguousarray(sample_weights, dtype=np.float64).reshape(-1)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_weighted_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(int(w_arr.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_weighted_pls_fit")


def robust_pls_fit(ctx: Context, cfg: Config,
                    X: Any, Y: Any,
                    huber_k: float,
                    max_irls_iter: int = 30) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_robust_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(huber_k)),
        ctypes.c_int32(int(max_irls_iter)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_robust_pls_fit")


def ridge_pls_fit(ctx: Context, cfg: Config,
                   X: Any, Y: Any,
                   ridge_lambda: float) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_ridge_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(ridge_lambda)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_ridge_pls_fit")


def ridge_fit(ctx: Context, cfg: Config,
              X: Any, Y: Any,
              ridge_lambda: float) -> MethodResult:
    """Direct (closed-form) multi-output Ridge regression.

    Solves ``beta = (Xc'Xc + lambda I)^-1 Xc'Yc`` on column-centered X/Y
    (distinct from the ridge-augmented SIMPLS of :func:`ridge_pls_fit`).
    ``ridge_lambda`` is the sklearn ``alpha`` (the L2 penalty); it is
    passed as the single-element override accepted by the v1 C ABI, so it
    takes precedence over ``cfg.ridge_lambda``. Intercept fitting follows
    ``cfg.ridge_fit_intercept`` (default on) gated by
    ``cfg.center_x``/``cfg.center_y``; ``cfg.scale_x`` standardizes X
    columns; ``cfg.scale_y`` is ignored (Y is never scaled, for
    sklearn.linear_model.Ridge parity). The result carries
    ``"coefficients"`` (p x q), ``"intercept"`` (1 x q), ``"x_mean"``,
    ``"x_scale"`` (1 x p), ``"y_mean"`` (1 x q), ``"predictions"`` (n x q),
    scalar ``"rmse"`` and scalar ``"lambda"``.
    """
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    lam = ctypes.c_double(float(ridge_lambda))
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_ridge_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.byref(lam), ctypes.c_int64(1),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_ridge_fit")


def continuum_regression_fit(ctx: Context, cfg: Config,
                              X: Any, Y: Any,
                              *, alpha: float = 0.5) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_continuum_regression_fit_v2(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(alpha)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_continuum_regression_fit_v2")


def n_pls_fit(ctx: Context, cfg: Config,
               X_flat: Any, mode_j: int, mode_k: int,
               Y: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X_flat)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_n_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        ctypes.c_int32(int(mode_j)), ctypes.c_int32(int(mode_k)),
        ctypes.byref(y_view),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_n_pls_fit")


def kernel_pls_fit(ctx: Context, cfg: Config,
                    X: Any, Y: Any,
                    kernel_type: int,
                    gamma: float = 0.0,
                    coef0: float = 1.0,
                    degree: int = 3) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_kernel_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.c_int32(int(kernel_type)),
        ctypes.c_double(float(gamma)), ctypes.c_double(float(coef0)),
        ctypes.c_int32(int(degree)),
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_kernel_pls_fit")


def o2pls_fit(ctx: Context, cfg: Config,
               X: Any, Y: Any,
               n_predictive: int,
               n_x_orthogonal: int = 0,
               n_y_orthogonal: int = 0) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_o2pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_predictive)),
        ctypes.c_int32(int(n_x_orthogonal)),
        ctypes.c_int32(int(n_y_orthogonal)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_o2pls_fit")


def approximate_press_compute(ctx: Context, cfg: Config,
                                X: Any, Y: Any,
                                max_components: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_metrics_approximate_press_compute(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(max_components)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_metrics_approximate_press_compute")


def sparse_pls_da_fit(ctx: Context, cfg: Config,
                        X: Any, y_labels: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    labels = np.ascontiguousarray(y_labels, dtype=np.int32).reshape(-1)
    x_view = _matrix_view(X_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_sparse_pls_da_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(labels.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_sparse_pls_da_fit")


def group_sparse_pls_fit(ctx: Context, cfg: Config,
                          X: Any, Y: Any,
                          group_assignment: Any,
                          *,
                          keep_groups: Any = 0,
                          mode: str = "regression",
                          scale: bool = True,
                          max_iter: int = 500,
                          tol: float = 1e-6) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    groups = np.asarray(group_assignment, dtype=object)
    if groups.ndim != 1 or groups.size != X_arr.shape[1]:
        raise ValueError("group_assignment must contain one ID per X feature")
    keep = np.asarray(keep_groups, dtype=object)
    if keep.ndim > 1 or not keep.size:
        raise ValueError("keep_groups must be an integer or a nonempty integer vector")
    for name, values in (("group_assignment", groups), ("keep_groups", keep.reshape(-1))):
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not 0 <= value <= np.iinfo(np.int32).max
            for value in values
        ):
            raise ValueError(f"{name} must contain nonnegative int32 integers")
    groups = np.ascontiguousarray(groups, dtype=np.int32)
    keep = np.ascontiguousarray(keep, dtype=np.int32)
    if mode not in ("regression", "canonical"):
        raise ValueError("mode must be regression or canonical")
    if not isinstance(scale, (bool, np.bool_)):
        raise TypeError("scale must be boolean")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or not 1 <= max_iter <= np.iinfo(np.int32).max
    ):
        raise ValueError("max_iter must be a positive int32 integer")
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_group_sparse_pls_fit_v2(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        groups.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(groups.size)),
        keep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(keep.size),
        ctypes.c_int32(mode == "canonical"),
        ctypes.c_int32(bool(scale)),
        ctypes.c_int32(max_iter),
        ctypes.c_double(tol),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_group_sparse_pls_fit_v2")


def fused_sparse_pls_fit(ctx: Context, cfg: Config,
                          X: Any, Y: Any,
                          l1_lambda: float,
                          fusion_lambda: float) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_fused_sparse_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(l1_lambda)),
        ctypes.c_double(float(fusion_lambda)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_fused_sparse_pls_fit")


def pls_monitoring_run(ctx: Context,
                         model: Any,
                         X_reference: Any,
                         X_monitor: Any,
                         alpha: float = 0.05) -> MethodResult:
    Xr = _as_float64_contiguous(X_reference)
    Xm = _as_float64_contiguous(X_monitor)
    xr_view = _matrix_view(Xr)
    xm_view = _matrix_view(Xm)
    model_handle = getattr(model, "handle", model)
    out = ctypes.c_void_p(0)
    status = lib.n4m_metrics_pls_monitoring_run(
        ctx.handle, model_handle,
        ctypes.byref(xr_view), ctypes.byref(xm_view),
        ctypes.c_double(float(alpha)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_metrics_pls_monitoring_run")


def one_se_rule_compute(ctx: Context,
                          fold_rmse_matrix: Any,
                          max_components: int | None = None,
                          n_folds: int | None = None) -> MethodResult:
    arr = np.ascontiguousarray(fold_rmse_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("fold_rmse_matrix must be 2-D")
    if max_components is None:
        max_components = int(arr.shape[0])
    if n_folds is None:
        n_folds = int(arr.shape[1])
    out = ctypes.c_void_p(0)
    status = lib.n4m_metrics_one_se_rule_compute(
        ctx.handle,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(int(max_components)),
        ctypes.c_int32(int(n_folds)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_metrics_one_se_rule_compute")


def _blocks_to_views(blocks):
    views = (MatrixView * len(blocks))()
    refs = []
    for i, b in enumerate(blocks):
        arr = _as_float64_contiguous(b)
        refs.append(arr)
        v = _matrix_view(arr)
        views[i] = v
    return views, refs


def so_pls_fit(ctx: Context, cfg: Config,
                X_blocks: list,
                Y: Any,
                n_components_per_block: Any) -> MethodResult:
    views, _refs = _blocks_to_views(X_blocks)
    Y_arr = _as_float64_contiguous(Y)
    y_view = _matrix_view(Y_arr)
    comps = np.ascontiguousarray(n_components_per_block,
                                  dtype=np.int32).reshape(-1)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_so_pls_fit(
        ctx.handle, cfg.handle,
        views, ctypes.c_int32(len(X_blocks)),
        ctypes.byref(y_view),
        comps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(comps.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_so_pls_fit")


def on_pls_fit(ctx: Context, cfg: Config,
                X_blocks: list,
                n_joint: int,
                n_unique_per_block: Any) -> MethodResult:
    views, _refs = _blocks_to_views(X_blocks)
    uniques = np.ascontiguousarray(n_unique_per_block,
                                    dtype=np.int32).reshape(-1)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_on_pls_fit(
        ctx.handle, cfg.handle,
        views, ctypes.c_int32(len(X_blocks)),
        ctypes.c_int32(int(n_joint)),
        uniques.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(uniques.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_on_pls_fit")


def rosa_fit(ctx: Context, cfg: Config,
              X_blocks: list,
              Y: Any,
              n_components: int) -> MethodResult:
    views, _refs = _blocks_to_views(X_blocks)
    Y_arr = _as_float64_contiguous(Y)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_rosa_fit(
        ctx.handle, cfg.handle,
        views, ctypes.c_int32(len(X_blocks)),
        ctypes.byref(y_view), ctypes.c_int32(int(n_components)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_rosa_fit")


def bagging_pls_fit(ctx: Context, cfg: Config,
                     X: Any, Y: Any,
                     n_estimators: int,
                     seed: int = 0) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_ensemble_bagging_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_estimators)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_ensemble_bagging_pls_fit")


def gpr_pls_fit(ctx: Context, cfg: Config,
                X: Any, Y: Any,
                n_components: int,
                length_scale: float,
                noise_level: float,
                seed: int = 0) -> MethodResult:
    """GPR-on-PLS (§47).

    Two-stage regression: SIMPLS to obtain `n_components` latent
    components, then a Gaussian Process with RBF kernel on the training
    scores. `noise_level` is the diagonal noise **variance** (sigma^2,
    not sigma), matching sklearn `WhiteKernel(noise_level=...)`.
    `seed` is reserved for ABI symmetry; the fit is fully deterministic.
    """
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    cfg.n_components = int(n_components)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_gpr_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(length_scale)),
        ctypes.c_double(float(noise_level)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_gpr_pls_fit")


def boosting_pls_fit(ctx: Context, cfg: Config,
                      X: Any, Y: Any,
                      n_estimators: int,
                      learning_rate: float = 0.1) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_ensemble_boosting_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_estimators)),
        ctypes.c_double(float(learning_rate)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_ensemble_boosting_pls_fit")


def random_subspace_pls_fit(ctx: Context, cfg: Config,
                              X: Any, Y: Any,
                              n_estimators: int,
                              features_per_subspace: int,
                              seed: int = 0) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_ensemble_random_subspace_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_estimators)),
        ctypes.c_int32(int(features_per_subspace)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_ensemble_random_subspace_pls_fit")


def pls_glm_fit(ctx: Context, cfg: Config,
                 X: Any, Y: Any,
                 poisson: bool = False) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_pls_glm_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(1 if poisson else 0),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_pls_glm_fit")


def pls_qda_fit(ctx: Context, cfg: Config,
                 X: Any, y_labels: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    labels = np.ascontiguousarray(y_labels, dtype=np.int32).reshape(-1)
    x_view = _matrix_view(X_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_pls_qda_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(labels.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_pls_qda_fit")


def pls_cox_fit(ctx: Context, cfg: Config,
                 X: Any,
                 survival_times: Any,
                 event_indicators: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    times = np.ascontiguousarray(survival_times, dtype=np.float64).reshape(-1)
    events = np.ascontiguousarray(event_indicators, dtype=np.int32).reshape(-1)
    x_view = _matrix_view(X_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_pls_cox_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(int(times.size)),
        events.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(events.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_pls_cox_fit")


def pds_fit(ctx: Context, X_source: Any, X_target: Any,
              window_half_width: int) -> MethodResult:
    Xs = _as_float64_contiguous(X_source)
    Xt = _as_float64_contiguous(X_target)
    xs_view = _matrix_view(Xs)
    xt_view = _matrix_view(Xt)
    out = ctypes.c_void_p(0)
    status = lib.n4m_domain_adaptation_pds_fit(
        ctx.handle,
        ctypes.byref(xs_view), ctypes.byref(xt_view),
        ctypes.c_int32(int(window_half_width)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_domain_adaptation_pds_fit")


def ds_fit(ctx: Context, X_source: Any, X_target: Any) -> MethodResult:
    Xs = _as_float64_contiguous(X_source)
    Xt = _as_float64_contiguous(X_target)
    xs_view = _matrix_view(Xs)
    xt_view = _matrix_view(Xt)
    out = ctypes.c_void_p(0)
    status = lib.n4m_domain_adaptation_ds_fit(
        ctx.handle,
        ctypes.byref(xs_view), ctypes.byref(xt_view),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_domain_adaptation_ds_fit")


def mir_pls_fit(ctx: Context, cfg: Config,
                 X: Any, Y: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_mir_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_mir_pls_fit")


def missing_aware_nipals_fit(ctx: Context, cfg: Config,
                               X: Any, Y: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_missing_aware_nipals_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_missing_aware_nipals_fit")


def pls_diagnostics_compute(ctx: Context,
                              model: Any,
                              X: Any,
                              X_reference: Any | None = None,
                              ) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    x_view = _matrix_view(X_arr)
    ref_view_ptr = None
    if X_reference is not None:
        Xr_arr = _as_float64_contiguous(X_reference)
        ref_view = _matrix_view(Xr_arr)
        ref_view_ptr = ctypes.byref(ref_view)
    out = ctypes.c_void_p(0)
    # model is a pls4all.Model wrapper exposing .handle.
    model_handle = getattr(model, "handle", model)
    status = lib.n4m_metrics_pls_diagnostics_compute(
        ctx.handle, model_handle,
        ctypes.byref(x_view),
        ref_view_ptr if ref_view_ptr is not None else None,
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_metrics_pls_diagnostics_compute")


# ============================================================================
#  §17 — Phase 4r/4s/4p/4q + 6a ABI shims (internal-only core algos)
# ============================================================================

def mb_pls_fit(ctx: Context, cfg: Config,
                X: Any, Y: Any,
                block_sizes: Any) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    sizes = np.ascontiguousarray(block_sizes, dtype=np.int64).reshape(-1)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_mb_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int64(int(sizes.size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_mb_pls_fit")


def lw_pls_fit(ctx: Context, cfg: Config,
                X: Any, Y: Any,
                n_neighbors: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_lw_pls_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_neighbors)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_lw_pls_fit")


def pls_lda_fit(ctx: Context, cfg: Config,
                 X: Any, y_labels: Any,
                 n_classes: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    labels = np.ascontiguousarray(y_labels, dtype=np.int32).reshape(-1)
    x_view = _matrix_view(X_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_pls_lda_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(labels.size)),
        ctypes.c_int32(int(n_classes)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_pls_lda_fit")


def pls_logistic_fit(ctx: Context, cfg: Config,
                      X: Any, y_labels: Any,
                      n_classes: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    labels = np.ascontiguousarray(y_labels, dtype=np.int32).reshape(-1)
    x_view = _matrix_view(X_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_pls_logistic_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(labels.size)),
        ctypes.c_int32(int(n_classes)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_pls_logistic_fit")


def aom_preprocess_fit(ctx: Context,
                        bank: Any,
                        gate: Any,
                        X: Any,
                        Y: Any | None = None) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    x_view = _matrix_view(X_arr)
    y_view_ptr = None
    _y_arr = None
    if Y is not None:
        _y_arr = _as_float64_contiguous(Y)
        y_view = _matrix_view(_y_arr)
        y_view_ptr = ctypes.byref(y_view)
    bank_handle = getattr(bank, "handle", bank)
    gate_handle = getattr(gate, "handle", gate)
    out = ctypes.c_void_p(0)
    status = lib.n4m_model_selection_aom_preprocessing_fit(
        ctx.handle, bank_handle, gate_handle,
        ctypes.byref(x_view),
        y_view_ptr,
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_model_selection_aom_preprocessing_fit")


# ============================================================================
#  §18 — Phase 5 variable-selection method shims
# ============================================================================

def variable_select_rank(ctx: Context,
                          model: Any,
                          X: Any,
                          method: int,
                          top_k: int) -> MethodResult:
    """Rank features by VIP (0), coefficient magnitude (1), or selectivity ratio (2)."""
    X_arr = _as_float64_contiguous(X)
    x_view = _matrix_view(X_arr)
    model_handle = getattr(model, "handle", model)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_variable_select_rank(
        ctx.handle, model_handle,
        ctypes.byref(x_view),
        ctypes.c_int32(int(method)),
        ctypes.c_int32(int(top_k)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_variable_select_rank")


def interval_select(ctx: Context, cfg: Config,
                     X: Any, Y: Any,
                     plan: Any,
                     interval_width: int,
                     step: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    plan_handle = getattr(plan, "handle", plan)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_interval_select(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        plan_handle,
        ctypes.c_int32(int(interval_width)),
        ctypes.c_int32(int(step)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_interval_select")


def stability_select(ctx: Context, X: Any, Y: Any,
                     *, n_components: int = 2,
                     pretreatment: int = 0,
                     n_runs: int = 1000,
                     ratio: float = 0.75,
                     top_k: int,
                     seed: int = 0) -> MethodResult:
    """MC-UVE (libPLS mcuvepls); selects the ``top_k`` variables of largest |mean/sd|."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_stability_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_runs)),
        ctypes.c_double(float(ratio)),
        ctypes.c_int32(int(top_k)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_stability_select_v2")


class _FitXY(ctypes.Structure):
    """Size-tagged prefix of n4m_fit_inputs_v1_t for supervised roles."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("X", ctypes.POINTER(MatrixView)),
        ("Y", ctypes.POINTER(MatrixView)),
        ("labels", ctypes.POINTER(ctypes.c_int64)),
        ("n_labels", ctypes.c_int64),
    ]


lib.n4m_method_find.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
lib.n4m_params_create.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p)]
lib.n4m_params_destroy.argtypes = [ctypes.c_void_p]
lib.n4m_params_destroy.restype = None
lib.n4m_params_set_int.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
lib.n4m_params_set_double.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
lib.n4m_estimator_create.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
]
lib.n4m_estimator_destroy.argtypes = [ctypes.c_void_p]
lib.n4m_estimator_destroy.restype = None
lib.n4m_estimator_fit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_FitXY)]
lib.n4m_estimator_fit_result.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
lib.n4m_estimator_decision_function.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MatrixView), ctypes.POINTER(MatrixView),
]
lib.n4m_estimator_export_size.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t),
]
lib.n4m_estimator_export_to_buffer.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
lib.n4m_estimator_import_from_buffer.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
]


@contextmanager
def _fitted_role(
    ctx: Context, method_id: str, inputs: _FitXY, **params: float
) -> Iterator[ctypes.c_void_p]:
    """Fit one generic role and release it when the block ends."""
    method = method_id.encode()
    index = ctypes.c_int32()
    _check(lib.n4m_method_find(method, ctypes.byref(index)))
    options = ctypes.c_void_p()
    estimator = ctypes.c_void_p()
    _check(lib.n4m_params_create(ctx.handle, index, ctypes.byref(options)), ctx)
    try:
        for name, value in params.items():
            setter = lib.n4m_params_set_int if isinstance(value, int) else lib.n4m_params_set_double
            _check(setter(options, name.encode(), value))
        _check(lib.n4m_estimator_create(ctx.handle, method, options, ctypes.byref(estimator)), ctx)
    finally:
        lib.n4m_params_destroy(options)
    try:
        _check(lib.n4m_estimator_fit(ctx.handle, estimator, ctypes.byref(inputs)), ctx)
        yield estimator
    finally:
        lib.n4m_estimator_destroy(estimator)


def _fit_selector_role(
    ctx: Context, method_id: str, X: np.ndarray, Y: np.ndarray,
    score_key: str, **params: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Copy the native selection and scores before releasing the estimator."""
    inputs = _FitXY(
        ctypes.sizeof(_FitXY), ctypes.pointer(_matrix_view(X)), ctypes.pointer(_matrix_view(Y))
    )
    with _fitted_role(ctx, method_id, inputs, **params) as estimator:
        result = ctypes.c_void_p()
        _check(lib.n4m_estimator_fit_result(estimator, ctypes.byref(result)))
        with MethodResult(result, borrowed=True) as report:
            return report.vector_int64("selected_indices"), report.matrix(score_key).ravel()


def _fit_classifier_role(
    ctx: Context, method_id: str, X: np.ndarray, labels: np.ndarray, **params: float
) -> bytes:
    """Fit a native classifier role and return its fitted state."""
    ids = np.ascontiguousarray(labels, dtype=np.int64)
    inputs = _FitXY(
        ctypes.sizeof(_FitXY), ctypes.pointer(_matrix_view(X)), None,
        ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ids.size,
    )
    with _fitted_role(ctx, method_id, inputs, **params) as estimator:
        size = ctypes.c_size_t()
        _check(lib.n4m_estimator_export_size(ctx.handle, estimator, 0, ctypes.byref(size)), ctx)
        state = ctypes.create_string_buffer(size.value)
        _check(lib.n4m_estimator_export_to_buffer(
            ctx.handle, estimator, 0, state, size, ctypes.byref(size)), ctx)
        return state.raw[: size.value]


def _classifier_role_decision(
    ctx: Context, state: bytes, X: np.ndarray, n_classes: int
) -> np.ndarray:
    """Native decision scores of the rows of ``X`` from a fitted state."""
    estimator = ctypes.c_void_p()
    _check(lib.n4m_estimator_import_from_buffer(
        ctx.handle, state, len(state), ctypes.byref(estimator)), ctx)
    try:
        scores = np.empty((X.shape[0], n_classes), dtype=np.float64)
        _check(lib.n4m_estimator_decision_function(
            ctx.handle, estimator, ctypes.byref(_matrix_view(X)),
            ctypes.byref(_matrix_view(scores))), ctx)
        return scores
    finally:
        lib.n4m_estimator_destroy(estimator)


def uve_select(ctx: Context, cfg: Config, X: Any, Y: Any, plan: Any,
               *, noise_features: int,
               noise_scale: float = 1e-10,
               noise_seed: int = 0) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    plan_handle = getattr(plan, "handle", plan)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_uve_select_v2(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        plan_handle,
        ctypes.c_int32(int(noise_features)),
        ctypes.c_double(float(noise_scale)),
        ctypes.c_uint64(int(noise_seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_uve_select_v2")


def _spa_views(X: Any, Y: Any, X_val: Any, Y_val: Any) -> tuple:
    """Calibration views and the optional validation views (None: leave-one-out)."""
    if (X_val is None) != (Y_val is None):
        raise ValueError("X_val and Y_val must be given together")
    arrays = [_as_float64_contiguous(a) for a in (X, Y)]
    if X_val is not None:
        arrays += [_as_float64_contiguous(a) for a in (X_val, Y_val)]
    views = [_matrix_view(a) for a in arrays]
    refs = [ctypes.byref(v) for v in views] + [None] * (4 - len(views))
    return refs, (arrays, views)


def spa_select(ctx: Context, X: Any, Y: Any, X_val: Any = None, Y_val: Any = None,
               *, m_min: int = 1, m_max: int = 0, autoscaling: bool = False,
               elimination: bool = True) -> MethodResult:
    """Successive Projections Algorithm (Araujo et al. 2001) with the
    elimination of Galvao et al. 2008 (the authors' spa.m). Without
    X_val/Y_val the chains are scored by leave-one-out cross-validation."""
    refs, keep = _spa_views(X, Y, X_val, Y_val)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_spa_select_v2(
        ctx.handle, *refs,
        ctypes.c_int32(int(m_min)), ctypes.c_int32(int(m_max)),
        ctypes.c_int32(int(bool(autoscaling))), ctypes.c_int32(int(bool(elimination))),
        ctypes.byref(out),
    )
    del keep
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_spa_select_v2")


def cars_select(ctx: Context, X: Any, Y: Any,
                *, n_components: int = 2,
                n_folds: int = 5,
                pretreatment: int = 0,
                n_runs: int = 50,
                lv_rule: int = 0,
                cv_order: int = 0,
                seed: int = 0) -> MethodResult:
    """CARS (libPLS carspls). ``pretreatment`` 0 centres, 1 autoscales; ``lv_rule`` 0 one-SD, 1 minimum; ``cv_order`` 0 sorted, 1 random, 2 original."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_cars_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(n_folds)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_runs)),
        ctypes.c_int32(int(lv_rule)),
        ctypes.c_int32(int(cv_order)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_cars_select_v2")


def random_frog_select(ctx: Context, X: Any, Y: Any,
                       *, n_components: int = 10,
                       pretreatment: int = 0,
                       n_iterations: int = 10000,
                       initial_size: int = 2,
                       top_k: int,
                       seed: int = 0) -> MethodResult:
    """Random Frog (libPLS randomfrog_pls); selects the ``top_k`` most probable variables."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_random_frog_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_iterations)),
        ctypes.c_int32(int(initial_size)),
        ctypes.c_int32(int(top_k)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_random_frog_select_v2")


def scars_select(ctx: Context, X: Any, Y: Any,
                 *, n_components: int = 2,
                 n_folds: int = 5,
                 pretreatment: int = 0,
                 n_loops: int = 50,
                 n_monte_carlo: int = 100,
                 sample_ratio: float = 0.7,
                 lv_rule: int = 0,
                 cv_order: int = 0,
                 seed: int = 0) -> MethodResult:
    """SCARS (paper-derived on libPLS); ``pretreatment``, ``lv_rule`` and ``cv_order`` as CARS."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_scars_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(n_folds)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_loops)),
        ctypes.c_int32(int(n_monte_carlo)),
        ctypes.c_double(float(sample_ratio)),
        ctypes.c_int32(int(lv_rule)),
        ctypes.c_int32(int(cv_order)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_scars_select_v2")


def ga_select(ctx: Context, X: Any, Y: Any,
              *, autoscaling: int = 2,
              n_deletion_groups: int = 5,
              population_size: int = 30,
              initial_variables_mean: float = 5.0,
              max_variables: int = 30,
              mutation_probability: float = 0.01,
              crossover_probability: float = 0.5,
              backward_frequency: int = 100,
              n_runs: int = 100,
              max_components: int = 15,
              n_evaluations: int = 200,
              seed: int = 0) -> MethodResult:
    """GA-PLS (Leardi gapls.m). ``autoscaling`` 0 raw, 1 centred, 2 autoscaled."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_ga_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(autoscaling)),
        ctypes.c_int32(int(n_deletion_groups)),
        ctypes.c_int32(int(population_size)),
        ctypes.c_double(float(initial_variables_mean)),
        ctypes.c_int32(int(max_variables)),
        ctypes.c_double(float(mutation_probability)),
        ctypes.c_double(float(crossover_probability)),
        ctypes.c_int32(int(backward_frequency)),
        ctypes.c_int32(int(n_runs)),
        ctypes.c_int32(int(max_components)),
        ctypes.c_int32(int(n_evaluations)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_ga_select_v2")


def pso_select(ctx: Context, cfg: Config,
                X: Any, Y: Any,
                plan: Any,
                *, n_swarm: int,
                n_iterations: int,
                w: float = 0.729,
                c1: float = 1.494,
                c2: float = 1.494,
                v_max: float = 4.0,
                seed: int = 0) -> MethodResult:
    """PSO-PLS (§48): Binary Particle Swarm variable selection.

    Reference: Kennedy & Eberhart (1997). Defaults follow the
    Clerc-Kennedy constriction-coefficient analysis (2002).
    """
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    plan_handle = getattr(plan, "handle", plan)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_pso_select(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        plan_handle,
        ctypes.c_int32(int(n_swarm)),
        ctypes.c_int32(int(n_iterations)),
        ctypes.c_double(float(w)),
        ctypes.c_double(float(c1)),
        ctypes.c_double(float(c2)),
        ctypes.c_double(float(v_max)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_pso_select")


def vissa_select(ctx: Context, X: Any, Y: Any,
                 *, n_components: int = 10,
                 n_folds: int = 5,
                 pretreatment: int = 0,
                 n_submodels: int = 5000,
                 ratio: float = 0.05,
                 seed: int = 0) -> MethodResult:
    """VISSA (libPLS vissa); ``pretreatment`` 0 centres, 1 autoscales."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_vissa_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(n_folds)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_submodels)),
        ctypes.c_double(float(ratio)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_vissa_select_v2")


def shaving_select(ctx: Context, X: Any, Y: Any,
                   *, n_components: int = 10,
                   method: int = 0,
                   prop: float = 0.2,
                   min_left: float = 2.0,
                   comp_type: int = 0,
                   n_segments: int = 10,
                   seed: int = 0) -> MethodResult:
    """Repeated shaving (plsVarSel shaving); ``method`` 0 SR, 1 VIP, 3 LW, 4 RC (2, sMC,
    is refused); ``comp_type`` 0 CV, 1 max. The CV segments are random, from ``seed``."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_shaving_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(method)),
        ctypes.c_double(float(prop)),
        ctypes.c_double(float(min_left)),
        ctypes.c_int32(int(comp_type)),
        ctypes.c_int32(int(n_segments)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_shaving_select_v2")


def bve_select(ctx: Context, X: Any, Y: Any,
               *, n_components: int = 10,
               ratio: float = 0.75,
               vip_threshold: float = 1.0,
               seed: int = 0) -> MethodResult:
    """Backward variable elimination PLS (plsVarSel bve_pls); see the method page."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_bve_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_double(float(ratio)),
        ctypes.c_double(float(vip_threshold)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_bve_select_v2")


def t2_select(ctx: Context, X: Any, Y: Any,
              *, n_components: int = 10,
              alpha_thresholds: Any = (0.2, 0.15, 0.1, 0.05, 0.01),
              ratio: float = 0.75,
              seed: int = 0) -> MethodResult:
    """Hotelling T2-based selection (plsVarSel T2_pls) on a random calibration/test split."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    alphas = np.ascontiguousarray(alpha_thresholds, dtype=np.float64).reshape(-1)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_t2_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        alphas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(int(alphas.size)),
        ctypes.c_double(float(ratio)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_t2_select_v2")


def wvc_select(ctx: Context,
                X: Any, Y: Any,
                *, n_components: int,
                top_k: int,
                normalize: bool = True) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_wvc_select(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(top_k)),
        ctypes.c_int32(1 if normalize else 0),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_wvc_select")


def wvc_threshold_select(ctx: Context,
                          X: Any, Y: Any,
                          *, n_components: int = 2,
                          normalize: bool = True,
                          threshold: float = 0.5) -> MethodResult:
    """Thresholded WVC-PLS (plsVarSel WVC_pls with ``threshold``)."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_wvc_threshold_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(1 if normalize else 0),
        ctypes.c_double(float(threshold)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_wvc_threshold_select_v2")


def emcuve_select(ctx: Context, cfg: Config, X: Any, Y: Any,
                  *, noise_features: int = 0,
                  noise_scale: float = 1e-10,
                  noise_seed: int = 0,
                  n_ensembles: int = 10,
                  vote_threshold: float = 0.5,
                  sample_size: int = 0, n_runs: int = 100,
                  threshold_mode: int = 0) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_emcuve_select_v2(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(sample_size)),
        ctypes.c_int32(int(n_runs)),
        ctypes.c_int32(int(noise_features)),
        ctypes.c_double(float(noise_scale)),
        ctypes.c_uint64(int(noise_seed)),
        ctypes.c_int32(int(n_ensembles)),
        ctypes.c_double(float(vote_threshold)),
        ctypes.c_int32(int(threshold_mode)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_emcuve_select_v2")


def randomization_select(ctx: Context, cfg: Config,
                          X: Any, Y: Any,
                          *, n_permutations: int,
                          randomization_seed: int = 0,
                          alpha: float = 0.05) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_randomization_select(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_permutations)),
        ctypes.c_uint64(int(randomization_seed)),
        ctypes.c_double(float(alpha)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_randomization_select")


def bipls_select(ctx: Context, cfg: Config,
                  X: Any, Y: Any,
                  plan: Any,
                  *, n_intervals: int,
                  min_intervals: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    plan_handle = getattr(plan, "handle", plan)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_bipls_select_v2(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        plan_handle,
        ctypes.c_int32(int(n_intervals)),
        ctypes.c_int32(int(min_intervals)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_bipls_select_v2")


def sipls_select(ctx: Context, cfg: Config,
                  X: Any, Y: Any,
                  plan: Any,
                  *, interval_width: int,
                  combination_size: int) -> MethodResult:
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    plan_handle = getattr(plan, "handle", plan)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_sipls_select(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        plan_handle,
        ctypes.c_int32(int(interval_width)),
        ctypes.c_int32(int(combination_size)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_sipls_select")


def rep_select(ctx: Context, X: Any, Y: Any,
               *, n_components: int = 10,
               ratio: float = 0.75,
               vip_threshold: float = 1.0,
               n_repeats: int = 3,
               seed: int = 0) -> MethodResult:
    """Regularized elimination procedure PLS (plsVarSel rep_pls); see the method page."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_rep_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_double(float(ratio)),
        ctypes.c_double(float(vip_threshold)),
        ctypes.c_int32(int(n_repeats)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_rep_select_v2")


def ipw_select(ctx: Context, X: Any, Y: Any,
               *, n_components: int = 10,
               n_iterations: int = 10,
               threshold: float = 0.01,
               scale: bool = True,
               seed: int = 0) -> MethodResult:
    """IPW-PLS (plsVarSel ipw_pls); ``scale`` standardizes X and y."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_ipw_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(n_iterations)),
        ctypes.c_double(float(threshold)),
        ctypes.c_int32(int(scale)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_ipw_select_v2")


def st_select(ctx: Context, X: Any, Y: Any,
              *, n_components: int = 5,
              shrink: Any = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
              n_segments: int = 10,
              seed: int = 0) -> MethodResult:
    """ST-PLS (plsVarSel stpls); ``shrink`` holds the soft-threshold candidates."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    shrink_arr = np.ascontiguousarray(shrink, dtype=np.float64).reshape(-1)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_st_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        shrink_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(int(shrink_arr.size)),
        ctypes.c_int32(int(n_segments)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_st_select_v2")


def ecr_fit(ctx: Context, cfg: Config,
             X: Any, Y: Any,
             alpha: float) -> MethodResult:
    """ECR — Elastic Component Regression (Phase 50).

    Bridge between PCR (alpha=0) and PLS (alpha=1) introduced by Liu et al.
    (2009/2010). For each component the dominant eigenvector of
    ``(1-alpha) * X'X + alpha * X' y y' X`` is extracted via power iteration,
    scores deflated, and a regression coefficient matrix is reassembled
    via the SIMPLS-style ``Wstar = W (P' W)^{-1}`` relation.
    """
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_estimators_ecr_fit(
        ctx.handle, cfg.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_double(float(alpha)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_estimators_ecr_fit")


def iriv_select(ctx: Context, X: Any, Y: Any,
                *, n_components: int = 10,
                n_folds: int = 5,
                pretreatment: int = 0,
                seed: int = 0) -> MethodResult:
    """IRIV (libPLS iriv, Yun et al. 2014). ``n_components`` is A_max; ``pretreatment`` 0 centres, 1 autoscales."""
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_iriv_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(n_folds)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_iriv_select_v2")


def irf_select(ctx: Context, X: Any, Y: Any,
               *, n_components: int = 10,
               pretreatment: int = 0,
               n_iterations: int = 1000,
               window_size: int = 10,
               initial_intervals: int = 20,
               seed: int = 0) -> MethodResult:
    """Interval Random Frog (Yun et al. 2013), libPLS ``irf``.

    Random Frog over the sliding windows of ``window_size`` columns; the
    selection is the union of the leading ranked windows with the lowest
    10-fold RMSECV.
    """
    X_arr = _as_float64_contiguous(X)
    Y_arr = _as_float64_contiguous(Y)
    x_view = _matrix_view(X_arr)
    y_view = _matrix_view(Y_arr)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_irf_select_v2(
        ctx.handle,
        ctypes.byref(x_view), ctypes.byref(y_view),
        ctypes.c_int32(int(n_components)),
        ctypes.c_int32(int(pretreatment)),
        ctypes.c_int32(int(n_iterations)),
        ctypes.c_int32(int(window_size)),
        ctypes.c_int32(int(initial_intervals)),
        ctypes.c_uint64(int(seed)),
        ctypes.byref(out),
    )
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_irf_select_v2")


def vip_spa_select(ctx: Context, X: Any, Y: Any, X_val: Any = None, Y_val: Any = None,
                   *, n_components: int = 2, vip_threshold: float = 1.0, m_min: int = 1,
                   m_max: int = 0, autoscaling: bool = False,
                   elimination: bool = True) -> MethodResult:
    """VIP filter (Wold et al. 2001) of the calibration PLS fit, then the SPA
    of :func:`spa_select` on the columns with VIP above ``vip_threshold``."""
    refs, keep = _spa_views(X, Y, X_val, Y_val)
    out = ctypes.c_void_p(0)
    status = lib.n4m_feature_selection_vip_spa_select_v2(
        ctx.handle, *refs,
        ctypes.c_int32(int(n_components)), ctypes.c_double(float(vip_threshold)),
        ctypes.c_int32(int(m_min)), ctypes.c_int32(int(m_max)),
        ctypes.c_int32(int(bool(autoscaling))), ctypes.c_int32(int(bool(elimination))),
        ctypes.byref(out),
    )
    del keep
    _check(status, ctx)
    return _resolve_handle(out, ctx, "n4m_feature_selection_vip_spa_select_v2")


__all__ = [
    "MethodResult",
    "sparse_simpls_fit",
    "di_pls_fit",
    "recursive_pls_run",
    "cppls_fit",
    "weighted_pls_fit",
    "robust_pls_fit",
    "ridge_pls_fit",
    "ridge_fit",
    "continuum_regression_fit",
    "n_pls_fit",
    "kernel_pls_fit",
    "o2pls_fit",
    "approximate_press_compute",
    "pls_diagnostics_compute",
    "sparse_pls_da_fit",
    "group_sparse_pls_fit",
    "fused_sparse_pls_fit",
    "pds_fit",
    "ds_fit",
    "mir_pls_fit",
    "missing_aware_nipals_fit",
    "pls_glm_fit",
    "pls_qda_fit",
    "pls_cox_fit",
    "bagging_pls_fit",
    "gpr_pls_fit",
    "boosting_pls_fit",
    "random_subspace_pls_fit",
    "so_pls_fit",
    "on_pls_fit",
    "rosa_fit",
    "pls_monitoring_run",
    "one_se_rule_compute",
    # §17 ABI shims
    "mb_pls_fit",
    "lw_pls_fit",
    "pls_lda_fit",
    "pls_logistic_fit",
    "aom_preprocess_fit",
    # §18 selector shims
    "variable_select_rank",
    "interval_select",
    "stability_select",
    "uve_select",
    "spa_select",
    "cars_select",
    "random_frog_select",
    "scars_select",
    "ga_select",
    "pso_select",
    "vissa_select",
    "shaving_select",
    "bve_select",
    "t2_select",
    "wvc_select",
    "wvc_threshold_select",
    "emcuve_select",
    "randomization_select",
    "bipls_select",
    "sipls_select",
    "rep_select",
    "ipw_select",
    "st_select",
    # §19 Phase 50+ numerical methods
    "ecr_fit",
    "iriv_select",
    "irf_select",
    "vip_spa_select",
]
