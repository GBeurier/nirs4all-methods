# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""ctypes structs and enums mirroring ``n4m.h``.

Layout matters: the C ABI fixes :class:`n4m_matrix_view_t` at 48 bytes on LP64
/ LLP64 platforms. We replicate the exact field order, with the trailing
``int32_t reserved0`` to keep the size stable. :class:`n4m_filter_stats_t`,
:class:`n4m_split_result_t` and :class:`n4m_transfer_metrics_t` follow the
same hand-mirroring approach.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_int,
    c_int32,
    c_int64,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)

# ---------------------------------------------------------------------------
# Status codes
# ---------------------------------------------------------------------------


class Status:
    """Mirror of :c:enum:`n4m_status_t`."""

    OK = 0
    ERR_INVALID_ARGUMENT = 1
    ERR_NULL_POINTER = 2
    ERR_SHAPE_MISMATCH = 3
    ERR_DTYPE_MISMATCH = 4
    ERR_STRIDE_INVALID = 5
    ERR_NOT_FITTED = 6
    ERR_NUMERICAL_FAILURE = 7
    ERR_CONVERGENCE_FAILED = 8
    ERR_OUT_OF_MEMORY = 9
    ERR_UNSUPPORTED = 10
    ERR_NOT_IMPLEMENTED = 11
    ERR_ABI_MISMATCH = 12
    ERR_IO = 13
    ERR_CORRUPT_BUFFER = 14
    ERR_VERSION_INCOMPATIBLE = 15
    ERR_BACKEND_UNAVAILABLE = 16
    ERR_CANCELLED = 17
    ERR_INTERNAL = 255


# ---------------------------------------------------------------------------
# Numerical dtypes
# ---------------------------------------------------------------------------


class Dtype:
    """Mirror of :c:enum:`n4m_dtype_t`."""

    UNKNOWN = 0
    F64 = 1
    F32 = 2
    I32 = 3
    I64 = 4


# ---------------------------------------------------------------------------
# n4m_matrix_view_t (48 bytes on LP64 / LLP64)
# ---------------------------------------------------------------------------


class MatrixView(Structure):
    """Non-owning 2-D view passed to every libn4m transform.

    Field order matches the C struct exactly (see ``n4m.h §3``).
    """

    _fields_ = [
        ("data", c_void_p),
        ("rows", c_int64),
        ("cols", c_int64),
        ("row_stride", c_int64),
        ("col_stride", c_int64),
        ("dtype", c_int),
        ("reserved0", c_int32),
    ]


class LinearPredictorSpec(Structure):
    """Mirror of :c:struct:`n4m_linear_predictor_spec_t`.

    The coefficient buffer is row-major ``(n_features, n_targets)`` and both
    buffers are borrowed only for the duration of the native import call.
    """

    _fields_ = [
        ("source_training_samples", c_int64),
        ("n_features", c_int32),
        ("n_targets", c_int32),
        ("coefficients", POINTER(c_double)),
        ("intercept", POINTER(c_double)),
    ]


class SerializedModelInfoV1(Structure):
    """Mirror of :c:struct:`n4m_serialized_model_info_v1_t`."""

    _fields_ = [
        ("schema_version", c_uint32),
        ("format_version", c_uint32),
        ("writer_abi_major", c_uint32),
        ("writer_abi_minor", c_uint32),
        ("writer_abi_patch", c_uint32),
        ("algorithm", c_int),
        ("solver", c_int),
        ("deflation", c_int),
        ("training_samples", c_int64),
        ("n_features", c_int32),
        ("n_targets", c_int32),
        ("n_components", c_int32),
        ("reserved0", c_uint32),
        ("capabilities", c_uint64),
    ]


class SerializedPipelineInfoV1(Structure):
    """Mirror of :c:struct:`n4m_serialized_pipeline_info_v1_t`."""

    _fields_ = [
        ("schema_version", c_uint32),
        ("struct_size", c_uint32),
        ("present", c_uint32),
        ("operator_count", c_uint32),
        ("operators", c_int32 * 2),
        ("savgol_window", c_int32),
        ("savgol_poly_degree", c_int32),
        ("savgol_derivative", c_int32),
        ("semantic_profile", c_uint32),
        ("savgol_delta", c_double),
        ("raw_n_features", c_int32),
        ("model_n_features", c_int32),
        ("fingerprint_algorithm", c_uint32),
        ("snv_axis", c_int32),
        ("fingerprint", c_uint64),
        ("snv_with_mean", c_uint32),
        ("snv_with_std", c_uint32),
        ("snv_ddof", c_int32),
        ("savgol_mode", c_int32),
        ("savgol_cval", c_double),
    ]


# ---------------------------------------------------------------------------
# n4m_filter_stats_t
# ---------------------------------------------------------------------------


class FilterStats(Structure):
    """Mirror of :c:struct:`n4m_filter_stats_t`."""

    _fields_ = [
        ("n_samples", c_int64),
        ("n_kept", c_int64),
        ("n_excluded", c_int64),
        ("exclusion_rate", c_double),
    ]


# ---------------------------------------------------------------------------
# n4m_split_result_t (heap-allocated by libn4m; freed via destroy)
# ---------------------------------------------------------------------------


class SplitResult(Structure):
    """Mirror of :c:struct:`n4m_split_result_t`."""

    _fields_ = [
        ("train_idx", POINTER(c_int64)),
        ("n_train", c_int64),
        ("test_idx", POINTER(c_int64)),
        ("n_test", c_int64),
        ("_owner", c_void_p),
    ]


# ---------------------------------------------------------------------------
# n4m_transfer_metrics_t
# ---------------------------------------------------------------------------


class TransferMetrics(Structure):
    """Mirror of :c:struct:`n4m_transfer_metrics_t`."""

    _fields_ = [
        ("centroid_distance", c_double),
        ("cka_similarity", c_double),
        ("grassmann_distance", c_double),
        ("rv_coefficient", c_double),
        ("procrustes_disparity", c_double),
        ("trustworthiness", c_double),
        ("spread_distance", c_double),
        ("evr_source", c_double),
        ("evr_target", c_double),
    ]


class TransferMetricsV2(Structure):
    """Mirror of :c:struct:`n4m_transfer_metrics_v2_t`."""

    _fields_ = [*TransferMetrics._fields_, ("covariance_similarity", c_double)]


class OptimizerOptions(Structure):
    """Mirror of :c:struct:`n4m_optimizer_options_t` (native HPO optimizer).

    Field order and native alignment match the C struct exactly. Call
    :func:`init` (which invokes ``n4m_optimizer_options_init``) to populate
    ``struct_size`` and the defaults before use.
    """

    _fields_ = [
        ("struct_size", c_uint64),
        ("sampler", c_int),
        ("pruner", c_int),
        ("direction", c_int),
        ("eval_mode", c_int),
        ("metric", c_int),
        ("liar", c_int),
        ("n_startup_trials", c_int32),
        ("seed", c_uint64),
        ("timeout_seconds", c_double),
        ("max_resource", c_int32),
        ("reduction_factor", c_int32),
        ("reserved", c_uint8 * 56),
    ]


# Sanity check at import time: layout sizes must match the ABI banner.
assert ctypes.sizeof(MatrixView) == 48, (
    f"MatrixView layout mismatch: {ctypes.sizeof(MatrixView)} != 48"
)
assert ctypes.sizeof(SerializedModelInfoV1) == 64, (
    "SerializedModelInfoV1 layout mismatch: "
    f"{ctypes.sizeof(SerializedModelInfoV1)} != 64"
)
assert ctypes.sizeof(SerializedPipelineInfoV1) == 96, (
    "SerializedPipelineInfoV1 layout mismatch: "
    f"{ctypes.sizeof(SerializedPipelineInfoV1)} != 96"
)
if ctypes.sizeof(c_void_p) == 8:
    assert ctypes.sizeof(OptimizerOptions) == 120, (
        f"OptimizerOptions layout mismatch: {ctypes.sizeof(OptimizerOptions)} != 120"
    )
    _OPTIMIZER_OPTION_OFFSETS = {
        "struct_size": 0,
        "sampler": 8,
        "n_startup_trials": 32,
        "seed": 40,
        "timeout_seconds": 48,
        "reserved": 64,
    }
    for _field, _expected_offset in _OPTIMIZER_OPTION_OFFSETS.items():
        _actual_offset = getattr(OptimizerOptions, _field).offset
        assert _actual_offset == _expected_offset, (
            f"OptimizerOptions.{_field} offset mismatch: "
            f"{_actual_offset} != {_expected_offset}"
        )


class FitInputsV1(Structure):
    """``n4m_fit_inputs_v1_t`` (``n4m/estimator.h``)."""

    _fields_ = [
        ("struct_size", c_uint32),
        ("X", c_void_p),
        ("Y", c_void_p),
        ("labels", c_void_p),
        ("n_labels", c_int64),
        ("sample_weight", c_void_p),
        ("n_sample_weight", c_int64),
        ("groups", c_void_p),
        ("n_groups", c_int64),
        ("feature_groups", c_void_p),
        ("n_feature_groups", c_int64),
        ("block_sizes", c_void_p),
        ("n_blocks", c_int64),
        ("axis", c_void_p),
        ("n_axis", c_int64),
        ("X_target", c_void_p),
        ("fold_ids", c_void_p),
        ("n_fold_ids", c_int64),
        ("external_parameter", c_void_p),
        ("n_external_parameter", c_int64),
        ("draws", c_void_p),
        ("n_draws", c_int64),
        ("draw_lengths", c_void_p),
        ("n_draw_calls", c_int64),
        ("named", c_void_p),
        ("n_named", c_int64),
    ]


FIT_INPUT_COUNT = 11


class MethodInfoV1(Structure):
    """``n4m_method_info_v1_t`` (``n4m/estimator.h``)."""

    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_int32),
        ("method_id", c_char_p),
        ("fq_name", c_char_p),
        ("roles", c_uint32),
        ("n_params", c_int32),
        ("capabilities", c_uint64),
        ("state_format", c_char_p),
        ("inputs", c_int32 * FIT_INPUT_COUNT),
    ]


class ParamInfoV1(Structure):
    """``n4m_param_info_v1_t`` (``n4m/estimator.h``)."""

    _fields_ = [
        ("struct_size", c_uint32),
        ("type", c_int32),
        ("name", c_char_p),
        ("has_default", c_int32),
        ("n_choices", c_int32),
        ("default_length", c_int64),
        ("min_value", c_double),
        ("max_value", c_double),
        ("choices", POINTER(c_char_p)),
        ("recorded", c_int32),
    ]


class InputConditionV1(Structure):
    """``n4m_input_condition_v1_t`` (``n4m/estimator.h``, ABI 2.29)."""

    _fields_ = [
        ("struct_size", c_uint32),
        ("input", c_int32),
        ("param", c_int32),
        ("n_values", c_int32),
        ("values", POINTER(c_int64)),
    ]


__all__ = [
    "FIT_INPUT_COUNT",
    "Dtype",
    "FilterStats",
    "FitInputsV1",
    "InputConditionV1",
    "LinearPredictorSpec",
    "MatrixView",
    "MethodInfoV1",
    "OptimizerOptions",
    "ParamInfoV1",
    "SerializedModelInfoV1",
    "SerializedPipelineInfoV1",
    "SplitResult",
    "Status",
    "TransferMetrics",
]


class RankingOptionsV1(Structure):
    """Mirror of the versioned native ranking options; defaults come from C++."""

    _fields_ = [
        ("struct_size", c_uint64),
        ("method", c_int32),
        ("higher_is_better", c_int32),
        ("tie_tolerance", c_double),
        ("initial_mean", c_double),
        ("k_factor", c_double),
        ("elo_scale", c_double),
        ("prior_sigma", c_double),
        ("beta", c_double),
        ("dynamics", c_double),
        ("draw_margin", c_double),
        ("regularization", c_double),
        ("convergence_tolerance", c_double),
        ("max_iterations", c_int64),
    ]


class ExplainOptionsV1(Structure):
    """Mirror of ``n4m_explain_options_v1_t`` (``n4m/explain.h``); 72 bytes.

    Defaults come from ``n4m_explain_options_init_v1``.
    """

    _fields_ = [
        ("struct_size", c_uint64),
        ("method", c_int32),
        ("baseline", c_int32),
        ("n_outputs", c_int64),
        ("n_permutations", c_int64),
        ("n_coalitions", c_int64),
        ("lime_kernel_width", c_double),
        ("lime_ridge", c_double),
        ("max_batch_rows", c_int64),
        ("seed", c_uint64),
    ]


import ctypes as _component_ct


class MixedEffectsOptionsV1(_component_ct.Structure):
    """Value layout from mixed_effects.h."""
    _fields_ = [
        ("struct_size", _component_ct.c_uint64),
        ("reml", _component_ct.c_int32),
        ("reserved", _component_ct.c_int32),
        ("max_evaluations", _component_ct.c_int64),
        ("tolerance", _component_ct.c_double),
        ("rank_tolerance", _component_ct.c_double),
        ("boundary_tolerance", _component_ct.c_double),
    ]


class MixedEffectsSummaryV1(_component_ct.Structure):
    """Value layout from mixed_effects.h."""
    _fields_ = [
        ("struct_size", _component_ct.c_uint64),
        ("fit_state", _component_ct.c_int32),
        ("reason", _component_ct.c_int32),
        ("converged", _component_ct.c_int32),
        ("singular", _component_ct.c_int32),
        ("boundary", _component_ct.c_int32),
        ("optimizer_status", _component_ct.c_int32),
        ("observations", _component_ct.c_int64),
        ("fixed_effects", _component_ct.c_int64),
        ("group_terms", _component_ct.c_int64),
        ("design_rank", _component_ct.c_int64),
        ("total_group_levels", _component_ct.c_int64),
        ("evaluations", _component_ct.c_int64),
        ("objective", _component_ct.c_double),
        ("log_likelihood", _component_ct.c_double),
        ("residual_df", _component_ct.c_double),
        ("condition_number", _component_ct.c_double),
    ]


class FanovaOptionsV1(_component_ct.Structure):
    """Value layout from fanova.h."""
    _fields_ = [
        ("struct_size", _component_ct.c_uint64),
        ("num_trees", _component_ct.c_int32),
        ("max_depth", _component_ct.c_int32),
        ("min_samples_leaf", _component_ct.c_int32),
        ("max_features", _component_ct.c_int32),
        ("seed", _component_ct.c_uint64),
        ("max_order", _component_ct.c_int32),
        ("reserved", _component_ct.c_int32),
        ("max_marginal_evaluations", _component_ct.c_int64),
    ]


class FanovaSummaryV1(_component_ct.Structure):
    """Value layout from fanova.h."""
    _fields_ = [
        ("struct_size", _component_ct.c_uint64),
        ("fit_state", _component_ct.c_int32),
        ("reserved", _component_ct.c_int32),
        ("observations", _component_ct.c_int64),
        ("features", _component_ct.c_int64),
        ("trees", _component_ct.c_int64),
        ("informative_trees", _component_ct.c_int64),
        ("marginal_evaluations", _component_ct.c_int64),
        ("mean_tree_variance", _component_ct.c_double),
        ("remainder_fraction", _component_ct.c_double),
        ("train_rmse", _component_ct.c_double),
        ("validation_rmse", _component_ct.c_double),
        ("validation_r2", _component_ct.c_double),
    ]
