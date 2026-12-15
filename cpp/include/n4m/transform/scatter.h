/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/transform/scatter.h — transform.scatter methods (ABI 2.0). */
#ifndef N4M_TRANSFORM_SCATTER_H
#define N4M_TRANSFORM_SCATTER_H
#include "n4m/n4m.h"   /* shared infra: status, matrix view, context, N4M_API */

#ifdef __cplusplus
extern "C" {
#endif

/* ---------- SNV (Standard Normal Variate) -------------------------------- */
/* Row-wise (x - mean) / sd (numpy mean/std with ddof, within rounding) and
 * the nirs4all rule that a zero SD leaves the row unscaled. A constant finite
 * row (all values equal) maps to exact zeros when centred and is never scaled,
 * so the rounding residue of a computed mean is never standardized into
 * signal. Finite rows are rescaled by powers of two and summed with
 * compensation, so they neither overflow nor underflow; a non-finite result
 * for a finite row gives N4M_ERR_NUMERICAL_FAILURE. Rows containing NaN/Inf
 * propagate them. For nonempty input with with_std enabled, ddof must be less
 * than the feature count; otherwise transform returns N4M_ERR_INVALID_ARGUMENT
 * before any output write, including for constant or non-finite rows.
 * With with_std disabled, every nonnegative C-int ddof is valid.
 * n4m_preflight_snv_compute adds per-row rounding bounds. */
typedef struct n4m_pp_snv_handle_t n4m_pp_snv_handle_t;
N4M_API n4m_status_t n4m_transform_snv_create(n4m_pp_snv_handle_t** out,
                                        int with_mean, int with_std, int ddof);
N4M_API void         n4m_transform_snv_destroy(n4m_pp_snv_handle_t* handle);
N4M_API n4m_status_t n4m_transform_snv_transform(const n4m_pp_snv_handle_t* handle,
                                           n4m_matrix_view_t X,
                                           n4m_matrix_view_t out);

/* ---------- LocalSNV (sliding-window SNV) -------------------------------- */
typedef struct n4m_pp_lsnv_handle_t n4m_pp_lsnv_handle_t;
typedef enum n4m_pp_lsnv_pad_mode_t {
    N4M_PP_LSNV_PAD_REFLECT  = 0,
    N4M_PP_LSNV_PAD_EDGE     = 1,
    N4M_PP_LSNV_PAD_CONSTANT = 2
} n4m_pp_lsnv_pad_mode_t;
/* `window` must be an odd integer >= 3. */
N4M_API n4m_status_t n4m_transform_local_snv_create(n4m_pp_lsnv_handle_t** out,
                                         int32_t window, int32_t pad_mode,
                                         double constant_value);
N4M_API void         n4m_transform_local_snv_destroy(n4m_pp_lsnv_handle_t* handle);
N4M_API n4m_status_t n4m_transform_local_snv_transform(const n4m_pp_lsnv_handle_t* handle,
                                            n4m_matrix_view_t X,
                                            n4m_matrix_view_t out);

/* ---------- RobustSNV (median + k * MAD) --------------------------------- */
typedef struct n4m_pp_rnv_handle_t n4m_pp_rnv_handle_t;
N4M_API n4m_status_t n4m_transform_robust_snv_create(n4m_pp_rnv_handle_t** out,
                                        int with_center, int with_scale,
                                        double k);
N4M_API void         n4m_transform_robust_snv_destroy(n4m_pp_rnv_handle_t* handle);
N4M_API n4m_status_t n4m_transform_robust_snv_transform(const n4m_pp_rnv_handle_t* handle,
                                           n4m_matrix_view_t X,
                                           n4m_matrix_view_t out);

/* ---------- AreaNormalization -------------------------------------------- */
typedef struct n4m_pp_area_handle_t n4m_pp_area_handle_t;
typedef enum n4m_pp_area_method_t {
    N4M_PP_AREA_SUM     = 0,
    N4M_PP_AREA_ABS_SUM = 1,
    N4M_PP_AREA_TRAPZ   = 2
} n4m_pp_area_method_t;
N4M_API n4m_status_t n4m_transform_area_normalization_create(n4m_pp_area_handle_t** out,
                                         int32_t method);
N4M_API void         n4m_transform_area_normalization_destroy(n4m_pp_area_handle_t* handle);
N4M_API n4m_status_t n4m_transform_area_normalization_transform(const n4m_pp_area_handle_t* handle,
                                            n4m_matrix_view_t X,
                                            n4m_matrix_view_t out);

/* ---------- MSC (Multiplicative Scatter Correction) ---------------------- */
/*
 * Conventional row-wise scatter correction calibrated against the mean
 * spectrum of the training matrix:
 *   reference[j] = mean(X[:, j])              # length n_features
 *   (offset[i], slope[i]) = ols(X[i, :] ~ 1 + reference)
 *   X'[i, j] = (X[i, j] - offset[i]) / slope[i]
 * Inverse uses the row coefficients stored by the last `_transform` call on
 * the same handle:
 *   X[i, j] = X'[i, j] * slope[i] + offset[i]
 *
 * Matches `prospectr::msc` / `pls::msc` for the default reference-spectrum
 * contract. The historical nirs4all column-regression variant is intentionally
 * not the validation target for this ABI.
 *
 * `_fit` requires at least one row and at least two columns.
 */
typedef struct n4m_pp_msc_handle_t n4m_pp_msc_handle_t;
N4M_API n4m_status_t n4m_transform_msc_create(n4m_pp_msc_handle_t** out);
N4M_API void         n4m_transform_msc_destroy(n4m_pp_msc_handle_t* handle);
N4M_API n4m_status_t n4m_transform_msc_fit(n4m_pp_msc_handle_t* handle,
                                     n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_msc_transform(n4m_pp_msc_handle_t* handle,
                                           n4m_matrix_view_t X,
                                           n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_msc_inverse_transform(
    const n4m_pp_msc_handle_t* handle,
    n4m_matrix_view_t X,
    n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_msc_is_fitted(const n4m_pp_msc_handle_t* handle,
                                           int* out_fitted);
/* Export/import the fitted reference spectrum, not the source training rows.
 * A restored handle produces the same forward transform as the fitted handle.
 * `reference_size` returns N4M_ERR_NOT_FITTED before a successful fit/import.
 * `set_reference` rejects non-finite or zero-variance references. */
N4M_API n4m_status_t n4m_transform_msc_reference_size(
    const n4m_pp_msc_handle_t* handle, int64_t* out_cols);
N4M_API n4m_status_t n4m_transform_msc_get_reference(
    const n4m_pp_msc_handle_t* handle, double* out, int64_t cols);
N4M_API n4m_status_t n4m_transform_msc_set_reference(
    n4m_pp_msc_handle_t* handle, const double* reference, int64_t cols);

/* ---------- EMSC (Extended Multiplicative Scatter Correction) ------------ */
/*
 * Per-sample scatter correction (Martens and Stark 1991). For each row x_i,
 * solve the least-squares system
 *     x_i ≈ c[0] * ref + c[1] + sum_{d=1..degree} c[d+1] * t^d
 * then subtract the additive terms and divide by the reference coefficient:
 *     x'_i = (x_i - c[1] - sum_{d=1..degree} c[d+1] * t^d) / c[0]
 *
 * `ref` is the per-column mean of the training matrix (length n_features).
 * `t` is the channel index scaled to [-1, 1]; any affine image of the index
 * spans the same polynomial space and gives the same corrected spectra. The
 * constant term is always part of the model, as in R EMSC::EMSC.
 *
 * No inverse transform: the polynomial subtraction is per-row data-driven
 * and discards the row-specific coefficients, so inversion would require
 * re-storing them.
 *
 * `_create` requires `degree >= 0`.
 * `_fit`    requires `X.rows >= 1` and `X.cols >= degree + 2` (basis
 *           dimensionality: reference, constant and `degree` powers).
 * Fit and reference import return N4M_ERR_NUMERICAL_FAILURE for deficient
 * rank (sigma_min <= X.cols * DBL_EPSILON * sigma_max). Transform returns
 * the same status when the absolute reference coefficient is <= DBL_EPSILON.
 */
typedef struct n4m_pp_emsc_handle_t n4m_pp_emsc_handle_t;
N4M_API n4m_status_t n4m_transform_emsc_create(n4m_pp_emsc_handle_t** out,
                                         int32_t degree);
N4M_API void         n4m_transform_emsc_destroy(n4m_pp_emsc_handle_t* handle);
N4M_API n4m_status_t n4m_transform_emsc_fit(n4m_pp_emsc_handle_t* handle,
                                      n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_emsc_transform(const n4m_pp_emsc_handle_t* handle,
                                            n4m_matrix_view_t X,
                                            n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_emsc_is_fitted(const n4m_pp_emsc_handle_t* handle,
                                            int* out_fitted);
N4M_API n4m_status_t n4m_transform_emsc_reference_size(
    const n4m_pp_emsc_handle_t* handle, int64_t* out_cols);
N4M_API n4m_status_t n4m_transform_emsc_get_reference(
    const n4m_pp_emsc_handle_t* handle, double* out, int64_t cols);
N4M_API n4m_status_t n4m_transform_emsc_set_reference(
    n4m_pp_emsc_handle_t* handle, const double* reference, int64_t cols);

typedef struct n4m_pp_local_centering_handle_t n4m_pp_local_centering_handle_t;
N4M_API n4m_status_t n4m_transform_local_centering_create(
    n4m_pp_local_centering_handle_t** out);
N4M_API void n4m_transform_local_centering_destroy(
    n4m_pp_local_centering_handle_t* handle);
N4M_API n4m_status_t n4m_transform_local_centering_fit(
    n4m_pp_local_centering_handle_t* handle,
    n4m_matrix_view_t source, n4m_matrix_view_t target);
N4M_API n4m_status_t n4m_transform_local_centering_transform(
    const n4m_pp_local_centering_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_local_centering_is_fitted(
    const n4m_pp_local_centering_handle_t* handle, int* out_fitted);

typedef struct n4m_pp_weighted_snv_handle_t n4m_pp_weighted_snv_handle_t;
N4M_API n4m_status_t n4m_transform_weighted_snv_create(
    n4m_pp_weighted_snv_handle_t** out, const double* weights,
    int64_t n_weights, int32_t ddof, double eps);
N4M_API void n4m_transform_weighted_snv_destroy(n4m_pp_weighted_snv_handle_t* handle);
N4M_API n4m_status_t n4m_transform_weighted_snv_fit(
    n4m_pp_weighted_snv_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_weighted_snv_transform(
    const n4m_pp_weighted_snv_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_weighted_snv_is_fitted(
    const n4m_pp_weighted_snv_handle_t* handle, int* out_fitted);

/* Historical correlation-weighted SNV. eps retains its original meaning. */
typedef struct n4m_pp_vsn_handle_t n4m_pp_vsn_handle_t;
N4M_API n4m_status_t n4m_transform_vsn_create(n4m_pp_vsn_handle_t** out, double eps);
N4M_API void n4m_transform_vsn_destroy(n4m_pp_vsn_handle_t* handle);
N4M_API n4m_status_t n4m_transform_vsn_fit(n4m_pp_vsn_handle_t* handle,
                                    n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_vsn_transform(
    const n4m_pp_vsn_handle_t* handle, n4m_matrix_view_t X,
    n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_vsn_is_fitted(
    const n4m_pp_vsn_handle_t* handle, int* out_fitted);

/* Rabatel variable sorting for normalization (ABI 2.29). */
typedef struct n4m_pp_vsn_v2_handle_t n4m_pp_vsn_v2_handle_t;
struct n4m_fit_inputs_v1_t; /* declared in n4m/estimator.h */

typedef enum n4m_vsn_correction_t {
    N4M_VSN_CORRECTION_AUTO = 0,
    N4M_VSN_WEIGHTED_SNV = 1,
    N4M_VSN_WEIGHTED_EMSC = 2,
    N4M_VSN_WEIGHTED_DETREND_SNV = 3
} n4m_vsn_correction_t;

typedef enum n4m_vsn_consensus_threshold_t {
    N4M_VSN_CONSENSUS_STRICT = 0,
    N4M_VSN_CONSENSUS_INCLUSIVE = 1
} n4m_vsn_consensus_threshold_t;

typedef enum n4m_vsn_empty_consensus_t {
    N4M_VSN_EMPTY_CONSENSUS_REFUSE = 0,
    N4M_VSN_EMPTY_CONSENSUS_ALL_VARIABLES = 1
} n4m_vsn_empty_consensus_t;

typedef enum n4m_vsn_polynomial_correction_t {
    N4M_VSN_POLYNOMIAL_WEIGHTED_EMSC = 0,
    N4M_VSN_POLYNOMIAL_WEIGHTED_DETREND_SNV = 1
} n4m_vsn_polynomial_correction_t;

/* A NULL config uses the paper defaults. Set struct_size to sizeof(config).
 * Zero q, pair count, iteration count or tolerance requests automatic
 * selection independently. For the MATLAB automatic search set weight_power
 * to 2 explicitly. polynomial_correction applies to auto correction at q > 2.
 * reference is optional and copied by create. It applies only to EMSC. */
typedef struct n4m_vsn_config_v2_t {
    uint32_t struct_size;
    int32_t n_parameters;
    int32_t n_pairs;
    int32_t n_iterations;
    double tolerance;
    double weight_power;
    int32_t correction; /* n4m_vsn_correction_t */
    int32_t consensus_threshold; /* n4m_vsn_consensus_threshold_t */
    int32_t empty_consensus; /* n4m_vsn_empty_consensus_t */
    int32_t polynomial_correction; /* n4m_vsn_polynomial_correction_t */
    int64_t seed;
    const double* reference;
    int64_t n_reference;
} n4m_vsn_config_v2_t;

typedef struct n4m_vsn_fitted_params_v2_t {
    uint32_t struct_size;
    int32_t n_parameters;
    int32_t n_pairs;
    int32_t n_iterations;
    double tolerance;
    double weight_power;
    int32_t correction; /* resolved n4m_vsn_correction_t */
    int32_t consensus_threshold; /* n4m_vsn_consensus_threshold_t */
    int32_t empty_consensus; /* n4m_vsn_empty_consensus_t */
    int32_t polynomial_correction; /* n4m_vsn_polynomial_correction_t */
    int64_t n_features;
} n4m_vsn_fitted_params_v2_t;

N4M_API n4m_status_t n4m_transform_vsn_create_v2(
    n4m_context_t* ctx, n4m_pp_vsn_v2_handle_t** out, const n4m_vsn_config_v2_t* config);
N4M_API void n4m_transform_vsn_destroy_v2(n4m_pp_vsn_v2_handle_t* handle);
/* X is required, Y is optional and ignored, and draws are optional. A failed
 * fit preserves the last fitted state. Replay records are ordered distinct
 * zero-based spectrum pairs and variable subsets, in fit traversal order. */
N4M_API n4m_status_t n4m_transform_vsn_fit_v2(
    n4m_context_t* ctx, n4m_pp_vsn_v2_handle_t* handle, const struct n4m_fit_inputs_v1_t* inputs);
N4M_API n4m_status_t n4m_transform_vsn_transform_v2(
    n4m_context_t* ctx, const n4m_pp_vsn_v2_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_vsn_is_fitted_v2(
    const n4m_pp_vsn_v2_handle_t* handle, int32_t* out_fitted);
/* Each non-NULL buffer must have capacity >= n_features. At least one is
 * required. Both are in feature order and retain the frequency scale. */
N4M_API n4m_status_t n4m_transform_vsn_get_weights_v2(
    const n4m_pp_vsn_v2_handle_t* handle, double* raw, double* effective, int64_t capacity);
/* Set out->struct_size to sizeof(*out) before calling. */
N4M_API n4m_status_t n4m_transform_vsn_get_fitted_params_v2(
    const n4m_pp_vsn_v2_handle_t* handle, n4m_vsn_fitted_params_v2_t* out);

typedef struct n4m_pp_piecewise_snv_handle_t n4m_pp_piecewise_snv_handle_t;
N4M_API n4m_status_t n4m_transform_piecewise_snv_create(
    n4m_pp_piecewise_snv_handle_t** out, int32_t window,
    int32_t ddof, double eps);
N4M_API void n4m_transform_piecewise_snv_destroy(n4m_pp_piecewise_snv_handle_t* handle);
N4M_API n4m_status_t n4m_transform_piecewise_snv_fit(
    n4m_pp_piecewise_snv_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_piecewise_snv_transform(
    const n4m_pp_piecewise_snv_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_piecewise_snv_is_fitted(
    const n4m_pp_piecewise_snv_handle_t* handle, int* out_fitted);

typedef struct n4m_pp_piecewise_msc_handle_t n4m_pp_piecewise_msc_handle_t;
typedef struct n4m_pp_localized_msc_handle_t n4m_pp_localized_msc_handle_t;
N4M_API n4m_status_t n4m_transform_piecewise_msc_create(
    n4m_pp_piecewise_msc_handle_t** out, const double* reference,
    int64_t n_reference, int32_t window, double eps);
N4M_API void n4m_transform_piecewise_msc_destroy(
    n4m_pp_piecewise_msc_handle_t* handle);
N4M_API n4m_status_t n4m_transform_piecewise_msc_fit(
    n4m_pp_piecewise_msc_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_piecewise_msc_transform(
    const n4m_pp_piecewise_msc_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_piecewise_msc_is_fitted(
    const n4m_pp_piecewise_msc_handle_t* handle, int* out_fitted);
N4M_API n4m_status_t n4m_transform_localized_msc_create(
    n4m_pp_localized_msc_handle_t** out, const double* reference,
    int64_t n_reference, int32_t window, double eps);
N4M_API void n4m_transform_localized_msc_destroy(
    n4m_pp_localized_msc_handle_t* handle);
N4M_API n4m_status_t n4m_transform_localized_msc_fit(
    n4m_pp_localized_msc_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_localized_msc_transform(
    const n4m_pp_localized_msc_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_localized_msc_is_fitted(
    const n4m_pp_localized_msc_handle_t* handle, int* out_fitted);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_TRANSFORM_SCATTER_H */
