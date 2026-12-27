/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/domain_adaptation.h — domain_adaptation role header (ABI 2.0). */
#ifndef N4M_DOMAIN_ADAPTATION_H
#define N4M_DOMAIN_ADAPTATION_H
#include "n4m/n4m.h"   /* shared infra: status, matrix view, context, N4M_API */

#ifdef __cplusplus
extern "C" {
#endif

/* ---------- External Parameter Orthogonalisation (Roger 2003) ----------
 * EPO removes the k leading principal directions P of a matrix D of
 * difference spectra from every spectrum: transform(X) = (X - m)(I - P P')
 * + m, m the calibration column mean when `scale` (else 0); new rows need no
 * external parameter. D comes from the fit:
 *   - fit_groups (ABI 2.29): rows sharing a group code are one sample under
 *     several external conditions; D = each row minus its group mean, P its
 *     first n_components right singular vectors (Roger 2003);
 *   - fit_differences (ABI 2.29): D (any rows, X's columns) is given; X
 *     supplies the calibration mean;
 *   - fit: one measured value d per row; D is the regression row
 *     B = dc'Xc / dc'dc of the centred X on the centred d (one direction,
 *     P = B / ||B||; no direction when B = 0).
 * n_components must lie in [1, min(rows of D, cols)] (fit_groups: at most
 * rows - n_groups); fewer resolved directions in D than n_components is
 * N4M_ERR_NUMERICAL_FAILURE. transform_with_d applies the same projection
 * to a `fit` state and accepts d (one value per row) for compatibility.
 * It returns N4M_ERR_UNSUPPORTED after fit_groups / fit_differences.
 * n_components (ABI 2.29) reports k of a
 * fitted handle (0 when B = 0). */
typedef struct n4m_pp_epo_handle_t n4m_pp_epo_handle_t;
N4M_API n4m_status_t n4m_domain_adaptation_epo_create(n4m_pp_epo_handle_t** out, int scale);
N4M_API void         n4m_domain_adaptation_epo_destroy(n4m_pp_epo_handle_t* handle);
N4M_API n4m_status_t n4m_domain_adaptation_epo_fit(n4m_pp_epo_handle_t* handle,
                                     n4m_matrix_view_t X,
                                     const double* d, int64_t d_len);
N4M_API n4m_status_t n4m_domain_adaptation_epo_transform(const n4m_pp_epo_handle_t* handle,
                                           n4m_matrix_view_t X,
                                           n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_epo_transform_with_d(
    const n4m_pp_epo_handle_t* handle,
    n4m_matrix_view_t X,
    const double* d, int64_t d_len,
    n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_epo_inverse_transform(
    const n4m_pp_epo_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_epo_is_fitted(const n4m_pp_epo_handle_t* handle,
                                           int* out_fitted);
N4M_API n4m_status_t n4m_domain_adaptation_epo_fit_groups(n4m_pp_epo_handle_t* handle,
                                                          n4m_matrix_view_t X,
                                                          const int64_t* groups,
                                                          int64_t groups_len,
                                                          int32_t n_components);
N4M_API n4m_status_t n4m_domain_adaptation_epo_fit_differences(n4m_pp_epo_handle_t* handle,
                                                               n4m_matrix_view_t X,
                                                               n4m_matrix_view_t D,
                                                               int32_t n_components);
N4M_API n4m_status_t n4m_domain_adaptation_epo_n_components(
    const n4m_pp_epo_handle_t* handle, int32_t* out_n_components);

/* ============================================================================
 * 21. Phase 20 — Transfer metrics utility (n4m_transfer_*)
 * ============================================================================
 *
 * Centroid and spread use one pooled PCA with a shared origin and axes.
 * Both require aligned features and return NaN for unequal feature counts.
 * NaN denotes an inapplicable metric. The legacy struct's cka_similarity field
 * retains its historical covariance-similarity value for binary compatibility.
 * Use the v2 entry point for explicitly paired linear CKA.
 * The neighbor count must satisfy 1 <= k_neighbors < min(rows) / 2.
 */
typedef struct n4m_transfer_metrics_t {
    double centroid_distance;
    double cka_similarity;
    double grassmann_distance;
    double rv_coefficient;
    double procrustes_disparity;
    double trustworthiness;
    double spread_distance;
    double evr_source;
    double evr_target;
} n4m_transfer_metrics_t;

N4M_API n4m_status_t n4m_domain_adaptation_transfer_metrics_compute(
    n4m_matrix_view_t X_source,
    n4m_matrix_view_t X_target,
    int32_t n_components,
    int32_t k_neighbors,
    uint64_t seed,
    n4m_transfer_metrics_t* out);

typedef struct n4m_transfer_metrics_v2_t {
    double centroid_distance;
    double cka_similarity;
    double grassmann_distance;
    double rv_coefficient;
    double procrustes_disparity;
    double trustworthiness;
    double spread_distance;
    double evr_source;
    double evr_target;
    double covariance_similarity;
} n4m_transfer_metrics_v2_t;

/* paired=1 declares equal row counts and corresponding rows in the same order.
 * Linear CKA uses the centered input representations and is NaN when paired=0
 * or either representation is constant. Covariance similarity uses separately
 * fitted PCA scores and accepts unpaired domains.
 */
N4M_API n4m_status_t n4m_domain_adaptation_transfer_metrics_compute_v2(
    n4m_matrix_view_t X_source,
    n4m_matrix_view_t X_target,
    int32_t n_components,
    int32_t k_neighbors,
    uint64_t seed,
    int paired,
    n4m_transfer_metrics_v2_t* out);

/* ---- Choice of the preprocessing for a second instrument (ABI 2.32) ----
 *
 * The rows of `source` come from the first instrument, those of `target` from
 * the second one. A chain is a list of steps. Its score says how much closer
 * it brings the two instruments than the spectra without a step (raw):
 *
 *   score = centroid_weight   * removed(centroid_distance)
 *         + covariance_weight * covariance_similarity   (0 when not finite)
 *         + spread_weight     * removed(spread_distance)
 *         + evr_weight        * min(evr_source / raw evr_source, 1)
 *   removed(d) = (raw d - d) / raw d, kept in [-1, 1]
 *              = -min(d, 1) when raw d < 1e-10
 *
 * When the raw evr_source is below 1e-10, the last ratio is 1 if evr_source is
 * below it too, and 0 if not. Four of the nine measures make the score. The
 * five others (cka_similarity, grassmann_distance, rv_coefficient,
 * procrustes_disparity, evr_target) are reported and have no part in it. The
 * measures are those of
 * n4m_domain_adaptation_transfer_metrics_compute_v2 for unpaired rows.
 *
 * Search: every candidate is scored, and the chain without a step. With
 * depth > 1, each chain of the last round is followed by each of the `keep`
 * best candidates, unless it already holds all the steps of the candidate.
 * Equal scores keep the order in which the chains were tried.
 *
 * The session names the chains and never applies a step, so a step can be an
 * estimator of n4m or an operator of the caller:
 *
 *   while (next(..., &steps, &n_steps, &round) == N4M_OK && n_steps > 0)
 *       fit the steps on source, apply them to source and target, then
 *       submit(...) the two matrices, or leave_out(...) when a step fails
 *   result(...)
 *
 * The procedure utilities.transfer_choice runs this loop on the default
 * candidates. */
typedef struct n4m_transfer_choice_options_v1_t {
    uint64_t struct_size;
    int64_t n_components;     /* of the measures, >= 1 (default 10) */
    int64_t depth;            /* rounds: candidates in a chain, >= 1 (default 1) */
    int64_t keep;             /* candidates that make longer chains, >= 1 (default 5) */
    uint64_t seed;            /* subsample of spread_distance (default 0) */
    double centroid_weight;   /* 0.4 */
    double covariance_weight; /* 0.3 */
    double spread_weight;     /* 0.2 */
    double evr_weight;        /* 0.1 */
} n4m_transfer_choice_options_v1_t;

typedef struct n4m_transfer_choice_s n4m_transfer_choice_t;

N4M_API n4m_status_t n4m_transfer_choice_options_init_v1(
    n4m_transfer_choice_options_v1_t* options);

/* Candidate c is the steps candidate_steps[candidate_offsets[c]] to
 * candidate_steps[candidate_offsets[c + 1] - 1]. A step is a number of the
 * caller, >= 0: equal numbers are the same step with the same parameters. The
 * candidates without a step are dropped. Everything is copied.
 * options NULL = the defaults. */
N4M_API n4m_status_t n4m_transfer_choice_create_v1(
    n4m_context_t* ctx, const n4m_matrix_view_t* source, const n4m_matrix_view_t* target,
    const int64_t* candidate_steps, const int64_t* candidate_offsets, int64_t n_candidates,
    const n4m_transfer_choice_options_v1_t* options, n4m_transfer_choice_t** out);
N4M_API void n4m_transfer_choice_destroy(n4m_transfer_choice_t* choice);

/* The chain to apply. *out_n_steps is 0 when the search is complete.
 * *out_steps is borrowed until the next submit, leave_out or destroy.
 * *out_round (may be NULL) is 1 for the candidates, in their order. */
N4M_API n4m_status_t n4m_transfer_choice_next_v1(
    n4m_context_t* ctx, n4m_transfer_choice_t* choice, const int64_t** out_steps,
    int64_t* out_n_steps, int64_t* out_round);

/* The spectra of the two instruments after the chain, with the same rows.
 * N4M_ERR_NUMERICAL_FAILURE: the chain has no score (a value or a measure is
 * not finite). It is left out and the search goes on. After any other error
 * the session still waits for this chain. */
N4M_API n4m_status_t n4m_transfer_choice_submit_v1(n4m_context_t* ctx,
                                                   n4m_transfer_choice_t* choice,
                                                   const n4m_matrix_view_t* source,
                                                   const n4m_matrix_view_t* target);
/* Goes on without this chain. */
N4M_API n4m_status_t n4m_transfer_choice_leave_out_v1(n4m_context_t* ctx,
                                                      n4m_transfer_choice_t* choice);

/* The chains from the best to the worst:
 *   "scores"        (n_chains x 1)
 *   "measures"      (n_chains x 9), "raw_measures" (1 x 9)
 *   "measure_names" strings, the columns of both
 *   "chain_steps", "chain_offsets" int64, chain i as a candidate above. The
 *                   chain without a step is always there. */
N4M_API n4m_status_t n4m_transfer_choice_result_v1(n4m_context_t* ctx,
                                                   const n4m_transfer_choice_t* choice,
                                                   n4m_method_result_t** out);

/* "candidates": the 18 default candidates, one estimator each, as JSON
 * {"method_id": ..., "params": {...}} with the parameters that differ from
 * the defaults of the estimator. */
N4M_API n4m_status_t n4m_transfer_choice_default_candidates_v1(n4m_context_t* ctx,
                                                               n4m_method_result_t** out);

typedef struct n4m_pp_direct_standardization_handle_t
    n4m_pp_direct_standardization_handle_t;
N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_create(
    n4m_pp_direct_standardization_handle_t** out, int fit_intercept, double ridge);
N4M_API void n4m_domain_adaptation_direct_standardization_destroy(
    n4m_pp_direct_standardization_handle_t* handle);
N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_fit(
    n4m_pp_direct_standardization_handle_t* handle,
    n4m_matrix_view_t source, n4m_matrix_view_t target);
N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_transform(
    const n4m_pp_direct_standardization_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_direct_standardization_is_fitted(
    const n4m_pp_direct_standardization_handle_t* handle, int* out_fitted);

typedef struct n4m_pp_robust_direct_standardization_handle_t
    n4m_pp_robust_direct_standardization_handle_t;
N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_create(
    n4m_pp_robust_direct_standardization_handle_t** out, int fit_intercept,
    double ridge, double trim_quantile, int32_t max_iter);
N4M_API void n4m_domain_adaptation_robust_direct_standardization_destroy(
    n4m_pp_robust_direct_standardization_handle_t* handle);
N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_fit(
    n4m_pp_robust_direct_standardization_handle_t* handle,
    n4m_matrix_view_t source, n4m_matrix_view_t target);
N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_transform(
    const n4m_pp_robust_direct_standardization_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_robust_direct_standardization_is_fitted(
    const n4m_pp_robust_direct_standardization_handle_t* handle, int* out_fitted);

typedef struct n4m_pp_piecewise_direct_standardization_handle_t
    n4m_pp_piecewise_direct_standardization_handle_t;
N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_create(
    n4m_pp_piecewise_direct_standardization_handle_t** out,
    int32_t window_size, int fit_intercept, double ridge);
N4M_API void n4m_domain_adaptation_piecewise_direct_standardization_destroy(
    n4m_pp_piecewise_direct_standardization_handle_t* handle);
N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_fit(
    n4m_pp_piecewise_direct_standardization_handle_t* handle,
    n4m_matrix_view_t source, n4m_matrix_view_t target);
N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_transform(
    const n4m_pp_piecewise_direct_standardization_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_domain_adaptation_piecewise_direct_standardization_is_fitted(
    const n4m_pp_piecewise_direct_standardization_handle_t* handle,
    int* out_fitted);

typedef struct n4m_pp_slope_bias_handle_t n4m_pp_slope_bias_handle_t;
N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_create(
    n4m_pp_slope_bias_handle_t** out);
N4M_API void n4m_domain_adaptation_slope_bias_destroy(n4m_pp_slope_bias_handle_t* handle);
N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_fit(
    n4m_pp_slope_bias_handle_t* handle,
    const double* source, const double* target, int64_t n);
N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_transform(
    const n4m_pp_slope_bias_handle_t* handle,
    const double* y, int64_t n, double* out);
N4M_API n4m_status_t n4m_domain_adaptation_slope_bias_is_fitted(
    const n4m_pp_slope_bias_handle_t* handle, int* out_fitted);

/* Domain-invariant PLS (§13). Penalizes the SIMPLS direction's alignment
 * with the source-vs-target mean difference. The result contains:
 *   "coefficients"        (n_features x n_targets)
 *   "predictions"         (n_samples  x n_targets)
 *   "x_mean", "y_mean"
 *   scalar "rmse_source"  in-sample RMSE on source data
 */
N4M_API n4m_status_t n4m_domain_adaptation_di_pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X_source,
    const n4m_matrix_view_t* Y_source,
    const n4m_matrix_view_t* X_target,
    double di_lambda,
    n4m_method_result_t** out_result);

/* PDS — Piecewise Direct Standardization (§13). Fits per-target-column
 * windowed minimum-norm least-squares maps from source instrument X_source to target
 * X_target. The result contains:
 *   "transformation"  (n_features_target x n_features_source)
 *   "predictions"     (n_samples x n_features_target) — X_source @ T^T
 *   scalar "rmse" — frobenius error vs X_target
 *   scalar "window_half_width"
 */
N4M_API n4m_status_t n4m_domain_adaptation_pds_fit(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X_source,
    const n4m_matrix_view_t* X_target,
    int32_t window_half_width,
    n4m_method_result_t** out_result);

/* DS — Direct Standardization (§13). Fits a minimum-norm least-squares
 * map through the origin by SVD (bias is zero). The
 * result contains:
 *   "transformation" (n_features_source x n_features_target)
 *   "bias"           (1 x n_features_target)
 *   "predictions"    (n_samples x n_features_target)
 *   scalar "rmse"
 */
N4M_API n4m_status_t n4m_domain_adaptation_ds_fit(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X_source,
    const n4m_matrix_view_t* X_target,
    n4m_method_result_t** out_result);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_DOMAIN_ADAPTATION_H */
