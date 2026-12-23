/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/estimators/multiblock.h — estimators.multiblock methods (ABI 2.0). */
#ifndef N4M_ESTIMATORS_MULTIBLOCK_H
#define N4M_ESTIMATORS_MULTIBLOCK_H
#include "n4m/n4m.h"   /* shared infra: status, matrix view, context, N4M_API */

#ifdef __cplusplus
extern "C" {
#endif

/* O2PLS (§16; Trygg & Wold 2003). Bi-directional OPLS with
 * `n_predictive` joint + `n_x_orthogonal` X-orthogonal +
 * `n_y_orthogonal` Y-orthogonal components. The result contains:
 *   "coefficients"    (n_features_x x n_features_y)
 *   "predictions"     (n_samples x n_features_y)
 *   "x_mean", "y_mean"
 *   "w_predictive"    (n_features_x x n_predictive)
 *   "c_predictive"    (n_features_y x n_predictive)
 *   "w_x_orthogonal"  (n_features_x x n_x_orthogonal)
 *   "c_y_orthogonal"  (n_features_y x n_y_orthogonal)
 *   "b_predictive"    (1 x n_predictive)
 *   scalar "rmse"
 *
 * The joint-SVD profile fits uncentered blocks and requires the requested
 * predictive and orthogonal dimensions to exist. For k = n_predictive +
 * max(n_x_orthogonal, n_y_orthogonal), each orthogonal count is bounded by
 * k and by the corresponding block's feature count minus k. A rank-deficient
 * score regression returns N4M_ERR_NUMERICAL_FAILURE.
 */
N4M_API n4m_status_t n4m_estimators_o2pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_predictive,
    int32_t n_x_orthogonal,
    int32_t n_y_orthogonal,
    n4m_method_result_t** out_result);

/* SO-PLS (§17). Sequential and Orthogonalized PLS for B X-blocks
 * predicting one Y. `X_blocks` is an array of `n_blocks`
 * n4m_matrix_view_t structs (all sharing X.rows = Y.rows).
 * `n_components_per_block` is a length-n_blocks int32 array.
 * The result is an affine predictor over the concatenated blocks
 * (n4m_model_from_method_result): y = y_mean + (x - x_mean) coefficients.
 * It contains:
 *   "predictions"  (n_samples x n_targets)
 *   "coefficients" (sum p_b x n_targets), "x_mean" (1 x sum p_b)
 *   "y_mean"       (1 x n_targets)
 *   For each block b: "block_coefficients_<b>" (p_b x n_targets), the rows
 *   of "coefficients" for block b
 *   scalars "n_blocks", "affine_predictor" (1)
 */
N4M_API n4m_status_t n4m_estimators_so_pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X_blocks,
    int32_t n_blocks,
    const n4m_matrix_view_t* Y,
    const int32_t* n_components_per_block,
    int64_t n_components_per_block_size,
    n4m_method_result_t** out_result);

/* OnPLS (§18). Generalized orthogonal projection for multi-block PLS.
 * Removes joint and per-block unique components.
 * Result contains scalars `n_blocks` and `n_joint`, plus per-block
 * loading matrices "joint_loadings_<b>", "unique_loadings_<b>" and
 * "joint_scores_<b>".
 */
N4M_API n4m_status_t n4m_estimators_on_pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X_blocks,
    int32_t n_blocks,
    int32_t n_joint,
    const int32_t* n_unique_per_block,
    int64_t n_unique_per_block_size,
    n4m_method_result_t** out_result);

/* ROSA (§19). Response-Oriented Sequential Alternation: at each
 * component, picks the block whose candidate score, orthogonalised against
 * the earlier scores, leaves the smallest residual sum of squares of Y.
 * The result is an affine predictor over the concatenated blocks, like
 * SO-PLS. It contains:
 *   "predictions"                  (n_samples x n_targets)
 *   "coefficients" (sum p_b x n_targets), "x_mean" (1 x sum p_b), "y_mean"
 *   "selected_block_per_component" int vector
 *   For each block b: "block_coefficients_<b>" (p_b x n_targets), the rows
 *   of "coefficients" for block b
 *   scalars "n_components", "affine_predictor" (1)
 */
N4M_API n4m_status_t n4m_estimators_rosa_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X_blocks,
    int32_t n_blocks,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    n4m_method_result_t** out_result);

/* ROSA with an explicit multi-response weight rule (ABI 2.29). canonical
 * != 0 is the rule of the authors' multiblock::rosa (canonical = TRUE): the
 * candidate weight of block b is W0 a / ||W0 a|| with W0 = X_b' R, where R
 * is the current response residual and a the first canonical coefficient
 * vector of X_b W0 against R. canonical == 0 uses the dominant left singular
 * vector of X_b' R (multiblock::rosa(canonical = FALSE), PLS2). Both rules
 * coincide for one response. n4m_estimators_rosa_fit is canonical = 1.
 */
N4M_API n4m_status_t n4m_estimators_rosa_fit_v2(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X_blocks,
    int32_t n_blocks,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t canonical,
    n4m_method_result_t** out_result);

/* MIR-PLS — Multiple Inverse Regression PLS (§13). Inverts the X→Y
 * relationship by running SIMPLS on (Y, X) and pseudoinverting the
 * resulting Y→X coefficients to obtain X→Y prediction coefficients.
 * The result contains:
 *   "coefficients"  (n_features x n_targets)
 *   "predictions"   (n_samples x n_targets)
 *   "x_mean", "y_mean"
 *   scalar "rmse"
 */
N4M_API n4m_status_t n4m_estimators_mir_pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    n4m_method_result_t** out_result);

/* MB-PLS — block-weighted multi-block PLS (Phase 4r). Predicts on the
 * concatenated feature matrix X (n × Σ block_sizes). Each response is centred;
 * n4m_config_set_mb_pls_scale_y also scales it for the fit. Result keys:
 *   "predictions"    (n × n_targets)
 *   "coefficients"   (Σ block_sizes × n_targets, original X and Y scales)
 *   "x_mean"         (1 × Σ block_sizes)
 *   "x_scale"        (1 × Σ block_sizes)
 *   "intercept"      (1 × n_targets)
 *   "block_weights"  (1 × n_blocks)
 *   scalar "n_blocks", scalar "rmse"
 */
N4M_API n4m_status_t n4m_estimators_mb_pls_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const int64_t* block_sizes,
    int64_t n_blocks,
    n4m_method_result_t** out_result);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_ESTIMATORS_MULTIBLOCK_H */
