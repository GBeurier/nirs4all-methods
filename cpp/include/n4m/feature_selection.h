/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/feature_selection.h — feature_selection role header (ABI 2.0). */
#ifndef N4M_FEATURE_SELECTION_H
#define N4M_FEATURE_SELECTION_H
#include "n4m/n4m.h"   /* shared infra: status, matrix view, context, N4M_API */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_filter_variance_handle_t n4m_filter_variance_handle_t;
N4M_API n4m_status_t n4m_feature_selection_variance_create(
    n4m_filter_variance_handle_t** out, double threshold, int32_t top_k);
N4M_API void n4m_feature_selection_variance_destroy(n4m_filter_variance_handle_t* handle);
N4M_API n4m_status_t n4m_feature_selection_variance_fit(
    n4m_filter_variance_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_feature_selection_variance_transform(
    const n4m_filter_variance_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_feature_selection_variance_output_cols(
    const n4m_filter_variance_handle_t* handle, int64_t* out_cols);
N4M_API n4m_status_t n4m_feature_selection_variance_is_fitted(
    const n4m_filter_variance_handle_t* handle, int* out_fitted);

typedef struct n4m_filter_correlation_handle_t n4m_filter_correlation_handle_t;
N4M_API n4m_status_t n4m_feature_selection_correlation_create(
    n4m_filter_correlation_handle_t** out, double threshold, int32_t top_k);
N4M_API void n4m_feature_selection_correlation_destroy(
    n4m_filter_correlation_handle_t* handle);
N4M_API n4m_status_t n4m_feature_selection_correlation_fit(
    n4m_filter_correlation_handle_t* handle,
    n4m_matrix_view_t X, const double* y, int64_t n_y);
N4M_API n4m_status_t n4m_feature_selection_correlation_transform(
    const n4m_filter_correlation_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_feature_selection_correlation_output_cols(
    const n4m_filter_correlation_handle_t* handle, int64_t* out_cols);
N4M_API n4m_status_t n4m_feature_selection_correlation_is_fitted(
    const n4m_filter_correlation_handle_t* handle, int* out_fitted);

typedef struct n4m_interval_generator_handle_t n4m_interval_generator_handle_t;
N4M_API n4m_status_t n4m_feature_selection_interval_generator_create(
    n4m_interval_generator_handle_t** out, int32_t interval_size, int32_t step);
N4M_API void n4m_feature_selection_interval_generator_destroy(
    n4m_interval_generator_handle_t* handle);
N4M_API n4m_status_t n4m_feature_selection_interval_generator_fit(
    n4m_interval_generator_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_feature_selection_interval_generator_transform(
    const n4m_interval_generator_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_feature_selection_interval_generator_output_cols(
    const n4m_interval_generator_handle_t* handle, int64_t* out_cols);
N4M_API n4m_status_t n4m_feature_selection_interval_generator_is_fitted(
    const n4m_interval_generator_handle_t* handle, int* out_fitted);

/* VIP / coefficient-magnitude / selectivity-ratio rankers (Phase 5a). Method
 * enum: 0=VIP, 1=coefficient magnitude, 2=selectivity ratio. Result:
 * "scores" (1 x n_features), int64 "selected_indices" (top_k by descending
 * score, lowest index on ties), scalars "n_features", "top_k", "method".
 *
 * VIP needs store_scores = 1 at fit time; VIP and the selectivity ratio do
 * not depend on the units of X or Y (no magnitude threshold is applied).
 *   VIP_j = sqrt(p sum_a SSY_a w_ja^2 / sum_a SSY_a) (Wold; R
 *   plsVarSel::VIP), w_a the orthonormal NIPALS loading weights: the
 *   Gram-Schmidt orthonormalisation, in component order, of the fitted
 *   weight columns (NIPALS W, or the SIMPLS rotations R, which give W
 *   exactly for one response), SSY_a = ||t_a||^2 ||q_a||^2, over the
 *   components that are not flagged in N4M_MODEL_UNRESOLVED_COMPONENTS and
 *   have nonzero weight, score and Y-loading columns;
 *   N4M_ERR_NUMERICAL_FAILURE when no such component remains (VIP
 *   undefined).
 *   SR_j: target-projection selectivity ratio (Rajalahti et al. 2009; R
 *   plsVarSel::SR on centred X). On the model-space columns z_j (X_j
 *   centred and scaled as at fit time), w_tp = b / ||b|| with b the
 *   model-space regression vector, t = Z w_tp, p_tp = Z't / t't and
 *   SR_j = ||t p_tp,j||^2 / ||z_j - t p_tp,j||^2; with several responses the
 *   largest SR over the responses. +inf when the residual is exactly zero
 *   and the explained part is not, 0 when the column is identically zero in
 *   model space; N4M_ERR_NUMERICAL_FAILURE when every regression vector (or
 *   its projected scores) is zero. */
N4M_API n4m_status_t n4m_feature_selection_variable_select_rank(
    n4m_context_t* ctx,
    const n4m_model_t* model,
    const n4m_matrix_view_t* X,
    int32_t method,
    int32_t top_k,
    n4m_method_result_t** out_result);

/* Interval / iPLS / mwPLS scan (Phase 5b). */
N4M_API n4m_status_t n4m_feature_selection_interval_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t interval_width,
    int32_t step,
    n4m_method_result_t** out_result);

/* MC-UVE (Cai, Li and Shao 2008), the libPLS 1.95 mcuvepls algorithm:
 * n_runs PLS fits (n_components, pretreatment 0 centres, 1 autoscales) on
 * floor(rows * ratio) rows drawn by a random permutation; reliability index
 * RI = mean / sd of each regression coefficient (pretreated scale) over the
 * runs. The selection is the top_k variables of decreasing |RI|. One
 * response. */
N4M_API n4m_status_t n4m_feature_selection_stability_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t pretreatment,
    int32_t n_runs,
    double ratio,
    int32_t top_k,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* UVE (Centner et al. 1996): coefficient stability over the plan's training
 * folds of [X, noise_scale U(0, 1)] with noise_features artificial
 * variables (0: as many as X has columns; the paper uses noise_scale 1e-10);
 * a variable is kept when its |stability| exceeds the largest artificial
 * one. Monte Carlo resampling is available through the estimator role. */
N4M_API n4m_status_t n4m_feature_selection_uve_select_v2(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t noise_features,
    double noise_scale,
    uint64_t noise_seed,
    n4m_method_result_t** out_result);

/* SPA — Successive Projections Algorithm (Araujo et al. 2001) with the
 * variable elimination of Galvao et al. 2008: the algorithm of the authors'
 * spa.m. Y (one column) and X are the calibration rows; X_val/Y_val, both
 * null or both given, are the validation set, otherwise leave-one-out
 * cross-validation is used. Phase 1 builds, from every start column, the
 * chain of m_max columns given by QR with column pivoting of the
 * mean-centred calibration X (divided by the column standard deviations
 * when autoscaling != 0) with the start column rescaled to dominate; phase 2
 * keeps the chain prefix (m_min..m_max columns) of least MLR-with-intercept
 * PRESS; with elimination != 0, phase 3 ranks those columns by |b_j s_j|
 * and keeps the fewest (at least m_min) whose PRESS is below the minimum
 * times F_{0.75}(e, e), e the number of prediction errors. m_max = 0 uses
 * min(N - 1, K) with a validation set and min(N - 2, K) without.
 * Result: int64 selected_indices (ascending), phase2_indices,
 * elimination_order; chains and press (m_max x K), relevance and
 * press_scree (1 x phase-2 count); scalars press_critical, f_critical,
 * start_index, n_selected, m_min, m_max and the resolved options. */
N4M_API n4m_status_t n4m_feature_selection_spa_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_matrix_view_t* X_val,
    const n4m_matrix_view_t* Y_val,
    int32_t m_min,
    int32_t m_max,
    int32_t autoscaling,
    int32_t elimination,
    n4m_method_result_t** out_result);

/* CARS — Competitive Adaptive Reweighted Sampling (Li et al. 2009), the
 * libPLS 1.95 carspls algorithm (originalVersion 1). pretreatment 0 centres,
 * 1 autoscales; lv_rule 0 is the one-standard-deviation choice of the
 * number of components (selectLV 1), 1 the global RMSECV minimum; cv_order
 * 0 sorts the rows by y before the fold assignment, 1 permutes them, 2 keeps
 * them. Draws come from SplitMix64 seeded by `seed`. */
N4M_API n4m_status_t n4m_feature_selection_cars_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t n_folds,
    int32_t pretreatment,
    int32_t n_runs,
    int32_t lv_rule,
    int32_t cv_order,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* Random Frog (Li, Xu and Liang 2012), the libPLS 1.95 randomfrog_pls
 * algorithm with the regression-coefficient criterion; the selection is the
 * top_k variables of decreasing selection probability. pretreatment 0
 * centres, 1 autoscales. */
N4M_API n4m_status_t n4m_feature_selection_random_frog_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t pretreatment,
    int32_t n_iterations,
    int32_t initial_size,
    int32_t top_k,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IRF — Interval Random Frog (Yun et al. 2013), the authors' libPLS 1.95
 * irf.m: Random Frog over the n_features - window_size + 1 sliding windows,
 * interval scores from the |regression coefficients| of libPLS pls with
 * n_components, chains scored by the minimum 10-fold plscv RMSECV over 1..
 * n_components; the selection is the union of the leading ranked windows
 * with the lowest RMSECV (plscv on centred X). pretreatment 0 centres, 1
 * autoscales. Result: probability, rmsecv_by_iteration,
 * n_intervals_by_iteration, interval_rank, rmsecv_by_size,
 * selected_intervals, selected_indices. */
N4M_API n4m_status_t n4m_feature_selection_irf_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t pretreatment,
    int32_t n_iterations,
    int32_t window_size,
    int32_t initial_intervals,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* SCARS — stability competitive adaptive reweighted sampling (Zheng et al.
 * 2012), paper-derived on libPLS 1.95 pls/plscv (no published code): per
 * loop, n_monte_carlo PLS fits on sample_ratio of the rows give the
 * stability |mean b| / sd b, enforced selection keeps the exponentially
 * decreasing top fraction, adaptive reweighted sampling draws the next
 * subset; the subset of least RMSECV is selected. pretreatment, lv_rule and
 * cv_order as CARS. */
N4M_API n4m_status_t n4m_feature_selection_scars_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t n_folds,
    int32_t pretreatment,
    int32_t n_loops,
    int32_t n_monte_carlo,
    double sample_ratio,
    int32_t lv_rule,
    int32_t cv_order,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* GA-PLS (Leardi 2000), the authors' gapls.m algorithm: n_runs runs of a
 * hybrid genetic algorithm (population_size chromosomes, n_evaluations
 * evaluations, backward stepwise every backward_frequency evaluations) on
 * the CV variance explained by PLS with n_deletion_groups deletion groups;
 * the variables are then ranked by selection frequency and the prefix of
 * maximum CV variance is selected. autoscaling 0 raw, 1 centred, 2
 * autoscaled. */
N4M_API n4m_status_t n4m_feature_selection_ga_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t autoscaling,
    int32_t n_deletion_groups,
    int32_t population_size,
    double initial_variables_mean,
    int32_t max_variables,
    double mutation_probability,
    double crossover_probability,
    int32_t backward_frequency,
    int32_t n_runs,
    int32_t max_components,
    int32_t n_evaluations,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* PSO-PLS (§48): Binary Particle Swarm Optimization variable selection
 * (Kennedy & Eberhart 1997). Each particle is a binary mask over the
 * p features; fitness is the CV-RMSE of a PLS regression on the
 * selected subset. Position update uses sigmoid stochastic threshold
 * on the continuous velocity.
 *
 * Defaults from Clerc & Kennedy (2002) convergence analysis:
 *   w = 0.729 (inertia), c1 = c2 = 1.494, v_max = 4.0.
 *
 * Result keys:
 *   "inclusion_frequencies"     (1 × n_features)
 *   "best_rmse_by_iteration"    (1 × n_iterations)
 *   "mean_rmse_by_iteration"    (1 × n_iterations)
 *   int64 "selected_indices"
 *   scalars: n_features, n_targets, n_components, n_swarm, n_iterations,
 *            w, c1, c2, v_max, seed, best_rmse
 */
N4M_API n4m_status_t n4m_feature_selection_pso_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_swarm,
    int32_t n_iterations,
    double w,
    double c1,
    double c2,
    double v_max,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* VISSA — variable iterative space shrinkage approach (Deng et al. 2014),
 * the authors' MATLAB algorithm: weighted binary matrix sampling of
 * n_submodels sub-models scored by RMSECV (n_folds, up to n_components),
 * weights from the best ratio of them, rounds until RMSECV stops
 * improving. pretreatment 0 centres, 1 autoscales. */
N4M_API n4m_status_t n4m_feature_selection_vissa_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t n_folds,
    int32_t pretreatment,
    int32_t n_submodels,
    double ratio,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* Repeated shaving (Mehmood et al. 2012, 2020), the R plsVarSel 0.10
 * shaving algorithm for one numeric response: filter `method` 0 SR (on the
 * uncentred X), 1 VIP, 3 LW or 4 |RC| of kernel PLS (2, sMC, is refused);
 * each step removes max(1, round(prop * left)) of the smallest-filter
 * variables until no more than min_left remain (min_left < 1: that fraction
 * of the columns); comp_type 0 uses the first CV-PRESS minimum, 1 the
 * maximum min(n - 1, size, n_components) components; the CV takes
 * n_segments random segments (pls cvsegments) of one permutation drawn from
 * SplitMix64 seeded by `seed`; the set of the last minimum CV RMSEP. */
N4M_API n4m_status_t n4m_feature_selection_shaving_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t method,
    double prop,
    double min_left,
    int32_t comp_type,
    int32_t n_segments,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* BVE-PLS (Fernandez Pierna et al. 2009), the R plsVarSel bve_pls
 * algorithm: VIP backward elimination on one calibration/test split. */
N4M_API n4m_status_t n4m_feature_selection_bve_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    double ratio,
    double vip_threshold,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* T2-PLS (Mehmood 2016), the R plsVarSel 0.10 T2_pls algorithm for one
 * numeric response, on the split of one permutation of the rows (its first
 * floor(n ratio) calibrate, the others test, as plsVarSel bve_pls): kernel
 * PLS with 10-segment random CV choosing the components, Hotelling T2 of
 * the loading weights against the phase-1 limit
 * (p - 1)^2 / p Beta_{1-alpha}(a / 2, (p - a - 1) / 2) (both rounded to two
 * decimals as R round), at least the five largest T2 per alpha, a CV PLS
 * refit per subset and the subset of least test RMSE ("min. error"; the
 * smallest is "selected_indices_min_set"). Draws from SplitMix64 seeded by
 * `seed`: 2 + n_alphas permutations. */
N4M_API n4m_status_t n4m_feature_selection_t2_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    const double* alpha_thresholds,
    int64_t n_alphas,
    double ratio,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* WVC-PLS. wvc_scores: p x n_components, cumulative WVC per variable.
 * final_scores: 1 x p, the last column of wvc_scores. */
N4M_API n4m_status_t n4m_feature_selection_wvc_select(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t top_k,
    int32_t normalize,
    n4m_method_result_t** out_result);

/* Thresholded WVC-PLS, the R plsVarSel 0.10 WVC_pls(threshold) algorithm
 * (PLS-WVC2 of Lin et al. 2018, as used by Mehmood, Saebo & Liland 2020) for
 * one numeric response on autoscaled X: at every component the weights
 * whose cumulative WVC (divided by its maximum when normalize != 0) is below
 * `threshold` are zeroed and the component recomputed before deflation; the
 * selection is the variables with a nonzero weight. */
N4M_API n4m_status_t n4m_feature_selection_wvc_threshold_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t normalize,
    double threshold,
    n4m_method_result_t** out_result);

/* Equation 4 readings for EMCUVE (Han et al. 2008). */
enum {
    N4M_EMCUVE_THRESHOLD_ABS_MAX = 0, /* abs(max(signed noise reliability)) */
    N4M_EMCUVE_THRESHOLD_MAX_ABS = 1  /* max(abs(noise reliability)) */
};

/* EMCUVE fits centred, unscaled PLS with cfg's component count on n_runs
 * independent subsets of sample_size rows per member. Zero sample_size means
 * max(n_components + 1, floor(3 * rows / 4), 2). Each member adds noise_scale
 * times uniforms on [0, 1] (noise_features = 0 uses X.cols). Keep variables
 * at or above the noise cutoff and vote_threshold. For recorded subsets and
 * uniforms, use the selection.emcuve generic fit with the draws input. */
N4M_API n4m_status_t n4m_feature_selection_emcuve_select_v2(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t sample_size,
    int32_t n_runs,
    int32_t noise_features,
    double noise_scale,
    uint64_t noise_seed,
    int32_t n_ensembles,
    double vote_threshold,
    int32_t threshold_mode,
    n4m_method_result_t** out_result);

/* Randomization-test selector (Phase 5o). */
N4M_API n4m_status_t n4m_feature_selection_randomization_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_permutations,
    uint64_t randomization_seed,
    double alpha,
    n4m_method_result_t** out_result);

/* biPLS — backward interval PLS (Leardi & Norgaard 2004), the iToolbox
 * bipls.m algorithm: n_intervals equidistant intervals (the first
 * p mod n_intervals one column longer); each step eliminates the interval
 * whose removal gives the lowest RMSECV, every model scored at the first
 * local minimum of its RMSECV over 1..cfg->n_components components, with X
 * mean-centred and Y autoscaled in each calibration segment of the plan
 * (whose test sets must cover every row once). Too few columns or calibration
 * rows lower n_components. The path stops at min_intervals intervals (1 is the
 * bipls path); its subset of lowest RMSECV, full model included, is selected. */
N4M_API n4m_status_t n4m_feature_selection_bipls_select_v2(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_intervals,
    int32_t min_intervals,
    n4m_method_result_t** out_result);

/* siPLS — synergy interval PLS (Munck et al. 2001), the iToolbox sipls.m
 * algorithm on its manual intervals: disjoint intervals of interval_width
 * columns (a shorter last one when needed), every combination of
 * combination_size of them, each scored at the first local minimum of its
 * RMSECV over 1..cfg->n_components components (X mean-centred, Y autoscaled
 * per calibration segment; the plan's test sets must cover every row once);
 * the first combination of lowest RMSECV is selected. */
N4M_API n4m_status_t n4m_feature_selection_sipls_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t interval_width,
    int32_t combination_size,
    n4m_method_result_t** out_result);

/* REP-PLS (Mehmood et al. 2011), the R plsVarSel rep_pls algorithm:
 * n_repeats BVE elimination paths on random splits, selection frequency. */
N4M_API n4m_status_t n4m_feature_selection_rep_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    double ratio,
    double vip_threshold,
    int32_t n_repeats,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IPW-PLS (Forina et al. 1999), the R plsVarSel ipw_pls algorithm with
 * the regression-coefficient filter; scale != 0 standardizes X and y. */
N4M_API n4m_status_t n4m_feature_selection_ipw_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t n_iterations,
    double threshold,
    int32_t scale,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* ST-PLS — soft-threshold PLS (Saebo et al. 2008), the R plsVarSel stpls
 * model: `shrink` holds n_shrink values in [0, 1); the (components,
 * shrinkage) pair of least n_segments-fold CV PRESS selects the variables of
 * nonzero coefficient. */
N4M_API n4m_status_t n4m_feature_selection_st_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    const double* shrink,
    int64_t n_shrink,
    int32_t n_segments,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IRIV — Iteratively Retaining Informative Variables (Yun et al. 2014), the
 * libPLS 1.95 iriv(X, y, A_max, fold, method) algorithm: A is the
 * plscv-optimal number of components up to max_components; each round draws
 * a binary matrix (per variable a half permutation of its rows, drawn again
 * until every row holds two variables), compares by Mann-Whitney U test the
 * RMSECV of the models with and without each variable and removes the
 * variables whose exclusion lowers the mean RMSECV; the rounds end when none
 * is removed, then a backward elimination on plscv RMSECV follows.
 * pretreatment 0 centres, 1 autoscales (initial and backward plscv; the
 * round models are centred, as in iriv.m). A round with 4 or fewer retained
 * variables is refused (iriv.m cannot draw its binary matrix). Result:
 * selected_indices, initial_rmsecv, remaining_per_round, round_variables,
 * p_values, dmean, significant, rmsecv_origin, rmsecv_replace,
 * binary_matrix_rows, binary_matrix_attempts, backward_rmsecv,
 * backward_removed. */
N4M_API n4m_status_t n4m_feature_selection_iriv_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t max_components,
    int32_t n_folds,
    int32_t pretreatment,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IRIV before ABI 2.29 (fixed components, bounded rounds, no backward
 * elimination): refused; call n4m_feature_selection_iriv_select_v2. */
N4M_API n4m_status_t n4m_feature_selection_iriv_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t max_rounds,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IRF before ABI 2.29 (fixed components, 3-fold plan, union of the top_k
 * windows): refused; call n4m_feature_selection_irf_select_v2. */
N4M_API n4m_status_t n4m_feature_selection_irf_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t window_size,
    int32_t initial_intervals,
    int32_t top_k,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* VIP-SPA — the VIP scores (Wold et al. 2001) of the n_components
 * centred, unscaled SIMPLS fit of the calibration rows keep the columns with
 * VIP > vip_threshold (the first largest VIP alone when none passes); the
 * SPA of n4m_feature_selection_spa_select_v2 then runs on those columns with
 * the same calibration/validation rows and options; m_max is capped at the
 * SPA limit min(N - 2 or N - 1, n_candidates) because the candidate count
 * depends on the data (m_min above that limit is refused). The result adds
 * vip_scores and vip_mask (1 x p) and the scalars n_candidates,
 * n_components and vip_threshold to the SPA outputs. */
N4M_API n4m_status_t n4m_feature_selection_vip_spa_select_v2(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_matrix_view_t* X_val,
    const n4m_matrix_view_t* Y_val,
    int32_t n_components,
    double vip_threshold,
    int32_t m_min,
    int32_t m_max,
    int32_t autoscaling,
    int32_t elimination,
    n4m_method_result_t** out_result);

/* Superseded ABI <= 2.28 entry points of eleven stochastic PLS selectors.
 * Their algorithms were not those of the papers their method pages cite, so
 * since ABI 2.29 they keep their 2.28 signatures but always return
 * N4M_ERR_UNSUPPORTED, write nothing to *out_result and set a context error
 * naming the replacement, the same name with the suffix _v2 (declared above),
 * which implements the published algorithm. */
N4M_API n4m_status_t n4m_feature_selection_bve_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_steps,
    int32_t min_features,
    n4m_method_result_t** out_result);

/* biPLS before ABI 2.29 (fixed component count, interval_width blocks):
 * refused like the selectors above; call n4m_feature_selection_bipls_select_v2. */
N4M_API n4m_status_t n4m_feature_selection_bipls_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t interval_width,
    int32_t min_intervals,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_rep_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_steps,
    int32_t min_features,
    int32_t remove_count,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_ipw_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t top_k,
    double damping,
    double weight_floor,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_st_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    const double* thresholds,
    int64_t n_thresholds,
    int32_t min_selected,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_cars_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t min_features,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_random_frog_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t initial_size,
    int32_t min_size,
    int32_t max_size,
    int32_t top_k,
    uint64_t seed,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_ga_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_generations,
    int32_t population_size,
    int32_t min_features,
    int32_t max_features,
    double mutation_rate,
    uint64_t seed,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_vissa_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t n_submodels,
    double ratio_kept,
    double threshold,
    double floor_probability,
    uint64_t seed,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_scars_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_iterations,
    int32_t min_features,
    double sample_fraction,
    uint64_t seed,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_uve_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t noise_features,
    uint64_t noise_seed,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_emcuve_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t noise_features,
    uint64_t noise_seed,
    int32_t n_ensembles,
    double vote_threshold,
    n4m_method_result_t** out_result);

/* SPA and VIP-SPA before ABI 2.29 (one chain seeded by the largest PLS
 * coefficient or VIP, stopped at top_k, instead of the authors' SPA):
 * refused like the selectors above; call the _v2 names. */
N4M_API n4m_status_t n4m_feature_selection_spa_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t top_k,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_vip_spa_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    double vip_threshold,
    int32_t top_k,
    n4m_method_result_t** out_result);

/* Coefficient stability before ABI 2.29 (mean / sd over the plan's folds,
 * several responses): refused; call n4m_feature_selection_stability_select_v2. */
N4M_API n4m_status_t n4m_feature_selection_stability_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t top_k,
    n4m_method_result_t** out_result);

/* Shaving, T2-PLS and thresholded WVC before ABI 2.29 (fixed components,
 * ceiling removal counts and n_steps; pooled-CV T2 subsets; a cutoff on the
 * final WVC scores): refused like the selectors above; call the _v2 names. */
N4M_API n4m_status_t n4m_feature_selection_shaving_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t n_steps,
    int32_t min_features,
    double shave_fraction,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_t2_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    const double* alpha_thresholds,
    int64_t n_alphas,
    int32_t min_selected,
    n4m_method_result_t** out_result);

N4M_API n4m_status_t n4m_feature_selection_wvc_threshold_select(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t normalize,
    double score_threshold,
    double threshold_factor,
    int32_t min_selected,
    n4m_method_result_t** out_result);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_FEATURE_SELECTION_H */
