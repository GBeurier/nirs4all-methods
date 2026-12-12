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

/* MCUVE / coefficient-stability selector (Phase 5c). */
N4M_API n4m_status_t n4m_feature_selection_stability_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t top_k,
    n4m_method_result_t** out_result);

/* UVE (Centner et al. 1996): coefficient stability over the plan's training
 * folds of [X, noise_scale U(0, 1)] with noise_features artificial
 * variables (0: as many as X has columns; the paper uses noise_scale 1e-10);
 * a variable is kept when its |stability| exceeds the largest artificial
 * one. cfg->rng_kind N4M_RNG_MT_R instead runs R plsVarSel mcuve_pls. */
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

/* SPA — Successive Projections Algorithm (Phase 5e). */
N4M_API n4m_status_t n4m_feature_selection_spa_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t top_k,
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

/* Shaving (Phase 5j). */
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

/* T2-PLS (Phase 5l). `alpha_thresholds` is an array of `n_alphas` α values
 * in (0, 1). The weight T2 uses the m components with a nonzero weight
 * column (scalar "n_latent_directions"; null PLS components flagged in
 * N4M_MODEL_UNRESOLVED_COMPONENTS are excluded), with the limit
 * (p - 1)^2 / p Beta_{1-α}(m / 2, (p - m - 1) / 2): both equal those of the
 * model truncated to its resolved components; with m = 0 every T2 and limit
 * is 0. The beta quantile inverts the small tail in logarithms, so α close
 * to 0 or to 1 keeps its relative accuracy. */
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

/* WVC-PLS (Phase 5m). */
N4M_API n4m_status_t n4m_feature_selection_wvc_select(
    n4m_context_t* ctx,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    int32_t n_components,
    int32_t top_k,
    int32_t normalize,
    n4m_method_result_t** out_result);

/* WVC-threshold (Phase 5r). */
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

/* EMCUVE (Han et al. 2008): n_ensembles UVE members, each with its own
 * artificial variables (noise_scale U(0, 1), as UVE). */
N4M_API n4m_status_t n4m_feature_selection_emcuve_select_v2(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t noise_features,
    double noise_scale,
    uint64_t noise_seed,
    int32_t n_ensembles,
    double vote_threshold,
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

/* biPLS — backward iPLS (Phase 5p). */
N4M_API n4m_status_t n4m_feature_selection_bipls_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t interval_width,
    int32_t min_intervals,
    n4m_method_result_t** out_result);

/* siPLS — synergistic interval PLS (Phase 5q). */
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

/* IRIV — Iteratively Retains Informative Variables (Phase 51). Yun 2014.
 * Iterative backward variable selection driven by a Mann-Whitney U test
 * on permuted-replacement CV-RMSE values.
 *   cfg.n_components — capped per round to surviving feature count.
 *   max_rounds       — hard cap on IRIV iterations (the algorithm stops
 *                      earlier if no variables are flagged uninformative).
 *   seed             — splitmix64 seed driving the binary-mask generator.
 * The result contains:
 *   "remaining_per_round" (1 x (n_rounds+1)) — features alive after each round
 *   "removed_per_round"   (1 x n_rounds)
 *   int64 "selected_indices"
 *   scalars: n_features, n_targets, n_components, n_rounds,
 *            binary_matrix_rows, seed
 */
N4M_API n4m_status_t n4m_feature_selection_iriv_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    const n4m_validation_plan_t* plan,
    int32_t max_rounds,
    uint64_t seed,
    n4m_method_result_t** out_result);

/* IRF — Interval Random Frog (Phase 52). Yun 2013. Random Frog applied to
 * fixed-width sliding spectral intervals (window of `window_size` features
 * each). Final selection is the union of features under the top-K
 * inclusion-frequency intervals.
 *   window_size       — interval width (1 <= w <= n_features)
 *   initial_intervals — Q in the libPLS paper (initial subset size)
 *   top_k             — number of best intervals to union into the
 *                       returned feature set
 *   seed              — splitmix64 seed
 * Result contains:
 *   "probability"        (1 x n_intervals)
 *   "rmse_by_iteration"  (1 x n_iterations)
 *   "subset_sizes"       (1 x n_iterations)
 *   int64 "top_k_intervals"
 *   int64 "selected_indices"  (union of top-K intervals)
 *   scalars: n_features, n_targets, n_components, n_iterations, window_size,
 *            initial_intervals, n_intervals, top_k, seed, best_rmse
 */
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

/* VIP_SPA — VIP-then-SPA hybrid variable selection (Phase 53).
 * Composition of Favilla 2013 VIP scoring (mask features by VIP > threshold)
 * and Araujo 2001 Successive Projections Algorithm (greedy collinearity-
 * minimising pick over the surviving subset). Matches auswahl.VIP_SPA's
 * LSX-UniWue algorithm; the SPA start is taken as argmax(VIP) within the
 * surviving subset (deterministic) rather than auswahl's seed enumeration,
 * and successive projections are computed on raw masked X to match
 * auswahl._spa._fit_spa (which L2-normalizes only the current direction).
 *   cfg.n_components — components used to fit PLS for VIP scoring
 *   vip_threshold    — drop any feature with VIP <= threshold (auswahl default 0.3)
 *   top_k            — upper bound on selected features; truncated to the
 *                      surviving-candidate count when that is smaller.
 * Result contains:
 *   "vip_scores"        (1 x n_features)
 *   "vip_mask"          (1 x n_features) as 0/1 doubles
 *   "selection_scores"  (1 x n_selected)
 *   int64 "selected_indices" (length n_selected)
 *   scalars: n_features, n_targets, n_components, top_k (requested),
 *            n_selected (actual count), n_candidates, vip_threshold
 */
N4M_API n4m_status_t n4m_feature_selection_vip_spa_select(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    double vip_threshold,
    int32_t top_k,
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

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_FEATURE_SELECTION_H */
