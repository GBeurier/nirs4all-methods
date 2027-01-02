/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Register the .Call entry points exposed by r_gateway.c and r_methods.c.
 */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

/* r_gateway.c */
SEXP r_n4m_version(void);
SEXP r_n4m_abi_version(void);
SEXP r_n4m_git_revision(void);
SEXP r_n4m_fit(SEXP X, SEXP Y, SEXP algo, SEXP n_components, SEXP store_scores,
                    SEXP center_x, SEXP scale_x, SEXP center_y, SEXP scale_y,
                    SEXP embedded_snv_savgol);
SEXP r_n4m_predict(SEXP model_ptr, SEXP X);
SEXP r_n4m_model_export(SEXP model_ptr);
SEXP r_n4m_model_import(SEXP bytes);
SEXP r_n4m_model_import_linear_predictor(SEXP coefficients, SEXP intercept,
                                          SEXP source_training_samples);
SEXP r_n4m_model_inspect(SEXP bytes);
SEXP r_n4m_model_pipeline_info(SEXP bytes);
SEXP r_n4m_model_descriptor(SEXP bytes);
SEXP r_n4m_model_get_array(SEXP model_ptr, SEXP which);
SEXP r_n4m_snv_transform(SEXP X, SEXP with_mean, SEXP with_std, SEXP ddof);
SEXP r_n4m_savgol_transform(SEXP X, SEXP window_length, SEXP polyorder,
                            SEXP deriv, SEXP delta, SEXP mode, SEXP cval);
SEXP r_n4m_local_snv_transform(SEXP X, SEXP window, SEXP pad_mode, SEXP constant_value);
SEXP r_n4m_robust_snv_transform(SEXP X, SEXP with_center, SEXP with_scale, SEXP k);
SEXP r_n4m_area_normalization_transform(SEXP X, SEXP method);
SEXP r_n4m_detrend_transform(SEXP X, SEXP polyorder);
SEXP r_n4m_msc_fit(SEXP X);
SEXP r_n4m_msc_transform(SEXP X, SEXP reference);
SEXP r_n4m_emsc_fit(SEXP X, SEXP degree);
SEXP r_n4m_emsc_transform(SEXP X, SEXP reference, SEXP degree);
SEXP r_n4m_kennard_stone_split(SEXP X, SEXP test_size, SEXP zero_based);
SEXP r_n4m_splitter_run(SEXP kind, SEXP X, SEXP Y, SEXP groups,
                        SEXP params, SEXP fold_index, SEXP zero_based);
SEXP r_n4m_augmentation_run(SEXP kind, SEXP X, SEXP params, SEXP seed);

/* r_methods.c — MethodResult fits */
SEXP r_n4m_sparse_simpls_fit(SEXP X, SEXP Y, SEXP n_components, SEXP sparsity_lambda);
SEXP r_n4m_cppls_fit(SEXP X, SEXP Y, SEXP n_components, SEXP gamma);
SEXP r_n4m_weighted_pls_fit(SEXP X, SEXP Y, SEXP n_components, SEXP sample_weights);
SEXP r_n4m_mb_pls_fit(SEXP X, SEXP Y, SEXP n_components, SEXP block_sizes, SEXP scale_y);
SEXP r_n4m_pls_glm_fit(SEXP X, SEXP Y, SEXP n_components, SEXP poisson);
SEXP r_n4m_mir_pls_fit(SEXP X, SEXP Y, SEXP n_components);

/* r_methods.c — fitted-model ranker */
SEXP r_n4m_variable_select_rank(SEXP model_ptr, SEXP X, SEXP method, SEXP top_k);

/* r_methods.c — diagnostics */
SEXP r_n4m_pls_diagnostics_compute(SEXP model_ptr, SEXP X);
SEXP r_n4m_approximate_press_compute(SEXP X, SEXP Y, SEXP max_components);
SEXP r_n4m_pls_monitoring_run(SEXP model_ptr, SEXP X_ref, SEXP X_mon, SEXP alpha);

/* r_dispatch.c — unified dispatcher (covers the method-result fits +
 * diagnostics by algo name + params list) */
SEXP r_n4m_dispatch_fit(SEXP algo, SEXP X, SEXP Y, SEXP n_components,
                         SEXP params,
                         SEXP center_x, SEXP scale_x,
                         SEXP center_y, SEXP scale_y);
SEXP r_n4m_affine_dispatch_fit(SEXP algo, SEXP X, SEXP Y, SEXP n_components,
                                SEXP params,
                                SEXP center_x, SEXP scale_x,
                                SEXP center_y, SEXP scale_y);
SEXP r_n4m_formula_dispatch_fit(SEXP algo, SEXP X, SEXP Y, SEXP n_components,
                                 SEXP params,
                                 SEXP center_x, SEXP scale_x,
                                 SEXP center_y, SEXP scale_y);
SEXP r_n4m_model_pointer_alive(SEXP ptr);
SEXP r_n4m_preprocess_fit(SEXP X, SEXP Y, SEXP kinds, SEXP params);
SEXP r_n4m_preprocess_transform(SEXP ptr, SEXP X);
SEXP r_n4m_preprocess_export(SEXP ptr);
SEXP r_n4m_preprocess_import(SEXP bytes);
SEXP r_n4m_preprocess_plan(SEXP ptr);

/* generic estimator roles (ABI 2.13) */
SEXP r_n4m_estimator_fit(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_estimator_predict(SEXP, SEXP);
SEXP r_n4m_estimator_transform(SEXP, SEXP);
SEXP r_n4m_estimator_inverse_transform(SEXP, SEXP);
SEXP r_n4m_estimator_export(SEXP, SEXP);
SEXP r_n4m_estimator_contains_training_rows(SEXP);
SEXP r_n4m_estimator_query(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_estimator_fit_result(SEXP);
SEXP r_n4m_estimator_import(SEXP);
SEXP r_n4m_estimator_alive(SEXP);
SEXP r_n4m_estimator_info(SEXP);
SEXP r_n4m_method_output_columns(SEXP, SEXP, SEXP);
SEXP r_n4m_method_info(SEXP, SEXP);
SEXP r_n4m_estimator_selected_indices(SEXP);
SEXP r_n4m_estimator_decision_function(SEXP, SEXP);
SEXP r_n4m_estimator_predict_proba(SEXP, SEXP);
SEXP r_n4m_estimator_predict_labels(SEXP, SEXP);
SEXP r_n4m_estimator_classes(SEXP);
SEXP r_n4m_estimator_apply_mask(SEXP, SEXP, SEXP);
/* role pipelines (ABI 2.14) */
SEXP r_n4m_role_pipeline_validate(SEXP, SEXP);
SEXP r_n4m_role_pipeline_fit(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_role_pipeline_import(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_role_pipeline_op(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_role_pipeline_export(SEXP, SEXP);
SEXP r_n4m_role_pipeline_info(SEXP);
SEXP r_n4m_role_pipeline_step_fit_result(SEXP, SEXP);
SEXP r_n4m_role_pipeline_input_affine(SEXP);
SEXP r_n4m_role_pipeline_fit_keep_mask(SEXP, SEXP);
SEXP r_n4m_procedure_run(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_procedure_run_typed(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_manifest_json(void);

/* native ask/tell optimization */
SEXP r_n4m_optimizer_create(SEXP, SEXP, SEXP);
SEXP r_n4m_optimizer_close(SEXP);
SEXP r_n4m_optimizer_load(SEXP);
SEXP r_n4m_optimizer_ask(SEXP, SEXP);
SEXP r_n4m_optimizer_ask_batch(SEXP, SEXP, SEXP);
SEXP r_n4m_optimizer_enqueue(SEXP, SEXP);
SEXP r_n4m_optimizer_tell(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_optimizer_intermediate(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_optimizer_best(SEXP, SEXP);
SEXP r_n4m_optimizer_save(SEXP);
SEXP r_n4m_optimizer_trials(SEXP, SEXP);

SEXP r_n4m_paired_relative_gain(SEXP baseline, SEXP candidate, SEXP present, SEXP variances);
SEXP r_n4m_rank_scores(SEXP scores, SEXP present, SEXP method, SEXP higher);
SEXP r_n4m_holm_adjust(SEXP);
SEXP r_n4m_bh_adjust(SEXP);
SEXP r_n4m_composite_filter(SEXP train, SEXP probe, SEXP options, SEXP mode);
SEXP r_n4m_normalize_loss(SEXP values, SEXP baselines);
SEXP r_n4m_tree_shap(SEXP x, SEXP tree, SEXP feature_group, SEXP n_groups);
SEXP r_n4m_model_agnostic_shap(SEXP x, SEXP background, SEXP groups, SEXP options, SEXP predict);
SEXP r_n4m_explain_linear(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_linear_shap(SEXP x, SEXP coefficients, SEXP reference, SEXP intercept, SEXP groups, SEXP n_groups);
SEXP r_n4m_pca_monitor(SEXP reference, SEXP monitored, SEXP max_components, SEXP folds, SEXP alpha);
SEXP r_n4m_preflight_repeatability(SEXP x, SEXP groups, SEXP mask);
SEXP r_n4m_preflight_noise_proxy(SEXP x, SEXP mask, SEXP window, SEXP order);
SEXP r_n4m_preflight_snv(SEXP x, SEXP groups, SEXP count);
SEXP r_n4m_preflight_neighbors(SEXP query, SEXP reference, SEXP q_groups, SEXP r_groups, SEXP k);
SEXP r_n4m_preflight_contrast(SEXP targets, SEXP neighbors, SEXP groups, SEXP categorical);
SEXP r_n4m_preflight_pairs(SEXP query, SEXP reference, SEXP q_groups, SEXP r_groups, SEXP tolerance, SEXP max_pairs);
SEXP r_n4m_preflight_factor(SEXP codes, SEXP targets, SEXP categorical, SEXP permutations, SEXP seed);
SEXP r_n4m_fanova(SEXP x, SEXP y, SEXP types, SEXP bounds, SEXP xv, SEXP yv, SEXP counts, SEXP seed);
SEXP r_n4m_mixed_effects(SEXP x, SEXP y, SEXP groups, SEXP options);
SEXP r_n4m_preflight_pca(SEXP x, SEXP components);
SEXP r_n4m_preflight_summary(SEXP values, SEXP mask);
SEXP r_n4m_variance_components(SEXP x, SEXP groups, SEXP clusters, SEXP mask, SEXP confidence, SEXP bootstrap, SEXP seed);
SEXP r_n4m_permanova(SEXP x, SEXP groups, SEXP extra, SEXP n_conditions, SEXP permutations, SEXP seed);
SEXP r_n4m_permdisp(SEXP x, SEXP groups, SEXP permutations, SEXP seed);
SEXP r_n4m_energy_distance(SEXP x, SEXP groups, SEXP n_groups, SEXP permutations, SEXP seed);
SEXP r_n4m_factor_association_exact(SEXP codes, SEXP target, SEXP categorical, SEXP maximum);
SEXP r_n4m_correlation_test(SEXP x, SEXP y, SEXP method, SEXP permutations, SEXP seed);
SEXP r_n4m_group_means(SEXP x, SEXP groups, SEXP n_groups);
SEXP r_n4m_regression_scores(SEXP actual, SEXP forecast);
SEXP r_n4m_hdbscan(SEXP data, SEXP min_size, SEXP min_samples, SEXP leaf, SEXP single);
SEXP r_n4m_cluster_jaccard_matrix(SEXP labels_a, SEXP labels_b, SEXP count_a, SEXP count_b);
SEXP r_n4m_linear_sum_assignment(SEXP cost, SEXP maximize);
SEXP r_n4m_adjusted_rand_index(SEXP, SEXP);

/* fitted spectral encoders (ABI 2.15) */
SEXP r_n4m_spectral_fit(SEXP X, SEXP parameters);
SEXP r_n4m_spectral_transform(SEXP ptr, SEXP X);
SEXP r_n4m_spectral_affine(SEXP ptr);

/* Complete raw multimodal pipeline (ABI 2.16). */
SEXP r_n4m_multimodal_create(SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_fit(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_op(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_export(SEXP);
SEXP r_n4m_multimodal_close(SEXP);
SEXP r_n4m_multimodal_classifier_create(SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_classifier_fit(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_classifier_classes(SEXP);
SEXP r_n4m_multimodal_classifier_op(SEXP, SEXP, SEXP, SEXP);
SEXP r_n4m_multimodal_classifier_export(SEXP);
SEXP r_n4m_multimodal_classifier_close(SEXP);

static const R_CallMethodDef callMethods[] = {
    {"r_n4m_multimodal_classifier_create", (DL_FUNC)&r_n4m_multimodal_classifier_create, 3},
    {"r_n4m_multimodal_classifier_fit", (DL_FUNC)&r_n4m_multimodal_classifier_fit, 4},
    {"r_n4m_multimodal_classifier_classes", (DL_FUNC)&r_n4m_multimodal_classifier_classes, 1},
    {"r_n4m_multimodal_classifier_op", (DL_FUNC)&r_n4m_multimodal_classifier_op, 4},
    {"r_n4m_multimodal_classifier_export", (DL_FUNC)&r_n4m_multimodal_classifier_export, 1},
    {"r_n4m_multimodal_classifier_close", (DL_FUNC)&r_n4m_multimodal_classifier_close, 1},
    {"r_n4m_multimodal_create", (DL_FUNC)&r_n4m_multimodal_create, 3},
    {"r_n4m_multimodal_fit", (DL_FUNC)&r_n4m_multimodal_fit, 4},
    {"r_n4m_multimodal_op", (DL_FUNC)&r_n4m_multimodal_op, 4},
    {"r_n4m_multimodal_export", (DL_FUNC)&r_n4m_multimodal_export, 1},
    {"r_n4m_multimodal_close", (DL_FUNC)&r_n4m_multimodal_close, 1},
    {"r_n4m_optimizer_create", (DL_FUNC)&r_n4m_optimizer_create, 3},
    {"r_n4m_optimizer_close", (DL_FUNC)&r_n4m_optimizer_close, 1},
    {"r_n4m_optimizer_load", (DL_FUNC)&r_n4m_optimizer_load, 1},
    {"r_n4m_optimizer_ask", (DL_FUNC)&r_n4m_optimizer_ask, 2},
    {"r_n4m_optimizer_ask_batch", (DL_FUNC)&r_n4m_optimizer_ask_batch, 3},
    {"r_n4m_optimizer_enqueue", (DL_FUNC)&r_n4m_optimizer_enqueue, 2},
    {"r_n4m_optimizer_tell", (DL_FUNC)&r_n4m_optimizer_tell, 5},
    {"r_n4m_optimizer_intermediate", (DL_FUNC)&r_n4m_optimizer_intermediate, 4},
    {"r_n4m_optimizer_best", (DL_FUNC)&r_n4m_optimizer_best, 2},
    {"r_n4m_optimizer_save", (DL_FUNC)&r_n4m_optimizer_save, 1},
    {"r_n4m_optimizer_trials", (DL_FUNC)&r_n4m_optimizer_trials, 2},
    {"r_n4m_paired_relative_gain", (DL_FUNC)&r_n4m_paired_relative_gain, 4},
    {"r_n4m_rank_scores", (DL_FUNC)&r_n4m_rank_scores, 4},
    {"r_n4m_holm_adjust", (DL_FUNC)&r_n4m_holm_adjust, 1},
    {"r_n4m_bh_adjust", (DL_FUNC)&r_n4m_bh_adjust, 1},
    {"r_n4m_composite_filter", (DL_FUNC)&r_n4m_composite_filter, 4},
    {"r_n4m_normalize_loss", (DL_FUNC)&r_n4m_normalize_loss, 2},
    {"r_n4m_tree_shap", (DL_FUNC)&r_n4m_tree_shap, 4},
    {"r_n4m_model_agnostic_shap", (DL_FUNC)&r_n4m_model_agnostic_shap, 5},
    {"r_n4m_explain_linear", (DL_FUNC)&r_n4m_explain_linear, 6},
    {"r_n4m_linear_shap", (DL_FUNC)&r_n4m_linear_shap, 6},
    {"r_n4m_pca_monitor", (DL_FUNC)&r_n4m_pca_monitor, 5},
    {"r_n4m_preflight_repeatability", (DL_FUNC)&r_n4m_preflight_repeatability, 3},
    {"r_n4m_preflight_noise_proxy", (DL_FUNC)&r_n4m_preflight_noise_proxy, 4},
    {"r_n4m_preflight_snv", (DL_FUNC)&r_n4m_preflight_snv, 3},
    {"r_n4m_preflight_neighbors", (DL_FUNC)&r_n4m_preflight_neighbors, 5},
    {"r_n4m_preflight_contrast", (DL_FUNC)&r_n4m_preflight_contrast, 4},
    {"r_n4m_preflight_pairs", (DL_FUNC)&r_n4m_preflight_pairs, 6},
    {"r_n4m_preflight_factor", (DL_FUNC)&r_n4m_preflight_factor, 5},
    {"r_n4m_fanova", (DL_FUNC)&r_n4m_fanova, 8},
    {"r_n4m_mixed_effects", (DL_FUNC)&r_n4m_mixed_effects, 4},
    {"r_n4m_preflight_pca", (DL_FUNC)&r_n4m_preflight_pca, 2},
    {"r_n4m_preflight_summary", (DL_FUNC)&r_n4m_preflight_summary, 2},
    {"r_n4m_variance_components", (DL_FUNC)&r_n4m_variance_components, 7},
    {"r_n4m_permanova", (DL_FUNC)&r_n4m_permanova, 6},
    {"r_n4m_permdisp", (DL_FUNC)&r_n4m_permdisp, 4},
    {"r_n4m_energy_distance", (DL_FUNC)&r_n4m_energy_distance, 5},
    {"r_n4m_factor_association_exact", (DL_FUNC)&r_n4m_factor_association_exact, 4},
    {"r_n4m_correlation_test", (DL_FUNC)&r_n4m_correlation_test, 5},
    {"r_n4m_group_means", (DL_FUNC)&r_n4m_group_means, 3},
    {"r_n4m_regression_scores", (DL_FUNC)&r_n4m_regression_scores, 2},
    {"r_n4m_hdbscan", (DL_FUNC)&r_n4m_hdbscan, 5},
    {"r_n4m_cluster_jaccard_matrix", (DL_FUNC)&r_n4m_cluster_jaccard_matrix, 4},
    {"r_n4m_linear_sum_assignment", (DL_FUNC)&r_n4m_linear_sum_assignment, 2},
    {"r_n4m_adjusted_rand_index", (DL_FUNC)&r_n4m_adjusted_rand_index, 2},
    {"r_n4m_spectral_fit", (DL_FUNC)&r_n4m_spectral_fit, 2},
    {"r_n4m_spectral_transform", (DL_FUNC)&r_n4m_spectral_transform, 2},
    {"r_n4m_spectral_affine", (DL_FUNC)&r_n4m_spectral_affine, 1},
    /* core */
    {"r_n4m_version",     (DL_FUNC)&r_n4m_version,     0},
    {"r_n4m_abi_version", (DL_FUNC)&r_n4m_abi_version, 0},
    {"r_n4m_git_revision", (DL_FUNC)&r_n4m_git_revision, 0},
    {"r_n4m_fit",         (DL_FUNC)&r_n4m_fit,         10},
    {"r_n4m_predict",     (DL_FUNC)&r_n4m_predict,     2},
    {"r_n4m_model_export", (DL_FUNC)&r_n4m_model_export, 1},
    {"r_n4m_model_import", (DL_FUNC)&r_n4m_model_import, 1},
    {"r_n4m_model_import_linear_predictor", (DL_FUNC)&r_n4m_model_import_linear_predictor, 3},
    {"r_n4m_model_inspect", (DL_FUNC)&r_n4m_model_inspect, 1},
    {"r_n4m_model_pipeline_info", (DL_FUNC)&r_n4m_model_pipeline_info, 1},
    {"r_n4m_model_descriptor", (DL_FUNC)&r_n4m_model_descriptor, 1},
    {"r_n4m_model_get_array", (DL_FUNC)&r_n4m_model_get_array, 2},
    {"r_n4m_snv_transform", (DL_FUNC)&r_n4m_snv_transform, 4},
    {"r_n4m_savgol_transform", (DL_FUNC)&r_n4m_savgol_transform, 7},
    {"r_n4m_local_snv_transform", (DL_FUNC)&r_n4m_local_snv_transform, 4},
    {"r_n4m_robust_snv_transform", (DL_FUNC)&r_n4m_robust_snv_transform, 4},
    {"r_n4m_area_normalization_transform", (DL_FUNC)&r_n4m_area_normalization_transform, 2},
    {"r_n4m_detrend_transform", (DL_FUNC)&r_n4m_detrend_transform, 2},
    {"r_n4m_msc_fit", (DL_FUNC)&r_n4m_msc_fit, 1},
    {"r_n4m_msc_transform", (DL_FUNC)&r_n4m_msc_transform, 2},
    {"r_n4m_emsc_fit", (DL_FUNC)&r_n4m_emsc_fit, 2},
    {"r_n4m_emsc_transform", (DL_FUNC)&r_n4m_emsc_transform, 3},
    {"r_n4m_kennard_stone_split", (DL_FUNC)&r_n4m_kennard_stone_split, 3},
    {"r_n4m_splitter_run", (DL_FUNC)&r_n4m_splitter_run, 7},
    {"r_n4m_augmentation_run", (DL_FUNC)&r_n4m_augmentation_run, 4},

    /* MethodResult fits */
    {"r_n4m_sparse_simpls_fit", (DL_FUNC)&r_n4m_sparse_simpls_fit, 4},
    {"r_n4m_cppls_fit",         (DL_FUNC)&r_n4m_cppls_fit,         4},
    {"r_n4m_weighted_pls_fit",  (DL_FUNC)&r_n4m_weighted_pls_fit,  4},
    {"r_n4m_mb_pls_fit",        (DL_FUNC)&r_n4m_mb_pls_fit,        5},
    {"r_n4m_pls_glm_fit",       (DL_FUNC)&r_n4m_pls_glm_fit,       4},
    {"r_n4m_mir_pls_fit",       (DL_FUNC)&r_n4m_mir_pls_fit,       3},

    /* selectors */
    {"r_n4m_variable_select_rank", (DL_FUNC)&r_n4m_variable_select_rank, 4},

    /* diagnostics */
    {"r_n4m_pls_diagnostics_compute",   (DL_FUNC)&r_n4m_pls_diagnostics_compute,   2},
    {"r_n4m_approximate_press_compute", (DL_FUNC)&r_n4m_approximate_press_compute, 3},
    {"r_n4m_pls_monitoring_run",        (DL_FUNC)&r_n4m_pls_monitoring_run,        4},

    /* unified dispatcher */
    {"r_n4m_dispatch_fit", (DL_FUNC)&r_n4m_dispatch_fit, 9},
    {"r_n4m_affine_dispatch_fit", (DL_FUNC)&r_n4m_affine_dispatch_fit, 9},
    {"r_n4m_formula_dispatch_fit", (DL_FUNC)&r_n4m_formula_dispatch_fit, 9},
    {"r_n4m_model_pointer_alive", (DL_FUNC)&r_n4m_model_pointer_alive, 1},
    {"r_n4m_preprocess_fit", (DL_FUNC)&r_n4m_preprocess_fit, 4},
    {"r_n4m_preprocess_transform", (DL_FUNC)&r_n4m_preprocess_transform, 2},
    {"r_n4m_preprocess_export", (DL_FUNC)&r_n4m_preprocess_export, 1},
    {"r_n4m_preprocess_import", (DL_FUNC)&r_n4m_preprocess_import, 1},
    {"r_n4m_preprocess_plan", (DL_FUNC)&r_n4m_preprocess_plan, 1},

    {"r_n4m_estimator_fit", (DL_FUNC)&r_n4m_estimator_fit, 5},
    {"r_n4m_estimator_predict", (DL_FUNC)&r_n4m_estimator_predict, 2},
    {"r_n4m_estimator_transform", (DL_FUNC)&r_n4m_estimator_transform, 2},
    {"r_n4m_estimator_inverse_transform", (DL_FUNC)&r_n4m_estimator_inverse_transform, 2},
    {"r_n4m_estimator_export", (DL_FUNC)&r_n4m_estimator_export, 2},
    {"r_n4m_estimator_contains_training_rows",
     (DL_FUNC)&r_n4m_estimator_contains_training_rows, 1},
    {"r_n4m_estimator_query", (DL_FUNC)&r_n4m_estimator_query, 4},
    {"r_n4m_estimator_fit_result", (DL_FUNC)&r_n4m_estimator_fit_result, 1},
    {"r_n4m_estimator_import", (DL_FUNC)&r_n4m_estimator_import, 1},
    {"r_n4m_estimator_alive", (DL_FUNC)&r_n4m_estimator_alive, 1},
    {"r_n4m_estimator_info", (DL_FUNC)&r_n4m_estimator_info, 1},
    {"r_n4m_method_output_columns", (DL_FUNC)&r_n4m_method_output_columns, 3},
    {"r_n4m_method_info", (DL_FUNC)&r_n4m_method_info, 2},
    {"r_n4m_estimator_selected_indices", (DL_FUNC)&r_n4m_estimator_selected_indices, 1},
    {"r_n4m_estimator_decision_function", (DL_FUNC)&r_n4m_estimator_decision_function, 2},
    {"r_n4m_estimator_predict_proba", (DL_FUNC)&r_n4m_estimator_predict_proba, 2},
    {"r_n4m_estimator_predict_labels", (DL_FUNC)&r_n4m_estimator_predict_labels, 2},
    {"r_n4m_estimator_classes", (DL_FUNC)&r_n4m_estimator_classes, 1},
    {"r_n4m_estimator_apply_mask", (DL_FUNC)&r_n4m_estimator_apply_mask, 3},
    {"r_n4m_procedure_run", (DL_FUNC)&r_n4m_procedure_run, 5},
    {"r_n4m_procedure_run_typed", (DL_FUNC)&r_n4m_procedure_run_typed, 5},
    {"r_n4m_manifest_json", (DL_FUNC)&r_n4m_manifest_json, 0},
    {"r_n4m_role_pipeline_validate", (DL_FUNC)&r_n4m_role_pipeline_validate, 2},
    {"r_n4m_role_pipeline_fit", (DL_FUNC)&r_n4m_role_pipeline_fit, 6},
    {"r_n4m_role_pipeline_import", (DL_FUNC)&r_n4m_role_pipeline_import, 4},
    {"r_n4m_role_pipeline_op", (DL_FUNC)&r_n4m_role_pipeline_op, 5},
    {"r_n4m_role_pipeline_export", (DL_FUNC)&r_n4m_role_pipeline_export, 2},
    {"r_n4m_role_pipeline_input_affine", (DL_FUNC)&r_n4m_role_pipeline_input_affine, 1},
    {"r_n4m_role_pipeline_fit_keep_mask", (DL_FUNC)&r_n4m_role_pipeline_fit_keep_mask, 2},
    {"r_n4m_role_pipeline_info", (DL_FUNC)&r_n4m_role_pipeline_info, 1},
    {"r_n4m_role_pipeline_step_fit_result", (DL_FUNC)&r_n4m_role_pipeline_step_fit_result, 2},

    {NULL, NULL, 0},
};

void R_init_n4m(DllInfo* info) {
    R_registerRoutines(info, NULL, callMethods, NULL, NULL);
    R_useDynamicSymbols(info, FALSE);
}
