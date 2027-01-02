//! Runtime loader for the official `libn4m` C ABI.
//!
//! This module exists for packaged consumers: they must select an exact native
//! library explicitly instead of inheriting a development linker search path.
//! The safe API in the parent module remains the single Rust surface.

use super::*;
use libloading::Library;
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

const RUNTIME_UNAVAILABLE: i32 = 12;
static UNCONFIGURED_STATUS: &[u8] = b"libn4m dynamic runtime is not configured\0";

macro_rules! n4m_symbols {
    ($macro:ident) => {
        $macro! {
            n4m_outlier_detection_composite_create(out: *mut *mut CompositeRaw, mode: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_composite_destroy(handle: *mut CompositeRaw) -> () => ();
            n4m_outlier_detection_composite_add_leverage(handle: *mut CompositeRaw, child: *mut LeverageRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_composite_add_quality(handle: *mut CompositeRaw, child: *mut QualityRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_composite_apply(handle: *const CompositeRaw, x: MatrixView, mask: *mut u8, stats: *mut FilterStats) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_high_leverage_create(out: *mut *mut LeverageRaw, method: i32, multiplier: f64, use_absolute: i32, absolute: f64, n_components: i32, center: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_high_leverage_destroy(handle: *mut LeverageRaw) -> () => ();
            n4m_outlier_detection_high_leverage_fit(handle: *mut LeverageRaw, x: MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_spectral_quality_create(out: *mut *mut QualityRaw, nan_ratio: f64, zero_ratio: f64, variance: f64, use_max: i32, max_value: f64, use_min: i32, min_value: f64, check_inf: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_outlier_detection_spectral_quality_destroy(handle: *mut QualityRaw) -> () => ();
            n4m_component_normalize_loss_v1(values: *const f64, baselines: *const f64, n: i64, output: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_tree_path_dependent_v1(ctx: *mut ContextRaw, x: *const MatrixView, trees: i64, offsets: *const i64, feature: *const i64, threshold: *const f64, left: *const i64, right: *const i64, defaults: *const u8, cover: *const f64, value: *const f64, outputs: i64, decision: i32, base: *const f64, scale: f64, groups: *const i64, n_groups: i64, attributions: *mut f64, n_attributions: i64, expected: *mut f64, n_expected: i64, predictions: *mut f64, n_predictions: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_options_init_v1(options: *mut ExplainOptionsRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_create_v1(ctx: *mut ContextRaw, x: *const MatrixView, background: *const MatrixView, groups: *const i64, n_groups: i64, options: *const ExplainOptionsRaw, out: *mut *mut ExplainSessionRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_destroy(session: *mut ExplainSessionRaw) -> () => ();
            n4m_explain_default_group_width_v1(ctx: *mut ContextRaw, method: i32, features: i64, width: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_aggregate_profile_v1(ctx: *mut ContextRaw, values: *const f64, features: i64, feature_group: *const i64, groups: i64, rule: i32, out: *mut f64, out_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_importance_v1(ctx: *mut ContextRaw, model: *const EstimatorRaw, input: *const MatrixView, kind: i32, output: i64, out: *mut f64, out_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_groups_by_source_v1(ctx: *mut ContextRaw, features: i64, width: i64, source_starts: *const i64, sources: i64, feature_group: *mut i64, feature_group_size: i64, groups: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_background_rows_v1(ctx: *mut ContextRaw, rows: *const i64, n_rows: i64, count: i64, seed: u64, out: *mut i64, out_size: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_affine_probes_v1(ctx: *mut ContextRaw, x: *const MatrixView, background: *const MatrixView, first: i64, count: i64, rows: *mut f64, rows_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_affine_form_v1(ctx: *mut ContextRaw, x: *const MatrixView, background: *const MatrixView, probe_predictions: *const MatrixView, x_predictions: *const MatrixView, background_predictions: *const MatrixView, tolerance: f64, coefficients: *mut f64, coefficients_size: i64, intercept: *mut f64, intercept_size: i64, reference: *mut f64, reference_size: i64, follows: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_info_v1(session: *const ExplainSessionRaw, rows: *mut i64, features: *mut i64, groups: *mut i64, outputs: *mut i64, evaluations: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_next_batch_v1(ctx: *mut ContextRaw, session: *mut ExplainSessionRaw, buffer: *mut f64, capacity: i64, rows: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_submit_v1(ctx: *mut ContextRaw, session: *mut ExplainSessionRaw, predictions: *const f64, rows: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_session_result_v1(ctx: *mut ContextRaw, session: *const ExplainSessionRaw, attributions: *mut f64, n_attributions: i64, expected: *mut f64, n_expected: i64, predictions: *mut f64, n_predictions: i64, std_error: *mut f64, n_std_error: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_explain_linear_v1(ctx: *mut ContextRaw, model: *const EstimatorRaw, input: *const MatrixView, background: *const MatrixView, groups: *const i64, n_groups: i64, attributions: *mut f64, attributions_size: i64, expected: *mut f64, expected_size: i64, predictions: *mut f64, predictions_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_explain_linear_v1(ctx: *mut ContextRaw, model: *const RolePipelineRaw, input: *const MatrixView, background: *const MatrixView, groups: *const i64, n_groups: i64, attributions: *mut f64, attributions_size: i64, expected: *mut f64, expected_size: i64, predictions: *mut f64, predictions_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_explain_linear_v1(ctx: *mut ContextRaw, input: *const MatrixView, coefficients: *const MatrixView, intercept: *const f64, reference: *const f64, groups: *const i64, n_groups: i64, attributions: *mut f64, attributions_size: i64, expected: *mut f64, expected_size: i64, predictions: *mut f64, predictions_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_variance_components_reml(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, mask: *const u8, estimates: *mut f64, status: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_variance_components_intervals(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, clusters: *const i64, mask: *const u8, confidence: f64, draws: i32, seed: u64, intervals: *mut f64, valid: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_permanova(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, strata: *const i64, permutations: i32, seed: u64, summary: *mut f64, counts: *mut i64, exponent: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_permanova_freedman_lane(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, conditions: *const i64, n_conditions: i32, permutations: i32, seed: u64, summary: *mut f64, counts: *mut i64, exponent: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_permdisp(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, permutations: i32, seed: u64, distances: *mut f64, means: *mut f64, summary: *mut f64, counts: *mut i64, exponent: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_pca_monitor(ctx: *mut ContextRaw, reference: *const MatrixView, monitored: *const MatrixView, max_components: i32, n_folds: i32, alpha: f64, eigenvalues: *mut f64, reference_t2: *mut f64, reference_q: *mut f64, monitored_t2: *mut f64, monitored_q: *mut f64, effective_components: *mut i32, counts: *mut i64, summary: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_energy_distance(ctx: *mut ContextRaw, input: *const MatrixView, groups: *const i64, n_groups: i32, permutations: i32, seed: u64, energy: *mut f64, energy_bounds: *mut f64, mean_distances: *mut f64, summary: *mut f64, counts: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_factor_association_exact(ctx: *mut ContextRaw, factor_codes: *const i64, targets: *const f64, n: i64, categorical: i32, max_arrangements: i64, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_correlation_test(ctx: *mut ContextRaw, x: *const f64, y: *const f64, n: i64, method: i32, draws: i32, seed: u64, values: *mut f64, counts: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_group_means(ctx: *mut ContextRaw, x: *const MatrixView, groups: *const i64, n_groups: i64, means: *mut f64, counts: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_regression_scores(ctx: *mut ContextRaw, actual: *const f64, forecast: *const f64, n: i64, scores: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_cluster_hdbscan(ctx: *mut ContextRaw, input: *const MatrixView, min_cluster_size: i64, min_samples: i64, selection_method: i32, allow_single_cluster: i32, labels: *mut i64, membership: *mut f64, outlier_scores: *mut f64, n_clusters: *mut i64, persistence: *mut f64, n_tree_nodes: *mut i64, tree_parent: *mut i64, tree_size: *mut i64, tree_label: *mut i64, tree_lambda_birth: *mut f64, tree_lambda_death: *mut f64, tree_stability: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_cluster_jaccard_matrix(ctx: *mut ContextRaw, a: *const i64, b: *const i64, n: i64, n_a: i64, n_b: i64, scores: *mut f64, intersections: *mut i64, sizes_a: *mut i64, sizes_b: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_linear_sum_assignment(ctx: *mut ContextRaw, cost: *const MatrixView, maximize: i32, rows: *mut i64, cols: *mut i64, assigned: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_fanova_options_init_v1(options: *mut component_analysis::FanovaOptions) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_fanova_backend_available_v1() -> i32 => 0;
            n4m_fanova_fit_v1(x: *const MatrixView, y: *const MatrixView, bounds: *const MatrixView, types: *const u32, validation_x: *const MatrixView, validation_y: *const MatrixView, options: *const component_analysis::FanovaOptions, main_effects: *mut f64, main_size: i64, pair_effects: *mut f64, pair_size: i64, summary: *mut component_analysis::FanovaDiagnostics) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_mixed_effects_options_init_v1(options: *mut component_analysis::MixedEffectsOptions) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_mixed_effects_backend_available_v1() -> i32 => 0;
            n4m_mixed_effects_fit_v1(x: *const MatrixView, y: *const MatrixView, groups: *const MatrixView, options: *const component_analysis::MixedEffectsOptions, beta: *mut f64, beta_size: i64, covariance: *mut f64, covariance_size: i64, se: *mut f64, se_size: i64, variances: *mut f64, variances_size: i64, summary: *mut component_analysis::MixedEffectsDiagnostics) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_pca_compute_resolved(ctx: *mut ContextRaw, x: *const MatrixView, k: i32, scores: *const MatrixView, loadings: *const MatrixView, eigenvalues: *mut f64, moments: *mut f64, resolution: *mut f64, unresolved: *mut u8) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_summary_compute(ctx: *mut ContextRaw, values: *const f64, mask: *const u8, n: i64, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_repeatability_compute(ctx: *mut ContextRaw, x: *const MatrixView, groups: *const i64, mask: *const u8, pooled_sd: *mut f64, icc: *mut f64, counts: *mut i64, band_status: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_noise_proxy_compute(ctx: *mut ContextRaw, x: *const MatrixView, mask: *const u8, window: i32, order: i32, noise: *mut f64, counts: *mut i64, summary: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_snv_compute(ctx: *mut ContextRaw, x: *const MatrixView, groups: *const i64, count: i64, matrix: *const MatrixView, bounds: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_nearest_neighbors(ctx: *mut ContextRaw, q: *const MatrixView, r: *const MatrixView, q_groups: *const i64, r_groups: *const i64, k: i32, indices: *mut i64, distances: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_local_contrast(ctx: *mut ContextRaw, targets: *const f64, neighbors: *const i64, groups: *const i64, n: i64, k: i32, categorical: i32, summary: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_pairs_within_tolerance(ctx: *mut ContextRaw, q: *const MatrixView, r: *const MatrixView, q_groups: *const i64, r_groups: *const i64, tolerance: f64, max_pairs: i64, pairs: *mut i64, distances: *mut f64, q_flags: *mut u8, r_flags: *mut u8, counts: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_factor_association(ctx: *mut ContextRaw, codes: *const i64, targets: *const f64, n: i64, categorical: i32, permutations: i32, seed: u64, summary: *mut f64, counts: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_adjusted_rand_index(ctx: *mut ContextRaw, labels_a: *const i64, labels_b: *const i64, n: i64, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_preflight_holm_adjust(ctx: *mut ContextRaw, p_values: *const f64, n: i64, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_stats_bh_adjust(ctx: *mut ContextRaw, p_values: *const f64, n: i64, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_decomposition_spectral_create(kind: i32, width: i32, rank: i32, overlap: f64, standardize: i32, snv: i32, iterations: i32, tolerance: f64, out: *mut *mut SpectralEncoderRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_decomposition_spectral_destroy(handle: *mut SpectralEncoderRaw) -> () => ();
            n4m_decomposition_spectral_fit(handle: *mut SpectralEncoderRaw, x: MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_decomposition_spectral_output_cols(handle: *const SpectralEncoderRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_decomposition_spectral_transform(handle: *const SpectralEncoderRaw, x: MatrixView, out: MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_decomposition_spectral_export_affine(handle: *const SpectralEncoderRaw, operator: MatrixView, offset: MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_ranking_options_init_v1(options: *mut ranking::RankingOptions) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_ranking_compute_v1(scores: *const MatrixView, present: *const u8, options: *const ranking::RankingOptions, candidates: *mut f64, candidates_size: i64, summary: *mut f64, summary_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_ranking_relative_gain_v1(baseline: *const f64, candidate: *const f64, present: *const u8, variances: *const f64, n: i64, output: *mut f64, output_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_options_init_v1(options: *mut transfer::TransferChoiceOptions) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_create_v1(ctx: *mut ContextRaw, source: *const MatrixView, target: *const MatrixView, steps: *const i64, offsets: *const i64, n_candidates: i64, options: *const transfer::TransferChoiceOptions, out: *mut *mut TransferChoiceRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_destroy(choice: *mut TransferChoiceRaw) -> () => ();
            n4m_transfer_choice_next_v1(ctx: *mut ContextRaw, choice: *mut TransferChoiceRaw, steps: *mut *const i64, n_steps: *mut i64, round: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_submit_v1(ctx: *mut ContextRaw, choice: *mut TransferChoiceRaw, source: *const MatrixView, target: *const MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_leave_out_v1(ctx: *mut ContextRaw, choice: *mut TransferChoiceRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_result_v1(ctx: *mut ContextRaw, choice: *const TransferChoiceRaw, out: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_transfer_choice_default_candidates_v1(ctx: *mut ContextRaw, out: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_get_abi_version_major() -> u32 => 0;
            n4m_get_abi_version_minor() -> u32 => 0;
            n4m_get_abi_version_patch() -> u32 => 0;
            n4m_get_version_string() -> *const c_char => std::ptr::null();
            n4m_get_build_info() -> *const c_char => std::ptr::null();
            n4m_get_git_revision() -> *const c_char => std::ptr::null();
            n4m_check_abi_compatibility(major: u32, minor: u32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_status_to_string(status: i32) -> *const c_char => UNCONFIGURED_STATUS.as_ptr().cast();
            n4m_context_create(out: *mut *mut ContextRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_context_destroy(ctx: *mut ContextRaw) -> () => ();
            n4m_context_last_error(ctx: *const ContextRaw) -> *const c_char => std::ptr::null();
            n4m_config_create(out: *mut *mut ConfigRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_destroy(cfg: *mut ConfigRaw) -> () => ();
            n4m_config_set_n_components(cfg: *mut ConfigRaw, n: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_center_x(cfg: *mut ConfigRaw, enabled: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_scale_x(cfg: *mut ConfigRaw, enabled: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_center_y(cfg: *mut ConfigRaw, enabled: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_scale_y(cfg: *mut ConfigRaw, enabled: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_store_scores(cfg: *mut ConfigRaw, enabled: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_pipeline_create(out: *mut *mut PipelineRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_pipeline_destroy(pipeline: *mut PipelineRaw) -> () => ();
            n4m_pipeline_add_operator(pipeline: *mut PipelineRaw, kind: i32, params: *const f64, n_params: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_config_set_pipeline(cfg: *mut ConfigRaw, pipeline: *const PipelineRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_fit(ctx: *mut ContextRaw, cfg: *const ConfigRaw, x: *const MatrixView, y: *const MatrixView, out: *mut *mut ModelRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_import_linear_predictor(ctx: *mut ContextRaw, spec: *const LinearPredictorSpecRaw, out: *mut *mut ModelRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_destroy(model: *mut ModelRaw) -> () => ();
            n4m_model_predict(ctx: *mut ContextRaw, model: *const ModelRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_predict_alloc(ctx: *mut ContextRaw, model: *const ModelRaw, x: *const MatrixView, out: *mut *mut ArrayRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_get_n_components(model: *const ModelRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_get_array(ctx: *mut ContextRaw, model: *const ModelRaw, which: i32, out: *mut *mut ArrayRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_get_n_features(model: *const ModelRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_get_n_targets(model: *const ModelRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_export_size(model: *const ModelRaw, out: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_export_to_buffer(model: *const ModelRaw, buffer: *mut c_void, len: usize, written: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_model_import_from_buffer(ctx: *mut ContextRaw, buffer: *const c_void, len: usize, out: *mut *mut ModelRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_validation_plan_create(out: *mut *mut ValidationPlanRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_validation_plan_destroy(plan: *mut ValidationPlanRaw) -> () => ();
            n4m_validation_plan_set_n_samples(plan: *mut ValidationPlanRaw, n_samples: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_validation_plan_add_fold(plan: *mut ValidationPlanRaw, train_indices: *const i64, n_train: i64, test_indices: *const i64, n_test: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_validation_plan_get_n_samples(plan: *const ValidationPlanRaw, out_n_samples: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_validation_plan_get_n_folds(plan: *const ValidationPlanRaw, out_n_folds: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_serialization_inspect(buffer: *const c_void, len: usize, out_version: *mut u32, out_major: *mut u32, out_minor: *mut u32, out_patch: *mut u32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_serialization_inspect_model_v1(buffer: *const c_void, len: usize, out_info: *mut SerializedModelInfoV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_serialization_inspect_pipeline_v1(buffer: *const c_void, len: usize, out_info: *mut SerializedPipelineInfoV1Raw, out_info_size: usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_create(out: *mut *mut SearchSpaceRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_destroy(space: *mut SearchSpaceRaw) -> () => ();
            n4m_search_space_add_int(space: *mut SearchSpaceRaw, name: *const c_char, low: i64, high: i64, step: i64, log: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_add_float(space: *mut SearchSpaceRaw, name: *const c_char, low: f64, high: f64, step: f64, log: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_add_categorical(space: *mut SearchSpaceRaw, name: *const c_char, kind: i32, values: *const c_void, n: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_add_ordinal(space: *mut SearchSpaceRaw, name: *const c_char, values: *const f64, n: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_add_sorted_tuple(space: *mut SearchSpaceRaw, name: *const c_char, length: i32, low: f64, high: f64, integer: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_add_constraint(space: *mut SearchSpaceRaw, kind: i32, params: *const *const c_char, labels: *const *const c_char, n: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_search_space_num_params(space: *const SearchSpaceRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_options_init(opts: *mut OptimizerOptionsRaw) -> () => ();
            n4m_optimizer_create(ctx: *mut ContextRaw, space: *const SearchSpaceRaw, opts: *const OptimizerOptionsRaw, out: *mut *mut OptimizerRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_destroy(opt: *mut OptimizerRaw) -> () => ();
            n4m_optimizer_enqueue(opt: *mut OptimizerRaw, names: *const *const c_char, values: *const f64, n: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_ask(opt: *mut OptimizerRaw, out: *mut *mut TrialRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_ask_batch(opt: *mut OptimizerRaw, n: i32, out: *mut *mut TrialRaw, count: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_tell(opt: *mut OptimizerRaw, id: i64, score: f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_tell_result(opt: *mut OptimizerRaw, id: i64, status: i32, score: f64, error: *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_tell_intermediate(opt: *mut OptimizerRaw, id: i64, step: i32, score: f64, prune: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_best(opt: *const OptimizerRaw, trial: *mut *mut TrialRaw, score: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_get_trials(opt: *const OptimizerRaw, since: i64, out: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_save(opt: *const OptimizerRaw, out: *mut *mut ArrayRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_optimizer_load(ctx: *mut ContextRaw, bytes: *const u8, len: u64, out: *mut *mut OptimizerRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_id(trial: *const TrialRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_int(trial: *const TrialRaw, name: *const c_char, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_float(trial: *const TrialRaw, name: *const c_char, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_category(trial: *const TrialRaw, name: *const c_char, index: *mut i32, label: *mut *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_is_active(trial: *const TrialRaw, name: *const c_char, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_rung(trial: *const TrialRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_status(trial: *const TrialRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_trial_get_duration(trial: *const TrialRaw, out: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_array_view(array: *const ArrayRaw, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_array_free(array: *mut ArrayRaw) -> () => ();
            n4m_method_result_destroy(result: *mut MethodResultRaw) -> () => ();
            n4m_method_result_get_double_matrix(result: *const MethodResultRaw, name: *const c_char, data: *mut *const f64, rows: *mut i64, cols: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_int_vector(result: *const MethodResultRaw, name: *const c_char, data: *mut *const i32, size: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_int64_vector(result: *const MethodResultRaw, name: *const c_char, data: *mut *const i64, size: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_string_vector_entry(result: *const MethodResultRaw, name: *const c_char, index: i64, data: *mut *const c_char, bytes: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_string_vector_size(result: *const MethodResultRaw, name: *const c_char, size: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_scalar(result: *const MethodResultRaw, name: *const c_char, value: *mut f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimators_ridge_fit(ctx: *mut ContextRaw, cfg: *const ConfigRaw, x: *const MatrixView, y: *const MatrixView, lambdas: *const f64, n_lambdas: i64, out_result: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_finetune_estimator(ctx: *mut ContextRaw, estimator: i32, x: *const MatrixView, y: *const MatrixView, plan: *const ValidationPlanRaw, space: *const SearchSpaceRaw, opts: *const OptimizerOptionsRaw, n_trials: i32, out_result: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_n_folds(result: *const MethodResultRaw, out_n_folds: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_get_fold(result: *const MethodResultRaw, fold: i32, out_train: *mut *const i64, out_n_train: *mut i64, out_test: *mut *const i64, out_n_test: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_entry_count(result: *const MethodResultRaw, out_count: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_result_entry(result: *const MethodResultRaw, index: i32, out_name: *mut *const c_char, out_kind: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_count(out_count: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_manifest_json(out: *mut c_char, capacity: usize, out_size: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_find(method_id: *const c_char, out_index: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_info_v1(index: i32, out: *mut MethodInfoV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_param_info_v1(index: i32, param: i32, out: *mut ParamInfoV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_input_condition_count(index: i32, out_count: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_input_condition_v1(index: i32, condition: i32, out: *mut InputConditionV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_param_default_int(index: i32, param: i32, out: *mut i64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_param_default_double(index: i32, param: i32, out: *mut f64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_create(ctx: *mut ContextRaw, method_index: i32, out: *mut *mut ParamsRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_destroy(params: *mut ParamsRaw) -> () => ();
            n4m_params_set_int(params: *mut ParamsRaw, name: *const c_char, value: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_double(params: *mut ParamsRaw, name: *const c_char, value: f64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_bool(params: *mut ParamsRaw, name: *const c_char, value: i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_string(params: *mut ParamsRaw, name: *const c_char, value: *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_method_param_default_string(index: i32, param: i32, out: *mut *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_get_string(params: *const ParamsRaw, name: *const c_char, out: *mut *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_query(ctx: *mut ContextRaw, est: *const EstimatorRaw, op: *const c_char, inputs: *const FitInputsV1Raw, out: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_enum(params: *mut ParamsRaw, name: *const c_char, choice: *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_int_array(params: *mut ParamsRaw, name: *const c_char, values: *const i64, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_set_double_array(params: *mut ParamsRaw, name: *const c_char, values: *const f64, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_validate(ctx: *mut ContextRaw, params: *const ParamsRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_output_columns(ctx: *mut ContextRaw, params: *const ParamsRaw, n_columns: i64, out_form: *mut i32, out_columns: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_get_int(params: *const ParamsRaw, name: *const c_char, out: *mut i64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_params_get_double(params: *const ParamsRaw, name: *const c_char, out: *mut f64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_create(ctx: *mut ContextRaw, method_id: *const c_char, params: *const ParamsRaw, out: *mut *mut EstimatorRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_destroy(est: *mut EstimatorRaw) -> () => ();
            n4m_estimator_fit(ctx: *mut ContextRaw, est: *mut EstimatorRaw, inputs: *const FitInputsV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_fit_result(est: *const EstimatorRaw, out: *mut *const MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_is_fitted(est: *const EstimatorRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_contains_training_rows(est: *const EstimatorRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_info(est: *const EstimatorRaw, out_method_index: *mut i32, out_capabilities: *mut u64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_get_params(ctx: *mut ContextRaw, est: *const EstimatorRaw, out_copy: *mut *mut ParamsRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_n_features_in(est: *const EstimatorRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_transform_cols(est: *const EstimatorRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_n_outputs(est: *const EstimatorRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_transform(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_inverse_transform(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_predict(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_decision_function(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_predict_proba(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_predict_labels(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, out: *mut i64, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_classes(est: *const EstimatorRaw, out: *mut i64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_selected_indices(est: *const EstimatorRaw, out: *mut i64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_apply_mask(ctx: *mut ContextRaw, est: *const EstimatorRaw, x: *const MatrixView, y: *const MatrixView, mask: *mut u8, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_procedure_run(ctx: *mut ContextRaw, method_index: i32, params: *const ParamsRaw, inputs: *const FitInputsV1Raw, out: *mut *mut MethodResultRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_context_set_max_state_bytes(ctx: *mut ContextRaw, max_bytes: u64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_export_size(ctx: *mut ContextRaw, est: *const EstimatorRaw, flags: u32, out_size: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_export_to_buffer(ctx: *mut ContextRaw, est: *const EstimatorRaw, flags: u32, buffer: *mut c_void, buffer_size: usize, out_written: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_estimator_import_from_buffer(ctx: *mut ContextRaw, buffer: *const c_void, buffer_size: usize, out: *mut *mut EstimatorRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_create(ctx: *mut ContextRaw, n_steps: i32, method_ids: *const *const c_char, params: *const *const ParamsRaw, out: *mut *mut RolePipelineRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_destroy(pipeline: *mut RolePipelineRaw) -> () => ();
            n4m_role_pipeline_set_feature_names(ctx: *mut ContextRaw, pipeline: *mut RolePipelineRaw, names: *const *const c_char, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_fit(ctx: *mut ContextRaw, pipeline: *mut RolePipelineRaw, inputs: *const FitInputsV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_import_states(ctx: *mut ContextRaw, pipeline: *mut RolePipelineRaw, n_states: i32, states: *const *const c_void, state_sizes: *const usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_is_fitted(pipeline: *const RolePipelineRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_n_steps(pipeline: *const RolePipelineRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_n_states(pipeline: *const RolePipelineRaw, out: *mut i32) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_step_info_v1(pipeline: *const RolePipelineRaw, step: i32, out: *mut RolePipelineStepInfoV1Raw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_n_features_in(pipeline: *const RolePipelineRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_n_feature_names(pipeline: *const RolePipelineRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_feature_name(pipeline: *const RolePipelineRaw, index: i64, out_borrowed: *mut *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_check_features(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, n_columns: i64, names: *const *const c_char) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_transform_cols(pipeline: *const RolePipelineRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_input_affine_coefficients_v1(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, coefficients: *mut f64, coefficients_size: i64, intercept: *mut f64, intercept_size: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_n_outputs(pipeline: *const RolePipelineRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_fit_keep_mask(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, mask: *mut u8, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_transform(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_transform_with_inputs(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, inputs: *const FitInputsV1Raw, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_predict(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_decision_function(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_predict_proba(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, x: *const MatrixView, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_predict_labels(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, x: *const MatrixView, out: *mut i64, n: i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_classes(pipeline: *const RolePipelineRaw, out: *mut i64, capacity: i64, out_count: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_export_state_size(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, state: i32, flags: u32, out_size: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_role_pipeline_export_state_to_buffer(ctx: *mut ContextRaw, pipeline: *const RolePipelineRaw, state: i32, flags: u32, buffer: *mut c_void, buffer_size: usize, out_written: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_create(ctx: *mut ContextRaw, recipe: *const multimodal::RecipeRaw, out: *mut *mut multimodal::PipelineRaw) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_destroy(pipeline: *mut multimodal::PipelineRaw) -> () => ();
            n4m_multimodal_pipeline_fit(ctx: *mut ContextRaw, pipeline: *mut multimodal::PipelineRaw, n_sources: i32, sources: *const multimodal::SourceViewRaw, y: *const MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_predict(ctx: *mut ContextRaw, pipeline: *const multimodal::PipelineRaw, n_sources: i32, sources: *const multimodal::SourceViewRaw, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_transform_cols(pipeline: *const multimodal::PipelineRaw, out: *mut i64) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_transform(ctx: *mut ContextRaw, pipeline: *const multimodal::PipelineRaw, n_sources: i32, sources: *const multimodal::SourceViewRaw, out: *mut MatrixView) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_export_size(ctx: *mut ContextRaw, pipeline: *const multimodal::PipelineRaw, out: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_export_to_buffer(ctx: *mut ContextRaw, pipeline: *const multimodal::PipelineRaw, buffer: *mut c_void, size: usize, written: *mut usize) -> i32 => RUNTIME_UNAVAILABLE;
            n4m_multimodal_pipeline_import_from_buffer(ctx: *mut ContextRaw, expected_recipe: *const multimodal::RecipeRaw, buffer: *const c_void, size: usize, out: *mut *mut multimodal::PipelineRaw) -> i32 => RUNTIME_UNAVAILABLE;
        }
    };
}

macro_rules! define_api {
    ($( $name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty => $fallback:expr; )*) => {
        struct NativeApi {
            path: PathBuf,
            _library: Library,
            $( $name: unsafe extern "C" fn($($arg_ty),*) -> $ret, )*
        }

        impl NativeApi {
            unsafe fn load(path: PathBuf) -> Result<Self, Error> {
                let library = unsafe { Library::new(&path) }
                    .map_err(|error| runtime_error(format!("could not open libn4m at {}: {error}", path.display())))?;
                let check_abi = unsafe {
                    library.get::<unsafe extern "C" fn(u32, u32) -> i32>(
                        b"n4m_check_abi_compatibility\0",
                    )
                }.map_err(|error| {
                    runtime_error(format!("libn4m has no ABI compatibility check: {error}"))
                })?;
                let status = unsafe { check_abi(ABI_MAJOR, ABI_MINOR) };
                if status != OK {
                    let mut failure = runtime_error(format!(
                        "libn4m at {} rejected required ABI {ABI_MAJOR}.{ABI_MINOR}",
                        path.display(),
                    ));
                    failure.status = status;
                    failure.kind = kind(status);
                    return Err(failure);
                }
                Ok(Self {
                    path,
                    $( $name: *unsafe {
                        library.get::<unsafe extern "C" fn($($arg_ty),*) -> $ret>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )
                    }.map_err(|error| runtime_error(format!("libn4m is missing {}: {error}", stringify!($name))))?, )*
                    _library: library,
                })
            }
        }
    };
}
n4m_symbols!(define_api);

static NATIVE_API: OnceLock<NativeApi> = OnceLock::new();

fn runtime_error(message: impl Into<String>) -> Error {
    Error {
        kind: ErrorKind::AbiMismatch,
        status: RUNTIME_UNAVAILABLE,
        message: message.into(),
    }
}

fn canonical_library(path: impl AsRef<Path>) -> Result<PathBuf, Error> {
    let path = fs::canonicalize(path.as_ref())
        .map_err(|error| runtime_error(format!("libn4m path cannot be resolved: {error}")))?;
    if !path.is_file() {
        return Err(runtime_error(format!(
            "libn4m path must name a regular file, got {}",
            path.display()
        )));
    }
    Ok(path)
}

/// Select the exact `libn4m` shared-library file for this process.
///
/// This operation is intentionally one-shot: changing numerical/optimizer
/// implementations under live handles would invalidate the safe wrapper's
/// ownership guarantees.  A second call with the same canonical file is a
/// no-op; a different file is refused.
pub fn configure_library(path: impl AsRef<Path>) -> Result<(), Error> {
    let path = canonical_library(path)?;
    if let Some(api) = NATIVE_API.get() {
        return if api.path == path {
            Ok(())
        } else {
            Err(runtime_error(format!(
                "libn4m runtime is already configured from {}",
                api.path.display()
            )))
        };
    }
    let api = unsafe { NativeApi::load(path.clone()) }?;
    match NATIVE_API.set(api) {
        Ok(()) => Ok(()),
        Err(_) => {
            let configured = NATIVE_API.get().expect("OnceLock was initialized");
            if configured.path == path {
                Ok(())
            } else {
                Err(runtime_error(format!(
                    "libn4m runtime was configured concurrently from {}",
                    configured.path.display()
                )))
            }
        }
    }
}

/// Canonical file of the configured runtime, if any.
pub(super) fn configured_library() -> Option<PathBuf> {
    NATIVE_API.get().map(|api| api.path.clone())
}

pub(super) fn ensure_runtime() -> Result<(), Error> {
    if NATIVE_API.get().is_some() {
        return Ok(());
    }
    let path = env::var_os("N4M_LIBRARY_PATH").ok_or_else(|| {
        runtime_error(
            "libn4m dynamic runtime is not configured; call n4m::configure_library(path) or set N4M_LIBRARY_PATH",
        )
    })?;
    configure_library(PathBuf::from(path))
}

macro_rules! define_wrappers {
    ($( $name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty => $fallback:expr; )*) => {
        $(
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn $name($($arg: $arg_ty),*) -> $ret {
                let Some(api) = NATIVE_API.get() else {
                    return $fallback;
                };
                unsafe { (api.$name)($($arg),*) }
            }
        )*
    };
}
n4m_symbols!(define_wrappers);
