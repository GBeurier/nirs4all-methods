# Methods catalogue

Every native method in the library, grouped by the `n4m.<role>` namespace (ABI 2.0). Each row links to the method's documentation page and shows its fully-qualified name `n4m.<role>.<sub>...<leaf>`. Parameters, bibliographic sources, mathematical principles, binding signatures, and benchmark rows are on the linked pages. The [current method-science reference index](scientific-references.md) collects every rendered citation and source provenance.

_Total catalogued native methods_: **288**. Additional Python reference
surfaces are documented where relevant.

Python facade guides: [AOM calibration contracts](aom_calibration.md), [moment-based fitting and diagnostics](moments.md), [moment sweeps](sweep_run.md), [moment stacks](moment_stack.md), and the [direct Ridge facade](ridge.md).

```{toctree}
:hidden:
:maxdepth: 1

aom_calibration
aom_chain_ridge_pls
aom_chain_sweep_run
aom_operator_pls_stack
aom_pls
aom_pls_superblock
aom_pop_aom_chain_fixed_fit
aom_pop_aom_chain_scores
aom_pop_aom_chain_screen_refit
aom_pop_aom_pls_da
aom_pop_aom_ridge_classifier
aom_pop_calibration
aom_pop_linear_ridge_grid
aom_pop_linear_ridge_stack
aom_pop_linear_stack_compress
aom_pop_ridge_active_superblock
aom_pop_ridge_global
aom_pop_ridge_mkl_superblock
aom_pop_ridge_superblock
aom_preprocess
aom_ridge_active_superblock
aom_ridge_blender
aom_ridge_global
aom_ridge_mkl_superblock
aom_ridge_pls_superblock
aom_ridge_superblock
aom_robust_hpo
aom_staged_chain_campaign
aom_sweep_run
approximate_press
asha
aug_band_mask
aug_band_perturb
aug_batch_effect
aug_channel_dropout
aug_dead_band
aug_detector_rolloff
aug_edge_artifacts
aug_edge_curve
aug_emsc_distort
aug_gauss_jitter
aug_gaussian_noise
aug_hetero_noise
aug_instrument_broaden
aug_linear_drift
aug_local_clip
aug_local_mixup
aug_local_warp
aug_magnitude_warp
aug_mixup
aug_moisture
aug_multiplicative_noise
aug_particle_size
aug_path_length
aug_poly_drift
aug_random_x_op
aug_rotate_translate
aug_scatter_sim
aug_spike_noise
aug_spline_curve_simplify
aug_spline_smooth
aug_spline_x_perturb
aug_spline_x_simplify
aug_spline_y_perturb
aug_stray_light
aug_temperature
aug_truncated_peak
aug_unsharp_mask
aug_wavelength_shift
aug_wavelength_stretch
augmentation_noise_detector_noise
bagging_pls
bipls_select
boosting_pls
bve_select
cars_select
cmaes
continuum_regression
coverage
cppls
di_pls
diagnostics_adjusted_rand_index
diagnostics_bh_adjust
diagnostics_classification_metrics
diagnostics_cluster_jaccard_matrix
diagnostics_correlation_test
diagnostics_energy_distance
diagnostics_explain_linear_shap
diagnostics_explain_model_agnostic
diagnostics_explain_tree_shap
diagnostics_factor_association_exact
diagnostics_group_means
diagnostics_hdbscan
diagnostics_holm_adjust
diagnostics_linear_sum_assignment
diagnostics_local_density
diagnostics_paired_bootstrap
diagnostics_pca_monitor
diagnostics_pca_reference_qc
diagnostics_permanova
diagnostics_permdisp
diagnostics_pls_diagnostics
diagnostics_preflight_factor_association
diagnostics_preflight_noise_proxy
diagnostics_preflight_pca
diagnostics_preflight_qualification
diagnostics_preflight_repeatability
diagnostics_preflight_snv
diagnostics_regression_metrics
diagnostics_regression_scores
diagnostics_spectral_events_qc
diagnostics_spectral_noise_proxy
diagnostics_spectral_population_events_qc
diagnostics_spectral_reference_qc
diagnostics_variance_components
ds
ecr
emcuve_select
filter_composite
filter_correlation
filter_leverage
filter_quality
filter_variance
filter_x_outlier
filter_y_outlier
fused_sparse_pls
ga_search
ga_select
gp_ei
gpr_pls
group_sparse_pls
hyperband
interval_generator
interval_select
intrinsic_diagnostics
ipw_select
irf_select
iriv_select
kernel_pls_rbf
lhs
lw_pls
mb_pls
mb_pls_standardized_simpls
median_pruner
mir_pls
missing_aware_nipals
model_selection_fanova
model_selection_mixed_effects
model_selection_normalize_loss
model_selection_ranking
model_selection_relative_gain
models_classification_opls_da
models_classification_pls_da
models_ensembles_componentwise_boosting
models_ensembles_moment_stack
models_local_local_ridge
models_neural_multibranch_regressor
models_pls_dynamic_pls
models_pls_kernel_rosipal_trejo
models_pls_kopls
models_pls_pls_canonical
models_pls_pls_regression
models_pls_pls_svd
models_regularized_ridge
models_specialized_exponential_pls
models_specialized_koopman_pls
moment_stack
moments
n_pls
o2pls
on_pls
one_se_rule
opls
optimization
pcr
pds
pls
pls_cox
pls_diagnostic_dmodx
pls_diagnostic_q
pls_diagnostic_t2
pls_glm
pls_lda
pls_logistic
pls_monitoring
pls_qda
pop_pls
pp_airpls
pp_area
pp_arpls
pp_asls
pp_baseline
pp_beads
pp_correlation_weighted_snv
pp_cow_align
pp_crop
pp_derivate
pp_detrend
pp_direct_standardization
pp_dtw_align
pp_emsc
pp_epo
pp_fck_static
pp_first_derivative
pp_flex_pca
pp_flex_svd
pp_frac_to_pct
pp_from_absorbance
pp_gaussian
pp_haar
pp_iasls
pp_icoshift_align
pp_imodpoly
pp_kbins_disc
pp_kubelka_munk
pp_local_centering
pp_localized_msc
pp_log
pp_lsnv
pp_modpoly
pp_msc
pp_normalize
pp_norris_williams
pp_osc
pp_pct_to_frac
pp_piecewise_direct_standardization
pp_piecewise_msc
pp_piecewise_snv
pp_range_disc
pp_resample
pp_resampler
pp_rnv
pp_robust_direct_standardization
pp_rolling_ball
pp_saps
pp_savgol
pp_second_derivative
pp_simple_scale
pp_slope_bias
pp_snip
pp_snv
pp_to_absorbance
pp_vsn
pp_wavelet
pp_wavelet_denoise
pp_wavelet_features
pp_wavelet_pca
pp_wavelet_svd
pp_weighted_snv
pp_xcorr_align
preprocessing_feature_selection_spectral_encoding
preprocessing_resampling_axis_unit_conversion
preprocessing_scaling_block_rms
preprocessing_scaling_row_l2_normalize
preprocessing_scaling_standard_scale
preprocessing_signal_conversion_component_mixture
preprocessing_signal_conversion_from_kubelka_munk
preprocessing_signal_conversion_reflectance_from_references
preprocessing_signal_conversion_splice_correction
preprocessing_signal_conversion_to_atr
pso_search
pso_select
racing
random
random_frog_select
random_subspace_pls
randomization_select
recursive_pls
rep_select
ridge
ridge_pls
robust_pls
rosa
scars_select
scientific-references
selection_enpls_fs
selection_swpa_pls
shaving_select
sipls_select
so_pls
sobol
spa_select
sparse_pls_da
sparse_simpls
spectral_encoding
split_binned_strat_group_kfold
split_kbins_stratified
split_kennard_stone
split_kmeans
split_split_splitter
split_spxy
split_spxy_fold
split_spxy_g_fold
split_systematic_circular
st_select
stability_select
sweep_run
t2_select
ternary
tpe
utilities_concentration_sampler
utilities_finite_column_quantiles
utilities_hotelling_t2
utilities_moments
utilities_q_residuals
utilities_ragged_summary
utilities_signal_type_detector
utilities_sweep
utilities_target_sampler
utilities_transfer_choice
utilities_transfer_metrics
uve_select
variable_select_coef
variable_select_sr
variable_select_vip
vip_spa_select
vissa_select
weighted_pls
wvc_select
wvc_threshold_select
```

## transform — fit/transform feature transforms

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`cow_align`](pp_cow_align.md) | `n4m.transform.alignment.cow_align` | `n4m.transform.alignment` | C |
| [`dtw_align`](pp_dtw_align.md) | `n4m.transform.alignment.dtw_align` | `n4m.transform.alignment` | C, ref |
| [`icoshift_align`](pp_icoshift_align.md) | `n4m.transform.alignment.icoshift_align` | `n4m.transform.alignment` | C, ref |
| [`xcorr_align`](pp_xcorr_align.md) | `n4m.transform.alignment.xcorr_align` | `n4m.transform.alignment` | C |
| [`airpls`](pp_airpls.md) | `n4m.transform.baseline.airpls` | `n4m.transform.baseline` | C |
| [`arpls`](pp_arpls.md) | `n4m.transform.baseline.arpls` | `n4m.transform.baseline` | C |
| [`asls`](pp_asls.md) | `n4m.transform.baseline.asls` | `n4m.transform.baseline` | C |
| [`beads`](pp_beads.md) | `n4m.transform.baseline.beads` | `n4m.transform.baseline` | C, ref |
| [`detrend`](pp_detrend.md) | `n4m.transform.baseline.detrend` | `n4m.transform.baseline` | C |
| [`iasls`](pp_iasls.md) | `n4m.transform.baseline.iasls` | `n4m.transform.baseline` | C |
| [`imodpoly`](pp_imodpoly.md) | `n4m.transform.baseline.imodpoly` | `n4m.transform.baseline` | C, ref |
| [`modpoly`](pp_modpoly.md) | `n4m.transform.baseline.modpoly` | `n4m.transform.baseline` | C, ref |
| [`rolling_ball`](pp_rolling_ball.md) | `n4m.transform.baseline.rolling_ball` | `n4m.transform.baseline` | C, ref |
| [`saps`](pp_saps.md) | `n4m.transform.baseline.saps` | `n4m.transform.baseline` | C |
| [`snip`](pp_snip.md) | `n4m.transform.baseline.snip` | `n4m.transform.baseline` | C |
| [`osc`](pp_osc.md) | `n4m.transform.orthogonalization.osc` | `n4m.transform.orthogonalization` | C, ref |
| [`axis_unit_conversion`](preprocessing_resampling_axis_unit_conversion.md) | `n4m.transform.resampling.axis_unit_conversion` | `n4m.transform.resampling` | Py, ref |
| [`crop`](pp_crop.md) | `n4m.transform.resampling.crop` | `n4m.transform.resampling` | C, ref |
| [`kbins_discretizer`](pp_kbins_disc.md) | `n4m.transform.resampling.kbins_discretizer` | `n4m.transform.resampling` | C |
| [`range_discretizer`](pp_range_disc.md) | `n4m.transform.resampling.range_discretizer` | `n4m.transform.resampling` | C, ref |
| [`resample_transformer`](pp_resample.md) | `n4m.transform.resampling.resample_transformer` | `n4m.transform.resampling` | C |
| [`resampler`](pp_resampler.md) | `n4m.transform.resampling.resampler` | `n4m.transform.resampling` | C, ref |
| [`baseline_center`](pp_baseline.md) | `n4m.transform.scaling.baseline_center` | `n4m.transform.scaling` | C |
| [`block_rms`](preprocessing_scaling_block_rms.md) | `n4m.transform.scaling.block_rms` | `n4m.transform.scaling` | Py |
| [`log_transform`](pp_log.md) | `n4m.transform.scaling.log_transform` | `n4m.transform.scaling` | C |
| [`normalize`](pp_normalize.md) | `n4m.transform.scaling.normalize` | `n4m.transform.scaling` | C, ref |
| [`row_l2_normalize`](preprocessing_scaling_row_l2_normalize.md) | `n4m.transform.scaling.row_l2_normalize` | `n4m.transform.scaling` | Py |
| [`simple_scale`](pp_simple_scale.md) | `n4m.transform.scaling.simple_scale` | `n4m.transform.scaling` | C |
| [`standard_scale`](preprocessing_scaling_standard_scale.md) | `n4m.transform.scaling.standard_scale` | `n4m.transform.scaling` | Py |
| [`area_normalization`](pp_area.md) | `n4m.transform.scatter.area_normalization` | `n4m.transform.scatter` | C, ref |
| [`correlation_weighted_snv`](pp_correlation_weighted_snv.md) | `n4m.transform.scatter.correlation_weighted_snv` | `n4m.transform.scatter` | C |
| [`emsc`](pp_emsc.md) | `n4m.transform.scatter.emsc` | `n4m.transform.scatter` | C |
| [`local_centering`](pp_local_centering.md) | `n4m.transform.scatter.local_centering` | `n4m.transform.scatter` | C |
| [`local_snv`](pp_lsnv.md) | `n4m.transform.scatter.local_snv` | `n4m.transform.scatter` | C, ref |
| [`localized_msc`](pp_localized_msc.md) | `n4m.transform.scatter.localized_msc` | `n4m.transform.scatter` | C, ref |
| [`msc`](pp_msc.md) | `n4m.transform.scatter.msc` | `n4m.transform.scatter` | C |
| [`piecewise_msc`](pp_piecewise_msc.md) | `n4m.transform.scatter.piecewise_msc` | `n4m.transform.scatter` | C, ref |
| [`piecewise_snv`](pp_piecewise_snv.md) | `n4m.transform.scatter.piecewise_snv` | `n4m.transform.scatter` | C, ref |
| [`robust_snv`](pp_rnv.md) | `n4m.transform.scatter.robust_snv` | `n4m.transform.scatter` | C, ref |
| [`snv`](pp_snv.md) | `n4m.transform.scatter.snv` | `n4m.transform.scatter` | C, ref |
| [`vsn`](pp_vsn.md) | `n4m.transform.scatter.vsn` | `n4m.transform.scatter` | C, ref |
| [`weighted_snv`](pp_weighted_snv.md) | `n4m.transform.scatter.weighted_snv` | `n4m.transform.scatter` | C, ref |
| [`component_mixture`](preprocessing_signal_conversion_component_mixture.md) | `n4m.transform.signal_conversion.component_mixture` | `n4m.transform.signal_conversion` | Py, ref |
| [`fraction_to_percent`](pp_frac_to_pct.md) | `n4m.transform.signal_conversion.fraction_to_percent` | `n4m.transform.signal_conversion` | C |
| [`from_absorbance`](pp_from_absorbance.md) | `n4m.transform.signal_conversion.from_absorbance` | `n4m.transform.signal_conversion` | C, ref |
| [`from_kubelka_munk`](preprocessing_signal_conversion_from_kubelka_munk.md) | `n4m.transform.signal_conversion.from_kubelka_munk` | `n4m.transform.signal_conversion` | Py, ref |
| [`kubelka_munk`](pp_kubelka_munk.md) | `n4m.transform.signal_conversion.kubelka_munk` | `n4m.transform.signal_conversion` | C, ref |
| [`percent_to_fraction`](pp_pct_to_frac.md) | `n4m.transform.signal_conversion.percent_to_fraction` | `n4m.transform.signal_conversion` | C |
| [`reflectance_from_references`](preprocessing_signal_conversion_reflectance_from_references.md) | `n4m.transform.signal_conversion.reflectance_from_references` | `n4m.transform.signal_conversion` | Py, ref |
| [`signal_type_detector`](utilities_signal_type_detector.md) | `n4m.transform.signal_conversion.signal_type_detector` | `n4m.transform.signal_conversion` | C |
| [`splice_correction`](preprocessing_signal_conversion_splice_correction.md) | `n4m.transform.signal_conversion.splice_correction` | `n4m.transform.signal_conversion` | Py |
| [`to_absorbance`](pp_to_absorbance.md) | `n4m.transform.signal_conversion.to_absorbance` | `n4m.transform.signal_conversion` | C, ref |
| [`to_atr`](preprocessing_signal_conversion_to_atr.md) | `n4m.transform.signal_conversion.to_atr` | `n4m.transform.signal_conversion` | Py, ref |
| [`derivative`](pp_derivate.md) | `n4m.transform.smoothing.derivative` | `n4m.transform.smoothing` | C, ref |
| [`first_derivative`](pp_first_derivative.md) | `n4m.transform.smoothing.first_derivative` | `n4m.transform.smoothing` | C, ref |
| [`gaussian`](pp_gaussian.md) | `n4m.transform.smoothing.gaussian` | `n4m.transform.smoothing` | C |
| [`norris_williams`](pp_norris_williams.md) | `n4m.transform.smoothing.norris_williams` | `n4m.transform.smoothing` | C, ref |
| [`savitzky_golay`](pp_savgol.md) | `n4m.transform.smoothing.savitzky_golay` | `n4m.transform.smoothing` | C |
| [`second_derivative`](pp_second_derivative.md) | `n4m.transform.smoothing.second_derivative` | `n4m.transform.smoothing` | C, ref |
| [`fck_static`](pp_fck_static.md) | `n4m.transform.specialized.fck_static` | `n4m.transform.specialized` | C, ref |
| [`pls_svd`](models_pls_pls_svd.md) | `n4m.transform.specialized.pls_svd` | `n4m.transform.specialized` | C, ref |
| [`haar`](pp_haar.md) | `n4m.transform.wavelet.haar` | `n4m.transform.wavelet` | C |
| [`wavelet`](pp_wavelet.md) | `n4m.transform.wavelet.wavelet` | `n4m.transform.wavelet` | C |
| [`wavelet_denoise`](pp_wavelet_denoise.md) | `n4m.transform.wavelet.wavelet_denoise` | `n4m.transform.wavelet` | C, ref |
| [`wavelet_features`](pp_wavelet_features.md) | `n4m.transform.wavelet.wavelet_features` | `n4m.transform.wavelet` | C |
| [`wavelet_pca`](pp_wavelet_pca.md) | `n4m.transform.wavelet.wavelet_pca` | `n4m.transform.wavelet` | C |
| [`wavelet_svd`](pp_wavelet_svd.md) | `n4m.transform.wavelet.wavelet_svd` | `n4m.transform.wavelet` | C |

## augmentation — apply-only training-time perturbations

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`linear_drift`](aug_linear_drift.md) | `n4m.augmentation.drift.linear_drift` | `n4m.augmentation.drift` | C, ref |
| [`path_length`](aug_path_length.md) | `n4m.augmentation.drift.path_length` | `n4m.augmentation.drift` | C |
| [`poly_drift`](aug_poly_drift.md) | `n4m.augmentation.drift.poly_drift` | `n4m.augmentation.drift` | C, ref |
| [`detector_rolloff`](aug_detector_rolloff.md) | `n4m.augmentation.instrument.detector_rolloff` | `n4m.augmentation.instrument` | C |
| [`edge_artifacts`](aug_edge_artifacts.md) | `n4m.augmentation.instrument.edge_artifacts` | `n4m.augmentation.instrument` | C |
| [`edge_curvature`](aug_edge_curve.md) | `n4m.augmentation.instrument.edge_curvature` | `n4m.augmentation.instrument` | C |
| [`moisture`](aug_moisture.md) | `n4m.augmentation.instrument.moisture` | `n4m.augmentation.instrument` | C |
| [`stray_light`](aug_stray_light.md) | `n4m.augmentation.instrument.stray_light` | `n4m.augmentation.instrument` | C |
| [`temperature`](aug_temperature.md) | `n4m.augmentation.instrument.temperature` | `n4m.augmentation.instrument` | C |
| [`truncated_peak`](aug_truncated_peak.md) | `n4m.augmentation.instrument.truncated_peak` | `n4m.augmentation.instrument` | C |
| [`local_mixup`](aug_local_mixup.md) | `n4m.augmentation.mixup.local_mixup` | `n4m.augmentation.mixup` | C |
| [`mixup`](aug_mixup.md) | `n4m.augmentation.mixup.mixup` | `n4m.augmentation.mixup` | C, ref |
| [`random_x_op`](aug_random_x_op.md) | `n4m.augmentation.mixup.random_x_op` | `n4m.augmentation.mixup` | C, ref |
| [`rotate_translate`](aug_rotate_translate.md) | `n4m.augmentation.mixup.rotate_translate` | `n4m.augmentation.mixup` | C |
| [`detector_noise`](augmentation_noise_detector_noise.md) | `n4m.augmentation.noise.detector_noise` | `n4m.augmentation.noise` | Py, ref |
| [`gaussian_noise`](aug_gaussian_noise.md) | `n4m.augmentation.noise.gaussian_noise` | `n4m.augmentation.noise` | C |
| [`hetero_noise`](aug_hetero_noise.md) | `n4m.augmentation.noise.hetero_noise` | `n4m.augmentation.noise` | C |
| [`multiplicative_noise`](aug_multiplicative_noise.md) | `n4m.augmentation.noise.multiplicative_noise` | `n4m.augmentation.noise` | C |
| [`spike_noise`](aug_spike_noise.md) | `n4m.augmentation.noise.spike_noise` | `n4m.augmentation.noise` | C |
| [`batch_effect`](aug_batch_effect.md) | `n4m.augmentation.scattering.batch_effect` | `n4m.augmentation.scattering` | C |
| [`dead_band`](aug_dead_band.md) | `n4m.augmentation.scattering.dead_band` | `n4m.augmentation.scattering` | C |
| [`emsc_distort`](aug_emsc_distort.md) | `n4m.augmentation.scattering.emsc_distort` | `n4m.augmentation.scattering` | C |
| [`instrument_broaden`](aug_instrument_broaden.md) | `n4m.augmentation.scattering.instrument_broaden` | `n4m.augmentation.scattering` | C, ref |
| [`particle_size`](aug_particle_size.md) | `n4m.augmentation.scattering.particle_size` | `n4m.augmentation.scattering` | C |
| [`scatter_sim_msc`](aug_scatter_sim.md) | `n4m.augmentation.scattering.scatter_sim_msc` | `n4m.augmentation.scattering` | C, ref |
| [`band_mask`](aug_band_mask.md) | `n4m.augmentation.spectral.band_mask` | `n4m.augmentation.spectral` | C |
| [`band_perturb`](aug_band_perturb.md) | `n4m.augmentation.spectral.band_perturb` | `n4m.augmentation.spectral` | C |
| [`channel_dropout`](aug_channel_dropout.md) | `n4m.augmentation.spectral.channel_dropout` | `n4m.augmentation.spectral` | C, ref |
| [`gauss_jitter`](aug_gauss_jitter.md) | `n4m.augmentation.spectral.gauss_jitter` | `n4m.augmentation.spectral` | C, ref |
| [`local_clip`](aug_local_clip.md) | `n4m.augmentation.spectral.local_clip` | `n4m.augmentation.spectral` | C |
| [`magnitude_warp`](aug_magnitude_warp.md) | `n4m.augmentation.spectral.magnitude_warp` | `n4m.augmentation.spectral` | C |
| [`unsharp_mask`](aug_unsharp_mask.md) | `n4m.augmentation.spectral.unsharp_mask` | `n4m.augmentation.spectral` | C, ref |
| [`spline_curve_simplification`](aug_spline_curve_simplify.md) | `n4m.augmentation.splines.spline_curve_simplification` | `n4m.augmentation.splines` | C |
| [`spline_smoothing`](aug_spline_smooth.md) | `n4m.augmentation.splines.spline_smoothing` | `n4m.augmentation.splines` | C |
| [`spline_x_perturbations`](aug_spline_x_perturb.md) | `n4m.augmentation.splines.spline_x_perturbations` | `n4m.augmentation.splines` | C |
| [`spline_x_simplification`](aug_spline_x_simplify.md) | `n4m.augmentation.splines.spline_x_simplification` | `n4m.augmentation.splines` | C |
| [`spline_y_perturbations`](aug_spline_y_perturb.md) | `n4m.augmentation.splines.spline_y_perturbations` | `n4m.augmentation.splines` | C |
| [`local_warp`](aug_local_warp.md) | `n4m.augmentation.wavelength.local_warp` | `n4m.augmentation.wavelength` | C |
| [`wavelength_shift`](aug_wavelength_shift.md) | `n4m.augmentation.wavelength.wavelength_shift` | `n4m.augmentation.wavelength` | C |
| [`wavelength_stretch`](aug_wavelength_stretch.md) | `n4m.augmentation.wavelength.wavelength_stretch` | `n4m.augmentation.wavelength` | C |

## estimators — supervised predictors (fit/predict)

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`opls_da`](models_classification_opls_da.md) | `n4m.estimators.classification.opls_da` | `n4m.estimators.classification` | Py, ref |
| [`pls_da`](models_classification_pls_da.md) | `n4m.estimators.classification.pls_da` | `n4m.estimators.classification` | Py, ref |
| [`pls_lda`](pls_lda.md) | `n4m.estimators.classification.pls_lda` | `n4m.estimators.classification` | C, ref |
| [`pls_logistic`](pls_logistic.md) | `n4m.estimators.classification.pls_logistic` | `n4m.estimators.classification` | C |
| [`pls_qda`](pls_qda.md) | `n4m.estimators.classification.pls_qda` | `n4m.estimators.classification` | C, ref |
| [`sparse_pls_da`](sparse_pls_da.md) | `n4m.estimators.classification.sparse_pls_da` | `n4m.estimators.classification` | C, ref |
| [`mb_pls`](mb_pls.md) | `n4m.estimators.multiblock.mb_pls` | `n4m.estimators.multiblock` | C, Py, ref |
| [`mb_pls_standardized_simpls`](mb_pls_standardized_simpls.md) | `n4m.estimators.multiblock.mb_pls_standardized_simpls` | `n4m.estimators.multiblock` | Py, ref |
| [`mir_pls`](mir_pls.md) | `n4m.estimators.multiblock.mir_pls` | `n4m.estimators.multiblock` | C |
| [`o2pls`](o2pls.md) | `n4m.estimators.multiblock.o2pls` | `n4m.estimators.multiblock` | C, ref |
| [`on_pls`](on_pls.md) | `n4m.estimators.multiblock.on_pls` | `n4m.estimators.multiblock` | C, ref |
| [`rosa`](rosa.md) | `n4m.estimators.multiblock.rosa` | `n4m.estimators.multiblock` | C, ref |
| [`so_pls`](so_pls.md) | `n4m.estimators.multiblock.so_pls` | `n4m.estimators.multiblock` | C, ref |
| [`multibranch_regressor`](models_neural_multibranch_regressor.md) | `n4m.estimators.neural.multibranch_regressor` | `n4m.estimators.neural` | Py |
| [`pls_glm`](pls_glm.md) | `n4m.estimators.regression.glm.pls_glm` | `n4m.estimators.regression.glm` | C |
| [`gpr_pls`](gpr_pls.md) | `n4m.estimators.regression.kernel.gpr_pls` | `n4m.estimators.regression.kernel` | C |
| [`kernel_pls`](kernel_pls_rbf.md) | `n4m.estimators.regression.kernel.kernel_pls` | `n4m.estimators.regression.kernel` | C, ref |
| [`kernel_pls_rosipal_trejo`](models_pls_kernel_rosipal_trejo.md) | `n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo` | `n4m.estimators.regression.kernel` | ref |
| [`continuum_regression`](continuum_regression.md) | `n4m.estimators.regression.latent.continuum_regression` | `n4m.estimators.regression.latent` | C, Py, ref |
| [`cppls`](cppls.md) | `n4m.estimators.regression.latent.cppls` | `n4m.estimators.regression.latent` | C, Py |
| [`dynamic_pls`](models_pls_dynamic_pls.md) | `n4m.estimators.regression.latent.dynamic_pls` | `n4m.estimators.regression.latent` | Py, ref |
| [`ecr`](ecr.md) | `n4m.estimators.regression.latent.ecr` | `n4m.estimators.regression.latent` | C, Py, ref |
| [`koopman_pls`](models_specialized_koopman_pls.md) | `n4m.estimators.regression.latent.koopman_pls` | `n4m.estimators.regression.latent` | Py, ref |
| [`kopls`](models_pls_kopls.md) | `n4m.estimators.regression.latent.kopls` | `n4m.estimators.regression.latent` | Py, ref |
| [`missing_aware_nipals`](missing_aware_nipals.md) | `n4m.estimators.regression.latent.missing_aware_nipals` | `n4m.estimators.regression.latent` | C, ref |
| [`opls`](opls.md) | `n4m.estimators.regression.latent.opls` | `n4m.estimators.regression.latent` | C, ref |
| [`pcr`](pcr.md) | `n4m.estimators.regression.latent.pcr` | `n4m.estimators.regression.latent` | C, Py, ref |
| [`pls`](pls.md) | `n4m.estimators.regression.latent.pls` | `n4m.estimators.regression.latent` | C, Py, ref |
| [`pls_canonical`](models_pls_pls_canonical.md) | `n4m.estimators.regression.latent.pls_canonical` | `n4m.estimators.regression.latent` | C, ref |
| [`pls_regression`](models_pls_pls_regression.md) | `n4m.estimators.regression.latent.pls_regression` | `n4m.estimators.regression.latent` | C, ref |
| [`local_ridge`](models_local_local_ridge.md) | `n4m.estimators.regression.local.local_ridge` | `n4m.estimators.regression.local` | Py, ref |
| [`lw_pls`](lw_pls.md) | `n4m.estimators.regression.local.lw_pls` | `n4m.estimators.regression.local` | C, ref |
| [`exponential_pls`](models_specialized_exponential_pls.md) | `n4m.estimators.regression.online.exponential_pls` | `n4m.estimators.regression.online` | Py, ref |
| [`recursive_pls`](recursive_pls.md) | `n4m.estimators.regression.online.recursive_pls` | `n4m.estimators.regression.online` | C, ref |
| [`ridge`](models_regularized_ridge.md) | `n4m.estimators.regression.regularized.ridge` | `n4m.estimators.regression.regularized` | C, Py |
| [`ridge_pls`](ridge_pls.md) | `n4m.estimators.regression.regularized.ridge_pls` | `n4m.estimators.regression.regularized` | C, Py, ref |
| [`robust_pls`](robust_pls.md) | `n4m.estimators.regression.robust.robust_pls` | `n4m.estimators.regression.robust` | C, Py, ref |
| [`weighted_pls`](weighted_pls.md) | `n4m.estimators.regression.robust.weighted_pls` | `n4m.estimators.regression.robust` | C, Py, ref |
| [`fused_sparse_pls`](fused_sparse_pls.md) | `n4m.estimators.regression.sparse.fused_sparse_pls` | `n4m.estimators.regression.sparse` | C |
| [`group_sparse_pls`](group_sparse_pls.md) | `n4m.estimators.regression.sparse.group_sparse_pls` | `n4m.estimators.regression.sparse` | C, ref |
| [`sparse_simpls`](sparse_simpls.md) | `n4m.estimators.regression.sparse.sparse_simpls` | `n4m.estimators.regression.sparse` | C |
| [`n_pls`](n_pls.md) | `n4m.estimators.regression.tensor.n_pls` | `n4m.estimators.regression.tensor` | C, ref |
| [`pls_cox`](pls_cox.md) | `n4m.estimators.survival.pls_cox` | `n4m.estimators.survival` | C, ref |

## feature_selection — variable selectors

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`correlation`](filter_correlation.md) | `n4m.feature_selection.filter.correlation` | `n4m.feature_selection.filter` | C, ref |
| [`variance`](filter_variance.md) | `n4m.feature_selection.filter.variance` | `n4m.feature_selection.filter` | C |
| [`interval`](interval_generator.md) | `n4m.feature_selection.interval.interval` | `n4m.feature_selection.interval` | C |
| [`variable_select`](variable_select_vip.md) | `n4m.feature_selection.ranking.variable_select` | `n4m.feature_selection.ranking` | C, ref |
| [`bipls`](bipls_select.md) | `n4m.feature_selection.wrapper.bipls` | `n4m.feature_selection.wrapper` | C, ref |
| [`bve`](bve_select.md) | `n4m.feature_selection.wrapper.bve` | `n4m.feature_selection.wrapper` | C, ref |
| [`cars`](cars_select.md) | `n4m.feature_selection.wrapper.cars` | `n4m.feature_selection.wrapper` | C, ref |
| [`emcuve`](emcuve_select.md) | `n4m.feature_selection.wrapper.emcuve` | `n4m.feature_selection.wrapper` | C, ref |
| [`enpls_fs`](selection_enpls_fs.md) | `n4m.feature_selection.wrapper.enpls_fs` | `n4m.feature_selection.wrapper` | ref |
| [`ga`](ga_select.md) | `n4m.feature_selection.wrapper.ga` | `n4m.feature_selection.wrapper` | C, ref |
| [`interval_select`](interval_select.md) | `n4m.feature_selection.wrapper.interval_select` | `n4m.feature_selection.wrapper` | ref |
| [`ipw`](ipw_select.md) | `n4m.feature_selection.wrapper.ipw` | `n4m.feature_selection.wrapper` | C, ref |
| [`irf`](irf_select.md) | `n4m.feature_selection.wrapper.irf` | `n4m.feature_selection.wrapper` | C, ref |
| [`iriv`](iriv_select.md) | `n4m.feature_selection.wrapper.iriv` | `n4m.feature_selection.wrapper` | C, ref |
| [`pso`](pso_select.md) | `n4m.feature_selection.wrapper.pso` | `n4m.feature_selection.wrapper` | C |
| [`random_frog`](random_frog_select.md) | `n4m.feature_selection.wrapper.random_frog` | `n4m.feature_selection.wrapper` | C, ref |
| [`randomization`](randomization_select.md) | `n4m.feature_selection.wrapper.randomization` | `n4m.feature_selection.wrapper` | C |
| [`rep`](rep_select.md) | `n4m.feature_selection.wrapper.rep` | `n4m.feature_selection.wrapper` | C, ref |
| [`scars`](scars_select.md) | `n4m.feature_selection.wrapper.scars` | `n4m.feature_selection.wrapper` | C |
| [`shaving`](shaving_select.md) | `n4m.feature_selection.wrapper.shaving` | `n4m.feature_selection.wrapper` | C, ref |
| [`sipls`](sipls_select.md) | `n4m.feature_selection.wrapper.sipls` | `n4m.feature_selection.wrapper` | C, ref |
| [`spa`](spa_select.md) | `n4m.feature_selection.wrapper.spa` | `n4m.feature_selection.wrapper` | C, ref |
| [`st`](st_select.md) | `n4m.feature_selection.wrapper.st` | `n4m.feature_selection.wrapper` | C, ref |
| [`stability`](stability_select.md) | `n4m.feature_selection.wrapper.stability` | `n4m.feature_selection.wrapper` | C, ref |
| [`swpa_pls`](selection_swpa_pls.md) | `n4m.feature_selection.wrapper.swpa_pls` | `n4m.feature_selection.wrapper` | ref |
| [`t2`](t2_select.md) | `n4m.feature_selection.wrapper.t2` | `n4m.feature_selection.wrapper` | C, ref |
| [`uve`](uve_select.md) | `n4m.feature_selection.wrapper.uve` | `n4m.feature_selection.wrapper` | C, ref |
| [`vip_spa`](vip_spa_select.md) | `n4m.feature_selection.wrapper.vip_spa` | `n4m.feature_selection.wrapper` | C, ref |
| [`vissa`](vissa_select.md) | `n4m.feature_selection.wrapper.vissa` | `n4m.feature_selection.wrapper` | C, ref |
| [`wvc`](wvc_select.md) | `n4m.feature_selection.wrapper.wvc` | `n4m.feature_selection.wrapper` | C, ref |
| [`wvc_threshold`](wvc_threshold_select.md) | `n4m.feature_selection.wrapper.wvc_threshold` | `n4m.feature_selection.wrapper` | C, ref |

## model_selection — splitters, AOM search/campaign, sweep

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`calibration`](aom_pop_calibration.md) | `n4m.model_selection.aom_calibration.calibration` | `n4m.model_selection.aom_calibration` | C, Py |
| [`aom_chain_screen_refit`](aom_pop_aom_chain_screen_refit.md) | `n4m.model_selection.aom_campaign.aom_chain_screen_refit` | `n4m.model_selection.aom_campaign` | Py |
| [`aom_staged_chain_campaign`](aom_staged_chain_campaign.md) | `n4m.model_selection.aom_campaign.aom_staged_chain_campaign` | `n4m.model_selection.aom_campaign` | Py |
| [`aom_chain_fixed_fit`](aom_pop_aom_chain_fixed_fit.md) | `n4m.model_selection.aom_search.aom_chain_fixed_fit` | `n4m.model_selection.aom_search` | C, Py |
| [`aom_chain_ridge_pls`](aom_chain_ridge_pls.md) | `n4m.model_selection.aom_search.aom_chain_ridge_pls` | `n4m.model_selection.aom_search` | Py |
| [`aom_chain_scores`](aom_pop_aom_chain_scores.md) | `n4m.model_selection.aom_search.aom_chain_scores` | `n4m.model_selection.aom_search` | Py |
| [`aom_chain_sweep`](aom_chain_sweep_run.md) | `n4m.model_selection.aom_search.aom_chain_sweep` | `n4m.model_selection.aom_search` | C, Py |
| [`aom_pls`](aom_pls.md) | `n4m.model_selection.aom_search.aom_pls` | `n4m.model_selection.aom_search` | C, Py |
| [`aom_pls_da`](aom_pop_aom_pls_da.md) | `n4m.model_selection.aom_search.aom_pls_da` | `n4m.model_selection.aom_search` | Py, ref |
| [`aom_preprocessing`](aom_preprocess.md) | `n4m.model_selection.aom_search.aom_preprocessing` | `n4m.model_selection.aom_search` | C, Py |
| [`aom_ridge_classifier`](aom_pop_aom_ridge_classifier.md) | `n4m.model_selection.aom_search.aom_ridge_classifier` | `n4m.model_selection.aom_search` | Py, ref |
| [`aom_sweep`](aom_sweep_run.md) | `n4m.model_selection.aom_search.aom_sweep` | `n4m.model_selection.aom_search` | C, Py |
| [`pop_pls`](pop_pls.md) | `n4m.model_selection.aom_search.pop_pls` | `n4m.model_selection.aom_search` | C, Py |
| [`ridge_global`](aom_ridge_global.md) | `n4m.model_selection.aom_search.ridge_global` | `n4m.model_selection.aom_search` | Py |
| [`robust_hpo`](aom_robust_hpo.md) | `n4m.model_selection.aom_search.robust_hpo` | `n4m.model_selection.aom_search` | C, Py |
| [`binned_strat_group_kfold`](split_binned_strat_group_kfold.md) | `n4m.model_selection.splitters.binned_strat_group_kfold` | `n4m.model_selection.splitters` | C |
| [`data_twinning`](split_split_splitter.md) | `n4m.model_selection.splitters.data_twinning` | `n4m.model_selection.splitters` | C |
| [`kbins_stratified`](split_kbins_stratified.md) | `n4m.model_selection.splitters.kbins_stratified` | `n4m.model_selection.splitters` | C |
| [`kennard_stone`](split_kennard_stone.md) | `n4m.model_selection.splitters.kennard_stone` | `n4m.model_selection.splitters` | C |
| [`kmeans`](split_kmeans.md) | `n4m.model_selection.splitters.kmeans` | `n4m.model_selection.splitters` | C |
| [`spxy`](split_spxy.md) | `n4m.model_selection.splitters.spxy` | `n4m.model_selection.splitters` | C, ref |
| [`spxy_fold`](split_spxy_fold.md) | `n4m.model_selection.splitters.spxy_fold` | `n4m.model_selection.splitters` | C |
| [`spxy_g_fold`](split_spxy_g_fold.md) | `n4m.model_selection.splitters.spxy_g_fold` | `n4m.model_selection.splitters` | C |
| [`systematic_circular`](split_systematic_circular.md) | `n4m.model_selection.splitters.systematic_circular` | `n4m.model_selection.splitters` | C |
| [`sweep`](utilities_sweep.md) | `n4m.model_selection.sweep.sweep` | `n4m.model_selection.sweep` | C, Py, ref |

## domain_adaptation — calibration transfer / standardization

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`di_pls`](di_pls.md) | `n4m.domain_adaptation.invariant.di_pls` | `n4m.domain_adaptation.invariant` | C, ref |
| [`transfer_choice`](utilities_transfer_choice.md) | `n4m.domain_adaptation.metrics.transfer_choice` | `n4m.domain_adaptation.metrics` | C, ref |
| [`transfer_metrics`](utilities_transfer_metrics.md) | `n4m.domain_adaptation.metrics.transfer_metrics` | `n4m.domain_adaptation.metrics` | C, ref |
| [`epo`](pp_epo.md) | `n4m.domain_adaptation.orthogonalization.epo` | `n4m.domain_adaptation.orthogonalization` | C, ref |
| [`direct_standardization`](pp_direct_standardization.md) | `n4m.domain_adaptation.standardization.direct_standardization` | `n4m.domain_adaptation.standardization` | C, ref |
| [`ds`](ds.md) | `n4m.domain_adaptation.standardization.ds` | `n4m.domain_adaptation.standardization` | C, ref |
| [`pds`](pds.md) | `n4m.domain_adaptation.standardization.pds` | `n4m.domain_adaptation.standardization` | C, ref |
| [`piecewise_direct_standardization`](pp_piecewise_direct_standardization.md) | `n4m.domain_adaptation.standardization.piecewise_direct_standardization` | `n4m.domain_adaptation.standardization` | C, ref |
| [`robust_direct_standardization`](pp_robust_direct_standardization.md) | `n4m.domain_adaptation.standardization.robust_direct_standardization` | `n4m.domain_adaptation.standardization` | C |
| [`slope_bias`](pp_slope_bias.md) | `n4m.domain_adaptation.standardization.slope_bias` | `n4m.domain_adaptation.standardization` | C, ref |

## outlier_detection — sample-level screeners + Q/T²

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`composite`](filter_composite.md) | `n4m.outlier_detection.composite` | `n4m.outlier_detection` | C |
| [`high_leverage`](filter_leverage.md) | `n4m.outlier_detection.high_leverage` | `n4m.outlier_detection` | C |
| [`hotelling_t2`](utilities_hotelling_t2.md) | `n4m.outlier_detection.hotelling_t2` | `n4m.outlier_detection` | C, ref |
| [`q_residuals`](utilities_q_residuals.md) | `n4m.outlier_detection.q_residuals` | `n4m.outlier_detection` | C, ref |
| [`spectral_quality`](filter_quality.md) | `n4m.outlier_detection.spectral_quality` | `n4m.outlier_detection` | C |
| [`x_outlier`](filter_x_outlier.md) | `n4m.outlier_detection.x_outlier` | `n4m.outlier_detection` | C, ref |
| [`y_outlier`](filter_y_outlier.md) | `n4m.outlier_detection.y_outlier` | `n4m.outlier_detection` | C, ref |

## ensemble — bagging / boosting / stacking / AOM blenders

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`aom_operator_pls_stack`](aom_operator_pls_stack.md) | `n4m.ensemble.aom_operator_pls_stack` | `n4m.ensemble` | C, Py |
| [`aom_ridge_blender`](aom_ridge_blender.md) | `n4m.ensemble.aom_ridge_blender` | `n4m.ensemble` | C, Py |
| [`bagging_pls`](bagging_pls.md) | `n4m.ensemble.bagging_pls` | `n4m.ensemble` | C, ref |
| [`boosting_pls`](boosting_pls.md) | `n4m.ensemble.boosting_pls` | `n4m.ensemble` | C, ref |
| [`componentwise_boosting`](models_ensembles_componentwise_boosting.md) | `n4m.ensemble.componentwise_boosting` | `n4m.ensemble` | ref |
| [`linear_ridge_grid`](aom_pop_linear_ridge_grid.md) | `n4m.ensemble.linear_ridge_grid` | `n4m.ensemble` | Py |
| [`linear_ridge_stack`](aom_pop_linear_ridge_stack.md) | `n4m.ensemble.linear_ridge_stack` | `n4m.ensemble` | Py |
| [`linear_stack_compress`](aom_pop_linear_stack_compress.md) | `n4m.ensemble.linear_stack_compress` | `n4m.ensemble` | C, Py |
| [`moment_stack`](models_ensembles_moment_stack.md) | `n4m.ensemble.moment_stack` | `n4m.ensemble` | Py |
| [`random_subspace_pls`](random_subspace_pls.md) | `n4m.ensemble.random_subspace_pls` | `n4m.ensemble` | C, ref |

## compose — AOM operator superblocks

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`aom_pls_superblock`](aom_pls_superblock.md) | `n4m.compose.aom_superblock.aom_pls_superblock` | `n4m.compose.aom_superblock` | Py |
| [`aom_ridge_pls_superblock`](aom_ridge_pls_superblock.md) | `n4m.compose.aom_superblock.aom_ridge_pls_superblock` | `n4m.compose.aom_superblock` | Py |
| [`ridge_active_superblock`](aom_ridge_active_superblock.md) | `n4m.compose.aom_superblock.ridge_active_superblock` | `n4m.compose.aom_superblock` | Py |
| [`ridge_mkl_superblock`](aom_ridge_mkl_superblock.md) | `n4m.compose.aom_superblock.ridge_mkl_superblock` | `n4m.compose.aom_superblock` | Py |
| [`ridge_superblock`](aom_ridge_superblock.md) | `n4m.compose.aom_superblock.ridge_superblock` | `n4m.compose.aom_superblock` | Py |

## metrics — scoring + diagnostics

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`adjusted_rand_index`](diagnostics_adjusted_rand_index.md) | `n4m.metrics.clustering.adjusted_rand_index` | `n4m.metrics.clustering` | C, ref |
| [`pls_diagnostics`](diagnostics_pls_diagnostics.md) | `n4m.metrics.diagnostics.pls_diagnostics` | `n4m.metrics.diagnostics` | C, ref |
| [`pls_monitoring`](pls_monitoring.md) | `n4m.metrics.diagnostics.pls_monitoring` | `n4m.metrics.diagnostics` | C, ref |
| [`bh_adjust`](diagnostics_bh_adjust.md) | `n4m.metrics.multiple_testing.bh_adjust` | `n4m.metrics.multiple_testing` | C, ref |
| [`holm_adjust`](diagnostics_holm_adjust.md) | `n4m.metrics.multiple_testing.holm_adjust` | `n4m.metrics.multiple_testing` | C, ref |
| [`factor_association`](diagnostics_preflight_factor_association.md) | `n4m.metrics.preflight.factor_association` | `n4m.metrics.preflight` | C |
| [`noise_proxy`](diagnostics_preflight_noise_proxy.md) | `n4m.metrics.preflight.noise_proxy` | `n4m.metrics.preflight` | C |
| [`pca`](diagnostics_preflight_pca.md) | `n4m.metrics.preflight.pca` | `n4m.metrics.preflight` | C |
| [`qualification`](diagnostics_preflight_qualification.md) | `n4m.metrics.preflight.qualification` | `n4m.metrics.preflight` | C, Py |
| [`repeatability`](diagnostics_preflight_repeatability.md) | `n4m.metrics.preflight.repeatability` | `n4m.metrics.preflight` | C |
| [`snv`](diagnostics_preflight_snv.md) | `n4m.metrics.preflight.snv` | `n4m.metrics.preflight` | C |
| [`approximate_press`](approximate_press.md) | `n4m.metrics.scoring.approximate_press` | `n4m.metrics.scoring` | C, ref |
| [`classification_metrics`](diagnostics_classification_metrics.md) | `n4m.metrics.scoring.classification_metrics` | `n4m.metrics.scoring` | ref |
| [`one_se_rule`](one_se_rule.md) | `n4m.metrics.scoring.one_se_rule` | `n4m.metrics.scoring` | C, ref |
| [`regression_metrics`](diagnostics_regression_metrics.md) | `n4m.metrics.scoring.regression_metrics` | `n4m.metrics.scoring` | C, ref |
| [`correlation_test`](diagnostics_correlation_test.md) | `n4m.metrics.statistics.correlation_test` | `n4m.metrics.statistics` | C, ref |
| [`factor_association_exact`](diagnostics_factor_association_exact.md) | `n4m.metrics.statistics.factor_association_exact` | `n4m.metrics.statistics` | C |

## decomposition — flexible PCA / SVD

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`flexible_pca`](pp_flex_pca.md) | `n4m.decomposition.flexible_pca` | `n4m.decomposition` | C |
| [`flexible_svd`](pp_flex_svd.md) | `n4m.decomposition.flexible_svd` | `n4m.decomposition` | C, ref |
| [`spectral_encoding`](preprocessing_feature_selection_spectral_encoding.md) | `n4m.decomposition.spectral_encoding` | `n4m.decomposition` | C, Py |

## lowlevel — sufficient-statistics substrate

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`moments`](utilities_moments.md) | `n4m.lowlevel.moments.moments` | `n4m.lowlevel.moments` | C, Py |

## cluster

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`hdbscan`](diagnostics_hdbscan.md) | `n4m.cluster.hdbscan` | `n4m.cluster` | C, Py, ref |
| [`jaccard_matrix`](diagnostics_cluster_jaccard_matrix.md) | `n4m.cluster.jaccard_matrix` | `n4m.cluster` | C, ref |

## component_analysis

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`fanova`](model_selection_fanova.md) | `n4m.component_analysis.fanova` | `n4m.component_analysis` | C, Py |
| [`mixed_effects`](model_selection_mixed_effects.md) | `n4m.component_analysis.mixed_effects` | `n4m.component_analysis` | C, Py, ref |
| [`normalize_loss`](model_selection_normalize_loss.md) | `n4m.component_analysis.normalize_loss` | `n4m.component_analysis` | C, Py |

## diagnostics

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`local_density`](diagnostics_local_density.md) | `n4m.diagnostics.local_density` | `n4m.diagnostics` | Py, ref |
| [`pca_reference_qc`](diagnostics_pca_reference_qc.md) | `n4m.diagnostics.pca_reference_qc` | `n4m.diagnostics` | Py, ref |
| [`spectral_events_qc`](diagnostics_spectral_events_qc.md) | `n4m.diagnostics.spectral_events_qc` | `n4m.diagnostics` | Py |
| [`spectral_noise_proxy`](diagnostics_spectral_noise_proxy.md) | `n4m.diagnostics.spectral_noise_proxy` | `n4m.diagnostics` | Py |
| [`spectral_population_events_qc`](diagnostics_spectral_population_events_qc.md) | `n4m.diagnostics.spectral_population_events_qc` | `n4m.diagnostics` | Py |
| [`spectral_reference_qc`](diagnostics_spectral_reference_qc.md) | `n4m.diagnostics.spectral_reference_qc` | `n4m.diagnostics` | Py |

## explain

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`linear_shap`](diagnostics_explain_linear_shap.md) | `n4m.explain.linear_shap` | `n4m.explain` | C, Py, ref |
| [`model_agnostic`](diagnostics_explain_model_agnostic.md) | `n4m.explain.model_agnostic` | `n4m.explain` | C, Py, ref |
| [`tree_shap`](diagnostics_explain_tree_shap.md) | `n4m.explain.tree_shap` | `n4m.explain` | C, Py |

## optimize

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`linear_sum_assignment`](diagnostics_linear_sum_assignment.md) | `n4m.optimize.linear_sum_assignment` | `n4m.optimize` | C |

## ranking

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`paired_relative_gain`](model_selection_relative_gain.md) | `n4m.ranking.paired_relative_gain` | `n4m.ranking` | C, Py, ref |
| [`rank`](model_selection_ranking.md) | `n4m.ranking.rank` | `n4m.ranking` | C, Py, ref |

## stats

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`energy_distance`](diagnostics_energy_distance.md) | `n4m.stats.energy_distance` | `n4m.stats` | C, Py, ref |
| [`group_means`](diagnostics_group_means.md) | `n4m.stats.group_means` | `n4m.stats` | C, ref |
| [`paired_bootstrap`](diagnostics_paired_bootstrap.md) | `n4m.stats.paired_bootstrap` | `n4m.stats` | ref |
| [`pca_monitor`](diagnostics_pca_monitor.md) | `n4m.stats.pca_monitor` | `n4m.stats` | C, Py, ref |
| [`permanova`](diagnostics_permanova.md) | `n4m.stats.permanova` | `n4m.stats` | C, Py |
| [`permdisp`](diagnostics_permdisp.md) | `n4m.stats.permdisp` | `n4m.stats` | C, Py, ref |
| [`regression_scores`](diagnostics_regression_scores.md) | `n4m.stats.regression_scores` | `n4m.stats` | C, ref |
| [`one_way_reml`](diagnostics_variance_components.md) | `n4m.stats.variance_components.one_way_reml` | `n4m.stats.variance_components` | C, Py, ref |

## utilities

| Method | Fully-qualified name | Namespace | Refs |
|--------|----------------------|-----------|------|
| [`concentration_sampler`](utilities_concentration_sampler.md) | `n4m.utilities.concentration_sampler` | `n4m.utilities` | Py, ref |
| [`finite_column_quantiles`](utilities_finite_column_quantiles.md) | `n4m.utilities.finite_column_quantiles` | `n4m.utilities` | Py, ref |
| [`ragged_summary`](utilities_ragged_summary.md) | `n4m.utilities.ragged_summary` | `n4m.utilities` | Py |
| [`target_sampler`](utilities_target_sampler.md) | `n4m.utilities.target_sampler` | `n4m.utilities` | Py, ref |

---

See the [benchmark overview](../benchmarks/overview.md) for how parity and timing are measured, and the [GitHub Pages dashboard](../landing/dashboard.md) for an interactive cross-method comparison. The ABI 2.0 namespace migration is documented in [the ABI-2 migration guide](../MIGRATION_ABI2.md).