# Methods catalogue

Browse **306** methods by family. Each row gives the catalogue ID and the Python import path. For example, import a role class from `n4m.roles`. Follow the method link for parameters, examples and validation. [Write a mixed model](write_mixed_model.md) explains trial formulas and adjusted means. See the [scientific reference index](scientific-references.md) for sources.

**Selection and augmentation inputs.** Supervised selectors require finite data and a varying response. Local mixup and detector noise reject NaN intensities. Other augmenters can propagate missing values. Mixup can spread a missing value to a second spectrum. Handle missing values before augmentation.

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
diagnostics_genomic_panel_stability
diagnostics_group_means
diagnostics_hdbscan
diagnostics_holm_adjust
diagnostics_linear_sum_assignment
diagnostics_local_density
diagnostics_model_comparison
diagnostics_paired_bootstrap
diagnostics_paired_distances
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
diagnostics_repetition_spread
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
models_genomic_gblup
models_genomic_hybrid_gblup
models_genomic_rkhs
models_genomic_two_stage
models_local_local_ridge
models_mixed_mixed_model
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
preprocessing_feature_selection_spectral_descriptors
preprocessing_feature_selection_spectral_encoding
preprocessing_feature_selection_umap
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
selection_genomic_ld_prune
selection_genomic_marker_qc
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
utilities_genomic_candidate_rank
utilities_genomic_inbred_parents
utilities_genomic_parent_probabilities
utilities_genomic_pedigree
utilities_genomic_single_step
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
write_mixed_model
wvc_select
wvc_threshold_select
```

## transform — fit/transform feature transforms

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`cow_align`](pp_cow_align.md) | `preprocessing.alignment.cow_align` | `n4m.roles.CorrelationOptimizedWarping` |
| [`dtw_align`](pp_dtw_align.md) | `preprocessing.alignment.dtw_align` | `n4m.roles.DynamicTimeWarpingAlignment` |
| [`icoshift_align`](pp_icoshift_align.md) | `preprocessing.alignment.icoshift_align` | `n4m.roles.IcoshiftAlignment` |
| [`xcorr_align`](pp_xcorr_align.md) | `preprocessing.alignment.xcorr_align` | `n4m.roles.CrossCorrelationAlignment` |
| [`airpls`](pp_airpls.md) | `preprocessing.baselines.airpls` | `n4m.roles.AirPLS` |
| [`arpls`](pp_arpls.md) | `preprocessing.baselines.arpls` | `n4m.roles.ArPLS` |
| [`asls`](pp_asls.md) | `preprocessing.baselines.asls` | `n4m.roles.AsLS` |
| [`beads`](pp_beads.md) | `preprocessing.baselines.beads` | `n4m.roles.BEADS` |
| [`detrend`](pp_detrend.md) | `preprocessing.baselines.detrend` | `n4m.roles.Detrend` |
| [`iasls`](pp_iasls.md) | `preprocessing.baselines.iasls` | `n4m.roles.IAsLS` |
| [`imodpoly`](pp_imodpoly.md) | `preprocessing.baselines.imodpoly` | `n4m.roles.IModPoly` |
| [`modpoly`](pp_modpoly.md) | `preprocessing.baselines.modpoly` | `n4m.roles.ModPoly` |
| [`rolling_ball`](pp_rolling_ball.md) | `preprocessing.baselines.rolling_ball` | `n4m.roles.RollingBall` |
| [`saps`](pp_saps.md) | `preprocessing.baselines.saps` | `n4m.roles.ScoreAugmentedProjectionStandardization` |
| [`snip`](pp_snip.md) | `preprocessing.baselines.snip` | `n4m.roles.SNIP` |
| [`osc`](pp_osc.md) | `preprocessing.orthogonalization.osc` | `n4m.roles.OSC` |
| [`axis_unit_conversion`](preprocessing_resampling_axis_unit_conversion.md) | `preprocessing.resampling.axis_unit_conversion` | `n4m.roles.AxisUnitConversion` |
| [`crop`](pp_crop.md) | `preprocessing.resampling.crop` | `n4m.roles.CropTransformer` |
| [`kbins_discretizer`](pp_kbins_disc.md) | `preprocessing.resampling.kbins_discretizer` | `n4m.roles.IntegerKBinsDiscretizer` |
| [`range_discretizer`](pp_range_disc.md) | `preprocessing.resampling.range_discretizer` | `n4m.roles.RangeDiscretizer` |
| [`resample_transformer`](pp_resample.md) | `preprocessing.resampling.resample_transformer` | `n4m.roles.ResampleTransformer` |
| [`resampler`](pp_resampler.md) | `preprocessing.resampling.resampler` | `n4m.roles.Resampler` |
| [`baseline_center`](pp_baseline.md) | `preprocessing.scaling.baseline` | `n4m.roles.BaselineCenter` |
| [`block_rms`](preprocessing_scaling_block_rms.md) | `preprocessing.scaling.block_rms` | `n4m.roles.BlockRms` |
| [`log_transform`](pp_log.md) | `preprocessing.scaling.log_transform` | `n4m.roles.LogTransform` |
| [`normalize`](pp_normalize.md) | `preprocessing.scaling.normalize` | `n4m.roles.Normalize` |
| [`row_l2_normalize`](preprocessing_scaling_row_l2_normalize.md) | `preprocessing.scaling.row_l2_normalize` | `n4m.roles.RowL2Normalize` |
| [`simple_scale`](pp_simple_scale.md) | `preprocessing.scaling.simple_scale` | `n4m.roles.SimpleScale` |
| [`standard_scale`](preprocessing_scaling_standard_scale.md) | `preprocessing.scaling.standard_scale` | `n4m.roles.StandardScale` |
| [`area_normalization`](pp_area.md) | `preprocessing.scatter.area_normalization` | `n4m.roles.AreaNormalization` |
| [`correlation_weighted_snv`](pp_correlation_weighted_snv.md) | `preprocessing.scatter.correlation_weighted_snv` | `n4m.roles.CorrelationWeightedSNV` |
| [`emsc`](pp_emsc.md) | `preprocessing.scatter.emsc` | `n4m.roles.EMSC` |
| [`local_centering`](pp_local_centering.md) | `preprocessing.scatter.local_centering` | `n4m.roles.LocalCentering` |
| [`local_snv`](pp_lsnv.md) | `preprocessing.scatter.local_snv` | `n4m.roles.LSNV` |
| [`localized_msc`](pp_localized_msc.md) | `preprocessing.scatter.localized_msc` | `n4m.roles.LocalizedMSC` |
| [`msc`](pp_msc.md) | `preprocessing.scatter.msc` | `n4m.roles.MSC` |
| [`piecewise_msc`](pp_piecewise_msc.md) | `preprocessing.scatter.piecewise_msc` | `n4m.roles.PiecewiseMSC` |
| [`piecewise_snv`](pp_piecewise_snv.md) | `preprocessing.scatter.piecewise_snv` | `n4m.roles.PiecewiseSNV` |
| [`robust_snv`](pp_rnv.md) | `preprocessing.scatter.robust_snv` | `n4m.roles.RNV` |
| [`snv`](pp_snv.md) | `preprocessing.scatter.snv` | `n4m.roles.SNV` |
| [`vsn`](pp_vsn.md) | `preprocessing.scatter.vsn` | `n4m.roles.VariableSortingNormalization` |
| [`weighted_snv`](pp_weighted_snv.md) | `preprocessing.scatter.weighted_snv` | `n4m.roles.WeightedSNV` |
| [`component_mixture`](preprocessing_signal_conversion_component_mixture.md) | `preprocessing.signal_conversion.component_mixture` | `n4m.roles.ComponentMixture` |
| [`fraction_to_percent`](pp_frac_to_pct.md) | `preprocessing.signal_conversion.fraction_to_percent` | `n4m.roles.FractionToPercent` |
| [`from_absorbance`](pp_from_absorbance.md) | `preprocessing.signal_conversion.from_absorbance` | `n4m.roles.FromAbsorbance` |
| [`from_kubelka_munk`](preprocessing_signal_conversion_from_kubelka_munk.md) | `preprocessing.signal_conversion.from_kubelka_munk` | `n4m.roles.FromKubelkaMunk` |
| [`kubelka_munk`](pp_kubelka_munk.md) | `preprocessing.signal_conversion.kubelka_munk` | `n4m.roles.KubelkaMunk` |
| [`percent_to_fraction`](pp_pct_to_frac.md) | `preprocessing.signal_conversion.percent_to_fraction` | `n4m.roles.PercentToFraction` |
| [`reflectance_from_references`](preprocessing_signal_conversion_reflectance_from_references.md) | `preprocessing.signal_conversion.reflectance_from_references` | `n4m.roles.ReflectanceFromReferences` |
| [`signal_type_detector`](utilities_signal_type_detector.md) | `utilities.signal_type_detector` | `n4m.roles.SignalTypeDetector` |
| [`splice_correction`](preprocessing_signal_conversion_splice_correction.md) | `preprocessing.signal_conversion.splice_correction` | `n4m.roles.SpliceCorrection` |
| [`to_absorbance`](pp_to_absorbance.md) | `preprocessing.signal_conversion.to_absorbance` | `n4m.roles.ToAbsorbance` |
| [`to_atr`](preprocessing_signal_conversion_to_atr.md) | `preprocessing.signal_conversion.to_atr` | `n4m.roles.ToAtr` |
| [`derivative`](pp_derivate.md) | `preprocessing.derivatives.derivate` | `n4m.roles.Derivate` |
| [`first_derivative`](pp_first_derivative.md) | `preprocessing.derivatives.first_derivative` | `n4m.roles.FirstDerivative` |
| [`gaussian`](pp_gaussian.md) | `preprocessing.smoothing.gaussian` | `n4m.roles.Gaussian` |
| [`norris_williams`](pp_norris_williams.md) | `preprocessing.derivatives.norris_williams` | `n4m.roles.NorrisWilliams` |
| [`savitzky_golay`](pp_savgol.md) | `preprocessing.derivatives.savitzky_golay` | `n4m.roles.SavitzkyGolay` |
| [`second_derivative`](pp_second_derivative.md) | `preprocessing.derivatives.second_derivative` | `n4m.roles.SecondDerivative` |
| [`fck_static`](pp_fck_static.md) | `preprocessing.specialized.fck_static` | `n4m.roles.FCKStaticTransformer` |
| [`pls_svd`](models_pls_pls_svd.md) | `models.pls.pls_svd` | `n4m.roles.PLSSVD` |
| [`haar`](pp_haar.md) | `preprocessing.wavelets.haar` | `n4m.roles.Haar` |
| [`wavelet`](pp_wavelet.md) | `preprocessing.wavelets.wavelet` | `n4m.roles.Wavelet` |
| [`wavelet_denoise`](pp_wavelet_denoise.md) | `preprocessing.wavelets.wavelet_denoise` | `n4m.roles.WaveletDenoise` |
| [`wavelet_features`](pp_wavelet_features.md) | `preprocessing.wavelets.wavelet_features` | `n4m.roles.WaveletFeatures` |
| [`wavelet_pca`](pp_wavelet_pca.md) | `preprocessing.wavelets.wavelet_pca` | `n4m.roles.WaveletPCA` |
| [`wavelet_svd`](pp_wavelet_svd.md) | `preprocessing.wavelets.wavelet_svd` | `n4m.roles.WaveletSVD` |

## augmentation — apply-only training-time perturbations

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`linear_drift`](aug_linear_drift.md) | `augmentation.drift.linear_drift` | `n4m.roles.LinearDrift` |
| [`path_length`](aug_path_length.md) | `augmentation.drift.path_length` | `n4m.roles.PathLength` |
| [`poly_drift`](aug_poly_drift.md) | `augmentation.drift.poly_drift` | `n4m.roles.PolyDrift` |
| [`detector_rolloff`](aug_detector_rolloff.md) | `augmentation.edge_artifacts.detector_rolloff` | `n4m.roles.DetectorRolloff` |
| [`edge_artifacts`](aug_edge_artifacts.md) | `augmentation.edge_artifacts.edge_artifacts` | `n4m.roles.EdgeArtifacts` |
| [`edge_curvature`](aug_edge_curve.md) | `augmentation.edge_artifacts.edge_curvature` | `n4m.roles.EdgeCurvature` |
| [`moisture`](aug_moisture.md) | `augmentation.environmental.moisture` | `n4m.roles.Moisture` |
| [`stray_light`](aug_stray_light.md) | `augmentation.edge_artifacts.stray_light` | `n4m.roles.StrayLight` |
| [`temperature`](aug_temperature.md) | `augmentation.environmental.temperature` | `n4m.roles.Temperature` |
| [`truncated_peak`](aug_truncated_peak.md) | `augmentation.edge_artifacts.truncated_peak` | `n4m.roles.TruncatedPeak` |
| [`local_mixup`](aug_local_mixup.md) | `augmentation.mixup.local_mixup` | `n4m.roles.LocalMixup` |
| [`mixup`](aug_mixup.md) | `augmentation.mixup.mixup` | `n4m.roles.Mixup` |
| [`random_x_op`](aug_random_x_op.md) | `augmentation.random.random_x_op` | `n4m.roles.RandomXOp` |
| [`rotate_translate`](aug_rotate_translate.md) | `augmentation.random.rotate_translate` | `n4m.roles.RotateTranslate` |
| [`detector_noise`](augmentation_noise_detector_noise.md) | `augmentation.noise.detector_noise` | `n4m.roles.DetectorNoise` |
| [`gaussian_noise`](aug_gaussian_noise.md) | `augmentation.noise.gaussian_noise` | `n4m.roles.GaussianNoise` |
| [`hetero_noise`](aug_hetero_noise.md) | `augmentation.noise.hetero_noise` | `n4m.roles.HeteroNoise` |
| [`multiplicative_noise`](aug_multiplicative_noise.md) | `augmentation.noise.multiplicative_noise` | `n4m.roles.MultiplicativeNoise` |
| [`spike_noise`](aug_spike_noise.md) | `augmentation.noise.spike_noise` | `n4m.roles.SpikeNoise` |
| [`batch_effect`](aug_batch_effect.md) | `augmentation.scattering.batch_effect` | `n4m.roles.BatchEffect` |
| [`dead_band`](aug_dead_band.md) | `augmentation.scattering.dead_band` | `n4m.roles.DeadBand` |
| [`emsc_distort`](aug_emsc_distort.md) | `augmentation.scattering.emsc_distort` | `n4m.roles.EMSCDistort` |
| [`instrument_broaden`](aug_instrument_broaden.md) | `augmentation.scattering.instrument_broaden` | `n4m.roles.InstrumentBroaden` |
| [`particle_size`](aug_particle_size.md) | `augmentation.scattering.particle_size` | `n4m.roles.ParticleSize` |
| [`scatter_sim_msc`](aug_scatter_sim.md) | `augmentation.scattering.scatter_sim_msc` | `n4m.roles.ScatterSimMSC` |
| [`band_mask`](aug_band_mask.md) | `augmentation.spectral.band_mask` | `n4m.roles.BandMask` |
| [`band_perturb`](aug_band_perturb.md) | `augmentation.spectral.band_perturb` | `n4m.roles.BandPerturb` |
| [`channel_dropout`](aug_channel_dropout.md) | `augmentation.spectral.channel_dropout` | `n4m.roles.ChannelDropout` |
| [`gauss_jitter`](aug_gauss_jitter.md) | `augmentation.spectral.gauss_jitter` | `n4m.roles.GaussJitter` |
| [`local_clip`](aug_local_clip.md) | `augmentation.spectral.local_clip` | `n4m.roles.LocalClip` |
| [`magnitude_warp`](aug_magnitude_warp.md) | `augmentation.spectral.magnitude_warp` | `n4m.roles.MagnitudeWarp` |
| [`unsharp_mask`](aug_unsharp_mask.md) | `augmentation.spectral.unsharp_mask` | `n4m.roles.UnsharpMask` |
| [`spline_curve_simplification`](aug_spline_curve_simplify.md) | `augmentation.splines.spline_curve_simplification` | `n4m.roles.SplineCurveSimplification` |
| [`spline_smoothing`](aug_spline_smooth.md) | `augmentation.splines.spline_smoothing` | `n4m.roles.SplineSmoothing` |
| [`spline_x_perturbations`](aug_spline_x_perturb.md) | `augmentation.splines.spline_x_perturbations` | `n4m.roles.SplineXPerturbations` |
| [`spline_x_simplification`](aug_spline_x_simplify.md) | `augmentation.splines.spline_x_simplification` | `n4m.roles.SplineXSimplification` |
| [`spline_y_perturbations`](aug_spline_y_perturb.md) | `augmentation.splines.spline_y_perturbations` | `n4m.roles.SplineYPerturbations` |
| [`local_warp`](aug_local_warp.md) | `augmentation.wavelength.local_warp` | `n4m.roles.LocalWarp` |
| [`wavelength_shift`](aug_wavelength_shift.md) | `augmentation.wavelength.wavelength_shift` | `n4m.roles.WavelengthShift` |
| [`wavelength_stretch`](aug_wavelength_stretch.md) | `augmentation.wavelength.wavelength_stretch` | `n4m.roles.WavelengthStretch` |

## estimators — supervised predictors (fit/predict)

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`opls_da`](models_classification_opls_da.md) | `models.classification.opls_da` | `n4m.roles.OPLSDA` |
| [`pls_da`](models_classification_pls_da.md) | `models.classification.pls_da` | `n4m.roles.PLSDA` |
| [`pls_lda`](pls_lda.md) | `models.classification.pls_lda` | `n4m.roles.PLSLDA` |
| [`pls_logistic`](pls_logistic.md) | `models.classification.pls_logistic` | `n4m.roles.PLSLogistic` |
| [`pls_qda`](pls_qda.md) | `models.classification.pls_qda` | `n4m.roles.PLSQDA` |
| [`sparse_pls_da`](sparse_pls_da.md) | `models.sparse.sparse_pls_da` | `n4m.roles.SparsePLSDA` |
| [`mb_pls`](mb_pls.md) | `models.multiblock.mb_pls` | `n4m.roles.MBPLS` |
| [`mb_pls_standardized_simpls`](mb_pls_standardized_simpls.md) | `models.multiblock.mb_pls_standardized_simpls` | `n4m.roles.MBPLSStandardizedSIMPLS` |
| [`mir_pls`](mir_pls.md) | `models.multiblock.mir_pls` | `n4m.roles.MIRPLS` |
| [`o2pls`](o2pls.md) | `models.multiblock.o2pls` | `n4m.roles.O2PLS` |
| [`on_pls`](on_pls.md) | `models.multiblock.on_pls` | `n4m.roles.OnPLS` |
| [`rosa`](rosa.md) | `models.multiblock.rosa` | `n4m.roles.ROSA` |
| [`so_pls`](so_pls.md) | `models.multiblock.so_pls` | `n4m.roles.SOPLS` |
| [`multibranch_regressor`](models_neural_multibranch_regressor.md) | `models.neural.multibranch_regressor` | `n4m.roles.MultibranchRegressor` |
| [`gblup`](models_genomic_gblup.md) | `models.genomic.gblup` | `n4m.roles.GBLUP` |
| [`hybrid_gblup`](models_genomic_hybrid_gblup.md) | `models.genomic.hybrid_gblup` | `n4m.roles.HybridGBLUP` |
| [`rkhs`](models_genomic_rkhs.md) | `models.genomic.rkhs` | `n4m.roles.RKHS` |
| [`two_stage`](models_genomic_two_stage.md) | `models.genomic.two_stage` | `n4m.roles.TwoStage` |
| [`pls_glm`](pls_glm.md) | `models.heads.pls_glm` | `n4m.roles.PLSGLM` |
| [`gpr_pls`](gpr_pls.md) | `models.specialized.gpr_pls` | `n4m.roles.GPRPLS` |
| [`kernel_pls`](kernel_pls_rbf.md) | `models.pls.kernel` | `n4m.roles.KernelPLS` |
| [`kernel_pls_rosipal_trejo`](models_pls_kernel_rosipal_trejo.md) | `models.pls.kernel_rosipal_trejo` | `n4m.roles.KernelRosipalTrejo` |
| [`continuum_regression`](continuum_regression.md) | `models.regularized.continuum_regression` | `n4m.roles.ContinuumRegression` |
| [`cppls`](cppls.md) | `models.pls.cppls` | `n4m.roles.CPPLS` |
| [`dynamic_pls`](models_pls_dynamic_pls.md) | `models.pls.dynamic_pls` | `n4m.roles.DynamicPLS` |
| [`ecr`](ecr.md) | `models.specialized.ecr` | `n4m.roles.ECR` |
| [`koopman_pls`](models_specialized_koopman_pls.md) | `models.specialized.koopman_pls` | `n4m.roles.KoopmanPLS` |
| [`kopls`](models_pls_kopls.md) | `models.pls.kopls` | `n4m.roles.KOPLS` |
| [`missing_aware_nipals`](missing_aware_nipals.md) | `models.specialized.missing_aware_nipals` | `n4m.roles.MissingAwareNIPALS` |
| [`opls`](opls.md) | `models.pls.opls` | `n4m.roles.OPLS` |
| [`pcr`](pcr.md) | `models.pls.pcr` | `n4m.roles.PCR` |
| [`pls`](pls.md) | `models.pls.pls_fit_simple` | `n4m.roles.SimplePLS` |
| [`pls_canonical`](models_pls_pls_canonical.md) | `models.pls.pls_canonical` | `n4m.roles.PLSCanonical` |
| [`pls_regression`](models_pls_pls_regression.md) | `models.pls.pls_regression` | `n4m.roles.PLSRegression` |
| [`local_ridge`](models_local_local_ridge.md) | `models.local.local_ridge` | `n4m.roles.LocalRidge` |
| [`lw_pls`](lw_pls.md) | `models.local.lw_pls` | `n4m.roles.LWPLS` |
| [`mixed_model`](models_mixed_mixed_model.md) | `models.mixed.mixed_model` | `n4m.roles.MixedModel` |
| [`exponential_pls`](models_specialized_exponential_pls.md) | `models.specialized.exponential_pls` | `n4m.roles.ExponentialPLS` |
| [`recursive_pls`](recursive_pls.md) | `models.specialized.recursive` | `n4m.roles.RecursivePLS` |
| [`ridge`](models_regularized_ridge.md) | `models.regularized.ridge` | `n4m.roles.Ridge` |
| [`ridge_pls`](ridge_pls.md) | `models.regularized.ridge_pls` | `n4m.roles.RidgePLS` |
| [`robust_pls`](robust_pls.md) | `models.regularized.robust_pls` | `n4m.roles.RobustPLS` |
| [`weighted_pls`](weighted_pls.md) | `models.regularized.weighted_pls` | `n4m.roles.WeightedPLS` |
| [`fused_sparse_pls`](fused_sparse_pls.md) | `models.sparse.fused_sparse_pls` | `n4m.roles.FusedSparsePLS` |
| [`group_sparse_pls`](group_sparse_pls.md) | `models.sparse.group_sparse_pls` | `n4m.roles.GroupSparsePLS` |
| [`sparse_simpls`](sparse_simpls.md) | `models.sparse.sparse_simpls` | `n4m.roles.SparseSIMPLS` |
| [`n_pls`](n_pls.md) | `models.specialized.tensor_pls` | `n4m.roles.NPLS` |
| [`pls_cox`](pls_cox.md) | `models.heads.pls_cox` | `n4m.roles.PLSCox` |

## feature_selection — variable selectors

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`correlation`](filter_correlation.md) | `filters.correlation` | `n4m.roles.CorrelationFilter` |
| [`variance`](filter_variance.md) | `filters.variance` | `n4m.roles.VarianceFilter` |
| [`ld_prune`](selection_genomic_ld_prune.md) | `selection.genomic.ld_prune` | `n4m.roles.LDPrune` |
| [`marker_qc`](selection_genomic_marker_qc.md) | `selection.genomic.marker_qc` | `n4m.roles.MarkerQC` |
| [`interval`](interval_generator.md) | `selection.interval` | `n4m.roles.IntervalGenerator` |
| [`variable_select`](variable_select_vip.md) | `selection.variable_select` | `n4m.roles.VariableSelect` |
| [`bipls`](bipls_select.md) | `selection.bipls` | `n4m.roles.BiPLS` |
| [`bve`](bve_select.md) | `selection.bve` | `n4m.roles.BVE` |
| [`cars`](cars_select.md) | `selection.cars` | `n4m.roles.CARS` |
| [`emcuve`](emcuve_select.md) | `selection.emcuve` | `n4m.roles.EMCUVE` |
| [`enpls_fs`](selection_enpls_fs.md) | `selection.enpls_fs` | `n4m.roles.EnplsFs` |
| [`ga`](ga_select.md) | `selection.ga` | `n4m.roles.GA` |
| [`interval_select`](interval_select.md) | `selection.interval_select` | `n4m.roles.IntervalSelect` |
| [`ipw`](ipw_select.md) | `selection.ipw` | `n4m.roles.IPW` |
| [`irf`](irf_select.md) | `selection.irf` | `n4m.roles.IRF` |
| [`iriv`](iriv_select.md) | `selection.iriv` | `n4m.roles.IRIV` |
| [`pso`](pso_select.md) | `selection.pso` | `n4m.roles.PSO` |
| [`random_frog`](random_frog_select.md) | `selection.random_frog` | `n4m.roles.RandomFrog` |
| [`randomization`](randomization_select.md) | `selection.randomization` | `n4m.roles.Randomization` |
| [`rep`](rep_select.md) | `selection.rep` | `n4m.roles.REP` |
| [`scars`](scars_select.md) | `selection.scars` | `n4m.roles.SCARS` |
| [`shaving`](shaving_select.md) | `selection.shaving` | `n4m.roles.Shaving` |
| [`sipls`](sipls_select.md) | `selection.sipls` | `n4m.roles.SiPLS` |
| [`spa`](spa_select.md) | `selection.spa` | `n4m.roles.SPA` |
| [`st`](st_select.md) | `selection.st` | `n4m.roles.ST` |
| [`stability`](stability_select.md) | `selection.stability` | `n4m.roles.Stability` |
| [`swpa_pls`](selection_swpa_pls.md) | `selection.swpa_pls` | `n4m.roles.SwpaPLS` |
| [`t2`](t2_select.md) | `selection.t2` | `n4m.roles.T2` |
| [`uve`](uve_select.md) | `selection.uve` | `n4m.roles.UVE` |
| [`vip_spa`](vip_spa_select.md) | `selection.vip_spa` | `n4m.roles.VIPSPA` |
| [`vissa`](vissa_select.md) | `selection.vissa` | `n4m.roles.VISSA` |
| [`wvc`](wvc_select.md) | `selection.wvc` | `n4m.roles.WVC` |
| [`wvc_threshold`](wvc_threshold_select.md) | `selection.wvc_threshold` | `n4m.roles.WVCThreshold` |

## model_selection — splitters, AOM search/campaign, sweep

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`calibration`](aom_pop_calibration.md) | `aom_pop.calibration` | `n4m.roles.AOMCalibration` |
| [`aom_chain_screen_refit`](aom_pop_aom_chain_screen_refit.md) | `aom_pop.aom_chain_screen_refit` | `n4m.roles.AomChainScreenRefit` |
| [`aom_staged_chain_campaign`](aom_staged_chain_campaign.md) | `aom_pop.aom_staged_chain_campaign` | `n4m.roles.AomStagedChainCampaign` |
| [`aom_chain_fixed_fit`](aom_pop_aom_chain_fixed_fit.md) | `aom_pop.aom_chain_fixed_fit` | `n4m.roles.AOMFixedCandidate` |
| [`aom_chain_ridge_pls`](aom_chain_ridge_pls.md) | `aom_pop.aom_chain_ridge_pls` | `n4m.roles.AOMChainRidgePLS` |
| [`aom_chain_scores`](aom_pop_aom_chain_scores.md) | `aom_pop.aom_chain_scores` | `n4m.roles.AomChainScores` |
| [`aom_chain_sweep`](aom_chain_sweep_run.md) | `aom_pop.aom_chain_sweep` | `n4m.roles.AOMChainSweep` |
| [`aom_pls`](aom_pls.md) | `aom_pop.aom_pls` | `n4m.roles.AOMPLS` |
| [`aom_pls_da`](aom_pop_aom_pls_da.md) | `aom_pop.aom_pls_da` | `n4m.roles.AOMPLSDA` |
| [`aom_preprocessing`](aom_preprocess.md) | `aom_pop.aom_preprocessing` | `n4m.roles.AOMPreprocessing` |
| [`aom_ridge_classifier`](aom_pop_aom_ridge_classifier.md) | `aom_pop.aom_ridge_classifier` | `n4m.roles.AOMRidgeClassifier` |
| [`aom_sweep`](aom_sweep_run.md) | `aom_pop.aom_sweep` | `n4m.roles.AOMSweep` |
| [`pop_pls`](pop_pls.md) | `aom_pop.pop_pls` | `n4m.roles.POPPLS` |
| [`ridge_global`](aom_ridge_global.md) | `aom_pop.ridge_global` | `n4m.roles.AOMRidgeGlobal` |
| [`robust_hpo`](aom_robust_hpo.md) | `aom_pop.robust_hpo` | `n4m.roles.AOMRobustHPO` |
| [`binned_strat_group_kfold`](split_binned_strat_group_kfold.md) | `splitters.binned_strat_group_kfold` | `n4m.roles.BinnedStratifiedGroupKFold` |
| [`data_twinning`](split_split_splitter.md) | `splitters.split_splitter` | `n4m.roles.SPlitSplitter` |
| [`kbins_stratified`](split_kbins_stratified.md) | `splitters.kbins_stratified` | `n4m.roles.KBinsStratified` |
| [`kennard_stone`](split_kennard_stone.md) | `splitters.kennard_stone` | `n4m.roles.KennardStone` |
| [`kmeans`](split_kmeans.md) | `splitters.kmeans` | `n4m.roles.KMeans` |
| [`spxy`](split_spxy.md) | `splitters.spxy` | `n4m.roles.SPXY` |
| [`spxy_fold`](split_spxy_fold.md) | `splitters.spxy_fold` | `n4m.roles.SPXYFold` |
| [`spxy_g_fold`](split_spxy_g_fold.md) | `splitters.spxy_g_fold` | `n4m.roles.SPXYGroupFold` |
| [`systematic_circular`](split_systematic_circular.md) | `splitters.systematic_circular` | `n4m.roles.SystematicCircular` |
| [`sweep`](utilities_sweep.md) | `utilities.sweep` | `n4m.roles.Sweep` |

## domain_adaptation — calibration transfer / standardization

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`di_pls`](di_pls.md) | `models.transfer.di_pls` | `n4m.roles.DIPLS` |
| [`transfer_choice`](utilities_transfer_choice.md) | `utilities.transfer_choice` | `n4m.roles.TransferChoice` |
| [`transfer_metrics`](utilities_transfer_metrics.md) | `utilities.transfer_metrics` | `n4m.roles.TransferMetrics` |
| [`epo`](pp_epo.md) | `preprocessing.orthogonalization.epo` | `n4m.roles.EPO` |
| [`direct_standardization`](pp_direct_standardization.md) | `preprocessing.transfer.direct_standardization` | `n4m.roles.DirectStandardization` |
| [`ds`](ds.md) | `models.transfer.ds` | `n4m.roles.DS` |
| [`pds`](pds.md) | `models.transfer.pds` | `n4m.roles.PDS` |
| [`piecewise_direct_standardization`](pp_piecewise_direct_standardization.md) | `preprocessing.transfer.piecewise_direct_standardization` | `n4m.roles.PiecewiseDirectStandardization` |
| [`robust_direct_standardization`](pp_robust_direct_standardization.md) | `preprocessing.transfer.robust_direct_standardization` | `n4m.roles.RobustDirectStandardization` |
| [`slope_bias`](pp_slope_bias.md) | `preprocessing.transfer.slope_bias` | `n4m.roles.SlopeBiasCorrection` |

## outlier_detection — sample-level screeners + Q/T²

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`composite`](filter_composite.md) | `filters.composite` | `n4m.roles.Composite` |
| [`high_leverage`](filter_leverage.md) | `filters.high_leverage` | `n4m.roles.HighLeverageFilter` |
| [`hotelling_t2`](utilities_hotelling_t2.md) | `utilities.hotelling_t2` | `n4m.roles.HotellingT2` |
| [`q_residuals`](utilities_q_residuals.md) | `utilities.q_residuals` | `n4m.roles.QResiduals` |
| [`spectral_quality`](filter_quality.md) | `filters.spectral_quality` | `n4m.roles.SpectralQualityFilter` |
| [`x_outlier`](filter_x_outlier.md) | `filters.x_outlier` | `n4m.roles.XOutlierFilter` |
| [`y_outlier`](filter_y_outlier.md) | `filters.y_outlier` | `n4m.roles.YOutlierFilter` |

## ensemble — bagging / boosting / stacking / AOM blenders

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`aom_operator_pls_stack`](aom_operator_pls_stack.md) | `aom_pop.operator_pls_stack` | `n4m.roles.AOMOperatorPLSStack` |
| [`aom_ridge_blender`](aom_ridge_blender.md) | `aom_pop.ridge_blender` | `n4m.roles.AOMRidgeBlender` |
| [`bagging_pls`](bagging_pls.md) | `models.ensembles.bagging_pls` | `n4m.roles.BaggingPLS` |
| [`boosting_pls`](boosting_pls.md) | `models.ensembles.boosting_pls` | `n4m.roles.BoostingPLS` |
| [`componentwise_boosting`](models_ensembles_componentwise_boosting.md) | `models.ensembles.componentwise_boosting` | `n4m.roles.ComponentwiseBoosting` |
| [`linear_ridge_grid`](aom_pop_linear_ridge_grid.md) | `aom_pop.linear_ridge_grid` | `n4m.roles.LinearRidgeGrid` |
| [`linear_ridge_stack`](aom_pop_linear_ridge_stack.md) | `aom_pop.linear_ridge_stack` | `n4m.ensemble.LinearRidgeStackRegressor` |
| [`linear_stack_compress`](aom_pop_linear_stack_compress.md) | `aom_pop.linear_stack_compress` | `n4m.roles.LinearStackCompress` |
| [`moment_stack`](models_ensembles_moment_stack.md) | `models.ensembles.moment_stack` | `n4m.ensemble.moment_stack` |
| [`random_subspace_pls`](random_subspace_pls.md) | `models.ensembles.random_subspace_pls` | `n4m.roles.RandomSubspacePLS` |

## compose — AOM operator superblocks

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`aom_pls_superblock`](aom_pls_superblock.md) | `aom_pop.aom_pls_superblock` | `n4m.roles.AOMPLSSuperblock` |
| [`aom_ridge_pls_superblock`](aom_ridge_pls_superblock.md) | `aom_pop.aom_ridge_pls_superblock` | `n4m.roles.AOMRidgePLSSuperblock` |
| [`ridge_active_superblock`](aom_ridge_active_superblock.md) | `aom_pop.ridge_active_superblock` | `n4m.roles.AOMRidgeActiveSuperblock` |
| [`ridge_mkl_superblock`](aom_ridge_mkl_superblock.md) | `aom_pop.ridge_mkl_superblock` | `n4m.roles.AOMRidgeMKLSuperblock` |
| [`ridge_superblock`](aom_ridge_superblock.md) | `aom_pop.ridge_superblock` | `n4m.roles.AOMRidgeSuperblock` |

## metrics — scoring + diagnostics

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`adjusted_rand_index`](diagnostics_adjusted_rand_index.md) | `diagnostics.adjusted_rand_index` | `n4m.roles.AdjustedRandIndex` |
| [`pls_diagnostics`](diagnostics_pls_diagnostics.md) | `diagnostics.pls_diagnostics` | `n4m.roles.PLSDiagnostics` |
| [`pls_monitoring`](pls_monitoring.md) | `diagnostics.pls_monitoring` | `n4m.roles.PLSMonitoring` |
| [`bh_adjust`](diagnostics_bh_adjust.md) | `diagnostics.bh_adjust` | `n4m.roles.BhAdjust` |
| [`holm_adjust`](diagnostics_holm_adjust.md) | `diagnostics.holm_adjust` | `n4m.roles.HolmAdjust` |
| [`factor_association`](diagnostics_preflight_factor_association.md) | `diagnostics.preflight_factor_association` | `n4m.roles.PreflightFactorAssociation` |
| [`noise_proxy`](diagnostics_preflight_noise_proxy.md) | `diagnostics.preflight_noise_proxy` | `n4m.roles.PreflightNoiseProxy` |
| [`pca`](diagnostics_preflight_pca.md) | `diagnostics.preflight_pca` | `n4m.roles.PreflightPCA` |
| [`qualification`](diagnostics_preflight_qualification.md) | `diagnostics.preflight_qualification` | `n4m.metrics.preflight.pca` |
| [`repeatability`](diagnostics_preflight_repeatability.md) | `diagnostics.preflight_repeatability` | `n4m.roles.PreflightRepeatability` |
| [`snv`](diagnostics_preflight_snv.md) | `diagnostics.preflight_snv` | `n4m.roles.PreflightSNV` |
| [`approximate_press`](approximate_press.md) | `diagnostics.approximate_press` | `n4m.roles.ApproximatePress` |
| [`classification_metrics`](diagnostics_classification_metrics.md) | `diagnostics.classification_metrics` | `n4m.roles.ClassificationMetrics` |
| [`one_se_rule`](one_se_rule.md) | `diagnostics.model_selection` | `n4m.roles.ModelSelection` |
| [`regression_metrics`](diagnostics_regression_metrics.md) | `diagnostics.regression_metrics` | `n4m.roles.RegressionMetrics` |
| [`correlation_test`](diagnostics_correlation_test.md) | `diagnostics.correlation_test` | `n4m.roles.CorrelationTest` |
| [`factor_association_exact`](diagnostics_factor_association_exact.md) | `diagnostics.factor_association_exact` | `n4m.roles.FactorAssociationExact` |

## decomposition — flexible PCA / SVD

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`flexible_pca`](pp_flex_pca.md) | `preprocessing.feature_selection.flexible_pca` | `n4m.roles.FlexiblePCA` |
| [`flexible_svd`](pp_flex_svd.md) | `preprocessing.feature_selection.flexible_svd` | `n4m.roles.FlexibleSVD` |
| [`spectral_descriptors`](preprocessing_feature_selection_spectral_descriptors.md) | `preprocessing.feature_selection.spectral_descriptors` | `n4m.roles.SpectralDescriptors` |
| [`spectral_encoding`](preprocessing_feature_selection_spectral_encoding.md) | `preprocessing.feature_selection.spectral_encoding` | `n4m.roles.SpectralEncoding` |
| [`umap`](preprocessing_feature_selection_umap.md) | `preprocessing.feature_selection.umap` | `n4m.roles.UMAP` |

## lowlevel — sufficient-statistics substrate

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`moments`](utilities_moments.md) | `utilities.moments` | `n4m.roles.Moments` |

## cluster

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`hdbscan`](diagnostics_hdbscan.md) | `diagnostics.hdbscan` | `n4m.roles.Hdbscan` |
| [`jaccard_matrix`](diagnostics_cluster_jaccard_matrix.md) | `diagnostics.cluster_jaccard_matrix` | `n4m.roles.ClusterJaccardMatrix` |

## component_analysis

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`fanova`](model_selection_fanova.md) | `model_selection.fanova` | `n4m.component_analysis.fanova` |
| [`mixed_effects`](model_selection_mixed_effects.md) | `model_selection.mixed_effects` | `n4m.component_analysis.mixed_effects` |
| [`normalize_loss`](model_selection_normalize_loss.md) | `model_selection.normalize_loss` | `n4m.roles.NormalizeLoss` |

## diagnostics

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`local_density`](diagnostics_local_density.md) | `diagnostics.local_density` | `n4m.roles.LocalDensity` |
| [`paired_distances`](diagnostics_paired_distances.md) | `diagnostics.paired_distances` | `n4m.roles.PairedDistances` |
| [`pca_reference_qc`](diagnostics_pca_reference_qc.md) | `diagnostics.pca_reference_qc` | `n4m.roles.PCAReferenceQc` |
| [`repetition_spread`](diagnostics_repetition_spread.md) | `diagnostics.repetition_spread` | `n4m.roles.RepetitionSpread` |
| [`spectral_events_qc`](diagnostics_spectral_events_qc.md) | `diagnostics.spectral_events_qc` | `n4m.roles.SpectralEventsQc` |
| [`spectral_noise_proxy`](diagnostics_spectral_noise_proxy.md) | `diagnostics.spectral_noise_proxy` | `n4m.roles.SpectralNoiseProxy` |
| [`spectral_population_events_qc`](diagnostics_spectral_population_events_qc.md) | `diagnostics.spectral_population_events_qc` | `n4m.roles.SpectralPopulationEventsQc` |
| [`spectral_reference_qc`](diagnostics_spectral_reference_qc.md) | `diagnostics.spectral_reference_qc` | `n4m.roles.SpectralReferenceQc` |
| [`panel_stability`](diagnostics_genomic_panel_stability.md) | `diagnostics.genomic.panel_stability` | `n4m.roles.PanelStability` |

## explain

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`linear_shap`](diagnostics_explain_linear_shap.md) | `diagnostics.explain.linear_shap` | `n4m.explain.linear_shap` |
| [`model_agnostic`](diagnostics_explain_model_agnostic.md) | `diagnostics.explain.model_agnostic` | `n4m.explain.explain` |
| [`tree_shap`](diagnostics_explain_tree_shap.md) | `diagnostics.explain.tree_shap` | `n4m.explain.tree_shap` |

## optimize

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`linear_sum_assignment`](diagnostics_linear_sum_assignment.md) | `diagnostics.linear_sum_assignment` | `n4m.roles.LinearSumAssignment` |

## ranking

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`paired_relative_gain`](model_selection_relative_gain.md) | `model_selection.relative_gain` | `n4m.roles.RelativeGain` |
| [`rank`](model_selection_ranking.md) | `model_selection.ranking` | `n4m.roles.Ranking` |

## stats

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`energy_distance`](diagnostics_energy_distance.md) | `diagnostics.energy_distance` | `n4m.roles.EnergyDistance` |
| [`group_means`](diagnostics_group_means.md) | `diagnostics.group_means` | `n4m.roles.GroupMeans` |
| [`model_comparison`](diagnostics_model_comparison.md) | `diagnostics.model_comparison` | `n4m.roles.ModelComparison` |
| [`paired_bootstrap`](diagnostics_paired_bootstrap.md) | `diagnostics.paired_bootstrap` | `n4m.roles.PairedBootstrap` |
| [`pca_monitor`](diagnostics_pca_monitor.md) | `diagnostics.pca_monitor` | `n4m.roles.PCAMonitor` |
| [`permanova`](diagnostics_permanova.md) | `diagnostics.permanova` | `n4m.roles.Permanova` |
| [`permdisp`](diagnostics_permdisp.md) | `diagnostics.permdisp` | `n4m.roles.Permdisp` |
| [`regression_scores`](diagnostics_regression_scores.md) | `diagnostics.regression_scores` | `n4m.roles.RegressionScores` |
| [`one_way_reml`](diagnostics_variance_components.md) | `diagnostics.variance_components` | `n4m.roles.VarianceComponents` |

## utilities

| Method | Catalogue ID | Python entry point |
|---|---|---|
| [`concentration_sampler`](utilities_concentration_sampler.md) | `utilities.concentration_sampler` | `n4m.roles.ConcentrationSampler` |
| [`finite_column_quantiles`](utilities_finite_column_quantiles.md) | `utilities.finite_column_quantiles` | `n4m.roles.FiniteColumnQuantiles` |
| [`ragged_summary`](utilities_ragged_summary.md) | `utilities.ragged_summary` | `n4m.roles.RaggedSummary` |
| [`target_sampler`](utilities_target_sampler.md) | `utilities.target_sampler` | `n4m.roles.TargetSampler` |
| [`candidate_rank`](utilities_genomic_candidate_rank.md) | `utilities.genomic.candidate_rank` | `n4m.roles.CandidateRank` |
| [`inbred_parents`](utilities_genomic_inbred_parents.md) | `utilities.genomic.inbred_parents` | `n4m.roles.InbredParents` |
| [`parent_probabilities`](utilities_genomic_parent_probabilities.md) | `utilities.genomic.parent_probabilities` | `n4m.roles.ParentProbabilities` |
| [`pedigree`](utilities_genomic_pedigree.md) | `utilities.genomic.pedigree` | `n4m.roles.Pedigree` |
| [`single_step`](utilities_genomic_single_step.md) | `utilities.genomic.single_step` | `n4m.roles.SingleStep` |

---

See the [benchmark overview](../benchmarks/overview.md) for how parity and timing are measured, and the [GitHub Pages dashboard](../landing/dashboard.md) for an interactive comparison of methods.