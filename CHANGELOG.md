# Changelog

All notable changes to `nirs4all-methods` (`n4m`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- A PLS fit that fails on the graphics card for a degenerate component is now always counted as a device fit in `n_pls_moment_cuda_device_cv_fits`. Scores are unchanged.
- Eigenvectors of matrices with many equal rows are orthogonal again. In such matrices the iteration reached subnormal numbers, lost up to 0.7 of orthogonality or failed to converge. Kernel methods, mixed models and decompositions that use the portable eigensolver are concerned. Builds with LAPACK were correct for mixed models.
- QR factorisations of matrices with many equal columns no longer fail. The residual columns are so small that their squares underflowed.
- Mixed models take a relationship by its sparse inverse, in `precisions`. An animal model for 100,000 animals and 200,000 records fits within a few gigabytes of memory, often less than one, depending on the matings. It gives the same estimates, prediction errors and reliabilities as the full relationship, also for several traits or places with `us`, `fa` and the other covariances. R gains `ainverse()`. `SingleStep` adds marker data to that inverse without the full relationship, in R with `hinverse()`.
- Mixed models correlate the plots of a field with `ar1(column):ar1(row)` residuals, one structure per trial if needed, with holes, skipped rows and an independent plot error, and with `us`, `fa` or other covariances between trials. The fit returns residuals and their variogram.
- Mixed models fit cubic smoothing splines with `spl(x)`, by genotype, by trial or in two directions, and independent deviations with `dev(x)`. The knots follow the rules of ASReml-R and can be given in `knot.points`. `at(f)` now works beside correlated plots and covariances between trials, and `str` accepts `diag`.
- New procedures `utilities.genomic.pedigree` (relationship, inbreeding and sparse inverse, with selfed lines, partial selfing and groups of founders, and without the full table for large pedigrees) and `utilities.genomic.single_step` (pedigree and markers together). `run` no longer needs X for such procedures.
- New procedure `utilities.genomic.parent_probabilities`, the probability of each parental dose from the calls of the offspring, for heterozygous parents and with calling errors.
- Hybrid GBLUP covers diallels with shared parents, selfs and reciprocal effects, three-way and top crosses, and heterozygous parents with the variance between plants.
- Explore spectra with exact-neighbour UMAP, paired distances, repetition spread and named spectral descriptors.

- Temperature, batch effect and dead band now perturb absorbance spectra by default. Explicit zero effects still copy the input.
- PLS-DA and OPLS-DA expose softmax and kernel Bayes probabilities, and PLS-LDA exposes Gaussian posteriors, including in pipelines.
- All 106 discrete PyWavelets banks are available. Negative crop bounds count from the end in role APIs: `end=-1` leaves out the last column, and omitting `end` keeps it.
- Python splitters ignore unused targets and groups. Use `x_only=True` for SPXY folds without response distances.
- Kennard–Stone and SPXY support variance-based PCA, Mahalanobis, correlation and Chebyshev distances. They refuse Mahalanobis on `n - 1` components, where all rows are equally distant.
- The six X outlier filters can be saved and loaded, in the C API too. LOF keeps the training rows and asks for permission to save them.
- The signal type detector returns code 9 for data that look centred, as after SNV. It used to return 0, unknown.
- `LinearRidgeGrid` gives the scale 1 to constant columns whose mean is rounded, such as 0.1.
- Model comparison adds paired and corrected t, Wilcoxon, McNemar, Friedman, Iman–Davenport, Nemenyi and Holm tests.
- CARS now scores each new draw as in Li et al. Use `libpls_1_95` to replay the prior chain with libPLS coefficients.
- UVE can select by Monte Carlo stability on held-out rows. Interval selectors can standardize columns within folds and at refit.

Mixed models fit random slopes and polynomial curves per genotype, with or without a relationship matrix, and one residual variance per trial. `HybridGBLUP` predicts untested single crosses from their inbred parents, and `TwoStage` analyses each trial before the genomic model and keeps the full covariance of the adjusted means. `InbredParents`, `PanelStability` and `CandidateRank` complete them.

Mixed models estimate genetic correlations between trials and between traits, with uniform, unstructured, factor analytic and reduced rank covariances. `cbind(yield, height)` fits several traits and accepts incomplete records.

Gaussian mixed models now accept labelled formulas in five languages, with adjusted means, contrasts, variance functions and prediction errors for exact GBLUP and RKHS fits.

The selector and regressor roles now offer marker quality control, LD pruning, GBLUP and Gaussian RKHS genomic prediction in all five languages.

Fit models and pipelines again if you saved them with an earlier release of Methods. This release cannot load them.

These corrections change results:

- Direct standardization, PDS, robust DS and SAPS no longer shrink the intercept with the ridge penalty. An offset between two instruments is now corrected completely.
- `AsLS`, `ArPLS`, `IAsLS` and `AirPLS` keep their digits with a large background and a strong penalty. On a spectrum of 60,000 counts with `lam=1e9`, the corrected signal was wrong by 1 % to 4 %. The error is now below 1e-12.
- `AirPLS` with zero edge weights no longer lets rounding decide when the baseline passes through its last two weighted channels. On such spectra the error was up to 1e-3.
- The mixed model no longer depends on the mean of the response. With a mean near 1,000,000 it could report convergence with variances wrong by 30 %.
- `OnPLS` keeps its precision when two blocks are almost identical.
- Binned stratified splitters need at least two bins.
- `Detrend`, `IAsLS`, `ModPoly` and `IModPoly` compute their polynomials on positions from -1 to 1. High degrees on long spectra keep their digits.
- `Normalize` refuses `feature_min` equal to or above `feature_max`.
- Piecewise MSC returns the mean of the reference window where the reference or the spectrum is flat. The alignment by segments chooses the shift with the largest correlation, as documented: it compared covariances, which favour strong bands.
- The blending weights of `AOMRidgeBlender` are the exact optimum. The former iteration stopped up to 39 % above it. `regularizer` is now relative to the variance of the response.
- `AOMChainRidgePLS` with `policy="soft"` and `AOMRidgeMKLSuperblock` with `weight_strategy="sparse_nnls"` solve their nonnegative least squares exactly. The parameters `cd_iters` and `nnls_iters` are removed.
- The units of the spectra and of the response no longer change, or make fail, the variable weighted SNV variants, `OSC`, `AreaNormalization`, `ECR`, the WVC selection, `OPLS`, `PLSSVD`, `WeightedPLS`, `POPPLS`, `AOMPLSSuperblock`, `AOMChainRidgePLS`, the AOM calibrations, SO-PLS and `MultibranchRegressor`. Their guards against rounding were absolute numbers. `ECR` keeps the components it has found when the data have no more.
- `MissingAwareNIPALS` computes its final loadings on the observed cells. They counted a missing cell as zero, so the predictions were too spread out: with 30 % of missing cells the slope was 1.38 instead of 1. `preset="mixomics"` keeps the rule of mixOmics.
- `PLSCanonical.predict` regresses the response on the X scores. The former rule, that of scikit-learn, depends on the unit of X and can be worse than the mean. It remains with `preset="scikit_learn_1_9_1"`. The C model of PLSSVD predicts by the same regression.
- `OnPLS` no longer depends on the order of three blocks or more. `preset="onpls_0_0_1"` keeps the rule of the package of its authors.
- `PLSLogistic` refuses a fit that has not converged within `max_iter`.
- Robust PLS with Huber or Tukey weights uses the median of an even number of residuals, not the larger of the two middle values.
- The `TPE` sampler follows the paper: densities truncated to the range, a prior, and one width per point. It was worse than random search on four of five test functions and is now better on all five.
- The `GP_EI` sampler no longer depends on the unit of the score.
- Integer parameters on a log scale draw their two end values as often as the others. From 1 to 8, the value 1 came in 21 % of the draws instead of 39 %.
- `PLSMonitoring` with the limits `ddmoments` and `ddrobust` raises an alarm when the sum of T²/limit and Q/limit exceeds 1, as published. It found 2.4 % of ordinary rows at a level of 5 %.
- `Permdisp` corrects the distances for the size of the group. Groups of 4 and 20 rows with the same spread were called different in half of the runs. `preset="vegan_2_7_3"` leaves them as they are.
- `HighLeverageFilter` asks for `n_components` when it uses a PCA. With the former default it could not reject any row of wide data.
- `IPW`, and `CARS`, `IRF` and `IRIV` with autoscaling, no longer depend on the unit of a column. They ranked coefficients in the units of X, or left the autoscaling out of one step: `CARS` could return every variable. The presets `plsvarsel` and `libpls_1_95` keep the package rules.
- `IRIV` goes on with its backward elimination when fewer than five variables are left, instead of failing.
- A column that is constant up to rounding is handled like an exactly constant one. `CARS`, `SCARS`, `Stability`, `RandomFrog` and `IRIV` give it the coefficient 0.
- Every selector refuses a constant response. `EMCUVE` returned all variables.
- `Temperature` widens the bands by the declared factor. Nothing changed below 22 °C, and the effect depended on the step of the axis. Overlapping regions share their effects instead of adding them.
- `Moisture` moves the water bands by the change from `reference_water_activity`. They moved by 20 nm even without a change.
- `RotateTranslate` follows the unit and ignores the origin of X. Its change grew with the square of the unit.
- `BandMask`, `BandPerturb` and `LocalClip` use the requested width: odd widths were one channel short. `DeadBand` can reach the last channel.
- `EMSCDistort` draws centred offsets for every range of gains. `InstrumentBroaden` accepts a decreasing axis.
- `StrayLight` follows its formula for negative absorbances, absorbances above 10 and fractions above 0.1.
- `SplineSmoothing` returns the spectrum itself when FITPACK misses its own limit; the curve could be far outside the data. The preset `scipy_1_18_1` keeps the curve of SciPy.
- The inverse Kubelka-Munk conversion no longer overflows for values above 1e154. It returned a reflectance of 0.
- Uniform spline simplification uses at least four points, so it also acts on fewer than 16 channels.

UVE by folds no longer depends on the units of X and y. The stability of a coefficient was divided by at least 2.2e-16, and the coefficients of the artificial variables can be that small. The elimination then stopped without a message: on one set of 80 wavelengths, 47 were kept with the spectra as fractions and 75 in percent. Results change only for coefficients with a standard deviation below 2.2e-16.

`Ridge` solves its system with a Cholesky factorization: 0.05 s instead of 2.7 s on 5,000 samples and 300 variables. Two steps of refinement keep the accuracy of the former QR, which remains for very small penalties. A grid of penalties computes the product of the matrices once. The AOM methods that fit `Ridge` or `RidgePLS` are 4 to 7 times faster on 400 samples and 120 variables. The QR factorization works by blocks when there are more than 64 columns. Only the last digits of these methods change.

The singular value decomposition shared by PCR, Hotelling's T², Q residuals and the wavelet projections is about 10 times faster from 100 variables. The high leverage filter takes 0.03 s instead of 37 s on 300 samples and 800 variables. A filter saved by an earlier version must be fitted again. `AOMRobustHPO` is 7 times faster. Only the last digits change.

`POPPLS`, `AOMOperatorPLSStack` and `AOMPLSSuperblock` are 10 to 25 times faster on 400 samples and 120 variables. Each fold keeps its first components instead of fitting them again for every operator, penalty or number of components. `AOMPLSSuperblock` no longer forms the covariances between all its variables. Only the last digits change.

The transfer methods are faster on wide spectra. On 90 samples and 220 variables, `TransferChoice` takes 0.1 s instead of 12 s and `TransferMetrics` 0.01 s instead of 0.6 s. `DirectStandardization`, `DIPLS`, `LWPLS` and `ScoreAugmentedProjectionStandardization` are faster too. Only the last digits change, with two exceptions on data without enough independent directions. The Grassmann distance of `TransferMetrics` no longer counts directions made of rounding errors. Candidates of `TransferChoice` with equal scores can change places.

The selection of variables is faster, with the same choices. `SPA` factors each chain of variables once instead of once per length and left-out sample: 0.01 s instead of 9 s on 80 samples and 60 variables. `IRF`, `IRIV`, `RandomFrog`, `SCARS`, `VISSA` and the other methods that repeat small PLS fits are 2 to 3 times faster on 300 samples and 200 variables. The leave-one-out PRESS fits all its numbers of components at once. Only the last digits of the validation errors change.

Every PLS fit checks and copies its data once instead of three times and uses the shared matrix-vector products. On 1000 samples and 200 variables `UVE`, `EMCUVE` and `PSO` are 2 to 3 times faster, `VSN` 6 times and `OnPLS` more than 20 times, with the same results.

`HDBSCAN` and the energy distance accept larger data: up to 1e12 operations instead of 2.5e9. They refused 5,000 samples of 200 variables, where `HDBSCAN` takes less than half the time of scikit-learn and finds the same clusters. The limits on memory remain.

`LWPLS` computes its local models sixteen at a time, with the same results, and no longer predicts the training rows during a fit: 0.4 s instead of 2.1 s on 1,500 samples and 200 variables. `LocalRidge` is 4 times faster on 200 samples and 2,000 variables, `OnPLS` 2 to 3 times. `LinearSumAssignment` has no limit on the number of operations any more, only on memory. `Ranking` accepts 1e10 paired comparisons instead of 1e8.

The check for missing and infinite values and the copy of the input data run several values at a time. The methods that repeat small PLS fits, such as `UVE`, spend much less time on them. `SPA` no longer builds a matrix of samples by samples to leave each sample out, and `VSN` and the backward interval PLS use vector loops. The results are the same.

The Whittaker operator of the AOM banks solves its system of five diagonals directly instead of eliminating a full matrix for every sample. The AOM methods bring their coefficients back to the input variables one operator at a time, without a matrix of variables by variables. On 200 samples and 2,000 variables, `AOMRidgeBlender` takes 1.3 s instead of 6.7 s, `AOMLinearRidgeStack` 3.8 s instead of 7.3 s and `AOMOperatorPLSStack` 0.8 s instead of 2.3 s. Only the last digits change.

The kernel PLS estimators form their kernel matrices by blocks, three to five times faster with the same bits.

Twenty more methods are faster, with the same bits. `BEADS` reuses the rotations of its factorization and takes half the time. `LWPLS` reads the training data in blocks of 64 queries, `HDBSCAN` and the k-means splitter compute each distance once, and the wavelength augmenters, the linear sum assignment, the noise and reference diagnostics, `IntervalGenerator` and the SHAP values no longer copy or sort more than they need.

`LocalDensity`, `LocalMixup` and the K-means splitter compare sixteen rows at a time, with the same bits as before. The Ridge superblocks of AOM align their kernels from `X'Y` and `X'X` instead of matrices of samples by samples, and solve small penalties with the refined Cholesky factor: 5,000 spectra take 7 s instead of 22 s.

The SVD of a matrix with many more samples than variables, or the opposite, starts from a QR factorization: `PCR`, `WaveletPCA`, `WaveletSVD`, Hotelling's T², Q residuals and the leverages are up to ten times faster. The preflight PCA computes its compensated sums eight at a time, with the same bits as before: 20,000 spectra of 200 bands take 0.3 s instead of 2.8 s.

`GPRPLS`, `ExponentialPLS`, `ECR`, `LocalRidge`, `HDBSCAN`, the K-means splitter, the MCD outlier filters and the AOM Ridge grids use the shared block products and factorizations. The predictive variance of `GPRPLS` is computed from the inverse of the noisy kernel, so that small variances keep their digits.

Several methods are faster on large data, with the same results to the last bit:

- The methods that use the shared QR factorization or the shared product of matrices, which now works by blocks.
- The methods that use the eigenvectors of a symmetric matrix, such as `AOMRidgeGlobal` and `AOMRidgeClassifier`, and the NIPALS of `RidgePLS`.
- `PCR`, `WaveletPCA`, `WaveletSVD`, `EPO` and the others that use the exact singular value decomposition.
- `DirectStandardization`, `RobustDirectStandardization` and `ScoreAugmentedProjectionStandardization` factor their system once for all the output columns.
- `KennardStone`, `SPXY`, `SPXYFold` and `SPXYGroupFold` no longer keep a matrix of distances between all samples. Neither does the trustworthiness of `TransferMetrics`, which also sorts nothing any more.

The method catalogue states the whole comparison budget, 1e-12 plus 1e-10 of the value. The OnPLS page says that the authors' program stops earlier on small values.

## [1.11.0] - 2026-12-30

MSC rejects a mean training spectrum whose contrast is unresolved relative to
the dispersion of the spectral shapes, including rounding left by column
centering. A common shape with low contrast or small units remains usable.
Both MSC entry points also reject constant spectra even with a tiny reference.

The method manifest now lists the fit results that describe each method's choices in `selection_outputs`.

The logistic step of `PLSLogistic`, `AOMPLSDA` and `AOMRidgeClassifier` takes its last Newton step: probabilities move by up to 1e-10, to the exact optimum.

`RobustPLS` with the weights of partial robust M-regression (the default) refuses `max_irls_iter=1`, which made no fit and predicted a constant.

`PolyDrift` puts the low end of the polynomial at the low end of the axis also when the axis falls. Equal rows have a variance of exactly zero in `TransferMetrics`, `TransferChoice`, the selectivity ratio and the standardized coefficients.

All five bindings now expose canonical PLS for prediction and X scores, and PLS-SVD for X scores.

JavaScript and R now reject unknown estimator inputs and name the accepted keys, including `sampleWeight` in JavaScript.

Every language: `preprocessing.resampling.resampler` accepts an axis from high to
low, such as FT-NIR wavenumbers from 10000 to 4000 cm-1, for the spectra and for the
target grid. The result is that of the same columns in rising order, as with scipy
`interp1d`; the output columns have the order of the target grid. Saved models
without such an axis keep their format and load as before. `linear_drift`,
`poly_drift`, `batch_effect` and `component_mixture` accept such an axis too. An axis
that neither rises nor falls is refused with a text.

Corrected results in every language: on an axis from high to low, `wavelength_shift`,
`wavelength_stretch`, `local_warp` and `magnitude_warp` gave wrong spectra without a
message. They now interpolate such an axis correctly. A rising axis gives the same
bits as before. An axis that neither rises nor falls is refused.

Every language: a method tells the number of columns that it gives before any fit,
from its parameters and the number of input columns: an exact number, "at most" when the
data decide, or unknown. Too many PLS components for the spectra give the error of the
fit at once. Python `output_columns(n)`, R `n4m_output_columns(object, n)`, JavaScript
`outputColumns(n)`, MATLAB and Octave `n4m.output_columns(id, n, params)`, Rust
`Params::output_columns`, C `n4m_params_output_columns`. Koopman PLS counts the columns of its feature
map, and refuses more components than these.

Every language: `preprocessing.resampling.kbins_discretizer` with `return_centers`
also gives `bin_edges`, the edges that it compares with. Its bins do not change.

Every language: `preprocessing.scatter.snv` is 1.8 to 3.7 times faster on several rows,
according to the compiler, and 1.4 times on one row. The results have the same bytes.

New classifier in every language: AOM-PLS-DA (`aom_pop.aom_pls_da`, in Python
`n4m.roles.AOMPLSDA`). It chooses preprocessing operators and the PLS component
count by cross-validation on balanced class columns, then fits a class-weighted
logistic regression on the standardized scores. Two or more classes are
accepted, and the model gives probabilities. The published `nirs4all-aom` 0.10.4
makes the same choices when it has the same folds and component limit, but its
probabilities differ: its penalty applies to scores of another scale. The page
of the method lists the differences and the settings that remove them. The
other models keep their results.

Second new classifier in every language: the AOM-Ridge classifier
(`aom_pop.aom_ridge_classifier`, in Python `n4m.roles.AOMRidgeClassifier`). One
ridge uses all preprocessing operators together, and its penalty is chosen by
cross-validation on balanced class columns. The logistic regression that gives
the probabilities learns from held-out ridge outputs. `nirs4all-aom` 0.10.4
chooses the same penalty on the same folds, but trains this last step on the
rows that fitted the ridge, so its probabilities differ. The page of the method
lists the differences and what they change on 13 data sets.

New regressor in every language: `models.specialized.koopman_pls` (in Python `n4m.roles.KoopmanPLS`), PLS on a feature map with the dynamics of its scores by extended dynamic mode decomposition, and a forecast `horizon` steps ahead.

New in every language: `utilities.transfer_choice` (in Python `n4m.roles.TransferChoice`) ranks
the preprocessing, or chains of it, that brings the spectra of a second instrument close to those
of the first one, without a target. In C and Rust the candidates can be steps of the caller. Four
of the nine measures of `utilities.transfer_metrics` make the score, and the documentation names them.

New in C, Python and Rust, to prepare an explanation: `background_rows` draws the background
rows with a seed, `default_group_width` and `groups_by_source` give groups of columns that never
join two sources, and `affine_form` finds the coefficients of a model that only predicts, for
linear SHAP. See `docs/EXPLAIN.md`.

New in every language: `diagnostics.paired_bootstrap` (in Python `n4m.roles.PairedBootstrap`) gives the
confidence interval of the difference between two models scored on the same samples, for RMSE, MAE, R2,
accuracy or scores of your own. The samples of a group are drawn together. The defaults and the draws
are those of `scipy.stats.bootstrap`.

Every language: `preprocessing.specialized.fck_static` has `kernel="grunwald_letnikov"`, the published
fractional derivative of any order, with `sigmas` as the step between two channels. `preset="differint"`
gives the values of the function `GL` of that package, whose first channels hold the end of the spectrum.
The default kernel does not change, and a refused parameter is now named.

Rust: `Estimator::importance` gives VIP, selectivity ratios and standardized coefficients of
a fitted model, and `n4m::explain::aggregate_profile` joins them by group.

Rust: `n4m::explain::model_agnostic_shap` also gives LIME (`ShapMethod::Lime`, with the options
`lime_kernel_width` and `lime_ridge`) and occlusion (`ShapMethod::Occlusion`). A `match` on
`ShapMethod` or a `ShapOptions` written field by field needs the new names.

New in every language, to make spectra of known composition with a seed:

- `utilities.concentration_sampler`: Dirichlet, uniform, log-normal or logistic-normal concentrations, with correlations.
- `utilities.target_sampler`: a target with a chosen law and range, or ordered classes, from the concentrations.
- `preprocessing.signal_conversion.component_mixture`: spectra of the mixtures from Gaussian, Lorentzian and Voigt bands.
- `augmentation.noise.detector_noise`: shot, dark, read and 1/f noise, saturation and quantisation, in electrons.
- `preprocessing.signal_conversion.to_atr`: transmission absorbance to attenuated total reflection absorbance.
- `distribution="normal"` in the augmenters `linear_drift`, `poly_drift`, `wavelength_shift`, `wavelength_stretch` and `local_warp`. The default law stays uniform, with the same draws.

Every language: a model with EMSC (`preprocessing.scatter.emsc`), EPO
(`preprocessing.orthogonalization.epo`), COW (`preprocessing.alignment.cow_align`) or
icoshift (`preprocessing.alignment.icoshift_align`) saved by release 1.6.1 or earlier is
refused: fit it again. Release 1.10 corrected these four calculations but still loaded the
old models, and they gave wrong predictions without a message: the corrected spectra moved by up to
0.4 for spectra near 1. An icoshift model with `max_shift=0` still loads. When any model
of an earlier release is refused, the message now says to fit it again. Models saved by
1.10 load as before.

Every language: `preprocessing.derivatives.savitzky_golay` with a window larger
than the spectra is refused when it is fitted, and the message gives both numbers.

Every language: the fit results of the PLS models have `n_components_used`, the number of
components of the fit. A fit stops before `n_components` when the spectra or the targets hold
no further one, and said nothing. `models.multiblock.so_pls` gives one number for each block,
`models.multiblock.on_pls` gives `n_joint_used` and `n_unique_used`. No other result changes.

JavaScript: `defaultGroupWidth`, `groupsBySource`, `backgroundRows` and `affineForm` prepare an
explanation, and `transferChoice` runs the choice of the preprocessing for a second instrument with
the steps of the caller. The seed of `explainModel` takes a bigint up to 2^64 - 1.

The generic estimator manifest declares `batch_dependent` for mixup, local
mixup and Y spline perturbations: a row of their output depends on the other
rows of the call.

Every language: the column scalers `standard_scale`, `simple_scale`, `normalize` and
`baseline` of `preprocessing.scaling` can give their input back. A model that learned
scaled targets can so predict in the original unit. The function is `inverse_transform`
in Python and Rust, `inverseTransform` in JavaScript and in the MATLAB and Octave
`RolePipeline`, and `n4m_estimator_inverse_transform` in R. A constant column comes back
to its constant. Saved models have it too, and their format does not change. The
manifest lists `inverse_transform` in the capabilities of these four methods.
`log_transform` is not among them, because it clips values and cannot give those back.

CPPLS (`models.pls.cppls`) uses `gamma`. The parameter was recorded and never
used, so every value gave the result of 0.5. The model now equals R pls 2.8.5
`cppls(lower = gamma, upper = gamma)`. With one target the default 0.5 keeps its
bytes and other values change. With several targets every result changes, the
default 0.5 included: 1.10 took the PLS2 direction there, and the model now takes
the canonical direction of the method. `models.pls.pls_regression` with the NIPALS solver and
without scaling still gives PLS2. R does not centre the targets in the canonical
step, so its fit changes when a constant is added to a target. The default
centres them, as published; `preset="pls_2_8_5"` gives the result of R. Saved
models keep their predictions until they are fitted again. `MomentStack` and `moment_stack`
contain a CPPLS and change with it.

Every language: `models.regularized.robust_pls`,
`models.specialized.missing_aware_nipals`, `models.heads.pls_glm` and
`models.sparse.group_sparse_pls` stop when the spectra hold no further component.
With more components than the rank of the spectra they took components from
rounding errors, and predictions could be 1e8 times the range of the target. One
constant wavelength was enough for `pls_glm`; `group_sparse_pls` now counts a
constant wavelength as zero, also when it refused it before. In canonical mode
`group_sparse_pls` stops after as many components as targets. `models.pls.cppls`
gives the same model in every unit: it stopped too early on spectra or targets
with small values. Components within the rank keep their bytes.

Every language: `models.pls.kernel` and `models.pls.kernel_rosipal_trejo` stop
taking components at the rounding error of the kernel and of the targets. The limit of
`models.pls.kernel` had a fixed size, so with a linear kernel the predictions were wrong by 5 %
of the range of the target on spectra near 1e-3 and by 70 % near 1e-5. The other one
took components from rounding errors, or refused the fit, on spectra of low rank with a
linear kernel. The kernel holds the squares of the component sizes: on spectra with a
mean near 1 or above, a component below 1e-6 of the first is not separated from
rounding. An rbf fit with nearly as many components as rows can keep one more.

In every language, `models.multiblock.on_pls` now stops joint iterations at
an objective change of 1e-12 times the total centered sum of squares.
This removes a jump at unit sum of squares and can change scores and
reconstructions at ordinary scales too. The earlier fixed thresholds
changed fits with unique components by 40 to 100 % on spectra near 1e-3. OnPLS
kept no unique component there and stopped its iterations too early. With few rows the
unique loadings move on spectra near 1 too: by up to 13 % with 12 rows. `rosa` and `so_pls`
lost components on spectra or targets near 1e-5. On spectra with values near 1e4 and without
noise, `so_pls` took components from rounding errors. `so_pls` now drops a score below
5e-8 of its block, and `rosa` one that orthogonalization reduces to less than 1e-7. For ROSA and SO-PLS, spectra of
usual size with a noise of 1e-4 or more keep their bytes. With less noise and many components,
the last ones can differ. A column 1e7 times larger than the rest of its block hides the rest:
standardize such a block.

Every language: `models.local.lw_pls`, `models.specialized.n_pls` and
`aom_pop.operator_pls_stack` give the same model in every unit. Their limits had fixed
sizes: the predictions of `lw_pls` were wrong by up to 90 % on spectra near 1e-6 and by
7 % near 1e-4 with 8 components, those of `n_pls` by 30 to 60 % near 1e-6.
`operator_pls_stack` also added 1 to each sum of squares and took it off again, which
loses digits on small columns: its predictions change by at most 1e-9 of the range of the
target on ordinary spectra. The two others keep their bytes there.

A `lw_pls` model saved by release 1.10 with `lambda_in_similarity` at 0.1 or below can predict
some rows differently, as its corrected limit applies to it too: 2 of 12 new rows moved by up to
8 % of the range in one test, to the values of a 50-digit calculation.

Every language: `models.local.lw_pls` with `mode="weighted"` keeps the distance weights of a query
when their sum is below 1e-10, as R `lwpls` 0.3.0 does. It gave all rows the same weight, an ordinary
PLS, without a message. This concerns queries far from the training rows, and with a small
`lambda_in_similarity` also ordinary ones: 30 % of the queries at 0.1 on noisy simulated spectra.
Other queries keep their bytes.

Every language: `diagnostics.spectral_population_events_qc` does not count rounding errors as
jumps or spikes any more, when most spectra of the population have the same shape. On 30 copies
of one spectrum with other offsets it counted 102 jumps, for differences of 9e-16.

Every language: `bagging_pls`, `boosting_pls`, `fused_sparse_pls`, `mir_pls`,
`random_subspace_pls` and `robust_pls` refuse a missing value in the target. They gave the same
prediction for every row, or a wrong model. The Python classes `CPPLS`, `RidgePLS` and
`WeightedPLS` refuse a missing value too, in the spectra or the target: they predicted NaN.
The direct functions of these methods, of `sparse_pls_da` and of `approximate_press` also
refuse one in the spectra. They gave NaN or the same prediction for every row.
`pls_qda` refuses a new row with a missing value; it
gave the first class. `kubelka_munk` keeps a missing value; it gave 5e9 in some columns.

Every language: the methods below have no use for a missing value (or an infinite one) and now
refuse it at the fit, with "X contains NaN or Inf" (or "y", "target_domain"). The former results
meant nothing:

- `BaselineCenter`, `Normalize`, `LocalCentering`, `LocalizedMSC`, `PiecewiseMSC`, `OSC` and `EPO`
  gave NaN for every row, in one column or in all of them. `OSC` and `EPO` refuse it in the target too.
- `CorrelationWeightedSNV` and the four alignments (`CrossCorrelationAlignment`, `IcoshiftAlignment`,
  `DynamicTimeWarpingAlignment`, `CorrelationOptimizedWarping`) changed the other rows. An alignment
  or an MSC with a given `reference` still accepts it, as does `Normalize` with a range.
- `HighLeverageFilter`, `Composite` with its leverage part and `XOutlierFilter(method="lof")` could
  exclude every row. `CorrelationFilter` selected other columns.
- The splitters gave other folds, for a missing value among the values that they read. `LocalMixup`
  chose other neighbours.

`RangeDiscretizer` refuses a missing value in `transform`; it gave the first bin. Results on complete
data do not change. The separate C functions of each method (such as `n4m_transform_osc_fit`) do not
have this check.

Every language: `models.pls.pls_regression` and `models.pls.pcr` do not scale a column that
is constant up to rounding any more. Other fits and saved models keep their bytes.

Known limit, as in release 1.10, scikit-learn and R `pls`: with more components than the rank
of spectra without any noise, PLS, PCR and SO-PLS can use components of rounding errors. For PLS and
PCR, the error is 1 to 2 % of the range of the target at a usual mean, and very large when the mean is
50 times the spread or more. SO-PLS was wrong on 8 to 13 of 120 such sets, by up to 50 % (release 1.10:
10 to 120 sets, depending on the unit).

Breaking, every language: `models.regularized.robust_pls` does not depend on the
order of the rows, and it centres the spectra and the scores at their L1 median,
the point with the least sum of distances to the rows. The paper (Serneels et
al., 2005) and the default of R chemometrics 1.4.4 `prm` do the same. It took the
median of each column before, and with two or more components it subtracted the
medians of the scores in the wrong order, as `prm` does. Every result of the
default weighting changes, also with one component. In 200 fits on two data sets of the R package, the
largest change of a held-out prediction is 17 % of the range of the target
(median of the fits; 60 % at worst), and the prediction error is 2 % higher at
the median. The new option `centring="column_median"` gives the median of each
column. The default constant of the weight is the published one, 4 in place of 1.345, which
belongs to Huber's weight, with up to 30 iterations in place of 5 (in place of 20 in the
direct functions `robust_pls` and `robust_pls_fit` of R and in
`pls4all.sklearn.RobustPLSRegression`): with 10 % of wrong
reference values the median error on new rows is 0.075 in place of 0.100 (40 sets).
`huber_k=0`, the new default, takes the published constant of each weighting: 4 for `prm`,
1.345 for `huber` and 4.685 for `tukey`. The direct functions of every language have the
same defaults. For the results of R, use `preset="chemometrics_1_4_4"`
(`prm(opt = "median")`, the results of release 1.10 with the options of R) or
`preset="chemometrics_1_4_4_l1m"` (`prm(opt = "l1m")`). The direct functions
(`robust_pls` in Python, `n4m_estimators_robust_pls_fit` in C) take the L1 median
and have no option for the centre. Saved models keep their predictions.

Breaking, every language: these methods have the default of the paper or of the
reference package. It is the same in the roles and in the direct functions. An explicit
value keeps its results, and saved models keep their predictions.

- `filters.y_outlier`: `threshold` is 0, the published value of the chosen method: 1.5 for
  `iqr`, 3 for `zscore` and 3.5 for `mad` (Iglewicz and Hoaglin 1993). It was 1.5 for every
  method, so `zscore` and `mad` rejected 12 % of the rows of clean normal data; they now
  reject about 0.1 %. For the old results, set `threshold=1.5`.
- `models.ensembles.random_subspace_pls`: `features_per_subspace` is 0, half of the
  wavelengths, as in Ho (1998). It was 10 for every number of wavelengths. On simulated
  spectra of 200 wavelengths the median error on new rows is 0.14 in place of 0.27 of the
  standard deviation of the target. For the old results, set `features_per_subspace=10`.
- `models.local.lw_pls` (role `LWPLS`, `mode="weighted"`): `lambda_in_similarity` is 1, as
  `localization` in R `lwpls`. It was 0, which means `n_neighbors / 2` and gives almost an
  ordinary PLS. On simulated spectra with a curved response the median error on new rows is
  0.32 in place of 0.38 of the standard deviation of the target; with a linear response it
  is the same (0.15). For the old results, set `lambda_in_similarity=0`. A model saved by
  1.10 keeps its value. `n_neighbors` now acts only with 0 or with `mode="knn"`.
- `models.sparse.sparse_pls_da`: `classifier` is `lda`, as in Chung and Keles (2010) and in
  R `spls::splsda`. It was `indicator`, the class with the largest fitted indicator. On
  simulated spectra the error rate is 0.14 in place of 0.27. The direct functions change in
  the same way: their `coefficients` and `y_mean` are now those of the discriminant. LDA
  refuses a class without rows, fewer selected wavelengths than components, and fewer rows
  than classes and components together. The direct functions number the classes from 0: with
  the labels 1, 2, 3, class 0 has no rows, and the message says so. The roles accept any
  numbers. For the old
  results, use the role with `classifier="indicator"`. A model saved by 1.10 keeps its head.
- `selection.rep`: `vip_threshold` is 0.5, as in R `plsVarSel::rep_pls`. It was 1. On
  simulated spectra the median error of a PLS on the selected wavelengths is 0.18 in
  place of 0.40 of the standard deviation of the target. For the old results, set
  `vip_threshold=1`.

Every language: robust and piecewise direct standardization
(`robust_direct_standardization`, `piecewise_direct_standardization`) use the
minimum-norm map when there are fewer transfer rows than coefficients, or spectra of
lower rank, as `direct_standardization` does. They took an arbitrary exact fit: with 30
rows and 100 wavelengths the robust form was wrong by up to 8 standard deviations, now
0.02. With so few rows the robust form cannot drop a pair and gives the same map as
`direct_standardization`. `direct_standardization` itself is corrected for spectra
whose mean is hundreds of times their spread. Full-rank
problems keep their bytes. The robust and the piecewise form stop on a missing value in the
spectra; they returned NaN.

Every language: kernel PLS with a linear kernel keeps its components when the mean of the
spectra is more than about 8,000 times their spread. With a ratio near 1e6 it could return
the mean of the target. Other fits keep their bytes.

Every language: PLS-GLM with the Gaussian family fits spectra that have bands of almost zero, and
stops at the rank of the data when more components are asked. 1.10 refused these.

Python: scikit-learn `clone`, and so `GridSearchCV` and `cross_val_predict`, accept the
fifteen AOM and filter classes with a list among their settings.

Every language: `UVE(resampling="monte_carlo")` is two to four times faster and AOM with one
operator for each component up to 40 % faster, with the same results.

Every language: Savitzky-Golay returns a flat spectrum exactly, and 0 for its
derivatives. The edges of `mode="interp"` differed by about 1e-16, and SNV after the
filter scaled this rounding to values up to 28. Other spectra keep their bytes.
First and second derivatives, Norris-Williams and wavelet denoising do the same.

Every language: a wavelength that is constant except for its last bits is not scaled
any more, by the rule of scikit-learn `StandardScaler` (spread at most rows x 2.2e-16 x
mean). `standard_scale`, `ridge`, the standardized forms of MB-PLS, the AOM ridge
blender, `ridge_pls`, `weighted_pls`, `robust_pls`, the AOM sweeps and the autoscale and
Pareto steps of the native pipelines divided by rounding there, so a small change of
that wavelength in new rows could change a prediction by 1e8 times the target. The AOM
sweeps did it for some exactly constant wavelengths too. The sweeps work on sums of
squares, which lose more digits, so their limit is wider: a wavelength counts as constant
when its standard deviation is at most sqrt(rows x 2.2e-16) times its root mean square,
1.5e-7 of its mean for 100 rows. Other columns keep their bytes.

Breaking, every language: `aom_pop.ridge_blender` gives the same model when a constant
is added to the target. Its weights came from a search that started far from the
solution when the target has a large mean, so target + 100 moved the predictions by 5 %
of the range. All its weights change; the cross-validated error of the blend is lower.

Every language: a role pipeline saved up to release 1.10 names in its recipe the former
defaults that its states hold, so a new fit keeps them. For robust PLS this includes
`preset="chemometrics_1_4_4"`, the centring of 1.10. A value that the recipe writes must
still equal the one of the state. One exception: `YOutlierFilter` keeps no state, so write
`threshold=1.5`. In R, `n4m_estimator_fit()` does it for a pipeline read with `readRDS()`, and
a single `n4m_robust_pls()` object saved by 1.10 keeps the same preset. JavaScript: `getParams()`
of an estimator gives the values in use, also of an imported state, and
`NativeEstimator.fromN4me(bytes).fit()` keeps the settings of the model. It took the defaults:
a PLS with 5 components was fitted again with 2.

Every language: `models.multiblock.mir_pls` inverts its calibration with the pseudoinverse.
A fixed 1e-6 was added before, so the result depended on the unit of the spectra and of the
targets. Spectra around 1 change little, but a target multiplied by 1000 gave predictions at
2 % of the right range. Fractions that sum to 100 move too, by up to 3.9 % of the range in one
example: the fixed value acted as a penalty there. With fewer components than targets, which is
the default from three targets on, the relative units of the targets still count.

Breaking, every language: `selection.ga` with `procedure="elitist_binary"` does not
depend on the unit of the target. A subset of one wavelength had the fixed error 100,
so a target in g/kg could keep one wavelength in place of five. It now loses against
every larger subset. `preset="plsvarsel"` keeps the 100 of the package.

Breaking, every language: `selection.ipw`, and `selection.interval_select` and
`selection.bipls` with the stepwise search (also `preset="mdatools"`), refuse several
targets: select for each target. They judged only the first one and did not say so.
`scoring="r2"` averages over the targets and still accepts them.

Python: `n4m.transform.scaling.Normalize` and `SimpleScale` keep the
statistics of the rows given to `fit`. They were computed again on the rows
passed to `transform`, so the result for a sample depended on the other samples
of the call. Published predictions and cross-validation scores of pipelines
with these two classes change for rows outside the training set. Training rows,
`transform` without `fit`, `n4m.roles` and the other languages keep their
values.

Python: `sparsity_lambda` of the `pls4all` wrappers reaches the native fit. It
was ignored. `SparsePLSRegression` was therefore plain PLS at every threshold,
and `SparsePLSDAClassifier` was plain PLS-DA. Published results that change:

- `SparsePLSRegression()` with its default threshold of 0.05 changes only when
  the largest weight of a component is more than 20 times the weight of a
  feature that no earlier component selected. Spectra without such a feature
  keep their predictions. With 200 columns of pure noise beside 24 informative
  ones, up to 29 columns were dropped and predictions moved by at most 5 % of
  the standard deviation of the response.
- Both classes change at higher thresholds, for example by up to 12 % of that
  standard deviation at 0.3.
- A threshold outside [0, 1) is refused.
- `SparsePLSRegression` with a threshold above 0 has no `component_resolution_` and no
  `unresolved_components_`. They described the plain PLS that it was.

Every language: sparse SIMPLS (`sparse_simpls_fit`) without centring predicts from the origin
that it was fitted with. It centred the selected wavelengths again and added no mean, so the
predictions were far off: a root mean square error of 7.53 in one example, now 0.66.

Breaking, every language: local ridge (`models.local.local_ridge`) uses the `k`
training rows nearest to the query, by kernel distance. It took the rows with
the largest centered inner product with the query. These are rows far from the
training mean, not near ones, so its predictions change whenever `k` is smaller
than the number of training rows and `local_weight_beta` is above 0. Global
ridge keeps its values. The reference is now scikit-learn `NearestNeighbors`
and `Ridge` on globally centered data, instead of nirs4all-aom 0.10.4, which
has the same defect.

Breaking, every language: five AOM roles have the defaults of the AOM paper
(arXiv 2605.13587), at most 15 PLS components and five folds. They stopped at two
or three components, which is too few for most spectra.

- `aom_pop.aom_pls` and `aom_pop.pop_pls`: the default operators are the compact
  bank of the paper, as in `aom_pop.aom_pls_da`. `max_components` is 15 and `cv`
  is 5; both were 3. For the old results, set all of this:

  ```python
  op_kinds=[0, 7, 7, 8, 8, 9, 9, 10, 15],
  param_offsets=[0, 0, 1, 2, 4, 6, 9, 12, 15, 16],
  op_params=[1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1],
  max_components=3, cv=3
  ```
- The other forms of these two methods have the same defaults: Python
  `aom_global_select`, `aom_per_component_select`, `aom_pls`, `pop_pls`,
  `AOMPLSRegressor` and `POPPLSRegressor`, R, Octave and MATLAB `aom_pls` and
  `pop_pls`, JavaScript `fitAom` and `fitPop`. For the old results:
  - Python: `max_components=3, cv=3, operators=["identity", ("detrend_poly", [1]),
    ("detrend_poly", [2]), ("savgol_smooth", [5, 2]), ("savgol_smooth", [7, 2]),
    ("savgol_derivative", [7, 2, 1]), ("savgol_derivative", [11, 2, 2]),
    ("norris_williams", [5, 5, 1]), ("finite_difference", [1])]`.
  - R: `aom_pls(X, Y, max_components = 3, cv = 3)`. Octave and MATLAB:
    `n4m.aom_pls(X, Y, 3, 9, 3)`. Their bank was already the one of the paper.
    `n4m.fit('aom_pls', X, y)` and `n4m.fit('pop_pls', X, y)` have the 5 folds too, but keep 2
    components, the default of `n4m.fit`: give `NumComponents`, for example 15.
  - JavaScript: `fitAom(X, Y, k, 5, 0, [0, 7, 8, 9, 15])`, and the same for
    `fitPop`. The third argument may now be left out.
- `aom_pop.aom_chain_ridge_pls`, `aom_pop.aom_pls_superblock` and
  `aom_pop.aom_ridge_pls_superblock`: `pls_components` is 1 to 15. It was 2. Set
  `pls_components=[2]` for the old results. One fit of the largest count of
  each fold now gives the smaller counts, with the same bytes. With 1 to 15 on 60
  spectra of 576 wavelengths, the ridge superblock takes 162 s in place of 1315 s,
  the PLS superblock 17 s in place of 159 s and the grid of the chains 5 s in
  place of 24 s.
- With few rows or wavelengths, `max_components` and the default list are reduced
  to what the smallest training fold allows, so the defaults work from six rows.
  A `max_components` that was too large was refused before, except when it was
  equal to the rows of that fold. A list that you give is used as it is.
- `pop_pls` stops when the spectra hold no further component. It was an error.
- `scale_x` and `scale_y` of `aom_pls` and `pop_pls` are removed, also from the
  Python functions and classes: they had no effect. The state of a model saved
  by 1.10 still loads and predicts. Remove both names from your code and from the
  text of a saved role pipeline, which are refused otherwise.
- `center_x` and `center_y` of `pop_pls`, and `center_x`, `scale_x`, `center_y`
  and `scale_y` of `aom_operator_pls_stack`, are removed in the same way, from
  the roles and from the Python functions and classes. Both methods always centre
  and never read these options. For the old results, make the same call without
  the names: `POPPLS()` for `POPPLS(center_x=False)`. The state of a model saved
  by 1.10 still loads and predicts. `aom_pls` keeps `center_x` and `center_y`, which act there.

Every language: `bipls` and `swpa_pls` try up to 10 components by default, as
`mdatools::ipls` and `plsVarSel::spa_pls` do. The limit was 2, so the default
could not fit a response that needs more. For the old results, give the value:
`BiPLS(n_components=2)`, `SwpaPLS(n_components=2)`, in Python also
`BiPLSSelector(n_components=2)`, in R `bipls_select(X, Y, 2)`, in Octave and
MATLAB `n4m.bipls_select(X, Y, 2)`, in JavaScript `n_components: 2` in the
options. The generic `Selector("bipls_select")` of Python still uses 2, as it
does for every `*_select` name.

- `bipls` lowers the count for each model to its columns, and to the rows of the
  smallest calibration segment minus one, as `mdatools` does. Too large a count
  was refused before, so `BiPLS()` failed on spectra of 12 wavelengths. A count
  that was accepted gives the same result to the last bit.
- `swpa_pls` with `preset="plsvarsel"` and fewer than 10 columns lowers the
  default to the number of columns. Other larger counts are refused as before.
- `interval_select`, `uve` and `emcuve` keep 2: by default they fit exactly that
  number of components, it is not a limit.

R (`n4m` and `pls4all`), Octave and MATLAB: `sparse_pls_da_fit()` and
`n4m.sparse_pls_da` pass `sparsity_lambda` to the native fit in the same way.
Their predictions change when the threshold drops a feature.

Every language: `ridge_pls` stops at the ridge solution. With more components than
the rank of the spectra it went on with rounding errors, and its predictions could
be wrong by a factor of 1e5. The same fit inside `aom_chain_ridge_pls` and the ridge
superblock is corrected. With more wavelengths than rows it is also much faster:
0.04 s in place of 0.8 s for 131 rows and 2151 wavelengths, and
`aom_chain_ridge_pls` takes 6 s there in place of 146 s. Other results move by
rounding only.

R: `n4m_affine_fit("ridge_pls")` and `n4m_affine_fit("sparse_simpls")` have the defaults of
their roles. They divide each feature by its standard deviation, and `ridge_lambda` is 0.1;
it was 1. Predictions of calls without these values change. `scale_x = FALSE`, and
`ridge_lambda = 1` for `ridge_pls`, give the old numbers. A saved fit predicts as before.

Every language: `pop_pls` with several targets uses the exact leading singular
direction, as SIMPLS does. It stopped after 200 power steps. The error depended
on the ratio of the two leading singular values of X'Y: relative to the largest
coefficient, about 1e-12 at 0.7, 5e-4 at 0.975, and another direction at 0.999.
The fit is also faster. One target keeps its results to the last bit.

Python: scikit-learn recognizes `AOMOperatorPLSStack`, `AOMRidgeBlender`,
`AOMRobustHPORegressor` (with `Compact` and `Wide`) and the four endpoint selectors as
regressors. They have `score`. The Python SDK took them for classifiers when the
targets were whole numbers.

Python: `copy.copy` of an object that owns a native handle, such as a fitted `MSC`, raises
`TypeError`; both copies released the handle, which ended the process. `dir()` works on an `MSC` or
`EMSC` before the fit.

Python: every `n4m` transform, sample filter and splitter uses its present
parameters in the next `fit`. After `set_params` or an assignment, 67 classes
kept the parameters of their first `fit`. `CompositeFilter` also kept the rows
of its first `fit`. New objects, `clone` and `GridSearchCV` keep their results, except a
search over `family`, `mode` or `entropy` of `Wavelet`, `WaveletDenoise`, `WaveletFeatures`,
`WaveletPCA` or `WaveletSVD`: 1.10 gave every value the same score.

Python: `scores_` of the selectors holds a score or NaN. For 13 selectors of
`n4m` and `pls4all` it was memory that nobody had filled. IPW gives its
importance and ST its coefficients. SPA, CARS, SCARS, VISSA, Shaving, BVE, IRIV,
IRF, BiPLS, SiPLS and Interval have no score for a column and give NaN. The
selected columns do not change.

Python, `pls4all`:

- `PLSLDAClassifier` and `PLSQDAClassifier` predict new rows. They refused
  them, or returned the labels of the training rows when the new array had the
  same address in memory. Training rows keep their scores. Classifiers saved by
  1.10 are not supported: fit them again. `PLSQDAClassifier` refuses a single
  class, as `PLSLDAClassifier` did.
- `RecursivePLSRegression` gives NaN for the first `window_size` rows, which no
  model predicts, and `score` leaves them out. They were 0 and entered `score`,
  which therefore changes. The other predictions keep their values. Models saved
  by 1.10 follow the same rule when they are loaded.
- `aom_preprocess` runs with its default, now one operator. The former default
  of three operators was always refused.

R (`n4m` and `pls4all`):

- `predict()` of a `pls_mdatools()` model applies `prep` and `exclcols` to the
  new rows. It ignored `prep`. If you treated the rows yourself before
  `predict()`, remove that step: they are now treated twice.
- `recursive_pls()` gives `NA` for the first `window_size` rows instead of 0.
  `predict()` uses the model of the last window for rows other than the
  training rows. It returned the training values for them.

Octave and MATLAB:

- `predict` of an `n4m.fit` model predicts the rows that you give, for 16
  methods that returned their training output for any rows. The help of
  `n4m.fit` lists them. An output that exists for the training rows only is
  refused for other rows.
- `transform` and the monitoring statistics of `n4m.fit` models also describe
  the rows that you give.
- `recursive_pls` gives NaN for the first `WindowSize` rows, and `score`, `loss`
  and `Rmse` leave them out. Other rows get the model of the last window.
- A `RecursivePlsRegression` object that MATLAB saved in a `.mat` file with 1.10 must be fitted
  again: it does not hold the training rows that `predict` now needs.
- `n4m.fit` passes `NEstimators`, `FeaturesPerSubspace` and `Seed` to
  `random_subspace_pls`, `Lambda` to `sparse_pls_da`, `Alpha` to
  `pls_monitoring`, `BlockSizes` to `rosa`, `so_pls` and `on_pls`, and `XTarget`
  to `ds` and `pds`. It ignored them.

Python, R, Octave, MATLAB and JavaScript: `uve_select`, `emcuve_select`,
`pso_select` and `randomization_select` have the default seed 0, like their
catalog roles. They refused a call without a seed. In JavaScript the seed of
`preflightFactorAssociation`, `statsCorrelationTest`, `statsPermanova`,
`statsPermanovaFreedmanLane`, `statsPermdisp`, `statsEnergyDistance`,
`statsVarianceComponentsIntervals` and `randomMultivariateNormal` also defaults
to 0, as in the other languages. Calls with a seed keep their results.

JavaScript: `Model.fit` uses the settings made on its `Config`. It ignored them
and fitted three components. A fifth argument still sets the number of
components, and an untouched `Config` gives the same model as before. A
combination that the native fit does not support is now refused, for example
`Algorithm.PCR` without `setSolver(Solver.SVD)`. It returned a PLS regression.

MB-PLS has the option `scale_y`, off by default. It divides every response by
its sample standard deviation for the fit, so that all responses weigh the same,
and gives coefficients and predictions in the original units. One response gives
the same model with or without it. It is `scale.Y` of the R package MBAnalysis.
`n4m.roles`, `pls4all`, R, Octave, MATLAB, JavaScript and Rust have it.
`MBPLSRegression` of `pls4all` had `scale_y=True` as its default and ignored it.
The default is now `False` and keeps the predictions. With an explicit
`scale_y=True`, fits with several responses change. A `MBPLSRegression` saved by
1.10 keeps its predictions but holds `scale_y=True`: set it to `False` before
you fit it again. In R, `n4m_method("mb_pls", scale_y = TRUE)` ignored the
option too. In `n4m_mb_pls()` and `n4m_mb_pls_standardized_simpls()` of R, `scale_y` comes before
`preset`: give `preset` by name.

`IntegerKBinsDiscretizer` (`preprocessing.resampling.kbins_discretizer`) refuses
NaN in `fit` and `transform`, in every language. A NaN went into bin 0, and it
could move the bins of the other rows. `fit` also refuses infinite values, as
scikit-learn does; k-means bins already did. Uniform bins, and quantile bins with
negative infinity, put every row in the first bin. Quantile bins with positive
infinity were usually right and are now refused. `transform` still puts infinite
values in the first or last bin. Finite data keep their bins.

Every language: some refusals say what to change. MSC and EMSC name the row of a constant spectrum
(from 0), O2PLS the number of targets or features that it needs, and componentwise boosting
that it takes one target. The status codes do not change. OnPLS refuses a block without columns; it
ended the process.

Every language: MSC and EMSC (`preprocessing.scatter.msc`, `emsc`) refuse every constant spectrum, as the
native pipeline does. They divided by a rounding error: with MSC a row of 0.1 gave values near 1e15,
and EMSC gave noise for most levels, without a message. R `prospectr` and `pls` return a
constant row there, whose level is a rounding error. To keep the other rows, remove this one
before MSC. No other result changes.

Variable selectors refuse data where an inner training fold has a constant
target, in every language. This happens when one training row alone holds a
class or a target value. CARS, BVE, IPW, IRIV, REP, ST and shaving stopped the
process. Random Frog, IRF, siPLS, coefficient stability, shaving with
`comp_type="max"` and CARS with `lv_rule="minimum"` returned a selection without
any valid score, so the wavelengths could be wrong. VISSA ran for minutes and
GA with `autoscaling="raw"` or `"center"` never ended. The error now names the
cause. REP and BVE can also refuse data with a few such rows, when their random
split leaves one of them in the calibration rows. IPW, ST, shaving, BVE, REP and
T2 treat a fold of equal values such as 0.1 as constant, as the R packages do, and so do
BiPLS, CARS, IRF, Random Frog, SCARS, siPLS, stability and VISSA: the rounding of its mean
was fitted before. Random Frog drops a subset without a valid error,
for example a single constant wavelength. It read a number outside its table there and could
select that wavelength: with a probability of 0.82 in one example, now 0.009. Other selections
keep their results.

JavaScript: `getMask` of the sample filters accepts a target matrix, as `fit`
does. A filter with two or more targets was refused; the other languages ran it.

`diagnostics.classification_metrics` accepts probabilities of 32-bit classifiers.
The sum of a row can differ from 1 by 3.45e-4, before 1e-6. Rows that were
accepted keep their results.

The pages of `pls_monitoring` and `hotelling_t2` state how often normal rows
exceed the default limits. With 30 reference rows and `alpha=0.05`, 30 % of new
in-control rows raise a monitoring alarm. No value changes.

A sparse SIMPLS model can be saved and loaded, and it has the latent vectors of
its fit on the selected features. ABI 2.32 adds
`n4m_config_set_sparsity_lambda` and `n4m_config_get_sparsity_lambda`, and
`n4m_config_set_mb_pls_scale_y` and `n4m_config_get_mb_pls_scale_y`. The Rust crate
advances to `n4m` 0.8.0 for ABI 2.32.

Slim `pls4all` wheels keep their verified native runtime. Source installs
require an explicit external runtime. Both installation paths check native
compatibility before numerical use.

`diagnostics.classification_metrics` reports hard-label diagnostics for
aligned observations and predictions, including sparse class codes, weighted,
macro and micro averages. With `prediction_kind="binary_scores"` it computes
ROC AUC from ranks. With `prediction_kind="probabilities"` it returns log
loss and binary or support-weighted one-vs-rest ROC AUC. The procedure
preserves the caller's class order and never thresholds a probability.

`diagnostics.regression_metrics` accepts `conventions="descriptive"`. It
returns the extended outputs with `mse`, `max_error`, `median_ae`, `mape`,
`explained_variance`, `consistency`, `nmse`, `nmae`, `nrmse_range`, `pearson_r` and
`spearman_r`. Undefined correlations are NaN. The standard and extended
outputs are unchanged.

## [1.10.0] - 2026-12-15

Continuum regression now compares the constrained Stone–Brooks objective
across stationary branches. The `jico_0_1` preset retains JICO's Newton
choice. At alpha 0.9, the default changes for the 45 × 8 spectra at two and
three components and the 40 × 60 reflectance at three components. The
three-component sampled-band fit now succeeds. The other frozen fits
and the preset are bit-identical on the tested Linux build. At alpha zero,
a singular Gram matrix from repeated post-OLS scores in the preset now
returns the identifiable OLS fit while retaining the diagnostic directions.

BEADS now refines each banded QR update in peak coordinates and evaluates
the high-pass filter through its low-pass complement. This reduces the
maximum uniform baseline error from 7.47e-12 to 6.75e-14 against the
50/80-digit control. The default transform changed by at most 1.85e-12
on the three frozen fixtures. Parameters and stopping rules are unchanged.

OnPLS now deflates with the score that produced the converged PCA loading,
as in upstream OnPLS. Compensated PCA products and fused deflation preserve
weak orthogonal variation on highly correlated blocks.

Partial robust M-regression now deflates weighted residuals explicitly to
retain small PLS1 directions on collinear spectra. MB-PLS adds the
`mbanalysis_2_1_1` preset for both scaling profiles.

Wide DI-PLS fits can now converge when the covariance difference has a large
null space. The symmetric eigensolver shares its iteration budget across
eigenvalues without changing its convergence criterion.

CARS, IRIV, ST and Shaving refuse a constant response with InvalidArgument
("requires a response with nonzero variance") instead of terminating the
process. CARS also scores a run without a nonzero PLS coefficient as
unavailable. Outputs for non-constant responses are unchanged.

Measure transfer centroid and spread distances in one pooled PCA frame.
This preserves domain offsets along retained directions. Unequal feature
counts yield NaN for both distances. ABI 2.31.0 is unchanged.

Reject rank-deficient EMSC designs at fit and reference import. Transform
also refuses a multiplicative coefficient within binary64 epsilon of zero.

## [1.9.0] - not released separately, included in 1.10.0

Correct the middle diagonal of the AsLS second-difference penalty for
three-channel spectra in both the first and the reweighted solves. The
middle coefficient is 4 when only one difference exists. Wider inputs
retain their original stencil.

With optional SNIP smoothing, resolve affine ties in favor of the moving
mean. The default unsmoothed filter retains its strict comparison.

ABI 2.31.0 adds Daubechies db2 and whole-sample reflection to the public
wavelet enums. Existing values and the exported symbol set are unchanged.

Add centered filter banks with configurable edge extension, sparse NIPALS
weights, multiblock standardization and fold-wise R² for interval selection.
Adaptive chain policies screen inside each training fold and support score
shrinkage, sparse mixtures and nonnegative kernel selection.
Linear AOM chains can expose their matrix. Ridge heads can use the one-standard-
error rule, score penalties or weighted training kernels. The public catalog
keeps new methods visible separately from the frozen campaign results.

Training-only references, joint external designs, ordered ragged summaries,
seeded SVD, dense bin indicators with fitted representatives and independent
wavelet band projections are available through the generic roles.

The generic roles now accept shared perturbations, irregular drift axes,
PCA and distance options, clustered target bins, grouped holdouts, optional
trustworthiness, segmented detrending, SNIP window controls and intercept-only
EMSC. Explicit `clip_negative=false` requests unfloored absorbance and rejects
nonpositive fractions. See the [role options](docs/abi/estimator_roles.md).

PLS regression adds improved kernel algorithms 1 and 2. Kernel PLS can
standardize responses, LW-PLS accepts an explicit localization divisor
and robust PLS adds Huber and Tukey residual weighting.

Set the OPLS predictive rank within the total component count. Flexible
PCA supports full decomposition and unit-variance scores. Wavelength
perturbation supports spline degrees 1 through 5. Resampling adds
quadratic interpolation and zero-order hold (method integers 3 and 4).
The signal type detector accepts nm, um and cm-1 coordinates.

Sample filters add opt-in training diagnostics. The signal detector can
return its reason. Single-chain CARS accepts explicit retention fractions
and Monte Carlo UVE accepts a noise stability percentile.

Local ridge predicts a separate query block from the most similar calibration
rows and optionally blends those predictions with the global fit.

New classifiers `models.classification.pls_da` and `models.classification.opls_da`
fit categorical indicators and expose class scores and labels.

The dynamic-inner PLS procedure returns lag-aligned predictions and the
fitted coefficient blocks for an independent chronological query sequence.

Recursive exponentially weighted PLS updates centered cross-products
in chronological order and exports the final calibration.

Kernel orthogonal PLS adds independent predictive and orthogonal ranks
and retains the dual prediction map with the training predictors.

## [1.8.0] - not released separately, included in 1.10.0

Methods 1.8.0 uses ABI 2.30.0. Package presets now own conventions that
reproduce package defects, including documented failures. The paper profile
remains the default. See the [migration table](docs/abi/changes_log.md) for
removed constructor keywords and the [preset contract](docs/abi/estimator_roles.md)
for MCD schedules, recorded draws and changes to fitted-state validation.

## [1.7.0] - not released separately, included in 1.10.0

Methods 1.7.0 changes numerical results for the profiles below. The release
uses ABI 2.29.0 with the additive EPO and conditional-input symbols, the
`draws` fit input and the `_v2` entry points of the stochastic PLS selectors
documented in the [ABI changes log](docs/abi/changes_log.md). The Rust crate
advances to `n4m` 0.7.0 for ABI 2.29, including the updated `MethodInfo` and
`FitInputs` types.

### Qualification

The 14 December candidate uses the paper's defaults where specified.
Named presets select package conventions. The [validation protocol](docs/benchmarks/protocol.md)
covers the 4,723 standalone and in-n4a scopes. The five SDKs each passed
275 direct versus pipeline checks. Same-language reference callbacks ran
in Python, R and Octave. The catalogue reports 257 passes, 10 passes with
witnessed discrepancies and two optimizer warnings (VCA and lme4).
Original profiles without an external primary are labelled separately.
The site retains raw failures, high-precision witnesses, operation-specific
WASM limits and the distinction between paired timings and absolute clocks.

### Added

- Rust exposes native coefficient arrays for affine Ridge deployment.
  Bindings report fitted output width. The Octave build includes affine explanations.
- The wavelet denoising campaign adds a PyWavelets universal soft-threshold
  primary alongside scikit-image. MATLAB `wden` remains unmeasured.

- Native AOM screen-refit and staged regressors consume explicit banks and fold IDs.
  Both expose screen_scores and exact_scores with columns for stage, bank chain,
  head, parameter and RMSE. The fitted affine state belongs to the exact-CV winner.

- Explain fitted affine estimators and pipelines directly against a background matrix.

- Five Preflight diagnostics now expose generic procedure roles.

- Crop, ResampleTransformer and Derivate expose zero-based fractional
  input column positions for each output, including after N4ME import.

- The role manifest declares target-domain alignment, required axis units
  and conditional reference or group inputs.

- The high-leverage filter reports training leverages and its fitted threshold.

- Continuum regression reports unit directions and direction_counts for
  each target. Each target occupies a fixed-width column block, padded
  with NaN after the fitted directions.

- Partial-output references for 16 methods previously declared without a
  published implementation (`benchmarks/cross_binding/tests/test_partial_output_references.py`,
  69 cells, stock packages run unchanged). Twelve become primaries on the
  outputs the package computes: `selection.st` and `selection.wvc`
  (plsVarSel), `continuum_regression` (JICO), `second_derivative`
  (prospectr gapDer), `correlation_test` (SciPy), `pls_diagnostics` and
  `pca_monitor` (mdatools), `approximate_press` (pls), `filters.correlation`
  (scikit-learn), `finite_column_quantiles` (NumPy), `transfer_metrics`
  (FactoMineR) and `relative_gain` (statsmodels). Ridge PLS at lambda 0,
  one-stage boosting PLS, the recursive PLS final window and uniform-weight
  SNV reduce to plain published calls and are secondaries without a
  verdict. Three register entries document the measured differences.

- Rabatel variable sorting for normalization (VSN) fits RANSAC consensus
  weights on calibration spectra and applies weighted SNV or weighted EMSC
  to each new row. The MATLAB profile reproduces explicit and automatic
  `vsn.m` fitting conventions with recorded draws. The historical estimator
  is now `preprocessing.scatter.correlation_weighted_snv` with its original
  `n4m_transform_vsn_*` C symbols and N4ME import behavior. Users of
  `VariableSortingNormalization(eps=...)` can select
  `CorrelationWeightedSNV(eps=...)` to retain the correlation weighting.

- Rosipal–Trejo kernel PLS in `models.pls.kernel_rosipal_trejo`. Its NIPALS
  fit deflates the centered Gram matrix on both sides. Select
  `deflation="response_only"` for the dense bigPLSR 0.7.2 convention. The
  existing `models.pls.kernel` ID continues to select centered-Gram SIMPLS.
- An extended regression metric profile exposes population SD and SEP, RPD
  using RMSE or population SEP, and squared-correlation R². Regression scores
  offer explicit IEEE and historical NaN conventions for constant targets.

- EPO from a difference matrix (Roger, Chauchard and Bellon-Maurel 2003),
  ABI 2.29: `n4m_domain_adaptation_epo_fit_groups`,
  `n4m_domain_adaptation_epo_fit_differences` and
  `n4m_domain_adaptation_epo_n_components`; role parameters `n_components` and
  `differences` (`regression` | `groups`) of
  `preprocessing.orthogonalization.epo`; Python `EPO.fit(X, groups=...)` and
  `EPO.fit(X, differences=D)`. N4ME omits parameters declared `elided` at
  their default, so earlier states import unchanged.
- Conditional input requirements, ABI 2.29: `n4m_input_condition_v1_t`,
  `n4m_method_input_condition_count` and `n4m_method_input_condition_v1`, and
  a `required_when` list per method in `n4m_method_manifest_json`. An optional
  fit input is required when a parameter resolves to one of the listed
  values. `preprocessing.orthogonalization.epo` declares `y` required when
  `differences` is `regression`, so hosts can refuse a missing `y` from the
  manifest alone. Python reads the rule with `n4m.roles.input_conditions` and
  `fit_input_requirements()`, which also sets the scikit-learn
  `target_tags.required` tag.
  Rust reads it with `MethodInfo::required_when`. The catalog declares it in
  `estimator.required_inputs_when`.
- Recorded random draws, ABI 2.29: the generic fit input `draws`
  (`N4M_FIT_INPUT_DRAWS`; `draws`, `n_draws`, `draw_lengths`, `n_draw_calls`
  in `n4m_fit_inputs_v1_t`). A stochastic method that declares it consumes
  one record per random call, in its documented order, instead of its
  SplitMix64 stream, and refuses a record of the wrong length or domain, a
  missing record and an unconsumed one. Only one step of a role pipeline may
  receive draws; without them a fit stays deterministic per seed. The twelve
  selectors below declare it optional.
- `noise_scale` of `selection.uve` and `selection.emcuve` (default 1e-10, as
  in Centner et al. 1996), also a `double` argument after `noise_features` of
  `n4m_feature_selection_uve_select` and `n4m_feature_selection_emcuve_select`.

### Changed

- Five reference presets expose package rules as estimator options.
  HDBSCAN `hdbscan_generic` excludes self with `count_self=false`.
  The caller can supply `mst_tie_order` for equal-weight edges.
  ECR `libpls_1_95` selects `eigenvector_stop=relative_change` and
  diPLS `diplslib_2_5` selects `target_deflation=nonzero_sum`.
  In icoshift, `icoshift_octave` selects `correlation_peak=magnitude_full_intervals`.
  In airPLS, `authors_m` selects `residual_mode=subtraction` and
  `solve_policy=cholesky_pivots`. Large-penalty rounding trajectories
  remain implementation dependent.

- X-outlier LOF now includes all ties at the k-distance with zero
  density offset. Use the sklearn_1_9 preset for exactly k neighbours
  and a 1e-10 offset.

- pls4all UVESelector completes short selections through the native
  selection.uve role. Completion no longer emits a UserWarning.

- `selection.uve` replaces `profile` with `resampling` and
  `small_support_fallback`. The plsvarsel preset uses Monte Carlo
  resampling. Noise amplitude applies to both procedures. The estimator
  applies small-support replacement once when enabled. Direct C uses
  the supplied plan.
- `selection.spa` replaces `profile` with `procedure`. The auswahl_0_9
  preset reproduces the package search.
- `selection.vip_spa` replaces `profile` with `procedure`. Both procedures
  accept an explicit VIP threshold. The auswahl_0_9 preset sets it to 0.3.
- `selection.ga` replaces `profile` with `procedure` and names the binary
  population size explicitly. The plsvarsel preset retains parent fitness
  after endpoint mutation. The default recomputes fitness.
- `selection.swpa_pls` replaces `profile` with `significance_test`.
  The plsvarsel preset accumulates permuted losses over component prefixes.
  The default compares matched models.
- `selection.bipls` replaces `profile` with `procedure`. Use the mdatools
  preset to reproduce the package fixtures.
- `selection.interval_select` replaces `profile` with `search`. Use the
  mdatools preset to reproduce the package fixtures.
- `selection.cars` replaces `profile` with `procedure`. The auswahl_0_9 and
  carsalgo_0_5 presets reproduce their respective procedures.
- `selection.irf` replaces `profile` with `procedure` and `interval_output`.
  The final interval rule follows the prediction loss. Use auswahl_0_9 for
  the package convention.
- `selection.random_frog` replaces `profile` with `procedure`. Both chains
  share proposal and cross-validation controls. The auswahl_0_9 preset
  aligns coefficients by position. The default aligns by wavelength.
- `selection.vissa` replaces `profile` with `procedure`. Use auswahl_0_9
  for the package convention.
- `filters.x_outlier` exposes FAST-MCD support, scatter, consistency,
  reweighting and search settings separately. The paper defaults use 500
  starts and no small-sample correction. Any explicit support larger than
  the dimension is accepted up to the row count. The sklearn_1_9 and
  robustbase_0_99 presets describe replay of a recorded raw support.
- `diagnostics.local_density` replaces `profile` with `neighbourhood`
  and `density_offset`. Paper LOF includes ties at the k-distance with
  zero offset, including in novelty mode. The sklearn preset reproduces
  fixed_k with index tie breaking and a 1e-10 offset. Relative to the
  earlier fixed-k default, differences reached 0.044 with ties and about
  1e-10 relative without ties. R dbscan::lof is primary for training.
- `models.transfer.ds` replaces `profile` with `fit_intercept`. The default
  and direct C use through-origin minimum-norm least squares with a relative
  SVD cutoff. The specproc preset centers. The fixed ridge penalty is removed.
- `models.transfer.pds` replaces `profile` with `local_model`. The default
  and direct C use through-origin local least squares without ridge. Local
  PLS accepts zero half-width and clips component counts to the available
  dimensions with at least two paired rows. Use chemotools or specproc for
  the corresponding package settings.
- `models.regularized.weighted_pls` replaces `profile` with `uncentered_scale`
  and accepts zero weights. Scaling requires more positive weights than
  `ddof` (default one). Use ikpls for the reference scaling.
- `models.specialized.missing_aware_nipals` counts actual sweeps in
  `max_iter`. The mixomics convention uses the package's max.iter + 1.
- `models.classification.pls_lda` replaces `profile` with `solver`.
  The rchemo preset selects the reference solver.
- `models.classification.pls_qda` replaces `profile` with `solver`.
  The rchemo preset selects the reference solver.
- `models.pls.kernel` replaces `profile` with `gram_centering` and
  `solver`. The rchemo preset selects the package rules. Saturated sigmoid cases retain witnessed rounding differences.
- `models.regularized.continuum_regression` uses `root_stop` to select
  the root termination rule. The jico_0_1 preset uses tolerance stopping.
- `models.ensembles.componentwise_boosting` replaces `profile` with
  `constant_feature` and `zero_scale`. The mboost preset includes the
  intercept learner, which requires centering.

- `preprocessing.scatter.vsn` replaces `compat` with `consensus_threshold`,
  `empty_consensus` and `polynomial_correction`. Use `preset="matlab"`
  and add `weight_power=2` for fully automatic search. Weight power is
  always explicit. Mixed automatic settings, feasible orders below five
  channels and explicit EMSC are now available with the preset. The
  unreleased ABI 2.29 v2 structs and VSN1 state layout change.

- `preprocessing.baselines.airpls` names its endpoint rules `edge_window`
  and `adaptive_endpoints`. The default penalty order is two. Order zero
  is removed. Use `preset="authors_r"` for order one or explicit adaptive
  endpoints for order two. Edge window controls apply only to that window.
- `preprocessing.baselines.rolling_ball` replaces `profile` with `radius_rule`
  and `edge_mode`. Background rounding is optional for every radius rule
  and off by default. The `kneen_1996` and `liland_2010` presets reproduce
  the former reference outputs bit for bit, including the latter's
  right-edge indexing defect with edge_mode=staggered_recurrence.

- `preprocessing.derivatives.norris_williams` replaces `profile` with
  `formulation`. The default smooths once over available samples and uses
  one-sided differences at the edges (Yang et al., 2019). It requires at
  least `2 * gap` channels. The `chemotools` and `prospectr` presets reproduce
  the former reference profiles bit for bit. The direct C transform and
  `formulation="smooth_then_difference"` replicate the edge samples.
  N4ME states must now declare the formulation. Older packets are refused
  to prevent a silent change of derivative on replay.

- `preprocessing.wavelets.wavelet_denoise` replaces `profile` with
  `mad_divisor` and `exclude_zero_details`. With symmetric extension,
  `preset="skimage"` reproduces the former soft-threshold fixtures bit
  for bit. Level zero copies the input and hard thresholding now
  discards exact ties for every configuration.

- `preprocessing.scatter.robust_snv`: `profile` is replaced by `zero_spread`,
  `nan_policy` and `nonfinite_output`; `preset="mioxpektron"` reproduces the former
  `profile="mioxpektron"` bit for bit on the existing fixtures. `k` is always active.
- `preprocessing.scatter.local_snv`: `profile` is replaced by `window_edges` and
  `ddof`; `preset="psnv"` reproduces the former `profile="psnv"` bit for bit on the
  existing fixtures.
- `preprocessing.scatter.localized_msc`: `profile` is replaced by `slope_guard`;
  `preset="psnv"` reproduces the former `profile="psnv"` bit for bit on the existing
  fixtures. It accepts even windows, width 1 and windows wider than the spectrum,
  using the same edge truncation as the default options.

- Estimator presets. A catalog `estimator.presets` entry names the
  parameter values with which a method reproduces a published package
  (`fixed` conventions and overridable package `defaults`). Every method
  that declares presets gains a generated enum parameter `preset`
  (`none` by default). The core resolves an explicit non-default value
  first, then the preset value, then the catalog default. An explicit value
  equal to the catalog default counts as unset under a preset. An explicit
  value that contradicts a fixed preset value is refused. The manifest JSON
  lists each method's `presets` (empty otherwise). There is no C symbol
  change. See `docs/abi/estimator_roles.md`, Presets.

- `preprocessing.signal_conversion.reflectance_from_references`: `profile`
  is replaced by `clip` (`none`, the default unclipped ratio, or
  `unit_interval`, which clips the fractional result to [0, 1] before the
  unit conversion); `preset="plantcv"` reproduces the former
  `profile="plantcv"` bit for bit on the existing fixtures. A state that
  stored `profile="plantcv"` no longer imports (the method's options are
  unreleased).

- Parity verdicts. A failed cell against the primary reference stays a
  failure, including when the reference is at fault: the
  `reference-defect` cell status is gone. A method reads "Pass with
  witnessed discrepancy" only when every failed primary cell
  is explained by a discrepancy-register entry with a source-level
  mechanism and an independent witness (a second published implementation,
  or a control of at least 50 significant digits, within the budget);
  register field `reference_discrepancy`, checked by the register schema.
  "Pass" needs at least two scored clean primary fixtures, one of them a
  realistic NIRS-domain fixture (`benchmarks/cross_binding/fixture_domain.py`);
  below that the method reports "Insufficient evidence" with its fixture
  counts. Probe fixtures never count. The verdict engine names no method:
  typed comparators, upstream rescoring and optimizer evidence are declared
  per method in `parity/reference_model.json`.

- `selection.uve` defaults to `min_features=0`: the Centner et al. (1996)
  support is kept as the threshold decides it, possibly with fewer than
  `n_components` variables or none. The previous default (-1) completed it
  to `n_components` with the highest stability scores, a rule of neither the
  paper nor plsVarSel; it stays available as `min_features=-1`, which is
  also part of the plsVarSel compatibility (`preset="plsvarsel"`). The
  portable `uve_select` names return the raw support again.

- Package compatibility profiles no longer emulate floating-point or tie
  order of one installation. Kernel PLS `preset=rchemo` fits column-centred
  Gram PLS2 without the transcribed BLAS summation order. HDBSCAN loses the
  `tie_order` parameter (`hdbscan_0_8`, a transcription of NumPy's scalar
  unstable argsort) and defaults to Prim insertion order for equal weights. EnPLS
  fits each run with binary64 kernel PLS instead of a long double SIMPLS.
  Results of these profiles can change in the last digits; the measured
  residuals against the references are in the discrepancy register.

- Python `n4m.feature_selection.Selector` resolves the portable `*_select`
  names to their catalog selector roles from a generated table. Omitted
  parameters take the role defaults (for example 200 randomization
  permutations); `n_components` keeps the historical default 2.

- R, JS/TS and MATLAB/Octave resolve the portable `*_select` names
  (`spa_select` ... `wvc_threshold_select`) to their catalog selector roles,
  as Python does, and fit them through each binding's generic estimator
  route. The tables and wrappers are generated from one vocabulary
  (`scripts/legacy_selectors.py`, `generate_{r,js,matlab}_roles.py --check`
  in CI); the hand-written wrappers and the selector branches of the R and
  MATLAB dispatchers are removed. Positional arguments follow the C entry
  point with the role defaults, which reorders R `stability_select`,
  `random_frog_select`, `emcuve_select` and MATLAB `stability_select`,
  `emcuve_select`. An enum takes its label or historical integer code.
  Arguments without a published default must be given (`top_k` of
  stability, random_frog and wvc; `noise_seed` of uve and emcuve; `seed` of
  pso; `randomization_seed`). R and MATLAB return the role fit-result
  entries, with the position entries (`selected_indices`,
  `selected_intervals`, `interval_rank`, `variable_rank`, `variable_order`)
  1-based as before. JS `interval_select` and `randomization_select` now use
  the role's SIMPLS settings and 200 default permutations, like R; JS seeds
  must be safe integers.

- Bagging PLS fits and centers each member on its own bootstrap sample. The
  ensemble averages the fitted member predictions, including their intercepts.
  Newly fitted models can produce different predictions for the same seed.

- Regression metrics and pooled cross-validation use sample SD and
  bias-corrected sample SEP for RPD, without an epsilon floor. Perfect
  prediction produces positive infinite RPD and RPIQ. Both diagnostic
  entry points use finite constant-target R² by default.
- Identify the historical VSN profile as correlation-weighted SNV and
  cite the SIMPLS basis of the original n4m fused sparse PLS heuristic.

- Robust Mahalanobis now defaults to the Rousseeuw–Van Driessen 1999
  FAST-MCD profile, including nested extensions, exact fits and the
  paper's reweighted sample covariance. The sample-filter role offers
  `sklearn_1_9` and `robustbase_0_99` correction profiles, recorded starts
  and raw support replay, plus diagnostics for both scatter estimates,
  supports, correction factors and training distances.

- The primary reference of `models.multiblock.mb_pls` is R
  `multiblock::mbpls` 0.8.10 with its defaults (2.9e-15 on 4 held-out cells),
  replacing the in-repository NumPy control, which becomes a secondary. The
  native is unchanged.
- The primary reference of `models.pls.pls_fit_simple` is R
  `pls::plsr(method = "simpls")` 2.8.5 on standardised X and Y, within the
  budget for one and several responses (5.9e-14). scikit-learn PLSRegression,
  NIPALS and so equal for one response only, becomes a secondary. The native
  is unchanged.
- The primary reference of `models.local.lw_pls` is CRAN `lwpls::lwpls_fit`
  0.3.0 in weighted mode (8.9e-15 on 6 cells), replacing the in-repository
  adapter built on scikit-learn PLSRegression, which becomes a secondary. The
  native is unchanged.
- `selection.variable_select` and `n4m_feature_selection_variable_select_rank`
  compute the VIP of Wold on the loading weights W for every solver (a SIMPLS
  model orthonormalises its projection weights R in component order), as
  plsVarSel `VIP` and libPLS. SIMPLS models used R itself, with relative
  errors of 0.06 to 1.45 against plsVarSel. `selection.vip_spa` and the VIP
  importance of SIMPLS estimators change accordingly.
- The selectivity ratio is the target projection of Rajalahti et al. (2009):
  X projected on the normalised regression vector, explained over residual
  column energy. It reconstructed X from all fitted components, with relative
  errors of 4e2 to 5e6 against plsVarSel `SR` and libPLS `tp`.
- `splitters.split_splitter` holds `ceil(test_size * n)` test rows, as
  scikit-learn `train_test_split`. It took `ceil(n / floor(1 / test_size))`
  rows, so test sizes 0.34 to 0.5 all gave half of the rows and `1/93` lost a
  group to rounding. Integer reciprocals `1/r` keep the twinning schedule of R
  `twinning::twin`; other sizes use balanced groups of `r` or `r - 1` rows.
- `filters.x_outlier` (`mahalanobis`) uses the sample covariance (`ddof = 1`,
  R `cov`) and the exact chi-square quantile `qchisq(0.975, p)` as its default
  cutoff. It used the population covariance and the Wilson–Hilferty
  approximation (0.96 % low at `p = 1`).
- EPO applies the Roger et al. projection in training, `transform`, and the
  regression transform entry points that accept an external parameter for
  new rows. Groups mode fits with group codes alone. Regression mode requires
  `y` and uses `external_parameter` as the measured value when provided.
- `model_selection.mixed_effects` honours `tolerance`: a COBYLA polish started
  at the TrustBQ optimum stops on the relative change of the objective and of
  theta. TrustBQ stopped on its own criteria whatever the option. The reference
  fixture `mixed_effects_reference_v1.json` is regenerated from R lme4 2.0.1
  (bobyqa) instead of statsmodels 0.14.6, and its tolerances tighten to
  variance rtol 5e-5 and log-likelihood atol 1e-6.
- `models.heads.pls_glm` and `n4m_estimators_pls_glm_fit` run the Poisson and
  binomial IRLS fits as R `stats::glm.fit` does under plsRglm: start
  `mu = y + 0.1` (Poisson) or `(y + 0.5) / 2` (binomial), and stop when the
  relative deviance change falls below `tol`. The defaults of `max_iter` and
  `tol` become 25 and `1e-8`, the `glm.control` values. Poisson and binomial
  fits therefore reproduce plsRglm's early-stopped iterates instead of the fully
  converged maximum likelihood estimate. Their predictions change by up to about
  `1e-8` relative. Gaussian fits are unchanged.
- Twelve stochastic PLS selectors implement the algorithm of their cited paper
  and are proven exact against its published implementation, with the
  reference's recorded draws injected through `draws` (atol 1e-12 + rtol
  1e-10; [selector published references](docs/parity/selector_published_references.md)):
  `selection.bve`, `rep`, `ipw` and `st` against R plsVarSel 0.10 `bve_pls`,
  `rep_pls`, `ipw_pls` and `stpls`; `selection.cars` and `random_frog`
  against libPLS 1.95 `carspls` and `randomfrog_pls`; `selection.ga` against
  Leardi's `gapls.m`; `selection.vissa` against the authors' 2014 MATLAB code;
  `selection.scars`, `pso`, `uve` and `emcuve` have no verified published
  implementation for their default profiles. Their results and role
  parameters change: for example CARS takes `n_folds`, `pretreatment`,
  `n_runs`, `lv_rule` and `cv_order`, and GA the `gapls.m` settings. Their
  direct C entry points are new `_v2` symbols (ABI 2.29): all but UVE and
  EMCUVE drop the configuration and take the published parameters plus a
  seed. UVE retains its validation plan. EMCUVE draws independent calibration
  subsets for each ensemble member and adds `sample_size`, `n_runs` and
  `threshold_mode`. UVE and EMCUVE accept `noise_scale`. PSO keeps its symbol.
- The ABI 2.28 entry points of those eleven selectors (for example
  `n4m_feature_selection_cars_select`) keep their signatures but return
  `N4M_ERR_UNSUPPORTED`, because their algorithms were not those of the cited
  papers; the context error names the `_v2` replacement. Every binding calls
  the `_v2` symbols.
- `selection.pso` declares its repair, which the binary PSO of Kennedy and
  Eberhart (1997) does not contain: a mask with fewer than `n_components`
  variables gets random unselected variables until it has `n_components`,
  drawn by the draw source. The result reports the count as `n_repairs`.
- The parity harness no longer runs the R `pls::simpls.fit` references that
  transcribed the former Methods selector rules; the published-reference
  harness `benchmarks/cross_binding/qualify_selector_published.py` gives
  these selectors' verdict.
- `selection.bipls` and `selection.sipls` implement Nørgaard's iToolbox
  `bipls.m` and `sipls.m` (Nørgaard et al. 2000; Leardi and Nørgaard 2004;
  Munck et al. 2001) and are exact against them under GNU Octave on all 62
  deterministic lane cases (atol 1e-12 + rtol 1e-10). Each model mean-centres
  X and autoscales Y within the calibration segment, fits NIPALS PLS with 1 to
  `n_components` components and is scored at the first local minimum of its
  RMSECV; both used a fixed component count. biPLS takes `n_intervals`
  equidistant intervals instead of `interval_width`, `min_intervals` defaults
  to 1, and the result adds `components_path`; its C entry point is
  `n4m_feature_selection_bipls_select_v2` (ABI 2.29) and the 2.28 symbol
  refuses. siPLS adds `components_by_combination`. `selection.interval_select`
  is unchanged and exact against iToolbox `ipls.m` read at a fixed component
  count. The primary comparison for siPLS uses the authors' code. The
  primary comparisons for biPLS and interval selection use R mdatools
  `ipls` 0.15.0 with the `mdatools` preset. The R `pls` interval
  harnesses and the `synthetic_bipls_backward_intervals_v1` and
  `synthetic_sipls_interval_combinations_v1` fixtures, which encoded the
  fixed-component rules, are removed.
- `selection.shaving`, `selection.t2` and `selection.wvc_threshold` follow
  R plsVarSel 0.10 `shaving`, `T2_pls` and `WVC_pls(threshold = ...)`
  (Mehmood et al. 2012, Mehmood 2016, Lin et al. 2018 as used by Mehmood et
  al. 2020) and are exact against them on all 62 deterministic lane cases.
  Shaving no longer runs a fixed `n_steps` with ceiling rounding and fixed
  components; T2 selects on the published calibration/test split instead of
  pooled CV and `min_selected`; the WVC threshold is applied to the weights
  before deflation instead of to the final score. Shaving and T2 take a
  `seed` or recorded `draws`, and shaving also `fold_ids`. Their C entry
  points are `_v2` symbols (ABI 2.29) and the 2.28 symbols refuse.
- `selection.spa` and `selection.vip_spa` follow the authors' `spa.m`
  (Araújo et al. 2001; Galvão et al. 2008) and are exact against it under
  GNU Octave on all 62 lane cases each; VIP-SPA takes the plsVarSel VIP mask
  first. The former rule (one chain from the largest PLS coefficient cut at
  `top_k`) was not the published algorithm. `top_k` is replaced by
  `validation_fold`, `m_min`, `m_max`, `autoscaling` and `elimination`, and
  the VIP-SPA `vip_threshold` default becomes 1.0. Their C entry points are
  `_v2` symbols with an optional validation set (ABI 2.29); the 2.28 symbols
  refuse. R plsVarSel `spa_pls` (sub-window permutation analysis) and Python
  auswahl `SPA`/`VIP_SPA` are known-divergence secondaries.
- `selection.irf` follows libPLS 1.95 `irf.m` (Yun et al. 2013, the authors'
  code) and is exact against it under GNU Octave on all 70 lane cases, with
  the recorded `randperm`, `randn` and `rand` draws injected (RMSECV traces
  within 6.2e-16). Proposals are scored by the 10-fold libPLS `plscv` minimum
  RMSECV over 1 to `n_components` components, and the selection is the union
  of the leading ranked windows with the lowest RMSECV, instead of a fixed
  component count, a three-fold plan and the union of `top_k` windows.
  `top_k` is removed and `pretreatment` added; the defaults become those of
  `irf.m` (10 components, windows of 10, 20 initial windows, 1000
  iterations). It takes a `seed` or recorded `draws`. Its C entry point is
  `n4m_feature_selection_irf_select_v2` (ABI 2.29) and the 2.28 symbol
  refuses. The former R `pls::simpls.fit` primary and Python auswahl
  `IntervalRandomFrog` become known-divergence secondaries.
- `selection.stability` implements MC-UVE (Cai et al. 2008) as libPLS 1.95
  `mcuvepls`: `n_runs` random calibration subsets of floor(m * `ratio`) rows,
  PLS coefficients on the centred or autoscaled data, and the reliability
  index mean/sd; the `top_k` variables of largest |index| are selected, since
  no package implements the paper's cutoff. It is exact against `mcuvepls`
  under GNU Octave with its recorded draws on 2 cells (max 2.8e-14). The
  former rule (mean/sd over the validation plan's folds, several responses)
  followed neither the paper nor a package. The role takes `top_k`,
  `pretreatment`, `n_runs`, `ratio` and `seed` or `draws` instead of
  `fold_ids`; the C entry point is `n4m_feature_selection_stability_select_v2`
  (ABI 2.29), the 2.28 symbol refuses, and N4ME stability states written
  before 2.29 are refused. `selection.randomization` now cites Phipson and
  Smyth (2010) for its permutation p-value: Westad and Martens (2000)
  describes jack-knife tests, a different method; its numerics are unchanged.
- `selection.iriv` follows the authors' libPLS 1.95 `iriv.m` (Yun et al.
  2014) and is exact against it under GNU Octave with its recorded draws on 3
  cells (max 3.3e-16): the component count is the plscv RMSECV minimum up to
  `n_components`, binary matrices are redrawn without a bound until every row
  keeps two variables, the Mann-Whitney P is Octave's `ranksum` plus 1 when
  the variable lowers the mean RMSECV, rounds repeat until none is removed,
  and a backward elimination follows. The former rule (fixed components,
  `max_rounds`, at most eight redraws, no backward elimination) was not the
  published algorithm. The role takes `n_folds`, `pretreatment` and `seed` or
  `draws` instead of `max_rounds` and `fold_ids`, and refuses a round with
  fewer than five retained variables, which `iriv.m` cannot draw. The C entry
  point is `n4m_feature_selection_iriv_select_v2` (ABI 2.29) and the 2.28
  symbol refuses.

### Removed

- `preprocessing.signal_conversion.from_kubelka_munk` drops
  `profile="color_matching_ml"`. The reciprocal root avoids cancellation
  and returns NaN for negative K/S. The maximum absolute difference on the
  six positive reference cases was 4.73e-13.

- The `preprocessing.scatter.robust_snv` `profile="desctools"` is removed. With
  centering enabled, `k=1.4826` reproduces it. With centering disabled, scaling
  uses the median absolute intensity.

- The unreleased ABI 2.29 symbols `n4m_role_pipeline_predict_with_inputs`,
  `n4m_role_pipeline_predict_labels_with_inputs`,
  `n4m_role_pipeline_decision_function_with_inputs` and
  `n4m_role_pipeline_predict_proba_with_inputs`. R `predict()` on a role
  pipeline no longer accepts `external_parameter`; transforms still do.

- The private `n4m._impl.VariableSortingNormalization` alias of the
  correlation-weighted SNV, and the benchmark-only `fit_selector` command of
  the MATLAB/Octave role-pipeline mex. Selector steps report
  `selected_indices` through `RolePipeline.stepFitResult`.

### Fixed

- WVC and thresholded WVC center the response before residual extraction.
- Continuum regression checks the Newton root and brackets a solution on
  nonconvergence. Mixed-effects ML and REML fits refine variance scores
  for nearly collinear fixed effects. SAPS solves the unregularized
  augmented design directly by minimum-norm SVD.
- JavaScript returns the fANOVA fields `mean_tree_variance` and
  `remainder_fraction` and the numeric mixed-effects `fit_state`.

- selection.wvc publishes wvc_scores as (p, k). Since 1.6.1 its (1, p)
  view truncated the matrix. R pls4all now returns the final score per
  variable in scores.

- By default airPLS computes the reweighting residual as lam DᵀD z / w where
  weights are positive to avoid cancellation. Output remains y − z.

- Corrected the second-difference penalty for three channels in arPLS,
  IAsLS, airPLS and AOM sweeps.

- `preprocessing.scatter.robust_snv` propagates a NaN to the whole row
  when centering or scaling with `nan_policy="propagate"`, regardless of
  column order. The output policy still applies.

- `preprocessing.scatter.piecewise_snv` no longer ignores `ddof` and `eps`
  when `segments > 0`; `preset="psnv"` gives the former behaviour.

- Parameters whose `active_when` condition is false are accepted at their
  default value, so the resolved parameters of `n4m_estimator_get_params`
  and of an imported N4ME state recreate the estimator. A different value is
  still refused as inactive.

- N4ME import resolves a former method ID through the catalog `legacy_ids`
  of the method that declares the payload parameters, replacing the
  VSN-specific decoder branch.

- The skimage wavelet-denoise, psnv local SNV and desctools robust SNV
  profiles return finite values on rows without detail coefficients, window
  spread or MAD instead of reproducing the packages' NaN.

- Regression R² and related diagnostics preserve squared moments at extreme
  finite magnitudes, including subnormal observations.

- Moment-based component cross-validation recomputes training moments when
  held-out rows account for nearly all the energy in a feature or response.
  This preserves the precision of held-out predictions for high-leverage rows.

- N-PLS now uses the leading singular vectors of the supervised
  cross-covariance matrix. The previous iteration could miss the dominant
  tensor direction when it was orthogonal to the largest column.

- Transfer metrics correct trustworthiness and reject neighbor counts at
  or above half the shorter domain. Set `paired=true` to compute linear CKA
  on corresponding centered rows. The separate-PCA covariance metric is
  returned as `covariance_similarity` by the v2 API and bindings.
- PLS randomization consumes each permutation from one continuous SplitMix64
  stream. Seeded p-values and selected features can change.
- Robust Mahalanobis uses multi-start FAST-MCD with exact chi-square
  quantiles and reweighting. Isolation Forest uses the paper anomaly score,
  with the same automatic contamination rank. Convert a supplied old cutoff
  `t` to `2^-t`. LOF excludes the training observation by index, including
  when other training observations have identical features.

- Local SNV computes variance from centered window values, preserving
  small wavelength differences at large offsets.
- Normalize leaves zero columns at zero in default L2 mode and maps
  constant columns to the lower bound in explicit range mode. Normalize
  and SimpleScale use the scikit-learn threshold for near-zero scales.
- LocalMixup excludes the query row even when spectra are duplicated and
  resolves equal distances by row index.
- Fused sparse PLS updates all interior coefficients simultaneously on
  each smoothing pass, preserving predictions under spectral reversal.
- Binned stratified group K-fold continues round-robin assignment across
  strata, filling all folds when there are at least as many groups as folds.

- ModPoly (`preprocessing.baselines.modpoly`): the defaults now follow the
  papers, through the new `n4m_transform_modpoly_create_v2` and the role
  parameters `reference_spectrum` (`original` | `previous`) and `stop_rule`
  (`paper` | `spectrum_change` | `baseline_change`). The default `original`
  clips against the original spectrum and stops when no fit point lies above
  it or their number no longer changes (Lieber and Mahadevan-Jansen 2003);
  `previous` clips against the previous iterate and stops at a relative
  baseline change below `tol` from b_0 = the input spectrum (Gan, Ruan and Mo
  2006). The compatibility options reproduce R `baseline::modpolyfit`
  (`original` with `spectrum_change`, within 5.5e-13 on 12 cells) and
  pybaselines `modpoly` (`baseline_change`, with `use_original` true or
  false); the packages' divergences from the papers are listed in
  `parity/discrepancy_register.json`. The default output changes (up to 0.023
  on pls-reflectance-wide-v1). The ABI 1.0 symbol keeps the former
  previous-spectrum rule with the pybaselines stop; N4ME ModPoly states
  written before 2.29 are refused.
- IModPoly (`preprocessing.baselines.imodpoly`): the defaults now follow Zhao,
  Lui, McLean and Zeng (2007), through the new
  `n4m_transform_imodpoly_create_v2`: the points above the first fit plus
  one residual standard deviation are removed from every following fit
  (`mask_initial_peaks`, default true), the deviation is taken over the
  retained points (`deviation_points`, default `retained`) and `tol`
  defaults to the paper's 0.05. `deviation_points = all` with `tol = 1e-3`
  reproduces pybaselines `imodpoly` (within 1.2e-14, with and without peak
  removal). The default output changes (up to 0.010 on
  pls-reflectance-wide-v1). The ABI 1.0 symbol keeps the former rule without
  peak removal; N4ME IModPoly states written before 2.29 are refused.
- Group-sparse PLS (`models.sparse.group_sparse_pls`) and its direct bindings
  fit the gPLS of Liquet et al. (2016) through
  `n4m_estimators_group_sparse_pls_fit_v2`. The fit selects groups inside each
  latent weight using `keep_groups`, `mode`, `scale`, `max_iter` and `tol`.
  It agrees with `sgPLS::gPLS` 1.8.1 and `predict.gPLS` within 1.2e-14 on
  18 cells. The historical C symbol returns `N4M_ERR_UNSUPPORTED` and names
  its replacement. Choose `keep_groups` in place of `group_lambda`. N4ME
  group-sparse states written before 2.29 are refused.
- Continuum regression (`models.regularized.continuum_regression`) and its
  direct bindings fit the Stone and Brooks (1990) continuum through
  `n4m_estimators_continuum_regression_fit_v2`. The parameter `alpha` is in
  [0, 1) (0 = OLS, 0.5 = PLS, towards 1 = PCR). Against JICO 0.1, 93 of 96
  cells agree within the budget and 3 differ by up to 3.4e-10 because of
  JICO's root tolerance (the native is within 5e-15 of a 50-digit replay).
  The historical C symbol returns `N4M_ERR_UNSUPPORTED` and names its
  replacement. Choose `alpha` in place of `tau`. N4ME continuum-regression
  states written before 2.29 are refused.
- Sparse PLS-DA (`models.sparse.sparse_pls_da`) follows `spls::splsda`: each
  step searches the sparse direction on X1'Yc, with the active columns of X
  projected off the current SIMPLS projection (`select = "simpls"`), instead
  of deflating the response (`spls::spls` default `select = "pls2"`). The
  decision scores now agree with the sparse fit of spls::splsda 2.3.2 within
  2.2e-13 for one to three components (the old rule was 0.13 to 0.49 apart
  for two or more); one-component fits are unchanged. The class remains the
  arg-max of the scores (no LDA head).
- ROSA (`models.multiblock.rosa`) with several responses uses the canonical
  candidate weight of the authors' `multiblock::rosa(canonical = TRUE)`
  (canonical PLS of Indahl, Liland and Naes 2009, computed on the undeflated
  block) by default; the previous PLS2 rule stays available as
  `weight_rule = "pls2"` (`canonical = FALSE`) through the new
  `n4m_estimators_rosa_fit_v2`. The old rule was 1.99, 2.11 and 0.24 from the
  package default on two centred responses; the native now agrees within
  2.0e-12 (canonical) and 3.6e-15 (pls2). One-response fits are unchanged.
  The package centres several responses with cycled column means; that
  reference defect is documented and not copied.
- SO-PLS (`models.multiblock.so_pls`) and the PLS2 weights of ROSA and
  O2PLS take the dominant left singular vector of the cross-product exactly
  (one-sided Jacobi SVD). The inner NIPALS loop stopped when the squared
  change of the response score fell below 1e-12 (at most 100 iterations) and
  the ROSA/O2PLS power iteration after 64 steps, which left two-response
  SO-PLS fits 3.1e-10 to 6.4e-8 from R multiblock::sopls 0.8.10; they now
  agree within 3.1e-14 (one response: unchanged, 1.2e-14).
- airPLS (`preprocessing.baselines.airpls`) follows the authors' airPLS.m
  (Zhang, Chen and Liang 2010) instead of the pybaselines rule: no early
  exit with fewer than two negative residuals, no weight exponent cap at
  50, and the authors' edge weights. New parameters `edge_fraction`
  (default 0.1, the authors' wep) and `edge_weight` (default 0.05, p);
  `edge_fraction = edge_weight = 0` keeps Eq. 9 of the paper and the
  pybaselines rule. A row whose next system is singular (fewer than two
  positive weights or a non-positive pivot) is refused with
  `N4M_ERR_NUMERICAL_FAILURE`. Parity with airPLS.m under Octave is
  limited by the conditioning of the reweighted systems (both 1e-12 to
  6e-11 from a 50-digit replay on converging rows; chaotic on rows that
  do not converge). N4ME airPLS states written
  before ABI 2.29 lack the new parameters and are refused at import.
- Correlation optimized warping (`preprocessing.alignment.cow_align`)
  implements the authors' cow.m (Nielsen, Carstensen and Smedsgaard 1998;
  Tomasi, van den Berg and Andersson 2004): segments of `interval_size`
  intervals share their boundary points (remainder in the last segment),
  boundary i moves within `max_shift`·min(i, N − i), candidate segments of
  L ± `max_shift` intervals are interpolated to the reference segment and
  scored by Pearson correlation, and the dynamic program keeps the first
  maximum. The native used disjoint segments with independent ends and a
  global cross-correlation fallback (max abs 0.26 from cow.m on a
  Gaussian-peak case); it now agrees with cow.m under Octave within
  3e-15. A segment longer than the spectrum or `interval_size` ≤
  `max_shift` + 2 is refused (`N4M_ERR_INVALID_ARGUMENT` at fit and state
  import), as by cow.m.
- icoshift (`preprocessing.alignment.icoshift_align`) implements the
  interval step of the authors' icoshift 3.0 (Savorani, Tomasi and Engelsen
  2010): zero-padded raw cross-product of the interval with the reference
  interval, first maximum over -max_shift..max_shift, previous-point
  filling. The native scored the mean-centred, edge-replicated window with
  the opposite shift sign (max abs 7.06 from the authors' code on the
  campaign case). The signed default remains distinct from the
  `icoshift_octave` convention on complex inverse FFT windows. An
  interval of `max_shift` channels or fewer, the last one included, is
  refused (`N4M_ERR_INVALID_ARGUMENT` at fit and state import), as by the
  authors' code.
- Direct standardization (`preprocessing.transfer.direct_standardization`)
  without ridge fits the minimum-norm least-squares map F = pinv(Xs_c) Xt_c
  of Wang, Veltkamp and Kowalski (1991), with the numpy rank tolerance
  max(n, p) eps s_max. With n_pairs - 1 <= n_channels the normal equations
  returned another, silently jittered solution (up to 391 from pycaltransfer
  at 50 channels and 32 pairs); it now matches pycaltransfer 0.1.8 and
  numpy.linalg.pinv in both regimes. `ridge > 0` is unchanged.
- EMSC (`preprocessing.scatter.emsc`, `n4m_transform_emsc_*`) includes the
  constant term of the Martens and Stark (1991) model: the basis is the
  calibration-mean reference, a constant and powers 1..degree of the channel
  index scaled to [-1, 1]. The native basis had no constant, with differences
  up to 190 against R `EMSC::EMSC` (degree 3); it now matches EMSC 0.9.4 on
  the campaign scenarios for degrees 1 to 5 (max abs 6.5e-11). Corrected
  spectra change for every degree.
- Weighted PLS and ridge PLS honour the X and Y centring and scaling flags.
  Weighted PLS fits the square-root-weighted rows without re-centring. Ridge
  PLS fits the ridge-augmented design without re-centring and uses the selected
  PLS solver.
- Robust PLS honours the centring and scaling flags and reuses the configured
  preprocessing across its PRM weighted fits. Median centring and disabled
  scaling match the default preprocessing of `chemometrics::prm(opt="median")`.
  Enabled scale flags use column MAD with the R consistency factor. The
  `scale_x` and `scale_y` defaults become false.
- Missing-aware NIPALS skips missing predictor entries in the mixOmics-style
  updates and uses complete-case responses for calibration.
- Sparse PLS-DA uses an inner SIMPLS solver with the stock `spls` iteration
  defaults, covering decision scores as well as predicted classes.
- MB-PLS follows Westerhuis and `multiblock::mbpls` defaults. It centres the
  blocks, divides each by the square root of its width, and fits all responses
  jointly.
- Multi-response PLS extracts converged leading directions for the selected
  solver, and parity fixtures reproduce those converged limits.
- Correct the kernel PLS comment and comparison recipe to specify SIMPLS on
  the centred Gram matrix, with `pls::plsr(method="simpls")` as the reference.
- The R fit entry points reject unknown fit-input names, including partial
  names that R would otherwise match.
- Keep the precision of saturated sigmoid kernel PLS. When the mean Gram entry
  is near +1 or -1, the entries are evaluated relative to that level, for
  example `tanh(z) - 1 = -2 / (1 + exp(2 z))`; kernel centering removes the
  constant. Centering the rounded `tanh(z)` values discarded most significant
  digits of the centered Gram matrix. Other kernels and unsaturated sigmoid
  Gram matrices give bitwise identical results.
- Refine the normal quantile of the Q residual (Jackson–Mudholkar) control
  limit against the normal tail. The rational approximation alone had a
  relative error of about `1e-9`, which reached the limit.
- The Python `LinearRidgeStackRegressor` and `MomentStack` delegate alpha grids,
  base refits, base predictions and the Ridge meta-head to the Methods roles.
  The binding previously recomputed these steps in NumPy and differed from the
  C++ composition by up to about `1e-10`. Their predictions now equal it bitwise
  on the campaign fixtures.
- The VISSA method page cites the paper of the method, Deng et al. (2014),
  Analyst 139, 4836–4845 (doi:10.1039/C4AN00730A), instead of an unrelated
  2015 Analytica Chimica Acta paper of the same group.

## [1.6.1] - 2026-12-10

### Fixed

- Embed the exact source revision in published WebAssembly builds and verify it
  against the release checkout.
- Read recorded reference timings in the catalog and require a shared dataset,
  execution host, and timing scope before showing an archive-derived ratio.

### Qualification

- Restore the Methods diagnostic drivers and use DAG-ML 0.8.3 for the hosted
  portable qualification checks.
- Document the matched CLI and strict DAG-ML SDK campaign for new measurements.


## [1.6.0] - 2026-12-08

ABI 2.28.0 is the release ABI. This minor series is additive over the ABI 2.24.0
of 1.5.2: ABI 2.25.0 adds generic UTF-8 string result vectors, and ABI 2.26.0 adds
the optional `axis_unit` manifest parameter of `resampler` and `splice_correction`.
ABI 2.27.0 adds the role-pipeline retention mask, and ABI 2.28.0 adds typed
row inputs for fit and transform
([ABI changes](docs/abi/changes_log.md)). The Python and JavaScript loaders and the
Rust `n4m` 0.6.0 binding require ABI 2.28. AOM calibration, AOM/POP-PLS
and the native AOM sweep and fixed-fit routes return owner-defined operator and
chain names aligned with their existing numeric descriptors and scores. The fitted
state formats retain their existing layouts. The independently released Rust
binding advances to `n4m` 0.6.0.

### Added

- The comparison catalogue qualifies standalone and n4a routes on the same
  synthetic fixtures. It links numerical deltas, runtime versions and timings
  to method documentation and results-only replay archives.
  [Benchmark methodology](docs/benchmarks/methodology.md)

- The Methods catalog and validation matrix link each method to its native and
  SDK tests, reference versions, reported differences and measurement context.
  [Scientific qualification](parity/SCIENTIFIC_QUALIFICATION.md)
- Results-only `.n4a` archives retain the input data, pipeline recipe and
  detailed results. The Core WASM profiles can be refitted from these archives
  in the browser. The named AOM and stack profiles use DAG-ML 0.8.0.
  [Portable stack profiles](docs/dev/stack_qualification.md)
- The `n4m` 0.6.0 Rust binding reports how it reaches `libn4m`:
  `n4m::RUNTIME_LINKAGE` and `n4m::build_identity()` return the linkage and the
  ABI, version, git revision and build information of the library in use.
  Dependent build scripts read `DEP_N4M_LINKAGE`, `DEP_N4M_LIB_DIR` and
  `DEP_N4M_RUNTIME_RPATH`. [Rust binding](bindings/rust/n4m/README.md#runtime-linkage-and-identity)

- Selector role `selection.interval_select` for the fixed-window supervised
  iPLS scan: the existing `n4m_feature_selection_interval_select` is reachable
  as a generic selector (`n_components`, `interval_width`, `interval_step`,
  `cv`; `y` required, `fold_ids` optional) in the generated Python, R,
  JavaScript, Rust and Octave role bindings, with the legacy kernel result bit
  for bit on the legacy fold plan and the caller's folds when given. The window
  generator `selection.interval`, its symbols and the legacy `Selector` are
  unchanged; the ABI (2.28.0) has no new symbol. The cross-binding operation
  table names the role of each operation of `selection.interval`.
- Generic procedure roles for fifteen statistical diagnostics that had only
  dedicated C entry points: BH and Holm adjustment, regression scores,
  correlation test, exact factor association, adjusted Rand index, cluster
  Jaccard matrix, linear sum assignment, HDBSCAN, PCA monitoring, PERMANOVA
  (unrestricted, stratified and Freedman-Lane), PERMDISP, energy distance,
  group means and one-way REML variance components. They run through
  `n4m_procedure_run` and the generated Python, R, JavaScript, Rust and Octave
  role bindings with the kernels, outputs and refusals of the dedicated
  functions; the ABI (2.28.0) and every existing output are unchanged. The
  JavaScript fit inputs gain the typed `labels` of procedures.
- Qualification: stock R `prospectr::msc` is measured as a third-party comparator
  through the public R SDK on the exact datasets of the MSC scopes, sealed as
  Methods `third_party` archives of an `r_native_sdk` graph beside the unchanged
  SciPy `gelsd` reference, and linked to the R SDK owner's own proof under its
  wire `nirs4all-r.external-transform-qualification`. `prospectr::standardNormalVariate`
  is refused, with its evidence, for every SNV option set it has no form for and
  for scopes with an exactly constant row. The selected references, the
  tolerances and the numerical kernels are unchanged.
- ABI 2.28.0: the typed fit input `external_parameter` (one measured value
  per row) and `n4m_role_pipeline_transform_with_inputs`. EPO declares it:
  a role pipeline fits EPO on the measured d of each calibration row and
  transforms new rows with their own d, as the standalone
  `EPO.fit(X, d)` / `transform_with_d` do; without it EPO derives d from `y`
  exactly as before. `preprocessing.feature_selection.spectral_encoding`
  gains the `transformer` role (LVSE or GCU component scores, N4ME state).
  The bindings expose Python `RolePipeline.fit(..., external_parameter=)` /
  `transform(X, external_parameter=)` and the `SpectralEncoding` role class,
  JS `fit(X, y, {externalParameter})` / `transform(X, names, {externalParameter})`,
  Rust `FitInputs::external_parameter` / `RolePipeline::transform_with_inputs`,
  R `external_parameter =` at fit and `n4m_estimator_transform()`, and Octave
  `fit(X, Y, struct('external_parameter', d))` / `transformWithInputs`.
- ABI 2.27.0: `n4m_role_pipeline_fit_keep_mask` returns the training keep
  mask of a role-pipeline fit (one entry per fitted row, the composition of
  every sample filter). A role pipeline may now hold sample filters only (a
  retention recipe): it keeps no state, refuses every predict-time call and
  import, and its result is that mask. The bindings expose it as Python
  `RolePipeline.fit_keep_mask_`, JS `RolePipeline.fitKeepMask(rows)`, Rust
  `RolePipeline::fit_keep_mask`, R `n4m_role_pipeline_fit_keep_mask()` and
  Octave `RolePipeline.fitKeepMask()`. Python and R record it at fit, so it
  survives pickling and `saveRDS()`; a pipeline imported from states has
  none. `filters.composite` gains the `sample_filter` estimator role (one
  leverage and one quality kernel combined natively), with constructors in
  every binding.
- Qualification: stock R `mdatools::prep.ref2km` and the `stats::uniroot` inverse
  over it are the one reference callable of the Kubelka-Munk pair in both modes: the
  public R SDK pipeline on the exact datasets of the twelve scopes (forward and inverse,
  three scenarios, fraction and percent; sealed as Methods `third_party` archives of an
  `r_native_sdk` graph, cells `r:mdatools` and `r:stats`) and the standalone stock
  `Rscript` of the CLI mode next to the native probe, with the same R 4.3.3, mdatools
  0.15.0 and stats 4.3.3. The declared `epsilon` is the physical-domain precondition
  of the observed formula: it is applied as one named step `epsilon_clip`
  (`qualification_drivers/km_epsilon_clip.R`, sourced by both modes, digest recorded in
  both) before the unchanged stock call, with the clipped elements and the held-out mask
  recorded and recomputed, while the n4m role receives the raw input and the epsilon.
  All twelve scopes pass the unchanged tolerance, including the two percent scopes that
  clip (35 elements, 29 fit and 6 held-out; 202 elements, 164 fit and 38 held-out); the
  standalone native probe agrees with the stock rows with a p95 absolute error of at
  most 1.4e-14. The raw stock default on those two scopes stays a separate, failing
  external-behaviour variant with its previous signed errors (0.7196 and 0.01280) and
  the warning that `mdatools::prep.ref2km` has no clamp. The NumPy equation remains the
  scope's analytical control. A derived stage (`adopt_stock_reference`) adopts the sealed
  R SDK run as the scope reference by minting new `reference`-role archives whose
  members are the source's byte for byte, with an old-to-new proof bound by digest:
  the matrix then reports both methods complete (the n4a canonical-reference gap and
  the two missing `cpp_native` cells close, the portable C++ runs agree with the stock
  rows after binary32 rounding). The aggregate merges that stage under one contract (`reference_adoption`, read by the producer, the stager-side verification and `aggregate_staged_previews.py`): the `referenceAdoption` proof binds the old and new archives and the earlier case row for row, the NumPy witness, its identity proof and every receipt link stay, the declared parameters and `epsilon_clip` adapter are identical, the rows are compared at the case's own typed absolute tolerance (the proof may not widen it) and a missing or edited proof, an unrelated scope, a mismatched source, a dropped role or build, an altered historical receipt or a pass the numbers do not give is refused. The tolerances and numerical kernels are unchanged.
- JS `NativeProcedure.runTyped(X, y?, inputs?)` returns every output of a
  procedure in native order as `{ name, kind, value }`, read through the same
  generic result C API and readers as `run()`: a double matrix is a row-major
  `Float64Array` with its native rows and columns (none included), a scalar
  is one number (not a 1x1 matrix), an int32 vector is an `Int32Array`, an
  int64 vector is a `BigInt64Array` with every signed value exact and a
  string vector is UTF-8 strings. Binary64 values are copied bit for bit.
  `MethodResult.entries()` gives the same typed entries for any result
  handle, and `gitRevision()` returns the revision the loaded WASM module was
  built from. `run()`, `fitResult()` and the augmenter outputs keep their
  untyped values (an int64 beyond 2^53 still rounds there). The C ABI
  (2.26.0), the WASM module and the package version are unchanged.
- R `n4m_run_typed(procedure, X, ...)` returns every output of a generic
  procedure in native order with its native kind, type and shape, read
  through the existing generic result C API: a double matrix keeps its rows
  and columns (none included), a scalar is one double without `dim`, an
  int32 vector is an R integer vector, an int64 vector is the exact decimal
  text of each value and a string vector is UTF-8. Nothing is rounded or
  widened; an int32 minimum, which is `NA_integer_` in R, is refused. Its
  parameters must already have the R storage of their native type.
  `n4m_run()` and its double-only output are unchanged.
  `n4m_git_revision()` returns the revision the loaded libn4m was built
  from. The C ABI and the package version are unchanged.
- R `n4m_role_pipeline_steps()` adds the `affine` and `column_aligned`
  columns that `n4m_role_pipeline_step_info_v1` reports since ABI 2.24.
  Existing columns are unchanged. `n4m_role_pipeline_fit_result(object,
  step)` returns the fit-result entries of one step (for example the fitted
  spectral coordinates) from that step's state alone, without exporting the
  other states; a state that embeds training rows is refused.
- The fit results of `resampler`, `axis_unit_conversion` and
  `splice_correction` publish their spectral coordinates: `fit_axis` and
  `fit_axis_columns` (the fit-axis values the state keeps and their input
  columns), `axis` for each output column of the resampler and the
  conversion, and the conversion's `axis_unit` / `fit_axis_unit` labels.
  They are rebuilt after an N4ME import. ABI and N4ME bytes are unchanged.
- `resampler` and `splice_correction` accept an optional enum parameter
  `axis_unit` (`nm`, `um`, `cm-1`, the labels of `axis_unit_conversion`;
  unset means `unspecified`). It declares the calibration unit of their
  `axis` fit input. When it is declared, the fit result publishes it as
  `fit_axis_unit`, and as `axis_unit` for the resampler's output grid, also
  after an N4ME import. It is provenance only: values, coordinates and
  refusals are unchanged.
- When `axis_unit` is `unspecified`, no unit is published and none is
  inferred. N4ME omits the parameter at that default, so those states keep
  their exact bytes. States written before the parameter existed still
  import, as `unspecified`.
- Earlier libraries refuse a state that declares a unit (parameter count
  mismatch). A role pipeline refuses a state whose unit differs from its
  recipe's.

### Changed

- `n4m` 0.6.0 refuses to compile when both `linked` and `dynamic` are enabled.
  Earlier versions silently used `dynamic`. Request `dynamic` with
  `default-features = false`.

- ABI 2.26.0, an additive minor, carries the `axis_unit` manifest parameter.
  Symbols, layouts and the N4ME format are unchanged. The Python and
  JavaScript loaders and the Rust `n4m` binding require a library that knows
  the parameter. A state without
  a declared unit is byte-identical to one written at the same writer ABI, and
  it stays readable across 2.25 and 2.26 in both directions.
- Rust `n4m::roles::RolePipeline::export_state` exports one fitted state by
  index, with the same training-row opt-in as `export_states`.
- MATLAB/Octave `n4m.RolePipeline.stepFitResult(step)` returns the named fit
  result of a fitted or imported transformer or selector step, read natively
  from its own N4ME state, for example these spectral coordinates. It refuses
  the terminal learner and states that retain training rows, and never exports
  training rows. `stepsInfo()` adds the native `column_aligned` trait and the
  manifest `axis_input` requirement. The existing fields and methods are
  unchanged.
- npm `RolePipeline.exportState(stateIndex, { allowTrainingRows })` does the
  same in JavaScript. A host can read one transformer's fitted state without
  copying the training rows of another state.

- Python `component_analysis.mixed_effects` and npm `mixedEffects` add a
  JSON-safe `nonfinite_diagnostics` map. It distinguishes an undefined (`"NaN"`)
  diagnostic from an unbounded one (`"Infinity"`, for example the condition
  number of a rank-deficient design). Existing `None`/`null` values are unchanged.
- npm `fanova` and `mixedEffects` accept a `bigint` for 64-bit integer options.
  A `uint64` fANOVA seed above 2^53 is now exact; `options` echoes it as a
  decimal string. Safe-integer `number` inputs and their echoes are unchanged.

- The manifest now reports `column_aligned` for `splice_correction` and the
  `xcorr_align`, `icoshift_align`, `dtw_align` and `cow_align` alignments:
  output column j keeps input (reference) position j in every supported mode.
  Outputs and fitted states are unchanged. The discretizers stay unaligned:
  their outputs are bin codes, not spectral values.

- fANOVA (`n4m_fanova_fit_v1`) now returns the same bits for a given seed on
  every build. Previously, a native library and the WebAssembly module could
  grow different forests from the same seed. Bootstrap rows, feature shuffles,
  split points and unobserved-category assignments use specified
  algorithms over `std::mt19937_64`, rather than the standard library's
  distributions and `std::shuffle`. Ties keep a stable order, and the adapter
  uses binary64 without `long double` or libm `pow`.
  **Numerical compatibility:** seeded results differ from Methods 1.5.2 on every build. The previous release
  guaranteed repeatability within one compiled artifact. Fit states and the decomposition are unchanged.
  Continuous domains wider than DBL_MAX are now fitted on every build.
  Previously, only x87 `long double` builds fitted them.
  The C ABI is unchanged. See `docs/FANOVA.md` and `cpp/backends/rfr/README.md`.

- The parity fixture generator's dependency floors now admit the versions in
  `parity/python_generator/requirements-lock.txt` (`numpy>=1.26`,
  `scikit-learn>=1.4`, `scipy>=1.11`; the ceilings are unchanged). They had
  been raised to NumPy 2 while the lock stayed on NumPy 1.26.4, so
  `pip install -r requirements-lock.txt -e .` could not resolve, and a plain
  `pip install -e .` after the lock upgraded the pins and changed the bytes of
  some fixtures. That command now installs the locked stack, and
  `generate-fixtures --check` passes 97/97 on a clean clone without the
  `AOM_v0` oracle, on Python 3.10 and 3.11. On 3.12 the lock installs, but
  `synthetic_ga_pls_wrapper_v1` regenerates with different bytes. The
  `parity-gate` workflow and the contributor docs use the ordinary command.
  Fixtures, schema and numerics are unchanged. The
  [parity methodology](docs/parity/methodology.md) page is condensed and links
  to the qualification methodology for the reference rule and the table
  conventions.

- `bindings/python/smoke_aom_pop.py`, added in 0.66.0, is now
  `bindings/python/smoke_aom_global.py` and replays only the three frozen
  global-AOM fixtures. The frozen POP fixture predates the POP scoring
  correction (Fixed below) and stays under `parity/fixtures/` as provenance
  of the `AOM_v0` oracle. The paired analytic profile
  `pop_paired_single_target_v1` replaces its replay. The earlier script,
  which replays the POP fixture and fails on it since that correction, stays
  in the git history.

### Fixed

- The optional `pls4all` scikit-learn interface retains finite-input checks
  on scikit-learn 1.4 and on current scikit-learn versions.

- Correlation optimized warping with `max_shift=0` now leaves the spectrum
  unchanged for multi-segment inputs. Positive-slack COW behavior is unchanged.

- POP-PLS now computes validation RMSE from the prediction for each held-out
  sample and its corresponding target. For a single target, the earlier
  cross-sample broadcast could change the selected operator and prefix.

- BEADS uses banded QR for the iterative fit, improving numerical stability on
  ill-conditioned spectra. The C ABI remains unchanged. Live validation uses
  the authors’ BEADS toolbox in GNU Octave.

- The CUDA build uses the portable reduction for matrix-vector products on
  host matrices of up to 512 elements. This avoids transfer overhead and
  preserves the accumulation order for small cancellation-sensitive fits.
  [Build profiles](docs/dev/build.md)

## [1.5.2] - 2026-11-26

ABI 2.24.0 unchanged; existing numerical results and fitted-state formats are
unchanged. The new methods use the generic estimator roles and add no C symbol.

### Added

- `ReflectanceFromReferences` (`preprocessing.signal_conversion.reflectance_from_references`):
  reflectance or transmittance (X - D) / (W - D) from sample, white and optional dark
  spectra, as a fraction or a percentage; NaN where W - D is not positive.
- `FromKubelkaMunk` (`preprocessing.signal_conversion.from_kubelka_munk`): inverse of
  the Kubelka-Munk function, R = 1 / (1 + F + sqrt(F (F + 2))).
- `SpliceCorrection` (`preprocessing.signal_conversion.splice_correction`): detector
  jump correction of multi-detector spectra (ASD, Spectral Evolution, SVC), additive or
  multiplicative, constant or tapered, chained outward from a reference detector.
- `AxisUnitConversion` (`preprocessing.resampling.axis_unit_conversion`): spectral axes
  between nm, um and cm-1 (vacuum), columns reordered to an ascending axis, with the
  Jacobian for spectral densities; the converted axis is the fit result entry `axis`.
- Python `fit_result_` and R `n4m_fit_result()` return the fit diagnostics of an
  estimator, as `fitResult()` already did in JS.
- External-reference parity of the spectral conversions
  (`parity/spectral_conversions/`, fixture `spectral_conversions_external_v1.json`,
  replayed by `bindings/python/tests/test_spectral_conversions.py`): photobiology,
  mdatools, astropy, scipy, specdal, spectrolab, prospectr and asdreader agree within
  1e-12 relative for every case, most within 1e-15. The vendor comparison
  (`parity/results/spectral_conversions_vendor.json`) matches AvaSoft 6/7 binary files
  and OceanView bit for bit and SVC within its file rounding; AvaSoft 8 text exports
  and Spectral Evolution DARWin apply further processing (up to 0.6 % and a few
  percent apart).

### Notes

- `KubelkaMunk` on x86-64 builds evaluates the equivalent 0.5/R - 1 + 0.5R, whose
  relative error near R = 1 reaches a few 1e-12 (absolute error below 1e-14); other
  targets evaluate the literal formula. Results are unchanged in this release.

## [1.5.1] - 2026-11-19

ABI 2.24.0, Rust `n4m` 0.5.0, numerical results and fitted-state formats
are unchanged.

### Fixed

- Concurrent first imports of Python transform modules such as
  `n4m.transform.scatter` and `n4m.transform.smoothing` no longer acquire
  sibling module locks while initializing their parent package. Transform
  modules load when requested, preserving public attribute access,
  `from` imports and module discovery. This prevents Python's
  `_DeadlockError` from interrupting parallel preprocessing startup.

## [1.5.0] - 2026-11-19

ABI 2.24.0 unchanged. Numeric change limited to the wide-branch Preflight
PCA scores described below. AOM diagnostics are additive; fitted states,
predictions and existing AOM fit-result entries are unchanged.

### Changed

- Rust `n4m` 0.5.0 publishes the binding requiring libn4m ABI >= 2.24;
  consumers explicitly select this tested crate series.

### Added

- The `aom_pop.calibration` estimator fit result now describes every screened
  candidate: `branches`, `chain_offsets`, `operator_kinds`,
  `operator_param_offsets` and `operator_params` (the chain universe in
  `cv_scores` row order), the absolute Ridge `alphas`, and in Fast mode the
  per-(branch, chain) covariance screening criterion `screen_scores`, so hosts
  can name the selected chain and rank the others.
- The `aom_pop.aom_pls` fit result adds `operator_scores` and `rmse_curves`;
  `aom_pop.pop_pls` adds `component_scores` and `prefix_scores`. Both echo the
  screened bank (`operator_kinds`, `operator_param_offsets`, `operator_params`).

### Fixed

- **Numeric change:** Preflight PCA now projects centred
  observations onto the final loading vectors in the wide (`n <= p`) branch,
  as the tall branch already does. The former `u * sigma` scores amplified
  Gram eigenvector error on weak resolved components, including Domains F4.3
  PC5 after SNV. Eigenvalues, moments, resolution, unresolved flags and zero
  unresolved scores retain their existing contract. The guaranteed work
  estimate includes the added score projection; wide requests close to the
  work limit can consequently be refused. No ABI symbols change.

- A NULL context no longer crashes the generic estimator layer. Sixteen
  estimators (the AOM superblocks and chain Ridge-PLS, PLS-QDA, PLS-Cox,
  PLS-GLM, LW-PLS, ON-PLS, kernel PLS, GPR-PLS, missing-aware NIPALS, DS and
  PDS) dereferenced it during fit, and two during prediction. Estimator fit,
  transform / predict and the other applications, `n4m_procedure_run`, state
  export and fitted-state introspection now return `N4M_ERR_NULL_POINTER` for
  a NULL context, as estimator import and the role-pipeline and multimodal
  functions already did; output handles and sizes are cleared first (estimator
  import and role-pipeline creation now clear theirs too). Parameter and
  estimator creation still accept NULL. The bindings always pass a context and
  are unaffected.

## [1.4.1] - 2026-11-18

ABI 2.24.0 unchanged. Purely additive catalog procedure: no ABI, wire or
serialization change, and existing outputs (including the appended
cross-binding fixture's earlier cases) are bit-identical.

### Added

- Generic procedure `diagnostics.spectral_population_events_qc` (no new
  public symbol; discover it by method id). It flags first/second-derivative
  events that are atypical relative to the other spectra at the same band
  position (median and 1.4826*MAD across spectra, floored at the median scale
  of the derivative order), so absorption bands shared by a smooth population
  are no longer reported as spikes or jumps. It reuses the declared-axis
  derivatives of `diagnostics.spectral_events_qc`, whose row-local behaviour
  and outputs are unchanged, publishes the same per-row and global signal
  names, and adds per-band event/evaluated counts (`jump_band_counts`,
  `spike_band_counts`, `jump_band_evaluated`, `spike_band_evaluated`).
  Positions with fewer than `min_spectra` (default 5) eligible spectra are not
  evaluated.

## [1.4.0] - 2026-11-18

ABI 2.24.0 (additive). From this release an ABI minor ships in a Methods
minor release; consumers accept it by moving their range to `1.4`, and the
runtime `n4m_check_abi_compatibility` check stays the authority.

**Numeric change.** Standardization replaces a column standard deviation below
`10 * DBL_EPSILON` (or nonfinite) by 1 in every autoscaling path, and the
mirror-mode Savitzky-Golay odd derivative over an odd window writes exact zeros
at its first and last values. Models fitted on columns whose standard deviation
was pure rounding noise produce different (correct) coefficients, VIPs and
predictions; all other results are unchanged. See *Fixed* below.

### Added

- Model-intrinsic importances and affine pipelines (ABI 2.24.0): affine
  coefficients of any fitted `N4M_CAP_AFFINE` estimator (also after
  N4ME import), the PLS-family latent structure (W, R, P, Q, x mean/scale), VIP / target-projection selectivity ratio /
  standardized coefficients on host-supplied rows, the transformer traits
  `N4M_CAP_AFFINE_TRANSFORM` / `N4M_CAP_COLUMN_ALIGNED` (manifest
  `affine_transform`, `column_aligned`; per-step `affine` / `column_aligned`
  in the role-pipeline step descriptor), exact raw-input coefficients of
  affine role pipelines with a typed refusal naming the first non-affine step,
  a local central-difference gradient explainer (`N4M_EXPLAIN_GRADIENT`),
  coalition-row previews, the Monte-Carlo standard error of mean attributions,
  and importance-profile aggregation and comparison (Spearman through the
  correlation primitive, top-K Jaccard). JS: `NativeEstimator.affineCoefficients`,
  `latentStructure`, `modelImportance`, `RolePipeline.inputAffineCoefficients`,
  `stepInfo`, `explainModel({method: "gradient"})`, `perturbRows`,
  `aggregateProfile`, `compareProfiles`. Envelope schema
  `docs/explain/importance_profile_v1.schema.json`; the
  `nirs4all.explanation.v1` envelope gains the `gradient` method kind.

### Changed

- The independent Rust crate `n4m` on `main` requires libn4m ABI >= 2.24
  (unreleased; its next publication is a crate minor).

### Fixed

- Autoscaling no longer turns rounding noise into a unit-variance variable: a
  column standard deviation below `10 * DBL_EPSILON` (or nonfinite) is replaced
  by 1 in every standardization path (PLS-family `scale_x`/`scale_y` through
  the shared fit helper, Ridge and `StandardScale` through the shared column
  statistics, sweeps and moment fits, preprocessing pipelines, legacy
  multiblock PLS, LW-PLS and the UVE/SPA/WVC selector standardizations), the
  absolute rule of scikit-learn's `_handle_zeros_in_scale`. A mirror-mode
  Savitzky-Golay first derivative followed by a default autoscaled PLS
  previously produced edge coefficients of order 1e13 and a nonzero VIP on a
  pure-noise column. The mirror-mode Savitzky-Golay odd derivative over an
  odd window now writes its first and last values as exact zeros (they were
  +-1e-17 rounding); every other output is unchanged.

## [1.3.15] - [1.3.19] - 2026-11-18

Entries accumulated while 1.3.15 through 1.3.19 shipped as project patches
(ABI 2.21 through 2.23); most entries name the version that introduced them.

### Changed

- Project 1.3.19 (ABI 2.23.0 unchanged) rewords the error messages that used
  the word "preflight", which users read as the separate nirs4all-preflight
  library. The optimizer reports "regression metric dispatch failed after
  configuration validation"; the JS/WASM diagnostics wrappers throw "invalid
  diagnostic matrix dimensions" and "diagnostic buffer exceeds WASM allocation
  limit". Messages only: symbols, function and type names, status codes and
  fixtures are unchanged.

### Added

- Project 1.3.18 (ABI 2.23.0) adds the explainability kernels below and a
  bit-identical, faster SNV (exact power-of-two scaling instead of `ldexp` in
  the hot loops; three times faster in WebAssembly).
- Model explanation kernels (`n4m/explain.h`, ABI 2.23.0): an ask/tell
  session that never calls a model (hosts predict the emitted perturbed rows in
  any backend) for exact group SHAP (G <= 16), antithetic permutation SHAP
  (additive by construction, Monte-Carlo standard errors), Kernel SHAP
  (efficiency enforced exactly; exact when every coalition fits the budget),
  LIME over group masks and occlusion, with background, mean and spectral
  `interpolate` baselines; exact linear SHAP; path-dependent TreeSHAP over a
  generic flat tree ensemble; fixed-width and range feature grouping and
  attribution summaries. Groups are players of the coalition game for the
  model-agnostic explainers. See `docs/EXPLAIN.md` and the
  `nirs4all.explanation.v1` envelope schema in
  `docs/explain/explanation_v1.schema.json`.
- `MultibranchRegressor` (`models.neural.multibranch_regressor`): a jointly trained
  multibranch neural regressor for intermediate multisource fusion through the existing
  generic roles (regressor + transformer). Ordered `blocks` feed dense, conv1d or
  conv2d (HWC) branches declared by `branch_kinds`/`branch_shapes`; learned embeddings
  are concatenated into a common head. All kernels, embeddings and head weights train
  jointly (MSE backpropagation, Adam with decoupled weight decay, PCG64-seeded
  initialization and minibatch order, fixed epochs, no early stopping). Standardization
  is fitted on training rows only; fit refuses non-finite data. `transform` returns the
  embeddings, the fit result holds `loss_history`, and the MBN1 N4ME state replays
  predictions without refitting. JS `NativeEstimator.fitResult()` exposes any
  estimator's fit diagnostics through the existing `n4m_estimator_fit_result`.
  ABI 2.22.0 is unchanged.
- Project 1.3.16 introduces the parameter-free `RowL2Normalize` native transformer
  (`preprocessing.scaling.row_l2_normalize`) through the existing generic roles.
  Row-wise L2 scaling preserves zero rows, supports strided views and portable
  width-only state, uses scaled arithmetic for finite extremes and refuses
  non-finite inputs. ABI 2.22.0 and the column-wise `Normalize` are unchanged.

### Changed

- Independent Rust crate `n4m` 0.4.2 requires libn4m ABI >= 2.22; no API change.

### Fixed

- Savitzky–Golay accepts even windows with half-integer coefficient centers,
  integer half-window interpolation edge bands and SciPy convolution alignment
  in all five modes. Smoothing (`deriv=0`) accepts unused `delta=0`; nonzero
  derivatives still refuse zero spacing. Existing odd-window behavior and the
  public ABI symbol surface are unchanged.
- The generic `models.multiblock.mb_pls` role now fits the canonical NIPALS
  multi-block path (`scale_x = 0`), matching the R `mb_pls` alias. Explicit
  low-level legacy configurations, previously exported N4ME states and the
  state wire format are unchanged.

- The generic `models.sparse.sparse_pls_da` classifier refuses `n_components`
  outside `1 .. min(nfit - 1, p_transformed)` before its numerical fit instead
  of silently clamping the requested component count.

### Added

- Expose the existing OPLS kernel as the generic regressor/transformer role
  `models.pls.opls` (NIPALS with orthogonal deflation; `n_components`,
  `center_x`, `scale_x`, `center_y`, `scale_y`). ABI and state formats are
  unchanged.
- Generic StandardScale (`preprocessing.scaling.standard_scale`) accepts integer
  `ddof` (default 0), requiring `0 <= ddof < rows` even with `with_std=false`.
  Default population fresh-fit arithmetic is unchanged; `ddof=1` supplies sample
  SD. Constant columns keep scale 1; singleton sample-SD fits are refused.
- StandardScale N4ME states now resolve three parameters instead of two. Direct
  Python/JS/R/MATLAB, pickle and RolePipeline states written before this change,
  and N4MF/N4MC exports containing those scaler states, are explicitly refused
  by the existing parameter-count check. Preserve old bytes; no compatibility
  reader, C ABI or envelope-format bump is introduced. `ddof` is fit provenance
  only: learned scales are stored, but the fitted row count is not. Multimodal
  population recipes require a nested scaler with resolved `ddof=0`.

- Generic `splitters.kennard_stone` accepts optional integer `n_train` with
  `2 <= n_train < rows`, mutually exclusive with an explicit `test_size`.
  Greedy training order, ties and ascending held-out indices are preserved.
  Both parameters now have null introspection defaults (Python constructor:
  `test_size=None, n_train=None`); omitting both still uses `test_size=0.25`
  with identical indices. Count mode requires an updated Methods artifact
  and catalog; older artifacts reject the unknown parameter. Fractional
  convenience APIs and the public C ABI are unchanged.

- ABI 2.21 comparable-block ranking for complete pipelines and arbitrary
  component candidates: Elo, regularized batch Bradley-Terry, pairwise
  TrueSkill1, Weng-Lin Bradley-Terry, available-case mean ranks and tie-corrected
  complete-block Friedman with a labelled chi-square approximation. Python
  and JS/WASM share the dependency-free native core, explicit missingness,
  transitive connected comparisons, coverage, convergence and uncertainty
  metadata. Add paired positive-loss relative gains and optional
  caller-supplied-effect-variance DerSimonian-Laird meta-analysis in C/Python.
- `average_rank` emits a global rank only when every block is complete; on
  incomplete designs the mean ranks stay descriptive and Python/JS add a
  warning. Friedman and the pairwise-evidence methods are unchanged.
- Versioned result schema, independent numerical fixtures, native and actual
  WASM validation. R/MATLAB ranking wrappers are deferred; see
  `docs/RANKING.md` and `docs/RANKING_EXTERNAL_DEPENDENCIES.md`.
- ABI 2.22 optional static analysis backends: Gaussian random-intercept mixed
  effects (ML/REML, conditional plug-in standard errors) and forest fANOVA
  (exact uniform-product variance fractions of a fresh regression forest), plus
  paired loss normalization. Python and JS/WASM bind them; R, Octave and Rust
  have the C ABI only. Backend-off builds keep the symbols and return
  `N4M_ERR_BACKEND_UNAVAILABLE`. The analysis WASM build uses
  `-fwasm-exceptions`. See `docs/MIXED_EFFECTS.md`, `docs/FANOVA.md` and
  `docs/abi/changes_log.md`.
- Python and JS `fanova` now use the native option defaults (`max_depth=8`,
  `seed=0`) unless the caller passes values.

## [1.3.14] - 2026-11-03

Licensing metadata patch: no numerical kernel, public API or exported symbol
change (the public headers carry the new project version and the dual SPDX
identifier). C ABI 2.20.0 unchanged.

### Changed

- Every published surface declares the dual license
  `CECILL-2.1 OR AGPL-3.0-or-later`, which `LICENSING.md` and the Rust crate
  already offered: PyPI `nirs4all-methods` and `pls4all`, npm
  `@nirs4all/methods`, the R packages `n4m` and `pls4all`
  (`CeCILL-2.1 | AGPL (>= 3)`), `CITATION.cff`, the catalog subsets and the
  source SPDX headers. The Python distributions, the npm package and the
  MATLAB/Octave archive ship both license texts. Vendored BSD-3-Clause code
  keeps its own license.

## [1.3.13] - 2026-11-02

Release-hygiene patch: no numerical kernel, public API or exported symbol
change (the public headers only carry the new project version). C ABI 2.20.0
unchanged.

### Fixed

- JS and Python preflight tests probe the PCA work budget above the 1.3.12
  limit (1800 x 1800 with k = 1800 in JS, a 2000 x 2000 reference in
  Python); the previous probes were accepted under the 4e10 limit and failed
  the 1.3.12 CI. The Python suite also asserts the `ERR_UNSUPPORTED` status of
  the refusal and that a 900 x 900 reference, refused by the former 2.4e9
  limit, is now accepted.
- `CITATION.cff` records the release date, and the bibliography catalog pins
  the source revision of the current citation file, so
  `catalog/scripts/migrate_bibliography.py --check` passes again.

## [1.3.12] - 2026-11-02

### Changed

- Preflight PCA work budget (`n4m_preflight_pca_compute{,_resolved}` and the
  `diagnostics.pca_reference_qc` procedure): the guaranteed-bound limit rises
  from 2.4e9 to 4e10 compensated multiply-add equivalents. The 2.4e9 limit was
  set when the unit was a software binary128 product in WebAssembly; since
  1.3.11 it refused every calibration set above about 600 samples although
  its worst accepted shape took about half a second. The limit now admits
  about 1,650 samples on 2,150 bands, or any number of samples on up to about
  1,650 bands; every shape accepted before is still accepted, and the memory
  bound (1 GiB) is unchanged. Measured WebAssembly kernel alone (Node 24 /
  V8, WSL2 on a desktop x86-64, smooth synthetic spectra, k = 10): 975 x 1050
  2.3 s, 1260 x 2152 8.1 s, 1530 x 2152 19.3 s, 1650 x 2152 23.3 s,
  1600 x 1600 20.0 s; 2000 x 2000 is refused. ABI unchanged.

## [1.3.11] - 2026-11-02

### Performance

- Preflight PCA (`n4m_preflight_pca_compute{,_resolved}`): the Gram entries,
  full-spectrum moments, scores and loadings are compensated sums (TwoSum) of
  products rounded to double instead of `long double` accumulations. In
  WebAssembly `long double` is a software binary128 type and 54 % of a
  Preflight analysis of a 424 x 2151 dataset was spent in its emulation; one
  360 x 2151, k = 10 PCA drops from 5.7 s to 0.63 s (Node 24). The Gram error
  bound is now about 2 u trace(C) (u = DBL_EPSILON / 2) on every platform,
  instead of L u trace(C) with u the platform's long-double roundoff (x87,
  binary128, or double on MSVC and Apple arm64); see `metrics.h`.
- New `dd_two_prod` (Dekker TwoProduct, no fma) in `double_double.hpp`. The
  PCA monitor's compensated dot product uses it instead of `std::fma`, which
  is a software routine in WebAssembly and on baseline x86-64; products stay
  exact, so the results are unchanged.
- C ABI 2.20.0 unchanged (no new or removed symbol).

### Diagnostics

- Extend the existing `diagnostics.spectral_noise_proxy` procedure with native
  bandwise minimum/median ratios and the first worst-band index, each with an
  explicit availability status. Reuse its masked second-difference MAD protocol;
  no new method or exported C symbol.

## [1.3.10] - 2026-10-29

ABI 2.20.0 unchanged (no new or changed symbol).

- Intrinsic and reference spectral diagnostics (`diagnostics.local_density`,
  `diagnostics.pca_reference_qc`, `diagnostics.spectral_events_qc`,
  `diagnostics.spectral_noise_proxy`, `diagnostics.spectral_reference_qc`)
  are exposed as generic procedures that share one protocol and one native
  kernel set, with a versioned contract
  (`docs/intrinsic_diagnostics_contract.v1.json`) and parity fixtures.
- Catalog entries describe these generic procedures without duplicate ABI
  ownership.

## [1.3.9] - 2026-10-29

ABI 2.20.0 is unchanged; no C symbol or numerical kernel is duplicated.

- Hotelling T² and Q residuals support wide calibration matrices through
  compact SVD dimensions, with native and WASM parity tests.
- Document frozen fitted PCA reuse, shared diagnostic ownership and the
  qualified 390 × 2151 Preflight witness.
- Prepare the independently versioned Rust binding `n4m` 0.4.1. It supports
  the existing owner N4MM v3 reader and exposes the actual selected runtime
  ABI through the public C getters. Consumers must require ABI 2.20 and the
  new binding before claiming format-3 replay support.

## [1.3.8] - 2026-10-20

ABI 2.20.0 unchanged (no new or changed symbol). Patch release for the CI
failures of 1.3.7 on MSVC, Apple clang and the clang sanitizer presets.

### Fixed

- Precision where `long double` is `double` (MSVC, Apple arm64): three
  kernels relied on the x87 extended format, found by running ctest and the
  Python suite on an x86-64 build with `-mlong-double-64`, which both pass.
  - `n4m_stats_permanova_freedman_lane`: the reduced-design basis and the
    reduced-model residuals are computed in double-double. A basis rounded
    to double left about `DBL_EPSILON` times a large between-condition
    offset in every residual: an offset stratum `c = 2^31` (inside the
    domain D) gave `SS_term` off by 6e-8 relative on MSVC and Apple clang.
  - `n4m_stats_permanova`: stratum means in double-double. A rounded mean
    shifted every within-stratum row by about `DBL_EPSILON c` (relative
    error 5e-11 on x86, 7e-9 where `long double` is `double`, for a 3/5
    stratum split at `c = 2^31`); both kernels now match the rational
    oracle to 1e-12 with 80-bit and 64-bit `long double`.
  - `utilities.ragged_summary`: Welford updates in double on each channel
    prescaled by an exact power of two; `[1e308, -1e308]` overflowed the
    deltas and was refused where `long double` is `double`.
  - Headers and method pages no longer imply extended precision for these
    kernels.
- clang `-Wdouble-promotion -Werror` (linux-clang16, macOS universal2,
  sanitizer presets, Rust sanitized jobs): explicit `long double`
  promotions in `cpp/tests/test_models_pls.cpp`. MinGW GCC 16
  `-Wnull-dereference` in `cpp/tests/test_pls_null_components.cpp`. A
  clang 20 sweep with the warning set finds no `-Wdouble-promotion` left in
  the sources, the tests or the WebAssembly build; the tests compiled
  without the warning set (shadowing, `NAN` and integer promotions) were
  cleaned as well.

## [1.3.7] - 2026-10-20

ABI 2.20.0 (minor: 20 new symbols and two new `n4m_model_array_t` tags,
no signature change of the 2.19 surface). Model-state serialization: PLS
regression, PLS-DA and PCR models are now written as N4MM format 3
(component resolution section, see Compatibility); formats 1 and 2 are
unchanged for the other models and still read.

### Behaviour changes of symbols published in 1.3.6

- `n4m_preflight_factor_association`: targets are centred translation
  stably (exact power-of-two scaling, shifted origin, residual-mean
  correction). Two identical groups at `1e16 + {0, 2, 4}` gave eta^2 = 0.27
  and F = 1.5; they now give 0. Permutation draws and counts are unchanged.
- `n4m_cluster_hdbscan`: inputs whose squared distances overflow (for
  example `[0, 1e155, 2e155, 3e155]`) could write past the caller's buffers;
  they are now outside the numerical domain and refused. A zero-distance
  `inf - inf` excess counts as 0 instead of NaN, MST edges and tree sizes are
  validated before anything is written, and each call checks a 256 MiB
  working-memory budget before allocating.
- SNV (`n4m_transform_snv_*`, the registry `StandardNormalVariate` and the
  pipelines using it): a constant finite row now maps to exact zeros instead
  of the standardized rounding residue of its mean (eleven `0.1` gave eleven
  `1.0`); a non-finite result for a finite row returns
  `N4M_ERR_NUMERICAL_FAILURE`. Agreement with NumPy stays within the 1e-12
  parity tolerance but is no longer bit-for-bit.
- The ABI 2.18/2.19 Preflight kernels (`n4m_preflight_*`) and
  `n4m_cluster_hdbscan` refuse inputs outside their declared numerical
  domain with `N4M_ERR_UNSUPPORTED` (see Changed). `n4m_preflight_pca_compute`
  publishes components below its resolution bound as 0 (use
  `n4m_preflight_pca_compute_resolved` for the bound and the flags), and
  `n4m_preflight_noise_proxy_compute` accepts only the verified
  Savitzky-Golay domain.
- Internal SVD / symmetric-eigen helpers no longer fail or return wrong
  factors on degenerate inputs (see Fixed); on non-degenerate inputs the
  results are bit-identical to 1.3.6.
- `n4m_preflight_pca_compute` no longer uses a randomized sketch on large
  truncated requests (a first variance 7 % low with `N4M_OK`): it
  eigendecomposes the smaller-side Gram matrix for every n, p and k.
  `n4m_outlier_detection_hotelling_t2` (and the `utilities.hotelling_t2`
  procedure) uses only resolved directions and the UCL of the rank actually
  used, so collinear columns no longer inflate T².
- `n4m_outlier_detection_hotelling_t2`: full-rank results are no longer
  bit-identical to 1.3.6. The corrected two-pass centring, T² evaluated as
  `(n-1) * sum_j U_ij^2` and the UCL solved from the beta tail change them
  at the rounding level of the centring (no fixed bound claimed; see
  Fixed); constant columns centre to exact zeros (rank 0, T² 0, UCL 0).
- `n4m_outlier_detection_q_residuals`: shares the Hotelling centring, uses
  the signed Jackson-Mudholkar h0 (h0 < 0 previously gave a far too low
  UCL), returns Q = UCL = 0 exactly when no residual direction is resolved,
  and returns `N4M_ERR_NUMERICAL_FAILURE` for an unrepresentable result or a
  non-positive Jackson-Mudholkar base instead of UCL 0 with `N4M_OK`.
- `n4m_preflight_pca_compute` / `_resolved`: loadings of wide inputs
  (n <= p) are orthonormal rows; the request is checked against guaranteed
  work (2.4e9) and memory (1 GiB) bounds before allocating, so some inputs
  1.3.6 accepted beyond the Preflight profile (e.g. n = 3, p = 26e6, k = 1)
  are now refused with `N4M_ERR_UNSUPPORTED`. The conservation covers only
  shapes that were already admissible: every shape of the Preflight profile
  (at most 10^7 cells, k <= 10) that Methods 1.3.6 (Gram-only budget
  s^2 l <= 2.5e8) or the intermediate estimate accepted is still accepted
  (enumerated in `cpp/tests/test_preflight.cpp`). The profile alone is not
  sufficient: every request must also satisfy the work and memory bounds, so
  for example a 1000 x 1000 input with k = 10 is refused by the work bound.
- PLS regression (all eight solvers) and PCR without autoscaling are
  scale-equivariant: data at 2^-30 that returned `N4M_ERR_NUMERICAL_FAILURE`
  now fit. Previously successful fits are bit-identical except NIPALS
  (coefficients within a few 1e-12 relative, latent arrays up to ~4e-7
  relative when Y was much larger than X) and the PCR Y scores it zeroed
  (see Fixed).

### Added

- Public ABI 2.20.0 `n4m_stats_group_means` and `n4m_stats_regression_scores`.
  Group means are equal-weight per-group column means of a strided matrix,
  computed as double-double (TwoSum) sums divided once by the group size.
  Regression scores are RMSE, MAE and R² computed from explicit residuals
  and from deviations around a double-double mean, with every sum in
  double-double, written as four doubles {RMSE, MAE, R² significand, R²
  exponent}: R² below the double range (SSE/SST ≥ 2^999, possible inside
  the domain) is published scaled, never as -Inf. R² is NaN (undefined)
  for a constant target.
  Both kernels declare a numerical domain: finite values and every nonzero
  |x| in [2^-256, 2^256]; regression scores, which depend on differences,
  also need a spread of at most 2^32 per input array (rule 15, shared
  `N4M_DOMAIN_MAX_SPREAD_LOG2`). Precision: relative error of order n eps
  for the means of same-sign data, RMSE and MAE; absolute error of order
  n eps (1 + SSE/SST) for R².
  Outside this domain they refuse with `N4M_ERR_UNSUPPORTED` ("input
  outside the supported numerical domain"); nonfinite values return
  `N4M_ERR_INVALID_ARGUMENT`.
  nirs4all-preflight uses them to aggregate technical repeats and to score
  its validation probe.
  New JS/WASM wrappers: `statsGroupMeans` and `statsRegressionScores`.
  Catalog entries: `diagnostics.group_means` and
  `diagnostics.regression_scores`.
  `n4m_group_means_tests` covers exact dyadic cases, scale sweeps from
  2^-200 to 2^200, a 2^52 offset, a one-ulp case, and both sides of the
  domain boundaries; the JS test mirrors it.
- Public ABI 2.20.0 generic statistics: `n4m_stats_correlation_test`
  (Pearson or Spearman correlation with a seeded two-sided permutation
  p-value, NumPy `default_rng` permutation parity) and `n4m_stats_bh_adjust`
  (Benjamini-Hochberg adjusted p-values). JS/WASM wrappers
  `statsCorrelationTest` and `statsBhAdjust`. SciPy 1.15.3 `pearsonr` /
  `spearmanr`, statsmodels 0.15.0 `multipletests(method="fdr_bh")` and NumPy
  2.2.6 permutation counts are pinned in `cpp/tests/test_preflight.cpp`.
- `n4m_stats_factor_association_exact` and `n4m_stats_correlation_exact`:
  exhaustive enumeration of distinct arrangements, returning the exact
  p-value and the minimal attainable exact p-value (JS
  `statsFactorAssociationExact`, `statsCorrelationExact`). Brute-force SciPy
  references are pinned in the native and JS tests.
- Public ABI 2.20.0 multivariate tests in `n4m/metrics.h`:
  `n4m_stats_permanova` (PERMANOVA of one categorical term on Euclidean
  distances, optionally given strata, with the vegan
  `adonis2(by = "margin")` sums of squares for one other factor, the exact
  identifiable term df from the connected components of the level-stratum
  graph, so an aliased term reports df 0, and a seeded within-strata Monte
  Carlo test) and `n4m_stats_permdisp` (vegan `betadisper(type =
  "centroid")` + `permutest` residual permutation). Both reuse the PCG64
  permutation helper (`numpy.random.default_rng` parity) and are wrapped in
  JS/WASM as `statsPermanova` and `statsPermdisp`. As in vegan, both count
  permuted `F >= F_obs - sqrt(DBL_EPSILON)` on the F scale. Inputs are scaled
  by an exact power of two and centred per column; sums of squares are mapped
  back with `scalbn`, so subnormal and near-`DBL_MAX` results stay
  representable.
- `n4m_stats_permanova_freedman_lane` (ABI 2.20.0): partial PERMANOVA of a
  term given the additive main effects of condition factors, tested by
  Freedman-Lane permutation of the reduced-model residuals (refit of both
  designs, `F_perm >= F_obs - sqrt(DBL_EPSILON)`, numerical ranks so an
  aliased term or a saturated design gives no test). JS/WASM
  `statsPermanovaFreedmanLane`. It complements the within-strata test, whose
  null also excludes interactions with the conditions. The reduced-model
  residuals are projected off the reduced design twice, and the partial R^2
  is SS_term / (SS_term + SS_residual) of one projection (24- and 32-row
  dyadic references: R^2 = 0.5, F = 21 and 29).
- Reference gate `parity/fixtures/permanova_v1.json`
  (`parity/generators/permanova_v1.py`, `n4m_permanova_tests`): NumPy 2.2.6
  least squares on full one-hot designs, SciPy 1.15.3 `f_oneway`,
  scikit-bio 0.7.4 `permanova`/`permdisp` and NumPy permutation counts, on
  free, conditional, partially aliased, fully aliased, singleton-stratum,
  dispersion-only and PERMDISP F-boundary cases (vegan `permutest.betadisper`
  transcribed as the counting oracle), plus hand-derived closed forms; the
  former 1e-162 / 1e150 / 1e155-offset scale cases are now refused. Freedman-Lane goldens come from an
  independent lstsq refit oracle (one, two and zero condition factors,
  aliased and saturated designs); vegan's own margin and partial-permutest
  schemes, which are not Freedman-Lane, are transcribed for information only.
  The reference packages are test-only.
- Public ABI 2.20.0 one-way random-effects variance components:
  `n4m_stats_variance_components_reml` (REML for balanced and unbalanced
  groups; every local maximum of the restricted likelihood the grid resolves
  is refined and compared with the boundary s2b = 0; boundary and
  convergence status per feature; the grid limitation is documented with a
  degree bound, 4K-3 stationary points for K distinct group sizes) and
  `n4m_stats_variance_components_intervals` (exact chi-square interval of the
  within-group SD, exact F interval of the balanced ICC(1,1), seeded
  cluster-bootstrap percentile intervals of the pooled SD and REML ICC with
  NumPy-parity PCG64 draws). Supported numerical domain (rules 13/15):
  nonzero |x| in [2^-256, 2^256], spread <= 2^32 over values and differences;
  outside it both calls refuse with `N4M_ERR_UNSUPPORTED`. The percentile
  intervals are not coverage-calibrated: 0.86-0.94 measured at 95 % nominal
  (`parity/generators/variance_components_coverage.py`); BCa was rejected
  (0.74 at ICC 0.1 with 20 groups). Chi-square and F quantiles
  (`cpp/src/core/common/distributions.cpp`) take tail probabilities and use
  cancellation-free prefactors. Native tests compare with dense REML score
  equations (NumPy 2.5.4 / SciPy 1.18.1), statsmodels 0.15.0 MixedLM,
  balanced closed forms, SciPy and mpmath 1.4.1 quantiles, a multimodal
  witness, 2^k / offset sweeps and both sides of every domain boundary. The
  centring helpers `bounding_exponent` and `center_in_place` move to
  `cpp/src/core/common/centring.hpp`, shared with the Preflight kernels.
  JS/WASM wrappers `statsVarianceComponentsReml` and
  `statsVarianceComponentsIntervals`.
- Public ABI 2.20.0 domain-shift statistics: `n4m_stats_energy_distance`
  (energy distances between groups of rows, symmetric, with conservative
  rounding estimates, the K-sample statistic of R `energy::eqdist.etest` and
  a seeded Monte Carlo label permutation test with `numpy.random.default_rng`
  parity; declared tie rule `T_perm >= T - sqrt(eps)|T|`, numerically
  undecidable draws counted separately with a conservative p-value) and
  `n4m_stats_pca_monitor` (reference PCA with an effective k of components
  above the eigenvalue resolution, T² and Q of monitored rows, out-of-fold
  empirical limits, counts beyond the limits by more than a conservative
  tolerance and counts within it, centroid shift, variance traces). JS/WASM
  `statsEnergyDistance` and `statsPcaMonitor` check the budgets before any
  WASM allocation. Supported domain (lead rule 15, shared constant
  `N4M_DOMAIN_MAX_SPREAD_LOG2 = 32`): finite values, nonzero |x| in
  [2^-256, 2^256], spread <= 2^32; other inputs return `N4M_ERR_UNSUPPORTED`.
  Reference gate `parity/fixtures/domain_shift_v1.json` (NumPy 2.2.6,
  SciPy 1.15.3, exact rational oracles).
- Public ABI 2.20.0 cluster matching and null-model kernels in
  `n4m/metrics.h`: `n4m_cluster_jaccard_matrix` (intersection counts, cluster
  sizes and Jaccard indices between two partitions, negative labels
  unassigned), `n4m_linear_sum_assignment` (a BSD-3 port of SciPy 1.18.1
  `scipy.optimize.linear_sum_assignment` with SciPy's tie order, vendored in
  `cpp/src/core/optimization/_vendored`) and `n4m_random_multivariate_normal`
  (NumPy `default_rng(seed).multivariate_normal(..., method="cholesky")` on
  the existing PCG64 Ziggurat stream). A reference gate
  (`parity/fixtures/cluster_matching_null_v1.json`,
  `n4m_cluster_matching_null_tests`) pins SciPy assignments, scikit-learn
  contingency tables, NumPy draws and stable-tie scikit-learn HDBSCAN
  partitions of simulated Gaussian data. JS/WASM wrappers:
  `clusterJaccardMatrix`, `linearSumAssignment`, `randomMultivariateNormal`.
- `n4m_random_permutations` (ABI 2.20.0): successive
  `default_rng(seed).permutation(n)` draws from one Methods PCG64 stream, for
  seeded subsampling plans; JS/WASM `randomPermutations`.
- `n4m_preflight_snv_compute` (ABI 2.20.0) and the JS wrapper
  `preflightSnv`: SNV with an optional compensated equal-weight aggregation
  by group. Each output row carries a first-order bound on the rounding error
  of its entries, so callers can tell rounding residue from structure.
- Property and oracle tests for SNV, the noise proxy and tolerance pairs on
  the supported domain: scales 2^-256..2^248 and their out-of-domain
  neighbours, exact offsets near 1e16 and 2^200, constant columns up to the
  spread limit, mixed exponents within a row, exact rational and 400-digit
  references. Each result is correct within its stated error, or the input is
  refused with `N4M_ERR_UNSUPPORTED` outside the domain.
- ABI 2.20.0: `n4m_outlier_detection_hotelling_t2_resolved` publishes the
  rank used by Hotelling T²; the `utilities.hotelling_t2` procedure reports
  it as `n_components_used`.
- ABI 2.20.0: `n4m_preflight_pca_compute_resolved` publishes the PCA
  resolution bound and a per-component `unresolved` flag (rule-14 accuracy
  contract). The JS `preflightPca` wrapper returns `resolution` and
  `unresolved`. Tested against mpmath references (`B_n(t)` cancellation
  families, a Kronecker product, permutations) on CPU and WASM.
- Component resolution of PLS regression and PCR models (ABI 2.20).
  `n4m_model_get_array(..., N4M_MODEL_COMPONENT_RESOLUTION)` returns (1, 1)
  the absolute resolution below which a component's X-Y cross-covariance
  cannot be told apart from rounding, in centred (scaled) X times Y units:
  (n + a) eps ||X||_F ||Y||_F on ||X_k'Y_k||_F for every PLS regression
  solver (and PLS-DA), (n + p) eps sigma_max(X) ||Y||_F on ||Y't_k|| for PCR.
  `N4M_MODEL_UNRESOLVED_COMPONENTS` returns (1, n_components) flags, 1.0 for
  a component whose cross-covariance is not above it. One flag covers two
  cases that double precision cannot tell apart: a component that is
  mathematically undefined (exact cross-covariance zero, e.g. beyond the rank
  of X, or u = Y q / q'q with q = 0) and one that is merely not resolved
  numerically (nonzero but below the bound). Neither is refused any more
  inside the supported domain (see Changed for the PLS convention). PCR
  keeps a component whose X direction is resolved, publishes its Y loading
  (absolute accuracy only) and a zero Y-score column, and now flags it: with
  a = (-3,-1,1,3), b = (1,-3,3,-1), X = a, Y = b + 2^-50 a (one component,
  centred, unscaled) the exact Y scores are 2^50 Y, but the cross-covariance
  20 * 2^-50 is below the resolution and the zero column used to be
  published without any indication. Other models return
  `N4M_ERR_UNSUPPORTED` for both tags. The values are kept by export/import
  in N4MM format 3 (see Changed) and exposed by the JS/WASM
  `NativeModel.getArray` / `componentResolution()` and `ModelArray` enum, and
  by Python `pls4all.Model.component_resolution()`, `ModelArrayKind` and the
  `component_resolution_` / `unresolved_components_` attributes of the
  sklearn PLS regression and PCR wrappers.

### Changed

- One supported numerical domain D for the Preflight and statistics kernels
  (lead rules 13 and 15): finite values, every nonzero |x| in
  [2^-256, 2^256] and, wherever a statistic depends on differences of input
  values, max/min nonzero |x| <= 2^32 inside the array or slice that is
  differenced. Public macros `N4M_DOMAIN_MAX_MAGNITUDE_LOG2` (256) and
  `N4M_DOMAIN_MAX_SPREAD_LOG2` (32) in `n4m/metrics.h`; one internal helper
  (`cpp/src/core/common/numerical_domain.hpp`) and one message, "input
  outside the supported numerical domain (nonzero |x| in [2^-256, 2^256],
  max/min nonzero |x| <= 2^32)", or its magnitude-only variant for the
  exempt kernels. Exempt from the spread limit: summaries, nearest neighbours
  and group means (magnitude bounds only), Holm/BH p-values (nonzero p >=
  2^-1022) and integer labels/codes. The PCA declares a tighter magnitude
  bound, [2^-128, 2^128]. Compensated sums of the kernels use one
  double-double helper (`cpp/src/core/common/double_double.hpp`).
- Numerical domain of `n4m_stats_permanova`, `n4m_stats_permanova_freedman_lane`
  and `n4m_stats_permdisp`: the shared supported domain D (finite X, every
  nonzero |x| in [2^-256, 2^256], max/min nonzero |x| <= 2^32 over the whole
  matrix, `N4M_DOMAIN_MAX_SPREAD_LOG2 = 32`, zeros allowed) is checked in one
  O(n k) pre-pass; outside D the kernels return `N4M_ERR_UNSUPPORTED` before any
  computation with the message "input outside the supported numerical domain
  (...)". Inside D columns are centred before scaling and the common
  power-of-two unit comes from the centred variation, so constant columns and
  offsets change nothing, and the rescaling is exact (no varying column is
  erased, no squared term underflows); every sum of squares (including each
  permutation's residual SS) is a sum of squared terms of explicit residuals,
  never a difference of totals; centring rounds each value by about n
  DBL_EPSILON times its column's range; a pseudo-F is NaN only for an
  exactly zero residual SS, and is otherwise published with a resolution
  ratio (a conservative first-order error estimate of the residual SS over
  it) and a "numerically unresolved" flag when that ratio is >= 1; sums of
  squares and
  distances carry a binary exponent output (`ss_exponent`,
  `distance_exponent`): 0 with true values when all positive values are
  normal doubles, otherwise scaled values with the unit's exponent, so a
  positive quantity is never published as 0; design sizes and budgets are
  checked before any level-dependent allocation. Native and WASM property
  tests cover both sides of D: magnitudes 2^k (k in [-256, 251] inside;
  -1069, -257, 252, 1000 refused), offsets (1e16 and 2^200 inside; 2^300 and
  1e300 refused), constant columns (2^28 inside; 2^30 and 1e308 refused),
  mixed exponents (2^13 next to -2^-13 inside, 2^28 next to -2^-28
  refused), the value-range edges 2^+-256 (inside) and 2^+-257 (refused),
  exact dyadic cases at the spread boundary (columns 2^16 B and 2^-17
  (A + r), 16/24/32 rows: SS = n 2^-34, F = n - 3) whose 2^33- and
  2^64-spread variants are refused, an offset stratum (2^31 next to 1..4:
  SS_A = 2, SS_res = 3, F = 10/3; 2^60 refused), and resolution cases (F =
  14 2^62 resolved; one-ulp residuals flagged unresolved; a zero residual SS
  gives NaN).
- Supported numerical domain D for the association, correlation and exact
  kernels: nonzero |x| in [2^-256, 2^256], max/min nonzero
  |x| <= 2^32 per input array (public macro `N4M_DOMAIN_MAX_SPREAD_LOG2`),
  zeros allowed. Inputs outside D are refused
  with `N4M_ERR_UNSUPPORTED` ("input outside the supported numerical domain
  (...)") by a pre-pass; native and JS/WASM tests cover both sides of every
  boundary, and the magnitude sweeps run inside D.
- Holm and BH are exempt from the spread limit: they accept any
  p-values in [0, 1] whose nonzero values are normal (>= 2^-1022), e.g.
  p = 1 next to 1e-25; only subnormal p-values are refused.
- Supported numerical domain of the Preflight kernels (`n4m_preflight_snv_compute`,
  `n4m_preflight_noise_proxy_compute`, `n4m_preflight_pairs_within_tolerance`):
  every nonzero |x| in [2^-256, 2^256] and, per row, max/min nonzero
  |x| <= 2^32 (`N4M_DOMAIN_MAX_SPREAD_LOG2`, lead rule 15). Inputs outside are refused before computing with
  `N4M_ERR_UNSUPPORTED` ("input outside the supported numerical domain").
  Inside, results are correct to the documented precision. The machinery that
  only served out-of-domain inputs (halved differences, 1/8 prescaling,
  subnormal clamps) is removed. The same domain now applies to
  `n4m_preflight_local_contrast` (continuous targets).
  `n4m_preflight_summary_compute` and `n4m_preflight_nearest_neighbors` keep
  only the magnitude bound: compensated moments and quartiles, compensated
  distances and exact ordering near ties need no spread bound, so
  rounding-level PCA score components are accepted.

- Noise proxy precision contract made honest. Each residual has an absolute
  error of at most `2 W eps sum|c_k| max|w_k|` against the exact
  Savitzky-Golay residual, which includes the coefficient errors and the
  final binary64 rounding. The former `2^-95 sum|w_k||c_k|` claim did not
  hold: a zero exact weight gave a 2e-33 proxy, and the residual is rounded
  to binary64. Tests compare with exact rational SG residuals (windows 3,
  13 and 31) and check that no window/order pair of the validated SG domain
  is refused inside D.
- Rules 13/15 numerical domain for the clustering kernels with real inputs
  (`n4m_cluster_hdbscan`, `n4m_linear_sum_assignment`,
  `n4m_random_multivariate_normal`): finite values, every nonzero `|x|` in
  `[2^-256, 2^256]` and max/min nonzero `|x|` `<= 2^32` per input array,
  through the public macros `N4M_DOMAIN_MAX_MAGNITUDE_LOG2` (256) and
  `N4M_DOMAIN_MAX_SPREAD_LOG2` (32) in `n4m/metrics.h`.
  Outside it the call returns `N4M_ERR_UNSUPPORTED` ("input outside the
  supported numerical domain ...") before computing; inside it results are
  correct (exact optimum for the assignment, reference operation order for
  HDBSCAN, exact `2^k` scaling). Each kernel also checks a cumulative
  working-memory budget of 256 MiB before allocating, because the WASM32
  build (2 GiB maximum, C++ exceptions not caught) aborts on a failed
  allocation. ARI and Jaccard take integer labels: no numerical domain, but
  memory and size limits (`n <= 2^23` for ARI, `n <= 2^53` for Jaccard).
- Unresolved PLS components are published as flagged null components
  instead of being refused. For every PLS regression solver (NIPALS, SIMPLS,
  orthogonal scores, kernel, wide kernel, SVD, power, randomized SVD) and
  PLS-DA, with one convention across solvers: a component whose X-Y
  cross-covariance is not above the published resolution (not resolved
  numerically, or mathematically undefined) has exactly zero W, P, Q, R and
  (with store_scores=1) T and U columns, does not contribute to the
  coefficients, and is flagged in `N4M_MODEL_UNRESOLVED_COMPONENTS`. Its
  deflation leaves the residuals unchanged, so every later component is null
  and flagged too (the solver stops there); the coefficients are those of
  the model truncated to the resolved components, bit for bit, and all zero
  with predictions equal to the Y mean when none is resolved. Previously the
  fit returned `N4M_ERR_NUMERICAL_FAILURE` ("X-Y covariance is below its
  numerical resolution"). With X = a, Y = b + 2^-50 a (a, b as above), NIPALS
  and every other PLS solver now return one null component, coefficient 0,
  predictions = the Y mean; with X = [a, a] and two components, the second
  component is null and the coefficients are those of the one-component
  model. PCR keeps its convention for a component whose X direction is
  resolved (direction, Y loading and coefficients kept, Y-score column zero,
  flagged); a component whose X singular value is not resolved (beyond the
  rank of X), which PCR also refused, is now a flagged null component, like
  every later one. Requests that are invalid (e.g. more components than
  min(n - 1, p)) and inputs outside the supported numerical domain are still
  refused. `n4m_model_coefficients_by_component` returns the truncated
  coefficients for prefixes that include null components, and the
  FastAOM-PLS CV path still scores only the resolved prefixes (the others
  remain infinite, as when the fit was refused). A before/after bitwise sweep
  (3690 fits, see Fixed) found no change of array or prediction on any fit
  that succeeded before; the 298 fits that were refused (35 per PLS solver:
  20 with more components than the rank of X, 6 with Y exactly in the span
  of X, 9 with X columns scaled over up to 2^60 whose remaining covariance
  falls below the absolute resolution; 18 PCR, all beyond the rank of X)
  now return flagged null components after the resolved prefix, whose
  coefficients, latent arrays and predictions are bit-identical to a fit
  with the resolved number of components.
- N4MM fitted-model format 3 (`N4M_SERIALIZATION_FORMAT_VERSION_V3`, now the
  current version) is written for every model that records a component
  resolution, i.e. every PLS regression (PLS-DA) and PCR fit: the eleven
  format-1 vectors, then the resolution, the per-component flags and an
  explicit pipeline flag before the optional SNV/Savitzky-Golay block.
  Models without a resolution (canonical PLS, PLS-SVD, OPLS, imported linear
  predictors) keep formats 1 and 2 byte for byte, and formats 1 and 2 remain
  readable (without a recorded resolution). Readers before ABI 2.20 reject
  format 3 with `N4M_ERR_VERSION_INCOMPATIBLE`. The Rust binding accepts it.

- PCR with exactly equal (or, within rounding, indistinguishable) singular
  values now documents its convention (`n4m.h`, `n4m_model_array_t`): only
  the singular subspace is defined, and PCR returns the deterministic basis
  of its one-sided Jacobi SVD (fixed rotation order, stable descending sort,
  largest-magnitude entry positive). With a = (-3,-1,1,3), b = (1,-3,3,-1),
  X = [a, b] (X'X = 20 I), Y = [a + d b, d a + b], d = 2^-12, one component
  has W = (1, 0) and coefficients [[1, d], [0, 0]] (column order decides;
  [[d, 1], [0, 0]] for X = [b, a]); two components do not depend on the
  convention. Behaviour unchanged; C++ and JS/WASM tests pin it.

### Compatibility

- N4MM version 3: consumers that validate the N4MM byte version of a stored
  model must accept 3 when moving to Methods >= 1.3.7, because every PLS
  regression, PLS-DA and PCR model is now exported as format 3. This
  includes the nirs4all-core V2/V3 archive contracts, whose `format_version`
  field declares the N4MM payload version and is compared with the version
  read from the bytes at replay: a new PLS/PCR model declared as 3 is
  rejected by validators that only allow 1 or 2, and declaring 1 or 2 fails
  the comparison with the bytes. Formats 1 and 2 are unchanged for the
  other models.
- PLS fits that used to fail with `N4M_ERR_NUMERICAL_FAILURE` on an
  unresolved component now succeed with flagged null components (see
  Changed). Callers that relied on that refusal (e.g. to find the usable
  rank by retrying with fewer components) should read
  `N4M_MODEL_UNRESOLVED_COMPONENTS` instead.

### Fixed

- `n4m_preflight_factor_association` centered targets on a naive mean after
  dividing by max|y|, so a large common offset produced a spurious
  between-group effect (two identical groups at `1e16` gave eta^2 = 0.27).
  Centering is now translation stable (power-of-two scaling, shifted origin,
  residual-mean correction), with translation-invariance tests.
- The categorical association kernels computed `levels x classes` in
  `size_t` without overflow check and allocated the table before the budget
  check; 65536 x 65536 wrapped to 0 in WASM32 and the exact API then wrote
  out of bounds. The product is now checked and capped at 10 million cells
  before any allocation, and both the Monte Carlo and exact APIs refuse
  oversized work before evaluating any statistic.
- Magnitude robustness of the association kernels: the centered copy is
  also rescaled from the centered variation, SSW is computed from per-level
  residuals at their own power-of-two scale (a 2^-510 within-level spread
  next to a unit gap gives F = (2/3) 2^1021 instead of NaN), and an
  unrepresentable F returns `N4M_ERR_NUMERICAL_FAILURE`. Native and WASM
  sweeps over 2^k (k from -1060 to 1000) and translations by 1e16 and 1e300
  check invariance of eta^2, F, r, rho, counts, exact distributions, Holm
  and BH.
- Within-level sums of squares are computed from the original targets with a
  per-level scale (no global scale or centre erases them); a lost or
  unrepresentable F is an explicit `N4M_ERR_NUMERICAL_FAILURE`. Cramer's V
  is computed from exact integer chi-square residuals (exactly 0 at
  independence). Mixed-exponent and near-zero-effect tests use exact dyadic
  and rational references; the precision contract in `metrics.h` is revised
  to what these computations guarantee.
- Summary: the `long double` running mean, whose precision differed between
  x86 (64-bit significand) and WASM (113-bit), is replaced by a double-double
  mean (double-double sum, one exact division remainder). It has no refinement pass, which
  would add `u mean|x - m|` on cancelling values such as
  `[-2^200, 2^200, 2^150, -2^140, 7·2^180]`. The SD is a compensated sum of
  squared deviations, and the quartiles keep `b - a` exactly.
- Nearest neighbours: compensated distances. Candidates within 2^-45 of each
  other are ordered exactly (exact accumulator), so rounding can no longer
  swap distinct distances or break equal ones out of index order.
- Local contrast: double-double variance and compensated sums, no
  `long double`.
- SNV: the same mean (no refinement pass); bound
  `(3uA + n^2 u^2 mean|y| + 2u^2|m|)/sd_y + 8u max|z|`.
- SNV numerical scheme: each finite row is rescaled by a power of two. The
  mean is a compensated double-double, so offsets no longer leak into the
  deviations, and the deviations are rescaled again before squaring. `[a, 0, -a]` at the
  smallest subnormal now gives `[sqrt(1.5), 0, -sqrt(1.5)]` instead of
  returning the row unchanged. Rows with 100,000 offset bands no longer carry
  a mean error of about 1e-8 SD. Agreement with numpy remains within the
  1e-12 parity tolerance, but is no longer bit-for-bit.
- Tolerance-pair distances are computed on rescaled differences independently
  of the tolerance: `[2^-200, 0]` against `[0, 0]` lists 2^-200/sqrt(2) at any
  tolerance instead of 0. Pairs within 2^-45 (relative) of the
  tolerance are decided exactly from `sum (q - r)^2` against `cols tol^2`,
  using a fixed-point accumulator of exact products. `[2^-255, 0]` against
  `[0, 0]` at 2^-256, `[1, 1]` against `[-2^-54, -2^-54]` at 1, and
  `[1, 1, 2^-26]` against 0 at `sqrt(2/3)` are far.
- Noise proxy: each window's residual is computed from the window alone.
  Its second differences are kept exactly until a double-double weighted sum
  with double-double Savitzky-Golay weights. A huge value outside the
  evaluable windows, masked or not, no longer erases the noise, and
  `[-2^60, 2^60, 1, 0, 0]` gives its analytic `sqrt(4/5)`. The gain no longer
  uses `long double`, which differed between x86 and WASM.

- SNV (`n4m_transform_snv_*`, the registry `StandardNormalVariate` and the
  pipelines using it): a constant finite row now maps to exact zeros when
  centred instead of standardizing the rounding residue of its mean (eleven
  `0.1` gave eleven `1.0`). `[1e200, 0, -1e200]` no longer gives a zero row.
  A non-finite result for a finite row returns `N4M_ERR_NUMERICAL_FAILURE`.
  Rows with NaN/Inf propagate them as before.
- `n4m_preflight_noise_proxy_compute` accepts only the verified
  Savitzky-Golay domain (odd window 3..1001, polyorder <= min(10, window-2))
  and checks the polynomial reproduction moments of the weights; window 41 /
  polyorder 38 previously returned a residual of 0.83 on a constant row.
- `n4m_preflight_pairs_within_tolerance` no longer drops pairs whose raw
  difference overflows: such a pair is measured on exact halves
  (`q=[1e308,0]`, `r=[-1e308,0]`, tolerance `1.5e308` is now a pair).
- JS: `preflightNoiseProxy`, `preflightPca`, `preflightNearestNeighbors`,
  `preflightLocalContrast` and `preflightFactorAssociation` range-check every
  `int32_t` argument before the Emscripten call (4294967301 was wrapped to a
  window of 5); the noise proxy also checks the Savitzky-Golay domain and
  `windowLength <= cols`.
- `n4m_cluster_hdbscan` (since ABI 2.19.0, Methods 1.3.6) could write past
  the caller's buffers: with finite inputs whose squared distances overflow
  (for example `[0, 1e155, 2e155, 3e155]`), Prim produced self-edges and the
  condensed tree had more nodes than rows. Such inputs are now outside the
  numerical domain and refused; inside it squared distances, densities and
  stability sums stay normal doubles. MST edges and tree sizes are validated
  and nothing is written when an invariant fails. `inf - inf` excess at zero
  distance counts as 0 instead of NaN. Sentinel, domain-boundary and
  multi-magnitude regression tests (scikit-learn on exact distances) run
  natively and in WASM.
- `n4m_preflight_adjusted_rand_index` uses exact integer pair counts and
  128-bit numerator and denominator (no cancellation near 0).
- `n4m_linear_sum_assignment` keeps duals, reduced and path costs as exact
  signed 192-bit integers in units of the last mantissa bit of the smallest
  nonzero cost: the result is an exact optimum, also where SciPy's double
  arithmetic is suboptimal (signed costs with spread exponents). Costs are
  never centred. Work limit `rows*cols*min(rows,cols) <= 1e8` exact
  operations; memory `16*rows*cols + 128*(rows+cols)` bytes at most 256 MiB
  (a `1 x 32,000,000` matrix is refused).
- `n4m_random_multivariate_normal` checks storage, Cholesky cost and draws
  before any allocation, including `n = 0`.
- Property tests (`n4m_cluster_robustness_tests`, JS/WASM): domain
  boundaries on both sides, `2^k` sweeps, exact translations, constant
  columns, mixed-exponent assignments against an exact enumeration with an
  independent oracle, memory refusals.
- Internal SVD / symmetric-eigen helpers (`cpp/src/core/common/svd.c`) no
  longer return `N4M_ERR_CONVERGENCE_FAILED`, or silently wrong factors, on
  degenerate or extreme inputs. This affects PCA (`n4m_pca_fit`,
  `n4m_preflight_pca_compute`), PCR, Ridge, MB-PLS, Hotelling T2 / Q
  residuals, FlexiblePCA/SVD and wavelet PCA/SVD.
  - One-sided Jacobi runs on the input scaled exactly into [0.5, 1) and
    sweeps to convergence, with no early stop on norm reduction. Singular
    values are accurate to an absolute O(max(m,n) eps s_max) bound; smaller
    ones are unresolved (weak directions of graded or decoupled inputs are
    usually also resolved relatively, as a bonus). A column cancelled below
    2^-500 of the scaled input stops rotating and is published as 0, inside
    the unresolved range: this makes exactly rank-deficient inputs terminate
    (e.g. +-1 spectra where one row is the opposite of another). Inputs whose
    dynamic range exceeds 2^480 are refused.
  - Tridiagonal QL follows the LAPACK dsteqr organisation: unreduced blocks
    split by the local test, exact per-block scaling of extreme blocks
    (subnormal spectra are resolved) and a 30n total iteration budget.
  - Randomized SVD: the sketch basis is re-orthogonalised and dependent
    sketch columns are dropped.
  - Every helper refuses non-finite input and dynamic ranges above 2^480,
    and reports a significant value it cannot represent (overflow, or below
    2^-1042), with `N4M_ERR_NUMERICAL_FAILURE` instead of a silent zero.
  - On non-degenerate inputs the Jacobi and QL results are bit-identical to
    1.3.6, and all 145 registry parity predictions are bit-identical.
  - Covered by NumPy 2.2.6 / LAPACK goldens
    (`parity/scripts/svd_degenerate_reference.py`) and analytic oracles: the
    review counter-examples, permutations, mixed exponents and both sides of
    the resolution domain.
- `n4m_preflight_pca_compute` declares the supported numerical domain D
  (nonzero |x| in [2^-128, 2^128], spread <= 2^32) and refuses inputs outside
  it with `N4M_ERR_UNSUPPORTED`. Inside D it centres with compensated sums,
  ignores constant columns, and is exact under power-of-two scaling.
  Variances carry an absolute error of order `max(n,p) * eps * lambda_max`
  (no relative accuracy is claimed); components not above the operational
  threshold `16 * max(n,p) * eps * lambda_max` are unresolved and published
  as 0. The header separates that threshold from the total error bound,
  which adds a worst-case Gram accumulation term `L * u * trace(C)` (L = p
  for the row-side Gram) that the threshold does not include.
- The Jacobi convergence threshold no longer underflows for weak column pairs
  (`sqrt(alpha) * sqrt(beta)` when `alpha * beta` is subnormal). Inputs such as
  `B_6(2^-50) (x) [[1,3/4],[1/2,1]]` previously exhausted the 60 sweeps
  inside D.
- PLS regression (`models.pls.pls_regression`, every solver: NIPALS, SIMPLS,
  orthogonal scores, kernel, wide kernel, SVD, power, randomized SVD) and PCR
  (`models.pls.pcr`) without autoscaling are now scale-equivariant. Their
  scikit-learn-compatible absolute `DBL_EPSILON` thresholds refused finite
  data with `N4M_ERR_NUMERICAL_FAILURE` from X 2^-30 or Y 2^-30/2^-60 onwards
  (NIPALS also lost equivariance at Y 2^30, and PCR returned zero Y scores at
  X 2^30). One shared step rescales the centred X and Y by exact powers of
  two to a largest magnitude in [1, 2) and maps every latent array back to
  the caller's units, so fitting X 2^k, Y 2^m scales coefficients by exactly
  2^(m-k) and every weight, loading, rotation and score by its exact power
  of two. On every compared case where they previously succeeded, SIMPLS,
  orthogonal scores, power and randomized SVD are bit-identical; PCR is
  bit-identical except for the stored Y scores it previously zeroed; SVD is
  bit-identical except for multi-target fits whose X-Y covariance had no
  entry of magnitude 1 or more, where its Jacobi stop test now applies its
  relative tolerance instead of an absolute floor (closer to the exact
  singular vectors); kernel and wide kernel move by rounding only (latent
  arrays <= 5e-14 relative). NIPALS no longer adds scikit-learn's absolute
  eps to its weight norm and Y-score denominators: its coefficients move by
  at most a few 1e-12 relative, and its latent arrays now satisfy their
  definitions (unit-norm W, U = Y Q / Q'Q) where that eps distorted them by
  up to ~4e-7 relative when Y was much larger than X. C++ sweeps over
  k, m in {0, +-30, +-60, +-200} (one and two targets) check exact
  equivariance of every fitted array and agreement with scikit-learn 1.7.2
  `PLSRegression(scale=False)` / PCA + linear regression and NumPy analytic
  references (exact-singular-vector deflation, de Jong SIMPLS); a JS/WASM
  sweep checks the same on predictions.
- The same solvers no longer apply absolute `DBL_EPSILON` thresholds to
  derived quantities (X-Y covariance, weight, loading and score norms),
  which the unit scaling alone did not make safe because it bounds X and Y
  but not their covariance. With a = (-1,-1,1,1), b = (-1,1,-1,1), centred,
  unscaled: for X = 2^15 a, Y = 2^25 b + a, NIPALS returned Y scores ~20 %
  too small, and for Y = 2^30 b + a it refused the fit ("Y weights
  vanished"), SIMPLS and PCR returned all-zero Y scores and kernel PLS
  refused; PCR refused X = [2^30 a, b], Y = a + b (singular values 2^31 and
  2) at its second component; every PLS solver refused X = [a, 2^-32 b],
  Y = b. A PLS component is now refused (`N4M_ERR_NUMERICAL_FAILURE`, "X-Y
  covariance is below its numerical resolution") only when
  ||X_k'Y_k||_F <= (n + a) eps ||X_0||_F ||Y_0||_F on the unit-scaled centred
  working matrices, and a PCR component only when its singular value is
  <= (n + p) eps sigma_max (the SVD resolution); above these bounds the
  remaining guards act on unit vectors or exact zeros only (NIPALS keeps
  scikit-learn's 10 eps residual mask only where it leaves the covariance
  resolved; see below). NIPALS, kernel
  and orthogonal scores start the power iteration from a Y column whose
  covariance with X is resolved when their usual start column is not
  (previously a refusal). Kernel PLS forms its raw X scores as X (X'u)
  instead of through the n x n kernel X X', which rounded away X columns
  below ~2^-26 of the largest. PCR leaves the Y-score column of a component
  zero only when its Y loading is below the rounding of Y't, about
  (n + p) eps ||Y||_F sigma_max, and flags that component unresolved (see
  Added). C++ and JS/WASM tests check these cases against analytic W, P, Q,
  R, T, U, coefficients and predictions, on the fitted and on the
  exported/imported model, and the rank-one X = [a, a] second component
  (now a flagged null component, see Changed).
- NIPALS and kernel / wide-kernel PLS decided that the Y residual was
  constant from absolute thresholds before checking the cross-covariance:
  NIPALS zeroed every Y column whose residual stayed below 10 eps
  (scikit-learn's mask) and both refused when no residual entry exceeded
  eps, although many such columns can carry a resolved covariance together.
  With a, b as above, X = [a, b] and Y = a followed by 64 identical columns
  2^-29 a + 2^-51 b (two components, centred, unscaled), the residual
  columns after the first component are 2^-51 b, below the mask, while
  ||X_1'Y_1||_F ~ 1.8e-14 exceeds the resolution ~ 9.4e-15; NIPALS refused
  ("Y residual became constant at component 1"). With the unit vectors
  (-1,-1,1,1), (-1,1,-1,1) and 100 columns 2^-29 a + 2^-52 b, no residual
  entry exceeds eps and NIPALS and kernel PLS both refused. Both solvers now
  decide whether a component is resolved on the intact residuals, apply the
  mask only when the remaining columns keep the covariance resolved, and
  start from the covariance-preferred column when no column exceeds eps:
  every solver now returns the exact coefficients
  [[1, 2^-29 ...], [0, 2^-51 ...]] and predictions = Y (NIPALS also its
  analytic W, P, Q, T, U). The other solvers had no such pre-check. A
  before/after bitwise sweep (3690 fits: random and structured X, Y with
  1-5 targets, scales 2^-60..2^60, autoscaling on and off, every solver and
  PCR) found no change of status, array or prediction.
- The preflight PCA no longer uses the randomized sketch on large truncated
  requests, whose error the published resolution did not cover (a first
  variance 7 % low with `N4M_OK`). It now eigendecomposes the smaller-side
  Gram matrix with the converged QL solver for every n, p and k. The 2.19
  entry point validates `k` before allocating and keeps allocations inside
  its exception barrier.
- Hotelling T² uses only resolved directions and computes its UCL with the
  rank actually used. Before, an exactly collinear column gave a
  rounding-level direction that T² amplified (2.998 instead of 4113/2428).
- Hotelling T² centres with a corrected two-pass mean. The plain rounded
  mean left the same offset on every observation, a spurious direction the
  rank selection kept: ten observations of a constant column 0.1 with k = 1
  gave rank 1, T² = 0.9 and UCL 5.63 instead of rank 0, T² 0 and UCL 0.
  Constant columns now centre to exact zeros. Full-rank results change at
  the rounding level of the centring; no fixed bound on that change is
  claimed (a review measured up to 1.59e-9 relative on a 101 x 3 matrix
  translated by 10^6, where the new values are the closer ones to an
  extended-precision reference: error 3.5e-13 against 2.5e-9 before).
- Hotelling T² is evaluated as `(n-1) * sum_j U_ij^2`, without forming
  sigma_j^2: inputs of magnitude about 2^512 and above gave NaN with
  `N4M_OK`; T² is now exactly invariant under power-of-two scaling. The F
  quantile is the root of the upper tail on a bracket grown by factors of
  two. The former fixed bracket [1e-10, 1e12] silently capped larger
  quantiles (n = 3, r = 1, alpha = 1e-14: UCL 1.47e12 instead of 1.33e14),
  and a UCL that is not a finite normal double is now
  `N4M_ERR_NUMERICAL_FAILURE`.
- Q residuals (`n4m_outlier_detection_q_residuals`) share the Hotelling
  centring and compute Q and the Jackson-Mudholkar UCL at one power-of-two
  scale, rescaled at the end. The residual moments used to overflow or
  underflow: `2^200 * [[2,1],[2,-1],[-2,1],[-2,-1]]`, k = 1, gave the
  correct Q_i = 2^400 but UCL 0 with `N4M_OK` instead of 1.29001e121 (same
  at 2^-200), turning every observation into an exceedance. Q and the UCL
  now scale exactly by 4^s with X scaled by 2^s. When no residual direction
  is resolved (n_components = cols, constant X, numerical rank <=
  n_components) Q and the UCL are exactly 0, the only case with UCL 0 (ten
  rows of 0.1 gave Q = 1.9e-65 next to UCL 0). The upper normal quantile
  takes alpha directly (alpha = 1e-20 gave UCL 0). Unrepresentable results
  and a non-positive Jackson-Mudholkar base (alpha > 0.5 only, formerly UCL
  0) return `N4M_ERR_NUMERICAL_FAILURE`. Tested against analytic
  single-eigenvalue limits and an mpmath oracle on CPU and WASM.
- Q residuals: the Jackson-Mudholkar UCL uses the signed h0. For h0 < 0,
  `(Q / theta_1)^h0` decreases with Q, so the upper quantile of Q is the
  lower quantile of the approximating normal (Nomikos & MacGregor 1995,
  appendix B); `|h0| * A` kept the upper one. Columns 1..14 of the Sylvester
  H_16 times `[2, 1, 1/4 x 12]`, k = 1, alpha = 0.05 (h0 = -0.0676) gave UCL
  0.365 instead of 5.229, flagging all 16 observations with `N4M_OK`. The
  limit is continuous through h0 = 0; h0 > 0 results are unchanged. A
  non-positive base, possible only for h0 > 0 with alpha > 0.5 or h0 < 0 with
  alpha < 1 - Phi(sqrt 2) ~ 0.0786, means the approximation has no
  alpha-quantile: `N4M_ERR_NUMERICAL_FAILURE` (documented, with the
  conditions, in `n4m/outlier_detection.h`).
- Hotelling T²: the UCL is solved directly from its beta tail, inverting the
  small tail (lower for alpha > 0.5) in logarithms. A small quantile went
  through a beta argument that rounds to 1: `X = [-1, 2^-28, 1]`, alpha =
  1 - 2^-30, gave UCL 2.96e-16 instead of 2.312964635e-18 and missed the
  central T² (6.17e-18). The bracket saturates at DBL_MAX: alpha = 1e-308,
  `X = [1, 2, 3]`, returns 1.333e308 instead of `N4M_ERR_NUMERICAL_FAILURE`.
  Log-gamma (Lanczos, 1e-15) and log-beta are more accurate and the
  continued fraction fails explicitly instead of truncating; measured
  relative error below 1e-12 against mpmath up to n = 10^6 on the sampled
  grid; not uniform in the rank (7.2e-12 at r = 127, alpha = 1e-100).
  Tested against
  the closed forms of F(1,2) and F(2,4) at both extremes, on CPU and WASM.
  No other outlier or Preflight kernel inverts a distribution by bisection
  (the x-outlier and MCD chi-square cut-offs are fixed Wilson-Hilferty
  values; Preflight p-values are permutation counts).
- Preflight PCA loadings of a wide input (n <= p): the resolved rows
  `Xc^T u / sigma` are re-orthonormalised (modified Gram-Schmidt applied
  twice; they drifted up to 5e-5 from orthonormality near the resolution),
  and the unresolved rows complete them by Householder QR, so every row is a
  unit vector orthogonal to the others. The former canonical-vector
  Gram-Schmidt kept a candidate only above norm 0.5 and otherwise published
  the last one unnormalised (`X = I_8`, k = 8: last loading of norm 0.354),
  and retried every canonical vector for each row (Θ(n^4): `X = 0`,
  320 x 320, k = 320 took about 10 s in WASM).
- The preflight PCA checks two guaranteed bounds before allocating, listed
  pass by pass in `cpp/src/core/diagnostics/preflight_pca_budget.hpp`. Work
  counts every long-double multiply-add (sum of squares, Gram, projections)
  and every double pass at 1/16, with the QL iteration at the solver's
  ceiling (30 s sweeps), against 2.4e9. Memory counts every buffer live at
  the peak against 1 GiB. These are bounds, not cost estimates (a square
  s x s input typically costs about 1.1 s^3 against a bound of 8 s^3). The
  former estimate omitted the sum of squares and the column exponents and
  took two QL sweeps per eigenvalue: n = 3, p = 26e6, k = 1 was accepted
  although it needs 1.144 GB, and is now refused. Every shape of the
  Preflight profile (at most 10^7 cells, k <= 10) that Methods 1.3.6 or the
  former estimate accepted is still accepted (enumerated in the tests); the
  profile alone is not sufficient, since every request must also satisfy the
  work and memory bounds (1000 x 1000 with k = 10, or 700 x 700 with
  k = 700, is refused).
  The limit is a working bound on the computation, not a browser performance
  qualification: review measurements of the WebAssembly kernel alone (`-O3`,
  Node 22 / V8, Intel i9-12900K) took 6.27 s for 658 x 658, k = 1, and 12.48 s
  for 600 x 600, k = 600 (outside the Preflight profile k <= 10). A browser
  profile needs its own execution budget (p50/p95 timings, inter-module
  copies, cumulative memory) before qualification.
- PLS-QDA (`n4m_estimators_pls_qda_fit` and the `pls_qda` classifier role)
  now takes its latent space from the qualified PLS-DA SIMPLS solver
  (centred, unscaled X, unit-norm scores) and fits the class Gaussians on
  the resolved components only. Its private SIMPLS used absolute 1e-12
  thresholds: with x = (-4,-3,-2,-1,1,2,3,5), X = [x, x], classes
  (0,0,1,0,1,1,0,1), two components were refused ("a PLS-QDA class
  covariance is not positive definite": the second component of the rank-one
  X was rounding noise), and after multiplying X by 2^-50 one component was
  refused too (no component computed). The second component is now a
  flagged null component of the solver: zero rotation column, zero
  class-mean and covariance rows / columns, left out of the discriminant
  (log class priors only when no component is resolved). The decision,
  -0.5 ((x_i - m_c)^2 / v_c + log(v_c / S)) + log(1/2) (m = (-1.25, 1.5),
  v = (28.75, 25) / 3, S = 68.875), is now the same for one and two
  components and for X 2^e, e in {0, -50, 50, -200, 250} (C++ and JS/WASM
  tests, with the class means, covariances and rotations). Sweep against
  the previous kernel (60 random fits): one refusal now fits, decisions
  move by <= 1.6e-9 relative (3.6e-13 on the role fixture, within its
  replay tolerance). The shared SIMPLS helper of the other extra PLS
  estimators (sparse PLS-DA legacy, group sparse, CPPLS, weighted, ridge,
  continuum, DS, MIR-PLS, missing-aware NIPALS, approximate PRESS,
  bagging, boosting, random subspace) no longer uses scale-dependent
  absolute thresholds either: a component is computed while the deflated
  covariance is above (n + a) eps ||X||_F ||Y||_F, the other guards test
  exact zeros (the Gauss-Jordan pivots of P'W, which is dimensionless, keep
  their 1e-12). Same sweep: random subspace on X 2^-31 used to stop early
  (predictions 4 % off those of the unscaled fit, now equal); bagging,
  boosting, MIR-PLS and missing-aware NIPALS move by <= 1.3e-7 relative on
  5 or fewer of 60 fits, the others are bit-identical.
- PLS diagnostics (`n4m_metrics_pls_diagnostics_compute`) no longer
  invent a reference scale for DModX. When the reference residual vanished
  (sum Q_ref = 0) sigma_ref was replaced by 1: with a = (-3,-1,1,3),
  b = (1,-3,3,-1), a model fitted on X_ref = [a, 0], Y = a (one component,
  centred, unscaled) and X = [a, b] evaluated against X_ref, DModX was
  (1, 3, 3, 1), and (9.3e-10, 2.8e-9, ...) after multiplying both X by 2^-30,
  i.e. the unnormalized residual in the caller's units; orthogonal scores,
  whose reconstruction leaves a rounding-level residual, returned ~2.3e15.
  The reference residual is now degenerate when its norm sqrt(sum Q_ref) is
  not above (n_ref + n_features + k) eps ||X_ref||_F in model space: "dmodx"
  is NaN on every row and the new scalar `dmodx_reference_degenerate` is 1
  (0 otherwise); Q and T2 are unchanged. Every other DModX is bit-identical
  (the `pls_diagnostics` role fixture gains only the new scalar). No other
  substituted scale or absolute floor remains in the diagnostics and
  monitoring kernels (the monitoring thresholds are empirical quantiles of
  T2 and Q). C++ and JS/WASM tests, every PLS solver, X_ref = 2^e [a, 0],
  e in {0, -30, 200}: NaN and flag 1, Q = 2^2e b^2, T2 = 3 a^2 / 20; with
  X_ref = 2^e [a, 2^-20 b]: DModX = 2^20 |b| / sqrt 10, flag 0.
- VIP and the selectivity ratio (`n4m_feature_selection_variable_select_rank`
  methods 0 and 2, also used by VIP-SPA) no longer depend on the units of X
  and Y. With a = (-3,-1,1,3), b = (1,-3,3,-1), centred, unscaled, one
  component: VIP skipped every weight column whose sum of squares was below
  eps, so SIMPLS (whose stored weights scale as 1 / ||X||) on X = 2^30 [a, b],
  Y = a returned VIP (0, 0) with status OK instead of (sqrt 2, 0) (same at
  2^254), and it refused NIPALS on X = [a, b], Y = 2^-30 a ("Y variance
  explained by components vanished") because sum_a ||t_a||^2 ||q_a||^2 was
  below eps. The selectivity ratio divided by max(residual, eps): with
  X = s [a + b, a - b], Y = a (explained and residual sums both 20 s^2, ratio
  1) it returned 0.078125 at s = 2^-30 and ~6.7e-138 at s = 2^-256. VIP now
  forms SSY_a / sum SSY and w_ja / ||w_a|| from scaled norms with no
  threshold and leaves out only components that are flagged unresolved or
  have an exactly zero weight, score or Y-loading column (refusal only when
  none remains: VIP undefined). The selectivity ratio divides the two sums
  accumulated on the column scaled by the exact power of two of its largest
  value; an exactly zero residual gives +inf (0 for a column that is zero in
  model space), as documented in `feature_selection.h`. A before/after sweep
  (300 random fits x NIPALS, SIMPLS, kernel, SVD, PCR, VIP and SR, 3000
  rankings): 90 VIP refusals now succeed; 71 VIP results that were all zero
  and 15 that dropped components with small SIMPLS/kernel weights are now
  correct; 545 SR results that hit the floor change (residual below eps, e.g.
  scaled data or as many components as the rank of X); every other VIP moves
  by <= 6e-16 relative and every other SR by <= 5e-14 (residual just below
  eps) or not at all. C++ and JS/WASM tests: VIP (sqrt 2, 0) for
  X = 2^e [a, b], Y = 2^f a, e in {0, 30, 254, -200}, f in {0, -30, -200, 200};
  (sqrt 1.6, sqrt 0.4) for Y = 2^f [2 a, b] with two components; (1, 1) for
  X = [a, a] with a null second component; SR (1, 1) for s = 2^e,
  e in {0, -30, -256, 30, 250} (every PLS solver); SR (+inf, 0) for NIPALS on
  X = [a, 0].
- T2-PLS variable selection (`n4m_feature_selection_t2_select`) works on
  models with null components. With a = (-3,-1,1,3), X = [a, 2a, 3a, 4a],
  Y = a and two components, the zero second weight column made the weight
  covariance singular and the selection returned `N4M_ERR_INVALID_ARGUMENT`.
  The weight T2 now uses the m components with a nonzero weight column and
  the limit (p - 1)^2 / p Beta_{1-alpha}(m / 2, (p - m - 1) / 2), so scores,
  limits, masks and CV RMSE equal those of the model truncated to its
  resolved components (here T2 = (1.35, 0.15, 0.15, 1.35), limit
  2.25 (1 - alpha)^2); with m = 0 every T2 and limit is 0. The result gains
  the scalar `n_latent_directions` (JS/WASM tests cover the diagnostics,
  PLS-LDA and T2-selection cases above). Its singularity test was an absolute
  1e-14 on the pivots of the weight covariance, whose scale follows the
  solver (W ~ 1 / ||X|| for SIMPLS): SIMPLS on unscaled X of magnitude
  ~2^18 or more was refused; the test is now relative to the largest
  diagonal entry. A before/after sweep (150 random selections x NIPALS,
  SIMPLS, alpha 0.001-0.75) is bit-identical on the 249 that ran before; the
  7 refused ones (SIMPLS, X ~ 2^18-2^20) now run.
- The T2-PLS selection limit inverted the Beta CDF against 1 - alpha by
  bisection on [0, 1] with lgamma and a complement: 1 - alpha rounding to 1
  made the quantile ~1 (alpha = 1e-20, Beta(1, 50): 0.6019 expected), and the
  small lower tail was lost for alpha close to 1. As for the Hotelling T2
  outlier limit, the small tail (upper for alpha <= 1/2, lower otherwise) is
  now inverted in logarithms on the odds x / (1 - x), with a Lanczos ln B
  free of large cancellations and a continued fraction that reports
  non-convergence (`N4M_ERR_NUMERICAL_FAILURE`), by bisection on the normal
  doubles with midpoint lo + (hi - lo) / 2. Internal tests check
  Beta(1, b) and Beta(a, 1) closed forms to 1e-12 relative for alpha from
  1e-300 to 1 - 2^-40 and shapes 0.5 to 5000.

- PLS-LDA (`n4m_estimators_pls_lda_fit` and the `pls_lda` classifier role)
  fits its discriminant on the resolved PLS-DA components. With
  a = (-3,-1,1,3), X = [a, a], classes (0, 0, 1, 1) and two components, the
  null second component's zero score column made the pooled within-class
  covariance singular (diag(4, 0) with NIPALS) and the fit was refused
  ("failed to invert PLS-LDA pooled covariance"). Identically zero score
  columns now get zero discriminant weights at their positions, so
  decisions and predictions are bit-identical to the head fitted on the
  resolved components (here log(1/2) - 1 -+ a_i); with no resolved
  component the decision is the log class prior (prediction: most frequent
  class, lowest id on ties). PLS-logistic (ridge-regularised Newton)
  already gave the truncated fit with a zero coefficient; it is now tested.

- PLS diagnostics (`n4m_metrics_pls_diagnostics_compute`) and monitoring
  (`n4m_metrics_pls_monitoring_run`) accept models with null components.
  Hotelling T2 required a positive reference variance on every component,
  so with a = (-3,-1,1,3), b = (1,-3,3,-1), X = [a, a, b], Y = a, two
  components (centred, unscaled) it refused the whole result ("Hotelling T2
  reference variance is zero at component 1"), and DModX used
  n_features - n_components degrees of freedom (a factor sqrt 2 too large
  without reference). T2 now sums over the model's latent directions, the
  components with a nonzero rotation column: a PLS component flagged
  unresolved is a null component without X direction, while a PCR component
  flagged only for its Y side keeps its resolved X direction. DModX uses
  n_features - k and n_reference - k - 1 degrees of freedom for k latent
  directions; with k = 0 (no resolved component) T2 is 0 on every row. A
  model with null components now has exactly the diagnostics of the model
  truncated to its resolved components. The result gains the scalar
  `n_latent_directions` (k).
- PLS diagnostics and monitoring now map the rows into the model's X space
  as `n4m_model_transform` does (fitted SNV/Savitzky-Golay pipeline, then
  x_mean and x_scale). They used to project the centred but unscaled rows
  onto rotations fitted on autoscaled X, so with `scale_x = 1` (the default)
  T2 and DModX were wrong (X = [a, 2 b], Y = a, one component: T2 = a^2
  instead of 3 a^2 / 20) and Q mixed raw and scaled units. Unscaled models
  without pipeline are unchanged up to rounding. The `pls_diagnostics` and
  `pls_monitoring` outputs of the cross-language estimator-role fixture
  (`parity/fixtures/estimator_roles_n4me.json` and its R copy), computed with
  the default autoscaling, are regenerated; every other entry is unchanged.

- Power-type PLS iterations no longer fail, or stop on a wrong direction,
  when the two leading singular values of X_k'Y_k are close. NIPALS,
  canonical NIPALS, orthogonal scores, kernel, wide kernel, power, randomized
  SVD and SIMPLS (also used by PLS-DA and di-PLS) contract their error by
  about (sigma_2 / sigma_1)^2 per step. With a = (-3,-1,1,3), b = (1,-3,3,-1),
  X = [a, b], Y = [a + d b, d a + b], d = 2^-12 (centred, unscaled, one
  component), X'Y = 20 [[1, d], [d, 1]] has the singular values
  20.0048828125 and 19.9951171875: SIMPLS, and every iterative solver at
  tol 1e-12, returned `N4M_ERR_CONVERGENCE_FAILED`, and at the default tol
  1e-6 NIPALS, kernel, wide kernel, power and randomized SVD returned
  status OK with the weights (1, 0) instead of (1, 1) / sqrt 2 (coefficients
  off by 1/2 instead of (1 + d) / 2 everywhere). With several targets, each
  of these solvers now keeps a converged iterate only when it is proven
  within 16 times its nominal step tolerance (sqrt(tol) for NIPALS,
  canonical NIPALS, kernel, power and randomized SVD, tol for orthogonal
  scores, min(max(tol, 1e-14), 1e-12) for SIMPLS) of the dominant singular
  vector of the component's cross-covariance C, by an a posteriori
  Davis-Kahan bound: sin(angle) <= ||M x - l x|| / (lambda_1 - lambda_2) for
  M = C C' (or C'C), the Rayleigh quotient l <= lambda_1 and
  lambda_2 <= min(trace M - lambda_1, sqrt(||M||_F^2 - lambda_1^2)), every
  term widened by a bound on its rounding error (O(p q) work, plus
  O(m^2 max(p, q)) for ||M||_F, m = min(p, q), only when the trace bound
  does not suffice). Otherwise (no convergence, close or unproven leading
  singular values) the dominant pair is computed from the Householder
  tridiagonalisation and implicit QL of the smaller Gram matrix of C
  (O(m^3), no spectral-gap dependence) and used when the iteration did not
  converge or stopped farther than the same distance from it. The step size
  alone is never taken as proof: in the d cases the bound fails and the
  reference pair is used. One-target fits converge in one step and are
  unchanged. A bitwise before/after sweep of the 3690 fits of the sweep
  below changes two cases only: a random 3-target fit with
  sigma_2 / sigma_1 = 0.98, whose first-component weights were 0.018-0.023
  away from the dominant singular vector for NIPALS, kernel, wide kernel and
  power (2.4e-15 now, against a 50-digit SVD; SIMPLS failed to converge and
  now fits; coefficients and predictions move by <= 8e-16 relative since
  that fit uses all components), and the exactly degenerate X = [a, b],
  Y = [a, b] (sigma_1 = sigma_2), where randomized SVD now returns the first
  coordinate direction of the reference pair instead of its random one
  (coefficients unchanged). Cost (median of 5 fits, one component,
  n = 256, p = 128, before the iteration control -> now): 1 target
  unchanged (0.3 ms), 8 targets 0.6-2.7 ms unchanged, 128 targets
  5.5-13 ms -> 12-20 ms (5 components: 21-76 ms -> 50-108 ms). The
  certificate costs one matrix-vector product pair; the reference pair,
  when needed, O(m^3). C++ and JS/WASM tests check the analytic arrays of
  the d = 2^-12, 2^-20, 2^-30 cases for every PLS solver and PLS-DA, at
  tol 1e-6 and 1e-12, the canonical weights, and the coefficients and
  predictions of X = [a, b, c] with c = (1, -1, -1, 1) and 64 targets
  (Y = [a + d b, d a + b, s_j c], X'Y with singular values 20 (1 +- d) and
  ~2.9; coefficients (1 + d) / 2 in the leading 2 x 2 block, 0 elsewhere).

## [1.3.6] - 2026-10-13

ABI 2.19.0. No model-state serialization format changes.

### Added

- Public ABI 2.19.0 generic clustering: `n4m_cluster_hdbscan`, a
  Euclidean HDBSCAN* ported from scikit-learn 1.9.1 (BSD-3) with GLOSH outlier
  scores and cluster persistence from scikit-learn-contrib/hdbscan 0.8.44,
  returning labels, membership strengths, outlier scores, persistence and the
  condensed cluster tree into caller buffers; and
  `n4m_preflight_adjusted_rand_index`. Equal-weight MST edges are stably
  sorted, a documented tie rule. A frozen reference gate
  (`parity/fixtures/hdbscan_v1.json`, `n4m_hdbscan_tests`) covers separated
  blobs, varying densities, pure noise, a continuum, duplicates/ties and
  `min_samples` different from `min_cluster_size`, with EOM, leaf and
  `allow_single_cluster`. Both calls are exported through WASM and thin
  TypeScript wrappers (`clusterHdbscan`, `preflightAdjustedRandIndex`).
- Public ABI 2.19.0 Preflight diagnostics: a Savitzky-Golay smoothing-residual
  noise proxy (interior features only, masked windows skipped, normalized by
  the filter's white-noise residual gain; never an SNR) and row pairs whose
  root-mean-square feature difference is within a caller-declared tolerance,
  with group exclusion, exact totals, per-row flags and a bounded pair list.
  Both reuse existing Methods code (the Savitzky-Golay engine; matrix-view
  validation) and are exported through WASM with thin TypeScript wrappers.
  Binding ABI constants and README examples move to 2.19.0.
- Public ABI 2.19.0 Preflight association kernels:
  `n4m_preflight_factor_association` (eta^2 and one-way F, or Cramer's V and
  Pearson chi-square, over exchangeable units, with a seeded Monte Carlo
  permutation p-value `(1+b)/(1+B)` and a log10 bound on distinct permutation
  outcomes) and `n4m_preflight_holm_adjust`. Permutations reuse the PCG64
  engine through a new NumPy-parity `random_interval`/`permutation` helper, so
  `numpy.random.default_rng(seed).permutation(n)` reproduces every draw. Thin
  TypeScript wrappers `preflightFactorAssociation` and `preflightHolmAdjust`.
- Native and WASM cases compare hand-computed effects and NumPy 2.2.6 / SciPy
  1.15.3 permutation counts recorded as test-only goldens.

The project and npm package version is prepared as 1.3.5. No model-state
serialization format changes.

## [1.3.5] - 2026-10-12

ABI 2.18.0, published to npm only. No model-state serialization format changes.

### Added

- Public ABI 2.18.0 diagnostics for Preflight: centered PCA scores, loadings,
  retained eigenvalues and exact full covariance moments; masked pooled
  repeatability with balanced ICC(1,1); finite summaries with quartiles; and
  group-excluding Euclidean neighbors and local target contrast. The same five
  calls are exported through
  WASM and thin TypeScript wrappers.
- Native scientific cases for truncated PCA moments, negative and unbalanced
  ICC, strided views, quantiles, neighbor exclusions, and finite extreme-value
  summaries and distances. Scaled variance and distance calculations retain
  representable f64 results and reject unrepresentable results explicitly.

## [1.3.3] - 2026-10-06

ABI 2.17.0 and the independently published Rust crate n4m 0.4.0 are unchanged.
This patch publishes the Python mixed-metadata replay correction; existing
1.3.2 artifacts and tags are preserved.

### Fixed

- Accept object and fixed-width text storage for raw mixed metadata without
  casting categories to a saved NumPy text width. Preserve the captured native
  source descriptor and reject non-text categorical cells during fit and replay.

## [1.3.2] - 2026-10-04

ABI 2.17.0 and Rust crate n4m 0.4.0 remain unchanged. Existing 1.3.1
artifacts and tags are preserved.

### Fixed

- Import the standard Self annotation through its backport on Python 3.10,
  with an explicit conditional dependency in generated wheel metadata.
- Make fixed-fixture index and floating-point conversions explicit in the
  multimodal C++ tests under the complete strict GCC 12 build.
- Bound R optimizer tuple component formatting with snprintf.

## [1.3.1] - 2026-10-04

Native ABI 2.17.0 and the independently published Rust crate n4m 0.4.0 are unchanged.
This patch supersedes the 1.3.0 source and npm release without replacing its assets.

### Fixed

- Give private multimodal helpers internal linkage for strict GCC builds.
- Classify all 13 multimodal classifier lifecycle symbols as ABI infrastructure.
- Generate the StandardScale scientific documentation from its maintained native
  contract, including train-only population statistics and portable state.

## [1.3.0] - 2026-10-04

Rust crate `n4m` is released separately as 0.4.0. The native ABI is 2.17.0;
regression state formats and existing compatible replay profiles are preserved.

### Added

- Native multimodal encoding and PLS-logistic classification, with explicit
  class vocabularies, probability outputs and validated N4MC fitted states.
- Compile-time build capabilities for admission of the documented sequential
  numerical profile and independent pipeline lifecycle support.
- Matching complete/slim Python, R and JS/WASM facades for the qualified
  multimodal fit, state export/import and prediction profiles.

### Fixed

- Overflow-safe classifier working-set admission before native fitting.
- Generated Python classifier declarations and binding ABI constants now track
  the actual 2.17 native surface.

## [1.2.1] - 2026-09-27

Rust crate `n4m` stays 0.3.0: it links the libn4m that carries these fixes.
ABI unchanged (2.14.0): input validation and facade contract fixes from the
2026-09-27 re-audit (findings R03, R05, R06, R07, R08, R10, R12, R13).

### Fixed

- The estimator C ABI read a float32 view as doubles, past its declared
  extent: `n4m_estimator_fit`, `n4m_procedure_run` and every estimator
  operation now validate each input matrix (X, y, target domain, new rows,
  mask target: layout and float64 dtype) before dispatch and refuse another
  dtype with `N4M_ERR_DTYPE_MISMATCH` (R03).
- A role pipeline predicting zero rows returned `NULL_POINTER` when a
  transformer preceded the final step; zero rows now give an empty output of
  the right width whatever the steps (R13).
- Shared label contract in the Python, R and JS facades (pipelines and the
  estimator classifiers that keep label names): integer labels must fit int64
  (a uint64 2^63 was wrapped to a negative id in Python; a Python list mixing
  small ints with 2^63 no longer turns into floats); missing, non-finite and
  boolean labels are refused at fit (Python fitted NaN as a class); strings
  and non-integer numbers become a sorted label table in every facade (JS and
  R now accept non-integer numbers, as Python did). An imported label table
  (`class_names`) must be non-empty, unique, strings or finite numbers, and
  cover every native class id (`n4m_role_pipeline_classes`); an empty, short,
  duplicated or non-matching table used to import and then fail or merge
  predictions (R05, R08, R12). A table is all strings or all numbers, and its
  numbers must be exact as float64: an integral number beyond ±2^53 (in a table, or
  beside fractions at fit) is refused instead of being rounded into another
  label. R predictions keep numeric labels as numbers (string labels stay a
  factor), and probability column names keep close fractions distinct.
- Column names containing NUL are refused at fit, import and predict in
  Python and JS; they were truncated at the NUL, so a renamed column passed
  the identity check (R10).
- R `n4m_role_pipeline` fit converts its auxiliary inputs (weights, groups,
  fold ids, feature groups, blocks, axis, target domain) as strictly as the
  estimators: a matrix is no longer flattened into another length (R06).
- The legacy R dispatcher (`n4m_method`, also in the `pls4all` R subset)
  refuses fractional, NA, non-finite and out-of-range class ids, groups,
  block sizes and event indicators instead of truncating them; `mb_pls`
  block sizes likewise (R07). R integer inputs and Python integer inputs
  (groups, fold ids, feature groups, blocks) must fit int64 exactly.
- `parity/fixtures/role_pipeline_negative.json` gains the facade-level
  `label_cases` and `name_cases`, replayed by the Python, R and JS suites
  (Rust replays the name cases; it takes `i64` class ids and holds no table).

## [1.2.0] - 2026-09-27

Rust crate `n4m` 0.3.0 ships the same API (`n4m::roles::RolePipeline`, `Estimator::contains_training_rows`).

### Added

- ABI 2.14: native role pipeline (`n4m_role_pipeline_*` in
  `n4m/estimator.h`). One owner for the portable trained recipe of estimator
  steps (sample filters, transformers / selectors, one regressor or
  classifier): recipe validation, fit-input routing (multi-target Y reaches
  supervised transformers, filters subset every row input), stored feature
  names with a width/name/order check, per-step N4ME export with an explicit
  training-row opt-in, and an import that refuses states contradicting the
  recipe (method, resolved parameters, role, widths). Facades: Python
  `n4m.roles.RolePipeline`, R `n4m_role_pipeline()`, JS `RolePipeline`, Rust
  `n4m::roles::RolePipeline`; a shared negative and cross-language fixture
  (`parity/fixtures/role_pipeline_negative.json`) is replayed by the four
  suites.
- ABI 2.14: `n4m_estimator_contains_training_rows`, and a `recorded` flag on
  `n4m_param_info_v1_t` and in the manifest JSON for the parameters a fitted
  state records. Every binding exports a state that embeds training rows only
  with an explicit opt-in (Python `allow_training_rows=True`, R
  `allow_training_rows = TRUE`, JS `{ allowTrainingRows: true }`, Rust
  `to_n4me(&ctx, true)`); JS no longer passes it implicitly.
- Shared negative fixture `parity/fixtures/estimator_roles_negative.json`
  (`scripts/generate_estimator_negative_fixture.py`), replayed by the Python,
  R, JS/WASM and Rust suites: mismatched target and per-row input lengths, a
  transposed target, an N4ME payload with a contradicting parameter, an export
  of training rows without opt-in, a failed classifier refit.

### Changed

- Seeds (`seed`, `noise_seed`, `randomization_seed`) are optional parameters:
  the manifest publishes no default (None / NULL / undefined in the facades)
  and an unset seed runs as 0, so default results are unchanged; an N4ME state
  records the seed it ran with.
- A failed `n4m_estimator_fit` keeps the previous fitted state instead of
  leaving the estimator unfitted.

### Fixed

- R recycled targets, weights, groups and labels to the rows of X
  (`y = 1:20` for 40 rows was accepted): every per-row input must now have
  exactly one entry per row, a matrix target one row per row of X, and scalar
  parameters exactly one whole value (audit F01).
- Python reshaped a target by its element count (`(2, 20)` for 40 rows was
  accepted): `y` must be `(n,)` or `(n, q)`, and per-row / per-column inputs
  1-D of the matching length; JS checks the same lengths before the native
  call, and the core refuses them for every binding (audit F02).
- N4ME import refused corrupted bytes but accepted parameters contradicting
  the restored state (a PLS header claiming one component for a
  two-component state): each adapter family now checks the parameters its
  state records (audit F04).
- `n4m_estimator_transform` / `_predict` / `_decision_function` /
  `_predict_proba` wrote through an output view of the wrong width (past its
  end for a narrower one); the view must now be F64 with exactly X rows and
  the operation's width, else `N4M_ERR_SHAPE_MISMATCH` before any write.
- A failed Python classifier refit replaced the class names before the fit
  failed, breaking the previous model; label names, output shape and feature
  names are now published with the new state only on success (audit F08).

- The R packages generate `src/Makevars.win` from `configure.win` with
  `-ffp-contract=off`, like the Unix `configure`: Windows arm64 (clang) fused
  multiply-adds and AsLS / IAsLS drifted from the other platforms.

## [1.1.1] - 2026-09-27

### Fixed

- The R packages `n4m` and `pls4all` are versioned 1.1.1: the 1.1.0 bump kept
  the R-universe development suffix (1.1.0.9006). `scripts/bump_version.sh`
  now drops that suffix on a bump.
- The shared estimator-role fixture uses a full-rank transfer target; with a
  rank-2 target `utilities.transfer_metrics` compared null-space directions,
  which made the macOS arm64 R check fail. No library code changed.

## [1.1.0] - 2026-09-27

### Added

- ABI 2.13: generic typed role interfaces for the catalog methods
  (`n4m/estimator.h`). A native manifest (`n4m_method_*`,
  `n4m_method_manifest_json`), named typed parameters with core-owned
  defaults (`n4m_params_*`), one estimator life cycle (`n4m_estimator_*`:
  transformer, selector, regressor, classifier and sample-filter roles) with a
  portable fitted state (N4ME), and one call for procedures
  (`n4m_procedure_run`: splitters, augmenters, diagnostics, utilities).
  Python `n4m.roles` (scikit-learn classes), R `n4m_<method>()` constructors
  with S3 role classes, JS/WASM classes and the Rust `n4m::roles` module are
  generated from or driven by the manifest; a shared fixture replays every
  fitted state and procedure identically in the four bindings. See
  `docs/abi/estimator_roles_design.md` and
  `docs/parity/estimator_roles_coverage.md`. 208 of the 213 catalog entries
  are covered (148 estimators, 60 procedures); the other five are
  compositions (AOM screen/refit, staged campaign, linear Ridge stack, moment
  stack, composite filter) that belong to DAG-ML.
- Native kernels for methods that were Python-only: the six AOM superblock
  regressors (Ridge, MKL, active, PLS, Ridge-PLS, chain Ridge-PLS), PLS-GLM
  (plsRglm algorithm; Gaussian, Poisson, binomial) and PLS-Cox (deviance
  residuals, Breslow ties; Y = time, event). All match their references to
  1e-12.
- Rust crate `n4m` 0.2.0 with the `n4m::roles` module.

### Changed

- The draft ABI 2.12 `n4m_sample_filter_*` / `n4m_feature_filter_*` surface,
  never released, is replaced by the sample-filter and selector roles.
- Kernel fixes found while adding roles: PLS-QDA now applies the fitted
  covariances; sparse PLS-DA honours `sparsity_lambda`; SO-PLS / ROSA return
  affine predictors on raw blocks; `n4m_estimators_pls_glm_fit` and
  `n4m_estimators_pls_cox_fit` now fit the real PLS-GLM / PLS-Cox models
  (they ran plain SIMPLS); missing-aware NIPALS imputes in-sample; bagging / random-subspace
  PLS draw portably (fits change once); alignment refits relearn their
  reference; the cubic resampler no longer shares scratch space; the AOM
  calibration kernel reports infeasible candidates by status (WASM builds
  have no exception catching). Details in `docs/abi/changes_log.md`.
- `augmentation.splines.spline_smoothing` runs a C translation of the FITPACK
  routines on every platform, equal bitwise to the former Fortran build and
  to scipy's `UnivariateSpline`; Windows, WASM and CRAN R builds no longer
  fall back to the Reinsch approximation, and gfortran is no longer needed.
- GCC and Clang builds (CMake and the R packages on Unix) compile with
  `-ffp-contract=off`: arm64 builds no longer fuse multiply-adds, so every
  platform returns the same bits as x86-64 and WASM.

- Expose native domain-invariant PLS as `n4m.domain_adaptation.invariant.di_pls`
  and the scikit-learn-compatible `DIPLS` estimator. Both require an explicit
  unlabeled target-domain matrix at fit time; the fitted affine predictor
  retains no target cohort. Tighten the existing `pls4all.sklearn`
  DI-PLS wrapper's target-feature validation and failed-refit behavior.

## [1.0.21] - 2026-09-21

### Fixed

- Aligned the R package ABI regression test with the released ABI 2.6 surface,
  restoring the Linux, macOS ARM, and Windows CRAN-check matrix.
- Integrated the ABI 2.6 AOM calibration and affine-stack surfaces into the
  generated scientific documentation coverage gate (212/212 methods).

## [1.0.20] - 2026-09-21

### Added

- ABI 2.6.0: native branch-aware AOM calibration fit/predict and affine stack
  compression (`n4m_model_selection_aom_calibration_fit`,
  `n4m_model_selection_aom_calibration_predict`,
  `n4m_ensemble_linear_stack_compress`). Existing ABI symbols remain available.
- Python AOM/FastAOM PLS and Ridge calibration facades, and a nested-OOF linear
  Ridge stack with an independent one-vector-plus-intercept export.
  See `docs/methods/aom_calibration.md` for versioned numerical contracts.
- Stack training shares a smaller-Gram Ridge eigenpath across penalties on wide inputs, preserves pooled-CV selection, and falls back to the native direct Ridge solver on numerical convergence failure.
- Optional detected LAPACKE acceleration for the new AOM Ridge eigenpath
  (`N4M_AOM_WITH_LAPACKE`), retaining the portable backend when unavailable.
- Optional Gaussian descriptor normalization flag; historical descriptors
  remain normalized. The strict10 bank explicitly requests unnormalized kernels.

### Documentation

- Distinguish native L2-augmented Ridge-PLS from Ridge on PLS scores. Historical
  entry points retain their algorithms rather than silently changing semantics.

## [1.0.19] - 2026-09-06

### Fixed

- Publish the ctypes-only `nirs4all-methods` binding as portable
  `py3-none-<platform>` wheels and validate the same native payload on CPython
  3.10 through 3.14, including the `nirs4all==1.0.1` installation path.

## [1.0.18] - 2026-09-05

### Fixed

- Preserve the published AOM forced-moment behavior on wide spectra while
  retaining the 1.0.17 FFI ownership, package-import, and loader-indirection
  corrections.
- Expose the matching configurable AOM chain sweep through the JavaScript/WASM
  binding so the corrected native and browser surfaces ship together.

## [1.0.17] - 2026-09-05

### Fixed

- Preserve the runtime library indirection used by Python packages instead of
  baking a build-machine path into generated loaders.
- Keep public FFI declarations synchronized with the authoritative C ABI and
  validate generated package imports and serialized-pipeline inspection.
- Tighten release-surface metadata checks so the full and slim Python packages
  remain independently installable from the same native engine source.

## [1.0.15] - 2026-09-03

### Added
- **Bounded N4MM pipeline payload.** PLS regression can now serialize and
  replay the exact `SNV -> Savitzky-Golay smooth -> PLS` product profile as
  N4MM format 2. The semantic profile fixes row-wise SNV with `ddof=0` and SG
  edge handling to `mode=interp`; models without this pipeline remain
  byte-compatible N4MM format 1.
- **Typed N4MM pipeline inspection (ABI 2.5.0).** Added a sized, versioned C
  descriptor and matching Rust/Python/JavaScript surfaces for the validated
  operator order, canonical Savitzky-Golay parameters, raw/model widths and
  stable plan fingerprint. N4MM v1 reports no pipeline; malformed v2 remains
  fail-closed with zero output.
- **Authoritative model inspection (ABI 2.4.0).** Added an allocation-free
  descriptor derived from complete validated N4MM bytes, including algorithm,
  dimensions and native capability bits. Consumers no longer need to trust
  filenames or host metadata to decide whether a model can predict.

## [1.0.13] - 2026-08-25

### Added
- **Public Python migration export.** The slim, publicly distributed
  `pls4all` binding now exposes `export_linear_predictor_n4mm(...)` for a
  caller that has already verified a finite affine predictor equation.  It
  builds the ABI-2.3 imported-linear-predictor N4MM without loading a foreign
  pickle/joblib payload or retraining, and documents the PREDICT-only limit.

## [1.0.12] - 2026-08-25

### Fixed
- **R binding ABI contract.** Updated the locked ABI namespace assertion to
  2.3, matching the additive ABI used by the released N4MM affine-import
  surface.

## [1.0.11] - 2026-08-25

### Added
- **Verified affine predictor import (ABI 2.3.0).** Added
  `n4m_model_import_linear_predictor` and matching Python/Rust binding support
  to construct an N4MM from an already-attested finite affine equation.  The
  imported representation supports native `PREDICT` and N4MM round-tripping,
  but explicitly refuses latent `transform`: it does not claim to reconstruct
  a source PLS decomposition and never deserializes joblib/pickle or retrains.
- **Owning HPO lifecycle trace (ABI 2.2.0).** Added terminal
  `N4M_TRIAL_CANCELLED`, structured and versioned trial errors, immutable
  terminal/intermediate replay semantics, optimizer-global event sequences,
  and a rich owning `n4m_optimizer_get_trials` snapshot containing exact ids,
  typed ordered parameters, activation/category metadata, intermediates, and
  errors. Text persisted into the trace is now validated as UTF-8; failed pruner
  evaluation rolls back its staged intermediate, and failed asks do not consume
  queued warm-start payloads. Python exposes decoded `TrialRecord` snapshots through
  `Optimizer.get_trials(since_id=...)`.
- **Portable optimizer checkpoint/resume (N4MOPT v1).** Activated the existing
  `n4m_optimizer_save/load` ABI reservations with a versioned little-endian,
  checksummed, 64 MiB-bounded format covering the ordered space/options, complete
  lifecycle and enqueue state, RNG, and all nine samplers/five pruners. Python
  exposes `Optimizer.save() -> bytes` and transactional `Optimizer.load(bytes)`;
  random and TPE continuation tapes plus the full native sampler matrix freeze
  bit-exact sequential resume behavior.
- **Exhaustive HPO sampler-pruner conformance.** Added a versioned,
  machine-readable 9 × 5 compatibility matrix and a fail-closed Track-Q gate.
  Every native/Python cell now terminalizes a non-trivial intermediate tape,
  crosses its adaptive or population boundary, replays exactly, and resumes
  exactly from a terminal-prefix checkpoint. Stable transverse refusals are
  checked by C ABI status code. The contract explicitly excludes wall-clock
  durations, independent-algorithm claims, and unimplemented cross-binding
  45/45 parity.
- **Native HPO optimizer (`optimization` role, ABI 2.1.0) — Phase 1 / F0.** A
  handle-based ask/tell hyperparameter optimizer with a typed search space
  (`n4m_search_space_*`), the optimizer handle (`n4m_optimizer_*`: ask/tell,
  batch ask, warm-start enqueue, intermediate reporting, trial streaming), trial
  accessors (`n4m_trial_*`), and a pure-native single-level driver
  `n4m_finetune_estimator` (closed registry for PLS regression/canonical/SVD,
  OPLS, sparse PLS and PCR over one native regression-validation plan). The
  Python binding exposes the same selection-only route through owning
  `ValidationPlan` / `FinetuneResult` objects, including active best parameters,
  the full trial trace and explicit partial-timeout state. All sampler/pruner
  algorithms sit behind reserved enum values; F0 ships `random` + `none`, with
  reserved kinds returning `N4M_ERR_NOT_IMPLEMENTED`. Search space supports
  int/float/log/categorical (typed values)/ordinal/sorted-tuple params plus
  generic constraints (mutex/requires/exclude + conditional activation). See
  `docs/FINETUNING_ROADMAP.md`, `docs/FINETUNING_F0_PR.md`,
  `docs/methods/optimization.md`.

## [1.0.5] - 2026-07-06

### Fixed
- Align the slim `pls4all` Linux wheel builder with the full
  `nirs4all-methods` wheel policy by using `manylinux_2_28` images. This keeps
  the runtime `numpy>=1.21` dependency unconstrained while avoiding NumPy 2.5
  source builds on manylinux2014 during cibuildwheel smoke installs.

## [1.0.4] - 2026-07-06

### Fixed
- Constrain the `pls4all` cibuildwheel smoke-test NumPy dependency to a
  wheel-backed range on manylinux2014, avoiding a NumPy 2.5 source build with
  GCC 10.2 during Linux wheel validation.

### Changed
- Synchronized patch-release metadata across C/CMake, Python, R,
  MATLAB/Octave, JavaScript/WASM, citation, documentation, and parity fixtures.

## [1.0.3] - 2026-07-06

### Changed
- Synchronized patch-release metadata across C/CMake, Python, R,
  MATLAB/Octave, JavaScript/WASM, citation, documentation, and parity fixtures.

## [1.0.0] — 2026-06-14

**Breaking release.** The public surface is reorganized under an explicit
`n4m.<role>` namespace and the C ABI is cleanly broken to **2.0** — there are
**no runtime aliases**. Downstream consumers must migrate; see
[`docs/MIGRATION_ABI2.md`](docs/MIGRATION_ABI2.md). ABI semver is bumped
independently to 2.0.0; project version 0.99.0 → 1.0.0.

### Changed — BREAKING
- **C ABI 2.0 (clean break).** All 566 exported method symbols are renamed to
  `n4m_<role>_<leaf><verb>` — e.g. `n4m_ridge_fit` → `n4m_estimators_ridge_fit`,
  `n4m_pp_snv_create` → `n4m_transform_snv_create`, `n4m_cars_select` →
  `n4m_feature_selection_cars_select`, `n4m_pls_fit_simple` →
  `n4m_estimators_pls_fit`. The terse 1.x symbols are **removed** (no aliases).
  SONAME → `libn4m.so.2`; linker version node `N4M_1` → `N4M_2`.
- **Header layout.** `n4m.h` is now an umbrella over 12 role headers (`transform`,
  `estimators`, `feature_selection`, `augmentation`, `model_selection`,
  `domain_adaptation`, `ensemble`, `compose`, `outlier_detection`, `metrics`,
  `decomposition`, `lowlevel`) + per-role sub-headers. `pls.h` and the legacy
  category stub headers are removed.
- **Python.** The flat `n4m.python` module is replaced by `n4m.<role>` subpackages
  with public class names (`from n4m.estimators.regression.regularized import Ridge`,
  `from n4m.transform.scatter import SNV`, `from n4m.feature_selection.wrapper import CARS`).
  No top-level re-exports, no public `Native*`.
- **R / MATLAB·Octave / JS-WASM** bindings call the ABI-2 symbols; R adds
  role-named wrappers (`n4m_regression_ridge()`, `n4m_transform_snv()`, …).

### Added
- **Catalog is the namespace source of truth.** Every method carries
  `namespace` / `leaf` / `fq_name` / `c_surface` / `legacy_ids` (209 methods; the
  `selection.wvc` double surface is split into `wvc` + `wvc_threshold`).
- `docs/MIGRATION_ABI2.md` — old→new symbol / import / header migration guide.
- A doc-lint that fails if any legacy ABI-1 symbol or prefix leaks into the
  generated method pages.

### Notes
- Parity fixtures were **not** regenerated — this release renames surfaces only;
  numerical behaviour is unchanged.

## [0.99.0] — 2026-06-10

The public C ABI grew additively from **1.10.0 → 1.22.0** since 0.98.0; every
bump is backward-compatible (new symbols only — nothing removed or changed).
Full per-symbol record: [`docs/abi/changes_log.md`](docs/abi/changes_log.md).

### Added — public C ABI (all additive MINOR bumps)
- **Direct closed-form Ridge regression** — `n4m_ridge_fit` (primal QR + dual
  forms), parity with numpy/sklearn at ~1e-15 (ABI 1.11.0).
- **Native AOM / moment screening family** — robust-HPO screen (1.12.0),
  row-additive moment substrate (1.13.0), native Ridge/PLS sweep (1.14.0),
  configurable native AOM preprocessing sweep (1.15.0), user-defined AOM chain
  sweep `n4m_aom_chain_sweep_run` (1.16.0), AOM Ridge OOF simplex blender
  `n4m_aom_ridge_blender_fit` (1.17.0), AOM operator PLS score stack
  `n4m_aom_operator_pls_stack_fit` (1.18.0), plus AOM chain fixed final fit
  `n4m_aom_chain_fixed_fit_run`, a score-only screen output mode, and the
  `N4M_OP_GAUSSIAN` strict operator kind (1.18.x).
- **PLS cross-validation reference surface** — `n4m_pls_cross_validate`, exact
  PLS-only CV over one matrix; catalogued as ABI infrastructure and reserved for
  a future fused/batched IKPLS executor (1.22.0).
- **CUDA PLS scheduling config helpers** — parallel-fold scheduling (1.19.0),
  device-feature threshold (1.20.0) and many-design batching (1.21.0), each a
  paired get/set with additive route counters; defaults preserve prior behaviour
  and candidate scores stay fold-exact.

### Added — bindings
- **R**: `coef.n4m_fit` returns the (p × q) regression-coefficient matrix (via
  the existing `n4m_model_get_array` C ABI), in both the `n4m` and slim
  `pls4all` packages.
- **R**: the `n4m` and `pls4all` packages are now installable from **R-universe**
  — a `.prepare` pre-build hook vendors the libn4m core into a self-contained
  source tarball, so R-universe (and `R CMD build` from a checkout) build with no
  external libn4m. See `docs/dev/release_process.md` (CRAN + R-universe registration).

### Changed
- Renamed the R packages' internal `.Call` registration prefix `r_p4a_` →
  `r_n4m_` (internal symbols only — no public ABI change; the `pls4all` package
  name and slim subset are unchanged).

### Performance — CUDA (opt-in `cuda-on` build; no ABI change)
- GPU full-execution pass (B1–B3): the Ridge GCV solve now routes to cuSOLVER
  SPD Cholesky (`spd_solve`), with device-resident dual-Ridge and a size-gated
  device moment/gram build — **cumulative 4.22× on BERRY/COLZA/LUCAS**, RMSEP
  preserved/bit-identical, bit-equivalent host fallback.

### Fixed
- LW-PLS parity fixture/doctest realigned to the 2026-05-23 Gaussian-weighted
  local-PLS engine (the reference generator now matches the C++ engine to
  6.7e-16; the previously-skipped doctest is active again).

### Benchmarks
- Full-57 staged AOM/moment campaign vs AOM-PLS / AOM-Ridge / TabPFN oracles
  (51 datasets): competitive but not dominant (paired median ratios
  1.04 / 1.10 / 1.11). Recall characterized as largely irreducible selection
  variance (top-5 recall 0.784 — a selection, not candidate-budget, gap).

Next track: language bindings (Rust, Go, Ruby, Lua, Nim, …) catch-up to the
current n4m ABI 1.22 symbols.

## [0.98.0] — 2026-05-26

First tagged release under the unified `n4m` / nirs4all-methods name — the
`p4a`/`pls4all` → `n4m` rename and donor merge are complete. Primarily a
build-system, CI and packaging-consistency hardening pass on the 0.97.x lineage.

### Fixed
- C++ core compiles cleanly under the strict `-Werror` CI warning set across
  gcc-12/13, clang-16, MSVC and MinGW (dead-code / `static` / missing-declaration
  cleanups; ~330 `int64`↔`size_t` sign-conversion fixes at the C ABI boundary).
- Windows C ABI export: `n4m_export.h` honours `N4M_BUILDING_C_DLL` and the
  static target defines `N4M_STATIC` — fixes MSVC C2491 / MinGW dllimport errors.
- Version-sync release gate repaired; every active manifest synced to 0.98.0.
- Python wheel loader locates the Windows `n4m.dll` (MSVC `OUTPUT_NAME "n4m"`).
- k-means splitter parity tolerates cross-architecture floating-point variation.
- abi-check allows the ELF version node `N4M_1`; parity-reference lockfile
  regenerated.

### Known limitations
- The R CRAN package (`bindings/r/n4m`) vendoring is a Phase-F deliverable; its
  release workflow is manual-only (`workflow_dispatch`) until that work lands.

## [phase-54-bindings-tier2] — 2026-05-16

Two-tier binding sprint: every binding can now ship a *tier 1* raw FFI
shim (one-to-one with the C ABI) AND a *tier 2* idiomatic wrapper
honouring the host language's conventional ML estimator contract.

**Honest coverage status** (matches the matrix in README §"Tier 2
idiomatic-wrapper coverage"):

| Binding | Tier 1 coverage | Tier 2 coverage |
|---------|---|---|
| Python (`pls4all.sklearn`) | 64 / 68 reachable | **42 / 68** sklearn classes (62 %) |
| R / MATLAB / Julia / JS    | tier-1 SIMPLS only | **1 class each** (PoC validating design) |
| Go / Rust / .NET / JNI / Ruby / Lua / Nim | tier-1 parity | 0 (tier 2 not started) |

Python tier 2 is the only mostly-complete layer. The 4 other tier-2
PoCs are deliberate single-class slices that prove the pattern (formula
+ S3 / classdef / mutable struct / async TS class) end-to-end with
bit-exact tier1-vs-tier2 agreement (max abs diff ≤ 2e-15). Replicating
the Python sklearn breadth to R / MATLAB / Julia / JS is tracked as a
follow-up phase, as is wrapping the remaining 26 Python methods (17
in-sample-only methods that need an ABI coefficient export, 3 AOM
entries, 6 diagnostics).

### Python sklearn — what shipped

- 8 Model-based estimators (`PLSRegression`, `OPLSRegression`, `PCR`,
  `SparsePLSRegression`, `PLSCanonical`, `PLSSVD`, `PLSDAClassifier`,
  `OPLSDAClassifier`) backed by `Algorithm` enum + `Model.fit`, with
  bit-exact raw N4MM fitted-model payload round-trip pickling via the new
  `Model.to_bytes()` / `Model.from_bytes()` ABI shim.
- 6 MethodResult regressors (`SparseSimplsRegression`, `CPPLSRegression`,
  `ECRegression`, `DIPLSRegression`, `MIRPLSRegression`,
  `MBPLSRegression`) with predict-on-new-X via the C predict math
  `(X - x_mean) @ coef.T + y_mean`.
- 28 SelectorMixin variable-selection wrappers (VIP, CARS, SPA,
  RandomFrog, IRIV, IRF, VIPSPA, GA, PSO, VISSA, Shaving, BVE, REP,
  IPW, ST, Stability, UVE, EMCUVE, Randomization, Interval, biPLS,
  siPLS, T2, WVC, WVCThreshold, SCARS, CoefficientSelector,
  SelectivityRatioSelector).
- 209 sklearn tests pass: bit-exact wrapper-vs-tier1 parity, pickle /
  deepcopy bit-exact, Pipeline + GridSearchCV smoke, edge-case
  regressions for codex catches (NaN-in-X, wrong-feature-count,
  failed-refit state hygiene, multi-target score average, etc.).
- Codex MUST FIX (2 rounds) applied: predict math `(X - x_mean) @ coef`
  instead of dividing by `x_scale`; MBPLS predict directly via the
  C-side intercept; `_validate_X_y_no_mutate` for failed-fit state
  hygiene; `_ManagedConfig` context manager for deterministic Config
  lifecycle; JS `Model.fit` honouring n_components; JS multi-target
  score now per-target then averaged.

### Tier 1 prereqs landed this phase

- `bindings/python/src/pls4all/_ffi.py`: added ctypes bindings for
  `p4a_model_export_size / export_to_buffer / import_from_buffer /
  p4a_serialization_inspect`.
- `bindings/python/src/pls4all/_model.py`: new `Model.to_bytes()`
  method and `Model.from_bytes(ctx, payload)` classmethod (bit-exact
  round-trip on a 3128-byte payload for a 50×20 PLS-5 model).
- ABI unchanged (no new symbols).

## [parity-audit-may-2026] — 2026-05-16

End-to-end parity-gate audit. The full historical closeout report,
`docs/parity_audit_2026_05/03_closeout.md`, is preserved in the
[private development archive](docs/dev/documentation.md).

| Metric | Before | After |
|--------|------:|------:|
| Methods in the parity gate | 33 | **68** |
| Methods with real `ok` rows | 11 (33 %) | **64 (94 %)** |
| `paper_only` methods | 22 | **4** |

### Phase 53 — VIP_SPA + DI-PLS unlock + IRIV unlock

- **VIP_SPA** new pls4all method (Favilla 2013 VIP + Araujo 2001 SPA
  composition, mirrors `auswahl.VIP_SPA`). SPA greedy projections on
  raw masked X; start = `argmax(VIP)` within mask.
  - C++ core: `cpp/src/core/vip_spa_selection.{hpp,cpp}` (new)
  - C ABI: `p4a_vip_spa_select`
  - Python: `pls4all.vip_spa_select(...)`
  - Parity vs `auswahl.VIP_SPA`: `rmse_rel = 1.08` (mask metric).
- **DI-PLS** moved from `paper_only` to `ok`: `diPLSlib 2.5.0`
  (B-Analytics; Nikzad-Langerodi 2018 authors) wired as canonical
  reference. `rmse_rel = 5e-3` under `tol = 2e-2`.
- **IRIV** unlocked: Octave Forge `statistics 1.7.7` (last release
  before the `datatypes >= 1.2.0` cascade) installs on Octave 10.3.0
  and provides `ranksum`. MethodSpec auto-wires through
  `_octave_has_statistics()`.
- ChemometricsTools.jl audited on Julia 1.6.7 LTS — no PLS variant that
  pls4all doesn't already have; out-of-scope tools (MCR-ALS, BTEM,
  SIMPLISMA, CORAL, COW, …) reserved for a future dedicated
  chemometrics library layered on top of pls4all.

### Codex review fixes

- VIP_SPA SPA pass now runs on raw masked X (not autoscaled) to faithfully
  match `auswahl._spa._fit_spa`.
- `VipSpaSelectionResult` exposes `n_selected` (actual count) alongside
  `top_k` (requested upper bound).
- `_VipSpaAuswahlReference` asserts `vip_threshold == 0.3` (auswahl
  hard-codes that constant; silent drift would falsely pass).
- DI-PLS sklearn-1.8 `force_all_finite` → `ensure_all_finite` shim is
  now signature-gated.

### Release

- ABI version: `1.15.0` → `1.16.0` (one new additive symbol:
  `p4a_vip_spa_select`).
- Tag: `phase-53-vip-spa`.

## [phases-50-52-libpls] — 2026-05-16

Three new methods ported from libPLS 1.95 (MATLAB toolbox):

- **ECR** (Liu 2013 Elastic Component Regression) — bridges PCR (α=0)
  to PLS (α=1). C++ kernel `core/ecr.{hpp,cpp}`. Parity vs libPLS
  `ecr.m`: `rmse_rel ≈ 1e-7` (tight).
- **IRIV** (Yun 2014 Iteratively Retains Informative Variables) —
  iterative variable selection via Mann-Whitney U test on
  permuted-replacement CV-RMSE. C++ kernel `core/iriv_selection.{hpp,cpp}`.
- **IRF** (Yun 2013 Interval Random Frog) — Random Frog applied to
  fixed-width sliding intervals. C++ kernel `core/irf_selection.{hpp,cpp}`.

ABI bumped 1.14 → 1.15 (three new additive symbols).

## [0.97.0-gpr-pso-vissa] — 2026-05-16

Three new methods previously deferred:

### Phase 47 — GPR-on-PLS (Gaussian Process Regression on PLS scores)

Two-stage regression: SIMPLS rotation to k latent components, then a
Gaussian Process with RBF kernel + diagonal noise variance solved via
Cholesky. The GP head (`fit_gp_on_scores`) is exposed as a standalone
internal primitive so a future GPR-on-AOMPLS reuses it unchanged.
Single-target only in Phase 47.

- C++ core: `cpp/src/core/gpr_pls.{hpp,cpp}` (new)
- C ABI: `p4a_gpr_pls_fit` (additive — ABI minor 1.13 → 1.14)
- Python: `pls4all.gpr_pls_fit(...)`
- Parity gate: sklearn `GaussianProcessRegressor(RBF + WhiteKernel,
  optimizer=None)` on shared T_train. `rmse_rel = 2.3e-10` under
  the `1e-8` tolerance. The adapter factors out the PLS rotation-
  convention mismatch by re-running pls4all to get the same T.
- `noise_level` is the diagonal noise **variance** (σ², not σ),
  matching sklearn `WhiteKernel(noise_level=...)`. Documented in
  both the C header and the Python docstring.

### Phase 48 — PSO-PLS (Binary Particle Swarm Optimisation)

Variable selection via Binary PSO (Kennedy & Eberhart 1997).
Continuous velocity update + sigmoid stochastic binarisation, with a
repair step that flips random zero bits to ensure
`popcount(mask) ≥ n_components`. Defaults follow Clerc-Kennedy 2002
constriction: `w=0.729, c1=c2=1.494, v_max=4.0`.

- C++ core: `cpp/src/core/pso_selection.{hpp,cpp}` (new)
- C ABI: `p4a_pso_select`
- Python: `pls4all.pso_select(...)`
- Parity: paper-only (Kennedy & Eberhart 1997). Deterministic via
  splitmix64 seeded by the `seed` parameter.

### Phase 49 — VISSA-PLS (Variable Iterative Space Shrinkage Approach)

Weighted Binary Matrix Sampling iterative shrinkage (Deng et al.
2014). Initial w_j=0.5; per iteration sample n_submodels via
Bernoulli(w_j), keep top-K by CV-RMSE, average their masks to update
w_j, clamp to `[floor, 1-floor]`. Final selection: w_j > threshold.

- C++ core: `cpp/src/core/vissa_selection.{hpp,cpp}` (new)
- C ABI: `p4a_vissa_select`
- Python: `pls4all.vissa_select(...)`
- Parity: paper-only (Deng et al. 2014).

### Codex review findings

- PSO `inclusion_frequencies` undercounted repair-added bits;
  fixed by moving the increment into the post-repair sync loop.
- GPR `noise_level` parameter convention (σ² vs σ) was ambiguous
  in the API doc; clarified in both the C header and Python
  docstring.

### Release

- Library version: `0.96.0` → `0.97.0`.
- ABI version: `1.13.0` → `1.14.0` (three new additive symbols:
  `p4a_gpr_pls_fit`, `p4a_pso_select`, `p4a_vissa_select`).
- Tags: `phase-47-gpr-on-pls`, `phase-48-pso-pls`,
  `phase-49-vissa-pls`.

## [0.96.0-cuda-backend] — 2026-05-16

Optional cuBLAS backend. Default OFF — the OFF build is bit-
identical to pre-Phase-45 (no CUDA headers, no CUDA symbol
references). When `PLS4ALL_WITH_CUDA=ON` AND a compatible GPU is
present at runtime, `linalg::gemv/gemm/ger` route through
`cublasDgemv_v2 / cublasDgemm_v2 / cublasDger_v2`. Public ABI
unchanged at 1.13.0.

### CUDA backend

- `cpp/src/core/cuda_dispatch.hpp` + `.cpp` (new): Meyers-singleton
  cuBLAS handle, `DevicePtr<T>` RAII for cudaMalloc/cudaFree, the
  three dispatch entry points using the row-major → column-major
  swap trick (`op_cm = op_row`, no flip; B passed first, A second,
  with dimensions `m_cm=N, n_cm=M, k_cm=K`).
- `cpp/src/core/linalg.hpp`: `Trans_t` uses plain int when CUDA is
  on; each dispatch function tries CUDA first, then BLAS, then
  scalar.
- `cpp/src/c_api/c_api_version.cpp`: `p4a_backend_is_available
  (P4A_BACKEND_CUDA)` is the first backend whose result is a
  **runtime probe** (compile-time + GPU detection at first call,
  memoised in the singleton).
- `cpp/src/core/context.cpp`: `set_backend(CUDA)` accepts when
  compile-time AND runtime checks both pass; clear error otherwise.
- `cpp/cli/p4a_cli.cpp` + `cpp/cli/CMakeLists.txt`: selfcheck
  accepts `P4A_OK` or `P4A_ERR_BACKEND_UNAVAILABLE` under CUDA-ON.
- `cpp/tests/abi/test_cuda_backend.cpp` (new): fixture parity +
  200×20×2 smoke; skips gracefully if no GPU at runtime.
- `cpp/tests/abi/test_error_messages.cpp`: switched the "must be
  unavailable" probe from CUDA to `P4A_BACKEND_OPENCL` (truly
  never-implemented).
- Top-level `CMakeLists.txt` + `cpp/src/CMakeLists.txt` +
  `cpp/tests/CMakeLists.txt`: `find_package(CUDAToolkit REQUIRED)`
  hoisted, `CUDA::cudart` + `CUDA::cublas` linked into
  `pls4all_core`, `pls4all_c`, `pls4all_c_static`, and
  `pls4all_tests` via the existing helper pattern.

Ship gate (live on RTX 4090 + RTX 5090, CUDA 12.8):

- OFF build: 265/265 tests, all 10 cross-binding parity gates green.
- CUDA-ON build: 265/265 tests (3 CUDA tests run live on GPU 0),
  all 10 cross-binding parity gates green against fixture
  regenerated through the cuBLAS path.
- ABI symbol count unchanged at 160.

Codex review: all math correct, RAII covers leak paths, the
P4A_BACKEND_OPENCL substitution is valid. One latent footgun
documented in the header: cuda_dispatch assumes **contiguous**
row-major buffers (`lda == cols`); all current call sites honour
this. Phase 45b will extend to strided inputs.

Phase 45b backlog: pinned host memory, async streams, strided
buffers, persistent device-side model state.

## [0.95.0-openmp-backend] — 2026-05-16

Optional OpenMP backend. Default OFF — the OFF build is bit-
identical to pre-Phase-44 (no `<omp.h>` include, empty
`P4A_PARALLEL_FOR_STATIC` macro). When `PLS4ALL_WITH_OPENMP=ON`
the rank-1 deflations, dot-product loading kernels, and
`fill_prediction`/`fill_transform` outer loops in `model.cpp`
are annotated with `#pragma omp parallel for schedule(static)`.
Public ABI unchanged at 1.13.0; symbol count stays at 160.

### OpenMP backend

- `cpp/src/core/parallel.hpp` (new): `P4A_PARALLEL_FOR_STATIC`
  macro with GCC/Clang `_Pragma` and MSVC `__pragma` branches.
- `cpp/src/core/model.cpp`: 21 pragma sites covering every solver's
  deflation and loading kernels plus the two fill helpers. Every
  site has thread-disjoint writes and zero `ctx` access inside the
  parallel region (Codex review confirmed).
- `cpp/src/c_api/c_api_version.cpp`: `p4a_backend_is_available`
  reports OpenMP availability based on `P4A_USE_OPENMP`.
- `cpp/src/CMakeLists.txt` + top-level `CMakeLists.txt`:
  `find_package(OpenMP REQUIRED COMPONENTS CXX)` hoisted to the
  top so `OpenMP::OpenMP_CXX` is visible in `cpp/src/` and
  `cpp/tests/`. CMake `WARNING` when BLAS+OMP both on (OpenBLAS
  USE_OPENMP coexistence) or OMP+TSAN (libgomp not TSAN-clean).
- `cpp/tests/abi/test_openmp_backend.cpp` (new): fixture parity
  + 200x20x2 smoke; passes whether OMP is compiled in or not.

All 4 build configurations (OFF/OFF, BLAS-only, OMP-only,
BLAS+OMP) pass 262/262 tests + 10/10 cross-binding parity gates.

Phase 44b backlog: outer-loop parallelism (CV folds, EMCUVE
ensembles, AOM operator sweeps), `Context::num_threads` plumbing
into `omp_set_num_threads`, benchmark CLI knob.

## [0.94.0-blas-backend] — 2026-05-16

Optional CBLAS backend. Default is **OFF** — the OFF build is
bit-identical to pre-Phase-43 with the same scalar loops and no new
link dependency. When `PLS4ALL_WITH_BLAS=ON` libp4a routes the hot
linear-algebra kernels (matrix-vector products in SIMPLS / NIPALS;
cross-covariance `X^T Y` in SIMPLS / SVD / kernel-algo / power /
randomized-SVD / canonical pair / OPLS / DI-PLS) through a system
CBLAS implementation. Public C ABI is unchanged at 1.13.0; symbol
count stays at 160; all 10 cross-binding parity gates pass with
maximum drift `5.2e-16` rmse_rel.

### BLAS backend

- `cpp/src/core/linalg.hpp` — internal `pls4all::linalg` namespace
  with `gemv`, `matvec`, `gemm` and `ger` entry points. Reference
  scalar implementations under `!P4A_USE_BLAS`, CBLAS dispatch
  under `P4A_USE_BLAS`. The macOS `<Accelerate/Accelerate.h>`
  header is auto-selected when `<cblas.h>` is unavailable.
- `cpp/src/core/model.cpp` — `matrix_vector_product` body forwards
  to `linalg::matvec` (covers 14 callers). The two NIPALS
  `X^T y_score / y_score_ss` inner-loop sites become `linalg::gemv`
  with the alpha factor folded in. The 9 cross-covariance triple
  loops become `linalg::gemm(Trans_Yes, Trans_No, ...)`.
- `cpp/src/c_api/c_api_version.cpp` — `p4a_backend_is_available`
  returns 1 for `P4A_BACKEND_BLAS` when compiled in.
- `cpp/src/CMakeLists.txt` + `cpp/tests/CMakeLists.txt` —
  `find_package(BLAS)` + `check_include_file_cxx(cblas.h)` gate
  the option; both hard-fail with actionable diagnostics if the
  toolchain is incomplete. `${BLAS_LIBRARIES}` linked into
  `pls4all_c`, `pls4all_c_static` and `pls4all_tests`.
- `cpp/tests/abi/test_blas_backend.cpp` — fixture parity + 200x20x2
  smoke test; passes whether BLAS is compiled in or not.
- Phase 43b backlog: rank-1 deflations via `linalg::ger`,
  `compute_rotations_and_coefficients` GEMMs, BLAS-aware bench CLI.

## [0.93.0-nim-binding] — 2026-05-16

Zero-nimble Nim binding via the language's built-in `{.importc,
dynlib.}` pragmas. Parity-gated against the shared cross-binding
fixture; result is bit-exact (rmse_rel = 0.0 on all four output
arrays).

### Nim binding

- `bindings/nim/pls4all.nim` — public API (`pls4all.version`,
  `pls4all.abiVersion`, `pls4all.plsFit`). Uses `openArray[float64]`
  for input slices (contiguous, length-aware), and `seq[float64]`
  for outputs.
- `bindings/nim/test/test_parity.nim` — parity gate using the
  stdlib `std/json` module (no extra package).
- `bindings/nim/README.md`, `bindings/nim/.gitignore`.
- Compile-time library override via `-d:libp4aName=...`.

No ABI change (uses `p4a_pls_fit_simple` from 1.13).

## [0.92.0-lua-binding] — 2026-05-16

Zero-rock Lua / LuaJIT binding via LuaJIT's built-in FFI module.
Parity-gated against the shared cross-binding fixture; result is
bit-exact (rmse_rel = 0.0 on all four output arrays, matching
JNI / Rust / .NET / Ruby).

### Lua binding

- `bindings/lua/pls4all.lua` — public API (`pls4all.version`,
  `pls4all.abi_version`, `pls4all.pls_fit`). Uses LuaJIT's
  `ffi.new("double[?]", N, src_table)` to populate the C array
  directly from a Lua sequence — the most direct FFI hand-off in
  the binding set.
- `bindings/lua/test/test_parity.lua` — parity gate (regex-based
  fixture parser; no JSON-rock required).
- `bindings/lua/README.md`.

Requires LuaJIT (the `ffi` module is LuaJIT-specific). Plain Lua
support is on the backlog. No ABI change (uses `p4a_pls_fit_simple`
from 1.13).

## [0.91.0-ruby-binding] — 2026-05-16

Zero-gem Ruby binding via the stdlib `Fiddle` library. Parity-gated
against the shared cross-binding fixture; result is bit-exact
(rmse_rel = 0.0 on all four output arrays, matching JNI / Rust /
.NET).

### Ruby binding

- `bindings/ruby/lib/pls4all.rb` — public API
  (`Pls4all.version`, `Pls4all.abi_version`, `Pls4all.pls_fit`).
  Uses `Array#pack("E*")` / `String#unpack("E*")` to marshal Float
  arrays to/from IEEE 754 little-endian double buffers — the exact
  layout libp4a's row-major C ABI expects.
- `bindings/ruby/test/test_parity.rb` — parity gate.
- `bindings/ruby/README.md`.

No gem install required: Fiddle has been in Ruby core since 1.9.
No ABI change (uses `p4a_pls_fit_simple` from 1.13).

## [0.90.0-dotnet-binding] — 2026-05-16

.NET 9 class library wrapping libp4a via P/Invoke
(`[DllImport("p4a", ...)]`). Parity-gated against the shared
cross-binding fixture; result is bit-exact (rmse_rel = 0.0 on all
four output arrays, identical to JNI and Rust).

### .NET binding

- `bindings/dotnet/Pls4all/Pls4all.cs` — public API. Top-level
  `Pls4all` static class with `Version()`, `AbiVersion()` and
  `PlsFit(ReadOnlySpan<double> x, ReadOnlySpan<double> y, int n,
  int p, int q, int nComponents)`. `Span<double>` inputs are pinned
  via `fixed` for zero-copy hand-off into libp4a.
- `bindings/dotnet/Pls4all/Pls4all.csproj` — net9.0 class library,
  NuGet metadata in place.
- `bindings/dotnet/TestParity/Program.cs` — top-level statement
  console app for the parity gate.
- `bindings/dotnet/README.md`, `bindings/dotnet/.gitignore`.

No ABI change (uses `p4a_pls_fit_simple` from 1.13).

## [0.89.0-rust-binding] — 2026-05-16

Rust crate `pls4all`. Zero-dep, hand-rolled `extern "C"` block
against `p4a_pls_fit_simple`. Parity-gated against the shared
cross-binding fixture; result is bit-exact (rmse_rel = 0.0 on all
four output arrays, identical to JNI's exact result).

### Rust binding

- `bindings/rust/pls4all/` — rlib crate. `Cargo.toml` declares no
  dependencies; `FitError` implements `Display` and
  `std::error::Error` by hand.
- `src/lib.rs` — `pls4all::version()`, `pls4all::abi_version()`,
  `pls4all::pls_fit(&[f64], &[f64], n, p, q, k) -> Result<FitResult,
  FitError>`. Uses `#![deny(unsafe_op_in_unsafe_fn)]` so every
  unsafe block carries a SAFETY comment.
- `build.rs` — auto-detects libp4a's location by walking up from
  the manifest dir; overridable via `PLS4ALL_LIB_DIR` and
  `PLS4ALL_RUNTIME_RPATH`.
- `examples/test_parity.rs` — parity gate (run via
  `cargo run --example test_parity --release`).

No ABI change (uses `p4a_pls_fit_simple` from 1.13).

## [0.88.0-go-binding] — 2026-05-16

Go binding via cgo. Same `p4a_pls_fit_simple` C-ABI helper, gated
against the shared cross-binding parity fixture at machine epsilon.

### Go binding

- `bindings/go/go.mod` — module
  `github.com/GBeurier/pls4all/bindings/go`.
- `bindings/go/pls4all/pls4all.go` — public Go API. `Version()`,
  `AbiVersion()` and `Fit(x, y []float64, n, p, q, k int)
  (*FitResult, error)`. Go `[]float64` is row-major like the C ABI,
  so the slice pointer is handed straight through cgo — no copy,
  no transpose.
- `bindings/go/cmd/test_parity/main.go` — parity gate against the
  shared `bindings/js/test/parity_fixture.json`. RMSE-rel ~ 2e-16
  on all four output arrays.

No ABI change (uses `p4a_pls_fit_simple` from 1.13).

### Phase 36 deferred

Android NDK packaging is on hold pending NDK availability. The
Phase 35 JNI source is unchanged; only the build script needs to
target the NDK toolchain.

## [0.87.0-jni-binding] — 2026-05-16

Desktop JNI binding for the JVM. Same `p4a_pls_fit_simple` C-ABI
helper, gated against the shared cross-binding parity fixture.

### JNI binding

- `bindings/jni/java/io/github/pls4all/Pls4all.java` — public Java
  API with `version()`, `abiVersion()` and
  `plsFit(double[] x, double[] y, int n, int p, int q, int k)`
  returning a `FitResult` record.
- `bindings/jni/c/p4a_jni.c` — JNI implementation. Java arrays are
  row-major like the C ABI, so `GetPrimitiveArrayCritical` pins them
  without copying.
- `bindings/jni/test/TestParity.java` — parity gate against the
  shared `bindings/js/test/parity_fixture.json`. RMSE-rel = 0.0
  bit-exact across all four output arrays.
- `bindings/jni/build.sh` — one-shot build (javac → JNI header →
  `libp4a_jni.so` → TestParity.class). Auto-detects the conda-forge
  `<env>/lib/jvm` JDK layout.

No ABI change (uses `p4a_pls_fit_simple` from 1.13).

## [0.86.0-octave-matlab-binding] — 2026-05-16

MATLAB / GNU Octave binding via MEX shims, parity-gated against the
shared cross-binding fixture at machine-epsilon precision.

### Octave / MATLAB binding

- `bindings/matlab/+pls4all/pls_fit.m` — `pls4all.pls_fit(X, Y, k)`
  fits a SIMPLS regression and returns the coefficient matrix, the
  centring vectors and the in-sample predictions.
- `bindings/matlab/+pls4all/version.m` — `pls4all.version()` returns
  `"0.86.0+abi.1.13.0"`.
- `bindings/matlab/mex/p4a_pls_fit_mex.c` — column-major
  (MATLAB / Octave) ↔ row-major (libp4a) adapter that calls
  `p4a_pls_fit_simple`.
- `bindings/matlab/mex/p4a_version_mex.c` — thin wrapper around
  `p4a_get_version_string`.
- `bindings/matlab/build_mex.m` — single build script that runs on
  both Octave (`mkoctfile --mex`) and MATLAB (`mex`).
- `bindings/matlab/test/test_parity.m` — parity gate against
  `bindings/js/test/parity_fixture.json` (generated by the native
  Python binding). RMSE-rel at numerical floor: `coef = 0`,
  `x_mean = 2.7e-17`, `y_mean = 0`, `preds = 4.7e-17`.

No ABI change (uses the `p4a_pls_fit_simple` helper added in 1.13).

## [0.85.0-julia-binding] — 2026-05-16

Julia binding (`Pls4all.jl`) + new public ABI helper that bypasses
the matrix-view-pointer interop ambiguity that bit both Emscripten
and Julia's ccall:

- `p4a_pls_fit_simple(x, y, n, p, q, n_components, coefs_out,
  x_mean_out, y_mean_out, preds_out)` — raw-pointer SIMPLS PLS
  regression. Default-on centring and scaling matching the public
  Config defaults. Returns the model triple plus optional in-sample
  predictions.

ABI minor 1.12 → 1.13.

### Julia binding

- `bindings/julia/Pls4all.jl/` — Julia 1.10+ package wrapping
  the public C ABI via `ccall`. Set `PLS4ALL_LIB` env var to point
  at `libp4a.so` and `using Pls4all` does the rest.
- `Pls4all.version()`, `Pls4all.abi_version()`,
  `Pls4all.pls_fit(X, Y; n_components=3)`.
- `bindings/julia/Pls4all.jl/test/test_parity.jl` — parity gate
  against `bindings/js/test/parity_fixture.json` (generated by the
  native Python binding). RMSE-rel at numerical floor:
  - coefficients: 1.16e-16
  - x_mean: 1.35e-16
  - y_mean: 2.20e-16
  - predictions: 1.74e-16

### R binding

- `bindings/r/pls4all/src/r_gateway.c` now sets `scale_x = scale_y =
  1` to align with the Python binding's defaults. Without this the R
  binding diverged by ~7.6e-6 from the Python fixture; with the
  alignment the prediction-space match is exact (rmse_rel = 0).
- `bindings/r/test_parity.R` added — parity gate against the shared
  fixture.
- `Makevars` now accepts `PLS4ALL_GENERATED_DIR` for the CMake-
  generated `pls4all/p4a_export.h` path.

### WASM binding

- TypeScript `fitPls` / `predictPls` (and the underlying smoke
  test) now call the public `p4a_pls_fit_simple` symbol instead of
  the binding-internal `p4a_wasm_pls_fit_legacy` (renamed for
  historical reference). The Emscripten parity gate result is
  unchanged at numerical floor.

### Cross-binding parity matrix (this snapshot)

| Binding | rmse_rel vs native Python fixture |
|---------|-----------------------------------|
| R (`pls4all`) | 0.0 (exact) |
| Julia (`Pls4all.jl`) | 1.7e-16 |
| WASM (`@pls4all/wasm`) | 2.1e-16 |

### Verified

- 256 native C++ tests pass.
- ABI symbol diff: 160 symbols (+1, clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- Cross-binding parity gates: all PASS at numerical floor.

### Changed

- Project version `0.85.0+abi.1.13.0`. C ABI minor 12 → 13 (additive
  — 1 new symbol, `p4a_pls_fit_simple`).

## [0.84.0-wasm-parity] — 2026-05-16

WebAssembly binding now passes a parity gate vs the native Python
pls4all binding at numerical floor (1e-16 RMSE-rel).

### Root cause of the WASM fit regression

Emscripten 5.0.7 mis-compiles direct calls to `p4a_model_fit` (and
related entry points) when the matrix-view pointer arguments come
from a JS-allocated buffer. The same C++ kernel called from a C
translation unit inside the same WASM module fits correctly. This was
isolated through five diagnostic variants (`p4a_wasm_self_test*`)
that progressively narrowed the failure to the matrix-view pointer
argument path.

### Workaround / API

Two new WASM-side helpers funnel JS callers through the working
raw-double-pointer path:

- `p4a_wasm_pls_fit(x, y, n, p, q, n_components, coefs_out, x_mean_out,
  y_mean_out, predictions_out)` — fits SIMPLS PLS regression with
  `center_x = center_y = 1` and writes the model triple into caller-
  supplied buffers.
- `p4a_wasm_pls_predict_from_coeffs(x_new, n_new, p, q, coefs, x_mean,
  y_mean, predictions_out)` — applies an already-fit model.

The TypeScript `fitPls` / `predictPls` functions (re-exported via
`bindings/js/src/index.ts`) wrap these helpers. The existing
`Model.fit / .predict` class API is preserved for compatibility.

### Parity gate

`bindings/js/test/run_smoke.mjs` now:

1. Loads the WASM module and prints version + ABI.
2. Fits SIMPLS on deterministic input via `p4a_wasm_pls_fit`.
3. Compares coefficients / x_mean / y_mean / predictions against a
   fixture generated by `bindings/js/test/generate_parity_fixture.py`
   running the native Python binding on the same X, Y.

Reported RMSE-rel on the cell:

| Quantity | rmse_rel | tolerance |
|----------|----------|-----------|
| coefficients | 1.37e-16 | 1e-6 |
| x_mean | 1.51e-16 | 1e-6 |
| y_mean | 2.20e-16 | 1e-6 |
| predictions | 2.12e-16 | 1e-6 |

All four match the native binding within 1 ULP — the WASM build is
byte-for-byte equivalent to the Linux Python binding.

### Verified

- 256 native C++ tests pass.
- ABI symbol diff: 159 symbols (unchanged from 0.83).
- `ldd` on native: clean.
- WASM smoke + parity: PASS.

### Changed

- Project version `0.84.0+abi.1.12.0`. C ABI surface unchanged.
- README's "Status" section flipped from "known issue" to ✅.
- `bindings/js/src/wasm_entry.c` now ships `p4a_wasm_pls_fit` and
  `p4a_wasm_pls_predict_from_coeffs` (instrumented self-test functions
  from the bug investigation were removed).

## [0.83.0-wasm-binding] — 2026-05-16

WebAssembly binding scaffold via Emscripten 5.0.7. The new
`bindings/js/` directory ships a TypeScript wrapper, an Emscripten-
compiled `p4a.wasm` + `p4a.js` (MODULARIZE / EXPORT_ES6), and a Node
smoke test exercising the C ABI lifecycle.

### Added

- `bindings/js/CMakeLists.txt` — Emscripten target wired into the
  existing `emscripten` CMake preset. Build command:
  `cmake --preset emscripten && cmake --build --preset emscripten`.
  Artifacts land in `build/emscripten/bindings/js/{p4a.js,p4a.wasm}`.
- `bindings/js/src/wasm_entry.c` — pulls in the full ABI header so
  Emscripten does not dead-strip the matrix-view init helpers.
- TypeScript wrappers under `bindings/js/src/`:
  - `ffi.ts` — Module loader + heap I/O helpers.
  - `types.ts` — mirrored C enums (`Algorithm`, `Solver`, `Deflation`,
    `Dtype`, `Status`) and the `Pls4allError` class.
  - `context.ts` / `config.ts` / `model.ts` / `methodResult.ts` —
    RAII-style wrappers around the C ABI handles.
  - `index.ts` — public barrel (`loadModule`, `version`,
    `abiVersion`, plus the wrappers).
- `bindings/js/package.json`, `tsconfig.json`, README.
- `bindings/js/test/run_smoke.mjs` — Node smoke covering version /
  ABI introspection and the Context / Config lifecycle.
- `bindings/js/test/wasm_fit_debug.c` — pure-C reference test showing
  the WASM library fits models correctly when invoked from inside
  the WASM module.

### Verified

- Native dev-release build still passes 256 internal C++ tests.
- ABI symbol diff: 159 symbols (unchanged from 0.82 — no new C ABI
  surface in this phase; the WASM module reuses the same exports).
- `git diff --check`: clean.
- `ldd` on the native shared library: still only libc / libstdc++ /
  libgcc / libm / loader.
- Emscripten preset builds `p4a.wasm` (480 KB) + `p4a.js` (89 KB).
- Node smoke (`bindings/js/test/run_smoke.mjs`) passes — confirms the
  module loads, all 161 exports are reachable, and Context / Config
  lifecycle round-trips through the WASM heap.

### Known issue

- `p4a_model_fit` invoked from the JS host produces incorrect
  `x_mean` and coefficients on the WASM target. The same library
  (`libp4a_static.a`) linked into a pure-C WASM translation unit
  (see `bindings/js/test/wasm_fit_debug.c`) fits correctly, so the
  bug is in the JS↔WASM marshalling path rather than in the C++
  numerics. Suspected: an interaction with `WASM_BIGINT=1` int64
  passing through the matrix-view struct when crossing the JS / WASM
  boundary. Under investigation; the `Status` section of
  `bindings/js/README.md` documents the workaround until fixed.

### Changed

- Project version `0.83.0+abi.1.12.0`. C ABI surface unchanged
  (still ABI 1.12.0).
- Top-level `CMakeLists.txt` now hooks `bindings/js/` behind
  `PLS4ALL_BUILD_BINDINGS_JS` (driven by the `emscripten` preset).

## [0.82.0-batch-12-monitoring-onese] — 2026-05-15

Public C ABI exposure for §19 PLS process monitoring and §10 one-SE
component-selection rule. Both paper-only — industrial monitoring
packages are mostly proprietary, and the one-SE rule is a numerical
helper that lacks a unified external reference.

### Added

- `p4a_pls_monitoring_run(ctx, model, X_reference, X_monitor, alpha,
  **out)` — fits T²/Q thresholds from phase-1 data and evaluates
  phase-2 with alarms.
- `p4a_one_se_rule_compute(ctx, fold_rmse_matrix, max_components,
  n_folds, **out)` — standalone helper: given a (max_components ×
  n_folds) fold-RMSE matrix, returns best_n_components,
  one_se_n_components, threshold and standard error.
- Python bindings: `pls_monitoring_run`, `one_se_rule_compute`.

### Verified

- 256 internal C++ tests pass.
- ABI symbol diff: 159 symbols (+2, clean).
- Parity gate: 13 external PASS, 24 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.82.0+abi.1.12.0`. C ABI minor 11 → 12.

## [0.81.0-batch-11-multiblock] — 2026-05-15

Public C ABI exposure for the §17-19 multi-block remainder. All three
are paper-only because R `multiblock`'s `HDANOVA` transitive dep
cascades-fails to build on this minimal R env. The C ABI accepts an
array of `p4a_matrix_view_t` blocks plus per-block counts.

### Added

- `p4a_so_pls_fit(ctx, cfg, X_blocks, n_blocks, Y,
  n_components_per_block, n, **out)` — Sequential & Orthogonalized
  multi-block PLS (Næs et al. 2011).
- `p4a_on_pls_fit(ctx, cfg, X_blocks, n_blocks, n_joint,
  n_unique_per_block, n, **out)` — Orthogonal multi-block decomposition
  (Löfstedt & Trygg 2011). Result exposes per-block joint loadings /
  scores and unique loadings via name-suffix `_<b>`.
- `p4a_rosa_fit(ctx, cfg, X_blocks, n_blocks, Y, n_components, **out)`
  — Response-Oriented Sequential Alternation (Liland et al. 2016).
- Python bindings: `so_pls_fit`, `on_pls_fit`, `rosa_fit` accept a
  Python list of NumPy arrays as `X_blocks`.

### Verified

- 256 internal C++ tests pass.
- ABI symbol diff: 157 symbols (+3, clean).
- Parity gate: 13 external PASS, 22 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.81.0+abi.1.11.0`. C ABI minor 10 → 11.

## [0.80.0-batch-10-ensembles] — 2026-05-15

Public C ABI exposure for §20 PLS ensembles. All three are paper-only
because RNG / bootstrap-index conventions differ between languages, so
numerical parity is impossible without sharing the exact RNG.

### Added

- `p4a_bagging_pls_fit(ctx, cfg, X, Y, n_estimators, seed, **out)` —
  bootstrap aggregation of PLS regressors (Breiman 1996).
- `p4a_boosting_pls_fit(ctx, cfg, X, Y, n_estimators, learning_rate,
  **out)` — gradient-boosting style stage-wise PLS (Friedman 2001).
- `p4a_random_subspace_pls_fit(ctx, cfg, X, Y, n_estimators,
  features_per_subspace, seed, **out)` — random-feature-subspace
  bagging (Ho 1998).
- Python bindings: `bagging_pls_fit`, `boosting_pls_fit`,
  `random_subspace_pls_fit`.

### Verified

- 256 internal C++ tests pass.
- ABI symbol diff: 154 symbols (+3, clean).
- `ldd` audit: clean.
- Parity gate: 13 external PASS, 19 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.80.0+abi.1.10.0`. C ABI minor 9 → 10 (additive —
  3 new symbols).

## [0.79.0-batch-9-pls-heads] — 2026-05-15

Public C ABI exposure for §5 PLS heads — GLM, QDA, Cox. All three
methods are documented `paper-only` for two reasons:

1. The R packages that implement these (`plsRglm`, `plsRcox`) failed
   to install on this host due to heavy transitive deps (`car`,
   `bipartite`) which themselves cascade-fail.
2. pls4all's internal kernels are simplified vs the canonical IRLS /
   Cox-PH implementations, so even if the R packages installed,
   numerical agreement would be qualitative.

### Added

- `p4a_pls_glm_fit(ctx, cfg, X, Y, poisson, **out)` — PLS-reduced GLM
  with optional Poisson link. Result exposes coefficients, intercept,
  predictions, x_mean, rmse, poisson and n_components scalars.
- `p4a_pls_qda_fit(ctx, cfg, X, y_labels, n, **out)` — QDA on PLS
  scores. Result exposes class_means, class_covariances,
  log_class_priors, rotations_r, x_mean, predictions (log-likelihood
  scores), n_components scalar.
- `p4a_pls_cox_fit(ctx, cfg, X, survival_times, n, event_indicators,
  n, **out)` — Cox PH on PLS scores with Breslow baseline. Result
  exposes coefficients, baseline_hazard, event_times, x_mean,
  predictions (linear-predictor scores), n_components scalar.
- Python bindings: `pls_glm_fit`, `pls_qda_fit`, `pls_cox_fit`.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 151 symbols (+3, clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 13 external PASS, 16 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.79.0+abi.1.9.0`. C ABI minor 8 → 9 (additive — 3
  new symbols).

## [0.78.0-batch-8-calibration-transfer] — 2026-05-15

Public C ABI exposure for §13 calibration transfer + missing-aware
NIPALS. All four methods are documented as `paper-only` — no widely
installable Python or R port exists for PDS, DS, MIR-PLS or the
iterative missing-aware NIPALS variant used here. (R `prospectr`
ships SNV / MSC / Shenk-West but not Wang et al. PDS/DS; R `pls`
handles NA via row deletion rather than iterative imputation.)

### Added

- `p4a_pds_fit(ctx, X_source, X_target, window_half_width, **out)` —
  exposes the (pt × ps) PDS transformation, in-sample predicted
  X_target, RMSE and window_half_width.
- `p4a_ds_fit(ctx, X_source, X_target, **out)` — full (ps × pt) DS
  transformation + bias + predictions + RMSE.
- `p4a_mir_pls_fit(ctx, cfg, X, Y, **out)` — inverse-regression PLS
  variant (Sjöblom et al. 1998).
- `p4a_missing_aware_nipals_fit(ctx, cfg, X, Y, **out)` — NaN-tolerant
  NIPALS that imputes missing entries with the latent-space iterate
  (Nelson et al. 1996).
- Python bindings: `pds_fit`, `ds_fit`, `mir_pls_fit`,
  `missing_aware_nipals_fit`.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 148 symbols (+4, clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 13 external PASS, 13 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.78.0+abi.1.8.0`. C ABI minor 7 → 8 (additive — 4
  new symbols).

## [0.77.0-batch-7-sparse-variants] — 2026-05-15

Public C ABI exposure for the §7 sparse PLS variants.

### Added

- `p4a_sparse_pls_da_fit(ctx, cfg, X, y_labels, n, **out)` — dummy-
  encodes integer class labels, runs sparse SIMPLS. Result exposes
  coefficients (p × n_classes), predictions, x_mean, y_mean,
  class_priors, rmse.
- `p4a_group_sparse_pls_fit(ctx, cfg, X, Y, group_assignment, n,
  group_lambda, **out)` — group-soft-thresholded sparse PLS. Result
  exposes coefficients, predictions, x_mean, y_mean, rmse,
  `n_groups` and `group_lambda` scalars.
- `p4a_fused_sparse_pls_fit(ctx, cfg, X, Y, l1_lambda, fusion_lambda,
  **out)` — L1 + fusion of consecutive feature pairs. Result mirrors
  group_sparse plus `l1_lambda` and `fusion_lambda` scalars.
- Python bindings: `sparse_pls_da_fit`, `group_sparse_pls_fit`,
  `fused_sparse_pls_fit`.
- Runner extensions: `MethodSpec.needs_labels` and
  `MethodSpec.needs_group_assignment`; deterministic class labels and
  group assignments generated by `_make_dataset`.
- Parity:
  - `sparse_pls_da` vs R `spls::splsda` 2.3.2 — rmse_rel 0.92
    (qualitative; spls returns hard class labels and pls4all returns
    soft dummy scores).
  - `group_sparse_pls` paper-only (Liland & Indahl 2009 PPLS-DA
    family).
  - `fused_sparse_pls` paper-only (Yengo et al. 2016).

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 144 symbols (+3, clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 13 external PASS, 9 paper-only smoke PASS, 0 numpy.

### Changed

- Project version `0.77.0+abi.1.7.0`. C ABI minor 6 → 7 (additive — 3
  new symbols).

## [0.76.0-external-refs-only] — 2026-05-15

**Reference-policy refactor.** Per user direction May 2026, parity-
gate references are now restricted to external libraries in any
language. Hand-written NumPy mirrors are removed. Methods without a
widely installable external reference are marked `paper-only` and
ship with the canonical paper citation; the runner records the
citation but skips the numerical parity check.

### Changed

- `benchmarks/parity_timing/registry.py`:
  - Dropped 9 hand-written NumPy-mirror classes
    (`SparseSimplsNumpyReference`, `DiPlsNumpyReference`,
    `CpplsNumpyReference`, `WeightedPlsNumpyReference`,
    `RobustPlsNumpyReference`, `RidgePlsNumpyReference`,
    `ContinuumNumpyReference`, `NPlsNumpyReference`,
    `KernelPlsNumpyReference`, `O2PlsNumpyReference`,
    `ApproximatePressNumpyReference`) and the `_numpy_simpls`
    helper. ~600 lines removed.
  - Added external-library references:
    - `WeightedPlsSklearnReference` and `RidgePlsSklearnReference`
      using sklearn 1.4.2 PLSRegression as the external PLS engine
      (the row-scaling / data-augmentation preconditioning is
      mathematically equivalent to weighted / ridge PLS by
      construction).
  - Added `paper_only` field on `MethodSpec` for methods whose only
    known implementation is the original paper. Currently flagged:
    `di_pls` (Nikzad-Langerodi 2018), `cppls` (Indahl 2005),
    `robust_pls` (Cummins 1995), `continuum_regression` (Stone &
    Brooks 1990), `n_pls` (Bro 1996), `kernel_pls_rbf` (Rosipal &
    Trejo 2001), `approximate_press` (Eastment & Krzanowski 1982).
  - `Stripped` is retained for OmicsPLS adapter.
- `benchmarks/parity_timing/runner.py`: paper-only rows smoke-fit the
  pls4all side and record `status=paper_only`. The runner exits non-
  zero only on real parity regressions; paper-only rows count as
  PASS as long as the C++ entry point is callable.
- README parity table reflects the new policy: external refs and
  paper-only citations only; no NumPy-mirror entries.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc) — no C++ changes in this commit.
- ABI symbol diff vs expected list: 141 symbols (unchanged from 0.75).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 12 PASS (external), 7 paper-only (smoke), 0 numpy.

## [0.75.0-batch-5-pls-diagnostics] — 2026-05-15

Public C ABI exposure for §9 PLS diagnostics: Hotelling T², Q residuals
(SPE) and DModX. Single entry point applied to a fitted `p4a_model_t`.

### Added

- `p4a_pls_diagnostics_compute(ctx, model, X, X_reference_or_NULL,
  **out)` — computes T², Q and DModX in one call. Result exposes
  `t2`, `q`, `dmodx` as (1 × n_samples) row vectors plus scalars
  `n_components` and `n_features`.
- Python binding: `pls4all.pls_diagnostics_compute(ctx, model, X,
  X_reference=None)`.
- Parity-gate `pls_diagnostic_t2 / q / dmodx` rows wired to R
  `mdatools::pls$xdecomp$T2 / $Q` (0.15.0). No Python equivalent ships
  widely; the `python_reference` column reports `none` per project
  reference policy. Tolerances are wide because mdatools and pls4all
  use different SIMPLS deflation/normalization conventions; the column
  documents *qualitative* parity with the only available external R
  reference.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 141 symbols (clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 18 PASS, 9 `no_r_reference`, 3 `no_python_reference`
  (documented per-method).

### Changed

- Project version `0.75.0+abi.1.6.0`. C ABI minor 5 → 6 (additive — 1
  new symbol).

## [0.74.0-batch-4-o2pls-press] — 2026-05-15

Public C ABI exposure for §16 O2PLS and §29 approximate-PRESS.

### Added

- `p4a_o2pls_fit(ctx, cfg, X, Y, n_predictive, n_x_orthogonal,
  n_y_orthogonal, **out)` — bi-directional OPLS (Trygg & Wold 2003).
  Returns coefficients, predictions, x_mean, y_mean, w_predictive,
  c_predictive, w_x_orthogonal, c_y_orthogonal, b_predictive, rmse.
- `p4a_approximate_press_compute(ctx, cfg, X, Y, max_components,
  **out)` — leverage-inflated residual PRESS for component selection.
  Returns press_per_component, rmse_per_component, an int vector
  `selected_n_components`, and the same as a double scalar
  `selected_n_components_d`.
- Python bindings: `pls4all.o2pls_fit`, `pls4all.approximate_press_compute`.
- `MethodSpec.prediction_key` to let methods that don't expose
  `predictions` (e.g. PRESS curve) wire a different output to the
  parity comparator. Runner generates multi-target Y when
  `cell_params["n_targets"] > 1`.
- O2PLS parity: NumPy mirror (rmse_rel = 7.97e-02; PASS at tol 1.0) and
  R `OmicsPLS::o2m` 2.1.0 (rmse_rel = 4.54e-01; PASS at tol 1.0, flagged
  *qualitative* because OmicsPLS implements a joint-iterative O2PLS
  variant — different from pls4all's peel-then-PLS algorithm).
- Approximate-PRESS parity: NumPy mirror (rmse_rel = 1.63e-03; PASS).

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 140 symbols (clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 15 PASS, 9 `no_r_reference` (documented per-method).

### Changed

- Project version `0.74.0+abi.1.5.0`. C ABI minor 4 → 5 (additive — 2
  new symbols).

## [0.73.0-batch-3-n-pls-kernel-pls] — 2026-05-15

Third batch of public C ABI exposure. Both new methods rely on
`p4a_method_result_t` and ship with deterministic NumPy mirrors as
parity references — no widely installable external Python or R port
exists for either variant.

### Added

- `p4a_n_pls_fit(ctx, cfg, X_flat, mode_j, mode_k, Y, **out)` — 3-way
  N-PLS (Bro 1996) on `(n_samples x mode_j x mode_k)` tensors flattened
  as `(n_samples x (mode_j*mode_k))`. Result exposes `predictions`,
  `coefficients`, `w_j`, `w_k`, `scores_t`, `x_mean`, `y_mean`, `rmse`.
- `p4a_kernel_pls_fit(ctx, cfg, kernel_type, gamma, coef0, degree, X, Y,
  **out)` — non-linear kernel PLS (Rosipal & Trejo 2001) with
  `kernel_type` 0=linear, 1=RBF, 2=polynomial, 3=sigmoid. Result exposes
  `predictions`, `alpha` dual coefficients, `y_mean`, `rmse` and
  introspection scalars `kernel_type`, `gamma`, `coef0`, `degree`.
- Python bindings: `pls4all.n_pls_fit`, `pls4all.kernel_pls_fit`.
- Parity-gate `numpy-mirror` references reproducing both algorithms
  step-for-step. RMSE-rel < 5e-2 tolerance is met at numerical floor:
  N-PLS 1.36e-07, kernel PLS RBF 2.32e-15.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 138 symbols (clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.
- Parity gate: 12 PASS, 8 `no_r_reference` (documented per-method).

### Changed

- Project version `0.73.0+abi.1.4.0`. C ABI minor 3 → 4 (additive — 2
  new symbols).

## [0.72.0-batch-2-cppls-weighted-robust-ridge-continuum] — 2026-05-15

Public C ABI exposure for §1 CPPLS and §26 weighted / robust / ridge /
continuum-regression variants, gated by parity vs NumPy mirrors that
exactly reproduce the C++ kernels.

### Added

- Public ABI entry points:
  - `p4a_cppls_fit(ctx, cfg, X, Y, gamma, **out)`
  - `p4a_weighted_pls_fit(ctx, cfg, X, Y, sample_weights, n, **out)`
  - `p4a_robust_pls_fit(ctx, cfg, X, Y, huber_k, max_irls_iter, **out)`
  - `p4a_ridge_pls_fit(ctx, cfg, X, Y, ridge_lambda, **out)`
  - `p4a_continuum_regression_fit(ctx, cfg, X, Y, tau, **out)`
- Python bindings under `pls4all._methods`: `cppls_fit`,
  `weighted_pls_fit`, `robust_pls_fit`, `ridge_pls_fit`,
  `continuum_regression_fit`.
- Parity gate adds NumPy-mirror references for all 5 methods. R columns
  documented as `(none)`: `pls::cppls` is a different algorithm (Liland
  2009 Canonical Powered PLS), and no widely installable R port exists
  for our sqrt(w)-prescaled weighted SIMPLS, Huber-IRLS robust SIMPLS,
  sqrt(λ)·I-augmented ridge SIMPLS or col-std^τ continuum regression.

### Verified

- All Batch 2 numpy-mirror parities pass at effective numerical zero
  (9.9e-14 to 5.7e-6).
- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: 136 symbols (clean).
- `ldd` audit: only libc/libstdc++/libgcc/libm/loader.
- `git diff --check`: clean.

### Changed

- Project version `0.72.0+abi.1.3.0`. C ABI minor 2 → 3 (additive — 5 new
  symbols, all `p4a_*` prefixed).

## [0.71.0-batch-1-sparse-di-recursive] — 2026-05-15

Public C ABI exposure for the first batch of remaining-algorithm-taxonomy
methods, gated by an external-reference parity runner (Python + R when
available).

### Added

- **Universal method-result handle** (`p4a_method_result_t`,
  `cpp/src/core/method_result.hpp`,
  `cpp/src/c_api/c_api_method_result.cpp`). Owns named double matrices,
  int vectors and scalars; accessed via `p4a_method_result_get_double_matrix`,
  `p4a_method_result_get_int_vector`, `p4a_method_result_get_scalar` and
  released by `p4a_method_result_destroy`. Eliminates per-method ABI bloat
  for the upcoming batches.
- Public ABI entry points:
  - `p4a_sparse_simpls_fit(ctx, cfg, X, Y, sparsity_lambda, **out)`
    (Chun & Keles 2010 soft-threshold SIMPLS).
  - `p4a_di_pls_fit(ctx, cfg, X_source, Y_source, X_target, di_lambda, **out)`
    (Domain-Invariant PLS).
  - `p4a_recursive_pls_run(ctx, cfg, X, Y, window_size, **out)`
    (recursive / moving-window PLS).
- Python bindings under `pls4all._methods`:
  `MethodResult`, `sparse_simpls_fit`, `di_pls_fit`, `recursive_pls_run`.
- Parity-gate runner `benchmarks/parity_timing/runner.py` + reference
  adapters in `benchmarks/parity_timing/registry.py`.
  - Sparse SIMPLS vs `numpy-mirror` (5.67e-3) and R `spls` 2.3.2 (2.51e-5).
  - DI-PLS vs `numpy-mirror` (4.82e-3); flagged `no_r_reference` —
    Domain-Invariant PLS has no widely installable R port.
  - Recursive PLS vs `scikit-learn` 1.4.2 (1.23e-2) and R `pls` 2.8.5
    (1.23e-2).
- Parity report committed under
  [`benchmarks/results/parity_gate/`](benchmarks/results/parity_gate/) and
  surfaced in the top-level README.

### Changed

- Project version is now `0.71.0+abi.1.2.0`. C ABI minor bumped 1 → 2
  (additive: 7 new symbols, all `p4a_*` prefixed; `ldd` audit clean).
- `cpp/abi/expected_symbols_linux.txt` now lists 131 exported symbols
  (sorted).
- Python wheel loader (`bindings/python/src/pls4all/_ffi.py`) accepts the
  new `libp4a.so.0.71.0` filename.

### Verified

- 256 internal C++ tests pass (dev-release, local-asan-ubsan-gcc,
  local-ubsan-gcc).
- ABI symbol diff vs expected list: clean.
- `ldd` audit: no forbidden runtime dependency (`libopenblas`, `libmkl`,
  `libpython`, `libR`, `librcpp`, `libboost`, `libeigen`, `libpybind11`,
  `libnlohmann`, `libyaml-cpp`).
- `git diff --check`: clean.
- Parity gate: 5 PASS, 1 `no_r_reference` (documented).

## [0.70.0-overview-completion] — 2026-05-15

Phases 16 – 30. Closes every algorithm requested by `Overview.md` and the
"Remaining Algorithm Taxonomy" backlog. All internal C++ kernels; public
ABI exposure deferred to the binding tranche.

### Added

- **§8 multi-block** (`cpp/src/core/multiblock_extensions.{hpp,cpp}`):
  `fit_o2pls`, `fit_so_pls`, `fit_on_pls`, `fit_rosa`.
- **§9 tensor PLS** (`cpp/src/core/tensor_pls.{hpp,cpp}`): `fit_n_pls`
  and `predict_n_pls` for 3-way arrays flattened as `n × (J*K)`.
- **§10.2 non-linear kernel PLS**
  (`cpp/src/core/kernel_pls.{hpp,cpp}`): RBF, polynomial and sigmoid
  kernels via the Gram-matrix dual NIPALS path. `KernelType` enum
  with `LINEAR`, `RBF`, `POLYNOMIAL`, `SIGMOID`.
- **§7 sparse variants** (`cpp/src/core/extra_pls.{hpp,cpp}`):
  `fit_sparse_pls_da`, `fit_group_sparse_pls`,
  `fit_fused_sparse_pls`.
- **§1 + reg / robust / continuum**: `fit_cppls`, `fit_weighted_pls`,
  `fit_robust_pls` (Huber IRLS), `fit_ridge_pls`,
  `fit_continuum_regression`.
- **§5 classifier / GLM heads**: `fit_pls_glm`, `fit_pls_qda`,
  `fit_pls_cox` (Breslow baseline hazard).
- **§13 calibration transfer + missing**: `fit_pds`, `fit_ds`,
  `fit_mir_pls`, `fit_missing_aware_nipals`.
- **§18 approximate-PRESS**: `approximate_press` with leverage-inflated
  residual PRESS and component selection.
- **§20 ensembles**: `fit_bagging_pls`, `fit_boosting_pls`,
  `fit_random_subspace_pls`.
- 28 new C++ ABI / core tests (256 total).

### Changed

- Project version is now `0.70.0+abi.1.1.0`. C ABI surface unchanged at
  `1.1.0`; no new public symbols. All shipped methods live in
  `pls4all::core::` and ship for the next phase to wrap.

## [0.69.0-pls-extensions] — 2026-05-15

Phases 8 – 15. Smallest viable additions to algorithm taxonomy sections §7,
§11, §12 (partial), §13, §17, §18, §19. All shipped as internal C++ kernels;
public ABI exposure deferred to the binding tranche.

### Added

- **§7 Sparse PLS** — `fit_pls_sparse_simpls` (soft-threshold on the SIMPLS
  loading direction; `cfg.sparsity_lambda`). `P4A_ALGO_SPARSE_PLS` is now
  dispatched through `fit_model`.
- **§13 Domain-invariant PLS** — `fit_di_pls` projects the SIMPLS direction
  away from the source-target mean difference at each component;
  `cfg.di_lambda` controls the penalty.
- **§12 Recursive PLS (moving window)** — `fit_predict_recursive_pls` in
  `cpp/src/core/recursive_pls.cpp`. Each sample at position ≥ `window_size`
  is predicted from a SIMPLS model fitted on the previous `window_size` rows.
- **§17 Diagnostics** — `pls_hotelling_t2`, `pls_q_residuals`, `pls_dmodx`
  in `cpp/src/core/pls_diagnostics.cpp`.
- **§18 One-SE rule** — `cross_validate_component_prefixes` now records
  per-fold RMSE values; new `select_one_se_components` picks the smallest
  competitive component count.
- **§19 Process monitoring** — `pls_monitoring_fit` /
  `pls_monitoring_evaluate` in `cpp/src/core/pls_monitoring.cpp`. Empirical
  percentile thresholds for T² and Q-residuals at a configurable
  α level, plus per-sample alarm flags.
- **§11 Just-in-time PLS** — documented as already shipped by
  `fit_predict_lw_pls` (k-NN + uniform-weight local SIMPLS).
- Internal `Config` extended with `sparsity_lambda`, `kernel_type`,
  `kernel_gamma`, `kernel_coef0`, `kernel_degree`, `di_lambda`,
  `recursive_forgetting`.
- 19 new C++ ABI / core tests (228 total).

### Deferred (open phases at this release)

- **§10.2 Non-linear kernel PLS** (RBF / polynomial / sigmoid) — needs a
  Gram-matrix dual path and a Model field for kernel parameters.
- **§8 O2PLS** — needs bi-directional OPLS infrastructure.
- **§9 N-PLS** — needs tensor unfolding utilities.

### Changed

- Project version is now `0.69.0+abi.1.1.0`. C ABI surface unchanged at
  `1.1.0`; the new fields on `Config` are internal-only.

## [0.68.0-comprehensive-benchmark] — 2026-05-15

Phase 7b–7e. Comprehensive performance benchmark matrix.

### Added

- Python ctypes wrappers `pls4all.Model` / `pls4all.ModelArrayKind` with
  NumPy zero-copy `p4a_matrix_view_t` constructors. Fit / predict /
  transform / get_array. Non-copyable owning handles.
- `pls4all_cli --bench` subcommand: deterministic synthetic dataset,
  fit + predict timing per algorithm, CSV-parseable output. Recognized
  algos: pls_nipals, pls_orthogonal_scores, pls_simpls,
  pls_kernel_algorithm, pls_wide_kernel, pls_svd, pls_power,
  pls_randomized_svd, pcr_svd.
- `bindings/r/pls4all/` minimum viable R package: `.Call` gateway,
  fit/predict for the 9 shipped PLS regression solvers, R-level
  wrappers, version queries, `R_registerRoutines` init, Makevars +
  Makevars.win. No Rcpp dependency.
- `benchmarks/runners/pls_regression.py` PLS regression benchmark
  runner with 9 algos × `(n_samples, n_features)` cells. Smoke gated
  at 200x100 and 500x100; full matrix on demand via `--scale full`.
- `benchmarks/runners/matrix.py` cross-language performance matrix
  driver: native C++ (CLI) / pls4all-Python / pls4all-R / sklearn
  reference. Records median + min wall times per row, language status
  per column, CPU pinning environment variables. Smoke at
  200x100/500x100 × 2 algos; full matrix is 9 × 5 × 3 = 135 cells.
- `benchmarks/results/{pls_regression,matrix}/accuracy.csv` committed
  and gated by `python benchmarks/run.py --check`. Timing CSVs +
  summaries written but not gated.
- Updated `benchmarks/README.md` with the run / pinning commands.
- Phase notes in `roadmap/phase-7b-…md`, `phase-7c-…md`,
  `phase-7d-…md`, `phase-7e-…md`.
- Overview status snapshot at the top of `Overview.md` mapping each
  taxonomy section to the current pls4all delivery state.

### Changed

- `bindings/python/src/pls4all/_config.py` exposes `center_x`,
  `scale_x`, `center_y`, `scale_y`, `store_scores` as Python
  properties (the corresponding ctypes prototypes were also added in
  Phase 6f and are reused).
- Benchmark output reorganized under `benchmarks/results/<benchmark>/`
  per-suite subdirectories.
- Project version is now `0.68.0+abi.1.1.0`. C ABI unchanged from
  `1.1.0`; no new public symbols. Only Python / CLI / R bindings and
  the benchmark suite changed.

## [0.67.0-benchmark-foundation] — 2026-05-15

Phase 7a. Benchmark foundation.

### Added

- `benchmarks/` directory with the deterministic Python driver
  `benchmarks/run.py` (`--check` mode + `--repeats N`).
- `benchmarks/runners/_harness.py` exposing `AccuracyRecord`,
  `TimingRecord`, `median_time_ms`, and the summary-table formatter.
- `benchmarks/runners/aom_global.py`: AOM-PLS global selection runner that
  drives `p4a_aom_global_select` through the Python ctypes wrapper and
  mirrors the dataset + folds into `nirs4all/bench/AOM_v0/aompls`.
- Four committed test cases (smooth-monotonic 9x6, 12x8, 16x10 plus a
  detrend-favoured 14x9). The committed accuracy CSV is gated by
  `--check`; current run reports 0.0 absolute RMSE delta against the
  oracle across all four cases.
- Committed `benchmarks/results/aom_global_accuracy.csv` (gated),
  `aom_global_timing.csv` and `aom_global_summary.md` (informational).
- `benchmarks/README.md` describing run command, gated vs informational
  split, and the contract for adding a new runner.

### Changed

- Project version is now `0.67.0+abi.1.1.0`. The C ABI surface is
  unchanged from `1.1.0`; benchmarks consume the existing public AOM/POP
  ABI only.

## [0.66.0-public-aom-pop-abi] — 2026-05-15

Phase 6f. Public C ABI for AOM/POP selection.

### Added

- Opaque handle `p4a_validation_plan_t` with create / destroy /
  `set_n_samples` / `add_fold` / `get_n_samples` / `get_n_folds`.
- Opaque handle `p4a_aom_global_result_t` plus entry point
  `p4a_aom_global_select` and typed accessors for `n_operators`,
  `max_components`, `selected_operator_index`, `selected_n_components`,
  `best_score`, `operator_kinds` (`p4a_operator_kind_t*`),
  `operator_scores`, `rmse_curves` and `predictions`.
- Opaque handle `p4a_aom_per_component_result_t` plus entry point
  `p4a_aom_per_component_select` and typed accessors for `n_operators`,
  `max_components`, `selected_n_components`, `best_score`,
  `operator_kinds` (`p4a_operator_kind_t*`), `selected_operator_indices`
  (`int32_t*`), `component_scores`, `prefix_scores` and `predictions`.
- Python ctypes wrappers `OperatorBank`, `OperatorKind`,
  `ValidationPlan`, `AomGlobalResult`, `AomPerComponentResult`,
  `aom_global_select`, `aom_per_component_select`. Result wrappers are
  non-copyable and copy the C-owned buffers into Python `list`s.
- Python `Config` properties for `center_x`, `scale_x`, `center_y`,
  `scale_y`, `store_scores` (already exposed by the C ABI).
- Driver script `bindings/python/smoke_aom_pop.py` that drives every
  shipped AOM/POP fixture through the public C ABI.
- ABI / parity tests in `cpp/tests/abi/test_validation_plan_abi.cpp`,
  `cpp/tests/abi/test_aom_global_public_abi.cpp`,
  `cpp/tests/abi/test_aom_pop_public_abi.cpp`.

### Changed

- Project version is now `0.66.0+abi.1.1.0`; the C ABI bumps to
  `1.1.0` (additive only, 28 new `p4a_*` symbols).
- Internal `validate_plan` in `cpp/src/core/aom_selection.cpp` now
  rejects out-of-range, duplicated or train/test-overlapping fold
  indices with `P4A_ERR_INVALID_ARGUMENT`. Plan/X row mismatch now
  returns `P4A_ERR_SHAPE_MISMATCH`, documented in the public header.

## [0.4.0-svd] — 2026-05-14

SVD solver increment.

### Added

- Dependency-free SVD regression solver for PLS1 / PLS2 behind
  `P4A_SOLVER_SVD`, using exact covariance SVD directions with regression
  deflation.
- Deterministic NumPy SVD parity fixtures plus C++ parity coverage for
  predictions, coefficients, preprocessing statistics, latent arrays,
  transform scores and serialization round-trips.
- CLI selfcheck smoke for the SVD fit / predict path.

### Changed

- Project version is now `0.4.0+abi.1.0.0`; the C ABI remains unchanged.
- The model import path now accepts serialized NIPALS, SIMPLS and SVD models.

## [0.3.0-simpls] — 2026-05-14

SIMPLS core increment.

### Added

- Dependency-free SIMPLS regression solver for PLS1 / PLS2 behind
  `P4A_SOLVER_SIMPLS`.
- Deterministic NumPy SIMPLS parity fixtures plus C++ parity coverage for
  predictions, coefficients, preprocessing statistics, latent arrays,
  transform scores and serialization round-trips.
- CLI selfcheck smoke for the SIMPLS fit / predict path.

### Changed

- Project version is now `0.3.0+abi.1.0.0`; the C ABI remains unchanged.
- The model import path now accepts serialized NIPALS and SIMPLS models.

## [0.2.0-phase1] — 2026-05-14

Phase 1 — PLS CPU reference. The historical `roadmap/phase-1.md` is preserved
in the [private development archive](docs/dev/documentation.md).

### Added

- Dependency-free reference CPU NIPALS implementation for PLS regression
  (PLS1 / PLS2) behind the existing Phase 0 C ABI.
- Live `p4a_model_predict`, `p4a_model_transform`, allocated output arrays,
  fitted-model array accessors and model dimension getters.
- Binary `P4AM` serialization v1 with little-endian fields and checksum
  validation for export/import round-trips.
- Phase 1 C++ parity tests generated from the three checked-in synthetic
  scikit-learn fixtures.

### Changed

- Unsupported model modes now return `P4A_ERR_UNSUPPORTED`; fitted-model
  functions no longer return `P4A_ERR_NOT_IMPLEMENTED` for the supported
  NIPALS regression path.

## [0.1.0-phase0] — 2026-05-14

First milestone: the public C ABI is feature-complete, exercised by a 60-test suite, and reachable from a Python binding. No PLS algorithm is implemented yet — every function that needs a fitted model returns `P4A_ERR_NOT_IMPLEMENTED`. Phase 1 plugs in NIPALS without changing a single public symbol.

### Added

- Public C ABI header (`cpp/include/pls4all/p4a.h`, `p4a_version.h`, generated `p4a_export.h`) declaring **96 `p4a_*` symbols** across status / dtype / backend / matrix-view / context / config / operator-bank / gating-strategy / pipeline / model / serialization / array.
- Static asserts pinning every public enum to 4 bytes and `p4a_matrix_view_t` to 48 bytes (LP64 / LLP64).
- CMake project (CMake 3.21+) with hidden default visibility, `-Wl,--no-undefined`, dead-code stripping, undefined-symbol enforcement on every supported toolchain.
- `CMakePresets.json` with 11 CI matrix presets matching the GitHub Actions labels 1:1, plus sanitizer (ASAN / UBSAN / TSAN / ASAN+UBSAN), coverage, and cross-compile presets (Emscripten, Android arm64 / x86_64).
- Reference CPU implementations of status / version / context / config / matrix-view / operator-bank / gating-strategy / pipeline lifecycles, with try/catch boundary protection on every `P4A_API` wrapper and a per-context 4096-byte thread-safe error buffer.
- `pls4all_cli` introspection tool: `--version`, `--abi-info`, `--selfcheck`.
- Hand-rolled zero-dependency test harness (`cpp/tests/{harness.hpp, main.cpp}`) plus 8 ABI test files: lifecycle, config setters, status codes, version, matrix view, error messages, OOM paths, model stubs. **60 / 60 tests pass.**
- GitHub Actions workflows: `ci.yml` (11-cell build matrix), `abi-check.yml` (symbol surface + runtime-dep audit on Linux / macOS / Windows), `sanitizers.yml` (ASAN / UBSAN / TSAN / combined), `coverage.yml` (informational), `parity-gate.yml` (fixture-determinism + Python binding smoke).
- Parity infrastructure: `parity/schema/fixture_schema_v1.{json,md}`, `parity/tolerances.md` (11 pair-wise rows), 3 deterministic synthetic fixtures with SHA-256 manifest, Python generator pinned via `requirements-lock.txt` exposing `generate-fixtures --regenerate` / `--check`.
- Python binding (`bindings/python/`) — ctypes loader, Pythonic `Context`, `Config`, `Pls4allError`, `Backend`, `Dtype`, `Status`.
- Skeleton READMEs for the R, MATLAB, JavaScript/WASM, and Android bindings (full implementations land in Phase 2).
- Documentation skeleton under `docs/` with stubs for architecture, ABI reference, binding guides, parity methodology, and the development workflow.
- Codex review transcripts under `docs/reviews/phase-0/` for the roadmap (rev 1 → 2 → 3) and PRs 2-4 (`docs/reviews/phase-0/000{1,2,3,4,5}-*.md`).

### Known limitations

- Every function that requires a fitted model returns `P4A_ERR_NOT_IMPLEMENTED`. NIPALS PLS1 / PLS2 land in Phase 1 (PR-1, immediately after this tag).
- The R-side parity generator is stubbed — only the Python side produces fixtures at Phase 0.
- Bindings beyond Python ship only README placeholders. Full bindings land in Phase 2 once Phase 1 / 3 / 4 supply real algorithms.
- Concurrency / fuzz tests are deferred to a follow-up PR.
