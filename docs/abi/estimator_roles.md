# Generic estimator roles

A catalog ID identifies the numerical method. The estimator manifest describes
its available operations, accepted parameters, required inputs and fitted-state
format. Bindings use those declarations to fit, transform or predict against the
same native implementation. A direct C procedure can also appear in the catalog.

## Fit and reuse a model

1. Read the estimator manifest to choose a method and check its roles and input requirements.
   An input listed as optional can be required for some parameter values: the
   manifest's `required_when` entries (`n4m_method_input_condition_v1`) name
   the input, the parameter and the values that require it. For example,
   `preprocessing.orthogonalization.epo` requires `y` when `differences` is
   `regression` (its default) and not in `groups` mode.
   A parameter can apply to some choices of an enum only: its manifest entry
   carries `active_when` (`{"parameter", "values"}`). A value different from
   the default is refused when the controlling enum has another choice; the
   default is always accepted, so the resolved parameters returned by
   `n4m_estimator_get_params` recreate the estimator unchanged. For example,
   `selection.cars` uses `top_k` only with
   `procedure=independent_fixed_size_chains`, as in `preset="auswahl_0_9"`.
2. Create the estimator with `n4m_estimator_create` and fit it with
   `n4m_estimator_fit`. Supply the required targets and fit only on training rows.
3. Apply a supported operation to new sample rows. A failed refit preserves the
   previous fitted state. Call `n4m_estimator_is_fitted` when the caller needs
   to distinguish fitted and unfitted handles.
4. For a stateful estimator, request its export size and write N4ME bytes into
   the caller's buffer. If the fitted state contains training rows, its export
   requires the explicit `N4M_EXPORT_ALLOW_TRAINING_ROWS` flag.
5. Import the bytes with `n4m_estimator_import_from_buffer`. Both this function
   and role pipelines require N4ME states written with ABI 2.32 through 2.34. Fit models
   saved by earlier releases again.

The JSON manifest lists the names of selection results in `selection_outputs`.
These entries of `n4m_estimator_fit_result` describe what the fit chose, the
candidates, their scores and the criterion. Read the entries present for the
current settings. For example, AOM-PLS-DA reports `rmse_curves` for global
selection and `component_scores` for per-component selection. Methods without
a choice have an empty list.

## Presets

A method option names a convention: an algorithm variant, a numerical rule or
a scope rule. A catalog preset names a published package that uses a
combination of such conventions. The catalog `estimator.presets` list declares
each preset with its `id`, its `reference` (package, version and function), its
`fixed` values (conventions the package hard-codes) and its `defaults` (package
argument defaults a caller may override). A method with presets gains a
generated enum parameter `preset`, with choices `none` (the default) and the
preset ids. The manifest JSON publishes every method's `"presets"` array, which
is empty for a method without presets:
`{"id", "reference", "fixed": {name: value}, "defaults": {name: value}}`.

### Preset-scoped options (ABI 2.30)

Use `estimator.params` for independently selectable conventions and
`estimator.internal` for package-specific behaviour. Each internal option
declares only its name, enum type, choices and default. The internal default is the first choice. Bind each option in at least one preset's `fixed`
map. The generator rejects name collisions, unused options and internal
assignments in `defaults`.

For example, the `energy` preset fixes `permutation_tail=strict`.
Callers select `EnergyDistance(preset="energy")`. Passing
`permutation_tail` directly fails. The C descriptors, public option tables
and generated Python, R, JS and MATLAB constructors expose the selector.
The manifest and documentation show the fixed values on each preset row.
The core stores resolved non-default choices in N4ME. Loading checks these
values against the selector and refuses missing or contradictory choices.
Recreate old fits that set a removed option explicitly using the package
preset. The public parameter round trip uses the selector.

The core resolves each public parameter in this order:

1. an explicit value that differs from the catalog default;
2. otherwise the value the selected preset assigns;
3. otherwise the explicit value or the catalog default.

An explicit value equal to the catalog default therefore counts as unset under
a preset. The generated Python and R classes send every parameter, defaults
included, so this rule lets a preset apply through them. To run a
package-defined procedure with an option at its catalog default, pass
`preset="none"` with explicit options.

Validation refuses an explicit value that contradicts a fixed preset value
(`parameter 'clip' is fixed to unit_interval by preset='plantcv'`). It accepts
an explicit value equal to the fixed value. A preset value is inert when the
caller's other choices make its parameter inactive (`active_when`), and the
same value sent back explicitly is also accepted. N4ME writes the resolved
values, so a preset's values appear explicitly in the payload, and
`n4m_estimator_get_params` returns them for a new create. Both round trips
reproduce the estimator. For example,
`preprocessing.signal_conversion.reflectance_from_references` with
`preset="plantcv"` resolves `clip="unit_interval"`.

### Package profiles

| Method | Preset | Behaviour and inputs |
| --- | --- | --- |
| X outlier | `sklearn_1_9` | `mcd_schedule=partition_500` uses random h-subsets and retains duplicate finalists. Above 500 rows provide partition, local-start and merge permutations in draw order. |
| X outlier | `robustbase_0_99_det` | `mcd_schedule=refine_all` concentrates every recorded zero-based initial support. The FAST-MCD preset `robustbase_0_99` uses the partition sizes and trial budget. Neither generates R random streams. |
| Spline smoothing | `scipy_1_18_1` | Start with the full knot workspace and keep the returned curve. The default returns the input spectrum when the weighted residual exceeds 1.01 times the smoothing budget. |
| SO-PLS, ROSA, MB-PLS and standardized SIMPLS | `multiblock_0_8_10` | Use pooled prediction, recycled means and query-local preprocessing respectively. Query-dependent predictions have no fixed affine export. |
| Continuum regression | `jico_0_1` | Normalize nonzero residual directions even after numerical exhaustion. Only the first OLS direction is identifiable. |
| CPPLS | `pls_2_8_5` | Use the responses without centring them in the canonical step. |
| Robust PLS | `chemometrics_1_4_4`, `chemometrics_1_4_4_l1m` | Subtract the medians of the scores in column-major order, after column medians (`opt = "median"`) or L1 medians (`opt = "l1m"`, the default of the package). |
| GA | `plsvarsel` | Keep parent fitness and return the first widest chromosome. |
| Random Frog, IRF, SPA, VISSA | `auswahl_0_9` | Match scalar partition ties, exhausted interval starts and zero-norm projection. The centered profile uses the same rules. |
| CARS, IRIV | `carsalgo_0_5_no_plot`, `libpls_1_95` | The CARS preset reproduces a missing plot object. The IRIV preset refuses a sampling round with fewer than five variables. Native IRIV proceeds to backward elimination. |
| VSN | `matlab` | MBA-GUI scalar one-pair reduction, nonfinite normalization and undefined weights for mixed automatic controls. |
| VSN | `matlab_prompt` | Supply the two answers as tolerance and order. Replay only the final fit draws after the interactive grid. The frozen Octave case uses 0.1 and 2. |
| VSN | `nirapi_1_0`, `nirapi_1_0_integer` | Sample two wavelengths, retry singular draws, use strict residual scoring, mean of products and population SD. One row receives unit weights. Select integer storage explicitly because the matrix input is double. |
| Energy, Q residuals | `energy`, `specproc` | Strict permutation tail and limiting formula for absolute Jackson power below 0.001. |
| Y outlier | `feature_engine_1_9` | Refuse a zero fitted span. |
| Local SNV, robust SNV, wavelet denoise | `psnv`, `desctools`, `skimage` | Preserve nonfinite values from zero SD, zero MAD and empty detail median respectively. |

Use the method's own scientific page for its output convention, observed
comparison profiles and tolerances. The public header specifies the status,
ownership and shape contract of each operation.

The following choices affect the interpretation of a comparison.

- `PLSCanonical.predict` regresses the response on the X scores. The
  `scikit_learn_1_9_1` preset uses the package prediction rule.
- `MissingAwareNIPALS` uses observed cells for its final loadings.
  The `mixomics` preset retains the package denominator.
- With three or more blocks the default OnPLS calculation treats the
  blocks symmetrically. The `onpls_0_0_1` preset preserves the package
  update order.

OnPLS publishes calibration diagnostics through `n4m_estimator_fit_result`.
The block suffix is zero-based. `block_reconstruction_0` contains the centered
reconstruction of the first calibration block. `joint_scores_0` contains
that block's joint calibration scores. The fitted transform returns joint
scores for supplied rows. The N4ME state retains the fitted projection and
omits the calibration diagnostics.

## Augmenters that depend on the other rows

The `capabilities` array of the JSON manifest contains `batch_dependent` when a
row of the output of an augmenter depends on the values of the other rows of
the call. This holds for `augmentation.mixup.mixup` and
`augmentation.mixup.local_mixup`, which combine rows, for
`augmentation.splines.spline_y_perturbations`, whose amplitude comes from the
maximum of the matrix, and for `augmentation.noise.detector_noise`, whose number
of random draws for a row depends on its values. Give these methods all training rows of a fold in one
call. If the rows are split into several calls, the results can change even with
the same seed. The flag is in the JSON manifest only, not in the capability
bits of `n4m_method_info_v1`.

## Transformers with an inverse

The `capabilities` array contains `inverse_transform` when
`n4m_estimator_inverse_transform` returns the input of `n4m_estimator_transform`. This
holds for the column scalers `standard_scale`, `simple_scale`, `normalize` and `baseline`
of `preprocessing.scaling`. A constant column comes back to its constant. The other
scalers lose information: `log_transform` clips, and `row_l2_normalize` drops the norm of
each row. `block_rms` has no inverse in the interface.

## Number of columns before a fit

`n4m_params_output_columns` (ABI 2.32) gives the number of columns of X after a step
with these parameters, for a given number of input columns. It reads no data. The
answer has a form:

| Form | Meaning | Examples |
|---|---|---|
| exact | The step gives this number | SNV, a crop, the scores of a PLS, an augmenter |
| at most | The data decide, up to this number | A selection by threshold, `flexible_pca`, one-hot bins |
| unknown | Only the data or the wavelengths tell, or the step has no transform | A model without scores |

The function returns an error, with its text, for a number of columns on which a fit
would stop for the same reason: "n_components upper bound is 20; got 50". A fit can
still refuse the data after an answer without error.

| Language | Call |
|---|---|
| Python | `PLSRegression(n_components=5).output_columns(200)` gives `("exact", 5)` |
| R | `n4m_output_columns(n4m_pls_regression(n_components = 5), 200)` |
| JavaScript | `new PLSRegression({ n_components: 5 }).outputColumns(200)` |
| MATLAB, Octave | `n4m.output_columns('models.pls.pls_regression', 200, struct('n_components', 5))` |
| Rust | `params.output_columns(&ctx, 200)` |

## Target-domain alignment

Each method in the JSON manifest declares `target_domain_alignment`. An empty
array means that the method takes no target-domain input. Otherwise read the
unconditional rule or the rule whose `parameter` has a value in `values`.
For example, `utilities.transfer_metrics` requires paired rows when `paired`
is true. Python calls the target-domain input `X_target`.

| Alignment | Meaning |
| --- | --- |
| `paired_rows` | Row i of `X_target` measures the same sample as row i of X. |
| `independent_rows` | The rows can differ. The two matrices share columns. |
| `reference_rows` | Fit on `X_target` and evaluate the queries in X. |
| `single_row` | Supply one reference spectrum of shape 1 × p. |
| `presence_mask` | Supply a 0/1 matrix with the shape of X. |

Consult `required_when` to decide whether to supply an optional input for a
specific parameter choice. Alignment describes how the rows relate when that
input is present. `axis_unit_required` is `"nm"` for augmenters requiring
wavelengths in nanometres and `null` otherwise. Supply finite, strictly
increasing wavelengths in the declared unit. `InstrumentBroaden` also accepts
a strictly decreasing axis. The library does no unit conversion.

[Estimator C header](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h) ·
[Method index](../methods/index.md) · [Fitted-model wire serialization](../architecture/serialization.md)

## Spectral options in Methods 1.9

The generated roles expose these options. Positional augmentation calls
continue to use channel indices for drift. Select the fit population before
augmentation. Never share a batch draw across a train and validation boundary.

| Operation | Convention |
| --- | --- |
| Band perturbation, spike, path length, heteroscedastic, additive Gaussian and multiplicative noise | With `variation_scope=batch` draw once and reuse the perturbation on each row. Signal-dependent scales still use each row's intensity or standard deviation. The default is `sample`. |
| Gaussian noise | `smoothing_kernel_width` is the standard deviation of a Gaussian in channels. Convolve a unit normal field with reflection at the edges and truncate at four standard deviations. This reduces variance. Zero leaves the field independent. |
| Multiplicative noise | `per_wavelength=true` draws a vector of gains. With batch scope, the same vector multiplies every spectrum. |
| Linear drift, polynomial drift and batch effect | Supply a finite increasing `axis`. Linear slopes use distance from the mean in axis units. Polynomial powers use the interval scaled to [−1, 1]. Batch effects use the centered coordinate divided by the span with the existing 1e-10 guard. |
| K-means, Kennard–Stone and SPXY splitters | `pca_components` selects centered full-SVD scores of the partition design. Zero skips projection. `metric` selects Euclidean, Manhattan or cosine distance (distance one for a zero vector). K-means uses this metric only to choose representatives. Group SPXY accepts a positive `test_size` to hold out a single fraction of whole groups after aggregation. |
| KBins, stratified and grouped stratified splits | `strategy=kmeans` starts Lloyd iteration at uniform midpoints, then uses adjacent center midpoints. Out-of-range values use the extreme bins. Empty clusters on nonconstant data are refused. |
| Transfer metrics | `compute_trust=false` skips the neighbourhood calculation and omits the result key. It leaves `paired` and every other output unchanged. |
| Detrend, EMSC | `bp` gives strictly increasing interior channel indices, with at least order + 1 channels per segment. EMSC degree zero regresses each row on the training reference and an intercept. |
| SNIP | `decreasing` reverses the half-window sequence. Positive `smooth_half_window` replaces retained values with a reflected moving average. On extrapolated linear triples the mean equals the central value mathematically. With smoothing enabled, differences within 64 binary64 machine epsilons times the largest absolute value of the triple take the smooth branch. A strict floating-point comparison in pybaselines can choose clipping at these ties. |
| Absorbance | `clip_negative=false` requires strictly positive fractions and computes `−log10(fraction)` without flooring. |

Shared draws and correlation width control how perturbations vary across spectra. The splitter extensions use
[principal component analysis](https://doi.org/10.1098/rsta.2015.0202) and
[Lloyd quantization](https://doi.org/10.1109/TIT.1982.1056489).
See the [pybaselines SNIP definition](https://pybaselines.readthedocs.io/en/latest/generated/api/pybaselines.Baseline.snip.html)
for the window conventions.

### Optional PLS profiles

- In `models.pls.pls_regression`, select `solver=kernel_algorithm` and
  `kernel_variant=ikpls1` or `ikpls2` for the two improved algorithms of
  Dayal and MacGregor (1997). Both deflate the predictor-response cross
  product. Algorithm 1 forms scores explicitly. Algorithm 2 uses the
  predictor Gram matrix and needs quadratic space in the feature count.
  See the [IKPLS reference](https://ikpls.readthedocs.io/en/latest/source/numpy.html).
- `models.pls.kernel(scale_y=true)` divides centered responses by sample
  standard deviations and restores output units in the dual coefficients.
  A constant response has divisor one.
- `models.local.lw_pls(mode=weighted)` accepts `lambda_in_similarity`.
  Positive values divide standardized distances in the exponential.
  Zero derives the divisor from the neighbour count as before.
- `models.regularized.robust_pls` defaults to PRM. With `weighting=huber`
  or `tukey`, each iteration fits weighted PLS and computes row residual
  norms. Let `m` be their median, averaging the middle two norms for
  even sample counts. If `m ≤ 1e-12 × sqrt(sum(Y²)/n)`, use `m = 1`.
  Divide each norm by `1.4826 m huber_k` to obtain `u`. The Huber
  weight is one for `u ≤ 1` and `1/u` otherwise. The Tukey weight is
  `max(0, 1 − u²)²`. Setting `huber_k=0` selects 1.345 for Huber,
  4.685 for Tukey and 4 for PRM. Positive `tol` stops the iteration
  when the maximum absolute weight change is at most that value.
  See [Holland and Welsch (1977)](https://doi.org/10.1080/03610927708827533).

### Coordinate and projection controls

For `models.pls.opls`, set `n_components` to the sum of the orthogonal
and predictive ranks and `pls_components` to the predictive rank. The
first score columns are predictive. In the multiresponse case the
orthogonal filter uses the leading singular direction, so a filtered
direction need not be orthogonal to every response. No class membership
probabilities are implied by regression on an indicator matrix.

For `preprocessing.feature_selection.flexible_pca`, `whiten=true`
multiplies retained right singular vectors by √(n−1) / σ on training
rows and refuses singular directions at machine precision. The saved
linear map includes this factor. `svd_solver=full` forces the compact SVD.

For resampling, `zero` uses the left observation and `quadratic` uses
interior midpoint knots. Use `linear` for first-order splines. Degree k
wavelength perturbations use p+k+1 knots and retain the cubic default.
See [de Boor](https://doi.org/10.1007/978-1-4612-6333-3).

### Sample and variable selection diagnostics

Set `diagnostics=true` to request additional fit results.

- `filters.x_outlier` reports `scores` in the units of `threshold`.
  Robust Mahalanobis with automatic cutoff uses squared distance, while
  `distances` remains in distance units. The fitted support is unchanged.
  The `scores` query takes X and returns an n by 1 `scores` matrix and scalar
  `threshold`, including after import and with diagnostics disabled. Use
  `n4m_estimator_apply_mask` for the keep decisions. The SFL1 block holds
  the input width and XOF1 state. Only LOF retains training rows. The
  separate C handle API writes XOF1 with a trailing FNV-1a-64 checksum.
- `filters.y_outlier` reports `lower_bound`, `upper_bound`, `center` and
  `scale`. Z scores use the mean and population SD. The other rules use
  the median and either IQR, percentile span or 1.4826 times MAD. A
  constant target has zero spread even if bounds include a small margin.
- `filters.spectral_quality` reports a row by condition matrix `checks`.
  A one means the row passes the test named by `conditions`, including
  disabled limits. Results describe the input presented to the kernel.
- The signal detector uses its own `include_reason=true` for the
  one-element `reason` string vector.

For single-chain CARS use `fit_samples_ratio` for calibration rows.
Explicit positive start and end fractions give an exponential decay
including both endpoints over the run grid. They are fractions before
adaptive sampling. Monte Carlo UVE accepts `threshold_percentile` in
[0,100] on absolute noise stability, with linear interpolation at
(p/100)(n−1). For a fixed cutoff use `stability_threshold` alone.

### Indicator discriminant heads

`models.classification.pls_da` and `models.classification.opls_da` learn
one indicator column per sorted label. The class attaining the largest
response wins, with ties going to the first label. Use the decision
function for the raw scores. Neither model declares calibrated probabilities.
Both standardize X and the indicators by default. OPLS-DA uses the same
total and predictive rank convention as OPLS. Each fitted state embeds
an N4MM calibration and the sorted labels. Binary scores have a live
reference against ropls 1.34.0 for one predictive component and zero
or one orthogonal component.

### AOM-PLS-DA

`aom_pop.aom_pls_da` takes labels and optional `fold_ids`. Without
them it makes `cv` stratified folds, without shuffling and without a
seed. The decision function gives one column of log odds per sorted
label, with the first label as reference, and the probabilities are
their softmax. The state embeds one N4MM model from X to the log odds.

The fit result holds the operators (`operator_names`, `operator_kinds`,
`operator_param_offsets`, `operator_params`), the operator of every
component (`selected_operator_indices`), `selected_n_components` and
`best_score`. The fold errors are `rmse_curves` (operators in rows,
component counts in columns) with `selection=global`, and
`component_scores` (components in rows, operators in columns) with
`selection=per_component`.

### AOM-Ridge classifier

`aom_pop.aom_ridge_classifier` has the inputs, default folds, outputs
and state of AOM-PLS-DA. It also refuses a class with rows in one fold
only.

The fit result holds the operators, the penalty (`selected_alpha`, and
`selected_candidate_id` in the grid), the ridge (`input_coefficients`,
`intercept`) and its held-out outputs (`oof_predictions`), which train
the head. `mean_fold_rmse` is the criterion of the choice. The last
column of `candidate_scores` and `selected_cv_rmse` are the error over
all held-out rows, as in `aom_pop.ridge_superblock`.

### Synthetic spectra

`utilities.concentration_sampler` is a procedure whose rows of X are not samples: row k
holds the parameters of the law of component k. The result entry `concentrations` has
`n_samples` rows. `utilities.target_sampler` takes this matrix as X. It returns `y` and
`y_noise_free`, or `labels`, `thresholds` and `score` with `law=classes`.

`preprocessing.signal_conversion.component_mixture` is a transformer from
concentrations to spectra, so its output has other columns than its input. The
fit result holds the new `axis` and the `component_spectra`.
`preprocessing.signal_conversion.to_atr` needs the `axis` in nm.
`augmentation.noise.detector_noise` is an augmenter without inputs of its own.

### Difference between two models

`diagnostics.paired_bootstrap` takes one column of X for each model. With `metric="mean_score"` the columns are
scores, and `y` is refused. With the other metrics they are predictions, and `y` holds the reference values.
`groups` names the samples that are drawn together. The result has `scores` (1 × 2), `difference` (first model minus
second), `interval` (1 × 2), `standard_error`, `n_units`, `n_valid_resamples` and `resampled_differences`.

### Choice for a second instrument

`utilities.transfer_choice` takes the spectra of the first instrument as X and those of the second one as
`target_domain`. The chains come from the best to the worst: `scores` (one per chain), `measures` (nine columns, named by
`measure_names`), `chain_steps` and `chain_offsets`. Chain `i` holds the numbers `chain_steps[chain_offsets[i]]` to
`chain_steps[chain_offsets[i+1]-1]` of the entry `candidates`, whose strings are JSON objects with `method_id` and
`params`. The chain without a step is always in the ranking. `raw_measures` are the measures without a step. A candidate
that fails alone is in `left_out`, with its text in `left_out_reasons`.

Only `centroid_distance`, `covariance_similarity`, `spread_distance` and `evr_source` make the score. For candidates of
your own, use `n4m_transfer_choice_*` in `n4m/domain_adaptation.h`.

### Dynamic-inner PLS

`models.pls.dynamic_pls` is a procedure. Pass training X and y and
a separate ordered `target_domain` (Python `X_target`). Keep one
chronological series per block. For s lags the result pairs each
prediction with a zero-based `row_indices` entry s through n−1 of the
query block. The coefficient rows are ordered by lag, current first,
then by predictor. Prepend known history explicitly if appropriate.
Never fill missing history with a later prediction.

The inner design uses predictor scores alone. A comparison with a model
that includes lagged responses is restricted to the common case of a zero
fitted autoregressive coefficient. The direct SVD
control covers one response and multiple lags. This method has separate
semantics from domain-invariant `models.transfer.di_pls`.

### PLS with the dynamics of its scores

`models.specialized.koopman_pls` takes optional `groups`, the series of
every row, and optional `external_parameter`, its time in steps. Rows
can come in any order. Two rows of a series that are one step apart
make a pair. Without `external_parameter` the rows of a series follow
each other in their order.

The fit result holds `dynamics` (components × components, acting on a
column of scores), `score_coefficients`, `intercept` and `n_pairs`.
`dynamics` is absent without more pairs than components. `predict`
gives the response `horizon` steps after each row, and `transform` the
scores at the time of the row.

### Exponential forgetting

`models.specialized.exponential_pls` updates centered second moments
in chronological order. With `forgetting_factor=f` in (0,1], a row
of age k has weight f^k. The neutral default is one. Scaling uses the
weighted population variance. The final IKPLS2 rotation and prediction
map survive N4ME export. Each new fit starts with empty moments.
Incremental continuation across fit calls is unavailable.

The sliding-window method `models.specialized.recursive` retains its
existing contract. See [Dayal and MacGregor](https://doi.org/10.1016/S0959-1524(97)80001-7)
for exponential weighting.

### Kernel orthogonal projections

`models.pls.kopls` takes `n_components` predictive and `n_orthogonal`
orthogonal components. Use a linear, Gaussian RBF or polynomial kernel.
The predictive rank must not exceed the resolved rank of the target
cross-product in the kernel space. No silent rank truncation is performed.
The model retains training predictors. Export therefore requires the
existing explicit training-row permission.

[Kernel OPLS](https://doi.org/10.1002/cem.1071) deflates a kernel in
sample space. The native implementation carries the dual coefficients
of each deflated score. Its prediction needs one centered training
kernel row per query. The live comparison uses ml-pls 4.4.1 with the
same train-centered kernel matrices, including held-out rows.

### Wavelet boundaries

The shared analysis and reconstruction filters include `db2`, the
four-tap orthonormal filter of [Daubechies (1988)](https://doi.org/10.1002/cpa.3160410705).
In `reflect` mode the samples beyond each edge mirror the interior,
with period 2(n−1). At least two samples are needed. In `symmetric`
mode the edge itself is repeated. The selected family and boundary
apply at every level of the multiresolution transforms.

### Training references, external designs and encodings

For MSC simulation, run `GroupMeans` with one group covering the training
rows and pass its single `means` row as `ScatterSimMSC(reference=r)` for the
whole fold. The simulation adds an intercept and the gain change times r.
Omitting r applies the gain to each individual spectrum.

EPO with `differences="design"` accepts the external matrix in the fit
argument y. Do not supply prediction targets there. With centering enabled,
write D and X for the centered training matrices. The row space of
D⁺X gives the interference directions. Following the projection in
[Roger et al.](https://doi.org/10.1016/S0169-7439(03)00051-0), remove
the resolved directions and restore the training mean. Rank uses the
compact SVD resolution bound at both stages. A zero-rank design or
interference span is refused. No external measurement is needed for
projection of new spectra.

`IntegerKBinsDiscretizer(encode="onehot", return_centers=True)` emits
dense indicators in input column order. To decode ordinal c in feature j,
check that c is an integer from zero through
`bin_offsets[j+1] - bin_offsets[j] - 1` and look up the row
`bin_centers[bin_offsets[j] + c]` in the fitted result. The table survives
N4ME import. A constant column has one representative. A single target
column with uniform bins learns its range solely on training data.
No artificial endpoints are assigned to unbounded, user-defined bins.

`RaggedSummary` keeps the supplied statistic order inside each channel.
The three switches for length, duration and presence control trailing
features. The separate presence vector is always available. Bounds are
inclusive and apply to every observation of each present sequence.

### Projection choices

`FlexibleSVD(algorithm="randomized")` uses subspace iteration with a seeded
uniform sketch, up to eight extra columns and explicit `n_iter`.
See [Halko, Martinsson and Tropp](https://doi.org/10.1137/090771806).
Compare the resolved subspace for different random number generators.

`WaveletPCA` and `WaveletSVD` accept `per_level=True` to fit the requested
rank separately in the last approximation and each detail band, from coarse
to fine. The rank is clipped to the smaller band dimension and training row
count, with one fewer row for centered PCA. PCA whitening divides scores by
the training sample standard deviation and refuses unresolved directions.
`WaveletFeatures(n_coeffs_per_level=k)` appends k signed coefficients to
each band's four statistics in descending absolute value, positive first
on ties and zero padded for short bands.

### Selection, sparsity and linear operators

For stepwise interval selection, `scoring="r2"` averages validation R² over
targets and folds. Each validation fold needs at least two observations.
Supply explicit training-only fold identifiers. `combination_method="best"`
rescans the chosen intervals individually. Refit the downstream estimator
using only the retained columns. The default objective remains RMSE.

With `solver="nipals"`, a positive `sparse_alpha` soft-thresholds the
two cross-product weight updates before normalization. The penalty acts
in the fitted scaling convention. See [Witten, Tibshirani and Hastie](https://doi.org/10.1093/biostatistics/kxp008).
Multiblock PLS standardizes within the training partition when requested,
before block weighting. Its iteration controls apply to NIPALS.

`AOMPreprocessing(gating_mode="compose")` forms a right multiplier from a
square row-major `input_matrix` (identity by default), a zero-filled column
shift and the ordered linear operators. A positive shift moves values to the
right. Inspect the fitted `operator_matrix` before applying it to rows of
the same width. Arbitrary host callables cannot be encoded as operators.

Ridge and multiple-kernel ridge accept `selection_rule="one_se"`, selecting
the largest alpha within one standard error of the minimum mean fold RMSE.
Manual kernel weights must be nonnegative. Trace scaling gives a unit mean
diagonal on calibration rows. Requested `kernel_i` outputs contain training
kernels. The score-space PLS head can scale ridge penalties relative to the
median training score sum of squares. Each fold computes its own scale.

### Adaptive linear chains

`AOMChainRidgePLS` keeps the exhaustive grid by default. For one centered
response, `policy="single"` screens once per training partition and fits
ridge on the leading chain's PLS scores. The `hard` and `soft` policies
screen a shortlist and combine kernel responses at each component. Their
fitted `mixture_path` columns follow `screened_chain_ids`. All three return
input-space coefficients, an intercept and pooled validation predictions.
The selected candidate's validation predictions are internal selection
evidence. Use an outer test partition for an independent evaluation.

For `AOMRidgeMKLSuperblock(weight_strategy="sparse_nnls")`, each active
operator contributes one kernel. The fit normalizes nonnegative masses
before tuning the shared penalty. Use explicit fold identities for a seeded partition. The SVD is deterministic.

### Local ridge

`LocalRidge(k=50, alpha=1, local_weight_beta=1).run(X, y, X_target=z)`
takes one candidate and an independent query block. It returns predictions
and the effective neighbor count. Supply the same training-fitted feature
map to both operands. The neighbors are the calibration rows nearest to the
query in the distance of the linear kernel. Calibration rows keep their
original order for exact ties. A neighborhood
that spans the training set gives global ridge. For each inner training
partition fit all branch transforms and evaluate the grid of neighborhood
sizes, penalties and blend coefficients on that fold's validation rows.

## Labelled inputs and queries in ABI 2.33

Use the manifest fields `x_required` (defaults to true), `named_inputs`
and `queries` to discover a method's contract. STRING setters copy a
NUL-terminated UTF-8 value. The getter returns a borrowed pointer valid
until the parameters change or are destroyed. Defaults belong to the registry.

Zero-initialize each record and set its `struct_size`. The optional tail of
`n4m_fit_inputs_v1_t` holds `named` and `n_named`. A shorter record supplies
no named inputs. Keep each `n4m_named_input_v1_t`, its name, matrix view,
storage and label pointers alive through the call. Strides count elements.

| Kind | Matrix | Labels |
|---|---|---|
| Factor | One I64 column of zero-based codes | Row IDs are the ordered dictionary |
| Covariate | F64 values | None |
| Table | F64 lookup rows | Unique row IDs and optional column names |
| Kernel | Square F64 matrix | Unique row IDs and optional column IDs, defaulting to row order |

Use a one-row factor with code zero and one dictionary entry for
`.classify` or `.formula`. Supply subsets of levels as columns with the
original field names. Prefix an inverse kernel name with `.inverse.`.
The `.data.` prefix identifies columns of an implicit data frame, whose
unused fields may be ignored. Explicit unused inputs cause an error.

Call `n4m_estimator_query(ctx, est, operation, &inputs, &result)` on a
fitted estimator. Release a successful result with `n4m_method_result_destroy`.
The mixed model takes no X. Its fit obtains y from Y or the left side of
the fixed formula. See [Write a mixed model](../methods/write_mixed_model.md).
For live exact GBLUP and RKHS, pass candidate X and request `predict`.
The columns are `mean`, `pev`, `genetic_pev` and `reliability`.
The portable GEN1 point model omits the fit factors required for these errors.
