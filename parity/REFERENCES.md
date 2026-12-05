# Parity references — donors, dependencies, and how to avoid matrix holes

External references are independent implementations with named library and runtime
versions. Methods and its SDKs and bindings form one implementation family.
Original operators use independently calculated expectations on controlled cases.
The [qualification protocol](SCIENTIFIC_QUALIFICATION.md) describes the comparisons,
fixtures and release checks. It lists missing work alongside measured results.

## Row L2 normalization (project 1.3.16)

`preprocessing.scaling.row_l2_normalize` preserves the per-row Euclidean operation
from the Web donor `web-app/src/engine/algo/preprocessing.ts` (`normalize`, L2
branch). Its native analytic cases and real-WASM role cases cover `[3,4]`, zero
rows, batch/subset independence and scaled finite extremes; NaN and infinity are
explicitly refused. This is distinct from the column-wise `Normalize` method.
The named witnesses are `cpp/tests/test_estimator.cpp::test_row_l2_normalize` and
`bindings/js/test/run_row_l2_normalize.mjs`. These targeted checks do not claim
shared-fixture coverage or bitwise equivalence for the donor's naive extreme-value
arithmetic. No existing numerical fixture, registry lockfile or frozen historical
bibliography is rewritten for this repair.

## Multibranch neural regressor and block RMS scaling (project 1.3.17)

`models.neural.multibranch_regressor` is an **original native Methods
composite** (dense / conv1d / conv2d branches, concatenated learned embeddings,
common head, joint MSE backpropagation with Adam and decoupled weight decay,
PCG64-seeded initialization and minibatch order). It is not copied from a
nirs4all SDK implementation, PyTorch, Keras or any other framework, so it has
**no external donor and no external-parity claim**; it is not a paper-only
method either, because its owning implementation is executable and qualified.
Like the direct native Ridge head, it is listed explicitly in
`NIRS4ALL_DONOR_METHODS` (`catalog/scripts/validate.py`) as a nirs4all-origin
method. Owning source: `cpp/src/core/neural/multibranch_network.{hpp,cpp}` and
the estimator adapter `cpp/src/core/estimator/neural_adapters.cpp`.

Its evidence is analytic and cross-native, not reference parity:

- `cpp/tests/test_multibranch_regressor.cpp`: central finite differences against
  the backpropagated gradient for every parameter tensor of a three-branch
  (conv1d `[16]`, dense `[3]`, conv2d `[5,5,2]`) network; supervised training
  lowers the loss and changes every convolution/embedding tensor, `epochs = 0`
  keeps the seeded initialization; N4ME export/import predicts and transforms
  bit-identically without refitting and re-exports the same bytes; column-major
  and padded row-stride inputs equal row-major results; identical seeds refit
  identically; non-finite data and undeclared conv2d shapes are refused.
- `cpp/tests/test_multibranch_gradients.cpp`: an independent integrator probe of
  the same kernel (finite differences with and without a hidden head layer,
  noncontiguous minibatch rows, joint learning of both convolution branches).
- `bindings/js/test/run_multimodal_teaching.mjs`: the real WASM build reproduces
  the native public-ABI prediction checksum of the same deterministic fixture
  within `1e-9` relative, replays the N4ME state exactly and transports a
  high-bit u64 seed.

`preprocessing.scaling.block_rms` stays in the blanket nirs4all preprocessing
category. Its analytic witness is the training-fitted scalar
`s = sqrt(sum(X_train^2) / n_train)` without centering: for training rows
`[[3, 4], [0, 0]]`, `s = sqrt(12.5)`; unseen rows are divided by that fitted
scalar without changing the state, and an all-zero training block keeps scale
one (`bindings/python/tests/test_estimator_roles.py::test_block_rms_uses_training_scalar_and_replays`
and the BlockRMS section of `bindings/js/test/run_multimodal_teaching.mjs`).

No registry entry, truth-source lockfile, numerical fixture or frozen
historical bibliography is added or rewritten for these methods.

## Spectral conversions (project 1.5.2)

`parity/spectral_conversions/generate.py` runs every signal and axis conversion
used to prepare spectra for other software against an independent external
reference and freezes the reference outputs in
`parity/fixtures/spectral_conversions_external_v1.json`, replayed without the
references by `bindings/python/tests/test_spectral_conversions.py`.

| Method | External reference | Agreement |
|---|---|---|
| `to_absorbance` (fraction, percent) | photobiology `T2A` (R) | 3e-15 relative |
| `from_absorbance` (fraction, percent) | photobiology `A2T` (R) | 2e-15 relative |
| `kubelka_munk` (fraction, percent) | mdatools `prep.ref2km` (R) | 7e-15 absolute (see the SSE2 note) |
| `from_kubelka_munk` | `stats::uniroot` over `prep.ref2km` (R) | 4e-16 relative |
| `percent_to_fraction`, `fraction_to_percent` | astropy.units | 2e-16 relative |
| `reflectance_from_references` | prospectr `readASD`, asdreader `get_spectra` on three MIT-licensed ASD files | identical |
| `splice_correction` | specdal `jump_correct` (additive); spectrolab `match_sensors` (multiplicative, tapered) | identical; 4e-16 relative |
| `resampler` (linear, nearest, cubic) | scipy `interp1d`, `CubicSpline` not-a-knot | identical; 3e-15 relative |
| `axis_unit_conversion` (six unit pairs, values and spectral densities) | astropy `spectral()`, `spectral_density()` | 3e-16 axis, 7e-16 density |

`KubelkaMunk`'s SSE2 path (x86-64) evaluates the equivalent `0.5/R - 1 + 0.5R`:
its relative error near R = 1 reaches a few 1e-12 while the absolute error stays
below 1e-14; other targets evaluate `(1 - R)^2 / (2R)`.

`parity/spectral_conversions/vendor_check.py` compares
`reflectance_from_references` with the reflectance or transmittance written by
vendor software in the public sample files of nirs4all-formats (not copied
here): identical to AvaSoft 6/7 binary files (.TRM) and OceanView, within the
two-decimal rounding of SVC and of the AvaSoft 6/7 long text export. The
AvaSoft 8 text export (`avasoft8.txt`) differs by up to 0.6 % relative where
the reference has signal, beyond its printed precision: AvaSoft 8 applies
processing the file does not describe. Spectral Evolution DARWin applies its own detector
splice/overlap processing, which `splice_correction` approaches (median within
2.3e-4 reflectance) but does not reproduce. References needed to regenerate:
R photobiology 0.14.3, mdatools 0.15.0, prospectr 0.2.8, asdreader 0.1.3,
spectrolab 0.0.19; Python astropy, scipy, pandas, specdal 0.2.1.

## Live spectral preprocessing

The `live_spectral_v1/<method-id>` profiles execute independent libraries on
synthetic spectra generated with seed `20261203`. Three datasets have shapes
`8 × 48`, `11 × 63`, and `15 × 96`, with Gaussian, Laplace, and uniform noise
and scales of `1`, `0.02`, and `17`, respectively. Fitted projections and
orthogonalization evaluate four perturbed rows after fitting on the original
training matrix. The EPO profile supplies distinct training and evaluation
values for the external parameter.

| Operation | Live external implementation and measured scope |
|---|---|
| Baseline removal | pybaselines 1.2.1 for AsLS, airPLS, arPLS, IAsLS, BEADS, ModPoly, IModPoly and SNIP. SciPy 1.18.1 morphology and clipped-window smoothing for Rolling Ball. SciPy linear detrend and GNU Octave 10.3.0 quadratic detrend. |
| Wavelet transforms | PyWavelets 1.10.0 for Haar, db4 and sym4 with periodization, symmetric and zero boundary modes in the tested combinations. Denoising uses median noise and soft thresholding. Features use energy entropy. PCA and SVD compare held-out scores after orienting each component consistently. |
| Fitted projections and orthogonalization | scikit-learn 1.9.1 PCA and TruncatedSVD for component counts. PCA or SciPy SVD for variance thresholds. LinearRegression for EPO with the external parameter available at transform time. PLSRegression and LinearRegression for scaled OSC with one or two components. |
| Axis conversion and interpolation | Astropy 8.0.3 for all six directed nm, µm and cm⁻¹ axis conversions, including spectral-density Jacobians. SciPy linear, nearest and not-a-knot cubic interpolation on irregular, in-bounds grids. |
| Signal conversion | Astropy units and dex for percentage and absorbance conversions. R 4.3.3 with mdatools 0.15.0 for Kubelka–Munk and its bracketed inverse. MinMaxScaler for reflectance against synthetic white/dark references with positive spans. SpecDAL 0.2.1 for additive splice correction with each of the three segments used as the reference. |

The live reflectance profile covers the calibration transform. ASD decoder
comparisons and multiplicative tapered splice correction remain in the
frozen conversion profile above. The live comparison exercises the Methods
Python route. Binding conformance uses separate receipts.

The BEADS comparison on the `15 × 96` high-scale dataset diverged by
`7.03e-4` in maximum absolute error with `atol=1e-6` and `rtol=1e-7`. The
matched settings were `lam_0=0.15`, `lam_1=lam_2=0.5`, `max_iter=50`,
`tol=0.001`, cutoff `0.005`, parabola fitting, and the second cost function.
On the row with the largest deviation, the estimated condition numbers of
the reference's iterative systems ranged from `1.43e12` to `4.52e13`. The
sparse and banded pybaselines implementations differed by `6.74e-4` on
that row even though both stopped after eight iterations. The high-scale
profile remains a failed comparison.

Follow the [live qualification commands](SCIENTIFIC_QUALIFICATION.md#live-spectral-preprocessing)
to reproduce the measured outputs and comparison statuses.

## Explainability (ABI 2.23)

`diagnostics.explain.{model_agnostic,linear_shap,tree_shap}` take the nirs4all
SDK SHAP analyzer, i.e. the Python `shap` package, as donor. Exact Shapley
values, permutation/kernel convergence and path-dependent TreeSHAP (including a
feature repeated along one path) are checked against brute-force oracles in
`cpp/tests/test_explain.cpp`; `bindings/python/tests/test_explain.py` pins
parity with `shap` (`LinearExplainer`, `TreeExplainer(tree_path_dependent)` on
scikit-learn trees/forests/boosting, `PermutationExplainer`, `ExactExplainer`).
Sampled explainers (permutation, kernel, LIME) are statistical: parity is a
tolerance on the estimate, not bitwise agreement.

ABI 2.24 additions are pinned in `cpp/tests/test_importance.cpp` against direct
formulas: the local gradient explainer equals linear SHAP (mean reference) on
affine models and `2x` on a quadratic; VIP, the target-projection selectivity
ratio (Rajalahti et al. 2009) and standardized coefficients are recomputed from
the exported latent structure; raw-input pipeline coefficients reproduce the
pipeline predictions (1e-10 relative); profile Spearman matrices equal
`scipy.stats.spearmanr` 1.15.3 on tied data.

## Setup (one command)

```bash
N4M_R_ENV=/home/delete/miniconda3/envs/pls4all_r scripts/setup_parity_references.sh
```

Installs all reference dependencies into the parity venv + R env and finishes by
running the doctor with `--strict`. Idempotent.

## Doctor (verify before any sweep / in CI)

```bash
N4M_R_ENV=/home/delete/miniconda3/envs/pls4all_r \
  parity/python_generator/.venv/bin/python parity/scripts/check_references.py --strict
```

Prints, per dependency layer, what is installed; exits non-zero (with `--strict`)
if any **required** reference dependency is missing. `--json` for machine output.

## Dependency layers

| Layer | Where | What |
|---|---|---|
| **Python references** | parity venv (`parity/python_generator/.venv`) | `scikit-learn`, `numpy`, `scipy`, `auswahl` (RandomFrog/IRF/VIP_SPA/VISSA), `pyswarms` (BinaryPSO), `tensorly` (N-PLS), `ikpls`, `diPLSlib==2.5.0` (di_pls — pinned; the registry shims target this API) |
| **R references** | `$N4M_R_ENV` (R 4.3.x) | `plsVarSel`, `enpls`, `multiblock`, `plsRglm`, `plsRcox`, `chemometrics`, `JICO`, `ropls`, `mixOmics`, `sgPLS`, `mdatools`, `mboost`, `softImpute`, `survival`, `survAUC`, `rms`, `permute`, `prospectr`, `pls`, `spls`, `OmicsPLS`, `kernlab`, `corpcor`, `genalg`, `baseline`, `EMSC`, `wavelets`, `plsdepot`, `mvdalab`, `HDANOVA`, `multiway` |
| **Octave / libPLS** | Octave (from `$N4M_R_ENV` or system) + vendored `bindings/octave/libPLS_1.95` (called via a **one-shot `octave-cli --eval`**, not a persistent oct2py session) | `ecr` (Elastic Component Regression), `cars` (CARS selector) |

### Notes / footguns

- **`OCTAVE_HOME` is required for a conda/relocatable Octave.** Without it, `octave-cli`
  cannot find its standard m-file library and `version`/`pkg` are undefined, which makes
  the bridge fail. `_resolve_octave()` (registry) and the doctor derive `OCTAVE_HOME` as the
  prefix above `bin/octave-cli` automatically; override with `OCTAVE_EXECUTABLE` / `OCTAVE_HOME`.
  The libPLS bridge uses a **one-shot `octave-cli --eval`** (`_octave_run_libpls`); a persistent
  `oct2py` session stalls on Octave 10, so `oct2py` is now **optional/unused**.
- Python `mbpls` is installed in its locked scikit-learn environment. Its
  regression-superweight profile is measured separately from equal block scores.
- The registry runs Rscript for the pinned R references. The per-method
  catalog declares the published profile and sources that qualify it.
- Frozen SDK-origin fixtures document regression behavior during the port.
  They do not establish independent reference parity.

## Selected reference profiles

| Profile | Independent sources |
|---|---|
| PLS and PCR | scikit-learn, with separately measured R `pls`, mixOmics and ikpls profiles |
| Multi-block regression | Versioned MB-PLS, SO-PLS and O2PLS references and explicit block weighting |
| Variable selection | R `pls` and `plsVarSel`, AUSWAHL, and selected libPLS profiles under GNU Octave |
| Original AOM and POP | Controlled analytic and held-out checks with no independent implementation declared |

The siPLS comparison enumerates the declared contiguous interval combinations
and scores each on identical validation folds with R `pls::simpls.fit`. MIR
uses the reversed R SIMPLS fit and a regularized linear solve. Group-sparse
and fused PLS use independent R SIMPLS coefficients with the declared
post-fit group shrinkage and smoothing rules. The separately configured sgPLS
outputs and the simplified libPLS CARS output are measured diagnostics.

## MB-PLS profiles

| Methods profile | Registry ID | Independent comparison |
| --- | --- | --- |
| Equal block scores | `mb_pls` | n4m C++ is the scientific reference, in the CLI and in the SDK (the C++ SDK run is the canonical operand of the archived scope). An independent NumPy reconstruction checks the score and deflation equations. Python `mbpls` NIPALS, R `multiblock` SIMPLS without block scaling, `ade4` uniform inertia, and `MBAnalysis` covariance superposition without scaling are external variants of a distinct algorithm. They run on the archived SDK scenarios and are recorded with their measured differences. |
| Standardized SIMPLS | `mb_pls_standardized_simpls` | R `multiblock::mbpls(scale=TRUE, blockScale="sqrtnvar", method="simpls")` matches the column and block scaling of the native C ABI profile with `scale_x=1` and SIMPLS. `MBAnalysis::MBPLS(scale=TRUE, scale.block=TRUE)` and `ade4::mbpls(scale=TRUE)` give the same predictions. Python `mbpls` matches only when every block has the same width. |

Use the stable generic roles `models.multiblock.mb_pls` for equal block
scores and `models.multiblock.mb_pls_standardized_simpls` for standardized
SIMPLS. Both accept the same declared block sizes and component count. Each
role serializes with its own method ID.

For equal block scores, Methods normalizes the weights of each block
separately, then averages the resulting scores at each component. Unscaled
`multiblock::mbpls` uses SIMPLS. The normal three-block comparison gives
relative RMSE of approximately 0.54 and 0.66 for one and three components
with R as the denominator, both in direct calls and in R SDK pipelines. On
the bounded single-block case the relative RMSE is below `1.2e-11`.
These runs quantify the different weighting protocols. The standardized
SIMPLS profile agrees with the R reference within `5.4e-15` on the same
scalar-response designs.

The R `multiblock` adapter uses the package's fitted coefficients and applies
the training transformations to held-out rows. This preserves calibration
centering when an entire prediction batch has a different mean.

### Independent libraries on the archived SDK scenarios

No library reproduces the equal-block-score algorithm, so the profile keeps
the native C++ reference and no reference change is proposed. The weights of
`multiblock` (unscaled SIMPLS), `MBAnalysis` (covariance superposition) and
Python `mbpls` (NIPALS) are regression-derived super-weights. For a single
response they are equivalent to PLS of the concatenated centered blocks, so
the three libraries give identical predictions and identical differences from
the native reference. `ade4::mbpls` weights blocks by uniform inertia and
gives a fourth distinct result.

Relative held-out RMSE of each library against the native C++ operand on the
six archived equal-profile scopes (block widths 6+6, 4+4+4, 32+32 and
21+21+22; one and two components; target scaled as in the carriers):

| Library | Relative RMSE range |
| --- | --- |
| `multiblock` 0.8.10, `MBAnalysis` 2.1.1, `mbpls` 1.0.4 | 0.0056 to 0.097 |
| `ade4` 1.7.24 | 0.022 to 0.118 |

The standardized profile reproduces on every archived scope for `multiblock`,
`MBAnalysis` and `ade4`. For `mbpls`, which standardizes each column but does
not apply the block weight `1/sqrt(width)`, the comparison passes on the
three scopes with equal block widths and is recorded as informational on the
unequal widths `21+21+22` (relative RMSE 0.0167).

The R libraries run as real nirs4all-r SDK pipelines in the scope's matched
carrier (`run_r_matched_libraries.py`, reusing `run_pipeline_qualification.R`),
with the declared block widths, the carrier's held-out rows and target
scaling, and the exact input digests of the archived run. Python `mbpls` runs
through the Python SDK slot runner (`run_prediction_library_slots.py`).
`mbpls` 1.0.4 passes the removed `force_all_finite` keyword to scikit-learn;
the harness translates it to `ensure_all_finite` and records the translation
in the runtime entry `mbpls_scikit_learn`. A library that is not exact on the
equal profile is staged as `documented_external_difference`: the strict
release matrix accepts it only next to a verified canonical C++ run of the
same scope.

Install the pinned Python dependencies and R 4.3.3 donor packages from the
registry environment. Run the two fit-output registry cells and stage the
same four native builds and six bindings used by the
[nightly parity workflow](../.github/workflows/nightly-parity.yml).

```sh
python -m pip install -r parity/environments/env-py-registry-v1/requirements.lock
Rscript --vanilla parity/environments/registry-r-v1.R
python -m benchmarks.cross_binding.orchestrator \
  --algorithms mb_pls mb_pls_standardized_simpls --registry-cells --threads 1 \
  --libn4m-build dev-release --canonical-pls4all-only --reference-backends registry \
  --live-reference-only --n-runs 1 --out-csv "$receipt_dir/mb-pls-registry.csv"
python -m benchmarks.cross_binding.qualify_mb_pls_r \
  --portable build/dev-release/bench/cpp/n4m_qualify_predict \
  --blas build/blas-on/bench/cpp/n4m_qualify_predict \
  --openmp build/omp-on/bench/cpp/n4m_qualify_predict \
  --blas-openmp build/blas-omp/bench/cpp/n4m_qualify_predict \
  --rust-linked "$rust_linked_predict" --rust-dynamic "$rust_dynamic_predict" \
  --out "$receipt_dir"
```

The held-out receipt preserves input partitions, package versions, clock scope,
predictions, predictive RMSE and differences between implementations. The
locked `MBAnalysis` 2.1.1 release
supports the R 4.3.3 donor environment.

## Matched deterministic selection policies

| Methods selection | Live R computation | Matched policy |
| --- | --- | --- |
| biPLS and BVE | `pls::simpls.fit` | Greedy interval or individual variable removal with pooled validation error on identical contiguous folds. biPLS also considers the full starting set. |
| Shaving | `pls::simpls.fit` | Remove the specified fraction by coefficient magnitude, preserve the declared feature floor, and select the best visited set by pooled validation error. |
| Selectivity ratio | `pls::simpls.fit` | Rank explained energy divided by residual energy using the fitted score/loading reconstruction. |
| WVC top-k and threshold | `pls::oscorespls.fit` | Standardize X, weight squared loading weights by score energy and the fourth power of the response loading, then apply the declared ordering, threshold and feature floor. |

The separately configured `mdatools` and `plsVarSel` procedures remain measured
diagnostic comparisons. Controlled policies and the default registry cells
compare selected feature masks exactly.

The live coefficient-stability, UVE, EMCUVE and randomization profiles use
`pls::simpls.fit` with common calibration folds or supplied response
permutations. UVE uses independently generated SplitMix64 noise and sample
standardization before foldwise fits. EMCUVE uses the same member noise and
vote cutoff. The related `plsVarSel::mcuve_pls` profiles use its own Monte Carlo
calibration, component selection and noise conventions. The Base R sample
permutation profile uses R's RNG and a strict p-value cutoff. These procedures
remain measured diagnostics.

The CARS registry cell selects from a deterministic coefficient-pruning path
with exponential retention and a common contiguous-fold validation plan.
The matched R profile scores this path with `pls::simpls.fit`. LibPLS CARS
samples calibration rows and candidate variables, while `enpls::enpls.fs`
returns a related ensemble importance ranking. Both remain live diagnostics.

The binary PSO and GA registry profiles use independent R SIMPLS validation
loss and shared SplitMix64 draws. PSO updates its global best after each
particle. GA uses coefficient-ranked pools and bounded subset sizes.
The PySwarms and plsVarSel search implementations retain their own update,
initialization and random-number policies and remain measured diagnostics.

The VISSA, Random Frog and Interval Random Frog profiles share SplitMix64
words with the R SIMPLS validation reference. AUSWAHL VISSA permutes fixed
columnwise mask counts, unlike independent Bernoulli draws. AUSWAHL Random
Frog and Interval Random Frog use NumPy RandomState and Gaussian subset size
proposals. Methods Random Frog uses bounded unit steps, and Methods Interval
Random Frog uses its own interval ranking and validation loss. VIP-SPA in
the matched profile uses maximum VIP as its start and QR residual
projections. AUSWAHL VIP-SPA uses its own supervised SPA search. The
AUSWAHL outputs therefore remain measured diagnostics.

SCARS uses the same keyed SplitMix64 row samples in the R SIMPLS control and
accumulates normalized coefficient magnitudes before exponential pruning.
IRIV compares the same balanced variable masks with R SIMPLS and tie-adjusted
Mann–Whitney ranks. The original libPLS Random Frog, IRF and IRIV run as
diagnostics, using their own latent-component and validation policies.
Original libPLS IRIV also performs a final backward-elimination stage.

For SPA, the matched reference combines R SIMPLS coefficients and QR residual
projections on standardized features. REP removes a fixed number of weak
coefficients. IPW repeats its damped coefficient weighting with a prescribed
floor. ST evaluates normalized coefficient cutoffs, and T² uses R covariance
distances and beta quantiles on the SIMPLS weight rows. These profiles use
shared validation folds when selecting among candidates. The original
plsVarSel procedures remain measured diagnostics.

The coefficient and VIP ranking profiles use independent R SIMPLS and kernel
PLS fits, respectively, and include every target column in the stated ranking
criterion. The original plsVarSel VIP output is retained as a live diagnostic.
