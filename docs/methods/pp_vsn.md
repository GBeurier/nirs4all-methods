# `vsn` — n4m.transform.scatter.vsn

_Namespace_: **`n4m.transform.scatter`** · _Fully-qualified_: `n4m.transform.scatter.vsn` · _Catalog id_: `preprocessing.scatter.vsn`

## API surface

**C ABI (ABI 2):** [`n4m_transform_vsn_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L256) · [`n4m_transform_vsn_destroy_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L258) · [`n4m_transform_vsn_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L262) · [`n4m_transform_vsn_get_fitted_params_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L274) · [`n4m_transform_vsn_get_weights_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L271) · [`n4m_transform_vsn_is_fitted_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L267) · [`n4m_transform_vsn_transform_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L264). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VariableSortingNormalization(*, n_parameters=2, n_pairs=0, n_iterations=0, tolerance=0, weight_power=1, correction='auto', consensus_threshold='strict', empty_consensus='refuse', polynomial_correction='weighted_emsc', seed=0, reference=(), preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6791).

```python
from n4m.roles import VariableSortingNormalization

model = VariableSortingNormalization()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_vsn(n_parameters = 2L, n_pairs = 0L, n_iterations = 0L, tolerance = 0.0, weight_power = 1.0, correction = "auto", consensus_threshold = "strict", empty_consensus = "refuse", polynomial_correction = "weighted_emsc", seed = 0L, reference = c(), preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1773).

```r
library(n4m)
spec <- n4m_vsn()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.vsn');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`VariableSortingNormalization.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7481).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VariableSortingNormalization();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.scatter.vsn";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_parameters` | `int` | `2` | Number of coefficients including scatter gain. Two implies a constant baseline, three a linear baseline, four quadratic and five cubic. One is multiplicative only. Zero searches feasible orders. Minimum `0`. Maximum `5`. |
| `n_pairs` | `int` | `0` | Number of calibration spectrum pairs. Zero resolves to rounded 200 log10 of the calibration row count. Minimum `0`. Maximum `2147483647`. |
| `n_iterations` | `int` | `0` | Number of minimal wavelength proposals per pair. Zero resolves to rounded 100 log10 of the feature count. Minimum `0`. Maximum `2147483647`. |
| `tolerance` | `double` | `0.0` | Absolute amplitude residual cutoff. Zero searches nine logarithmic tolerances about the calibration sample SD divided by 100. The winner maximizes the sample SD of the raw weights. Minimum `0.0`. |
| `weight_power` | `double` | `1.0` | Positive exponent for contrast. The default is one. Set two explicitly for MBA-GUI automatic search. Minimum `0.0`. |
| `correction` | `enum` | `"auto"` | Automatic correction resolves to weighted SNV at order two, detrending with standardization at order one, and the polynomial correction above order two. Values are `auto`, `weighted_snv`, `weighted_emsc`, `weighted_detrend_snv`. |
| `consensus_threshold` | `enum` | `"strict"` | Use strict residual comparison by default. MBA-GUI includes equality. Values are `strict`, `inclusive`. |
| `empty_consensus` | `enum` | `"refuse"` | Refuse empty pairs by default. MBA-GUI gives every variable a vote. Values are `refuse`, `all_variables`. |
| `polynomial_correction` | `enum` | `"weighted_emsc"` | Use weighted EMSC by default (Rabatel et al., section 3.4) or weighted detrending followed by standardization for MBA-GUI. Values are `weighted_emsc`, `weighted_detrend_snv`. |
| `seed` | `int` | `0` | SplitMix64 seed for fitting. A recorded draw stream overrides it. Minimum `0`. |
| `reference` | `double_array` | `[]` | Optional EMSC reference with one value per wavelength. The calibration mean is used by default. |
| `preset` | `enum` | `"none"` | `preset="matlab"` sets `consensus_threshold=inclusive`, `empty_consensus=all_variables` and `polynomial_correction=weighted_detrend_snv` (MBA-GUI 17e04f07). For fully automatic search also set `weight_power=2`. Values are `none`, `matlab`, `matlab_prompt`, `nirapi_1_0`, `nirapi_1_0_integer`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `matlab` | Rabatel et al. MBA-GUI VSN MATLAB code (SHA-256 2b9a2dbf). For automatic order and tolerance also pass weight_power=2. | `consensus_threshold=inclusive`, `empty_consensus=all_variables`, `polynomial_correction=weighted_detrend_snv`, `normalization=matrix_reduction` | — |
| `matlab_prompt` | MBA-GUI 2b9a2dbf with recorded answers to both prompts after grid search | `consensus_threshold=inclusive`, `empty_consensus=all_variables`, `polynomial_correction=weighted_detrend_snv`, `normalization=matrix_reduction`, `grid_selection=prompted`, `weight_power=2` | — |
| `nirapi_1_0` | nirapi 1.0.0 VSN, two wavelengths, mean of products and population SD | `normalization=sampled_pair` | `n_pairs=100`, `n_iterations=100`, `tolerance=0.00001` |
| `nirapi_1_0_integer` | nirapi 1.0.0 VSN, two wavelengths, mean of products and population SD with integer storage | `normalization=sampled_pair_integer` | `n_pairs=100`, `n_iterations=100`, `tolerance=0.00001` |

## Explanations

### Bibliographic source

Rabatel, G., Marini, F., Walczak, B. and Roger, J.-M. (2020). *VSN: Variable sorting for
normalization*. Journal of Chemometrics 34(2), e3164. [DOI](https://doi.org/10.1002/cem.3164).

Mishra, P., Roger, J.-M., Rutledge, D. N., Biancolillo, A., Marini, F., Nordon, A. and
Jouan-Rimbaud Bouveresse, D. (2020). *MBA-GUI: A chemometric graphical user interface for
multi-block data visualisation, regression, classification, variable selection and automated
pre-processing*. Chemometrics and Intelligent Laboratory Systems 205, 104139.
[DOI](https://doi.org/10.1016/j.chemolab.2020.104139).

### Mathematical principle

Draw ordered pairs of calibration spectra. For every pair, use ordered minimal wavelength subsets to interpolate candidate scatter models and score each on the complete spectrum. The first model with the largest consensus votes for all of its inlier wavelengths. A wavelength's fitted weight is the fraction of calibration pairs that voted for it. Apply a rowwise weighted correction using the fitted weights and preserve the original wavelength positions.

For a pair $(v,u)$, solve $v_j=a u_j+\sum_{h=0}^{q-2}b_h j^h$ on a subset of $q$ distinct
wavelengths, where $j$ is the one-based wavelength position. At $q=1$ the polynomial is empty.
Count wavelengths with absolute residual strictly below $\varepsilon$ as inliers (Rabatel et al.,
equations 1–3 and section 2.4). The fit and residual use the first spectrum as response, which
follows the direction of equation 3. Let $I_s$ be the winning inliers for pair $s$. Then
$w_j=N_s^{-1}\sum_s\mathbf{1}\{j\in I_s\}$, $h_j=w_j^\gamma$,
$S=\sum_j h_j$ and $\pi_j=h_j/S$.

Weighted SNV uses $c_j=x_j-\sum_k\pi_kx_k$ and
$z_j=c_j/[S\operatorname{sd}_{p-1}(\pi\odot c)]$. The sample SD spans all $p$ channels,
including zero-weight channels. Altering the common weight scale changes the corrected
amplitude. Zero-weight wavelengths remain in the output.

For polynomial weighted EMSC, fit the spectrum to $[r\;B]$ by least squares with row
weights $h$, where $B$ has polynomial columns $1,j,\ldots,j^{q-2}$ and $r$ is a reference
spectrum. Divide $x-B\widehat b$ by the fitted coefficient $\widehat a$ of $r$.
The reference defaults to the calibration mean (section 3.4). With the MATLAB preset,
weighted polynomial detrending instead projects onto $B$ using the pseudoinverse of
$B^\mathsf{T}\operatorname{diag}(\pi)B$ and standardizes the residual using the
weighted SNV scale. At order one it standardizes the original row.

### Appropriate uses

Estimate which wavelengths follow a shared scatter model so that normalization preserves chemically informative variation elsewhere in the spectrum.

Use when additive baselines or multiplicative scatter explain variation across some wavelengths and
local chemical bands can dominate the ordinary SNV center and scale. The agreeing wavelengths can
form a minority. Choose a tolerance in spectral amplitude units that admits measurement noise,
and keep the baseline degree as low as the acquisition permits.

Fit on the calibration partition of each cross-validation fold. Each held-out spectrum uses the
calibration weights and estimates its own correction coefficients.

### Limits and validation

At the elementwise budget 1e-12 + 1e-10 times the absolute reference, the named fixtures
cover multiplicative-only, affine, linear, quadratic, 13-channel cubic and full automatic
fits, and compare the learned weights and entire calibration and held-out spectra.
The 33-channel cubic fixture passes the conditioning budget for polynomial correction.
Its unscaled weighted Gram matrix has 2-norm condition number $3.85\times10^9$.
The maximum held-out difference is $1.06\times10^{-9}$, above the strict elementwise
budget and within the case-specific conditioning tolerance of $5.52\times10^{-6}$
(capped at a relative allowance of $10^{-6}$).
Raw and effective weights agree exactly under the strict check.
An independent weighted least squares witness checks the paper EMSC correction.

Fits require at least two finite spectra with two or more wavelengths. MATLAB full automatic
search requires at least five wavelengths. Rank-deficient proposals spend their attempt.
A correction fails for nonfinite outputs, unavailable EMSC coefficients or a sample SD
at or below eight machine epsilons times the input's effective weighted magnitude.
<a href="../divergence-register.html#preprocessing.scatter.vsn">Discrepancy register</a>.

### Implementation

Python exposes `n4m.transform.scatter.VariableSortingNormalization`, R exposes `n4m::n4m_vsn`,
and Octave uses the generic RolePipeline transformer. Direct C callers can use
`n4m_transform_vsn_*_v2`. Fit results expose raw and effective weights, resolved
parameters, and the reference for weighted EMSC. Export retains only fitted state and
configured parameters.

Supply `draws` as ordered zero-based indices. Each spectrum pair record is followed by
the requested number of distinct wavelength subset records. A grid fit visits tolerances
first and orders second, with independent draws at each cell. Equal scores prefer the
smaller order and then the earlier tolerance. Prediction consumes no draws.
[Native implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/vsn.cpp).

Primary replay uses the unchanged MBA-GUI `vsn.m` pinned at
`17e04f07a6a53e0600d41ae20a5c5f446b9e3aff` in GNU Octave 10.3.0. FRUITNIR revision
`98e984b3bff70610e4f96f8c7c6f0214ae470f71` has the same source. The adapter verifies the
archive and function SHA-256 before use. FRUITNIR corroborates distribution of the same code.
The native comparison runs through the public Python role into libn4m. The MATLAB source license is unverified.
[Pinned archive](https://github.com/puneetmishra2/Multi-block/blob/17e04f07a6a53e0600d41ae20a5c5f446b9e3aff/Toolbox.zip).

Secondary `nirapi.preprocessing.VSN` 1.0.0 (MIT) has known divergences in the fitted
model, residual scoring, inlier votes and normalization. The nirapi_1_0 preset reproduces its two-wavelength
votes and population scale with recorded draws. Select nirapi_1_0_integer for integer storage.
[Pinned source](https://github.com/ZataZhang/API_FOR_NIR_ANALYSIS/tree/19dab21d87528fd3e9da4fed2c2294d882289737).

### Sources and provenance

https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/vsn.cpp

## Catalog note

>-


_See also_: [methods index](index.md).