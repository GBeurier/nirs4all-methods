# `vsn` — n4m.transform.scatter.vsn

_Namespace_: **`n4m.transform.scatter`** · _Fully-qualified_: `n4m.transform.scatter.vsn` · _Catalog id_: `preprocessing.scatter.vsn`

## API surface

**C ABI:** [`n4m_transform_vsn_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L256) · [`n4m_transform_vsn_destroy_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L258) · [`n4m_transform_vsn_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L262) · [`n4m_transform_vsn_get_fitted_params_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L274) · [`n4m_transform_vsn_get_weights_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L271) · [`n4m_transform_vsn_is_fitted_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L267) · [`n4m_transform_vsn_transform_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L264). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VariableSortingNormalization(*, n_parameters=2, n_pairs=0, n_iterations=0, tolerance=0, weight_power=1, correction='auto', consensus_threshold='strict', empty_consensus='refuse', polynomial_correction='weighted_emsc', seed=0, reference=(), preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7145).

```python
from n4m.roles import VariableSortingNormalization

model = VariableSortingNormalization()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_vsn(n_parameters = 2L, n_pairs = 0L, n_iterations = 0L, tolerance = 0.0, weight_power = 1.0, correction = "auto", consensus_threshold = "strict", empty_consensus = "refuse", polynomial_correction = "weighted_emsc", seed = 0L, reference = c(), preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1835).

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

**JavaScript / WASM (source-verified):** [`VariableSortingNormalization.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7791).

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
| `weight_power` | `double` | `1.0` | Exponent applied to vote frequencies. Must be greater than zero. Use 2 for the MBA-GUI automatic search. |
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
| `matlab` | Rabatel et al. MBA-GUI VSN MATLAB code (SHA-256 2b9a2dbf). For automatic order and tolerance also pass weight_power=2. | `consensus_threshold=inclusive`, `empty_consensus=all_variables`, `polynomial_correction=weighted_detrend_snv` | — |
| `matlab_prompt` | MBA-GUI 2b9a2dbf with recorded answers to both prompts after grid search | `consensus_threshold=inclusive`, `empty_consensus=all_variables`, `polynomial_correction=weighted_detrend_snv`, `weight_power=2` | — |
| `nirapi_1_0` | nirapi 1.0.0 VSN, two wavelengths, mean of products and population SD | — | `n_pairs=100`, `n_iterations=100`, `tolerance=0.00001` |
| `nirapi_1_0_integer` | nirapi 1.0.0 VSN, two wavelengths, mean of products and population SD with integer storage | — | `n_pairs=100`, `n_iterations=100`, `tolerance=0.00001` |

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
Count wavelengths with absolute residual strictly below $\varepsilon$ as inliers. The fit and residual use the first spectrum as response. Let $I_s$ be the winning inliers for pair $s$. Then
$w_j=N_s^{-1}\sum_s\mathbf{1}\{j\in I_s\}$, $h_j=w_j^\gamma$,
$S=\sum_j h_j$ and $\pi_j=h_j/S$.

Weighted SNV uses $c_j=x_j-\sum_k\pi_kx_k$ and
$z_j=c_j/[S\operatorname{sd}_{p-1}(\pi\odot c)]$. The sample SD spans all $p$ channels,
including zero-weight channels. This is the divisor used in the authors' MATLAB code. It differs from the weighted standard
deviation by a scale factor common to all channels of the row. Zero-weight wavelengths remain in the output.

For polynomial weighted EMSC, fit the spectrum to $[r\;B]$ by least squares with row
weights $h$, where $B$ has polynomial columns $1,j,\ldots,j^{q-2}$ and $r$ is a reference
spectrum. Divide $x-B\widehat b$ by the fitted coefficient $\widehat a$ of $r$.
The reference defaults to the calibration mean. With the MATLAB preset,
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

The result depends on the sampled pairs and subsets. Keep the seed fixed for reproducibility. A vanishing weighted scale or an unresolved reference coefficient makes the default correction fail.

### Implementation

Fit estimates wavelength weights from calibration pairs. Transform uses these fixed weights without drawing new pairs. Ties in the search favour the smaller model order, then the earlier tolerance.

The `matlab` preset follows MBA-GUI revision 17e04f07. It includes residuals equal to the threshold and gives every wavelength a vote for an empty consensus. The `matlab_prompt` preset uses the supplied choices after the grid search. The `nirapi_1_0` preset uses two-wavelength voting and population scaling as in nirapi 1.0.0. The `nirapi_1_0_integer` preset also truncates the corrected values to integers.

### Sources and provenance

https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/vsn.cpp

## Catalog note

For nirapi VSN, remove duplicate spectra to avoid endless retries and convert integer inputs to floating point before correction. The nirapi_1_0_integer preset reproduces integer truncation.


_See also_: [methods index](index.md).