# `spectral_descriptors` — n4m.decomposition.spectral_descriptors

_Namespace_: **`n4m.decomposition`** · _Fully-qualified_: `n4m.decomposition.spectral_descriptors` · _Catalog id_: `preprocessing.feature_selection.spectral_descriptors`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SpectralDescriptors(*, descriptors='all', saturation_threshold=-1, ignore_missing=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6628).

```python
from n4m.roles import SpectralDescriptors

model = SpectralDescriptors()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_spectral_descriptors(descriptors = "all", saturation_threshold = -1.0, ignore_missing = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1701).

```r
library(n4m)
spec <- n4m_spectral_descriptors()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.feature_selection.spectral_descriptors');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`SpectralDescriptors.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7082).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SpectralDescriptors();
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
let id = "preprocessing.feature_selection.spectral_descriptors";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `descriptors` | `string` | `"all"` | Ordered comma-separated names or all. The order for all is minimum, maximum, range, mean, std, l2_norm, rms, area, absolute_area, slope, offset, peak_count, largest_prominence, noise, signal_to_noise, roughness, missing_count, infinite_count, zero_count, saturated_count. |
| `saturation_threshold` | `double` | `-1.0` | Count finite absolute values at or above this limit. Minus one learns the largest finite absolute training value. Minimum `-1.0`. |
| `ignore_missing` | `bool` | `false` | Drop nonfinite channels together with their axis positions, bridging gaps before differencing and integration. |

## Explanations

### Bibliographic source

Virtanen et al. (2020). [SciPy 1.0](https://doi.org/10.1038/s41592-019-0686-2).

### Mathematical principle

Read channels in acquisition order. Supply a strictly monotone axis or use zero-based
channel indices. Integrate with signed axis increments. Count interior maxima including
flat peaks once. Prominence is peak height above the higher of its two valley bases,
searching up to a higher peak or an endpoint. Without peaks the largest prominence is zero.
The [spectral noise proxy](diagnostics_spectral_noise_proxy.md) supplies a robust estimate.

Write $y_j$ for signal at axis value $x_j$ and $p$ for the number of channels.
The range is $\max y-\min y$, the mean is $\bar y=\sum_j y_j/p$ and the
population deviation is $\sqrt{\sum_j(y_j-\bar y)^2/p}$. The norm is
$L=\sqrt{\sum_j y_j^2}$ and RMS is $L/\sqrt p$.
Area sums $(x_{j+1}-x_j)(y_j+y_{j+1})/2$ over adjacent channels,
so a decreasing axis changes its sign. Absolute area applies the same rule to $|y|$
and $|x_{j+1}-x_j|$ and is never negative.
The least-squares slope is $b=\sum_j(x_j-\bar x)(y_j-\bar y)/\sum_j(x_j-\bar x)^2$,
with axis mean $\bar x$ and offset $\bar y-b\bar x$.

Let $u_j=y_{j+2}-2y_{j+1}+y_j$. Noise is
$s=1.4826\,\mathrm{median}|u-\mathrm{median}(u)|/\sqrt6$.
Signal to noise is $\sum_j |y_j|/(ps)$ for positive $s$.
Roughness is $\sum_j|y_{j+1}-y_j|/(p-1)$.

### Appropriate uses

Convert each spectrum into named measures of signal, shape, noise and data quality.

Screen raw scans or add interpretable features to a calibration. Use a fixed instrument
limit when available. Fit any learned saturation limit inside each training fold.
For multivariate influence and outliers see [Hotelling T²](utilities_hotelling_t2.md),
[Q residuals](utilities_q_residuals.md), [leverage](filter_leverage.md) and
[LOF or Mahalanobis distance to the centre](filter_x_outlier.md).

### Limits and validation

The fit reports column_names and saturation_threshold. Counts distinguish NaN, infinity,
exact zero and saturation. Any nonfinite value makes all other columns missing unless
ignored. Undefined ratios and quantities with too few channels are missing.
NumPy and SciPy comparisons cover trapezoids on an irregular axis, linear regression,
peak counts, plateau prominence, robust noise and fitted saturation.

### Implementation

A fitted axis and saturation threshold are saved with the transformer. Noise uses the shared spectral proxy.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/spectral_descriptors.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

## Qualification

Comparison with SciPy linregress, find_peaks and trapezoid with NumPy reductions 1.17.1.

Twenty descriptors on finite irregularly spaced spectra, maximum absolute training amplitude for saturation.

## Catalog note

Summarise the amplitude, energy, shape, noise and quality of each spectrum.


_See also_: [methods index](index.md).